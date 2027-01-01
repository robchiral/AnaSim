from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from anasim.core.constants import (
    APL_DEFAULT_CMH2O,
    APL_RANGE_CMH2O,
    CPB_REPERFUSION_FLOW_L_MIN,
    MAX_SIMULATION_TIME_S,
    MIN_DT_S,
    O2_FLUSH_DURATION_S,
    AirwayTuning,
)
from anasim.core.enums import PULSELESS_RHYTHMS, RhythmType
from anasim.core.utils import (
    clamp,
    clamp01,
    commit_arterial_step,
    hill_function,
)
from anasim.core.utils import (
    require_bool as _require_bool,
)
from anasim.extracorporeal import (
    BloodGasManagement,
    CannulationType,
    ExtracorporealSystem,
    MembraneType,
    recirculation_fraction,
)
from anasim.machine.circuit import CircleSystem
from anasim.machine.gas_supply import FAILSAFE_CUTOFF_PSIG, PIPELINE_LOW_PSIG
from anasim.machine.ventilator import (
    MIN_DELIVERABLE_PRESSURE_CMH2O,
    MIN_DELIVERABLE_RR,
    MIN_DELIVERABLE_TV_ML,
    VOLUME_TARGETED,
    AnesthesiaVentilator,
)
from anasim.machine.volatile import Vaporizer
from anasim.monitors.airway import AirwaySensor
from anasim.monitors.alarms import THRESHOLDS, AlarmSystem
from anasim.monitors.arterial import ArterialLineMonitor, ArterialWaveformRenderer
from anasim.monitors.blood_gas import BloodGasResult
from anasim.monitors.blood_gas import draw_blood_gas as _draw_blood_gas
from anasim.monitors.capno import Capnograph, EtCO2Readout
from anasim.monitors.cardiac_cycle import (
    CardiacCycle,
    CardiacCycleSample,
    CompressionClock,
)
from anasim.monitors.ecg import ECGMonitor
from anasim.monitors.neuromuscular import NeuromuscularMonitor
from anasim.monitors.nibp import NIBPMonitor
from anasim.monitors.spo2 import SpO2Monitor
from anasim.patient.conditions import COPD_EXPIRATORY_RESISTANCE, POSITIONS
from anasim.patient.domain import bounded_number, finite_number
from anasim.patient.patient import Patient
from anasim.patient.pd import (
    BISModel,
    ClinicalResponseModel,
    TOFModel,
    midazolam_loss_of_response,
    opioid_equivalent,
    remimazolam_loss_of_response,
)
from anasim.patient.pk_models import (
    AdenosinePK,
    AlbuterolPK,
    FurosemidePK,
    HeparinPK,
    MammillaryPK,
    MidazolamPK,
    MorphinePK,
    NeostigminePK,
    NorepinephrinePK,
    PropofolPKEleveld,
    ProtaminePK,
    RemimazolamPK,
    SuccinylcholinePK,
    _EpiduralAbsorptionPK,
    janmahasatian_ffm,
)
from anasim.patient.variability import sample_variability
from anasim.patient.volatile_pk import VolatilePK
from anasim.physiology.airway_crisis import (
    ESOPHAGEAL_DEFAULT_CO2_MMHG,
    INTUBATION_TECHNIQUES,
    AirwayCrisisModel,
)
from anasim.physiology.arrhythmia import ArrhythmiaModel, antiarrhythmic_effects
from anasim.physiology.cerebral import CerebralModel
from anasim.physiology.coagulation import (
    ACTResult,
    CoagPanelResult,
    CoagulationModel,
    ROTEMResult,
)
from anasim.physiology.disturbances import Disturbances
from anasim.physiology.embolism import PulmonaryEmbolismModel
from anasim.physiology.events import SeverityRamp
from anasim.physiology.glucose import GlucoseModel, GlucoseResult
from anasim.physiology.hemodynamics import (
    BLOOD_VOLUME_MIN,
    MAX_HEMATOCRIT,
    HemodynamicModel,
)
from anasim.physiology.lactate import LactateModel
from anasim.physiology.lung import LungAeration
from anasim.physiology.malignant_hyperthermia import (
    SUCCINYLCHOLINE_TRIGGER_WINDOW_S,
    MalignantHyperthermia,
    triggering_exposure,
)
from anasim.physiology.methemoglobin import MethemoglobinModel
from anasim.physiology.neuraxial import (
    NEURAXIAL_DRUGS,
    NeuraxialLevelCheck,
    NeuraxialModel,
)
from anasim.physiology.one_lung import (
    DLT_SIZES_FR,
    ETT_DEPTH_MAX_CM,
    ETT_DEPTH_MIN_CM,
    ISOLATED_LUNG_CHOICES,
    LUNG_ISOLATION_MODES,
    NONDEP_CPAP_MAX_CMH2O,
    OneLungModel,
)
from anasim.physiology.pacing import CardiacPacemaker
from anasim.physiology.pneumoperitoneum import (
    DEFAULT_IAP_MMHG,
    MAX_IAP_MMHG,
    MIN_IAP_MMHG,
    PneumoperitoneumModel,
)
from anasim.physiology.pneumothorax import PneumothoraxModel
from anasim.physiology.resp_mech import RespiratoryMechanics
from anasim.physiology.respiration import RespiratoryModel
from anasim.physiology.resuscitation import (
    COMPRESSION_DEPTH_RANGE_CM,
    COMPRESSION_RATE_RANGE,
    COMPRESSION_RECOIL_RANGE,
    Defibrillator,
    ShockResult,
    shock_outcome,
)
from anasim.physiology.tamponade import (
    MAX_PERICARDIAL_VOLUME_ML,
    CardiacTamponadeModel,
)
from anasim.physiology.thermal import ThermalModel, dex_vasoconstriction_shift_c
from anasim.physiology.toxicity import LocalAnestheticToxicity, OpioidToxicityModel

if TYPE_CHECKING:
    from anasim.core.recorder import DataRecorder

from . import monitors as monitor_core
from . import projection as projection_core
from . import runtime as runtime_core
from .action_log import (
    ACTION_ACT,
    ACTION_AIRWAY,
    ACTION_AIRWAY_TOOL,
    ACTION_BAG_MASK,
    ACTION_CHEST_DECOMPRESS,
    ACTION_CIRCULATION_LOST,
    ACTION_CIRCULATION_RESTORED,
    ACTION_COAG_PANEL,
    ACTION_COMPRESSIONS,
    ACTION_COOLING,
    ACTION_DRUG_BOLUS,
    ACTION_EMBOLISM_TREAT,
    ACTION_ETT_DEPTH,
    ACTION_EVENT_START,
    ACTION_EVENT_STOP,
    ACTION_EXAM,
    ACTION_EXTRACORPOREAL,
    ACTION_FGF,
    ACTION_FLUID,
    ACTION_FONA,
    ACTION_GLUCOSE,
    ACTION_INTUBATION_ATTEMPT,
    ACTION_LINE,
    ACTION_LIPID_INFUSION,
    ACTION_LUNG_ISOLATION,
    ACTION_MAGNESIUM_INFUSION,
    ACTION_NEURAXIAL,
    ACTION_O2_FLUSH,
    ACTION_OXYGEN_SUPPLY,
    ACTION_PACING,
    ACTION_PERICARDIOCENTESIS,
    ACTION_POSITION,
    ACTION_ROTEM,
    ACTION_SHOCK,
    ACTION_VAPORIZER,
    ACTION_VENTILATION,
    ActionLog,
)
from .clinical_actions import (
    ActionFeedback,
    check_airway_removal,
    check_fona,
    check_intubation,
    check_oral_airway,
    check_sga_placement,
    check_shock,
    combine_feedback,
    is_large_propofol_in_last,
    last_dosing_weight_kg,
)
from .drug_api import (
    POPULATION_TCI_DRUGS,
    DrugControllerMixin,
    population_tci_reference_co,
)
from .drug_registry import DRUG_REGISTRY, get_drug_spec, resolve_bolus_drug
from .initialization import initialize_engine_state
from .state import (
    AirwayStatus,
    AirwayType,
    SimulationConfig,
    SimulationState,
    WaveformSample,
)
from .tci import TCIController
from .units import convert_rate

if TYPE_CHECKING:
    from .exam import ExamFinding

OUTPUT_WINDOW_S = 20.0  # Waveform history kept in output_buffer
BAG_RR_RANGE = (1.0, 40.0)  # breaths/min
BAG_VT_RANGE_L = (0.05, 1.2)


class _PKDict(dict[str, MammillaryPK]):
    """Drug PK registry dict that refreshes cached engine PK references on mutation."""

    def __init__(self, *args, owner: SimulationEngine | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._owner = owner

    def _notify(self) -> None:
        owner = self._owner
        if owner is not None and getattr(owner, "pk", None) is self:
            owner._refresh_pk_caches()

    def peek(self, key: str) -> MammillaryPK:
        """Read a PK model without activating lazy stepping for dormant drugs."""
        return super().__getitem__(key)

    def __getitem__(self, key: str) -> MammillaryPK:
        model = super().__getitem__(key)
        owner = self._owner
        if owner is not None and getattr(owner, "pk", None) is self:
            owner._activate_pk_key(key)
        return model

    def __setitem__(self, key: str, value: MammillaryPK) -> None:
        super().__setitem__(key, value)
        self._notify()

    def __delitem__(self, key: str) -> None:
        super().__delitem__(key)
        self._notify()

    def update(self, *args, **kwargs) -> None:
        super().update(*args, **kwargs)
        self._notify()

    def __ior__(self, other):  # type: ignore[misc]
        result = super().__ior__(other)
        self._notify()
        return result

    def setdefault(self, key: str, default: MammillaryPK = None):  # type: ignore[assignment]
        existed = key in self
        value = super().setdefault(key, default)
        if not existed:
            self._notify()
        return value

    def pop(self, *args):
        existed = bool(args) and args[0] in self
        value = super().pop(*args)
        if existed:
            self._notify()
        return value

    def popitem(self):
        item = super().popitem()
        self._notify()
        return item

    def clear(self) -> None:
        if self:
            super().clear()
            self._notify()


class _InfusionRateDict(dict[str, float]):
    """Infusion rate dict that activates PK tracking when a positive rate is set."""

    def __init__(self, *args, owner: SimulationEngine | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._owner = owner

    def __setitem__(self, key: str, value: float) -> None:
        super().__setitem__(key, value)
        if value > 0.0:
            owner = self._owner
            if owner is not None and getattr(owner, "infusion_rates", None) is self:
                owner._activate_pk_key(key)

    def update(self, *args, **kwargs) -> None:
        super().update(*args, **kwargs)
        owner = self._owner
        if owner is not None and getattr(owner, "infusion_rates", None) is self:
            for key, value in self.items():
                if value > 0.0:
                    owner._activate_pk_key(key)


@dataclass(slots=True)
class PendingInfusion:
    remaining_ml: float
    rate_ml_min: float
    hematocrit: float = 0.0
    retention_fraction: float | None = None
    label: str = "crystalloid"
    ordered_at: float = 0.0


def _snap_tiny_zero(value: Any, eps: float = 1e-9) -> Any:
    """Snap positive sub-epsilon numeric control inputs to 0.0 without altering validation errors."""
    if isinstance(value, bool):
        return value
    try:
        num = float(value)
    except (TypeError, ValueError):
        return value
    if 0.0 < num <= eps:
        return 0.0
    return value


_EVENT_ACTIVE_CHECKS: dict[str, Any] = {
    "hemorrhage": lambda s: s.active_hemorrhage,
    "anaphylaxis": lambda s: s.anaphylaxis.active,
    "sepsis": lambda s: s.sepsis.active,
    "malignant_hyperthermia": lambda s: s.malignant_hyperthermia.active,
    "protamine_reaction": lambda s: s.coagulation.reaction_active,
    "difficult_airway": lambda s: s.airway_crisis.difficult_profile != "none",
    "esophageal_intubation": lambda s: s.airway_crisis.esophageal_intubation,
    "pneumothorax": lambda s: s.pneumothorax.active,
    "pneumoperitoneum": lambda s: s.pneumoperitoneum.active,
    "pulmonary_embolism": lambda s: s.embolism.pe_active,
    "venous_air_embolism": lambda s: s.embolism.vae_active,
    "right_mainstem": lambda s: s.one_lung.is_endobronchial,
    "cardiac_tamponade": lambda s: s.tamponade.active,
    "high_spinal": lambda s: s.neuraxial.last_mode == "high_spinal" and s.neuraxial.active,
    "last_crisis": lambda s: s.toxicity.active or s._last_crisis_pending,
    "methemoglobinemia": lambda s: s.methemoglobin.active,
}


class SimulationEngine(DrugControllerMixin):
    """Owns the subsystems and learner controls and advances them in time.

    Subsystems keep their own state; projection and monitor modules copy it
    into the public `self.state` snapshot.
    """

    def __init__(self, patient: Patient, config: SimulationConfig):
        if config.patient_variability:
            patient = copy.copy(patient)
            patient.variability = sample_variability(config.rng_seed)
        self.patient = patient
        self.config = copy.copy(config)
        self._initial_config_fields = (
            bool(config.arterial_line_enabled),
            bool(config.central_line_enabled),
            str(config.arterial_transducer_level),
            config.disturbance_profile,
        )
        self.recorder: DataRecorder | None = None
        self.running = False
        self._init_runtime_fields()
        self._init_rngs()

        self._initialized = False
        self.initialize_models()
        self.set_continuous_fluid_rate(self.config.maintenance_fluid_ml_hr)
        self.initialize_state()
        self._initialized = True
        monitor_core.refresh_instant_alarms(self)

    def _init_rngs(self) -> None:
        """Initialize reproducible per-subsystem random generators from config.rng_seed."""
        # Independent generators keep each monitor's noise reproducible.
        self.rng = np.random.default_rng(self.config.rng_seed)
        self._ecg_rng = np.random.default_rng(self.rng.integers(0, 2**32 - 1))
        self._nibp_rng = np.random.default_rng(self.rng.integers(0, 2**32 - 1))
        self._cardiac_rng = np.random.default_rng(self.rng.integers(0, 2**32 - 1))
        # Derived without drawing from self.rng, so the other streams keep their seeds.
        # [seed, 1] is reserved for sample_variability().
        seed = self.config.rng_seed
        self._shock_rng = np.random.default_rng(None if seed is None else [seed, 3])
        self.arrhythmias = ArrhythmiaModel(np.random.default_rng(None if seed is None else [seed, 2]))

    def _init_runtime_fields(self) -> None:
        """Initialize all runtime control, queue, cache, and alarm fields to fresh defaults."""
        self.state = SimulationState()
        self.actions = ActionLog()
        self.airway_tuning = AirwayTuning()

        # Infusion rates (model units/s) and active TCI controllers, by drug key.
        self.infusion_rates: dict[str, float] = _InfusionRateDict(
            {spec.key: 0.0 for spec in DRUG_REGISTRY if spec.has_infusion},
            owner=self,
        )
        self.tci: dict[str, TCIController] = {}
        self._pump_needs_reset: set[str] = set()
        self._next_nibp_time = 0.0

        self.disturbances = Disturbances(self.config.disturbance_profile)
        self.disturbance_active = bool(self.config.disturbance_profile)
        self.disturbance_start_time = 0.0
        # Learner airway instrumentation adds transient pulses without replacing ongoing surgery.
        self.intubation_stimulus = Disturbances("stim_intubation_pulse")
        self.intubation_start_time: float | None = None
        self._intubation_can_spasm = True
        self._airway_stimuli: dict[str, tuple[Disturbances, float, bool]] = {}
        paco2_drop = max(0.0, 40.0 - self.patient.pregnancy.paco2)
        alarm_thresholds = (
            {"EtCO2_min": max(20, round(THRESHOLDS["EtCO2_min"] - paco2_drop))}
            if paco2_drop > 0.5
            else None
        )
        self.alarms = AlarmSystem(thresholds=alarm_thresholds)
        self._alarm_values: dict[str, Any] = {}

        self.output_buffer: deque[WaveformSample] = deque()
        self._preroll_trends: list[dict] = []
        self._tci_accumulators: dict[str, float] = {}
        self._tci_delivery_spans: dict[str, list[tuple[float, float, float, float]]] = {}
        self._infusion_delivery_spans: dict[str, list[tuple[float, float, float]]] = {}
        self._pending_auto_feedback: list[tuple[float, ActionFeedback]] = []
        self._active_overlap_warnings: set[str] = set()
        self._overlap_check_accum_s: float = 0.0
        self._compat_eval_time: float | None = None
        self._unopposed_neo_since: float | None = None
        self._cpr_perfusing_since: float | None = None
        self._deferred_nmb_check: bool = False
        self._paralyzed_awake_s: float = 0.0
        self._induction_proj_cache: tuple[Any, ...] | None = None
        self._maintenance_fluid_explicit: bool = False
        self._last_propofol_cv_violation: bool = False
        self._last_contraindicated_violation: bool = False

        self.bag_mask_active = False
        self.bag_mask_rr = 12.0  # breaths/min
        self.bag_mask_vt = 0.5  # L
        self.apl_cmh2o = APL_DEFAULT_CMH2O
        self._o2_flush_remaining_s = 0.0
        self._monitors_were_light: bool = False
        self._manual_breath_requested = False
        self._last_succinylcholine_time: float | None = None
        self._reset_pk_interaction_pools()
        self._lipid_sink_dirty: bool = False
        self._pk_hemo_pending: tuple[float, float, float, float, float, float, float] | None = None
        self._pk_hemo_gen: int = 0
        self._pk_hemo_applied_gen: list[int] = []
        self._active_pk_all: set[int] = set()
        self._active_pk_step: set[str] = set()
        self._resp_fluid_sync_snap: tuple | None = None
        self._coronary_substep_hook = runtime_core._CoronarySubstepHook(self)
        self._pending_cpg_k_meq: float = 0.0
        self._pending_cpg_mg_mmol: float = 0.0
        self._pending_cpg_lido_mg: float = 0.0
        self._pending_cpg_heat_j: float = 0.0

        self.active_hemorrhage = False
        self.hemorrhage_rate_ml_min = 500.0

        # Fluid and blood boluses run in over minutes.
        self.pending_infusions: list[PendingInfusion] = []
        self.fluid_infusion_rate_ml_min = 150.0
        self.blood_infusion_rate_ml_min = 75.0
        self.maintenance_fluid_rate_ml_min = 0.0
        self.lipid_infusion_ml_min = 0.0
        self.magnesium_infusion_g_hr = 0.0
        self.magnesium_infused_g = 0.0
        self.txa_infused_mg = 0.0
        self._txa_bolus_mg = 0.0
        self._dantrolene_given_mg = 0.0
        self._tox_ph: float | None = None
        self._last_crisis_pending = False
        self._last_crisis_drug: str | None = None
        self._last_crisis_elapsed_s = 0.0
        self._pending_cpb_reservoir_fluids: list[tuple[float, str, float, float | None, str]] = []
        self._pending_cpb_reperfusion: tuple[str, bool] | None = None
        self._pre_clamp_rhythm: RhythmType | None = None

        self.auto_laryngospasm_enabled = True
        self.mask_seal = 1.0
        self.airway_obstruction_manual = 0.0
        self.bronchospasm_manual = 0.0
        self._adenosine_bronch = 0.0
        self.laryngospasm_severity = 0.0
        self._ett_bucking = 0.0
        self._ett_was_anesthetized = self.config.mode == "steady_state"
        self.airway_status = AirwayStatus()
        self._had_mask_ventilation = False

        self.smooth_bis = 98.0
        self._bis_noise = 0.0
        self.etco2_readout = EtCO2Readout()
        self._tol_current = 0.0
        self._pk_hemo_scale_cache: tuple[float, float, float, float] | None = None
        self._last_pk_circulation: float | None = None
        self._last_synced_circulation: float | None = None
        self._pk_blood_out_ml = 0.0
        self._pk_last_active_bv_ml = 0.0
        self.current_mean_paw = 0.0
        self.current_mean_effort = 0.0
        self._apl_pressure = 0.0
        self._extubation_stimulus_until = 0.0
        self._tracheal_gas: tuple[float, float, float, float] = (0.21, 0.0, 0.0, 0.79)
        self._step_gas: projection_core.StepGasCache | None = None

        self._pulseless_s = 0.0
        self._last_rosc_time = -math.inf
        self._last_rosc_action_index: int = -1
        self._circulation_lost_logged = False
        self._awaiting_native_rosc = False
        self._crisis_induced_arrhythmia = False
        self._intravascular_epidural_epi_active = False
        self._auto_placed_high_spinal_catheter = False
        self.compressions_started_at: float | None = None
        self.defibrillator = Defibrillator()
        self._last_shock_feedback: ActionFeedback | None = None

    def _reset_pk_interaction_pools(self) -> None:
        self._inter_prop_cp = self._last_inter_prop_cp = 0.0
        self._inter_midaz_cp = self._last_inter_midaz_cp = 0.0
        self._inter_remi_c1 = self._last_inter_remi_c1 = 0.0
        self._inter_neo_c1 = self._last_inter_neo_c1 = 0.0
        self._inter_neo_ce_nmj = self._last_inter_neo_ce_nmj = 0.0
        self._inter_sux_c1 = self._last_inter_sux_c1 = 0.0
        self._applied_inter_prop_cp = -1.0
        self._applied_midaz_prop_cp = -1.0
        self._applied_inter_midaz_cp = -1.0
        self._applied_remim_remi_c1 = -1.0
        self._applied_inter_neo_c1 = -1.0
        self._applied_inter_neo_ce_nmj = -1.0

    def initialize_state(self):
        """Seed the public state from the initialized subsystems."""
        reinit = bool(self._initialized)
        rec_cfg: tuple[str, float] | None = None
        if reinit:
            if self.recorder is not None:
                if self.recorder.is_recording:
                    rec_cfg = (self.recorder.output_dir, self.recorder.sample_interval_sec)
                    self.stop_recording()
                else:
                    self.recorder._next_sample_time = None
                    self.recorder._last_logged_time = None
            self._initialized = False
        try:
            if reinit:
                self._reset_initialized_subsystems()
            self._step_gas = None
            self._last_synced_circulation = None
            self._last_rosc_time = -math.inf
            self._last_rosc_action_index = -1
            self._circulation_lost_logged = False
            self._awaiting_native_rosc = False
            self._crisis_induced_arrhythmia = False
            self._intravascular_epidural_epi_active = False
            self._auto_placed_high_spinal_catheter = False
            self.magnesium_infused_g = 0.0
            self.txa_infused_mg = 0.0
            self._txa_bolus_mg = 0.0
            self._dantrolene_given_mg = 0.0
            self._adenosine_bronch = 0.0
            self._reset_pk_interaction_pools()
            self._lipid_sink_dirty = False
            self._tox_ph = None
            self._last_crisis_pending = False
            self._last_crisis_drug = None
            self._last_crisis_elapsed_s = 0.0
            self._light_airway_baseline: tuple[float, float, float] | None = None
            self._cos_prev_vol_l = 0.0
            self._cos_quiet_s = 0.0
            self._cos_co2_frac = 0.0
            self._impedance_apnea_s = 0.0
            self._last_propofol_cv_violation = False
            self._last_contraindicated_violation = False
            self._resp_fluid_sync_snap = None
            self._tci_delivery_spans.clear()
            self._infusion_delivery_spans.clear()
            self._pending_auto_feedback.clear()
            self._active_overlap_warnings.clear()
            self._overlap_check_accum_s = 0.0
            self._unopposed_neo_since = None
            self._cpr_perfusing_since = None
            self._deferred_nmb_check = False
            self._paralyzed_awake_s = 0.0
            self._induction_proj_cache = None
            self._maintenance_fluid_explicit = False
            self.state.temp_c = self.patient.baseline_temp
            self.state.fluid_warmer = self.config.fluid_warmer_enabled
            initialize_engine_state(self)
            self._rebuild_active_pk()
            self.actions = ActionLog()
            projection_core.sync_state_from_models(self)
            self._bis_anesthetized = self.config.mode == "steady_state" or self.state.display_bis < 65.0
            self._fio2_armed = (
                self.config.mode == "steady_state"
                or monitor_core.display_int(self.state.fio2 * 100.0) >= self.alarms.thresholds["FiO2_min"]
            )
            monitor_core.seed_nibp_reading(self)
            self.nmb.establish_baseline(self.state.twitch / 100.0)
            state = self.state
            self.output_buffer.append(WaveformSample(
                state.time, state.ecg_voltage, state.pleth_voltage, state.capno_co2, state.art_pressure,
                state.paw, state.flow, state.volume, self.vent.breath_count, state.cvp,
            ))
        finally:
            if reinit:
                self._initialized = True
        if reinit:
            monitor_core.refresh_instant_alarms(self)
            if rec_cfg is not None:
                self.start_recording(output_dir=rec_cfg[0], sample_interval_sec=rec_cfg[1])

    @property
    def dantrolene_total_mg(self) -> float:
        """Cumulative dantrolene administered since start or last crisis reset (mg)."""
        return float(self._dantrolene_given_mg)

    @property
    def txa_total_mg(self) -> float:
        """Cumulative tranexamic acid administered since start or last crisis reset (mg)."""
        return float(self._txa_bolus_mg + self.txa_infused_mg)

    def set_continuous_fluid_rate(self, ml_hr: float | None):
        """Set continuous IV fluids in mL/hr; None restores 1 mL/kg/hr."""
        prev_rate_hr = self.maintenance_fluid_rate_ml_min * 60.0
        if ml_hr is None:
            rate = self.patient.weight
            self._maintenance_fluid_explicit = False
        else:
            rate = bounded_number("maintenance fluid rate", ml_hr, 0.0, 5000.0, unit="mL/hr")
            rate = 0.0 if rate <= 1e-9 else rate
            if rate <= 0.0:
                self._maintenance_fluid_explicit = False
            elif getattr(self, "_initialized", False) and rate > prev_rate_hr + 1e-6:
                self._maintenance_fluid_explicit = True
        self.maintenance_fluid_rate_ml_min = rate / 60.0

    def set_arterial_line(self, placed: bool) -> None:
        """Place or remove an invasive arterial line during the session."""
        placed = _require_bool("placed", placed)
        if self.config.arterial_line_enabled == placed:
            return
        self.config.arterial_line_enabled = placed
        self.actions.record(
            self.state.time, ACTION_LINE, label="arterial_on" if placed else "arterial_off",
        )
        monitor_core.refresh_instant_alarms(self)

    def set_arterial_transducer_level(self, level: str) -> None:
        """Zero the arterial transducer at 'heart' (phlebostatic axis) or 'brain' (EAM/tragus)."""
        if not isinstance(level, str) or level not in ("heart", "brain"):
            raise ValueError("arterial_transducer_level must be 'heart' or 'brain'")
        if self.config.arterial_transducer_level == level:
            return
        self.config.arterial_transducer_level = level
        self.state.arterial_transducer_level = level
        if getattr(self, "_initialized", True):
            if getattr(self, "_monitors_were_light", False):
                self._monitors_were_light = False
                monitor_core._resync_monitors_from_light(self, self.hemo.state)
            else:
                art_zero = projection_core.arterial_transducer_offset_mmhg(self)
                projection_core.apply_arterial_transducer_offset(
                    self.state, self.art_line.reading, art_zero,
                )
            monitor_core.refresh_instant_alarms(self)
        self.actions.record(
            self.state.time, ACTION_LINE, label=f"arterial_zero_{level}",
        )

    def set_central_line(self, placed: bool) -> None:
        """Place or remove a central venous line during the session."""
        placed = _require_bool("placed", placed)
        if self.config.central_line_enabled == placed:
            return
        self.config.central_line_enabled = placed
        self.actions.record(
            self.state.time, ACTION_LINE, label="central_on" if placed else "central_off",
        )

    def get_continuous_fluid_rate(self) -> float:
        """Return current continuous IV fluid rate in mL/hr."""
        return self.maintenance_fluid_rate_ml_min * 60.0

    @property
    def _tracheal_fio2(self) -> float:
        return self._tracheal_gas[0]

    @_tracheal_fio2.setter
    def _tracheal_fio2(self, value: float) -> None:
        o2 = clamp01(float(value))
        _, sevo, n2o, _ = self._tracheal_gas
        rem = max(0.0, 1.0 - o2)
        other = sevo + n2o
        if other > rem and other > 0.0:
            scale = rem / other
            sevo *= scale
            n2o *= scale
        n2 = max(0.0, rem - sevo - n2o)
        self._tracheal_gas = (o2, sevo, n2o, n2)

    def initialize_models(self):
        """Build the subsystem models selected by the configuration."""
        self.thermal = ThermalModel(self.patient)
        # Anaphylaxis is full in about 2 min and resolves in about 10; sepsis
        # is full in about 10 min and resolves over 30 or more.
        self.anaphylaxis = SeverityRamp(onset_rate=0.5 / 60.0, decay_rate=0.1 / 60.0)
        self.sepsis = SeverityRamp(onset_rate=0.1 / 60.0, decay_rate=0.03 / 60.0)
        self.malignant_hyperthermia = MalignantHyperthermia()
        self.airway_crisis = AirwayCrisisModel()
        self.pneumothorax = PneumothoraxModel(self.patient.functional_residual_capacity())
        self.pneumoperitoneum = PneumoperitoneumModel()
        self.one_lung = OneLungModel(
            sex=self.patient.sex,
            height_cm=self.patient.height,
            bmi=self.patient.bmi,
            copd_severity=self.patient.copd_severity,
        )
        self.tamponade = CardiacTamponadeModel(bsa=self.patient.bsa)
        ref_ffm = janmahasatian_ffm(70.0, 170.0, True)
        patient_ffm = janmahasatian_ffm(
            self.patient.weight, self.patient.height, self.patient.sex == "male",
        )
        ffm_scaled_weight = 70.0 * patient_ffm / ref_ffm
        self.embolism = PulmonaryEmbolismModel(ffm_scaled_weight)
        self.neuraxial = NeuraxialModel(
            self.patient.age,
            gestational_age_weeks=self.patient.gestational_age_weeks,
            height_cm=self.patient.height,
            weight_kg=self.patient.weight,
        )

        # Intravenous drug PK, keyed like the drug registry.
        self.pk: _PKDict = _PKDict(
            {spec.key: spec.pk_model(self.patient, self.config) for spec in DRUG_REGISTRY},
            owner=None,
        )
        self._hypnotic_exposure: projection_core.HypnoticExposure | None = None
        p = self.patient
        pump_patient = Patient(age=p.age, weight=p.weight, height=p.height, sex=p.sex)
        self.pump_pk = {key: get_drug_spec(key).pk_model(pump_patient, self.config) for key in POPULATION_TCI_DRUGS}
        # Scale each population-TCI pump model to its reference cardiac output (awake for dex, anesthetized for GA).
        for key, model in self.pump_pk.items():
            model.update_hemodynamics(1.0, population_tci_reference_co(key))
        self.midazolam_c50 = midazolam_loss_of_response(self.patient.age)
        self.remimazolam_c50 = remimazolam_loss_of_response(self.patient.age)

        self.circuit = CircleSystem()
        self.vent = AnesthesiaVentilator()

        self.vaporizer = Vaporizer()
        # Sevoflurane partition coefficients at 37 °C from Strum and Eger 1987 (blood:gas 0.686)
        # and Yasuda 1989 Table 2 (brain 1.70, muscle 3.13, fat 47.5);
        # MAC40 from Nickalls and Mapleson 2003 (age formula: Mapleson 1996);
        # hepatic biotransformation (~3.3% of 1-h uptake in Shiraishi and Ikeda 1990).
        self.pk_sevo = VolatilePK(
            self.patient,
            "Sevoflurane",
            lambda_b_g=0.686,
            lambda_t_b_vrg=1.70,
            mac_40=1.80,
            lambda_t_b_mus=3.13,
            lambda_t_b_fat=47.5,
            hepatic_clearance_l_min=0.055,
        )
        # Fresh gas supplies N2O even when sevoflurane is disabled.
        # Partition coefficients at 37 °C (blood:gas 0.47; brain, muscle, fat:blood
        # 1.1, 1.2, 2.3) and MAC about 104% at 1 atm.
        self.pk_n2o = VolatilePK(
            self.patient,
            "Nitrous Oxide",
            lambda_b_g=0.47,
            lambda_t_b_vrg=1.1,
            mac_40=104.0,
            lambda_t_b_mus=1.2,
            lambda_t_b_fat=2.3,
        )

        self.hemo = HemodynamicModel(self.patient)
        self._pk_last_active_bv_ml = self.hemo.active_blood_volume_ml
        self.extracorporeal = ExtracorporealSystem()
        self.resp = RespiratoryModel(self.patient)
        self.resp.attach_fluid_balance(self.hemo.fluids, self.hemo.config.donor_mchc_g_dl)
        self.pk_sevo.frc = self.resp.gas_volume_l
        self.pk_n2o.frc = self.resp.gas_volume_l
        self.lactate = LactateModel(
            self.patient.weight,
            self.patient.hepatic_function,
            lean_mass_kg=self.hemo.fluids.lean_mass_kg,
            volume_l=self.hemo.fluids.lactate_volume_l,
        )
        insulin_pk = self.pk.peek("insulin")
        self.glucose = GlucoseModel(
            lean_mass_kg=self.hemo.fluids.lean_mass_kg,
            ecf_l=self.hemo.fluids.ecf_l,
            fluids=self.hemo.fluids,
            baseline_glucose_mg_dl=(
                90.0 if self.patient.baseline_glucose is None else self.patient.baseline_glucose
            ),
            type2_diabetes=self.patient.type2_diabetes,
            age=self.patient.age,
            bmi=self.patient.bmi,
            renal_function=self.patient.renal_function,
            renal_clearance_factor=self.patient.renal_clearance_factor,
            hepatic_function=self.patient.hepatic_function,
            insulin_lean_mass_kg=self.patient.lean_weight_kg(),
            insulin_v1_l=insulin_pk.v1_base,
            pregnancy_insulin_clearance=self.patient.pregnancy.insulin_clearance,
            pregnancy_insulin_sensitivity=self.patient.pregnancy.insulin_sensitivity,
        )
        self.cerebral = CerebralModel(
            self.patient.baseline_hb, self.resp.paco2_setpoint, self.patient.baseline_map,
        )
        # Scale lipid rescue volume/EC50 with fat-free mass matching LidocainePK
        # (equals TBW for the 70 kg, 170 cm male reference adult).
        self.toxicity = LocalAnestheticToxicity(
            ffm_scaled_weight,
            gestational_age_weeks=self.patient.gestational_age_weeks,
        )
        self.opioid_toxicity = OpioidToxicityModel()
        self.methemoglobin = MethemoglobinModel(self.patient.weight)
        if self.config.mode == "steady_state":
            self.aeration = LungAeration(
                self.patient, recruited=0.9, atelectatic=LungAeration.induction_atelectasis(self.patient),
            )
        else:
            self.aeration = LungAeration(self.patient)
        self.resp_mech = RespiratoryMechanics(
            resistance=self.patient.intrinsic_airway_resistance(),
            aeration=self.aeration,
            max_inspiratory_pressure=self.patient.max_inspiratory_pressure(),
        )
        self.resp_mech.configure_airway_device(self.state.airway_mode.value, sex=self.patient.sex)
        self.resp_mech.chronic_obstruction = self.patient.copd_severity
        self.resp_mech.chronic_resistance = COPD_EXPIRATORY_RESISTANCE * self.patient.copd_severity
        self._base_airway_resistance = self.resp_mech.resistance
        self.set_vent_settings(rr=12.0, vt=0.5, peep=5.0, ie="1:2", mode="VCV", p_insp=15.0)
        self.resp.baseline_co_l_min = self.hemo.base_co_l_min

        self.bis = BISModel(self.patient)
        self.capno = Capnograph(self.resp.vd_deadspace)
        self.airway_sensor = AirwaySensor()
        self.response = ClinicalResponseModel(
            self.patient.age,
            self.patient.variability.sevoflurane_mac,
        )
        self.pk_albuterol = AlbuterolPK(self.patient)
        self.tof_pd = TOFModel(self.patient)
        if isinstance(self.pk, _PKDict):
            self.pk._owner = self
        self._refresh_pk_caches()
        self.coagulation = CoagulationModel()

        self.cardiac_cycle = CardiacCycle(rng=self._cardiac_rng)
        self.compression_clock = CompressionClock()
        self.pacemaker = CardiacPacemaker(bmi=self.patient.bmi)
        self.arterial_waveform = ArterialWaveformRenderer(
            self.patient.age,
            bsa=self.patient.bsa,
            bmi=self.patient.bmi,
            baseline_map=self.patient.baseline_map,
            sex=self.patient.sex,
            aortic_stenosis=self.patient.aortic_stenosis,
        )
        resting_sbp, resting_dbp = self.arterial_waveform.reference_pressures(
            self.patient.baseline_map, self.hemo.base_sv, self.hemo.base_hr,
        )
        self.hemo.calibrate_coronary(resting_sbp, resting_dbp)
        self.art_line = ArterialLineMonitor()
        self.ecg = ECGMonitor(rng=self._ecg_rng)
        self.spo2_mon = SpO2Monitor()
        self.nibp = NIBPMonitor(interval_min=5.0, rng=self._nibp_rng)
        self.nmb = NeuromuscularMonitor()
        self.blood_gases: list[BloodGasResult] = []
        self.acts: list[ACTResult] = []
        self.coag_panels: list[CoagPanelResult] = []
        self.rotems: list[ROTEMResult] = []
        self.glucoses: list[GlucoseResult] = []
        self.exam_findings: list[ExamFinding] = []

    def _reset_initialized_subsystems(self) -> None:
        """Rebuild all runtime state, RNGs, and subsystem models to fresh-engine parity."""
        (
            self.config.arterial_line_enabled,
            self.config.central_line_enabled,
            self.config.arterial_transducer_level,
            self.config.disturbance_profile,
        ) = self._initial_config_fields
        self._init_runtime_fields()
        self._init_rngs()
        self.initialize_models()
        self.set_continuous_fluid_rate(self.config.maintenance_fluid_ml_hr)

    def _rebind_owners(self) -> None:
        """Rebind internal owner back-references after shallow __dict__ transfer."""
        if isinstance(self.pk, _PKDict):
            self.pk._owner = self
        if isinstance(self.infusion_rates, _InfusionRateDict):
            self.infusion_rates._owner = self
        if hasattr(self, "_coronary_substep_hook"):
            self._coronary_substep_hook.engine = self

    def _refresh_pk_caches(self) -> None:
        """Cache direct PK references and step/sync tuples from self.pk."""
        pk = self.pk
        raw_get = dict.__getitem__
        propofol = raw_get(pk, "propofol")
        assert isinstance(propofol, PropofolPKEleveld)
        self._pk_propofol = propofol
        self._pk_remi = raw_get(pk, "remi")
        morphine = raw_get(pk, "morphine")
        assert isinstance(morphine, MorphinePK)
        self._pk_morphine = morphine
        self._pk_hydromorphone = raw_get(pk, "hydromorphone")
        self._pk_atropine = raw_get(pk, "atropine")
        midazolam = raw_get(pk, "midazolam")
        assert isinstance(midazolam, MidazolamPK)
        self._pk_midazolam = midazolam
        remimazolam = raw_get(pk, "remimazolam")
        assert isinstance(remimazolam, RemimazolamPK)
        self._pk_remimazolam = remimazolam
        self._pk_nicardipine = raw_get(pk, "nicardipine")
        self._pk_etomidate = raw_get(pk, "etomidate")
        self._pk_ketamine = raw_get(pk, "ketamine")
        self._pk_dexmedetomidine = raw_get(pk, "dexmedetomidine")
        self._pk_lidocaine = raw_get(pk, "lidocaine")
        self._pk_bupivacaine = raw_get(pk, "bupivacaine")
        self._pk_ropivacaine = raw_get(pk, "ropivacaine")
        self._pk_roc = raw_get(pk, "roc")
        sux = raw_get(pk, "succinylcholine")
        assert isinstance(sux, SuccinylcholinePK)
        self._pk_succinylcholine = sux
        neo = raw_get(pk, "neostigmine")
        assert isinstance(neo, NeostigminePK)
        self._pk_neostigmine = neo
        nore = raw_get(pk, "nore")
        assert isinstance(nore, NorepinephrinePK)
        self._pk_nore = nore
        self._pk_amiodarone = raw_get(pk, "amiodarone")
        heparin = raw_get(pk, "heparin")
        assert isinstance(heparin, HeparinPK)
        self._pk_heparin = heparin
        protamine = raw_get(pk, "protamine")
        assert isinstance(protamine, ProtaminePK)
        self._pk_protamine = protamine
        self._pk_insulin = raw_get(pk, "insulin")
        self._pk_txa = raw_get(pk, "txa")
        furosemide = raw_get(pk, "furosemide")
        assert isinstance(furosemide, FurosemidePK)
        self._pk_furosemide = furosemide
        adenosine = raw_get(pk, "adenosine")
        assert isinstance(adenosine, AdenosinePK)
        self._pk_adenosine = adenosine

        sync_entries = tuple(
            (raw_get(pk, spec.key), spec.ce_field, spec.cp_field)
            for spec in DRUG_REGISTRY
            if spec.ce_field is not None or spec.cp_field is not None
        )
        self._pk_sync_indexed = tuple(
            (idx, model, ce_field, cp_field)
            for idx, (model, ce_field, cp_field) in enumerate(sync_entries)
        )
        sync_idx_by_key = {
            spec.key: idx
            for idx, spec in enumerate(
                s for s in DRUG_REGISTRY if s.ce_field is not None or s.cp_field is not None
            )
        }
        has_infusion_by_key = {spec.key: spec.has_infusion for spec in DRUG_REGISTRY}
        pk_items = tuple(pk.items())
        self._pk_all_idx_by_key: dict[str, int] = {key: idx for idx, (key, _) in enumerate(pk_items)}
        self._pk_key_by_all_idx: tuple[str | None, ...] = tuple(key for key, _ in pk_items) + (None, None)
        self._sug_all_idx: int = len(pk_items)
        self._cplx_all_idx: int = len(pk_items) + 1
        self._midaz_all_idx: int = self._pk_all_idx_by_key["midazolam"]
        self._remim_all_idx: int = self._pk_all_idx_by_key["remimazolam"]
        self._pk_non_step_infusion_idxs: dict[int, str] = {
            self._pk_all_idx_by_key[key]: key
            for key in ("roc", "heparin", "protamine")
            if key in self._pk_all_idx_by_key
        }
        pk_step_entries = tuple(
            (
                key,
                model,
                type(model).has_mass is MammillaryPK.has_mass
                and model._extra_site_0 is None
                and model._extra_getter is None,
                has_infusion_by_key.get(key, False),
                sync_idx_by_key.get(key, -1),
            )
            for key, model in pk_items
            if key not in ("heparin", "protamine", "roc")
        )
        self._pk_step_by_key: dict[str, tuple[MammillaryPK, bool, bool, int, int]] = {
            key: (model, is_simple, has_infusion, sync_idx, self._pk_all_idx_by_key[key])
            for key, model, is_simple, has_infusion, sync_idx in pk_step_entries
        }
        self._pk_max_c1: dict[str, float] = {
            spec.key: float(spec.max_c1)
            for spec in DRUG_REGISTRY
            if spec.max_c1 is not None and spec.key in self.pk
        }
        self._pk_all_entries = tuple(
            (
                model,
                type(model).has_mass is MammillaryPK.has_mass
                and model._extra_site_0 is None
                and model._extra_getter is None,
            )
            for _, model in pk_items
        ) + (
            (self.tof_pd.sugammadex, True),
            (self.tof_pd.complex, True),
        )
        self._pk_all_models = tuple(model for model, _ in self._pk_all_entries)
        self._pk_synced: set[int] = set(range(len(sync_entries)))
        self._pk_hemo_pending = None
        self._pk_hemo_gen = 0
        self._pk_hemo_applied_gen = [0] * len(self._pk_all_entries)
        self._pk_hemo_scale_cache = None
        self._last_pk_circulation = None
        self._last_synced_circulation = None
        self._hypnotic_exposure = None
        self._rebuild_active_pk()

    def _activate_pk_index(self, all_idx: int) -> bool:
        """Mark a PK entry active and flush deferred hemodynamic scaling; return True if newly activated."""
        if all_idx in self._active_pk_all:
            return False
        self._active_pk_all.add(all_idx)
        if self._pk_hemo_applied_gen[all_idx] != self._pk_hemo_gen:
            pending = self._pk_hemo_pending
            if pending is not None:
                self._pk_all_entries[all_idx][0]._pending_hemo = pending
            self._pk_hemo_applied_gen[all_idx] = self._pk_hemo_gen
        return True

    def _activate_pk_key(self, key: str) -> None:
        """Mark a drug PK model active and flush deferred hemodynamic/interaction updates."""
        all_idx = self._pk_all_idx_by_key.get(key)
        if all_idx is None:
            return
        if self._activate_pk_index(all_idx):
            if key == "midazolam" and self._inter_prop_cp != self._applied_midaz_prop_cp:
                self._pk_midazolam.update_propofol(self._inter_prop_cp)
                self._applied_midaz_prop_cp = self._inter_prop_cp
            if key == "remimazolam" and self._inter_remi_c1 != self._applied_remim_remi_c1:
                self._pk_remimazolam.update_remifentanil(self._inter_remi_c1)
                self._applied_remim_remi_c1 = self._inter_remi_c1
        if key in self._pk_step_by_key:
            self._active_pk_step.add(key)

    def sync_pk_hemodynamics_for_check(self, key: str) -> None:
        """Apply deferred hemodynamic PK scaling for a read-only check without activating the drug."""
        all_idx = self._pk_all_idx_by_key.get(key)
        if all_idx is None:
            return
        if self._pk_hemo_applied_gen[all_idx] != self._pk_hemo_gen:
            pending = self._pk_hemo_pending
            if pending is not None:
                model = self._pk_adenosine if key == "adenosine" else self.pk.peek(key)
                v_ratio, co_ratio, renal_perf, bv_l, temp_c, temp_met, temp_dist = pending
                model.update_hemodynamics(
                    v_ratio, co_ratio, renal_perf,
                    blood_volume_l=bv_l, temp_c=temp_c,
                    temp_met=temp_met, temp_dist=temp_dist,
                )
            self._pk_hemo_applied_gen[all_idx] = self._pk_hemo_gen

    def consume_auto_feedback(self) -> list[tuple[float, ActionFeedback]]:
        """Return and clear automatic safety holds triggered during simulation stepping."""
        if not self._pending_auto_feedback:
            return []
        items = list(self._pending_auto_feedback)
        self._pending_auto_feedback.clear()
        return items

    def _record_infusion_delivery(
        self,
        key: str,
        start_t: float,
        end_t: float,
        delivered_rate: float,
        *,
        is_tci: bool = False,
        target: float = 0.0,
    ) -> None:
        """Record actual delivered infusion span, TCI delivery, and LAST contraindicated exposure."""
        if delivered_rate <= 0.0 or end_t <= start_t:
            return
        if is_tci:
            self._record_tci_delivery(key, start_t, end_t, target, delivered_rate)
        else:
            spans = self._infusion_delivery_spans.get(key)
            if spans is None:
                self._infusion_delivery_spans[key] = [(start_t, end_t, delivered_rate)]
            elif abs(spans[-1][2] - delivered_rate) <= 1e-12 and start_t <= spans[-1][1] + 1e-6:
                spans[-1] = (spans[-1][0], max(spans[-1][1], end_t), delivered_rate)
            else:
                spans.append((start_t, end_t, delivered_rate))
        if self.event_active("last_crisis"):
            from .clinical_actions import (
                LAST_CONTRAINDICATED_INFUSIONS,
                is_high_dose_epi_in_last,
            )

            if key in LAST_CONTRAINDICATED_INFUSIONS:
                self._last_contraindicated_violation = True
            elif key == "epi" and not self._last_contraindicated_violation:
                if is_high_dose_epi_in_last(last_dosing_weight_kg(self), rate_mcg_min=delivered_rate * 60.0):
                    self._last_contraindicated_violation = True
            elif (
                key == "propofol"
                and not self._last_propofol_cv_violation
                and (self.toxicity.conduction_block >= 0.15 or self.toxicity.contractility_loss >= 0.15)
            ):
                self._note_last_propofol_exposure(
                    rate_mcg_kg_min=(
                        None if is_tci else delivered_rate * 60000.0 / last_dosing_weight_kg(self)
                    ),
                    target_ug_ml=(target if is_tci else None),
                )

    def _min_internal_rate(self, key: str, min_user_rate: float) -> float:
        if min_user_rate <= 0.0:
            return 0.0
        spec = get_drug_spec(key)
        if spec.rate_unit is not None and spec.internal_rate_unit is not None:
            return convert_rate(
                min_user_rate, spec.rate_unit, spec.internal_rate_unit,
                weight_kg=self.patient.weight,
            )
        return min_user_rate

    def infusion_delivered_since(
        self, key: str, start_time: float, *, min_user_rate: float = 0.0,
    ) -> bool:
        """Return True if positive drug infusion delivery occurred after start_time at >= min_user_rate."""
        spans = self._infusion_delivery_spans.get(key)
        if not spans:
            return False
        min_internal = self._min_internal_rate(key, min_user_rate)
        for _s, end_t, rate in spans:
            if end_t > start_time + 1e-9 and rate >= min_internal - 1e-12:
                return True
        return False

    def infusion_delivered_amount_since(
        self,
        key: str,
        start_time: float,
        *,
        min_user_rate: float = 0.0,
        include_tci: bool = False,
        min_tci_target: float = 0.0,
    ) -> float:
        """Return cumulative drug mass delivered after start_time in user bolus units."""
        spec = get_drug_spec(key)
        scale = max(1e-12, float(spec.bolus_model_scale))
        min_internal = self._min_internal_rate(key, min_user_rate)
        total_internal = 0.0
        for s_t, end_t, rate in self._infusion_delivery_spans.get(key, ()):
            if end_t > start_time + 1e-9 and rate >= min_internal - 1e-12:
                dt_overlap = end_t - max(s_t, start_time)
                if dt_overlap > 0.0:
                    total_internal += rate * dt_overlap
        if include_tci:
            for s_t, end_t, target, rate in self._tci_delivery_spans.get(key, ()):
                if end_t > start_time + 1e-9 and target >= min_tci_target - 1e-9:
                    dt_overlap = end_t - max(s_t, start_time)
                    if dt_overlap > 0.0:
                        total_internal += rate * dt_overlap
        return total_internal / scale

    def _record_tci_delivery(
        self, key: str, start_t: float, end_t: float, target: float, delivered_rate: float = 0.0,
    ) -> None:
        spans = self._tci_delivery_spans.get(key)
        if spans is None:
            self._tci_delivery_spans[key] = [(start_t, end_t, target, delivered_rate)]
        elif (
            abs(spans[-1][2] - target) <= 1e-9
            and abs(spans[-1][3] - delivered_rate) <= 1e-12
            and start_t <= spans[-1][1] + 1e-6
        ):
            spans[-1] = (spans[-1][0], max(spans[-1][1], end_t), target, delivered_rate)
        else:
            spans.append((start_t, end_t, target, delivered_rate))

    def tci_delivered_since(self, key: str, start_time: float, *, min_target: float = 0.0) -> bool:
        """Return True if positive TCI drug delivery occurred after start_time at target >= min_target."""
        for _s, end_t, target, _rate in self._tci_delivery_spans.get(key, ()):
            if end_t > start_time + 1e-9 and target >= min_target - 1e-9:
                return True
        return False

    def _rebuild_active_pk(self) -> None:
        """Rebuild active PK sets from current compartment mass, basal rates, and infusion rates."""
        active_all: set[int] = set()
        active_step: set[str] = set()
        rates = self.infusion_rates
        step_by_key = self._pk_step_by_key
        key_by_idx = self._pk_key_by_all_idx
        for idx, (model, is_simple) in enumerate(self._pk_all_entries):
            key = key_by_idx[idx]
            rate = rates.get(key, 0.0) if key is not None else 0.0
            if is_simple:
                s = model.state
                is_active = bool(rate or model.basal_input_rate or s.c1 or s.ce or s.c2 or s.c3)
            else:
                is_active = bool(rate or model.basal_input_rate or model._has_active_hemo_state())
            if is_active:
                active_all.add(idx)
                if key is not None and key in step_by_key:
                    active_step.add(key)
        self._active_pk_all = active_all
        self._active_pk_step = active_step

    @property
    def pk_nore(self) -> NorepinephrinePK:
        """Norepinephrine PK, which also takes a propofol clearance covariate."""
        return self._pk_nore

    def set_fgf(self, o2_l_min: float, air_l_min: float, n2o_l_min: float = 0.0):
        """Set fresh gas flows in L/min."""
        validated = tuple(
            (
                gas,
                f"fgf_{gas}",
                0.0 if flow <= 1e-9 else flow,
            )
            for gas, requested in (
                ("o2", o2_l_min),
                ("air", air_l_min),
                ("n2o", n2o_l_min),
            )
            for flow in (bounded_number(f"{gas} flow", requested, 0.0, 30.0, unit="L/min"),)
        )
        for gas, attr, flow in validated:
            if getattr(self.circuit, attr) != flow:
                self.actions.record(self.state.time, ACTION_FGF, label=gas, amount=flow)
            setattr(self.circuit, attr, flow)
        if getattr(self, "_initialized", True):
            drive = runtime_core.compute_ventilator_drive_demand(self)
            self.circuit.gas_supply.sync_draw_rates(
                o2_fgf=self.circuit.fgf_o2,
                air_fgf=self.circuit.fgf_air,
                n2o_fgf=self.circuit.fgf_n2o,
                drive_demand_l_min=drive,
                aux_o2_flow_l_min=self.one_lung.nondep_cpap_o2_flow_l_min,
            )
            self.state.vent_drive_gas_l_min = float(self.circuit.gas_supply.last_drive_gas_l_min)
            monitor_core.refresh_instant_alarms(self)

    def _combined_chest_wall_elastance_add(self, *, peep: float | None = None) -> float:
        """Combined additive chest-wall elastance (cmH2O/L at 60 kg PBW) from pneumoperitoneum and positioning (Trendelenburg, prone)."""
        peep_val = self.resp_mech.peep if peep is None else peep
        pneumo = self.pneumoperitoneum.chest_wall_elastance_add_for_peep(peep_val)
        trend = self.hemo.trend_elastance_add_for_peep(
            peep_val, bmi=self.patient.bmi, pneumo_elastance=pneumo,
        )
        return pneumo + trend

    def _combined_closing_pressure_add(self) -> float:
        """Combined additive dependent airway closing pressure (cmH2O) from pneumoperitoneum, positioning, and OLV."""
        return (
            self.pneumoperitoneum.closing_pressure_add_cmh2o
            + self.hemo.trend_closing_pressure_add_cmh2o
            + self.one_lung.dependent_closing_pressure_add
        )

    def _trend_lung_elastance_add(self, *, peep: float | None = None) -> float:
        """Additive PEEP-reversible lung elastance (cmH2O/L at 60 kg PBW) from Trendelenburg."""
        peep_val = self.resp_mech.peep if peep is None else peep
        pneumo = self.pneumoperitoneum.chest_wall_elastance_add_for_peep(peep_val)
        return self.hemo.trend_lung_elastance_add_for_peep(
            peep_val, bmi=self.patient.bmi, pneumo_elastance=pneumo,
        )

    def _trend_airway_opening_pressure_add(self) -> float:
        """Additive airway opening pressure (cmH2O) from head-down Trendelenburg airway closure."""
        return self.hemo.trend_airway_opening_pressure_add_cmh2o(
            self.pneumoperitoneum.iap_mmhg, bmi=self.patient.bmi,
        )

    def set_position(self, position: str):
        """Change patient position; venous return, mechanics, ICP, and VAE relief respond over seconds."""
        if not isinstance(position, str) or position not in POSITIONS:
            allowed = ", ".join(repr(p) for p in POSITIONS)
            raise ValueError(f"position must be one of {allowed}")
        if self.hemo.position == position:
            return
        self.hemo.position = position
        self.state.position = position
        self.embolism._durant_active = position == "left_lateral"
        if getattr(self, "_initialized", True):
            if self.embolism.vae_active or self.embolism.vae_air_ml > 0.0:
                self._sync_thoracic_crisis_state()
            if self.state.airway_mode == AirwayType.ETT and not self.airway_crisis.esophageal_intubation:
                self._sync_one_lung_state()
            else:
                self._sync_paused_respiratory_projection()
            if getattr(self, "_monitors_were_light", False):
                self._monitors_were_light = False
                monitor_core._resync_monitors_from_light(self, self.hemo.state)
            else:
                art_zero = projection_core.arterial_transducer_offset_mmhg(self)
                projection_core.apply_arterial_transducer_offset(
                    self.state, self.art_line.reading, art_zero,
                )
            monitor_core.refresh_instant_alarms(self)
        self.actions.record(self.state.time, ACTION_POSITION, label=position)

    def set_oxygen_supply_connected(self, connected: bool):
        """Connect or isolate the oxygen source feeding the flowmeter."""
        connected = _require_bool("connected", connected)
        o2 = self.circuit.gas_supply.o2
        if connected:
            if o2.pipeline_connected and o2.effective_pipeline_psig >= PIPELINE_LOW_PSIG:
                return
        elif not o2.pipeline_connected and not o2.cylinder_valve_open:
            return
        self.circuit.oxygen_supply_connected = connected
        self._sync_paused_respiratory_projection()
        self.actions.record(
            self.state.time,
            ACTION_OXYGEN_SUPPLY,
            label="connected" if connected else "disconnected",
        )

    def _record_o2_pipeline_change(self, src) -> None:
        pipe_ok = src.pipeline_connected and src.effective_pipeline_psig >= FAILSAFE_CUTOFF_PSIG
        self.actions.record(
            self.state.time,
            ACTION_OXYGEN_SUPPLY,
            label="pipeline_connected" if pipe_ok else "pipeline_disconnected",
            amount=src.effective_pipeline_psig,
        )

    def set_pipeline_connected(self, gas: str, connected: bool, *, pressure_psig: float | None = None):
        """Connect or disconnect a wall gas pipeline ('o2', 'air', or 'n2o')."""
        src = self.circuit.gas_supply.source(gas)
        connected = _require_bool("connected", connected)
        prev_connected = src.pipeline_connected
        prev_psig = src.effective_pipeline_psig
        src.set_pipeline(connected, pressure_psig=pressure_psig)
        self._sync_paused_respiratory_projection()
        if src.gas == "o2" and (
            src.pipeline_connected != prev_connected
            or abs(src.effective_pipeline_psig - prev_psig) > 1e-9
        ):
            self._record_o2_pipeline_change(src)

    def set_pipeline_pressure(self, gas: str, pressure_psig: float):
        """Set a wall pipeline gauge pressure (0-100 psig) for partial or complete supply drops."""
        src = self.circuit.gas_supply.source(gas)
        prev_psig = src.effective_pipeline_psig
        src.set_pipeline_pressure(pressure_psig)
        self._sync_paused_respiratory_projection()
        if src.gas == "o2" and abs(src.effective_pipeline_psig - prev_psig) > 1e-9:
            self._record_o2_pipeline_change(src)

    def set_cylinder_valve(self, gas: str, open_: bool):
        """Open or close a backup E-cylinder valve ('o2', 'air', or 'n2o')."""
        src = self.circuit.gas_supply.source(gas)
        open_ = _require_bool("open_", open_)
        if src.cylinder_valve_open == open_:
            return
        src.set_cylinder_valve(open_)
        self._sync_paused_respiratory_projection()
        if src.gas == "o2":
            self.actions.record(
                self.state.time,
                ACTION_OXYGEN_SUPPLY,
                label="cylinder_open" if open_ else "cylinder_closed",
                amount=src.cylinder_pressure_psig,
            )

    def replace_cylinder(self, gas: str, fraction: float = 1.0):
        """Swap a backup E-cylinder with a full (or partially filled) tank."""
        src = self.circuit.gas_supply.source(gas)
        src.replace_cylinder(fraction)
        self._sync_paused_respiratory_projection()
        if src.gas == "o2":
            self.actions.record(
                self.state.time,
                ACTION_OXYGEN_SUPPLY,
                label="cylinder_replaced",
                amount=src.cylinder_pressure_psig,
            )

    def set_ventilator_drive_gas(self, mode: str):
        """Select ventilator drive-gas configuration ('o2', 'o2_only', 'air', or 'electric')."""
        self.circuit.gas_supply.set_drive_gas_mode(mode)
        self._sync_paused_respiratory_projection()

    def set_vaporizer(self, percent: float):
        """Set the sevoflurane vaporizer dial (%); it stays off when sevoflurane is disabled."""
        pct = bounded_number("vaporizer setting", percent, 0.0, 8.0, unit="%")
        pct = 0.0 if pct <= 1e-6 else pct
        if not self.config.sevoflurane_enabled:
            return
        prev_setting = self.vaporizer.state.setting
        prev_on = self.vaporizer.state.is_on
        self.vaporizer.set_concentration(pct)
        self.circuit.vaporizer_on = self.vaporizer.state.is_on
        self.circuit.vaporizer_setting = self.vaporizer.state.setting if self.circuit.vaporizer_on else 0.0
        if getattr(self, "_initialized", True):
            monitor_core.refresh_instant_alarms(self)
        if prev_setting != self.vaporizer.state.setting or prev_on != self.vaporizer.state.is_on:
            self.actions.record(
                self.state.time,
                ACTION_VAPORIZER,
                label="Sevoflurane",
                amount=self.vaporizer.state.setting,
            )

    def give_fluid(self, volume_ml: float):
        """Queue a crystalloid bolus at 150 mL/min."""
        self._queue_infusion(volume_ml, self.fluid_infusion_rate_ml_min, hematocrit=0.0)

    def give_plasmalyte(self, volume_ml: float = 500.0):
        """Queue Plasma-Lyte A / 148 (acetate/gluconate balanced crystalloid) at the crystalloid rate."""
        self._queue_infusion(volume_ml, self.fluid_infusion_rate_ml_min, hematocrit=0.0, label="plasmalyte")

    def give_saline(self, volume_ml: float):
        """Queue 0.9% saline at the crystalloid infusion rate."""
        self._queue_infusion(volume_ml, self.fluid_infusion_rate_ml_min, hematocrit=0.0, label="saline")

    def give_d5w(self, volume_ml: float = 250.0):
        """Queue 5% dextrose in water (50 g/L) at the crystalloid infusion rate."""
        self._queue_infusion(volume_ml, self.fluid_infusion_rate_ml_min, hematocrit=0.0, label="d5w")

    def give_d10w(self, volume_ml: float = 100.0):
        """Queue 10% dextrose in water (100 g/L) at 50 mL/min."""
        self._queue_infusion(volume_ml, 50.0, hematocrit=0.0, label="d10w")

    def give_d50w(self, volume_ml: float = 50.0):
        """Queue 50% dextrose in water (500 g/L; 50 mL = 25 g) as a 25 mL/min IV push."""
        self._queue_infusion(volume_ml, 25.0, hematocrit=0.0, label="d50w")

    def _sync_electrolyte_bolus(self, label: str, amount: float) -> None:
        cor_ph = projection_core.regional_arterial_gases(self, "coronary")[3]
        self.hemo.sync_electrolyte_effects(cor_ph)
        self.hemo.invalidate_state_cache()
        self._sync_cardiac_state()
        projection_core.sync_neuromuscular_state(self)
        self.actions.record(self.state.time, ACTION_DRUG_BOLUS, label=label, amount=amount)

    def give_calcium_chloride(self, mg: float):
        """Give calcium chloride dihydrate; 1 g contains 6.8 mmol calcium."""
        dose = bounded_number("calcium chloride dose", mg, 0.0, 10000.0, unit="mg")
        if dose == 0.0:
            raise ValueError("calcium chloride dose must be greater than zero")
        circulation = self.hemo.circulation_fraction()
        fluids = self.hemo.fluids
        fluids.give_calcium_chloride(dose * 0.0068, circulation=circulation, bolus_push_s=90.0)
        self.state.chloride = float(fluids.arterial_chloride)
        upper_ph = projection_core.regional_arterial_gases(self, "upper")[3]
        self.state.ionized_calcium = float(fluids.arterial_ionized_calcium(upper_ph))
        self._sync_electrolyte_bolus("calcium_chloride", dose)

    def give_magnesium_sulfate(self, grams: float):
        """Give IV magnesium sulfate heptahydrate; 1 g contains 4.057 mmol Mg2+."""
        dose_g = bounded_number("magnesium sulfate dose", grams, 0.0, 30.0, unit="g")
        if dose_g <= 0.0:
            raise ValueError("magnesium sulfate dose must be greater than zero")
        circulation = self.hemo.circulation_fraction()
        fluids = self.hemo.fluids
        fluids.give_magnesium_sulfate(dose_g * 4.05729, circulation=circulation, bolus_push_s=120.0)
        self.state.magnesium = float(fluids.arterial_magnesium)
        self._sync_electrolyte_bolus("magnesium_sulfate", dose_g)

    def set_magnesium_infusion(self, g_hr: float):
        """Set continuous IV magnesium sulfate infusion rate in g/hr (0 to 10 g/hr)."""
        val = bounded_number("magnesium infusion", g_hr, 0.0, 10.0, unit="g/hr")
        new_rate = 0.0 if val <= 1e-9 else val
        if abs(new_rate - self.magnesium_infusion_g_hr) <= 1e-12:
            return
        self.magnesium_infusion_g_hr = new_rate
        self.actions.record(self.state.time, ACTION_MAGNESIUM_INFUSION, amount=self.magnesium_infusion_g_hr)

    def give_albuterol(self, puffs: float = 4.0):
        """Deliver inhaled MDI albuterol (90 mcg/puff, default 4 puffs; Dhand 1996)."""
        dose_puffs = bounded_number("albuterol dose", puffs, 0.0, 32.0, unit="puffs")
        if dose_puffs <= 0.0:
            raise ValueError("albuterol dose must be greater than zero")
        # Aerosol delivery requires a connected airway interface, patent conducting tract, and inspiratory airflow.
        airway_mode = self.state.airway_mode
        if projection_core.is_esophageal_intubation(self) or airway_mode == AirwayType.NONE:
            delivery_eff = 0.0
        else:
            seal_factor = (
                projection_core.effective_mask_seal(self)
                if airway_mode == AirwayType.MASK
                else 1.0
            )
            if projection_core.is_infraglottic_airway(self):
                patency = clamp01(self.airway_status.patency)
            elif airway_mode == AirwayType.SGA:
                patency = min(clamp01(self.airway_status.patency), clamp01(1.0 - self.state.laryngospasm))
            else:
                patency = min(
                    clamp01(self.airway_status.patency),
                    clamp01(1.0 - self.state.airway_obstruction),
                    clamp01(1.0 - self.state.laryngospasm),
                )
            assisted = projection_core.assisted_positive_pressure(self)
            spont_active = (
                not self.resp.state.apnea
                and self.resp.state.rr > 0.1
                and self.resp.state.vt > 20.0
            )
            if not assisted and not spont_active:
                vent_factor = 0.0
            else:
                eff_flow = max(
                    max(0.0, float(self.resp.state.va)),
                    max(0.0, float(self.state.mv)) * 0.7,
                )
                circuit_has_gas = (
                    self.circuit.reservoir_volume > 1e-3 or self.circuit.fgf_total() > 1e-3
                )
                if eff_flow <= 1e-4 and assisted and circuit_has_gas and not self.vent._attempted_breath:
                    if (
                        self.bag_mask_active
                        and self.bag_mask_rr >= MIN_DELIVERABLE_RR
                        and self.bag_mask_vt * 1000.0 >= MIN_DELIVERABLE_TV_ML
                    ):
                        eff_flow = self.bag_mask_rr * self.bag_mask_vt * 0.7
                    elif (
                        projection_core.ventilator_delivers_positive_pressure(self)
                        and self.vent.settings.rr >= MIN_DELIVERABLE_RR
                    ):
                        vset = self.vent.settings
                        if vset.mode in VOLUME_TARGETED:
                            vt_est_l = vset.tv / 1000.0
                        else:
                            vt_est_l = max(0.0, vset.p_insp) * self.resp_mech.compliance
                        eff_flow = vset.rr * vt_est_l * 0.7
                vent_factor = clamp01(eff_flow / 1.5)
            delivery_eff = seal_factor * patency * vent_factor
        self.pk_albuterol.deliver_puffs(dose_puffs, delivery_efficiency=delivery_eff)
        self.actions.record(self.state.time, ACTION_DRUG_BOLUS, label="albuterol", amount=dose_puffs)

    def give_sodium_bicarbonate(self, meq: float = 50.0):
        """Queue 8.4% sodium bicarbonate (1 mEq/mL; 50 mEq = 50 mL) as a 100 mL/min IV push."""
        dose = bounded_number("sodium bicarbonate dose", meq, 0.0, 500.0, unit="mEq")
        if dose <= 0.0:
            raise ValueError("sodium bicarbonate dose must be greater than zero")
        self._queue_infusion(dose, 100.0, hematocrit=0.0, label="bicarbonate", record_action=False)
        self.actions.record(self.state.time, ACTION_DRUG_BOLUS, label="sodium_bicarbonate", amount=dose)

    def give_blood(
        self,
        volume_ml: float = 300.0,
        hematocrit: float = 0.55,
    ):
        """Queue packed red cells at 75 mL/min (standard 21-day SAGM composition)."""
        hct = bounded_number("blood hematocrit", hematocrit, 0.01, MAX_HEMATOCRIT)
        self._queue_infusion(
            volume_ml,
            self.blood_infusion_rate_ml_min,
            hematocrit=hct,
            label="blood",
        )

    def give_ffp(self, volume_ml: float = 250.0):
        """Queue fresh frozen plasma (1 unit ~= 250 mL) with citrate and clotting factors."""
        self._queue_infusion(
            volume_ml,
            self.blood_infusion_rate_ml_min,
            hematocrit=0.0,
            retention_fraction=self.hemo.config.colloid_retention_fraction,
            label="ffp",
        )

    def give_platelets(self, volume_ml: float = 250.0):
        """Queue apheresis platelets (1 adult dose ~= 250 mL plasma + platelets)."""
        self._queue_infusion(
            volume_ml,
            self.blood_infusion_rate_ml_min,
            hematocrit=0.0,
            retention_fraction=self.hemo.config.colloid_retention_fraction,
            label="platelets",
        )

    def give_cryoprecipitate(self, volume_ml: float = 100.0):
        """Queue cryoprecipitate (1 adult 10-unit pool ~= 100 mL, ~1.8 g fibrinogen)."""
        self._queue_infusion(
            volume_ml,
            self.blood_infusion_rate_ml_min,
            hematocrit=0.0,
            retention_fraction=self.hemo.config.colloid_retention_fraction,
            label="cryoprecipitate",
        )

    def give_albumin(self, volume_ml: float):
        """Queue albumin, which stays intravascular longer than crystalloid."""
        self._queue_infusion(
            volume_ml,
            self.fluid_infusion_rate_ml_min,
            hematocrit=0.0,
            retention_fraction=self.hemo.config.colloid_retention_fraction,
            label="colloid",
        )

    def give_lipid_emulsion(self, volume_ml: float):
        """Give 20% lipid over 2.5 minutes; continued infusion is set separately."""
        volume = bounded_number("lipid volume", volume_ml, 0.0, 3000.0, unit="mL")
        if volume <= 0:
            raise ValueError("Lipid volume must be positive")
        self._queue_infusion(volume, volume / 2.5, hematocrit=0.0,
                             retention_fraction=0.25, label="lipid")

    def set_lipid_infusion(self, ml_min: float):
        val = bounded_number("lipid infusion", ml_min, 0.0, 200.0, unit="mL/min")
        new_rate = 0.0 if val <= 1e-9 else val
        if abs(new_rate - self.lipid_infusion_ml_min) <= 1e-12:
            return
        self.lipid_infusion_ml_min = new_rate
        self.actions.record(self.state.time, ACTION_LIPID_INFUSION, amount=self.lipid_infusion_ml_min)

    def _queue_infusion(
        self,
        volume_ml: float,
        rate_ml_min: float,
        hematocrit: float,
        retention_fraction: float | None = None,
        label: str = "crystalloid",
        *,
        record_action: bool = True,
    ):
        volume_ml = bounded_number(f"{label} volume", volume_ml, 0.0, 10000.0, unit="mL")
        if volume_ml == 0.0 or rate_ml_min <= 0.0:
            return
        self.pending_infusions.append(
            PendingInfusion(
                remaining_ml=volume_ml,
                rate_ml_min=rate_ml_min,
                hematocrit=hematocrit,
                retention_fraction=retention_fraction,
                label=label,
                ordered_at=self.state.time,
            )
        )
        if record_action:
            self.actions.record(self.state.time, ACTION_FLUID, label=label, amount=volume_ml)

    def give_drug_bolus(self, drug_name: str, amount: float):
        """Give a hand bolus in the drug's registry unit; it adds dose / V1 to C1 (or the distal cardiac transit pool for central-line adenosine).

        Population TCI pump models omit it. Sugammadex goes to the TOF model for binding.
        """
        if not isinstance(drug_name, str):
            raise ValueError(f"Unknown bolus drug: {drug_name!r}")
        amount = finite_number("bolus amount", amount)
        if amount < 0.0:
            raise ValueError("bolus amount must not be negative")

        if drug_name.strip().casefold() == "sugammadex":
            amount = bounded_number("sugammadex bolus amount", amount, 0.0, 10000.0, unit="mg")
            if amount <= 1e-9:
                return
            self._activate_pk_index(self._sug_all_idx)
            self._activate_pk_index(self._cplx_all_idx)
            self.tof_pd.give_sugammadex(amount)
            self.actions.record(
                self.state.time, ACTION_DRUG_BOLUS, label="sugammadex", amount=amount
            )
            return

        spec = resolve_bolus_drug(drug_name)
        if not spec.allow_bolus:
            raise ValueError(f"{spec.generic_name} has no bolus control")
        amount = bounded_number(
            f"{spec.key} bolus amount", amount, 0.0, 10.0 * spec.max_bolus, unit=spec.bolus_unit,
        )
        if amount <= 1e-9:
            return
        model = self.pk[spec.key]
        dose = amount * spec.bolus_model_scale
        if spec.key == "adenosine" and isinstance(model, AdenosinePK) and self.config.central_line_enabled:
            model.give_central_bolus(dose)
        else:
            model.state.c1 += dose / model.v1
        if spec.key == "epi" and amount >= 1e-6:
            self._intravascular_epidural_epi_active = False
        if spec.key == "dantrolene":
            self._dantrolene_given_mg += amount
        elif spec.key == "txa":
            self._txa_bolus_mg += amount
            self._sync_coagulation_now()
        if spec.key in ("roc", "succinylcholine"):
            from .clinical_actions import note_nmba_administration

            note_nmba_administration(self)
        if spec.key == "succinylcholine":
            circ_sux = self.hemo.circulation_fraction()
            if circ_sux > 0.0:
                self._inter_sux_c1 = max(
                    0.0,
                    commit_arterial_step(self._inter_sux_c1, self._last_inter_sux_c1, model.state.c1, circ_sux),
                )
                self._last_inter_sux_c1 = model.state.c1
                if model.state.c1 > 0.01:
                    self._last_succinylcholine_time = self.state.time
        elif spec.key == "neostigmine":
            if (
                self._unopposed_neo_since is None
                and self.hemo._vagal_block < 0.15
                and self._pk_atropine.state.c1 < 0.5
                and self.pk.peek("glyco").state.c1 < 0.5
            ):
                self._unopposed_neo_since = self.state.time
            if self.hemo.circulation_fraction() > 0.0:
                sux_pk = self._pk_succinylcholine
                if isinstance(sux_pk, SuccinylcholinePK):
                    circ_neo = self.hemo.circulation_fraction()
                    self._inter_neo_c1 = max(
                        0.0,
                        commit_arterial_step(self._inter_neo_c1, self._last_inter_neo_c1, model.state.c1, circ_neo),
                    )
                    self._inter_neo_ce_nmj = max(
                        0.0,
                        commit_arterial_step(
                            self._inter_neo_ce_nmj, self._last_inter_neo_ce_nmj, model.state.ce_nmj, circ_neo,
                        ),
                    )
                    self._last_inter_neo_c1 = model.state.c1
                    self._last_inter_neo_ce_nmj = model.state.ce_nmj
                    sux_pk.update_neostigmine(self._inter_neo_c1, self._inter_neo_ce_nmj)
                    self._applied_inter_neo_c1 = self._inter_neo_c1
                    self._applied_inter_neo_ce_nmj = self._inter_neo_ce_nmj
        elif spec.key in ("glyco", "atropine"):
            if (
                self.hemo._vagal_block >= 0.15
                or self._pk_atropine.state.c1 >= 0.5
                or self.pk.peek("glyco").state.c1 >= 0.5
            ):
                self._unopposed_neo_since = None
        if spec.key in ("heparin", "protamine"):
            circ = self.hemo.circulation_fraction()
            was_prot_rxn = self.event_active("protamine_reaction")
            if spec.key == "protamine":
                self.coagulation.record_protamine_bolus(dose, model.v1, circulation=circ)
            self._sync_coagulation_now(circulation=circ)
            if not was_prot_rxn and self.event_active("protamine_reaction"):
                self.actions.record(self.state.time, ACTION_EVENT_START, label="protamine_reaction")
            coag_st = self.coagulation.state
            self.hemo._protamine_svr_factor = coag_st.protamine_svr_factor
            self.hemo._protamine_venous_pool_frac = coag_st.protamine_venous_pool_frac
            self.hemo._protamine_pvr_factor = coag_st.protamine_pvr_factor
            self._sync_pulmonary_pressures()
            self._sync_cardiac_state()
        elif spec.key == "insulin":
            self.glucose.sync_exogenous_insulin(
                model.state.c1,
                circulation=self.hemo.circulation_fraction(),
            )
        elif spec.key == "methylene_blue":
            self.methemoglobin.record_methylene_blue_dose(
                dose, circulation=self.hemo.circulation_fraction(),
            )
            monitor_core.refresh_instant_alarms(self)
        projection_core.sync_pk_state(self)
        self.sync_active_tci_from_pk(spec.key)
        if self.event_active("last_crisis"):
            from .clinical_actions import (
                LAST_CONTRAINDICATED_DRUGS,
                is_high_dose_epi_in_last,
            )

            if spec.key == "propofol":
                self._note_last_propofol_exposure(bolus_mg=amount)
            elif spec.key in LAST_CONTRAINDICATED_DRUGS:
                self._last_contraindicated_violation = True
            elif spec.key == "epi" and is_high_dose_epi_in_last(last_dosing_weight_kg(self), bolus_mcg=amount):
                self._last_contraindicated_violation = True
        self.actions.record(
            self.state.time, ACTION_DRUG_BOLUS, label=spec.key, amount=amount
        )

    def _note_last_propofol_exposure(
        self,
        *,
        bolus_mg: float | None = None,
        rate_mcg_kg_min: float | None = None,
        target_ug_ml: float | None = None,
    ) -> None:
        """Record large-dose propofol given during active LAST cardiovascular compromise."""
        if not self.event_active("last_crisis"):
            return
        if not (self.toxicity.conduction_block >= 0.15 or self.toxicity.contractility_loss >= 0.15):
            return
        if is_large_propofol_in_last(
            self,
            bolus_mg=bolus_mg,
            rate_mcg_kg_min=rate_mcg_kg_min,
            target_ug_ml=target_ug_ml,
        ):
            self._last_propofol_cv_violation = True

    def event_active(self, name: str) -> bool:
        """Return whether a clinical event is running."""
        check = _EVENT_ACTIVE_CHECKS.get(name)
        if check is None:
            raise ValueError(f"Unknown clinical event: {name!r}")
        return bool(check(self))

    def _log_event(self, name: str, active: bool, amount: float = 0.0):
        """Log a clinical event transition before it is applied."""
        if self.event_active(name) != active:
            action = ACTION_EVENT_START if active else ACTION_EVENT_STOP
            self.actions.record(self.state.time, action, label=name, amount=amount)

    def start_hemorrhage(self, rate_ml_min: float = 500.0):
        rate_ml_min = bounded_number("rate_ml_min", rate_ml_min, 0.0, 5000.0, unit="mL/min")
        if rate_ml_min < 1e-6:
            raise ValueError("rate_ml_min must be at least 1e-6 mL/min")
        self.hemorrhage_rate_ml_min = rate_ml_min
        self._log_event("hemorrhage", True, amount=rate_ml_min)
        self.active_hemorrhage = True

    def stop_hemorrhage(self):
        self._log_event("hemorrhage", False)
        self.active_hemorrhage = False

    def start_anaphylaxis(self):
        self._log_event("anaphylaxis", True)
        self.anaphylaxis.active = True

    def stop_anaphylaxis(self):
        self._log_event("anaphylaxis", False)
        self.anaphylaxis.active = False

    def start_sepsis(self):
        self._log_event("sepsis", True)
        self.sepsis.active = True

    def stop_sepsis(self):
        self._log_event("sepsis", False)
        self.sepsis.active = False

    def _clear_absorbed_epi_hemo(self) -> None:
        """Clear residual epinephrine hemodynamic lags once all epinephrine sources are zero."""
        if (
            self.pk.peek("epi").state.ce <= 1e-9
            and self.glucose.state.hypoglycemic_epi_ng_ml <= 1e-9
            and self.neuraxial.absorbed_epi_ng_ml <= 1e-9
        ):
            self.hemo.reset_epinephrine_lags()

    def _total_peep_for_hemo(self) -> float:
        """Total airway PEEP seen by pulmonary vasculature (zero when disconnected or esophageal)."""
        if not projection_core.circuit_connected(self) or projection_core.is_esophageal_intubation(self):
            return 0.0
        return self.resp_mech.peep + self.vent.monitors.auto_peep

    def _clear_crisis_induced_arrhythmia(self, *, force: bool = False) -> None:
        """Restore sinus rhythm when tearing down a crisis that precipitated VT/VF/asystole."""
        if self.extracorporeal.state.cardioplegia_arrest:
            return
        if force or self._crisis_induced_arrhythmia or self.hemo._toxic_asystole:
            self.arrhythmias.reset()
        if (
            self.hemo.rhythm_type in (RhythmType.VTACH, RhythmType.VFIB, RhythmType.ASYSTOLE)
            and (force or self._crisis_induced_arrhythmia or self.hemo._toxic_asystole)
        ):
            self.hemo.rhythm_type = RhythmType.SINUS
            self.defibrillator.waiting_for_r = False
            self.cardiac_cycle.clear_rate_history()
            self.hemo._toxic_asystole = False
            self.hemo._silent_arrest_s = 0.0
            self.hemo._asystole_recovery_s = 0.0
            self._crisis_induced_arrhythmia = False
            self._pulseless_s = 0.0
            self.state.cardiac_arrest = False
            self.state.arrest_reason = ""

    def _refresh_hemo_instant_effects(self) -> None:
        """Re-evaluate instantaneous hemodynamic caches (dt=0) using full blockade and crisis scaling."""
        if not getattr(self, "_initialized", True):
            return
        projection_core.sync_pk_state(self)
        state = self.state
        ecmo = self.extracorporeal
        ecmo_art_flow = ecmo.state.blood_flow_l_min if ecmo.is_arterial_support else 0.0
        ecmo_ven_drain = (
            ecmo.state.venous_drainage_l_min
            if ecmo.is_cpb
            else (ecmo_art_flow if ecmo.is_va else None)
        )
        resp_state = self.resp.state
        _, hemo_pao2, hemo_paco2, _ = projection_core.regional_arterial_gases(self, "upper")
        hemo_sao2, _, _, hemo_ph_37 = projection_core.regional_arterial_gases(self, "coronary")
        hemo_ph = hemo_ph_37 + (resp_state.ph - resp_state.ph_37)
        pit_now = projection_core.compute_pit_estimate(self, 0.0, smoothed=True)
        total_peep = self._total_peep_for_hemo()
        if self._has_active_stimulus():
            self._tol_current = projection_core.stimulus_tolerance(self)
            state.tol = float(self._tol_current)
            dist_eff = runtime_core.stimulus_effects(self, 0.0)
            dist_hr, dist_sv, dist_svr = dist_eff.hr, dist_eff.sv, dist_eff.svr
        else:
            dist_hr = dist_sv = dist_svr = 0.0
        nal_dr = projection_core.naloxone_dose_ratio(self)
        inv_dr = 1.0 / nal_dr if nal_dr > 1.0 else 1.0
        hemo_remi_cp = state.remi_cp * inv_dr
        hemo_slow_opioid = opioid_equivalent(
            0.0,
            state.fentanyl_ce * inv_dr,
            state.morphine_ce * inv_dr,
            state.hydromorphone_ce * inv_dr,
        )
        hypo_epi = self.glucose.state.hypoglycemic_epi_ng_ml * self.hemo.circulation_fraction()
        hypo_epi_cv = hypo_epi * (1.0 - 0.65 * clamp01(self.thermal.metabolic_depth_index))
        remi_thermo_eff = hill_function(state.opioid_ce, self.resp.c50_remi, self.resp.gamma_remi)
        dex_vc_shift = dex_vasoconstriction_shift_c(self._pk_dexmedetomidine.state.ce_response)
        vc_threshold_c = self.thermal.vasoconstriction_threshold(
            remi_thermo_eff,
            self.neuraxial.vasoconst_threshold_shift_c,
            sepsis_severity=self.sepsis.severity,
            dex_vc_shift_c=dex_vc_shift,
        )
        runtime_core.step_hemodynamics_from_engine(
            self,
            0.0,
            pit=pit_now,
            dist_hr=dist_hr,
            dist_sv=dist_sv,
            dist_svr=dist_svr,
            pace_discomfort=self.pacemaker.status.discomfort_stress,
            mac_sevo=self.pk_sevo.state.p_art * 100.0 / self.pk_sevo.mac_age,
            mac_n2o=self.pk_n2o.state.p_art * 100.0 / self.pk_n2o.mac_age,
            hypo_epi_cv=hypo_epi_cv,
            total_peep=total_peep,
            ecmo_art_flow=ecmo_art_flow,
            ecmo_ven_drain=ecmo_ven_drain,
            hemo_paco2=hemo_paco2,
            hemo_pao2=hemo_pao2,
            hemo_sao2=hemo_sao2,
            hemo_ph=hemo_ph,
            hemo_ph_37=hemo_ph_37,
            vc_threshold_c=vc_threshold_c,
            nal_dr=nal_dr,
            hemo_remi_cp=hemo_remi_cp,
            hemo_slow_opioid=hemo_slow_opioid,
            shivering=self.thermal.shiver_level,
        )

    def _paused_et_scale(self, sealed: bool, sampling_ok: bool) -> float:
        """End-tidal gas scaling factor for paused respiratory and cardiac projections."""
        if not sealed or not sampling_ok:
            return 0.0
        if self.state.airway_mode == AirwayType.MASK:
            return clamp01((projection_core.effective_mask_seal(self) - 0.05) / 0.10)
        return 1.0

    def _sync_paused_consciousness_and_resp(self) -> None:
        """Re-project paused LOC, BIS, airway tone, and instantaneous respiratory observables."""
        if not getattr(self, "_initialized", True):
            return
        state = self.state
        (prop_bis, adjunct_bis, eto_bis, midaz_bis, remim_bis), loc_val, tol_val = (
            projection_core.depth_monitor_inputs(self, state.mac_sevo)
        )
        state.loc = float(loc_val)
        self._tol_current = float(tol_val)
        state.tol = float(tol_val)
        eff_cortical = clamp01(self.cerebral.cortical_function * (1.0 - 0.55 * self.neuraxial.unconsciousness))
        self.bis.sync_cortical_function(eff_cortical)
        bis_val = self.bis.step(
            0.0,
            prop_bis,
            mac_sevo=state.mac_sevo,
            cortical_function=eff_cortical,
            ce_ketamine=state.ketamine_ce,
            ce_opioid=state.opioid_ce,
            temp_c=state.temp_c,
            disturbance_bis=runtime_core.stimulus_effects(self, 0.0).bis,
            ce_adjunct=adjunct_bis,
            ce_etomidate=eto_bis,
            ce_midazolam=midaz_bis,
            ce_remimazolam=remim_bis,
            ce_dex=state.dexmedetomidine_ce,
        )
        state.bis = float(bis_val)
        self.smooth_bis = float(bis_val)
        self._bis_noise = 0.0
        state.display_bis = float(clamp(bis_val, 0.0, 100.0))
        runtime_core.update_airway_complications(self, 0.0)
        self._sync_paused_respiratory_projection(update_airway=False)

    def _sync_paused_respiratory_projection(self, *, update_airway: bool = True) -> None:
        """Re-project paused respiratory, airway, ventilator, and drive-gas telemetry consistently."""
        if not getattr(self, "_initialized", True):
            return
        vent_on = projection_core.ventilator_active(self)
        connected = projection_core.circuit_connected(self)
        esophageal = projection_core.is_esophageal_intubation(self)
        vent_active = connected and vent_on
        bag_active = self.bag_mask_active and connected and not vent_active
        next_source: str | None = (
            "vent" if vent_active else ("bag" if bag_active else ("spontaneous" if connected else None))
        )
        active_lung = self.airway_crisis.esophageal_mech if esophageal else self.resp_mech
        prev_peep = active_lung.peep
        peep_rebased = False

        def _paused_target_peep(source: str | None) -> float:
            self.vent._spontaneous_peep = self._apl_pressure if (connected and not self.vent.is_on) else 0.0
            if source is None or (source == "vent" and self.vent._peep_collapsed):
                return 0.0
            return self.vent.settings.peep if source == "vent" else self.vent._spontaneous_peep

        if next_source != self.vent._source:
            self.vent._spontaneous_peep = self._apl_pressure if (connected and not self.vent.is_on) else 0.0
            if self.vent.has_measured_breath or self.vent._breath is not None or next_source is None:
                self.vent._switch(next_source, active_lung)
            else:
                bellows_now = self.circuit.bellows_fraction
                avail_vol = self.circuit.reservoir_volume / self.resp._btps_to_stpd
                self.vent._peep_collapsed = next_source == "vent" and bellows_now <= 0.05 and avail_vol < 1.5
                target_peep = _paused_target_peep(next_source)
                self.vent._rebase(active_lung, target_peep)
                self.vent.monitors.peep = target_peep
                if not self.vent.inspiring:
                    self.vent.paw = target_peep
                peep_rebased = True
        elif not self.running and next_source is not None and not self.vent.inspiring:
            target_peep = _paused_target_peep(next_source)
            if (
                abs(target_peep - (self.vent._baseline or 0.0)) > 1e-6
                or abs(active_lung._transmitted_peep(target_peep) - (self.vent._eff_baseline or 0.0)) > 1e-6
            ):
                self.vent._rebase(active_lung, target_peep)
                self.vent.monitors.peep = target_peep
                self.vent.paw = target_peep
                peep_rebased = True
        if abs(active_lung.peep - prev_peep) > 1e-6:
            peep_rebased = True
        if (self.one_lung.is_active or self.one_lung.has_residual_state) and not getattr(self, "_in_one_lung_sync", False):
            self._sync_one_lung_state(sync_projection=False)
        if (
            self.pneumoperitoneum.iap_mmhg > 1e-6
            or self.hemo.trendelenburg_level > 1e-6
            or self.aeration.chest_wall_elastance_add > 1e-9
            or self.aeration.lung_elastance_add > 1e-9
            or self.aeration.closing_pressure_add > 1e-9
            or self.aeration.airway_opening_pressure_add > 1e-9
        ):
            new_elast = self._combined_chest_wall_elastance_add()
            new_lung_elast = self._trend_lung_elastance_add()
            self.aeration.closing_pressure_add = self._combined_closing_pressure_add()
            self.aeration.airway_opening_pressure_add = self._trend_airway_opening_pressure_add()
            if (
                abs(new_elast - self.aeration.chest_wall_elastance_add) > 1e-9
                or abs(new_lung_elast - self.aeration.lung_elastance_add) > 1e-9
            ):
                self.aeration.chest_wall_elastance_add = new_elast
                self.aeration.lung_elastance_add = new_lung_elast
                self._sync_resp_mech_after_aeration_jump()
        if peep_rebased and not self.running and not esophageal:
            self._sync_pulmonary_pressures()
            self.state.cvp = self.state.display_cvp = float(self.hemo.state.venous_pressure)
        drive = runtime_core.compute_ventilator_drive_demand(
            self, vent_on=vent_on, connected_circuit=connected,
        )
        self.circuit.gas_supply.sync_draw_rates(
            o2_fgf=self.circuit.fgf_o2,
            air_fgf=self.circuit.fgf_air,
            n2o_fgf=self.circuit.fgf_n2o,
            drive_demand_l_min=drive,
            aux_o2_flow_l_min=self.one_lung.nondep_cpap_o2_flow_l_min,
        )
        self.state.vent_drive_gas_l_min = float(self.circuit.gas_supply.last_drive_gas_l_min)
        projection_core.sync_inspired_gas(self)
        state = self.state
        sampling_ok = monitor_core._capno_sampling_possible(self)
        preserve_et_gases = (
            not esophageal and sampling_ok and self.etco2_readout.gas_valid
        )
        saved_et_gases = (state.et_o2, state.et_sevo, state.et_n2o, state.et_mac) if preserve_et_gases else None
        projection_core.sync_inhaled_agents(self)
        if update_airway:
            runtime_core.update_airway_complications(self, 0.0)
        hemo_state = self.hemo.state
        resp_state = projection_core.step_respiration(self, 0.0, hemo_state.co)
        pit_est = projection_core.compute_pit_estimate(self, 0.0, smoothed=True)
        snapshot = projection_core.build_snapshot_from_models(self, hemo_state, resp_state, pit_estimate=pit_est)
        state.rr = float(snapshot.rr_display)
        state.vt = float(snapshot.vt_display_ml)
        state.mv = float(snapshot.mv_display_l_min)
        state.va = float(resp_state.va)
        state.apnea = bool(resp_state.apnea)
        state.pit = float(snapshot.pit_estimate)
        if not self.running:
            state.paw = float(snapshot.paw_display)
            state.flow = float(snapshot.flow_display)
            state.volume = float(snapshot.volume_display)
            self.airway_sensor.seed(state.paw, state.flow, state.volume)
        if not vent_on and not self.bag_mask_active and not self.vent.manual_breath_active:
            apl_paw = float(self._apl_pressure * projection_core.mask_seal_factor(self)) if connected else 0.0
            state.paw_peak = apl_paw
            state.paw_mean = apl_paw
            state.paw_plat = math.nan
        else:
            state.paw_peak = float(snapshot.paw_peak)
            state.paw_plat = float(snapshot.paw_plat)
            state.paw_mean = float(snapshot.paw_mean)
        if not self.running and next_source is not None and self.vent.inspiring:
            state.peep = float(_paused_target_peep(next_source))
        else:
            state.peep = float(snapshot.peep)
        state.compliance_dyn = float(snapshot.compliance_dyn)
        sealed = connected and not esophageal
        if esophageal:
            state.etco2 = (
                float(self.airway_crisis.esophageal_co2_mmhg)
                if self.airway_crisis.esophageal_breaths_delivered > 0
                else 0.0
            )
            state.et_o2 = 0.0
        else:
            et_scale = self._paused_et_scale(sealed, sampling_ok)
            state.etco2 = float(resp_state.etco2 * et_scale)
            if saved_et_gases is not None:
                state.et_o2, state.et_sevo, state.et_n2o, state.et_mac = saved_et_gases
            else:
                state.et_o2 = 0.0
                state.et_sevo = 0.0
                state.et_n2o = 0.0
                state.et_mac = 0.0
        monitor_core.update_apnea_timer(self, 0.0)
        monitor_core.refresh_instant_alarms(self)

    def _reset_thoracic_crises(self) -> None:
        """Clear one-lung and cardiac tamponade state and hemodynamic/aeration couplings."""
        self.one_lung.reset()
        self.tamponade.reset()
        self.aeration.one_lung_ventilated_fraction = 1.0
        self.aeration.one_lung_nonvent_perfusion = 0.0
        self.aeration.one_lung_shunt_fraction = 0.0
        self.hemo._olv_pvr_factor = 1.0
        self.hemo._tamponade_p_peri = 0.0
        self.hemo._tamponade_diastolic_keep = 1.0
        self.hemo._tamponade_symp_tone = 0.0
        self.hemo._tamponade_venous_keep = 1.0

    def _sync_one_lung_tracheal_ett(self, in_trachea: bool, *, reset_depth: bool = False) -> None:
        """Sync one-lung ETT tracheal state, aeration/PVR couplings, and alveolar gas seeding."""
        if not in_trachea:
            if self.one_lung.is_endobronchial:
                self._log_event("right_mainstem", False)
            self.one_lung.set_ett_in_trachea(False)
            self._sync_one_lung_state(sync_projection=False)
        else:
            self.one_lung.set_ett_in_trachea(True, reset_depth=reset_depth)
            self.one_lung.seed_ventilated_gases(
                self.resp.state.p_alveolar_o2,
                self.resp.alveolar_fn2,
                self.pk_n2o.state.p_alv,
            )
            projection_core.project_one_lung(self)

    def _sync_hemo_extracorporeal_flags(self, *, active: bool | None = None, invalidate: bool = False) -> None:
        """Mirror arterial ECMO/CPB support parameters onto HemodynamicModel."""
        ecmo = self.extracorporeal
        st = ecmo.state
        use_arterial = ecmo.is_arterial_support if active is None else active
        if use_arterial:
            self.hemo._ecmo_arterial_flow_l_min = max(0.0, float(st.blood_flow_l_min))
            self.hemo._ecmo_venous_drain_l_min = (
                max(0.0, float(st.venous_drainage_l_min))
                if ecmo.is_cpb
                else self.hemo._ecmo_arterial_flow_l_min
            )
            self.hemo._ecmo_lv_vent_l_min = max(0.0, float(st.lv_vent_l_min))
            self.hemo._aortic_cross_clamp = bool(st.aortic_cross_clamp)
            self.hemo._cardioplegia_arrest = bool(st.cardioplegia_arrest)
            cpb_open, cpb_res_ml = projection_core.cpb_open_drainage_state(
                self, self.hemo._ecmo_arterial_flow_l_min, self.hemo._ecmo_venous_drain_l_min,
            )
            self.hemo._cpb_open_drainage = cpb_open
            self.hemo._cpb_reservoir_ml = cpb_res_ml
        else:
            self.hemo._ecmo_arterial_flow_l_min = 0.0
            self.hemo._ecmo_venous_drain_l_min = 0.0
            self.hemo._ecmo_lv_vent_l_min = 0.0
            self.hemo._aortic_cross_clamp = False
            self.hemo._cardioplegia_arrest = False
            self.hemo._cpb_open_drainage = False
            self.hemo._cpb_reservoir_ml = 0.0
        if invalidate:
            self.hemo.invalidate_state_cache()

    def stop_events(self):
        had_cardiac_crisis = (
            self._crisis_induced_arrhythmia
            or self.hemo._toxic_asystole
            or self.hemo.sodium_block > 0.05
            or projection_core.has_active_cardiac_crisis(self)
        )
        self.stop_hemorrhage()
        self.stop_anaphylaxis()
        self.anaphylaxis.severity = 0.0
        self.hemo.anaphylaxis_severity = 0.0
        self.stop_sepsis()
        self.sepsis.severity = 0.0
        self.hemo.sepsis_severity = 0.0
        self.malignant_hyperthermia.severity = 0.0
        self.stop_malignant_hyperthermia()
        self.state.muscle_rigidity = False
        self.aeration.pleural_collapse = 0.0
        self.aeration.crisis_shunt = 0.0
        self.aeration.extra_shunt = 0.0
        self.aeration.bronch_absorption_shunt = 0.0
        self.aeration.closing_pressure_add = self.hemo.trend_closing_pressure_add_cmh2o
        self.aeration.hpv_keep_factor = 1.0
        self.thermal.extra_heat_w = 0.0
        self._extubation_stimulus_until = 0.0
        self.auto_laryngospasm_enabled = False
        self._active_overlap_warnings.clear()
        self._unopposed_neo_since = None
        self._cpr_perfusing_since = None
        self._deferred_nmb_check = False
        self._paralyzed_awake_s = 0.0
        self._induction_proj_cache = None
        self.airway_obstruction_manual = 0.0
        self.laryngospasm_severity = 0.0
        self.state.laryngospasm = 0.0
        self._ett_bucking = 0.0
        self._ett_was_anesthetized = self.config.mode == "steady_state"
        self.pk_albuterol.reset()
        self.state.albuterol_ce = 0.0
        self._adenosine_bronch = 0.0
        self.bronchospasm_manual = 0.0
        self.resp_mech.bronchospasm = 0.0
        self.aeration.bronchospasm = 0.0
        self.state.bronchospasm = 0.0
        self.stop_protamine_reaction()
        self.coagulation.reaction_severity = 0.0
        self.coagulation._reaction_quiet_s = 0.0
        self.coagulation._vaso_exposure_ug_ml = 0.0
        self.coagulation._pending_bolus_vaso_ug_ml = 0.0
        self.coagulation._complex_rate_mg_min = 0.0
        self.coagulation.state.protamine_svr_factor = 1.0
        self.coagulation.state.protamine_venous_pool_frac = 0.0
        self.coagulation.state.protamine_pvr_factor = 1.0
        self.hemo._protamine_svr_factor = 1.0
        self.hemo._protamine_venous_pool_frac = 0.0
        self.hemo._protamine_pvr_factor = 1.0
        self.extracorporeal.reset_vasoplegia()
        self.state.post_cpb_vasoplegia = 0.0
        self.stop_pneumothorax()
        self.pneumothorax.reset()
        self.state.pneumothorax_pressure = 0.0
        self.stop_pneumoperitoneum()
        self.pneumoperitoneum.reset()
        self.hemo._pneumo_svr_factor = 1.0
        self.hemo._pneumo_pvr_factor = 1.0
        self.hemo._pneumo_rvr_factor = 1.0
        self.hemo._pneumo_mcfp_add = 0.0
        self.hemo._pneumo_icp_add = 0.0
        self.hemo._pneumo_renal_factor = 1.0
        self.hemo._pneumo_vagal_hr_delta = 0.0
        self.state.pneumoperitoneum_iap = 0.0
        self.stop_venous_air_embolism()
        self.embolism.clear_vae()
        self.stop_pulmonary_embolism()
        self.hemo._embolic_pvr_factor = 1.0
        self.state.vae_air_ml = 0.0
        if self.event_active("right_mainstem"):
            self._log_event("right_mainstem", False)
        self.stop_tamponade()
        self._reset_thoracic_crises()
        self.one_lung.set_ett_in_trachea(
            self.state.airway_mode == AirwayType.ETT and not self.airway_crisis.esophageal_intubation,
            reset_depth=True,
        )
        projection_core.project_one_lung(self)
        projection_core.project_tamponade(self)
        self.set_difficult_airway("none")
        self.airway_crisis.anaphylaxis_edema = 0.0
        self.airway_crisis.esophageal_armed = False
        self.set_esophageal_intubation(False)
        self.airway_crisis.fona_performed = self.state.airway_mode == AirwayType.FONA
        self._auto_placed_high_spinal_catheter = False
        self.stop_neuraxial()
        self.neuraxial.place_epidural(False)
        self.neuraxial.last_check = None
        self.neuraxial.last_procedure_time_s = None
        self._sync_neuraxial_state()
        subthreshold_lido_last = (
            self.toxicity.last_severity > 0.0
            or self.toxicity.prodromal_cns > 0.0
            or self.toxicity.seizure_activity > 0.0
            or self.toxicity.neural_depression > 0.0
            or self.toxicity.sympathetic_drive > 0.0
            or self.toxicity.cardiac_stress > 0.0
            or self.toxicity.conduction_block > 0.0
            or self.toxicity.contractility_loss > 0.0
        )
        if (
            self.event_active("last_crisis")
            or subthreshold_lido_last
            or self._pk_bupivacaine.has_mass()
            or self._pk_ropivacaine.has_mass()
        ):
            self.stop_last_crisis(_clear_all_la=True)
        self.lipid_infusion_ml_min = 0.0
        self.pending_infusions = [inf for inf in self.pending_infusions if inf.label != "lipid"]
        self.toxicity.lipid_ml = 0.0
        self.toxicity.total_lipid_ml = 0.0
        self.toxicity.lipid_effect = 0.0
        self.toxicity.prodromal_cns = 0.0
        self._pending_cpg_lido_mg = 0.0
        self._last_propofol_cv_violation = False
        self._last_contraindicated_violation = False
        self._last_crisis_elapsed_s = 0.0
        runtime_core.reset_lipid_sink_fractions(self)
        self.stop_methemoglobinemia()
        self._dantrolene_given_mg = 0.0
        self._txa_bolus_mg = 0.0
        self.txa_infused_mg = 0.0
        self.coagulation._arterial_txa_mg_l = 0.0
        self.coagulation._last_central_txa_mg_l = 0.0
        self.coagulation.state.txa_plasma_mg_l = 0.0
        circ_now = self.hemo.circulation_fraction()
        if self._intravascular_epidural_epi_active:
            if self.infusion_rates.get("epi", 0.0) <= 0.0:
                epi_pk = self.pk.peek("epi")
                epi_pk.reset()
                epi_pk.circulation = circ_now
            self._intravascular_epidural_epi_active = False
        self._clear_absorbed_epi_hemo()
        self._clear_crisis_induced_arrhythmia(force=had_cardiac_crisis)
        if not self.extracorporeal.state.cardioplegia_arrest and self.hemo.rhythm_type != RhythmType.SINUS:
            self.hemo.rhythm_type = RhythmType.SINUS
            self.arrhythmias.reset()
            self.defibrillator.waiting_for_r = False
            self.cardiac_cycle.clear_rate_history()
        for rescue_key in ("methylene_blue", "naloxone", "dantrolene", "txa"):
            rescue_pk = self.pk.peek(rescue_key)
            rescue_pk.reset()
            rescue_pk.circulation = circ_now
        self.infusion_rates["naloxone"] = 0.0
        self.infusion_rates["txa"] = 0.0
        self.state.naloxone_ce = 0.0
        self.state.dantrolene_ce = 0.0
        for gas_name in ("o2", "air", "n2o"):
            gas_src = self.circuit.gas_supply.source(gas_name)
            gas_src.set_pipeline(True, pressure_psig=50.0)
            gas_src.set_cylinder_valve(False)
        self.circuit.gas_supply.set_drive_gas_mode("o2")
        opioid_raw = opioid_equivalent(
            self._pk_remi.state.ce,
            self.state.fentanyl_ce,
            self.state.morphine_ce,
            self.state.hydromorphone_ce,
        )
        self.opioid_toxicity.clear_active_effects(
            fentanyl_ce=self.state.fentanyl_ce,
            remi_ce=self._pk_remi.state.ce,
            opioid_ce_raw=opioid_raw,
            naloxone_ce=self.state.naloxone_ce,
        )
        self.state.opioid_rigidity = 0.0
        self.aeration.chest_wall_stiffness = self.hemo.position_chest_wall_stiffness_scale()
        self.aeration.chest_wall_elastance_add = self._combined_chest_wall_elastance_add()
        self.aeration.lung_elastance_add = self._trend_lung_elastance_add()
        self.aeration.airway_opening_pressure_add = self._trend_airway_opening_pressure_add()
        self._sync_resp_mech_after_aeration_jump()
        # Rebase respiratory FRC to the restored resting lung volume without diluting alveolar gas.
        self.resp.frc = self.aeration.frc
        gas_vol = self.resp.gas_volume_l
        if gas_vol > 0.0:
            self.pk_sevo.frc = gas_vol
            self.pk_n2o.frc = gas_vol
        self.magnesium_infusion_g_hr = 0.0
        self.magnesium_infused_g = 0.0
        self.stop_disturbance(clear_profile=True)
        self.intubation_start_time = None
        self._airway_stimuli.clear()
        self.bis.clear_disturbance_history()
        self.resp._nociceptive_drive = 0.0
        self.resp._resting_pco2 = None
        self.hemo._rv_ischemia = 0.0
        self._resync_after_crisis_teardown(clear_circulation_caches=True)

    def _resync_after_crisis_teardown(self, *, clear_circulation_caches: bool = False) -> None:
        """Refresh thermal, hemodynamic, PK, respiratory, and monitor caches after stopping a crisis."""
        projection_core.sync_thermal_metabolism(self)
        projection_core.sync_pk_state(self)
        self._refresh_hemo_instant_effects()
        self.hemo._last_intrinsic_co = self.hemo.state.intrinsic_co
        self._sync_pulmonary_pressures(settle_pulmonary_transit=False)
        self._refresh_hemo_instant_effects()
        self.aeration.hpv_keep_factor = self.hemo.hpv_keep_factor
        self.aeration.vasodilator_hpv_inhib = self.hemo.vasodilator_hpv_inhib
        self._pk_hemo_scale_cache = None
        if clear_circulation_caches:
            self._last_pk_circulation = None
            self._last_synced_circulation = None
        runtime_core.sync_all_circulation(self, self.hemo.circulation_fraction(self.hemo.state.co))
        runtime_core.update_pk_covariates(self, self.hemo.state.co)
        projection_core.sync_pk_state(self)
        self._sync_paused_consciousness_and_resp()
        self._sync_cardiac_state()

    def _sync_resp_mech_after_aeration_jump(self) -> None:
        """Rebase RespMech compliance and volume after an instantaneous pleural or chest-wall jump."""
        aeration = self.aeration
        mech = self.resp_mech
        new_comp = aeration.static_compliance
        if new_comp <= 0.0:
            return
        peep = mech.peep
        p_el = max(-peep, mech.elastic_pressure)
        target_p = max(0.0, peep + p_el)
        new_abs = aeration.relaxed_volume + new_comp * target_p
        recoil, tangent = aeration.static_mechanics(new_abs)
        new_vol = tangent * (recoil - peep)
        shift = new_vol - mech.volume
        mech.compliance = tangent
        mech.volume = new_vol
        mech.sync_viscoelastic_tau()
        mech.volume_offset = new_abs - aeration.reference_volume - tangent * peep - new_vol
        mech._clamp_absorption()
        aeration.frc = max(0.2, aeration.relaxed_volume + new_comp * peep)
        if mech._exp_trough_vol is not None:
            mech._exp_trough_vol += shift
        mech.effort.shift_volume_reference(shift)
        self.vent._shift_breath_reference(shift)

    def _sync_lung_frc_from_aeration(self) -> None:
        """Rebase gas-exchange and volatile lung FRC after an instantaneous compartment change."""
        frc = float(self.aeration.frc)
        self.resp.frc = frc
        gas_vol = float(self.resp.gas_volume_l)
        if gas_vol > 0.0:
            self.pk_sevo.frc = gas_vol
            self.pk_n2o.frc = gas_vol

    def _apply_aeration_crisis_state(self) -> None:
        """Project coupled one-lung isolation and right-sided pneumothorax into aeration."""
        ol = self.one_lung
        ptx = self.pneumothorax
        aeration = self.aeration
        left_olv, right_olv = ol.side_exclusions(0.0)
        ol_vent = ol.ventilated_lung_fraction
        ptx_c = ptx.collapse_fraction
        right_ptx_extra = max(0.0, ptx_c - right_olv)
        aeration.one_lung_ventilated_fraction = ol_vent
        aeration.one_lung_nonvent_perfusion = ol.nonvent_perfusion_fraction
        aeration.one_lung_shunt_fraction = ol.olv_shunt_fraction
        # Non-overlapping right-sided PTX loss beyond OLV/residual right-lung exclusion:
        # exact pure PTX when OLV is settled, continuous across isolation release and
        # residual recovery, and proportional to right-lung perfusion share during left OLV.
        eff_collapse = clamp((0.50 * right_ptx_extra) / max(0.35, ol_vent), 0.0, 0.85)
        q_r_min = 1.0 if left_olv > 1e-6 and right_olv <= 1e-6 else 0.65
        q_r_scale = clamp(ol.right_perfusion_share / 0.55, q_r_min, 1.50)
        eff_ptx_shunt = clamp(0.38 * right_ptx_extra * q_r_scale, 0.0, 0.76)
        aeration.pleural_collapse = eff_collapse
        aeration.crisis_shunt = 1.0 - (1.0 - eff_ptx_shunt) * (1.0 - self.embolism.extra_shunt)
        aeration.chest_wall_stiffness = (
            (
                self.malignant_hyperthermia.chest_wall_stiffness
                + ptx.chest_wall_stiffness_add
                + self.opioid_toxicity.chest_wall_stiffness_add
            )
            * self.hemo.position_chest_wall_stiffness_scale()
        )
        aeration.chest_wall_elastance_add = self._combined_chest_wall_elastance_add()
        aeration.lung_elastance_add = self._trend_lung_elastance_add()
        aeration.closing_pressure_add = self._combined_closing_pressure_add()
        aeration.airway_opening_pressure_add = self._trend_airway_opening_pressure_add()

    def _sync_one_lung_state(self, *, sync_projection: bool = True) -> None:
        """Project immediate ETT-depth / OLV changes into aeration, airway mechanics, and PVR."""
        self._in_one_lung_sync = True
        try:
            ol = self.one_lung
            prev_vent_frac = self.aeration.one_lung_ventilated_fraction
            prev_collapse = self.aeration.pleural_collapse
            connected = projection_core.circuit_connected(self) and not projection_core.is_esophageal_intubation(self)
            peep_now = self.resp_mech.peep if connected else 0.0
            auto_peep_now = self.vent.monitors.auto_peep if connected else 0.0
            mac_sevo_art = self.pk_sevo.state.p_art * 100.0 / self.pk_sevo.mac_age
            ol.sync_instant(
                iap_mmhg=self.pneumoperitoneum.iap_mmhg,
                trendelenburg_level=self.hemo.trendelenburg_level,
                reverse_trend_level=self.hemo.reverse_trend_level,
                position=self.hemo.position,
                p_alv_o2_mmhg=self.resp.state.p_alveolar_o2,
                alv_fn2=self.resp.alveolar_fn2,
                alv_fn2o=self.pk_n2o.state.p_alv,
                hpv_keep_factor=self.hemo.hpv_keep_factor,
                non_volatile_hpv_keep=self.hemo.non_volatile_hpv_keep_factor,
                mac_sevo=mac_sevo_art,
                ph=self.resp.state.ph,
                temp_c=self.state.temp_c,
                co_ratio=self.hemo.state.pulmonary_flow / max(0.1, self.hemo.base_co_l_min),
                peep_cmh2o=peep_now,
                auto_peep_cmh2o=auto_peep_now,
                o2_supply_available=self.circuit.gas_supply.o2.available,
                o2_delivery_scale=self.circuit.gas_supply.o2.delivery_scale,
                ipsilateral_ptx_collapse=self.pneumothorax.collapse_fraction,
            )
            self._apply_aeration_crisis_state()
            prev_olv_pvr = self.hemo._olv_pvr_factor
            self.hemo._olv_pvr_factor = float(ol.pvr_factor)
            projection_core.project_one_lung(self)
            if (
                abs(self.aeration.one_lung_ventilated_fraction - prev_vent_frac) > 1e-9
                or abs(self.aeration.pleural_collapse - prev_collapse) > 1e-9
            ):
                self._sync_resp_mech_after_aeration_jump()
                self._sync_lung_frc_from_aeration()
            if (
                abs(self.hemo._olv_pvr_factor - prev_olv_pvr) > 1e-6
                and not self.running
                and getattr(self, "_initialized", True)
            ):
                self.hemo.invalidate_state_cache()
                self._sync_pulmonary_pressures()
            if sync_projection and getattr(self, "_initialized", True):
                self._sync_paused_respiratory_projection(update_airway=True)
        finally:
            self._in_one_lung_sync = False

    def _sync_tamponade_state(self) -> None:
        """Project immediate pericardial volume / drainage changes into hemodynamics and monitors."""
        tamp = self.tamponade
        pit_inst, pit_smooth = projection_core.compute_pit_estimates(self, 0.0)
        connected = projection_core.circuit_connected(self) and not projection_core.is_esophageal_intubation(self)
        vent_on = projection_core.ventilator_active(self)
        ppv_now = connected and (
            projection_core.assisted_positive_pressure(self)
            or (vent_on and self.vent.settings.peep > 1.0)
            or (not vent_on and self._apl_pressure > 1.0)
        )
        spont_now = not self.resp.state.apnea and (
            self.resp_mech.effort.amplitude > 0.5
            or self.current_mean_effort > 0.25
            or (self.state.time <= 1e-6 and self.resp.state.rr > 2.0 and not ppv_now)
        )
        mcfp_r = self.hemo._calc_stressed_volume() / max(1.0, self.hemo.cv * self.hemo.mcfp_0)
        ecmo = self.extracorporeal
        ecmo_art_flow = ecmo.state.blood_flow_l_min if ecmo.is_arterial_support else 0.0
        tamp_art_support = (
            clamp01(ecmo_art_flow / max(0.5, 0.75 * self.hemo.base_co_l_min))
            if ecmo_art_flow > 0.0
            else 0.0
        )
        tamp_paco2 = (
            ecmo.state.upper_body_paco2_37
            if ecmo.is_arterial_support
            else (
                self.resp.upper_arterial_gases[2]
                if self.resp.has_regional_arterial_pools
                else self.resp.state.pa_co2_37
            )
        )
        tamp.step(
            0.0,
            pit_inst=pit_inst,
            pit_smooth=pit_smooth,
            pit_0=self.hemo.config.pit_0,
            ppv_active=ppv_now,
            spont_effort_active=spont_now,
            mcfp_ratio=mcfp_r,
            inotropic_support=self.hemo._non_phenyl_sv_factor,
            paco2_mmhg=tamp_paco2,
            circulation=self.hemo.circulation_fraction(),
            arterial_support_frac=tamp_art_support,
            aortic_cross_clamp=bool(ecmo.is_cpb and ecmo.state.aortic_cross_clamp),
        )
        self._refresh_hemo_instant_effects()
        hemo_st = self.hemo.state
        if tamp.is_present:
            ref_sbp, _ = projection_core.reference_arterial_pressures(self, hemo_st)
            pulsatile_ejection = (
                hemo_st.sv > 1.0
                and hemo_st.intrinsic_co > 0.2
                and hemo_st.rhythm_type not in PULSELESS_RHYTHMS
                and not hemo_st.compressions
            )
            tamp.update_hemodynamic_feedback(
                cvp_mmhg=hemo_st.venous_pressure,
                rap_tm_mmhg=self.hemo._last_rap_tm,
                co_loss_frac=clamp01(1.0 - hemo_st.co / max(0.1, self.hemo.base_co_l_min)),
                sbp_mmhg=ref_sbp,
                baseline_lap_mmhg=self.hemo.resting_lap_mmhg,
                pulsatile_ejection=pulsatile_ejection,
                native_flow_share=clamp01(hemo_st.intrinsic_co / max(1e-6, hemo_st.co)),
            )
        projection_core.project_tamponade(self)
        if getattr(self, "_initialized", True):
            self._sync_cardiac_state()

    def _sync_thoracic_crisis_state(self) -> None:
        """Project immediate PTX, PE, and VAE changes into aeration, respiration, and pulmonary hemodynamics."""
        prev_vent_frac = self.aeration.one_lung_ventilated_fraction
        prev_collapse = self.aeration.pleural_collapse
        prev_stiff = self.aeration.chest_wall_stiffness
        prev_elast = self.aeration.chest_wall_elastance_add
        prev_lung_elast = self.aeration.lung_elastance_add
        self.state.pneumothorax_pressure = float(self.pneumothorax.pleural_pressure_mmhg)
        self.state.pe_obstruction = float(self.embolism.pe_obstruction)
        self.state.vae_air_ml = float(self.embolism.vae_air_ml)
        self.hemo._embolic_pvr_factor = float(self.embolism.pvr_factor)
        if self.one_lung.is_active or self.one_lung.has_residual_state:
            self._sync_one_lung_state(sync_projection=False)
        else:
            self.hemo._olv_pvr_factor = float(self.one_lung.pvr_factor)
            projection_core.project_one_lung(self)
            self._apply_aeration_crisis_state()
        projection_core.project_tamponade(self)
        collapse_changed = (
            abs(self.aeration.pleural_collapse - prev_collapse) > 1e-9
            or abs(self.aeration.one_lung_ventilated_fraction - prev_vent_frac) > 1e-9
        )
        if (
            collapse_changed
            or abs(self.aeration.chest_wall_stiffness - prev_stiff) > 1e-9
            or abs(self.aeration.chest_wall_elastance_add - prev_elast) > 1e-9
            or abs(self.aeration.lung_elastance_add - prev_lung_elast) > 1e-9
        ):
            self._sync_resp_mech_after_aeration_jump()
            if collapse_changed:
                self._sync_lung_frc_from_aeration()
        pit_est = projection_core.compute_pit_estimate(self, 0.0, smoothed=True)
        self.state.pit = float(pit_est)
        self._sync_pulmonary_pressures(pit=pit_est, settle_pulmonary_transit=False)
        self.hemo.invalidate_state_cache()
        self._sync_paused_respiratory_projection(update_airway=False)
        self._sync_cardiac_state()

    def start_pneumothorax(self, severity: float = 1.0, *, initial_volume_l: float = 0.25):
        """Start an active unilateral one-way pleural air leak (tension pneumothorax)."""
        sev = bounded_number("pneumothorax severity", severity, 0.2, 3.0)
        init_vol = bounded_number("pneumothorax initial volume", initial_volume_l, 0.0, 4.5, unit="L")
        self._log_event("pneumothorax", True, amount=sev)
        self.pneumothorax.start(severity=sev, initial_volume_l=init_vol)
        self._sync_thoracic_crisis_state()

    def stop_pneumothorax(self):
        """Seal an active pleural leak without decompressing trapped gas."""
        self._log_event("pneumothorax", False)
        self.pneumothorax.stop()

    def decompress_pneumothorax(self):
        """Perform needle thoracostomy / chest tube decompression."""
        was_ptx = (
            self.pneumothorax.active
            or self.pneumothorax.total_volume_l > 1e-6
            or self.pneumothorax.pleural_pressure_mmhg > 0.1
        )
        self._log_event("pneumothorax", False)
        self.pneumothorax.decompress()
        self._sync_thoracic_crisis_state()
        if was_ptx:
            self.actions.record(self.state.time, ACTION_CHEST_DECOMPRESS, label="decompressed")

    def start_pneumoperitoneum(self, iap_mmhg: float = DEFAULT_IAP_MMHG):
        """Start laparoscopic CO2 pneumoperitoneum at the requested intra-abdominal pressure (4-25 mmHg)."""
        iap = bounded_number("pneumoperitoneum IAP", iap_mmhg, MIN_IAP_MMHG, MAX_IAP_MMHG)
        self._log_event("pneumoperitoneum", True, amount=iap)
        self.pneumoperitoneum.start(iap_mmhg=iap)

    def stop_pneumoperitoneum(self):
        """Desufflate CO2 pneumoperitoneum (IAP vents rapidly; humoral tone and tissue CO2 wash out)."""
        self._log_event("pneumoperitoneum", False)
        self.pneumoperitoneum.stop()

    def start_pulmonary_embolism(self, obstruction: float = 0.60):
        """Start acute massive pulmonary thromboembolism (obstruction fraction 0.15-0.85)."""
        obs = bounded_number("PE obstruction", obstruction, 0.15, 0.85)
        self._log_event("pulmonary_embolism", True, amount=obs)
        self.embolism.start_pe(obstruction=obs)
        self._sync_thoracic_crisis_state()

    def stop_pulmonary_embolism(self):
        """Clear an active pulmonary thromboembolism."""
        self._log_event("pulmonary_embolism", False)
        self.embolism.stop_pe()
        if not self.hemo._pulmonary_hypertension:
            self.hemo._rv_ischemia = 0.0
        self._sync_thoracic_crisis_state()

    def give_thrombolysis(self):
        """Administer systemic thrombolysis (e.g. alteplase) for massive PE."""
        self.embolism.give_thrombolysis(
            circulation=self.hemo.circulation_fraction(),
            pulmonary_circulation=self.hemo.circulation_fraction(self.hemo.state.pulmonary_flow),
        )
        self._sync_thoracic_crisis_state()
        self.actions.record(self.state.time, ACTION_EMBOLISM_TREAT, label="thrombolysis")

    def start_venous_air_embolism(
        self, rate_ml_min: float = 55.0, *, initial_bolus_ml: float = 45.0,
    ):
        """Start surgical venous air entrainment (VAE)."""
        rate = bounded_number("VAE entrainment rate", rate_ml_min, 0.0, 300.0, unit="mL/min")
        init_bolus = bounded_number("VAE initial bolus", initial_bolus_ml, 0.0, 600.0, unit="mL")
        rate = 0.0 if rate <= 1e-6 else rate
        init_bolus = 0.0 if init_bolus <= 1e-6 else init_bolus
        if rate <= 0.0 and init_bolus <= 0.0:
            raise ValueError("VAE requires a positive entrainment rate or initial bolus")
        self._log_event("venous_air_embolism", True, amount=rate)
        self.embolism.start_vae(
            rate_ml_min=rate,
            initial_bolus_ml=init_bolus,
            pulmonary_circulation=self.hemo.circulation_fraction(self.hemo.state.pulmonary_flow),
        )
        self._sync_thoracic_crisis_state()

    def stop_venous_air_embolism(self):
        """Stop surgical venous air entrainment (flood field / lower surgical site)."""
        self._log_event("venous_air_embolism", False)
        self.embolism.stop_vae()

    def aspirate_vae_air(self) -> float:
        """Aspirate intravascular air from a right-atrial CVC; returns mL removed."""
        removed = self.embolism.aspirate_vae()
        self._sync_thoracic_crisis_state()
        self.actions.record(self.state.time, ACTION_EMBOLISM_TREAT, label="vae_aspirate", amount=removed)
        return removed

    def set_ett_depth(self, depth_cm: float) -> None:
        """Set endotracheal tube depth at the upper incisors (15-32 cm)."""
        depth = bounded_number("ETT depth", depth_cm, ETT_DEPTH_MIN_CM, ETT_DEPTH_MAX_CM, unit="cm")
        if self.state.airway_mode != AirwayType.ETT or self.airway_crisis.esophageal_intubation:
            raise ValueError("ETT depth adjustment requires an intratracheal endotracheal tube")
        was_mainstem = self.one_lung.is_endobronchial
        self.one_lung.set_ett_depth(depth)
        self._sync_one_lung_state()
        now_mainstem = self.one_lung.is_endobronchial
        if not was_mainstem and now_mainstem:
            self.actions.record(self.state.time, ACTION_EVENT_START, label="right_mainstem", amount=depth)
        elif was_mainstem and not now_mainstem:
            self.actions.record(self.state.time, ACTION_EVENT_STOP, label="right_mainstem", amount=depth)
        self.actions.record(self.state.time, ACTION_ETT_DEPTH, label="set_depth", amount=depth)

    def reposition_ett(self) -> float:
        """Withdraw/reposition the ETT to optimal tracheal depth (~3 cm above carina)."""
        if self.state.airway_mode != AirwayType.ETT or self.airway_crisis.esophageal_intubation:
            raise ValueError("ETT repositioning requires an intratracheal endotracheal tube")
        was_mainstem = self.one_lung.is_endobronchial
        depth = self.one_lung.reposition_ett()
        self._sync_one_lung_state()
        if was_mainstem and not self.one_lung.is_endobronchial:
            self.actions.record(self.state.time, ACTION_EVENT_STOP, label="right_mainstem", amount=depth)
        self.actions.record(self.state.time, ACTION_ETT_DEPTH, label="repositioned", amount=depth)
        return depth

    def start_right_mainstem_intubation(self, depth_cm: float | None = None) -> None:
        """Advance an intratracheal ETT into the right mainstem bronchus."""
        if self.state.airway_mode != AirwayType.ETT or self.airway_crisis.esophageal_intubation:
            raise ValueError("Right mainstem intubation requires an intratracheal endotracheal tube")
        target = (
            clamp(round(self.one_lung.carina_effective_cm + 2.2, 1), ETT_DEPTH_MIN_CM, ETT_DEPTH_MAX_CM)
            if depth_cm is None
            else bounded_number("ETT depth", depth_cm, ETT_DEPTH_MIN_CM, ETT_DEPTH_MAX_CM, unit="cm")
        )
        if self.one_lung.lung_isolation_mode != "none":
            self.one_lung.set_lung_isolation("none")
        was_mainstem = self.one_lung.is_endobronchial
        self.one_lung.set_ett_depth(target)
        self._sync_one_lung_state()
        if not was_mainstem and self.one_lung.is_endobronchial:
            self.actions.record(self.state.time, ACTION_EVENT_START, label="right_mainstem", amount=target)

    def stop_right_mainstem_intubation(self) -> None:
        """Withdraw an endobronchial ETT back to optimal tracheal depth."""
        if self.state.airway_mode != AirwayType.ETT or self.airway_crisis.esophageal_intubation:
            return
        if self.one_lung.is_endobronchial:
            self.reposition_ett()

    def set_lung_isolation(
        self,
        mode: str,
        *,
        isolated_lung: str | None = None,
        dlt_size_fr: int | None = None,
    ) -> None:
        """Configure intentional DLT or bronchial-blocker one-lung ventilation."""
        if not isinstance(mode, str) or mode not in LUNG_ISOLATION_MODES:
            choices = ", ".join(LUNG_ISOLATION_MODES)
            raise ValueError(f"lung_isolation_mode must be one of: {choices}")
        if dlt_size_fr is not None and (
            isinstance(dlt_size_fr, bool) or not isinstance(dlt_size_fr, int) or dlt_size_fr not in DLT_SIZES_FR
        ):
            raise ValueError(f"dlt_size_fr must be one of {DLT_SIZES_FR}")
        if isolated_lung is not None:
            if not isinstance(isolated_lung, str) or isolated_lung not in ISOLATED_LUNG_CHOICES:
                choices = ", ".join(ISOLATED_LUNG_CHOICES)
                raise ValueError(f"isolated_lung must be one of: {choices}")
            if mode == "none" and isolated_lung != "none":
                raise ValueError("isolated_lung must be 'none' when lung_isolation_mode is 'none'")
        if mode != "none" and (
            self.state.airway_mode != AirwayType.ETT or self.airway_crisis.esophageal_intubation
        ):
            raise ValueError("Lung isolation requires an intratracheal endotracheal tube")
        was_mainstem = self.one_lung.is_endobronchial
        self.one_lung.set_lung_isolation(
            mode,
            isolated_lung=isolated_lung,
            dlt_size_fr=dlt_size_fr,
            p_alv_o2_mmhg=self.resp.state.p_alveolar_o2,
            alv_fn2=self.resp.alveolar_fn2,
            alv_fn2o=self.pk_n2o.state.p_alv,
        )
        self._sync_one_lung_state()
        now_mainstem = self.one_lung.is_endobronchial
        if was_mainstem and not now_mainstem:
            self.actions.record(self.state.time, ACTION_EVENT_STOP, label="right_mainstem", amount=self.one_lung.ett_depth_cm)
        elif not was_mainstem and now_mainstem:
            self.actions.record(self.state.time, ACTION_EVENT_START, label="right_mainstem", amount=self.one_lung.ett_depth_cm)
        iso_label = f"{self.one_lung.lung_isolation_mode}:{self.one_lung.isolated_lung}"
        if now_mainstem and self.one_lung.isolated_lung == "none":
            iso_label = f"{self.one_lung.lung_isolation_mode}:mainstem"
        self.actions.record(
            self.state.time,
            ACTION_LUNG_ISOLATION,
            label=iso_label,
        )

    def set_nondependent_cpap(self, cmh2o: float, *, reinflate: bool = False) -> None:
        """Set O2 CPAP (0-15 cmH2O) on the isolated non-dependent lung during OLV."""
        reinflate = _require_bool("reinflate", reinflate)
        val = bounded_number("non-dependent CPAP", cmh2o, 0.0, NONDEP_CPAP_MAX_CMH2O, unit="cmH2O")
        if (val > 0.0 or reinflate) and not self.one_lung.is_intentional_olv:
            raise ValueError("Non-dependent CPAP requires active intentional one-lung ventilation")
        o2_src = self.circuit.gas_supply.o2
        reinflated = self.one_lung.set_nondependent_cpap(
            val,
            reinflate=reinflate,
            o2_available=o2_src.available,
            o2_delivery_scale=o2_src.delivery_scale,
            ipsilateral_ptx_collapse=self.pneumothorax.collapse_fraction,
        )
        if reinflated and o2_src.active_source == "cylinder":
            o2_src.cylinder_volume_l = max(0.0, o2_src.cylinder_volume_l - 0.75)
        self._sync_one_lung_state()
        self.actions.record(self.state.time, ACTION_LUNG_ISOLATION, label="nondep_cpap", amount=val)

    def reinflate_nondependent_lung(self) -> bool:
        """Briefly recruit/reinflate the isolated non-dependent lung with O2; returns whether O2 delivery succeeded."""
        if not self.one_lung.is_intentional_olv:
            raise ValueError("Non-dependent lung reinflation requires active intentional one-lung ventilation")
        o2_src = self.circuit.gas_supply.o2
        reinflated = self.one_lung.reinflate_nondependent_lung(
            o2_available=o2_src.available,
            ipsilateral_ptx_collapse=self.pneumothorax.collapse_fraction,
        )
        if reinflated and o2_src.active_source == "cylinder":
            o2_src.cylinder_volume_l = max(0.0, o2_src.cylinder_volume_l - 0.75)
        self._sync_one_lung_state()
        if reinflated:
            self.actions.record(self.state.time, ACTION_LUNG_ISOLATION, label="nondep_reinflate")
        return reinflated

    def start_tamponade(
        self,
        rate_ml_min: float = 12.0,
        *,
        initial_volume_ml: float = 190.0,
        chronic: bool = False,
    ) -> None:
        """Start acute or subacute cardiac tamponade (pericardial fluid compression)."""
        chronic = _require_bool("chronic", chronic)
        rate = bounded_number("tamponade rate", rate_ml_min, 0.0, 250.0, unit="mL/min")
        init_vol = bounded_number("tamponade initial volume", initial_volume_ml, 0.0, MAX_PERICARDIAL_VOLUME_ML, unit="mL")
        if rate <= 1e-6 and init_vol <= 1e-6:
            raise ValueError("Tamponade requires a positive accumulation rate or initial volume")
        self._log_event("cardiac_tamponade", True, amount=init_vol)
        self.tamponade.start(rate_ml_min=rate, initial_volume_ml=init_vol, chronic=chronic)
        self._sync_tamponade_state()

    def stop_tamponade(self) -> None:
        """Stop ongoing pericardial fluid accumulation without draining existing effusion."""
        self._log_event("cardiac_tamponade", False)
        self.tamponade.stop()
        projection_core.project_tamponade(self)

    def pericardiocentesis(
        self,
        volume_ml: float = 150.0,
        *,
        continuous_drain: bool = True,
    ) -> float:
        """Perform pericardiocentesis (needle aspiration or pigtail drain); returns newly scheduled mL."""
        continuous_drain = _require_bool("continuous_drain", continuous_drain)
        vol = bounded_number("pericardiocentesis volume", volume_ml, 10.0, MAX_PERICARDIAL_VOLUME_ML, unit="mL")
        was_drained = self.tamponade.drained
        if continuous_drain:
            self._log_event("cardiac_tamponade", False)
        scheduled = self.tamponade.pericardiocentesis(volume_ml=vol, continuous_drain=continuous_drain)
        self._sync_tamponade_state()
        if continuous_drain:
            if not was_drained:
                self.actions.record(
                    self.state.time, ACTION_PERICARDIOCENTESIS, label="pericardiocentesis_drain", amount=scheduled,
                )
        elif scheduled >= 1e-6:
            self.actions.record(
                self.state.time, ACTION_PERICARDIOCENTESIS, label="pericardiocentesis_tap", amount=scheduled,
            )
        return scheduled

    def surgical_pericardial_window(self) -> float:
        """Perform surgical pericardial drainage / window; returns newly scheduled mL."""
        was_window = self.tamponade.surgical_window
        self._log_event("cardiac_tamponade", False)
        scheduled = self.tamponade.create_surgical_window()
        self._sync_tamponade_state()
        if not was_window:
            self.actions.record(
                self.state.time, ACTION_PERICARDIOCENTESIS, label="surgical_window", amount=scheduled,
            )
        return scheduled

    def _sync_neuraxial_state(self) -> None:
        projection_core.project_neuraxial(self)

    def give_spinal(
        self,
        drug: str = "bupivacaine",
        dose_mg: float = 12.5,
        baricity: str = "hyperbaric",
        *,
        high_spinal: bool = False,
    ) -> None:
        """Administer a subarachnoid (spinal) local anesthetic bolus."""
        if not isinstance(drug, str):
            raise ValueError(f"Unsupported spinal drug: {drug!r}")
        if not isinstance(baricity, str):
            raise ValueError(f"Unsupported baricity: {baricity!r}")
        high_spinal = _require_bool("high_spinal", high_spinal)
        drug_norm = drug.strip().lower()
        max_spinal_mg = 675.0 if drug_norm == "lidocaine" else (200.0 if drug_norm == "ropivacaine" else 150.0)
        dose = bounded_number("spinal dose", dose_mg, 1.0, max_spinal_mg, unit="mg")
        was_high = self.event_active("high_spinal")
        self.neuraxial.give_spinal(drug=drug, dose_mg=dose, baricity=baricity, high_spinal=high_spinal)
        self.neuraxial.last_procedure_time_s = self.state.time
        if not was_high and self.event_active("high_spinal"):
            self.actions.record(self.state.time, ACTION_EVENT_START, label="high_spinal")
        self._sync_neuraxial_state()
        if self.event_active("last_crisis"):
            self._last_contraindicated_violation = True
        self.actions.record(
            self.state.time,
            ACTION_NEURAXIAL,
            label=f"spinal:{drug.strip().lower()}:{baricity.strip().lower()}",
            amount=dose,
        )

    def place_epidural(self, placed: bool = True) -> None:
        """Place or remove an epidural catheter."""
        placed = _require_bool("placed", placed)
        if placed:
            self._auto_placed_high_spinal_catheter = False
        if self.neuraxial.epidural_catheter != placed:
            self.neuraxial.place_epidural(placed)
            self.neuraxial.last_procedure_time_s = self.state.time
            self._sync_neuraxial_state()
            self.actions.record(
                self.state.time,
                ACTION_NEURAXIAL,
                label="epidural_catheter_on" if placed else "epidural_catheter_off",
            )

    def give_epidural_bolus(
        self,
        drug: str = "bupivacaine",
        volume_ml: float = 10.0,
        concentration_pct: float = 0.5,
        *,
        with_epinephrine: bool = False,
        accidental_intrathecal: bool = False,
        accidental_intravascular: bool = False,
    ) -> None:
        """Administer an epidural bolus (optionally with 1:200,000 epinephrine, intrathecal, or intravascular)."""
        if not isinstance(drug, str):
            raise ValueError(f"Unsupported epidural drug: {drug!r}")
        with_epinephrine = _require_bool("with_epinephrine", with_epinephrine)
        accidental_intrathecal = _require_bool("accidental_intrathecal", accidental_intrathecal)
        accidental_intravascular = _require_bool("accidental_intravascular", accidental_intravascular)
        vol = bounded_number("epidural volume", volume_ml, 1.0, 30.0, unit="mL")
        drug_norm = drug.strip().lower()
        max_conc = 2.0 if drug_norm == "lidocaine" else (0.75 if drug_norm == "ropivacaine" else 0.5)
        conc = bounded_number("epidural concentration", concentration_pct, 0.05, max_conc, unit="%")
        if accidental_intrathecal and accidental_intravascular:
            raise ValueError("Cannot trigger both accidental intrathecal and intravascular injection")
        was_high = self.event_active("high_spinal")
        was_last = self.event_active("last_crisis")
        had_catheter = self.neuraxial.epidural_catheter
        self.neuraxial.give_epidural_bolus(
            drug=drug_norm,
            volume_ml=vol,
            concentration_pct=conc,
            with_epinephrine=with_epinephrine,
            accidental_intrathecal=accidental_intrathecal,
            accidental_intravascular=accidental_intravascular,
        )
        if not had_catheter and self.neuraxial.epidural_catheter:
            self.neuraxial.last_procedure_time_s = self.state.time
        if not was_high and self.event_active("high_spinal"):
            self.actions.record(self.state.time, ACTION_EVENT_START, label="high_spinal", amount=vol)
        self._sync_neuraxial_state()
        dose_mg = vol * conc * 10.0
        la_pk = self.pk.get(drug_norm)
        if accidental_intravascular:
            if not was_last:
                self._last_propofol_cv_violation = False
                self._last_contraindicated_violation = False
                self.actions.record(self.state.time, ACTION_EVENT_START, label="last_crisis", amount=dose_mg)
            else:
                self._last_contraindicated_violation = True
            self._last_crisis_pending = True
            self._last_crisis_drug = drug_norm
            self._last_crisis_elapsed_s = 0.0
            if la_pk is not None:
                self._activate_pk_key(drug_norm)
                la_pk.state.c1 += dose_mg / la_pk.v1
            if with_epinephrine:
                epi_pk = self.pk["epi"]
                epi_clean = (
                    epi_pk.state.c1 <= 1e-6
                    and self.infusion_rates.get("epi", 0.0) <= 0.0
                )
                # 1:200,000 epinephrine = 5 mcg/mL; IV entry produces rapid test-dose tachycardia.
                epi_pk.state.c1 += (vol * 5.0) / epi_pk.v1
                if epi_clean:
                    self._intravascular_epidural_epi_active = True
            projection_core.sync_pk_state(self)
        elif not accidental_intrathecal:
            if was_last:
                self._last_contraindicated_violation = True
            if isinstance(la_pk, _EpiduralAbsorptionPK):
                self._activate_pk_key(drug_norm)
                la_pk.add_epidural_dose(dose_mg, with_epinephrine=with_epinephrine)
            suffix = "_epi" if with_epinephrine else ""
            self.actions.record(
                self.state.time,
                ACTION_NEURAXIAL,
                label=f"epidural_bolus:{drug_norm}{suffix}",
                amount=vol,
            )
        else:
            if was_last:
                self._last_contraindicated_violation = True
            if not self.event_active("high_spinal"):
                self.actions.record(
                    self.state.time,
                    ACTION_NEURAXIAL,
                    label=f"epidural_bolus:{drug_norm}_it",
                    amount=vol,
                )

    def trigger_last_crisis(self, drug: str = "bupivacaine", dose_mg: float | None = None) -> None:
        """Trigger local anesthetic systemic toxicity via accidental IV local anesthetic bolus."""
        if not isinstance(drug, str):
            raise ValueError(f"Unsupported LAST drug {drug!r}; choose bupivacaine, ropivacaine, or lidocaine")
        drug_norm = drug.strip().lower()
        defaults = {"bupivacaine": 100.0, "ropivacaine": 150.0, "lidocaine": 500.0}
        if drug_norm not in defaults:
            raise ValueError(f"Unsupported LAST drug {drug!r}; choose bupivacaine, ropivacaine, or lidocaine")
        dose = defaults[drug_norm] if dose_mg is None else bounded_number("LAST dose", dose_mg, 1.0, 2000.0, unit="mg")
        if not self.event_active("last_crisis"):
            self._last_propofol_cv_violation = False
            self._last_contraindicated_violation = False
            self.actions.record(self.state.time, ACTION_EVENT_START, label="last_crisis", amount=dose)
        self._last_crisis_pending = True
        self._last_crisis_drug = drug_norm
        self._last_crisis_elapsed_s = 0.0
        model = self.pk[drug_norm]
        model.state.c1 += dose / model.v1
        projection_core.sync_pk_state(self)

    def stop_last_crisis(self, *, _clear_all_la: bool = False) -> None:
        """Clear active local anesthetic systemic toxicity and offending LA PK pools."""
        was_active = self.event_active("last_crisis")
        prev_last_cardiac = (
            self._crisis_induced_arrhythmia
            or self.hemo._toxic_asystole
            or self.toxicity.cardiac_stress > 0.05
            or self.toxicity.conduction_block > 0.05
            or self.hemo.sodium_block > 0.05
        )
        dom = self.toxicity.dominant_agent
        triggered_drug = self._last_crisis_drug
        self._last_crisis_pending = False
        self._last_crisis_drug = None
        self._last_crisis_elapsed_s = 0.0
        self._last_propofol_cv_violation = False
        self._last_contraindicated_violation = False
        self._tox_ph = None
        self.lipid_infusion_ml_min = 0.0
        self.pending_infusions = [inf for inf in self.pending_infusions if inf.label != "lipid"]
        if self.neuraxial.epidural_infusion_ml_hr > 0.0:
            self.set_epidural_infusion(
                0.0,
                drug=self.neuraxial.epidural_infusion_drug,
                concentration_pct=self.neuraxial.epidural_infusion_conc_pct,
            )
        circ = self.hemo.circulation_fraction()
        lidocaine_pk = self._pk_lidocaine
        lidocaine_toxic = (
            lidocaine_pk.state.c1 > 2.5
            or lidocaine_pk.state.ce_neuro > 2.5
            or lidocaine_pk.state.ce_cv > 2.5
        )
        lidocaine_only = (
            not _clear_all_la
            and not self._pk_bupivacaine.has_mass()
            and not self._pk_ropivacaine.has_mass()
            and (
                dom == "lidocaine"
                or (triggered_drug == "lidocaine" and dom in ("none", "lidocaine"))
            )
        )
        if lidocaine_only:
            lidocaine_pk.reset()
            self.infusion_rates["lidocaine"] = 0.0
            self._pending_cpg_lido_mg = 0.0
        else:
            self._pk_bupivacaine.reset()
            self._pk_ropivacaine.reset()
            if _clear_all_la or dom == "lidocaine" or triggered_drug == "lidocaine" or lidocaine_toxic:
                lidocaine_pk.reset()
                self.infusion_rates["lidocaine"] = 0.0
                self._pending_cpg_lido_mg = 0.0
        for la_pk in (self._pk_bupivacaine, self._pk_ropivacaine, lidocaine_pk):
            la_pk.circulation = circ
            if isinstance(la_pk, _EpiduralAbsorptionPK) and la_pk.epidural_depot_mg > 0.0:
                la_pk.clear_epidural_depot()
        runtime_core.reset_lipid_sink_fractions(self)
        if self._intravascular_epidural_epi_active:
            if self.infusion_rates.get("epi", 0.0) <= 0.0:
                epi_pk = self.pk.peek("epi")
                epi_pk.reset()
                epi_pk.circulation = circ
            self._intravascular_epidural_epi_active = False
            self._clear_absorbed_epi_hemo()
        self.toxicity = LocalAnestheticToxicity(
            self.toxicity.weight,
            pregnant=self.toxicity.pregnant,
            gestational_age_weeks=self.patient.gestational_age_weeks,
        )
        self.state.seizure_activity = 0.0
        self.state.convulsions = False
        self.hemo.sodium_block = 0.0
        self.hemo.toxic_contractility_loss = 0.0
        self._clear_crisis_induced_arrhythmia(force=prev_last_cardiac)
        self._resync_after_crisis_teardown()
        if was_active:
            self.actions.record(self.state.time, ACTION_EVENT_STOP, label="last_crisis")

    def _sync_post_methb_state(self, hs, methb_pct: float) -> None:
        """Project respiratory, coronary, DO2, SpO2, and alarm state after methemoglobin changes."""
        self.state.methb_pct = methb_pct
        self.state.pao2 = self.resp.state.p_arterial_o2
        self.state.sao2 = self.resp.state.sao2
        if self.extracorporeal.is_active:
            self._refresh_extracorporeal_gases_now()
        else:
            projection_core.project_extracorporeal(self)
        projection_core.step_coronary_from_state(self, 0.0, hs, self.resp.state.sao2)
        projection_core.project_coronary_state(self, hs)
        self.state.oxygen_delivery_ratio = self.hemo.compute_do2_ratio(
            max(0.0, self.state.sao2) / 100.0, max(0.0, self.state.pao2), hs.co,
        )
        spo2_src = float(projection_core.pulse_ox_target_spo2(self))
        if not self.running:
            self.spo2_mon.reset_delay(spo2_src)
            if self.state.spo2_signal_valid and self.spo2_mon.signal_valid:
                self.state.spo2 = spo2_src
                self.state.display_spo2 = spo2_src
                self.spo2_mon.display_saturation = spo2_src
        elif methb_pct == 0.0 and not (self.state.spo2_signal_valid and self.spo2_mon.signal_valid):
            self.spo2_mon.reset_delay(spo2_src)
        monitor_core.refresh_instant_alarms(self)

    def trigger_methemoglobinemia(
        self,
        agent: str = "benzocaine",
        *,
        severity: float = 1.0,
        initial_fraction: float | None = None,
    ) -> None:
        """Trigger local-anesthetic-induced methemoglobinemia (Guay 2009)."""
        sev = bounded_number("methemoglobinemia severity", severity, 0.1, 2.5)
        if initial_fraction is None:
            init_f = None
        else:
            init_f = bounded_number("initial methemoglobin fraction", initial_fraction, 0.0, 0.80)
            if init_f <= 0.0:
                raise ValueError("initial methemoglobin fraction must be positive")
        was_active = self.event_active("methemoglobinemia")
        circ = self.hemo.circulation_fraction()
        self.methemoglobin.trigger(agent=agent, severity=sev, initial_fraction=init_f, circulation=circ)
        hs = self.hemo.state
        self.resp.sync_methemoglobin(
            self.methemoglobin.methb_fraction,
            self.methemoglobin.arterial_methb_fraction,
            hb_g_dl=self.hemo.hb_conc,
            cardiac_output=hs.co,
            pulmonary_flow=hs.pulmonary_flow,
        )
        self._sync_post_methb_state(hs, 100.0 * self.methemoglobin.arterial_methb_fraction)
        if not was_active and self.event_active("methemoglobinemia"):
            self.actions.record(self.state.time, ACTION_EVENT_START, label="methemoglobinemia", amount=sev)

    def stop_methemoglobinemia(self) -> None:
        """Clear methemoglobinemia oxidizer load and restore normal hemoglobin state."""
        was_active = self.event_active("methemoglobinemia")
        circ = self.hemo.circulation_fraction()
        self.methemoglobin.reset()
        self.methemoglobin._circulation = circ
        mb_pk = self.pk.peek("methylene_blue")
        mb_pk.reset()
        mb_pk.circulation = circ
        self.state.methylene_blue_ce = 0.0
        self._refresh_hemo_instant_effects()
        hs = self.hemo.state
        self._pk_hemo_scale_cache = None
        runtime_core.update_pk_covariates(self, hs.co)
        self.resp.sync_methemoglobin(
            0.0,
            0.0,
            hb_g_dl=self.hemo.hb_conc,
            cardiac_output=hs.co,
            pulmonary_flow=hs.pulmonary_flow,
            force_all_pools=True,
        )
        self._sync_post_methb_state(hs, 0.0)
        self._sync_paused_consciousness_and_resp()
        self._sync_cardiac_state()
        if was_active:
            self.actions.record(self.state.time, ACTION_EVENT_STOP, label="methemoglobinemia")

    def set_epidural_infusion(
        self,
        ml_hr: float,
        *,
        drug: str = "bupivacaine",
        concentration_pct: float = 0.125,
    ) -> None:
        """Set continuous epidural infusion rate (mL/hr)."""
        if not isinstance(drug, str):
            raise ValueError(f"Unsupported epidural drug: {drug!r}")
        drug_norm = drug.strip().lower()
        if drug_norm not in NEURAXIAL_DRUGS:
            raise ValueError(f"Unsupported epidural drug: {drug!r}")
        rate = bounded_number("epidural infusion rate", ml_hr, 0.0, 25.0, unit="mL/hr")
        rate = 0.0 if rate <= 1e-9 else rate
        max_conc = 2.0 if drug_norm == "lidocaine" else 0.5
        conc = bounded_number("epidural concentration", concentration_pct, 0.05, max_conc, unit="%")
        if rate == 0.0:
            if not self.neuraxial.epidural_catheter:
                raise ValueError("Cannot stop epidural infusion without an epidural catheter")
            if self.neuraxial.epidural_infusion_ml_hr <= 0.0:
                return
        elif (
            self.neuraxial.epidural_catheter
            and abs(self.neuraxial.epidural_infusion_ml_hr - rate) <= 1e-12
            and self.neuraxial.epidural_infusion_drug == drug_norm
            and abs(self.neuraxial.epidural_infusion_conc_pct - conc) <= 1e-12
        ):
            return
        had_catheter = self.neuraxial.epidural_catheter
        self.neuraxial.set_epidural_infusion(rate, drug=drug_norm, concentration_pct=conc)
        if not had_catheter and self.neuraxial.epidural_catheter:
            self.neuraxial.last_procedure_time_s = self.state.time
        self._sync_neuraxial_state()
        self.actions.record(
            self.state.time,
            ACTION_NEURAXIAL,
            label=f"epidural_rate:{drug_norm}",
            amount=rate,
        )

    def check_neuraxial_level(self) -> NeuraxialLevelCheck:
        """Assess current sensory dermatome height and modified Bromage motor score."""
        check = self.neuraxial.check_level(self.state.time)
        self._sync_neuraxial_state()
        self.actions.record(
            self.state.time,
            ACTION_NEURAXIAL,
            label=f"check_level:{check.sensory_label}",
            amount=check.sensory_level,
        )
        return check

    def trigger_high_spinal(self) -> None:
        """Trigger an accidental intrathecal high/total spinal crisis."""
        had_catheter = self.neuraxial.epidural_catheter
        self.give_epidural_bolus(
            drug="bupivacaine",
            volume_ml=15.0,
            concentration_pct=0.5,
            accidental_intrathecal=True,
        )
        if not had_catheter:
            self._auto_placed_high_spinal_catheter = True

    def stop_neuraxial(self) -> None:
        """Clear any active neuraxial block and epidural infusion."""
        had_high_spinal = self.neuraxial.sensory_level >= 22.0 or self.event_active("high_spinal")
        if self.event_active("high_spinal"):
            self._log_event("high_spinal", False)
        self.neuraxial.clear()
        if self._auto_placed_high_spinal_catheter:
            self.neuraxial.place_epidural(False)
            self._auto_placed_high_spinal_catheter = False
        for la_pk in (self._pk_bupivacaine, self._pk_ropivacaine, self._pk_lidocaine):
            if isinstance(la_pk, _EpiduralAbsorptionPK):
                la_pk.clear_epidural_depot()
        self.hemo._neuraxial_svr_factor = 1.0
        self.hemo._neuraxial_venous_pool_frac = 0.0
        self.hemo._neuraxial_symp_vasc_block = 0.0
        self.hemo._neuraxial_cardioaccel_block = 0.0
        self.hemo._neuraxial_vasomotor_frac = 0.0
        self.hemo._neuraxial_hr_effect = 0.0
        self._clear_absorbed_epi_hemo()
        self._clear_crisis_induced_arrhythmia(force=had_high_spinal)
        self._refresh_hemo_instant_effects()
        self._sync_neuraxial_state()
        self._sync_paused_consciousness_and_resp()
        self._sync_cardiac_state()

    def _set_protamine_reaction(self, active: bool) -> None:
        self._log_event("protamine_reaction", active)
        self.coagulation.reaction_armed = False
        self.coagulation.reaction_active = active
        self.coagulation._reaction_quiet_s = 0.0
        self.coagulation.state.protamine_reaction_active = active
        self.state.protamine_reaction = active

    def start_protamine_reaction(self):
        """Start a catastrophic Type III protamine pulmonary vasoconstriction reaction (Lowenstein 1983)."""
        self._set_protamine_reaction(True)

    def stop_protamine_reaction(self):
        """Stop an active Type III protamine pulmonary vasoconstriction reaction."""
        self._set_protamine_reaction(False)
        if not self.hemo._pulmonary_hypertension and self.hemo._rv_ischemia != 0.0:
            self.hemo._rv_ischemia = 0.0
            self.hemo.invalidate_state_cache()

    def arm_protamine_reaction(self, armed: bool = True):
        """Arm a Type III protamine reaction to fire automatically on the next protamine dose."""
        self.coagulation.reaction_armed = _require_bool("armed", armed)

    def start_malignant_hyperthermia(self):
        """Start the crisis now; onset after a trigger varies, so the instructor or case sets it."""
        recent_sux = (
            self._last_succinylcholine_time is not None
            and 0.0 <= self.state.time - self._last_succinylcholine_time <= SUCCINYLCHOLINE_TRIGGER_WINDOW_S
        )
        mh_sevo_mac = projection_core.skeletal_muscle_sevo_mac(self, include_brain_max=True)
        sux_pk = self._pk_succinylcholine
        sux_trigger = max(sux_pk.state.ce, self._inter_sux_c1)
        if not triggering_exposure(
            mh_sevo_mac, sux_trigger,
            recent_succinylcholine=recent_sux,
        ):
            raise ValueError("Malignant hyperthermia requires sevoflurane anesthesia or recent succinylcholine.")
        self._log_event("malignant_hyperthermia", True)
        self.malignant_hyperthermia.active = True

    def stop_malignant_hyperthermia(self):
        """Stop the crisis; it subsides without treatment."""
        self._log_event("malignant_hyperthermia", False)
        self.malignant_hyperthermia.active = False

    def start_disturbance(self, profile: str):
        """Start a stimulation profile."""
        if not isinstance(profile, str):
            raise ValueError(f"Unknown disturbance profile: {profile!r}")
        if not profile:
            return
        self.set_disturbance_profile(profile)
        self.disturbance_active = True
        self.disturbance_start_time = self.state.time
        self._refresh_hemo_instant_effects()
        self.hemo.invalidate_state_cache()
        self._sync_cardiac_state()

    @property
    def disturbance_profile(self) -> str | None:
        return self.config.disturbance_profile

    @disturbance_profile.setter
    def disturbance_profile(self, value: str | None) -> None:
        self.config.disturbance_profile = value

    def set_disturbance_profile(self, profile: str | None):
        """Select a disturbance profile without activating it; None clears it."""
        if profile is not None and not isinstance(profile, str):
            raise ValueError(f"Unknown disturbance profile: {profile!r}")
        profile = profile or None
        self.disturbances = Disturbances(profile)
        self.config.disturbance_profile = profile
        if profile is None:
            self.disturbance_active = False
        elif self.disturbance_active:
            self.disturbance_start_time = self.state.time
        if getattr(self, "_initialized", True):
            self._refresh_hemo_instant_effects()
            self.hemo.invalidate_state_cache()
            self._sync_cardiac_state()

    def stop_disturbance(self, clear_profile: bool = False):
        """Stop the active stimulation profile."""
        clear_profile = _require_bool("clear_profile", clear_profile)
        self.disturbance_active = False
        if clear_profile:
            self.set_disturbance_profile(None)
        self._refresh_hemo_instant_effects()
        self.hemo.invalidate_state_cache()
        self._sync_cardiac_state()

    def set_bair_hugger(self, target_c: float):
        """Set the forced-air warmer target (°C); 0 turns it off, active range 32-43 °C."""
        val = bounded_number("warmer target", target_c, 0.0, 43.0, unit="°C")
        if 0.0 < val < 32.0:
            raise ValueError("warmer target must be 0 °C (off) or between 32 and 43 °C")
        self.state.bair_hugger_target = val

    def set_fluid_warmer(self, enabled: bool):
        """Turn the IV fluid and blood warmer (37 °C) on or off."""
        self.state.fluid_warmer = _require_bool("enabled", enabled)

    def set_surface_cooling(self, on: bool):
        """Start or stop surface cooling; it continues until stopped."""
        on = _require_bool("on", on)
        if on != self.state.surface_cooling:
            self.actions.record(self.state.time, ACTION_COOLING, label="on" if on else "off")
        self.state.surface_cooling = on

    def attempt_intubation(self, technique: str = "dl") -> ActionFeedback | None:
        """Attempt learner intubation with the selected technique, including stimulation on failure."""
        if not isinstance(technique, str):
            choices = ", ".join(INTUBATION_TECHNIQUES)
            raise ValueError(f"Unsupported intubation technique {technique!r}; choose one of: {choices}")
        tech = technique.strip().lower()
        if tech not in INTUBATION_TECHNIQUES:
            choices = ", ".join(INTUBATION_TECHNIQUES)
            raise ValueError(f"Unsupported intubation technique {technique!r}; choose one of: {choices}")
        was_esophageal = self.airway_crisis.esophageal_intubation
        if self.state.airway_mode == AirwayType.FONA:
            return check_airway_removal(self)
        if self.state.airway_mode == AirwayType.ETT and not was_esophageal:
            return None
        feedback = check_intubation(self)
        failed = feedback is not None and feedback.blocked
        self.intubation_start_time = self.state.time
        self._intubation_can_spasm = not failed
        if failed:
            self.actions.record(
                self.state.time,
                ACTION_INTUBATION_ATTEMPT,
                label="failed" if tech == "dl" else f"failed:{tech}",
            )
            return feedback
        result = self.airway_crisis.evaluate_intubation(
            tech,
            prior_mask_ventilation=self._had_mask_ventilation,
            vent_breath_count=self.vent.breath_count,
        )
        self.state.laryngoscopy_attempts = self.airway_crisis.laryngoscopy_attempts
        self.state.laryngoscopy_view = self.airway_crisis.last_view
        self.state.esophageal_intubation = self.airway_crisis.esophageal_intubation
        if not result.placed:
            self.actions.record(
                self.state.time,
                ACTION_INTUBATION_ATTEMPT,
                label="failed" if tech == "dl" else f"failed:{tech}",
            )
            self._sync_paused_respiratory_projection(update_airway=True)
            if self.airway_crisis.laryngoscopy_attempts > 3:
                fail_fb = ActionFeedback(
                    "repeated_laryngoscopy",
                    f"{result.message} More than 3 attempts increases edema and hypoxemia risk.",
                    blocked=True,
                )
            else:
                fail_fb = ActionFeedback(
                    result.code or "failed_laryngoscopy",
                    result.message,
                    blocked=True,
                )
            return combine_feedback(fail_fb, feedback)
        self.actions.record(
            self.state.time,
            ACTION_INTUBATION_ATTEMPT,
            label=(
                ("esophageal" if tech == "dl" else f"esophageal:{tech}")
                if result.esophageal
                else ("placed" if tech == "dl" else f"placed:{tech}")
            ),
        )
        if result.esophageal:
            if not was_esophageal:
                self.actions.record(self.state.time, ACTION_EVENT_START, label="esophageal_intubation")
            self._reset_esophageal_monitors(entering=True)
        elif was_esophageal:
            self.actions.record(self.state.time, ACTION_EVENT_STOP, label="esophageal_intubation")
            self._reset_esophageal_monitors(entering=False)
        else:
            # Replacing or placing a tracheal tube invalidates prior capnography until real breaths occur.
            self._reset_airway_capno()
        self.set_airway_mode("ETT")
        if was_esophageal and not result.esophageal:
            self._sync_one_lung_tracheal_ett(True, reset_depth=True)
        if self.bag_mask_active:
            self.set_bag_mask_ventilation(False)
        repeated_fb: ActionFeedback | None = None
        if self.airway_crisis.laryngoscopy_attempts > 3:
            repeated_fb = ActionFeedback(
                "repeated_laryngoscopy",
                "More than 3 laryngoscopy attempts increases edema and hypoxemia risk.",
                blocked=False,
            )
        note_fb = (
            ActionFeedback("intubation_note", result.message, blocked=False)
            if result.message
            else None
        )
        return combine_feedback(feedback, repeated_fb, note_fb)

    def _reset_airway_capno(self) -> None:
        """Invalidate latched capnography and end-tidal gas readouts on airway replacement."""
        self.capno.reset()
        self.etco2_readout.reset()
        self._light_airway_baseline = None
        self._cos_prev_vol_l = 0.0
        self._cos_quiet_s = 0.0
        self._cos_co2_frac = 0.0
        self.state.capno_co2 = 0.0
        self.state.display_etco2 = 0.0
        self.state.etco2_signal_valid = False
        self.state.et_o2 = self.state.et_sevo = self.state.et_n2o = self.state.et_mac = 0.0

    def _reset_esophageal_monitors(self, *, entering: bool = False) -> None:
        """Clear latched capnography and ventilator breath phase on esophageal transitions."""
        self._reset_airway_capno()
        esoph_mech = self.airway_crisis.esophageal_mech
        esoph_mech.volume = 0.0
        esoph_mech.peep = 0.0
        if entering:
            self.vent._rebase(self.resp_mech, 0.0)
            self.vent._switch(None, esoph_mech)
        else:
            self.vent._switch(None, self.resp_mech)
        self.state.vt = 0.0
        self.airway_sensor.seed(0.0, 0.0, 0.0)

    def _has_active_stimulus(self) -> bool:
        return (
            self.disturbance_active
            or self.intubation_start_time is not None
            or bool(self._airway_stimuli)
            or self._ett_bucking > 1e-4
        )

    def _start_airway_stimulus(self, profile: str, *, can_spasm: bool = True) -> None:
        self._airway_stimuli[profile] = (Disturbances(profile), self.state.time, can_spasm)

    def _stop_airway_spasm_stimulus(self, profile: str) -> None:
        entry = self._airway_stimuli.get(profile)
        if entry is not None and entry[2]:
            self._airway_stimuli[profile] = (entry[0], entry[1], False)

    def attempt_sga(self) -> ActionFeedback | None:
        """Attempt learner placement of a 2nd-generation supraglottic airway."""
        if self.state.airway_mode == AirwayType.FONA:
            return check_airway_removal(self)
        if self.state.airway_mode == AirwayType.SGA:
            return None
        feedback = check_sga_placement(self)
        if feedback is not None and feedback.blocked:
            self._start_airway_stimulus("stim_sga_pulse", can_spasm=False)
            self.actions.record(self.state.time, ACTION_AIRWAY_TOOL, label="sga_failed")
            return feedback
        self._start_airway_stimulus("stim_sga_pulse", can_spasm=True)
        ok, msg = self.airway_crisis.evaluate_sga()
        if not ok:
            self.actions.record(self.state.time, ACTION_AIRWAY_TOOL, label="sga_failed")
            return combine_feedback(ActionFeedback("sga_failed", msg, blocked=True), feedback)
        self.set_airway_mode("SGA")
        if self.bag_mask_active:
            self.set_bag_mask_ventilation(False)
        return feedback

    def perform_fona(self) -> ActionFeedback | None:
        """Perform emergency scalpel-bougie-tube cricothyrotomy (eFONA)."""
        if self.state.airway_mode == AirwayType.FONA:
            return None
        feedback = check_fona(self)
        if feedback is not None and feedback.blocked:
            self.actions.record(self.state.time, ACTION_FONA, label="failed")
            return feedback
        self._start_airway_stimulus("stim_fona_pulse", can_spasm=False)
        self.airway_crisis.fona_performed = True
        self.actions.record(self.state.time, ACTION_FONA, label="performed")
        self.set_airway_mode("FONA")
        if self.bag_mask_active:
            self.set_bag_mask_ventilation(False)
        projection_core.sync_inspired_gas(self)
        runtime_core.update_airway_complications(self, 0.0)
        monitor_core.refresh_instant_alarms(self)
        return feedback

    def set_oral_airway(self, placed: bool) -> ActionFeedback | None:
        """Insert or remove an oropharyngeal airway (OPA) for mask or unsupported airway patency."""
        placed = _require_bool("placed", placed)
        if placed and self.state.airway_mode in (AirwayType.ETT, AirwayType.SGA, AirwayType.FONA):
            raise ValueError("Oropharyngeal airway cannot be placed with an invasive or supraglottic airway")
        if placed and not self.airway_crisis.oral_airway:
            feedback = check_oral_airway(self)
            if feedback is not None and feedback.blocked:
                self._start_airway_stimulus("stim_opa_pulse", can_spasm=False)
                return feedback
        if self.airway_crisis.oral_airway != placed:
            if placed:
                self._start_airway_stimulus("stim_opa_pulse", can_spasm=True)
            else:
                self._stop_airway_spasm_stimulus("stim_opa_pulse")
            self.airway_crisis.oral_airway = placed
            self.state.oral_airway = placed
            self._sync_paused_respiratory_projection()
            self.actions.record(
                self.state.time, ACTION_AIRWAY_TOOL, label="opa_on" if placed else "opa_off",
            )
        return None

    def _interrupt_disconnected_capno(self) -> None:
        """Immediately clear capnography and end-tidal gas readouts when Y-piece sampling is lost."""
        mask_off = (
            self.state.airway_mode == AirwayType.MASK
            and projection_core.effective_mask_seal(self) < 0.05
        )
        if not projection_core.circuit_connected(self) or mask_off:
            if not projection_core.circuit_connected(self):
                self._manual_breath_requested = False
            self.capno.reset()
            self.etco2_readout.interrupt(
                0.0,
                disconnected=True,
                idle_airway=not (self.vent.is_on or self.bag_mask_active),
            )
            self.state.capno_co2 = 0.0
            self.state.etco2 = 0.0
            self.state.display_etco2 = 0.0
            self.state.etco2_signal_valid = False
            self.state.et_o2 = self.state.et_sevo = self.state.et_n2o = self.state.et_mac = 0.0

    def set_two_hand_mask(self, active: bool) -> None:
        """Enable or disable two-handed jaw-thrust mask ventilation (Joffe 2010)."""
        active = _require_bool("active", active)
        if active and self.state.airway_mode != AirwayType.MASK:
            raise ValueError("Two-handed jaw thrust requires facemask airway mode")
        if self.airway_crisis.two_hand_mask != active:
            self.airway_crisis.two_hand_mask = active
            self.state.two_hand_mask = active
            self._interrupt_disconnected_capno()
            self._sync_paused_respiratory_projection()
            self.actions.record(
                self.state.time, ACTION_AIRWAY_TOOL, label="two_hand_on" if active else "two_hand_off",
            )

    def set_difficult_airway(self, profile: str) -> None:
        """Configure difficult airway anatomy ('none', 'anterior_dl', or 'severe_cico')."""
        was_active = self.event_active("difficult_airway")
        self.airway_crisis.set_difficult_profile(profile)
        will_be_active = self.event_active("difficult_airway")
        if was_active != will_be_active:
            action = ACTION_EVENT_START if will_be_active else ACTION_EVENT_STOP
            self.actions.record(self.state.time, action, label="difficult_airway")
        self.state.difficult_airway = self.airway_crisis.difficult_profile
        self.state.laryngoscopy_attempts = self.airway_crisis.laryngoscopy_attempts
        self.state.laryngoscopy_view = self.airway_crisis.last_view
        self._sync_paused_respiratory_projection()

    def arm_esophageal_intubation(self, armed: bool = True) -> None:
        """Arm unrecognized esophageal placement for the next blind direct laryngoscopy."""
        self.airway_crisis.esophageal_armed = _require_bool("armed", armed)

    def set_esophageal_intubation(
        self, active: bool, *, gastric_co2_mmhg: float = ESOPHAGEAL_DEFAULT_CO2_MMHG,
    ) -> None:
        """Directly activate or clear esophageal intubation."""
        active = _require_bool("active", active)
        gastric_co2 = bounded_number("gastric CO2", gastric_co2_mmhg, 0.0, 40.0, unit="mmHg")
        if active:
            self._log_event("esophageal_intubation", True)
            self.airway_crisis.activate_esophageal(
                gastric_co2_mmhg=gastric_co2,
                vent_breath_count=self.vent.breath_count,
            )
            self.state.esophageal_intubation = True
            self._sync_one_lung_tracheal_ett(False)
            if self.state.airway_mode != AirwayType.ETT:
                self.set_airway_mode("ETT")
            self._reset_esophageal_monitors(entering=True)
        else:
            was = self.airway_crisis.esophageal_intubation
            if was:
                self._log_event("esophageal_intubation", False)
            self.airway_crisis.clear_esophageal()
            self.state.esophageal_intubation = False
            if self.state.airway_mode == AirwayType.ETT:
                self._sync_one_lung_tracheal_ett(True, reset_depth=was)
            if was:
                self._reset_esophageal_monitors(entering=False)
        self._sync_paused_respiratory_projection()

    def _sync_airway_dead_space(self) -> None:
        """Keep respiratory and capnograph conducting dead space aligned with the active airway device."""
        effective_mode = (
            AirwayType.NONE.value
            if projection_core.is_esophageal_intubation(self)
            else self.state.airway_mode.value
        )
        if self.resp.set_airway_mode(effective_mode):
            self.capno.set_dead_space(self.resp.vd_deadspace)

    def set_airway_mode(self, mode_str: str):
        """Set the connection directly; learner tube placement uses attempt_intubation."""
        previous_mode = self.state.airway_mode
        was_esophageal = previous_mode == AirwayType.ETT and self.airway_crisis.esophageal_intubation
        try:
            self.state.airway_mode = AirwayType(mode_str)
        except ValueError as exc:
            choices = ", ".join(mode.value for mode in AirwayType)
            raise ValueError(
                f"Unsupported airway mode {mode_str!r}; choose one of: {choices}"
            ) from exc
        self._sync_airway_dead_space()
        if (
            previous_mode in (AirwayType.ETT, AirwayType.SGA, AirwayType.FONA)
            and self.state.airway_mode != previous_mode
        ):
            if previous_mode == AirwayType.SGA:
                self._stop_airway_spasm_stimulus("stim_sga_pulse")
            if was_esophageal:
                self._log_event("esophageal_intubation", False)
                self.airway_crisis.clear_esophageal()
                self.state.esophageal_intubation = False
                self._reset_esophageal_monitors(entering=False)
            elif self.state.airway_mode not in (AirwayType.ETT, AirwayType.SGA, AirwayType.FONA):
                projection_core.sync_inhaled_agents(self)
                projection_core.sync_pk_state(self)
                if (
                    projection_core.loss_of_response(self, dex_sedation=False) >= 0.20
                    and projection_core.extubation_tolerance(self) < 0.65
                ):
                    self._extubation_stimulus_until = self.state.time + 25.0
                if (
                    previous_mode == AirwayType.ETT
                    and getattr(self, "_initialized", True)
                    and not self.state.cardiac_arrest
                    and self.hemo.circulation_fraction() > 0.0
                    and self.cerebral.brainstem_viability > 0.0
                ):
                    self._start_airway_stimulus("stim_extubation_pulse", can_spasm=False)
        if self.state.airway_mode in (AirwayType.ETT, AirwayType.SGA, AirwayType.FONA):
            self._extubation_stimulus_until = min(self._extubation_stimulus_until, 0.0)
            self._airway_stimuli.pop("stim_extubation_pulse", None)
            if self.airway_crisis.oral_airway:
                self.set_oral_airway(False)
        if self.state.airway_mode != AirwayType.MASK:
            if self.airway_crisis.two_hand_mask:
                self.set_two_hand_mask(False)
        if self.state.airway_mode != previous_mode:
            self.actions.record(
                self.state.time, ACTION_AIRWAY, label=self.state.airway_mode.value
            )
        if self.state.airway_mode != AirwayType.ETT:
            self._ett_bucking = 0.0
            self._ett_was_anesthetized = False
            self._sync_one_lung_tracheal_ett(False)
        elif not self.airway_crisis.esophageal_intubation:
            self._sync_one_lung_tracheal_ett(True, reset_depth=(previous_mode != AirwayType.ETT or was_esophageal))
        if projection_core.is_infraglottic_airway(self):
            self.laryngospasm_severity = 0.0
            self.state.laryngospasm = 0.0
        if self.state.airway_mode == AirwayType.NONE and self.bag_mask_active:
            self.set_bag_mask_ventilation(False)
        if (
            getattr(self, "_initialized", True)
            and self.state.airway_mode != previous_mode
            and self.state.airway_mode != AirwayType.NONE
        ):
            self._reset_airway_capno()
        self._interrupt_disconnected_capno()
        self._sync_paused_respiratory_projection()

    def set_mask_seal(self, seal: float):
        """Set the facemask seal fraction, from 0 (open leak) to 1 (tight seal)."""
        val = bounded_number("mask seal", seal, 0.0, 1.0)
        self.mask_seal = 0.0 if val <= 1e-9 else val
        self.state.mask_seal = self.mask_seal
        self._interrupt_disconnected_capno()
        self._sync_paused_respiratory_projection()

    def set_airway_obstruction(self, severity: float):
        self.airway_obstruction_manual = bounded_number("airway obstruction", severity, 0.0, 1.0)
        self._sync_paused_respiratory_projection()

    def set_bronchospasm(self, severity: float):
        self.bronchospasm_manual = bounded_number("bronchospasm", severity, 0.0, 1.0)
        self._sync_paused_respiratory_projection()

    def set_auto_laryngospasm(self, enabled: bool):
        self.auto_laryngospasm_enabled = _require_bool("enabled", enabled)

    def set_ards_shunt(self, fraction: float):
        """Set additional pulmonary right-to-left shunt (0-0.90) for ARDS/ECMO scenarios."""
        self.aeration.extra_shunt = bounded_number("ARDS shunt", fraction, 0.0, 0.90)
        self.resp_mech.sync_viscoelastic_tau()
        self._sync_paused_respiratory_projection()

    def _refresh_extracorporeal_gases_now(self, *, force_pass: bool = False) -> None:
        """Re-evaluate oxygenator outlet and regional arterial gases immediately without advancing time."""
        ecmo = self.extracorporeal
        if not ecmo.is_active:
            return
        st = ecmo.state
        if not force_pass and ecmo._last_pass is None:
            self._seed_extracorporeal_gases()
            projection_core.project_extracorporeal(self)
            return
        hemo_st = self.hemo.state
        pulm_q = max(0.0, hemo_st.pulmonary_flow)
        transport = self.resp.gas_transport
        methb = self.methemoglobin.methb_fraction
        no_oxy_flow = st.blood_flow_l_min <= 1e-6
        if no_oxy_flow:
            st.recirculation_fraction = 0.0
            st.effective_blood_flow_l_min = 0.0
            st.o2_transfer_ml_min = 0.0
            st.co2_removal_ml_min = 0.0
            ecmo.clear_last_pass()
            st.pre_oxy_po2 = float(self.resp._blood_po2[2])
            st.pre_oxy_so2 = float(self.resp._blood_saturations[2] * (1.0 - methb) * 100.0)
            st.post_oxy_po2 = st.pre_oxy_po2
            st.post_oxy_so2 = st.pre_oxy_so2
        else:
            ecmo.step_gas_exchange(
                pulm_q,
                transport.co2[2],
                transport.oxygen[2],
                transport.base[2],
                transport.hb[2],
                self.state.temp_c,
                self.resp._chemistry_for_pool(2),
                pco2_v_guess=self.resp._blood_pressures[2],
                ph_v_guess=self.resp._blood_ph[2],
                po2_v_guess=self.resp._blood_po2[2],
                methb_fraction=methb,
            )
            if st.blood_flow_l_min < 0.05:
                q_blend = clamp01(st.blood_flow_l_min / 0.05)
                ecmo.blend_last_pass_for_low_flow(
                    q_blend,
                    transport.co2[2],
                    transport.oxygen[2],
                    transport.base[2],
                    transport.hb[2],
                    self.state.temp_c,
                    self.resp._chemistry_for_pool(2),
                    methb_fraction=methb,
                )
        self.resp._update_extracorporeal_regional_gases(
            ecmo, ecmo._last_pass, pulm_q, self.state.temp_c,
        )
        projection_core.project_extracorporeal(self)

    def _sync_pulmonary_pressures(
        self,
        *,
        pit: float | None = None,
        settle_pulmonary_transit: bool = False,
    ) -> None:
        """Sync pulmonary pressures using the same regional PaO2 and total PEEP as step_physiology."""
        hemo_pao2 = (
            self.extracorporeal.state.upper_body_pao2
            if self.extracorporeal.is_arterial_support
            else self.resp.upper_arterial_gases[1]
        )
        total_peep = self._total_peep_for_hemo()
        pit_val = (
            projection_core.compute_pit_estimate(self, 0.0, smoothed=True)
            if pit is None
            else pit
        )
        self.hemo.sync_pulmonary_pressures(
            pao2=hemo_pao2,
            peep_cmH2O=total_peep,
            sepsis_sev=self.sepsis.severity,
            pit=pit_val,
            settle_pulmonary_transit=settle_pulmonary_transit,
        )

    def _pending_cpb_reservoir_volume_ml(self) -> float:
        return sum(vol for vol, _, _, _, _ in self._pending_cpb_reservoir_fluids)

    def _apply_extracorporeal_fluid_hemodilution(
        self,
        volume_ml: float,
        norm_kind: str,
        hct: float,
        fluid_temp: float | None,
        *,
        require_added: bool,
        sync_post: bool,
    ) -> float:
        """Mix extracorporeal prime or reservoir fluid into blood, coagulation, lactate, and thermal pools."""
        st = self.extracorporeal.state
        before_bv = self.hemo.blood_volume
        before_pv = self.hemo.fluids.plasma_l * 1000.0
        rbc_pre = self.hemo.active_red_cell_volume_ml
        self.hemo.add_volume(
            volume_ml, hematocrit=hct, retention_fraction=1.0, label=norm_kind, suppress_tde=True,
        )
        added_bv = max(0.0, self.hemo.blood_volume - before_bv)
        if require_added and added_bv <= 0.0:
            return added_bv
        self.lactate.sync_volume_and_infusion(
            self.hemo.fluids.lactate_volume_l,
            self.hemo.fluids.consume_lactate_loss_l(),
            self.hemo.fluids.infused_l_lactate_mmol,
        )
        eff_flow = max(
            self.hemo.state.co,
            st.blood_flow_l_min if self.extracorporeal.is_arterial_support else 0.0,
        )
        mix_circ = self.hemo.circulation_fraction(eff_flow)
        if hct > 0.0:
            added_rbc = max(0.0, self.hemo.active_red_cell_volume_ml - rbc_pre)
            if added_rbc > 0.0:
                self.methemoglobin.dilute_red_cells(rbc_pre, added_rbc, circulation=mix_circ)
        coag_ph = projection_core.regional_arterial_gases(self, "upper")[3]
        self.coagulation.record_hemodilution(
            before_pv,
            self.hemo.fluids.plasma_l * 1000.0,
            before_bv,
            self.hemo.blood_volume,
            temp_c=self.state.temp_c,
            ph=coag_ph,
            ionized_calcium_mmol_l=self.hemo.fluids.arterial_ionized_calcium(coag_ph),
            circulation=mix_circ,
        )
        is_blood = norm_kind == "blood" or hct > 0.0
        if fluid_temp is not None:
            self.thermal.add_fluid_heat_j(
                added_bv if require_added else volume_ml,
                fluid_temp,
                self.state.temp_c,
                is_blood=is_blood,
                extracorporeal=True,
            )
        if sync_post:
            if self.extracorporeal.is_arterial_support:
                self.hemo._ecmo_arterial_flow_l_min = max(0.0, float(st.blood_flow_l_min))
            self.hemo.invalidate_state_cache()
            self._sync_acid_base_from_fluids()
            elec_ph = projection_core.regional_arterial_gases(self, "coronary")[3]
            self.hemo.sync_electrolyte_effects(elec_ph)
        return added_bv

    def _apply_cpb_reservoir_fluid_mix(
        self, volume_ml: float, norm_kind: str, hct: float, fluid_temp: float | None,
    ) -> float:
        """Mix added CPB reservoir fluid into blood, coagulation, lactate, and thermal pools."""
        return self._apply_extracorporeal_fluid_hemodilution(
            volume_ml, norm_kind, hct, fluid_temp, require_added=True, sync_post=True,
        )

    def _mix_pending_cpb_reservoir_fluids(self, max_ml: float | None) -> float:
        """Mix up to max_ml (or all, when None) of queued reservoir then tubing prime fluids into patient pools."""
        if not self._pending_cpb_reservoir_fluids:
            return 0.0
        if max_ml is not None and (not math.isfinite(max_ml) or max_ml <= 0.0):
            return 0.0
        # Drain reservoir contents ahead of fixed tubing prime so emptying the reservoir
        # always delivers added blood/fluids rather than stranding them behind tubing prime.
        ordered = [
            item for item in self._pending_cpb_reservoir_fluids if item[4] != "tubing_prime"
        ] + [
            item for item in self._pending_cpb_reservoir_fluids if item[4] == "tubing_prime"
        ]
        budget = math.inf if max_ml is None else float(max_ml)
        mixed_total = 0.0
        remaining: list[tuple[float, str, float, float | None, str]] = []
        for idx, (vol, norm_kind, hct, fluid_temp, src) in enumerate(ordered):
            if budget <= 1e-6:
                remaining.extend(ordered[idx:])
                break
            take = vol if (max_ml is None or vol - budget <= 1e-6) else budget
            self._apply_cpb_reservoir_fluid_mix(take, norm_kind, hct, fluid_temp)
            mixed_total += take
            if max_ml is not None:
                budget = max(0.0, budget - take)
            left = vol - take
            if left > 1e-6:
                remaining.append((left, norm_kind, hct, fluid_temp, src))
        self._pending_cpb_reservoir_fluids = remaining
        self.hemo.extracorporeal_volume_ml = max(
            0.0, self.extracorporeal.total_circuit_mixing_volume_ml - self._pending_cpb_reservoir_volume_ml(),
        )
        return mixed_total

    def _evaluate_cpb_reperfusion_rhythm(
        self, last_proto: str, had_breakthrough: bool, *, from_cardioplegia: bool = False,
    ) -> None:
        """Roll reperfusion VF vs restored pre-clamp/sinus rhythm when coronary perfusion returns."""
        _, _, silent = runtime_core.myocardial_substrate(self, include_cardioplegia=False)
        if silent:
            return
        if (
            not from_cardioplegia
            and self.hemo.rhythm_type == RhythmType.VFIB
            and not self.extracorporeal.state.cardioplegia_arrest
        ):
            return
        # Calibrated reperfusion VF probability on cross-clamp release, anchored to
        # spontaneous-rhythm return in Ad 2018 (97.7% del Nido vs 81.6% whole-blood
        # microplegia, extended to Buckberg) and raised by breakthrough, hypothermia, low energy, or low K+.
        p_vf = 0.02 if last_proto == "del_nido" else 0.18
        if had_breakthrough:
            p_vf = min(0.80, p_vf + 0.30)
        myo_temp = projection_core.effective_myocardial_temp_c(self)
        if myo_temp < 34.0:
            p_vf = min(0.85, p_vf + 0.35 * clamp01((34.0 - myo_temp) / 6.0))
        if self.hemo.coronary.energy_reserve < 0.65:
            p_vf = min(0.85, p_vf + 0.35 * (0.65 - self.hemo.coronary.energy_reserve) / 0.65)
        if self.hemo.fluids.arterial_potassium < 3.5:
            p_vf = min(0.85, p_vf + 0.12)
        reperf_draw = getattr(self._shock_rng, "base_random", self._shock_rng.random)()
        if reperf_draw < p_vf:
            self.hemo.rhythm_type = RhythmType.VFIB
            self.defibrillator.waiting_for_r = False
        else:
            restore = self._pre_clamp_rhythm
            self.hemo.rhythm_type = (
                restore
                if restore is not None and restore not in (RhythmType.ASYSTOLE, RhythmType.VFIB, RhythmType.VTACH)
                else RhythmType.SINUS
            )

    def _trigger_pending_cpb_reperfusion(self) -> None:
        if self._pending_cpb_reperfusion is None:
            return
        last_proto, had_breakthrough = self._pending_cpb_reperfusion
        self._pending_cpb_reperfusion = None
        self.extracorporeal.cardioplegia.reperfusion_pending = False
        self._evaluate_cpb_reperfusion_rhythm(last_proto, had_breakthrough, from_cardioplegia=True)
        self._pre_clamp_rhythm = None

    def _sync_extracorporeal_state(
        self,
        *,
        refresh_gases: bool = False,
        settle_pulmonary_transit: bool = False,
    ) -> None:
        ecmo = self.extracorporeal
        st = ecmo.state
        pending_ml = self._pending_cpb_reservoir_volume_ml()
        self.hemo.extracorporeal_volume_ml = max(0.0, ecmo.total_circuit_mixing_volume_ml - pending_ml)
        if ecmo.is_cpb:
            stressed_ml, eff_mcfp, drain_cond_scale, back_p = self.hemo.cpb_venous_drainage_inputs()
            min_pat_bv = max(BLOOD_VOLUME_MIN, self.hemo.unstressed_volume * 0.80)
            st.venous_drainage_l_min = ecmo.estimate_cpb_venous_drainage(
                stressed_ml,
                eff_mcfp,
                self.hemo.patient_blood_volume,
                min_pat_bv,
                drain_conductance_scale=drain_cond_scale,
                outflow_backpressure_mmhg=back_p,
            )
        if self._pending_cpb_reperfusion is not None and ecmo.is_cpb and not st.aortic_cross_clamp:
            if (st.blood_flow_l_min + max(0.0, self.hemo.state.intrinsic_co)) > CPB_REPERFUSION_FLOW_L_MIN and ecmo.cardioplegia.protection < 0.25:
                self._trigger_pending_cpb_reperfusion()
        if ecmo.is_cpb:
            ecmo.sync_paused_cardioplegia(
                isolated=projection_core.is_cpb_isolated(self),
                viscosity_ratio=projection_core.blood_viscosity_ratio(self),
            )
        if ecmo.is_vv:
            st.recirculation_fraction = recirculation_fraction(
                st.blood_flow_l_min, max(0.0, self.hemo.state.pulmonary_flow), st.cannulation,
            )
            st.effective_blood_flow_l_min = st.blood_flow_l_min * (1.0 - st.recirculation_fraction)
        self._sync_hemo_extracorporeal_flags()
        self.hemo.sync_blood_viscosity(self.state.temp_c)
        if ecmo.is_active:
            ecmo.compute_heat_exchanger_watts(self.state.temp_c)
        self._sync_pulmonary_pressures(settle_pulmonary_transit=settle_pulmonary_transit)
        self.hemo.invalidate_state_cache()
        self._sync_cardiac_state(force_ecmo_gases=refresh_gases)
        projection_core.project_extracorporeal(self)
        if not self.running and getattr(self, "_initialized", True) and not getattr(self, "_in_ecmo_sync", False):
            self._in_ecmo_sync = True
            try:
                self._sync_paused_respiratory_projection()
            finally:
                self._in_ecmo_sync = False
        monitor_core.refresh_instant_alarms(self)

    @staticmethod
    def _normalize_prime_label(label: str) -> str:
        if not isinstance(label, str):
            raise ValueError(f"Unknown circuit prime fluid: {label!r}")
        norm = label.strip().lower()
        if norm == "albumin":
            return "colloid"
        if norm in ("plasma_lyte", "plasma-lyte", "plasmalyte_148", "plasmalyte_a"):
            return "plasmalyte"
        if norm not in ("crystalloid", "plasmalyte", "saline", "colloid", "blood"):
            raise ValueError(f"Unknown circuit prime fluid: {label!r}")
        return norm

    @classmethod
    def _resolve_prime_fluid(cls, prime_label: str, prime_hematocrit: float | None) -> tuple[str, float]:
        norm = cls._normalize_prime_label(prime_label)
        if norm == "blood":
            hct = 0.55 if prime_hematocrit is None else bounded_number(
                "prime hematocrit", prime_hematocrit, 0.01, MAX_HEMATOCRIT,
            )
            return norm, hct
        if prime_hematocrit is not None:
            hct_val = bounded_number("prime hematocrit", prime_hematocrit, 0.0, MAX_HEMATOCRIT)
            if hct_val > 0.0:
                raise ValueError(f"prime_hematocrit > 0 requires prime_label='blood', got {prime_label!r}")
        return norm, 0.0

    def _seed_extracorporeal_gases(self) -> None:
        """Seed pre/post/regional extracorporeal gases from current patient gases before stepping."""
        st = self.extracorporeal.state
        r = self.resp.state
        if self.resp.has_regional_arterial_pools:
            st.upper_body_sao2, st.upper_body_pao2, st.upper_body_paco2_37, st.upper_body_ph_37 = (
                self.resp.upper_arterial_gases
            )
            st.lower_body_sao2, st.lower_body_pao2, st.lower_body_paco2_37, st.lower_body_ph_37 = (
                self.resp.lower_arterial_gases
            )
            st.coronary_sao2, st.coronary_pao2, st.coronary_paco2_37, st.coronary_ph_37 = (
                self.resp.coronary_arterial_gases
            )
        else:
            st.upper_body_sao2 = st.lower_body_sao2 = st.coronary_sao2 = float(r.sao2)
            st.upper_body_pao2 = st.lower_body_pao2 = st.coronary_pao2 = float(r.p_arterial_o2)
            st.upper_body_paco2_37 = st.lower_body_paco2_37 = st.coronary_paco2_37 = float(r.pa_co2_37)
            st.upper_body_ph_37 = st.lower_body_ph_37 = st.coronary_ph_37 = float(r.ph_37)
        st.pre_oxy_po2 = float(self.resp._blood_po2[2])
        st.pre_oxy_so2 = float(
            self.resp._blood_saturations[2] * 100.0 * (1.0 - self.methemoglobin.methb_fraction)
        )
        st.post_oxy_po2 = float(r.p_arterial_o2)
        st.post_oxy_so2 = float(r.sao2)

    def _apply_closed_circuit_drainage_limit(self) -> None:
        ecmo = self.extracorporeal
        if ecmo.is_active and not ecmo.is_cpb:
            ecmo.apply_closed_circuit_drainage_limit(
                self.hemo._calc_stressed_volume(),
                self.hemo.patient_blood_volume,
                BLOOD_VOLUME_MIN,
                vr_max_l_min=self.hemo.closed_circuit_vr_max_l_min(),
            )

    def _sync_coagulation_now(self, *, circulation: float | None = None) -> None:
        coag_ph, coag_ica = projection_core.arterial_ph_and_ica(self, "upper")
        circ = self.hemo.circulation_fraction() if circulation is None else circulation
        self.coagulation.sync_state(
            self._pk_heparin,
            self._pk_protamine,
            temp_c=self.state.temp_c,
            ph=coag_ph,
            hematocrit=self.hemo.arterial_hematocrit,
            baseline_hct=self.hemo.baseline_hct,
            circulation=circ,
            ionized_calcium_mmol_l=coag_ica,
            plasma_volume_ml=self.hemo.coag_plasma_volume_ml,
            blood_volume_ml=self.hemo.coag_blood_volume_ml,
            cpb_active=self.extracorporeal.is_cpb,
            cpb_flow_fraction=(
                clamp01(self.extracorporeal.state.blood_flow_l_min / 0.5)
                if self.extracorporeal.is_cpb
                else 0.0
            ),
            capillary_leak_ml=self.hemo.capillary_protein_leak_ml,
            thrombolysis_level=self.embolism.thrombolysis_level,
            txa_plasma_mg_l=self._pk_txa.state.c1,
        )
        coag_st = self.coagulation.state
        self.state.heparin_u_ml = coag_st.heparin_u_ml
        self.state.protamine_ug_ml = coag_st.protamine_ug_ml
        self.state.act_s = coag_st.act_s
        self.state.protamine_reaction = coag_st.protamine_reaction_active
        self.state.fibrinogen_g_l = coag_st.fibrinogen_g_l
        self.state.platelets_10e9_l = coag_st.platelets_10e9_l
        self.state.inr = coag_st.inr

    def _sync_acid_base_from_fluids(self) -> None:
        """Apply immediate fluid-balance blood sync into respiratory acid-base and state fields."""
        hemo_st = self.hemo.state
        pulm_flow = hemo_st.pulmonary_flow if self.extracorporeal.is_active else None
        hb = self.hemo.hb_conc
        hct = self.hemo.get_hematocrit()
        bv_ml = self.hemo.blood_volume
        circ = self.hemo.circulation_fraction(hemo_st.co)
        self.resp.sync_fluid_balance_now(
            hb,
            hct,
            bv_ml,
            circulation=circ,
            pulmonary_flow=pulm_flow,
        )
        projection_core.record_resp_fluid_sync(self, hb, hct, bv_ml, circ, pulm_flow)
        resp_state = self.resp.state
        self.state.pa_co2 = float(resp_state.pa_co2)
        self.state.ph = float(resp_state.ph)
        self.state.hco3 = float(resp_state.hco3)
        self.state.base_excess = float(resp_state.base_excess)
        self.state.pao2 = float(resp_state.p_arterial_o2)
        self.state.sao2 = float(resp_state.sao2)

    def _finish_extracorporeal_start(
        self,
        action_label: str,
        blood_flow_l_min: float,
        prime_ml: float,
        prime_label: str,
        prime_hematocrit: float,
    ) -> None:
        ecmo = self.extracorporeal
        st = ecmo.state
        if ecmo._last_pass is None:
            self._seed_extracorporeal_gases()
        # Apply closed-circuit drainage limits before deciding whether prime mixes immediately,
        # so zero-venous-return starts defer prime instead of diluting at 0.0 L/min flow.
        self._apply_closed_circuit_drainage_limit()
        if ecmo.is_arterial_support:
            self._sync_hemo_extracorporeal_flags(active=True, invalidate=True)
        eff_start_flow = (
            max(self.hemo.state.co, st.blood_flow_l_min)
            if ecmo.is_arterial_support
            else max(0.0, self.hemo.state.co)
        )
        # Smoothly ramp immediate prime mixing from 0 at zero exchange flow to 100% at >= 1.0 L/min,
        # deferring the remainder so low-flow or fully recirculating VV starts mix progressively.
        q_exch_start = ecmo.exchange_flow_l_min(
            native_pulmonary_flow=self.hemo.state.pulmonary_flow,
            isolated=ecmo.is_cpb and projection_core.is_cpb_isolated(self),
        )
        imm_frac = clamp01(q_exch_start / 1.0)
        mixed_prime_now = False
        if prime_ml > 0.0:
            is_blood = prime_label == "blood" or prime_hematocrit > 0.0
            if st.heater_cooler_on:
                prime_temp = 37.0
            else:
                prime_temp = 37.0 if self.state.fluid_warmer else (6.0 if is_blood else 21.0)
            imm_prime = prime_ml * imm_frac
            rem_prime = prime_ml - imm_prime
            if imm_prime > 1e-6:
                runtime_core.sync_all_circulation(self, self.hemo.circulation_fraction(eff_start_flow))
                self._apply_extracorporeal_fluid_hemodilution(
                    imm_prime, prime_label, prime_hematocrit, prime_temp,
                    require_added=False, sync_post=False,
                )
                mixed_prime_now = True
            if rem_prime > 1e-6:
                if ecmo.is_cpb:
                    tubing_share = clamp01(float(st.primed_volume_ml) / prime_ml)
                    tubing_rem = rem_prime * tubing_share
                    res_rem = rem_prime - tubing_rem
                    if res_rem > 1e-6:
                        self._pending_cpb_reservoir_fluids.append(
                            (res_rem, prime_label, prime_hematocrit, prime_temp, "reservoir_prime"),
                        )
                    if tubing_rem > 1e-6:
                        self._pending_cpb_reservoir_fluids.append(
                            (tubing_rem, prime_label, prime_hematocrit, prime_temp, "tubing_prime"),
                        )
                else:
                    self._pending_cpb_reservoir_fluids.append(
                        (rem_prime, prime_label, prime_hematocrit, prime_temp, "tubing_prime"),
                    )
        # Apply circuit mixing volume before drainage limits so closed-circuit patient volume is exact.
        pending_ml = self._pending_cpb_reservoir_volume_ml()
        self.hemo.extracorporeal_volume_ml = max(0.0, ecmo.total_circuit_mixing_volume_ml - pending_ml)
        self._apply_closed_circuit_drainage_limit()
        if not ecmo.is_cpb:
            self.state.alarms.pop("ReservoirLow", None)
            self.state.alarms.pop("CSPressure", None)
        if mixed_prime_now:
            # Update acid-base and electrolytes before cardiac/pacing sync so paused pacing
            # capture, threshold, and viscosity-adjusted SVR match the first forward step.
            if ecmo.is_arterial_support:
                self.hemo._ecmo_arterial_flow_l_min = max(0.0, float(st.blood_flow_l_min))
                self.hemo.invalidate_state_cache()
            self._sync_acid_base_from_fluids()
            elec_ph = projection_core.regional_arterial_gases(self, "coronary")[3]
            self.hemo.sync_electrolyte_effects(elec_ph)
            self.hemo.invalidate_state_cache()
        cpb_pending_drain = (
            ecmo.is_cpb
            and st.blood_flow_l_min <= 1e-6
            and st.target_blood_flow_l_min > 1e-6
            and st.venous_clamp_open > 1e-6
            and st.sweep_gas_l_min > 1e-6
        )
        self._sync_extracorporeal_state(
            refresh_gases=not cpb_pending_drain,
            settle_pulmonary_transit=ecmo.is_arterial_support,
        )
        if cpb_pending_drain and ecmo._last_pass is None:
            self._seed_extracorporeal_gases()
            projection_core.project_extracorporeal(self)
            monitor_core.refresh_instant_alarms(self)
        if action_label:
            self.actions.record(self.state.time, ACTION_EXTRACORPOREAL, label=action_label, amount=blood_flow_l_min)

    def _start_extracorporeal(
        self,
        mode: str,
        *,
        blood_flow_l_min: float,
        sweep_gas_l_min: float,
        sweep_fio2: float,
        sweep_sevo_percent: float,
        membrane_type: MembraneType | str,
        membrane_area_m2: float | None,
        prime_volume_ml: float | None,
        prime_label: str,
        prime_hematocrit: float | None,
        heater_cooler_on: bool,
        water_target_c: float,
        cannulation: CannulationType | str | None = None,
        sweep_fco2: float = 0.0,
        initial_reservoir_ml: float = 800.0,
        blood_gas_strategy: BloodGasManagement | str = BloodGasManagement.ALPHA_STAT,
        lv_vent_l_min: float = 0.0,
        venous_clamp_open: float = 1.0,
        bypass_alarm_mode: bool | None = None,
    ) -> None:
        """Validate, transition modes if needed, and start VV ECMO, VA ECMO, or CPB."""
        alarm_mode = (
            _require_bool("bypass_alarm_mode", bypass_alarm_mode)
            if mode != "vv_ecmo"
            else False
        )
        hc_on = _require_bool("heater_cooler_on", heater_cooler_on)
        sevo_pct = bounded_number("oxygenator sevoflurane", sweep_sevo_percent, 0.0, 8.0, unit="%")
        sevo_pct = 0.0 if sevo_pct <= 1e-6 else sevo_pct
        if not self.config.sevoflurane_enabled:
            sevo_pct = 0.0
        blood_flow_l_min = _snap_tiny_zero(blood_flow_l_min)
        sweep_gas_l_min = _snap_tiny_zero(sweep_gas_l_min)
        sweep_fco2 = _snap_tiny_zero(sweep_fco2)
        lv_vent_l_min = _snap_tiny_zero(lv_vent_l_min)
        venous_clamp_open = _snap_tiny_zero(venous_clamp_open)
        norm_label, hct = self._resolve_prime_fluid(prime_label, prime_hematocrit)
        common_kwargs: dict[str, Any] = {
            "blood_flow_l_min": blood_flow_l_min,
            "sweep_gas_l_min": sweep_gas_l_min,
            "sweep_fio2": sweep_fio2,
            "sweep_sevo_percent": sevo_pct,
            "membrane_type": membrane_type,
            "membrane_area_m2": membrane_area_m2,
            "prime_volume_ml": prime_volume_ml,
            "water_target_c": water_target_c,
        }
        ec = self.extracorporeal
        ec.validate_start(
            mode,
            **common_kwargs,
            sweep_fco2=sweep_fco2,
            cannulation=cannulation,
            initial_reservoir_ml=initial_reservoir_ml,
            blood_gas_strategy=blood_gas_strategy,
            lv_vent_l_min=lv_vent_l_min,
            venous_clamp_open=venous_clamp_open,
        )
        start_kwargs: dict[str, Any] = {**common_kwargs, "heater_cooler_on": hc_on, "core_temp_c": self.state.temp_c}
        if mode == "vv_ecmo":
            fresh = not ec.is_vv
            if ec.is_active and not ec.is_vv:
                was_arterial = ec.is_arterial_support
                self.stop_extracorporeal(reinfuse=False, reinfuse_reservoir=True)
                if was_arterial and (
                    self.hemo.rhythm_type not in PULSELESS_RHYTHMS or self.hemo._pacing_captured
                ):
                    self._sync_pulmonary_pressures(settle_pulmonary_transit=True)
                    self.hemo.invalidate_state_cache()
                    runtime_core.sync_all_circulation(self, self.hemo.circulation_fraction(self.hemo.state.co))
            prime_ml = ec.start_vv_ecmo(
                **start_kwargs,
                cannulation=CannulationType.FEM_JUG if cannulation is None else cannulation,
            )
        elif mode == "va_ecmo":
            fresh = not ec.is_va
            if ec.is_active and not ec.is_va:
                self.stop_extracorporeal(reinfuse=False, reinfuse_reservoir=True)
            prime_ml = ec.start_va_ecmo(
                **start_kwargs,
                cannulation=CannulationType.PERIPHERAL_FEM if cannulation is None else cannulation,
                lv_vent_l_min=lv_vent_l_min,
            )
            ec.set_bypass_alarm_mode(alarm_mode)
        else:
            fresh = not ec.is_cpb
            if ec.is_active and not ec.is_cpb:
                self.stop_extracorporeal(reinfuse=False)
            prime_ml = ec.start_cpb(
                **start_kwargs,
                sweep_fco2=sweep_fco2,
                initial_reservoir_ml=initial_reservoir_ml,
                blood_gas_strategy=blood_gas_strategy,
                lv_vent_l_min=lv_vent_l_min,
                venous_clamp_open=venous_clamp_open,
                bypass_alarm_mode=alarm_mode,
            )
        self._finish_extracorporeal_start(
            f"start_{mode}" if fresh else "", blood_flow_l_min, prime_ml, norm_label, hct,
        )

    def start_vv_ecmo(
        self,
        *,
        blood_flow_l_min: float = 4.0,
        sweep_gas_l_min: float = 4.0,
        sweep_fio2: float = 1.0,
        sweep_sevo_percent: float = 0.0,
        cannulation: CannulationType | str = CannulationType.FEM_JUG,
        membrane_type: MembraneType | str = MembraneType.PMP,
        membrane_area_m2: float | None = None,
        prime_volume_ml: float | None = None,
        prime_label: str = "crystalloid",
        prime_hematocrit: float | None = None,
        heater_cooler_on: bool = True,
        water_target_c: float = 37.0,
    ) -> None:
        """Initiate venovenous ECMO with optional circuit prime hemodilution."""
        self._start_extracorporeal(
            "vv_ecmo",
            blood_flow_l_min=blood_flow_l_min,
            sweep_gas_l_min=sweep_gas_l_min,
            sweep_fio2=sweep_fio2,
            sweep_sevo_percent=sweep_sevo_percent,
            cannulation=cannulation,
            membrane_type=membrane_type,
            membrane_area_m2=membrane_area_m2,
            prime_volume_ml=prime_volume_ml,
            prime_label=prime_label,
            prime_hematocrit=prime_hematocrit,
            heater_cooler_on=heater_cooler_on,
            water_target_c=water_target_c,
        )

    def start_va_ecmo(
        self,
        *,
        blood_flow_l_min: float = 4.0,
        sweep_gas_l_min: float = 4.0,
        sweep_fio2: float = 1.0,
        sweep_sevo_percent: float = 0.0,
        cannulation: CannulationType | str = CannulationType.PERIPHERAL_FEM,
        membrane_type: MembraneType | str = MembraneType.PMP,
        membrane_area_m2: float | None = None,
        prime_volume_ml: float | None = None,
        prime_label: str = "crystalloid",
        prime_hematocrit: float | None = None,
        heater_cooler_on: bool = True,
        water_target_c: float = 37.0,
        lv_vent_l_min: float = 0.0,
        bypass_alarm_mode: bool = False,
    ) -> None:
        """Initiate venoarterial ECMO (peripheral femoral or central)."""
        self._start_extracorporeal(
            "va_ecmo",
            blood_flow_l_min=blood_flow_l_min,
            sweep_gas_l_min=sweep_gas_l_min,
            sweep_fio2=sweep_fio2,
            sweep_sevo_percent=sweep_sevo_percent,
            cannulation=cannulation,
            membrane_type=membrane_type,
            membrane_area_m2=membrane_area_m2,
            prime_volume_ml=prime_volume_ml,
            prime_label=prime_label,
            prime_hematocrit=prime_hematocrit,
            heater_cooler_on=heater_cooler_on,
            water_target_c=water_target_c,
            lv_vent_l_min=lv_vent_l_min,
            bypass_alarm_mode=bypass_alarm_mode,
        )

    def start_cpb(
        self,
        *,
        blood_flow_l_min: float = 4.5,
        sweep_gas_l_min: float = 3.0,
        sweep_fio2: float = 0.80,
        sweep_fco2: float = 0.0,
        sweep_sevo_percent: float = 0.0,
        membrane_type: MembraneType | str = MembraneType.MICROPOROUS,
        membrane_area_m2: float | None = None,
        prime_volume_ml: float | None = None,
        initial_reservoir_ml: float = 800.0,
        prime_label: str = "crystalloid",
        prime_hematocrit: float | None = None,
        blood_gas_strategy: BloodGasManagement | str = BloodGasManagement.ALPHA_STAT,
        heater_cooler_on: bool = True,
        water_target_c: float = 37.0,
        lv_vent_l_min: float = 0.0,
        venous_clamp_open: float = 1.0,
        bypass_alarm_mode: bool = True,
    ) -> None:
        """Initiate cardiopulmonary bypass with an open venous reservoir."""
        self._start_extracorporeal(
            "cpb",
            blood_flow_l_min=blood_flow_l_min,
            sweep_gas_l_min=sweep_gas_l_min,
            sweep_fio2=sweep_fio2,
            sweep_fco2=sweep_fco2,
            sweep_sevo_percent=sweep_sevo_percent,
            membrane_type=membrane_type,
            membrane_area_m2=membrane_area_m2,
            prime_volume_ml=prime_volume_ml,
            initial_reservoir_ml=initial_reservoir_ml,
            prime_label=prime_label,
            prime_hematocrit=prime_hematocrit,
            blood_gas_strategy=blood_gas_strategy,
            heater_cooler_on=heater_cooler_on,
            water_target_c=water_target_c,
            lv_vent_l_min=lv_vent_l_min,
            venous_clamp_open=venous_clamp_open,
            bypass_alarm_mode=bypass_alarm_mode,
        )

    def stop_extracorporeal(self, *, reinfuse: bool = False, reinfuse_reservoir: bool = False) -> None:
        """Stop active ECMO or CPB support.

        ``reinfuse=True`` returns all tubing and reservoir volume (taking precedence over
        ``reinfuse_reservoir``); ``reinfuse=False, reinfuse_reservoir=True`` returns CPB
        reservoir blood and added fluids while discarding fixed tubing prime.
        """
        reinfuse = _require_bool("reinfuse", reinfuse)
        reinfuse_reservoir = _require_bool("reinfuse_reservoir", reinfuse_reservoir)
        if not self.extracorporeal.is_active:
            return
        prev_ec_vol = max(0.0, float(self.hemo.extracorporeal_volume_ml))
        queued_pending = list(self._pending_cpb_reservoir_fluids)
        self._pending_cpb_reservoir_fluids.clear()
        was_cpb_arrested = self.extracorporeal.is_cpb and (
            self.extracorporeal.state.cardioplegia_arrest
            or self.extracorporeal.cardioplegia.protection >= 0.25
        )
        self._pending_cpb_reperfusion = None
        self._pre_clamp_rhythm = None
        pending_to_flush: list[tuple[float, str, float, float | None, str]] = []
        if reinfuse:
            discard_ml = 0.0
            pending_to_flush = queued_pending
        elif reinfuse_reservoir and self.extracorporeal.is_cpb:
            # Return drained patient blood and added reservoir fluids while discarding fixed tubing prime
            # (trimming unmixed tubing prime first and capping flushed additions to current reservoir volume).
            unmixed_tubing_ml = sum(vol for vol, _, _, _, src in queued_pending if src == "tubing_prime")
            res_cap = max(0.0, float(self.extracorporeal.state.reservoir_volume_ml))
            for vol, norm_kind, hct, fluid_temp, src in queued_pending:
                if src != "reservoir_added" or res_cap <= 1e-6:
                    continue
                take = vol if vol - res_cap <= 1e-6 else res_cap
                pending_to_flush.append((take, norm_kind, hct, fluid_temp, src))
                res_cap = max(0.0, res_cap - take)
            prime_to_discard = max(0.0, float(self.extracorporeal.state.primed_volume_ml) - unmixed_tubing_ml)
            discard_ml = min(prev_ec_vol, prime_to_discard)
        else:
            discard_ml = prev_ec_vol
        discard_frac = clamp01(discard_ml / prev_ec_vol) if prev_ec_vol > 0.0 and discard_ml > 0.0 else 0.0
        keep_reservoir_cpg = reinfuse or (reinfuse_reservoir and self.extracorporeal.is_cpb)
        if discard_frac > 0.0:
            self.thermal.scale_pending_extracorporeal_heat(1.0 - discard_frac)
        elif not keep_reservoir_cpg:
            self.thermal.scale_pending_extracorporeal_heat(0.0)
        if not keep_reservoir_cpg:
            self._pending_cpg_k_meq = 0.0
            self._pending_cpg_mg_mmol = 0.0
            self._pending_cpg_lido_mg = 0.0
            self._pending_cpg_heat_j = 0.0
        self.extracorporeal.stop(core_temp_c=self.state.temp_c)
        if was_cpb_arrested:
            self.hemo.rhythm_type = RhythmType.ASYSTOLE
            self.arrhythmias.reset()
            self.defibrillator.waiting_for_r = False
            self.hemo.invalidate_state_cache()
            self.state.rhythm_type = RhythmType.ASYSTOLE
        self.hemo.extracorporeal_volume_ml = 0.0
        self._sync_hemo_extracorporeal_flags(active=False, invalidate=True)
        runtime_core.sync_all_circulation(self, self.hemo.circulation_fraction(self.hemo.state.co))
        # Preserve regional arterial gas and volatile pools across stop/restart so
        # differential hypoxemia and anesthetic gradients wash out only via actual blood flow.
        for v_pk in (self.pk_sevo, self.pk_n2o):
            v_pk._last_p_pa = None
            v_pk.last_exhaust_fraction = 0.0
        if discard_ml > 0.0:
            before_pv = self.hemo.fluids.plasma_l * 1000.0
            before_bv = self.hemo.blood_volume
            self.hemo.add_volume(-discard_ml, suppress_tde=True)
            self.coagulation.record_circuit_discard(
                before_pv, self.hemo.fluids.plasma_l * 1000.0, before_bv, self.hemo.blood_volume,
            )
            self.lactate.sync_volume_and_infusion(
                self.hemo.fluids.lactate_volume_l,
                self.hemo.fluids.consume_lactate_loss_l(),
                self.hemo.fluids.infused_l_lactate_mmol,
            )
            self._sync_acid_base_from_fluids()
            self.hemo.sync_electrolyte_effects(projection_core.regional_arterial_gases(self, "coronary")[3])
        for vol, norm_kind, hct, fluid_temp, _ in pending_to_flush:
            self._apply_cpb_reservoir_fluid_mix(vol, norm_kind, hct, fluid_temp)
        for key in ("ReservoirLow", "CSPressure", "VenousSuction", "RewarmGradient"):
            self.state.alarms.pop(key, None)
        self._pk_hemo_scale_cache = None
        self._refresh_hemo_instant_effects()
        self._sync_extracorporeal_state()
        self.actions.record(self.state.time, ACTION_EXTRACORPOREAL, label="stop")

    def set_ecmo_flow(self, l_min: float) -> None:
        self.apply_extracorporeal_settings(blood_flow=l_min)

    def set_ecmo_sweep(self, l_min: float) -> None:
        self.apply_extracorporeal_settings(sweep_gas=l_min)

    def set_ecmo_fio2(self, fio2: float) -> None:
        self.apply_extracorporeal_settings(sweep_fio2=fio2)

    def set_ecmo_fco2(self, fco2: float) -> None:
        self.apply_extracorporeal_settings(sweep_fco2=fco2)

    def set_ecmo_sevo(self, percent: float) -> None:
        self.apply_extracorporeal_settings(sweep_sevo=percent)

    def set_ecmo_heater_cooler(self, on: bool, target_c: float | None = None) -> None:
        self.apply_extracorporeal_settings(heater_cooler=(on, target_c))

    def set_cpb_venous_clamp(self, open_fraction: float) -> None:
        self.apply_extracorporeal_settings(venous_clamp=open_fraction)

    def _capture_pre_clamp_rhythm(self) -> None:
        self._pending_cpb_reperfusion = None
        cur_rhythm = self.hemo.rhythm_type
        if cur_rhythm not in (RhythmType.ASYSTOLE, RhythmType.VFIB, RhythmType.VTACH):
            self._pre_clamp_rhythm = cur_rhythm
        else:
            self._pre_clamp_rhythm = None

    def set_cpb_cross_clamp(self, clamped: bool) -> None:
        self.apply_extracorporeal_settings(cross_clamp=clamped)

    def set_cpb_cardioplegia(self, arrested: bool) -> None:
        self.apply_extracorporeal_settings(cardioplegia=arrested)

    def give_cardioplegia(
        self,
        protocol: str = "buckberg",
        *,
        route: str = "antegrade",
        phase: str = "induction",
        volume_ml: float | None = None,
        flow_ml_min: float | None = None,
        temp_c: float | None = None,
    ) -> None:
        """Deliver an antegrade or retrograde Buckberg or del Nido CPB cardioplegia dose."""
        was_clamped = self.extracorporeal.state.aortic_cross_clamp
        rec = self.extracorporeal.start_cardioplegia(
            protocol,
            route=route,
            phase=phase,
            volume_ml=volume_ml,
            flow_ml_min=flow_ml_min,
            temp_c=temp_c,
            viscosity_ratio=projection_core.blood_viscosity_ratio(self),
        )
        if not was_clamped and self.extracorporeal.state.aortic_cross_clamp:
            self._capture_pre_clamp_rhythm()
        self._sync_extracorporeal_state()
        if self.event_active("last_crisis") and rec.protocol == "del_nido":
            self._last_contraindicated_violation = True
        self.actions.record(
            self.state.time,
            ACTION_EXTRACORPOREAL,
            label=f"cardioplegia_{rec.protocol}_{self.extracorporeal.cardioplegia.route}_{rec.phase}",
            amount=self.extracorporeal.state.cardioplegia_remaining_ml,
        )

    def stop_cardioplegia(self) -> None:
        """Stop an active cardioplegia infusion without releasing aortic cross-clamp."""
        was_active = self.extracorporeal.cardioplegia.active_infusion
        self.extracorporeal.stop_cardioplegia()
        self._sync_extracorporeal_state()
        if was_active:
            self.actions.record(self.state.time, ACTION_EXTRACORPOREAL, label="cardioplegia_stop")

    def set_ecmo_lv_vent(self, l_min: float) -> None:
        self.apply_extracorporeal_settings(lv_vent=l_min)

    def set_cpb_blood_gas_strategy(self, strategy: BloodGasManagement | str) -> None:
        self.apply_extracorporeal_settings(blood_gas_strategy=strategy)

    def set_bypass_alarm_mode(self, enabled: bool) -> None:
        self.apply_extracorporeal_settings(bypass_alarm_mode=enabled)

    def apply_extracorporeal_settings(self, **validated: Any) -> None:
        """Atomically validate and apply multiple extracorporeal settings with a single state sync."""
        allowed_keys = {
            "blood_flow",
            "sweep_gas",
            "sweep_fio2",
            "sweep_fco2",
            "sweep_sevo",
            "heater_cooler",
            "venous_clamp",
            "cross_clamp",
            "cardioplegia",
            "lv_vent",
            "blood_gas_strategy",
            "bypass_alarm_mode",
        }
        unknown = set(validated) - allowed_keys
        if unknown:
            raise ValueError(f"Unknown extracorporeal setting(s): {', '.join(sorted(unknown))}")
        ecmo = self.extracorporeal
        st = ecmo.state
        parsed: dict[str, Any] = {}
        if "blood_flow" in validated:
            if not ecmo.is_active:
                raise ValueError("Extracorporeal blood flow can only be adjusted during active support")
            parsed["blood_flow"] = _snap_tiny_zero(
                bounded_number("extracorporeal blood flow", validated["blood_flow"], 0.0, 8.0, unit="L/min"),
            )
        if "sweep_gas" in validated:
            if not ecmo.is_active:
                raise ValueError("Sweep gas flow can only be adjusted during active support")
            parsed["sweep_gas"] = _snap_tiny_zero(
                bounded_number("sweep gas flow", validated["sweep_gas"], 0.0, 15.0, unit="L/min"),
            )
        if "sweep_fio2" in validated:
            if not ecmo.is_active:
                raise ValueError("Sweep FiO2 can only be adjusted during active support")
            parsed["sweep_fio2"] = bounded_number("sweep FiO2", validated["sweep_fio2"], 0.21, 1.0)
        if "sweep_fco2" in validated:
            if not ecmo.is_cpb:
                raise ValueError("Sweep CO2 addition is only available during CPB")
            parsed["sweep_fco2"] = _snap_tiny_zero(
                bounded_number("sweep FCO2", validated["sweep_fco2"], 0.0, 0.10),
            )
        if "sweep_sevo" in validated:
            if not ecmo.is_active:
                raise ValueError("Oxygenator sevoflurane can only be adjusted during active support")
            sevo_val = bounded_number("oxygenator sevoflurane", validated["sweep_sevo"], 0.0, 8.0, unit="%")
            parsed["sweep_sevo"] = 0.0 if sevo_val <= 1e-6 else sevo_val
        if "heater_cooler" in validated:
            if not ecmo.is_active:
                raise ValueError("Heater-cooler can only be adjusted during active support")
            hc_raw = validated["heater_cooler"]
            if not isinstance(hc_raw, tuple) or len(hc_raw) != 2:
                raise ValueError("heater_cooler must be a (on, target_c) tuple")
            hc_on = _require_bool("heater_cooler_on", hc_raw[0])
            hc_target = (
                bounded_number("heater-cooler target", hc_raw[1], 18.0, 38.5, unit="°C")
                if hc_raw[1] is not None
                else None
            )
            parsed["heater_cooler"] = (hc_on, hc_target)
        if "venous_clamp" in validated:
            if not ecmo.is_cpb:
                raise ValueError("Venous line clamp can only be adjusted during active CPB")
            parsed["venous_clamp"] = _snap_tiny_zero(
                bounded_number("venous clamp", validated["venous_clamp"], 0.0, 1.0),
            )
        if "cross_clamp" in validated:
            clamped_val = _require_bool("aortic_cross_clamp", validated["cross_clamp"])
            if not ecmo.is_cpb:
                raise ValueError("Aortic cross-clamp can only be adjusted during active CPB")
            parsed["cross_clamp"] = clamped_val
        if "cardioplegia" in validated:
            cpg_val = _require_bool("cardioplegia_arrest", validated["cardioplegia"])
            if not ecmo.is_cpb:
                raise ValueError("Cardioplegia arrest can only be adjusted during active CPB")
            parsed["cardioplegia"] = cpg_val
        if "lv_vent" in validated:
            lv_val = _snap_tiny_zero(bounded_number("LV vent flow", validated["lv_vent"], 0.0, 3.0, unit="L/min"))
            if lv_val > 0.0 and not ecmo.is_arterial_support:
                raise ValueError("LV vent requires active VA ECMO or CPB")
            parsed["lv_vent"] = lv_val
        if "blood_gas_strategy" in validated:
            if not ecmo.is_cpb:
                raise ValueError("Blood-gas management strategy can only be changed during active CPB")
            parsed["blood_gas_strategy"] = ecmo._parse_bg_strategy(validated["blood_gas_strategy"])
        if "bypass_alarm_mode" in validated:
            bam_val = _require_bool("bypass_alarm_mode", validated["bypass_alarm_mode"])
            if not ecmo.is_arterial_support:
                raise ValueError("Bypass alarm mode requires active VA ECMO or CPB")
            parsed["bypass_alarm_mode"] = bam_val

        if parsed.get("cross_clamp") is False and parsed.get("cardioplegia") is True:
            raise ValueError("Cannot start cardioplegia arrest while removing aortic cross-clamp")
        if parsed.get("cardioplegia") is True:
            req_flow = parsed["blood_flow"] if "blood_flow" in parsed else st.target_blood_flow_l_min
            deliv_flow = req_flow * clamp01(st.reservoir_volume_ml / 100.0)
            eff_clamp = parsed["venous_clamp"] if "venous_clamp" in parsed else st.venous_clamp_open
            if deliv_flow <= 1e-6 and eff_clamp <= 1e-9:
                raise ValueError("Cardioplegia cannot be delivered while CPB circuit is isolated")
        validated = parsed

        actions_to_log: list[tuple[str, float]] = []
        needs_gas_refresh = False

        if "blood_flow" in validated:
            val = _snap_tiny_zero(validated["blood_flow"])
            prev = st.target_blood_flow_l_min
            ecmo.set_blood_flow(val)
            self._apply_closed_circuit_drainage_limit()
            needs_gas_refresh = True
            if abs(st.target_blood_flow_l_min - prev) > 1e-9:
                actions_to_log.append(("flow", val))
        if "sweep_gas" in validated:
            val = _snap_tiny_zero(validated["sweep_gas"])
            prev = st.sweep_gas_l_min
            ecmo.set_sweep_gas(val)
            needs_gas_refresh = True
            if abs(st.sweep_gas_l_min - prev) > 1e-9:
                actions_to_log.append(("sweep", val))
        if "sweep_fio2" in validated:
            val = validated["sweep_fio2"]
            prev = st.sweep_fio2
            ecmo.set_sweep_fio2(val)
            needs_gas_refresh = True
            if abs(st.sweep_fio2 - prev) > 1e-9:
                actions_to_log.append(("fio2", val))
        if "sweep_fco2" in validated:
            val = _snap_tiny_zero(validated["sweep_fco2"])
            prev = st.sweep_fco2
            ecmo.set_sweep_fco2(val)
            needs_gas_refresh = True
            if abs(st.sweep_fco2 - prev) > 1e-9:
                actions_to_log.append(("fco2", val))
        if "sweep_sevo" in validated:
            if not self.config.sevoflurane_enabled:
                ecmo.set_sweep_sevo(0.0)
            else:
                val = validated["sweep_sevo"]
                prev = st.sweep_sevo_percent
                ecmo.set_sweep_sevo(val)
                if abs(st.sweep_sevo_percent - prev) > 1e-9:
                    actions_to_log.append(("sevo", val))
        if "heater_cooler" in validated:
            on, target = validated["heater_cooler"]
            prev_on, prev_target = st.heater_cooler_on, st.water_target_c
            ecmo.set_heater_cooler(on, target)
            if st.heater_cooler_on != prev_on or (on and abs(st.water_target_c - prev_target) > 1e-9):
                actions_to_log.append(("heater_cooler", st.water_target_c if on else 0.0))
        if "venous_clamp" in validated:
            val = _snap_tiny_zero(validated["venous_clamp"])
            prev = st.venous_clamp_open
            ecmo.set_venous_clamp(val)
            if abs(st.venous_clamp_open - prev) > 1e-9:
                actions_to_log.append(("venous_clamp", val))
        if "cross_clamp" in validated:
            clamped = validated["cross_clamp"]
            was_clamped = st.aortic_cross_clamp
            cpg = ecmo.cardioplegia
            had_protocol_cpg = ecmo.is_cpb and cpg.reperfusion_pending
            had_breakthrough = cpg.breakthrough
            last_proto = cpg.last_protocol_used or cpg.protocol
            ecmo.set_aortic_cross_clamp(clamped)
            if clamped and not was_clamped:
                self._capture_pre_clamp_rhythm()
            reperfusing = (
                (st.blood_flow_l_min + max(0.0, self.hemo.state.intrinsic_co)) > CPB_REPERFUSION_FLOW_L_MIN
                and cpg.protection < 0.25
            )
            if was_clamped and not clamped and had_protocol_cpg:
                if reperfusing:
                    cpg.reperfusion_pending = False
                    self._evaluate_cpb_reperfusion_rhythm(last_proto, had_breakthrough)
                    self._pre_clamp_rhythm = None
                else:
                    self._pending_cpb_reperfusion = (last_proto, had_breakthrough)
            elif was_clamped and not clamped:
                self._pre_clamp_rhythm = None
            if st.aortic_cross_clamp != was_clamped:
                actions_to_log.append(("cross_clamp_on" if clamped else "cross_clamp_off", 0.0))
        if "cardioplegia" in validated:
            arrested = validated["cardioplegia"]
            was_clamped = st.aortic_cross_clamp
            was_arrested = st.cardioplegia_arrest
            ecmo.set_cardioplegia_arrest(arrested)
            if arrested and not was_clamped:
                self._capture_pre_clamp_rhythm()
            if st.cardioplegia_arrest != was_arrested:
                actions_to_log.append(("cardioplegia_on" if arrested else "cardioplegia_off", 0.0))
        if "lv_vent" in validated:
            val = _snap_tiny_zero(validated["lv_vent"])
            prev = st.lv_vent_l_min
            ecmo.set_lv_vent(val)
            if abs(st.lv_vent_l_min - prev) > 1e-9:
                actions_to_log.append(("lv_vent", val))
        if "blood_gas_strategy" in validated:
            prev_bg = st.blood_gas_strategy
            ecmo.set_blood_gas_strategy(validated["blood_gas_strategy"])
            if st.blood_gas_strategy != prev_bg:
                actions_to_log.append((f"bg_{st.blood_gas_strategy.value}", 0.0))
        if "bypass_alarm_mode" in validated:
            ecmo.set_bypass_alarm_mode(validated["bypass_alarm_mode"])

        self._sync_extracorporeal_state(refresh_gases=needs_gas_refresh)
        for label, amount in actions_to_log:
            self.actions.record(self.state.time, ACTION_EXTRACORPOREAL, label=label, amount=amount)

    def add_cpb_reservoir_fluid(
        self, volume_ml: float, kind: str = "crystalloid", hematocrit: float = 0.55,
    ) -> float:
        """Add fluid or packed RBCs directly to the CPB venous reservoir; return volume added (mL)."""
        if not self.extracorporeal.is_cpb:
            raise ValueError("Reservoir fluid can only be added during active CPB")
        vol = bounded_number("reservoir fluid volume", volume_ml, 1.0, 2000.0, unit="mL")
        norm_kind = self._normalize_prime_label(kind)
        checked_hct = bounded_number("blood hematocrit", hematocrit, 0.0, MAX_HEMATOCRIT)
        if norm_kind == "blood":
            hct = bounded_number("blood hematocrit", checked_hct, 0.01, MAX_HEMATOCRIT)
        else:
            hct = 0.0
        st = self.extracorporeal.state
        cfg = self.extracorporeal.config
        room = max(0.0, cfg.cpb_reservoir_max_ml - st.reservoir_volume_ml)
        actual_vol = min(vol, room)
        if actual_vol <= 0.0:
            return 0.0
        st.reservoir_volume_ml = min(cfg.cpb_reservoir_max_ml, st.reservoir_volume_ml + actual_vol)
        st.reservoir_low_alarm = st.reservoir_volume_ml < cfg.cpb_reservoir_low_ml
        st.blood_flow_l_min = st.target_blood_flow_l_min * clamp01(st.reservoir_volume_ml / 100.0)
        st.effective_blood_flow_l_min = st.blood_flow_l_min
        is_blood = norm_kind == "blood" or hct > 0.0
        fluid_temp = 37.0 if self.state.fluid_warmer else (6.0 if is_blood else 21.0)
        imm_frac = 0.0 if projection_core.is_cpb_isolated(self) else clamp01(st.blood_flow_l_min / 1.0)
        if imm_frac <= 0.0:
            self._pending_cpb_reservoir_fluids.append((actual_vol, norm_kind, hct, fluid_temp, "reservoir_added"))
            added_bv = actual_vol
            self.extracorporeal.sync_paused_cardioplegia(
                isolated=projection_core.is_cpb_isolated(self),
                viscosity_ratio=projection_core.blood_viscosity_ratio(self),
            )
            projection_core.project_extracorporeal(self)
            monitor_core.refresh_instant_alarms(self)
            self.actions.record(self.state.time, ACTION_EXTRACORPOREAL, label=f"reservoir_{norm_kind}", amount=added_bv)
            return added_bv
        self.hemo._ecmo_arterial_flow_l_min = max(0.0, float(st.blood_flow_l_min))
        cpb_open, cpb_res_ml = projection_core.cpb_open_drainage_state(
            self, self.hemo._ecmo_arterial_flow_l_min, max(0.0, float(st.venous_drainage_l_min)),
        )
        self.hemo._cpb_open_drainage = cpb_open
        self.hemo._cpb_reservoir_ml = cpb_res_ml
        self.hemo.invalidate_state_cache()
        runtime_core.sync_all_circulation(
            self, self.hemo.circulation_fraction(max(self.hemo.state.co, st.blood_flow_l_min)),
        )
        if imm_frac >= 1.0:
            self._mix_pending_cpb_reservoir_fluids(None)
            added_bv = self._apply_cpb_reservoir_fluid_mix(actual_vol, norm_kind, hct, fluid_temp)
        else:
            existing_pending = self._pending_cpb_reservoir_volume_ml()
            if existing_pending > 1e-6:
                self._mix_pending_cpb_reservoir_fluids(existing_pending * imm_frac)
            imm_vol = actual_vol * imm_frac
            rem_vol = actual_vol - imm_vol
            added_bv = self._apply_cpb_reservoir_fluid_mix(imm_vol, norm_kind, hct, fluid_temp)
            if rem_vol > 1e-6:
                self._pending_cpb_reservoir_fluids.append((rem_vol, norm_kind, hct, fluid_temp, "reservoir_added"))
                added_bv += rem_vol
        self._sync_extracorporeal_state(refresh_gases=True)
        self.actions.record(self.state.time, ACTION_EXTRACORPOREAL, label=f"reservoir_{norm_kind}", amount=added_bv)
        return added_bv

    @property
    def laryngospasm_level(self) -> str:
        """Laryngospasm severity as shown to the learner."""
        severity = self.laryngospasm_severity
        if severity < 0.05:
            return "none"
        if severity < 0.3:
            return "mild"
        if severity < 0.6:
            return "moderate"
        return "severe"

    def _sync_pacemaker(self) -> None:
        """Evaluate current pacemaker capture against underlying rhythm and apply to hemo."""
        runtime_core.evaluate_and_apply_pacemaker(self, 0.0 if self.running else None)
        self._refresh_hemo_instant_effects()
        self.hemo.sync_unstim_rate()

    def _record_circulation_restored(self, time: float, *, native: bool = True) -> None:
        if not native:
            if self._circulation_lost_logged:
                self._circulation_lost_logged = False
                self.actions.record(time, ACTION_CIRCULATION_RESTORED, label="mechanical")
            return
        if time != self._last_rosc_time or self._circulation_lost_logged or self._awaiting_native_rosc:
            self._last_rosc_time = time
            self._circulation_lost_logged = False
            self._awaiting_native_rosc = False
            self.actions.record(time, ACTION_CIRCULATION_RESTORED)
            self._last_rosc_action_index = len(self.actions) - 1

    def _record_circulation_lost(self, time: float) -> None:
        self._awaiting_native_rosc = True
        if not self._circulation_lost_logged:
            self._circulation_lost_logged = True
            self.actions.record(time, ACTION_CIRCULATION_LOST)

    def _sync_systemic_perfusion_transition(self, time: float, hemo_state: Any = None) -> None:
        """Update arrest state and log mechanical or native ROSC only after a prior loss of circulation."""
        if hemo_state is None:
            hemo_state = self.hemo.state
        if runtime_core.is_perfusing(self, hemo_state):
            if self.state.cardiac_arrest or self._circulation_lost_logged or self._awaiting_native_rosc:
                self._record_circulation_restored(time, native=True)
        elif self.state.cardiac_arrest or self._circulation_lost_logged:
            self._awaiting_native_rosc = True
            self._record_circulation_restored(time, native=False)
        self._pulseless_s = 0.0
        self.state.cardiac_arrest = False
        self.state.arrest_reason = ""

    def _sync_cardiac_state(
        self,
        *,
        reseed_monitors: bool | None = None,
        force_ecmo_gases: bool = False,
        was_intrinsic_perfusing: bool | None = None,
        rosc_time: float | None = None,
    ) -> None:
        """Project immediate rhythm, pacing, compression, or post-shock changes into public hemodynamic landmarks."""
        prev_rhythm = self.cardiac_cycle._rhythm_type
        prev_organized = self.cardiac_cycle._organized
        prev_paced = self.cardiac_cycle._paced_capture
        self.hemo.post_shock_asystole = self.arrhythmias.post_shock_asystole
        self._tol_current = projection_core.stimulus_tolerance(self)
        self.state.tol = float(self._tol_current)
        self._sync_pacemaker()
        self.hemo.sync_blood_viscosity(self.state.temp_c)
        hemo_state = self.hemo.state
        if reseed_monitors is None:
            now_organized = hemo_state.rhythm_type not in PULSELESS_RHYTHMS and hemo_state.hr > 0.0
            now_paced = bool(self.hemo._pacing_captured)
            should_reseed = (
                not self.running
                or hemo_state.rhythm_type is not prev_rhythm
                or now_organized != prev_organized
                or now_paced != prev_paced
            )
        else:
            should_reseed = bool(reseed_monitors)
        t_rosc = float(self.state.time if rosc_time is None else rosc_time)
        if runtime_core.is_systemic_perfusing(self, hemo_state):
            self._sync_systemic_perfusion_transition(t_rosc, hemo_state)
        elif was_intrinsic_perfusing is True or hemo_state.rhythm_type in PULSELESS_RHYTHMS:
            self._record_circulation_lost(t_rosc)
        circ = self.hemo.circulation_fraction(hemo_state.co)
        runtime_core.sync_all_circulation(self, circ)
        runtime_core.update_pk_covariates(self, hemo_state.co)
        projection_core.sync_pk_state(self)
        if self.extracorporeal.is_active:
            if force_ecmo_gases or self.extracorporeal._last_pass is not None:
                prev_cor_ph = self.extracorporeal.state.coronary_ph_37
                prev_cor_pco2 = self.extracorporeal.state.coronary_paco2_37
                self._refresh_extracorporeal_gases_now(force_pass=force_ecmo_gases)
                if (
                    self.extracorporeal.is_arterial_support
                    and (
                        abs(self.extracorporeal.state.coronary_ph_37 - prev_cor_ph) > 1e-5
                        or abs(self.extracorporeal.state.coronary_paco2_37 - prev_cor_pco2) > 1e-4
                    )
                ):
                    self._sync_pacemaker()
                    hemo_state = self.hemo.state
            else:
                projection_core.project_extracorporeal(self)
        self._sync_coagulation_now()
        projection_core.step_coronary_from_state(self, 0.0, hemo_state, self.resp.state.sao2)
        projection_core.project_hemodynamics(self, hemo_state)
        sbp, dbp = projection_core.reference_arterial_pressures(self, hemo_state)
        self.state.sbp = float(max(sbp, self.state.map))
        self.state.dbp = float(min(dbp, self.state.map))
        if not self.running:
            connected = projection_core.circuit_connected(self)
            esophageal = projection_core.is_esophageal_intubation(self)
            sampling_ok = monitor_core._capno_sampling_possible(self)
            if not esophageal:
                et_scale = self._paused_et_scale(connected, sampling_ok)
                # Only a measured exhalation can update the monitor or its breath history.
                self.state.etco2 = float(self.resp.state.etco2 * et_scale)
        projection_core.project_arterial_chemistry(self)
        self.state.oxygen_delivery_ratio = float(self.hemo.compute_do2_ratio(
            max(0.0, self.state.sao2) / 100.0, max(0.0, self.state.pao2), self.state.co,
        ))
        pulseless_now = hemo_state.rhythm_type in PULSELESS_RHYTHMS or hemo_state.hr <= 0.0
        if pulseless_now:
            self.state.display_hr = 0.0
        if should_reseed:
            cardiac_sample = projection_core.seed_arterial_monitors(self, hemo_state)
            self.state.display_cvp = float(self.state.cvp)
            if not pulseless_now:
                self.state.display_hr = float(cardiac_sample.display_hr)
            pp = self.state.art_sbp - self.state.art_dbp
            spo2_perf = monitor_core.spo2_perfusion_for_state(self, hemo_state, pp)
            if not (cardiac_sample.organized and spo2_perf >= 0.08 and hemo_state.cpr_weight <= 0.0):
                self.spo2_mon.signal_valid = False
                self.spo2_mon._valid_beats = 0
                self.spo2_mon._valid_s = 0.0
                self.spo2_mon.clear_pulses()
                self.state.spo2_signal_valid = False
                self.state.spo2 = 0.0
                self.state.display_spo2 = 0.0
                self.state.pulse_rate = 0.0
                self.state.perfusion_index = 0.0
            else:
                monitor_core._project_pulse_oximetry(self.state, self.spo2_mon)
            monitor_core.refresh_instant_alarms(self)

    def set_pacing(
        self,
        *,
        mode: str | None = None,
        route: str | None = None,
        rate_bpm: float | None = None,
        output_ma: float | None = None,
    ) -> None:
        """Configure temporary transcutaneous or epicardial cardiac pacing."""
        was_intrinsic_perfusing = runtime_core.is_perfusing(self)
        prev = (self.pacemaker.mode, self.pacemaker.route, self.pacemaker.rate_bpm, self.pacemaker.output_ma)
        self.pacemaker.configure(mode=mode, route=route, rate_bpm=rate_bpm, output_ma=output_ma)
        curr = (self.pacemaker.mode, self.pacemaker.route, self.pacemaker.rate_bpm, self.pacemaker.output_ma)
        if curr != prev:
            self.actions.record(
                self.state.time,
                ACTION_PACING,
                label=f"{self.pacemaker.mode}:{self.pacemaker.route}",
                amount=self.pacemaker.rate_bpm if self.pacemaker.is_on else 0.0,
            )
        self._sync_cardiac_state(was_intrinsic_perfusing=was_intrinsic_perfusing)

    def set_rhythm(self, rhythm_name: str | RhythmType):
        rhythm: RhythmType | None
        if isinstance(rhythm_name, RhythmType):
            rhythm = rhythm_name
        elif isinstance(rhythm_name, str):
            normalized = rhythm_name.upper()
            rhythm = next(
                (item for item in RhythmType if item.value == rhythm_name or item.name == normalized),
                None,
            )
        else:
            rhythm = None
        if rhythm is None:
            raise ValueError(f"Unknown rhythm: {rhythm_name!r}")
        was_intrinsic_perfusing = runtime_core.is_perfusing(self)
        self.hemo.rhythm_type = rhythm
        self.hemo._asystole_recovery_s = 0.0
        self.hemo._silent_arrest_s = 0.0
        self.hemo._toxic_asystole = False
        self._crisis_induced_arrhythmia = False
        self.arrhythmias.reset()
        self.defibrillator.waiting_for_r = False
        self.cardiac_cycle.clear_rate_history()
        self.hemo.invalidate_state_cache()
        self._sync_cardiac_state(reseed_monitors=True, was_intrinsic_perfusing=was_intrinsic_perfusing)

    def set_ecg_lead(self, lead: str) -> None:
        """Select the displayed and recorded ECG lead ("II" or "V5")."""
        self.ecg.lead = lead
        if not self.running and getattr(self, "_initialized", True):
            hemo_state = self.hemo.state
            paced_wide = hemo_state.paced_capture and self.pacemaker.status.wide_qrs
            pacing_spikes = self.pacemaker.spike_offsets_s() if hemo_state.paced_capture else ()
            coronary_ph = projection_core.regional_arterial_gases(self, "coronary")[3]
            atrial_hr, _ = monitor_core.adenosine_pause_atrial_pacing(self, hemo_state.rhythm_type)
            if (
                atrial_hr is None
                and paced_wide
                and not self.pacemaker.atrial_capture
                and hemo_state.rhythm_type in (RhythmType.SINUS, RhythmType.SINUS_BRADY)
            ):
                atrial_hr = self.hemo.atrial_rhythm_hr()
            self.state.ecg_voltage = self.ecg.preview_voltage(
                self.cardiac_cycle.current,
                self.hemo.coronary.st_depression_mv,
                conduction_failure=self.hemo.coronary.energy_failure,
                sodium_block=self.toxicity.conduction_block,
                potassium=self.hemo.effective_potassium,
                hyperkalemia_block=self.hemo.hyperkalemia_block,
                magnesium_block=self.hemo.magnesium_block,
                ionized_calcium=self.hemo.fluids.arterial_ionized_calcium(coronary_ph),
                paced_wide_qrs=paced_wide,
                pacing_spikes=pacing_spikes,
                adenosine_av_block=self.hemo.adenosine_av_block,
                atrial_hr=atrial_hr,
            )

    def set_cpr_quality(
        self,
        *,
        rate: float | None = None,
        depth_cm: float | None = None,
        recoil: float | None = None,
    ) -> None:
        """Set CPR compression rate (60-160 /min), depth (2-7 cm), and full-recoil fraction (0-1)."""
        new_rate = (
            bounded_number("CPR rate", rate, *COMPRESSION_RATE_RANGE, unit="/min")
            if rate is not None
            else None
        )
        new_depth = (
            bounded_number("CPR depth", depth_cm, *COMPRESSION_DEPTH_RANGE_CM, unit="cm")
            if depth_cm is not None
            else None
        )
        new_recoil = (
            bounded_number("CPR recoil", recoil, *COMPRESSION_RECOIL_RANGE)
            if recoil is not None
            else None
        )
        self.hemo.set_cpr_quality(rate=new_rate, depth_cm=new_depth, recoil=new_recoil)
        if new_rate is not None:
            self.compression_clock.set_rate(new_rate)
        self._sync_cardiac_state()

    def set_chest_compressions(
        self,
        active: bool,
        *,
        rate: float | None = None,
        depth_cm: float | None = None,
        recoil: float | None = None,
    ):
        """Start or stop chest compressions, optionally adjusting rate, depth, and recoil."""
        active = _require_bool("active", active)
        if rate is not None or depth_cm is not None or recoil is not None:
            self.set_cpr_quality(rate=rate, depth_cm=depth_cm, recoil=recoil)
        if active != self.hemo.compressions:
            self.compressions_started_at = self.state.time if active else None
            self.actions.record(self.state.time, ACTION_COMPRESSIONS, label="on" if active else "off")
        self.hemo.compressions = active
        self._sync_cardiac_state()

    def set_defibrillator_energy(self, energy_j: float) -> float:
        """Select biphasic defibrillation/cardioversion shock energy (20-360 J)."""
        return self.defibrillator.set_energy(energy_j)

    def charge_defibrillator(self, energy_j: float | None = None) -> None:
        """Charge the defibrillator to the selected energy (default 200 J, 5.0 s at 200 J)."""
        self.defibrillator.charge(self.state.time, energy_j=energy_j)

    def disarm_defibrillator(self) -> None:
        """Cancel charging or a pending synchronized shock."""
        self.defibrillator.disarm()

    def defibrillate(self, synchronized: bool = False) -> ShockResult:
        """Discharge a ready device, or arm it to fire at the next R wave."""
        synchronized = _require_bool("synchronized", synchronized)
        device = self.defibrillator
        status = device.status(self.state.time)
        if status == "waiting_for_r":
            return ShockResult.PENDING
        if status != "ready":
            return ShockResult.NOT_READY
        if synchronized:
            if (
                self.hemo.state.hr <= 0.0
                or self.hemo.state.rhythm_type in PULSELESS_RHYTHMS
            ):
                return ShockResult.NOT_DELIVERED
            device.waiting_for_r = True
            return ShockResult.PENDING
        self._deliver_shock(self.state.time, synchronized=False)
        return ShockResult.DELIVERED

    def step_defibrillator(self, time: float, cycle: CardiacCycleSample) -> bool:
        """Fire a pending synchronized shock at an R wave; return whether it fired."""
        device = self.defibrillator
        if device.status(time) != "waiting_for_r":
            return False
        if not cycle.organized:
            device.waiting_for_r = False
            return False
        if not cycle.beat_started:
            return False
        self._deliver_shock(time - cycle.elapsed_s, synchronized=True)
        return True

    def _deliver_shock(self, time: float, *, synchronized: bool) -> None:
        self._last_shock_feedback = check_shock(self, synchronized=synchronized)
        prev_rhythm = self.hemo.rhythm_type
        paced_asystole = prev_rhythm == RhythmType.ASYSTOLE and self.hemo.state.paced_capture
        shock_rhythm = self.hemo.state.rhythm_type if paced_asystole else prev_rhythm
        energy_j = self.defibrillator.charged_energy_j
        cycle = self.cardiac_cycle.current
        hypoxia, energy_failure, silent = runtime_core.myocardial_substrate(self)
        last_non_lido_block = self.toxicity.non_lidocaine_conduction_block
        intrinsic_perfusing = runtime_core.is_perfusing(self)
        coronary_ph = projection_core.regional_arterial_gases(self, "coronary")[3]
        rhythm = shock_outcome(
            shock_rhythm, synchronized=synchronized, energy_failure=energy_failure,
            electrically_silent=silent,
            vulnerable=(
                cycle.rhythm_type == self.hemo.state.rhythm_type
                and self.ecg.vulnerable_for_state(
                    cycle,
                    conduction_failure=energy_failure,
                    sodium_block=self.toxicity.conduction_block,
                    hyperkalemia_block=self.hemo.hyperkalemia_block,
                    magnesium_block=self.hemo.magnesium_block,
                    paced_wide_qrs=self.hemo.state.paced_capture and self.pacemaker.status.wide_qrs,
                    ionized_calcium=self.hemo.fluids.arterial_ionized_calcium(coronary_ph),
                )
            ),
            antiarrhythmic=max(antiarrhythmic_effects(
                self._pk_lidocaine.state.ce_cv,
                self.state.amiodarone_ce,
                last_block=last_non_lido_block,
            )),
            rng=self._shock_rng,
            hypoxia=hypoxia,
            perfusing=intrinsic_perfusing,
            energy_reserve=self.hemo.coronary.energy_reserve,
            temp_c=projection_core.effective_myocardial_temp_c(self),
            hyperkalemia_block=self.hemo.hyperkalemia_block,
            sodium_block=self.toxicity.conduction_block,
            energy_j=energy_j,
            bmi=self.patient.bmi,
        )
        self.defibrillator.consume(time, synchronized)
        self.ecg.trigger_shock_artifact()
        self.actions.record(time, ACTION_SHOCK,
                            label="synchronized" if synchronized else "unsynchronized", amount=energy_j)
        if not (self.extracorporeal.is_arterial_support and self.extracorporeal.state.cardioplegia_arrest):
            self.hemo.coronary.apply_shock(energy_j)
        # An electrically silent heart keeps its underlying rhythm; captured paced asystole can
        # fibrillate on an unsynchronized R-on-T shock without converting asystole to sinus.
        if not silent:
            if paced_asystole:
                if rhythm == RhythmType.VFIB:
                    self.hemo.rhythm_type = RhythmType.VFIB
            elif prev_rhythm != RhythmType.ASYSTOLE:
                self.hemo.rhythm_type = self.arrhythmias.after_shock(
                    prev_rhythm, rhythm, ischemia=self.hemo.coronary.ischemia,
                    hypoxia=hypoxia, energy_failure=energy_failure,
                    energy_reserve=self.hemo.coronary.energy_reserve,
                    perfusing=intrinsic_perfusing,
                )
        self.hemo.invalidate_state_cache()
        if not synchronized and self.hemo.rhythm_type != prev_rhythm:
            self.cardiac_cycle.clear_rate_history()
        self._sync_cardiac_state(
            reseed_monitors=not self.running,
            was_intrinsic_perfusing=intrinsic_perfusing,
            rosc_time=float(time),
        )

    def set_bag_mask_ventilation(
        self,
        active: bool,
        rr: float | None = None,
        vt: float | None = None,
        p_max: float | None = None,
    ):
        """Start or stop manual bag ventilation at rr breaths/min and vt liters.

        Pass p_max to set the APL valve in cmH2O. Omitted settings keep their
        values. Bag ventilation works with any connected airway (mask, SGA, ETT,
        or FONA) and turns the ventilator off when started.
        """
        active = _require_bool("active", active)
        if rr is not None or vt is not None or p_max is not None:
            self.set_bag_mask_settings(
                self.bag_mask_rr if rr is None else rr,
                self.bag_mask_vt if vt is None else vt,
                p_max=p_max,
            )
        if active and self.vent.is_on:
            self.set_vent_power(False)
        if self.bag_mask_active != active:
            self.actions.record(
                self.state.time, ACTION_BAG_MASK, label="on" if active else "off"
            )
        self.bag_mask_active = active
        self._sync_paused_respiratory_projection()

    def set_bag_mask_settings(self, rr: float, vt: float, p_max: float | None = None):
        """Set bag rate and volume, optionally setting the APL valve."""
        validated_rr = bounded_number("bag rate", rr, *BAG_RR_RANGE, unit="breaths/min")
        validated_vt = bounded_number("bag tidal volume", vt, *BAG_VT_RANGE_L, unit="L")
        if p_max is not None:
            apl = bounded_number("APL valve", p_max, *APL_RANGE_CMH2O, unit="cmH2O")
            self.apl_cmh2o = 0.0 if apl <= 1e-9 else apl
        self.bag_mask_rr, self.bag_mask_vt = validated_rr, validated_vt
        self._sync_paused_respiratory_projection()

    def set_apl_valve(self, cmh2o: float):
        """Set the APL valve for bagging and spontaneous breathing. Zero is fully open."""
        apl = bounded_number("APL valve", cmh2o, *APL_RANGE_CMH2O, unit="cmH2O")
        self.apl_cmh2o = 0.0 if apl <= 1e-9 else apl
        self._sync_paused_respiratory_projection()

    def deliver_manual_breath(self):
        """Queue a single manual bag squeeze at the current bag tidal volume and APL setting."""
        if (
            self.state.airway_mode == AirwayType.NONE
            or (self.state.airway_mode == AirwayType.MASK and projection_core.effective_mask_seal(self) <= 0.0)
            or self.vent.is_on
            or self.bag_mask_active
            or self.apl_cmh2o < MIN_DELIVERABLE_PRESSURE_CMH2O
            or self.bag_mask_vt * 1000.0 < MIN_DELIVERABLE_TV_ML
        ):
            return
        self._manual_breath_requested = True
        self.actions.record(self.state.time, ACTION_BAG_MASK, label="breath")

    def refill_vaporizer(self, level_ml: float = 250.0):
        """Refill the sevoflurane vaporizer liquid reservoir (mL)."""
        level = bounded_number("vaporizer level", level_ml, 0.0, self.vaporizer.CAPACITY_ML, unit="mL")
        self.vaporizer.refill(level)
        if self.config.sevoflurane_enabled:
            self.circuit.vaporizer_on = self.vaporizer.state.is_on
            self.circuit.vaporizer_setting = self.vaporizer.state.setting if self.circuit.vaporizer_on else 0.0

    def trigger_o2_flush(self, duration_s: float = O2_FLUSH_DURATION_S):
        """Deliver a pure oxygen flush bypassing the vaporizer for duration_s seconds."""
        duration = bounded_number("O2 flush duration", duration_s, 0.1, 10.0, unit="s")
        self._o2_flush_remaining_s = max(self._o2_flush_remaining_s, duration)
        self.actions.record(self.state.time, ACTION_O2_FLUSH, amount=duration)

    def start(self):
        if self.max_time_reached:
            self.running = False
            return
        self.running = True

    def stop(self):
        self.running = False

    def measure_nibp(self):
        """Start a cuff measurement and schedule the next automatic cycle."""
        if self.nibp.is_cycling:
            return
        self.nibp.trigger()
        self.state.nibp_is_cycling = True
        self.state.nibp_cuff_pressure = 0.0
        self._next_nibp_time = (
            self.state.time + self.nibp.interval
            if self.nibp.interval > 0.0
            else math.inf
        )

    def set_nibp_interval(self, seconds: float):
        """Set NIBP automatic cycle interval in seconds (0 disables auto-cycling)."""
        val = finite_number("NIBP interval", seconds)
        if val == 0.0:
            self.nibp.interval = 0.0
            self._next_nibp_time = math.inf
            return
        sec = bounded_number("NIBP interval", val, 60.0, 3600.0, unit="s")
        self.nibp.interval = sec
        anchor = self.state.nibp_timestamp if self.state.nibp_timestamp is not None else self.state.time
        self._next_nibp_time = max(self.state.time, anchor + sec)

    def draw_blood_gas(self, site: str = "arterial") -> BloodGasResult:
        """Draw a blood gas sample; its result is ready after the analysis time."""
        return _draw_blood_gas(self, site=site)

    def measure_act(self) -> ACTResult:
        """Draw a whole-blood sample for point-of-care activated clotting time (ACT)."""
        result = ACTResult(drawn_at=self.state.time, act_s=float(self.coagulation.state.act_s))
        self.acts.append(result)
        self.actions.record(self.state.time, ACTION_ACT, amount=result.act_s)
        return result

    def measure_coag_panel(self) -> CoagPanelResult:
        """Draw a coagulation panel (INR, fibrinogen, platelets); results post after 120 s."""
        coag = self.coagulation.state
        result = CoagPanelResult(
            drawn_at=self.state.time,
            fibrinogen_g_l=float(coag.fibrinogen_g_l),
            platelets_10e9_l=float(coag.platelets_10e9_l),
            inr=float(coag.inr),
            factor_activity_pct=float(coag.factor_activity_pct),
        )
        self.coag_panels.append(result)
        self.actions.record(self.state.time, ACTION_COAG_PANEL, amount=result.inr)
        return result

    def measure_rotem(self) -> ROTEMResult:
        """Draw a whole-blood ROTEM panel (EXTEM, INTEM, HEPTEM, FIBTEM, APTEM); live trace starts after 60 s and completes over 45 min."""
        rotem_ph = projection_core.regional_arterial_gases(self, "upper")[3]
        result = self.coagulation.compute_rotem(
            drawn_at=self.state.time,
            ph=float(rotem_ph),
            thrombolysis_level=float(self.embolism.thrombolysis_level),
            txa_plasma_mg_l=float(self.coagulation.state.txa_plasma_mg_l),
        )
        self.rotems.append(result)
        self.actions.record(self.state.time, ACTION_ROTEM, amount=result.extem.a10_mm)
        return result

    def measure_glucose(self) -> GlucoseResult:
        """Measure point-of-care blood glucose (mg/dL); result posts after 10 s."""
        result = GlucoseResult(
            drawn_at=self.state.time,
            glucose=float(self.glucose.arterial_glucose_mg_dl),
        )
        self.glucoses.append(result)
        self.actions.record(self.state.time, ACTION_GLUCOSE, amount=result.glucose)
        return result

    def perform_exam(self, domain: str) -> ExamFinding:
        """Perform a bedside physical exam or focused ultrasound assessment."""
        from .exam import perform_patient_exam

        finding = perform_patient_exam(self, domain)
        self.exam_findings.append(finding)
        self.actions.record(
            self.state.time,
            ACTION_EXAM,
            label=f"{finding.domain}:{finding.summary}",
        )
        return finding

    def start_recording(self, output_dir: str = ".", sample_interval_sec: float = 1.0):
        """Start CSV recording, raising RecordingError on file failures."""
        from anasim.core.recorder import DataRecorder

        recorder = DataRecorder(output_dir=output_dir, sample_interval_sec=sample_interval_sec)
        if self.recorder and self.recorder.is_recording:
            return
        self.recorder = recorder
        recorder.start(actions_start_index=len(self.actions))

    def stop_recording(self):
        """Flush and close the CSV (and companion action log), raising RecordingError on failure."""
        if self.recorder:
            self.recorder.stop(actions=self.actions)

    def _advance_step(self, dt: float, *, update_monitors: bool = True) -> tuple[bool, bool]:
        """Advance the clock by up to dt, stopping at MAX_SIMULATION_TIME_S.

        Returns ``(advanced, reached_limit)``.
        """
        if not math.isfinite(dt) or dt <= 0.0 or not self.running:
            return False, self.max_time_reached
        remaining = MAX_SIMULATION_TIME_S - self.state.time
        if remaining <= 1e-9:
            self.running = False
            return False, True
        step_dt = min(dt, remaining)
        reached_limit = (remaining - step_dt) <= 1e-9
        if step_dt >= MIN_DT_S:
            runtime_core.step_simulation(self, step_dt, update_monitors=update_monitors)
            self.state.time = (
                MAX_SIMULATION_TIME_S if reached_limit else round(self.state.time + step_dt, 9)
            )
        elif reached_limit:
            self.state.time = MAX_SIMULATION_TIME_S
        else:
            return False, False
        if reached_limit:
            self.running = False
        return True, reached_limit

    def step(self, dt: float):
        """Advance by up to dt, stopping at MAX_SIMULATION_TIME_S; a RecordingError occurs after the state has advanced."""
        dt = bounded_number("dt", dt, 0.0, 2.0, unit="s")
        if 0.0 < dt < MIN_DT_S:
            raise ValueError(f"dt must be 0 or at least {MIN_DT_S:g} s")
        advanced, reached_limit = self._advance_step(dt, update_monitors=True)
        if not advanced:
            return
        output = self.output_buffer
        cutoff = self.state.time - OUTPUT_WINDOW_S
        while len(output) > 1 and output[0].time < cutoff:
            output.popleft()
        if self.recorder and self.recorder.is_recording:
            self.recorder.log(self.state, engine=self, force=reached_limit)

    @property
    def max_time_reached(self) -> bool:
        """Whether the simulation clock has reached MAX_SIMULATION_TIME_S."""
        return self.state.time >= MAX_SIMULATION_TIME_S - 1e-9

    @property
    def waveform_interval(self) -> float:
        """Spacing of output_buffer samples at the configured step, s."""
        dt = self.config.dt
        return dt / monitor_core.waveform_substeps(dt)

    @property
    def spontaneous_circulation(self) -> bool:
        """The heart's own beats perfuse now; arrest is flagged only after 15 s without them."""
        return (
            self._pulseless_s == 0.0
            and runtime_core.is_perfusing(self)
        )

    @property
    def irreversible_arrest(self) -> bool:
        """Arrest after ischemic injury that leaves the heart unable to contract."""
        return self.state.cardiac_arrest and self.hemo.coronary.irreversible

    def get_latest_state(self) -> SimulationState:
        """Return an independent copy of the current state, including alarm flags."""
        return copy.deepcopy(self.state)

    def set_vent_power(self, on: bool):
        """Start or stop the ventilator; its settings persist while it is off."""
        on = _require_bool("on", on)
        if on and self.bag_mask_active:
            self.set_bag_mask_ventilation(False)
        if self.vent.is_on != on:
            self.actions.record(self.state.time, ACTION_VENTILATION, label="on" if on else "off")
        self.vent.is_on = on
        if on:
            self._manual_breath_requested = False
        else:
            self.vent._backup = False
            self.vent._since_breath = 0.0
            self.circuit.gas_supply.last_drive_gas_l_min = 0.0
            self.state.vent_drive_gas_l_min = 0.0
        self._sync_paused_respiratory_projection()

    def set_vent_settings(self, rr: float, vt: float, peep: float, ie: str,
                          mode: str, p_insp: float | None = None, fio2: float | None = None, **extra):
        """Set the ventilator without starting or stopping it.

        Args:
            rr: Mandatory rate, or the PSV apnea backup rate (breaths/min).
            vt: Set or targeted tidal volume (L).
            peep: PEEP (cmH2O).
            ie: I:E ratio such as "1:2" for VCV, PCV, and PCV-VG.
            mode: One of anasim.machine.ventilator.MODES.
            p_insp: Inspiratory pressure above PEEP (cmH2O) for PCV, SIMV-PC,
                and PSV backup breaths.
            fio2: Optional target FiO2; rebalances fresh gas O2 and air flows.
            extra: p_support, t_insp, pause, p_max, or trigger; see VentSettings.
        """
        vt_l = finite_number("vt", vt)
        fio2_val = bounded_number("FiO2", fio2, 0.21, 1.0) if fio2 is not None else None
        prev_peep = self.vent.settings.peep
        settings = dict(rr=rr, tv=vt_l * 1000, peep=peep, ie=ie, mode=mode, **extra)
        if p_insp is not None:
            settings["p_insp"] = p_insp
        self.vent.update_settings(**settings)

        if fio2_val is not None:
            self._apply_fio2_blender(fio2_val)
        self._sync_paused_respiratory_projection()
        if not self.running and abs(self.vent.settings.peep - prev_peep) > 1e-6:
            self._sync_cardiac_state()

    def _apply_fio2_blender(self, fio2: float):
        """Split the O2 plus air flow to reach the target FiO2, reducing N2O only when needed.

        Solves FiO2 = (O2 + 0.21 x air) / (O2 + air + N2O) at constant total flow.
        """
        total_non_n2o = self.circuit.fgf_o2 + self.circuit.fgf_air
        n2o_flow = max(0.0, self.circuit.fgf_n2o)
        total_flow = total_non_n2o + n2o_flow
        if total_flow <= 0:
            return
        target = clamp(fio2, 0.21, 1.0)
        if n2o_flow <= 0.0:
            o2_flow = clamp((target - 0.21) / 0.79 * total_flow, 0.0, total_flow)
            air_flow = total_flow - o2_flow
            self.set_fgf(o2_flow, air_flow, 0.0)
            return
        o2_needed = (target * total_flow - 0.21 * total_non_n2o) / 0.79
        o2_min_n2o = n2o_flow / 3.0
        if max(o2_needed, o2_min_n2o) <= total_non_n2o:
            o2_flow = clamp(max(o2_needed, o2_min_n2o), 0.0, total_non_n2o)
            air_flow = total_non_n2o - o2_flow
            self.set_fgf(o2_flow, air_flow, min(n2o_flow, 3.0 * o2_flow))
        else:
            o2_flow = clamp(max(target, 0.25) * total_flow, 0.0, total_flow)
            n2o_new = max(0.0, total_flow - o2_flow)
            self.set_fgf(o2_flow, 0.0, min(n2o_new, 3.0 * o2_flow))
