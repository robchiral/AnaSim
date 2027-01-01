"""Unified extracorporeal support controller for VV ECMO, VA ECMO, and CPB."""

from __future__ import annotations

import math

from anasim.core.utils import clamp, clamp01, clamp_finite
from anasim.patient.domain import bounded_number, require_bool
from anasim.physiology.blood_gas_math import (
    temperature_o2_solubility,
    temperature_p50,
    temperature_pco2_scale,
)

from .cardioplegia import (
    CORONARY_SINUS_HIGH_MMHG,
    CardioplegiaController,
    CardioplegiaStepOutput,
)
from .oxygenator import (
    MembraneOxygenator,
    _resolve_oxygenator_contents,
    recirculation_fraction,
    volatile_membrane_conductance,
)
from .sequestration import CircuitSequestration
from .types import (
    BloodGasManagement,
    CannulationType,
    ExtracorporealConfig,
    ExtracorporealMode,
    ExtracorporealState,
    MembraneType,
    OxygenatorPassResult,
)

# Specific heat of whole blood (~3.85 J / mL / °C -> 3850 J / L / °C).
_BLOOD_HEAT_CAP_J_PER_L_C = 3850.0


def watershed_ecmo_fractions(
    pump_flow_l_min: float,
    native_lv_flow_l_min: float,
    cannulation: CannulationType,
) -> tuple[float, float, float]:
    """Return (upper_body_ecmo_share, coronary_ecmo_share, lower_body_ecmo_share).

    In central VA ECMO and CPB, return enters the ascending aorta so upper,
    coronary, and lower beds receive the flow-weighted mixed arterial stream.
    In peripheral (femoral) VA ECMO, retrograde aortic flow meets antegrade LV
    ejection at a flow-dependent aortic watershed (CFD arch-branch simulation in
    Stevens 2017): below 70-75% ECMO support arch branches remain LV-perfused, with 50% left carotid
    mixing near 82% and 50% brachiocephalic mixing above 90% ECMO support. The
    composite upper-body (0.78), lower-body (0.25), and coronary-root (0.88)
    sigmoid midpoints are simulator calibrations.
    """
    if math.isnan(pump_flow_l_min) or math.isnan(native_lv_flow_l_min):
        return 0.0, 0.0, 0.0
    q_pump = max(0.0, pump_flow_l_min)
    q_lv = max(0.0, native_lv_flow_l_min)
    if not (math.isfinite(q_pump) and math.isfinite(q_lv)):
        if math.isinf(q_pump) and not math.isinf(q_lv):
            return 1.0, 1.0, 1.0
        if math.isinf(q_lv) and not math.isinf(q_pump):
            return 0.0, 0.0, 0.0
        ecmo_share = 0.5
    else:
        scale = max(q_pump, q_lv)
        if scale <= 1e-6:
            return 0.0, 0.0, 0.0
        s_pump = q_pump / scale
        s_lv = q_lv / scale
        ecmo_share = clamp01(s_pump / (s_pump + s_lv))
    if cannulation == CannulationType.CENTRAL:
        return ecmo_share, ecmo_share, ecmo_share

    # Smooth sigmoidal watershed across aortic arch (arch midpoint informed by Stevens 2017):
    # - Lower body (femoral/renal) crosses 50% ECMO near ecmo_share ~0.25 and >90% above ~0.45.
    # - Upper body / right radial / carotids cross 50% ECMO near ecmo_share ~0.78.
    # - Coronaries (aortic root) stay LV-perfused until ecmo_share > 0.85-0.90.
    lower = clamp01(1.0 / (1.0 + math.exp(-12.0 * (ecmo_share - 0.25))))
    upper = clamp01(1.0 / (1.0 + math.exp(-14.0 * (ecmo_share - 0.78))))
    coronary = clamp01(1.0 / (1.0 + math.exp(-18.0 * (ecmo_share - 0.88))))
    # Smoothly enforce exact 0 and 1 endpoints from flow share alone (low-flow transit
    # delay is governed by arterial advection Q_tot / V_art in RespiratoryModel).
    share_gate = clamp01(ecmo_share / 0.10)
    lv_gate = clamp01((1.0 - ecmo_share) / 0.08)
    upper_base = upper * share_gate
    coronary_base = coronary * share_gate
    upper = upper_base + (1.0 - lv_gate) * (1.0 - upper_base) * share_gate
    coronary = coronary_base + (1.0 - lv_gate) * (1.0 - coronary_base) * share_gate
    lower = max(lower * share_gate, upper)
    return upper, coronary, lower


class ExtracorporealSystem:
    """Manages VV ECMO, VA ECMO, and CPB circuit state, oxygenator, reservoir, and thermal exchange."""

    def __init__(self, config: ExtracorporealConfig | None = None):
        self.config = config or ExtracorporealConfig()
        self.state = ExtracorporealState(membrane_area_m2=self.config.default_membrane_area_m2)
        self.oxygenator = MembraneOxygenator(area_m2=self.config.default_membrane_area_m2)
        self.sequestration = CircuitSequestration()
        self.cardioplegia = CardioplegiaController()
        self._last_pass: OxygenatorPassResult | None = None
        self._cpb_elapsed_s: float = 0.0

    @property
    def is_active(self) -> bool:
        st = self.state
        return st.active and st.mode is not ExtracorporealMode.NONE

    @property
    def is_vv(self) -> bool:
        st = self.state
        return st.active and st.mode is ExtracorporealMode.VV_ECMO

    @property
    def is_va(self) -> bool:
        st = self.state
        return st.active and st.mode is ExtracorporealMode.VA_ECMO

    @property
    def is_cpb(self) -> bool:
        st = self.state
        return st.active and st.mode is ExtracorporealMode.CPB

    @property
    def is_arterial_support(self) -> bool:
        """True when extracorporeal blood returns to the systemic arterial tree (VA ECMO or CPB)."""
        st = self.state
        return st.active and (st.mode is ExtracorporealMode.VA_ECMO or st.mode is ExtracorporealMode.CPB)

    @property
    def volatile_conductance_l_min(self) -> float:
        return volatile_membrane_conductance(
            self.state.membrane_type,
            self.state.membrane_area_m2,
            self.state.sweep_gas_l_min,
        )

    @property
    def total_circuit_mixing_volume_ml(self) -> float:
        """Extracorporeal tubing + hard-shell reservoir blood volume (mL) held outside patient vessels."""
        if not self.is_active:
            return 0.0
        return max(0.0, self.state.primed_volume_ml + self.state.reservoir_volume_ml)

    def exchange_flow_l_min(
        self,
        *,
        native_pulmonary_flow: float | None = None,
        isolated: bool = False,
        cpb_flow_override: float | None = None,
    ) -> float:
        """Net blood flow (L/min) actively exchanging with systemic circulation (excludes VV recirculation and isolated CPB)."""
        if not self.is_active:
            return 0.0
        st = self.state
        if self.is_cpb:
            if isolated:
                return 0.0
            q = st.blood_flow_l_min if cpb_flow_override is None else cpb_flow_override
            return max(0.0, float(q))
        if self.is_vv:
            qb = max(0.0, float(st.blood_flow_l_min))
            if qb <= 1e-9:
                return 0.0
            if native_pulmonary_flow is not None:
                recirc = recirculation_fraction(qb, max(0.0, float(native_pulmonary_flow)), st.cannulation)
                return qb * (1.0 - recirc)
            return max(0.0, float(st.effective_blood_flow_l_min))
        return max(0.0, float(st.blood_flow_l_min))

    def _validate_session_params(
        self,
        *,
        membrane_type: MembraneType | str,
        membrane_area_m2: float | None,
        prime_volume_ml: float | None,
        default_prime_ml: float,
        max_prime_ml: float,
        blood_flow_l_min: float,
        sweep_gas_l_min: float,
        sweep_fio2: float,
        heater_cooler_on: bool = True,
        water_target_c: float,
        sweep_sevo_percent: float = 0.0,
        lv_vent_l_min: float = 0.0,
        sweep_fco2: float = 0.0,
        venous_clamp_open: float = 1.0,
    ) -> tuple[MembraneType, float, float, float, float, float, bool, float, float, float, float, float]:
        mem = self._parse_membrane(membrane_type)
        area = self.config.default_membrane_area_m2 if membrane_area_m2 is None else bounded_number(
            "membrane area", membrane_area_m2, 0.2, 3.0, unit="m^2",
        )
        prime = default_prime_ml if prime_volume_ml is None else bounded_number(
            "prime volume", prime_volume_ml, 0.0, max_prime_ml, unit="mL",
        )
        q_flow = bounded_number("extracorporeal blood flow", blood_flow_l_min, 0.0, 8.0, unit="L/min")
        sweep = bounded_number("sweep gas flow", sweep_gas_l_min, 0.0, 15.0, unit="L/min")
        fio2 = bounded_number("sweep FiO2", sweep_fio2, 0.21, 1.0)
        hc_on = require_bool("heater_cooler_on", heater_cooler_on)
        water_c = bounded_number("heater-cooler target", water_target_c, 18.0, 38.5, unit="°C")
        sevo = bounded_number("oxygenator sevoflurane", sweep_sevo_percent, 0.0, 8.0, unit="%")
        lv_v = bounded_number("LV vent flow", lv_vent_l_min, 0.0, 3.0, unit="L/min")
        fco2 = bounded_number("sweep FCO2", sweep_fco2, 0.0, 0.10)
        v_clamp = bounded_number("venous clamp", venous_clamp_open, 0.0, 1.0)
        prime = 0.0 if prime <= 1e-9 else prime
        q_flow = 0.0 if q_flow <= 1e-9 else q_flow
        sweep = 0.0 if sweep <= 1e-9 else sweep
        sevo = 0.0 if sevo <= 1e-6 else sevo
        lv_v = 0.0 if lv_v <= 1e-9 else lv_v
        fco2 = 0.0 if fco2 <= 1e-9 else fco2
        v_clamp = 0.0 if v_clamp <= 1e-9 else v_clamp
        return mem, area, prime, q_flow, sweep, fio2, hc_on, water_c, sevo, lv_v, fco2, v_clamp

    def _begin_session(
        self,
        mode: ExtracorporealMode,
        *,
        cannulation: CannulationType,
        membrane_type: MembraneType | str,
        membrane_area_m2: float | None,
        prime_volume_ml: float | None,
        default_prime_ml: float,
        max_prime_ml: float,
        blood_flow_l_min: float,
        sweep_gas_l_min: float,
        sweep_fio2: float,
        heater_cooler_on: bool,
        water_target_c: float,
        sweep_sevo_percent: float = 0.0,
        lv_vent_l_min: float = 0.0,
        sweep_fco2: float = 0.0,
        venous_clamp_open: float = 1.0,
        core_temp_c: float = 37.0,
    ) -> tuple[bool, float]:
        (
            mem, area, prime, q_flow, sweep, fio2, hc_on, water_c, sevo, lv_v, fco2, v_clamp,
        ) = self._validate_session_params(
            membrane_type=membrane_type,
            membrane_area_m2=membrane_area_m2,
            prime_volume_ml=prime_volume_ml,
            default_prime_ml=default_prime_ml,
            max_prime_ml=max_prime_ml,
            blood_flow_l_min=blood_flow_l_min,
            sweep_gas_l_min=sweep_gas_l_min,
            sweep_fio2=sweep_fio2,
            heater_cooler_on=heater_cooler_on,
            water_target_c=water_target_c,
            sweep_sevo_percent=sweep_sevo_percent,
            lv_vent_l_min=lv_vent_l_min,
            sweep_fco2=sweep_fco2,
            venous_clamp_open=venous_clamp_open,
        )
        fresh = self.state.mode is not mode or not self.state.active
        self.state.mode = mode
        self.state.active = True
        self.state.cannulation = cannulation
        self.state.membrane_type = mem
        self.state.membrane_area_m2 = area
        self.oxygenator.area_m2 = area
        self.state.target_blood_flow_l_min = q_flow
        self.state.blood_flow_l_min = q_flow
        self.state.effective_blood_flow_l_min = q_flow
        self.state.sweep_gas_l_min = sweep
        self.state.sweep_fio2 = fio2
        self.state.heater_cooler_on = hc_on
        self.state.water_target_c = water_c
        self.state.sweep_sevo_percent = sevo
        self.state.lv_vent_l_min = lv_v
        self.state.sweep_fco2 = fco2
        self.state.venous_clamp_open = v_clamp
        self._sync_zero_flow_outputs()
        if fresh:
            self._last_pass = None
            self.oxygenator.reset_warm_start()
            self.sequestration.reset()
            self.cardioplegia.reset(
                core_temp_c=core_temp_c,
                preserve_myocardial_temp=self.cardioplegia.myocardial_temp_tracked,
                track_myocardial_temp=(mode is ExtracorporealMode.CPB),
            )
            self.state.venous_suction_alarm = False
            self.state.arterial_outlet_temp_c = float(core_temp_c) if math.isfinite(core_temp_c) else 37.0
            self.state.rewarming_gradient_alarm = False
            self._sync_cardioplegia_state()
        return fresh, prime

    def _resolve_mode_defaults(
        self,
        mode: str,
        *,
        cannulation: CannulationType | str | None = None,
        blood_gas_strategy: BloodGasManagement | str = BloodGasManagement.ALPHA_STAT,
        initial_reservoir_ml: float = 800.0,
    ) -> tuple[ExtracorporealMode, CannulationType, float, float, BloodGasManagement | None, float]:
        if mode == "vv_ecmo":
            cann = self._parse_cannulation(
                CannulationType.FEM_JUG if cannulation is None else cannulation,
                allowed=(CannulationType.FEM_JUG, CannulationType.FEM_FEM, CannulationType.DUAL_LUMEN),
            )
            return ExtracorporealMode.VV_ECMO, cann, self.config.ecmo_prime_volume_ml, 2500.0, None, 0.0
        if mode == "va_ecmo":
            cann = self._parse_cannulation(
                CannulationType.PERIPHERAL_FEM if cannulation is None else cannulation,
                allowed=(CannulationType.PERIPHERAL_FEM, CannulationType.CENTRAL),
            )
            return ExtracorporealMode.VA_ECMO, cann, self.config.ecmo_prime_volume_ml, 2500.0, None, 0.0
        if mode == "cpb":
            strategy = self._parse_bg_strategy(blood_gas_strategy)
            max_cpb_vol = min(3000.0, self.config.cpb_reservoir_max_ml)
            res_init = bounded_number("initial reservoir volume", initial_reservoir_ml, 0.0, max_cpb_vol, unit="mL")
            res_init = 0.0 if res_init <= 1e-9 else res_init
            return (
                ExtracorporealMode.CPB, CannulationType.CENTRAL, self.config.cpb_prime_volume_ml, max_cpb_vol,
                strategy, res_init,
            )
        raise ValueError(f"Unknown extracorporeal mode: {mode!r}")

    def validate_start(
        self,
        mode: str,
        *,
        blood_flow_l_min: float = 4.0,
        sweep_gas_l_min: float = 4.0,
        sweep_fio2: float = 1.0,
        sweep_fco2: float = 0.0,
        sweep_sevo_percent: float = 0.0,
        cannulation: CannulationType | str | None = None,
        membrane_type: MembraneType | str = MembraneType.PMP,
        membrane_area_m2: float | None = None,
        prime_volume_ml: float | None = None,
        initial_reservoir_ml: float = 800.0,
        blood_gas_strategy: BloodGasManagement | str = BloodGasManagement.ALPHA_STAT,
        heater_cooler_on: bool = True,
        water_target_c: float = 37.0,
        lv_vent_l_min: float = 0.0,
        venous_clamp_open: float = 1.0,
        bypass_alarm_mode: bool = True,
    ) -> None:
        """Validate session start parameters atomically before stopping or mutating an active circuit."""
        require_bool("bypass_alarm_mode", bypass_alarm_mode)
        _, _, def_prime, max_prime, _, _ = self._resolve_mode_defaults(
            mode,
            cannulation=cannulation,
            blood_gas_strategy=blood_gas_strategy,
            initial_reservoir_ml=initial_reservoir_ml,
        )
        self._validate_session_params(
            membrane_type=membrane_type,
            membrane_area_m2=membrane_area_m2,
            prime_volume_ml=prime_volume_ml,
            default_prime_ml=def_prime,
            max_prime_ml=max_prime,
            blood_flow_l_min=blood_flow_l_min,
            sweep_gas_l_min=sweep_gas_l_min,
            sweep_fio2=sweep_fio2,
            heater_cooler_on=heater_cooler_on,
            water_target_c=water_target_c,
            sweep_sevo_percent=sweep_sevo_percent,
            lv_vent_l_min=lv_vent_l_min,
            sweep_fco2=sweep_fco2,
            venous_clamp_open=venous_clamp_open,
        )

    def _finish_ecmo_session(self, fresh: bool, prime: float) -> float:
        st = self.state
        st.reservoir_volume_ml = 0.0
        st.aortic_cross_clamp = st.cardioplegia_arrest = st.reservoir_low_alarm = False
        if fresh or st.mode is not ExtracorporealMode.VA_ECMO:
            st.bypass_alarm_mode = False
        if fresh:
            st.primed_volume_ml = prime
            return prime
        return 0.0

    def _start_ecmo_session(
        self,
        mode: str,
        *,
        blood_flow_l_min: float,
        sweep_gas_l_min: float,
        sweep_fio2: float,
        sweep_sevo_percent: float,
        cannulation: CannulationType | str,
        membrane_type: MembraneType | str,
        membrane_area_m2: float | None,
        prime_volume_ml: float | None,
        heater_cooler_on: bool,
        water_target_c: float,
        lv_vent_l_min: float = 0.0,
        core_temp_c: float = 37.0,
    ) -> float:
        ec_mode, cann, def_prime, max_prime, _, _ = self._resolve_mode_defaults(
            mode, cannulation=cannulation,
        )
        fresh, prime = self._begin_session(
            ec_mode, cannulation=cann, membrane_type=membrane_type, membrane_area_m2=membrane_area_m2,
            prime_volume_ml=prime_volume_ml, default_prime_ml=def_prime, max_prime_ml=max_prime,
            blood_flow_l_min=blood_flow_l_min, sweep_gas_l_min=sweep_gas_l_min, sweep_fio2=sweep_fio2,
            heater_cooler_on=heater_cooler_on, water_target_c=water_target_c,
            sweep_sevo_percent=sweep_sevo_percent, lv_vent_l_min=lv_vent_l_min, core_temp_c=core_temp_c,
        )
        return self._finish_ecmo_session(fresh, prime)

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
        heater_cooler_on: bool = True,
        water_target_c: float = 37.0,
        core_temp_c: float = 37.0,
    ) -> float:
        """Initiate VV ECMO and return prime volume (mL) to mix into circulating volume."""
        return self._start_ecmo_session(
            "vv_ecmo",
            blood_flow_l_min=blood_flow_l_min, sweep_gas_l_min=sweep_gas_l_min,
            sweep_fio2=sweep_fio2, sweep_sevo_percent=sweep_sevo_percent,
            cannulation=cannulation, membrane_type=membrane_type,
            membrane_area_m2=membrane_area_m2, prime_volume_ml=prime_volume_ml,
            heater_cooler_on=heater_cooler_on, water_target_c=water_target_c,
            core_temp_c=core_temp_c,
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
        heater_cooler_on: bool = True,
        water_target_c: float = 37.0,
        lv_vent_l_min: float = 0.0,
        core_temp_c: float = 37.0,
    ) -> float:
        """Initiate VA ECMO and return prime volume (mL) to mix into circulating volume."""
        return self._start_ecmo_session(
            "va_ecmo",
            blood_flow_l_min=blood_flow_l_min, sweep_gas_l_min=sweep_gas_l_min,
            sweep_fio2=sweep_fio2, sweep_sevo_percent=sweep_sevo_percent,
            cannulation=cannulation, membrane_type=membrane_type,
            membrane_area_m2=membrane_area_m2, prime_volume_ml=prime_volume_ml,
            heater_cooler_on=heater_cooler_on, water_target_c=water_target_c,
            lv_vent_l_min=lv_vent_l_min, core_temp_c=core_temp_c,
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
        blood_gas_strategy: BloodGasManagement | str = BloodGasManagement.ALPHA_STAT,
        heater_cooler_on: bool = True,
        water_target_c: float = 37.0,
        lv_vent_l_min: float = 0.0,
        venous_clamp_open: float = 1.0,
        bypass_alarm_mode: bool = True,
        core_temp_c: float = 37.0,
    ) -> float:
        """Initiate cardiopulmonary bypass with open venous reservoir.

        Returns the prime volume (mL) mixed into the patient+circuit pool on initiation.
        """
        ec_mode, cann, def_prime, max_prime, strategy, res_init = self._resolve_mode_defaults(
            "cpb",
            blood_gas_strategy=blood_gas_strategy,
            initial_reservoir_ml=initial_reservoir_ml,
        )
        assert strategy is not None
        bypass_mode = require_bool("bypass_alarm_mode", bypass_alarm_mode)
        fresh, prime = self._begin_session(
            ec_mode,
            cannulation=cann,
            membrane_type=membrane_type,
            membrane_area_m2=membrane_area_m2,
            prime_volume_ml=prime_volume_ml,
            default_prime_ml=def_prime,
            max_prime_ml=max_prime,
            blood_flow_l_min=blood_flow_l_min,
            sweep_gas_l_min=sweep_gas_l_min,
            sweep_fio2=sweep_fio2,
            heater_cooler_on=heater_cooler_on,
            water_target_c=water_target_c,
            sweep_sevo_percent=sweep_sevo_percent,
            lv_vent_l_min=lv_vent_l_min,
            sweep_fco2=sweep_fco2,
            venous_clamp_open=venous_clamp_open,
            core_temp_c=core_temp_c,
        )
        st = self.state
        st.blood_gas_strategy = strategy
        st.bypass_alarm_mode = bypass_mode
        if fresh:
            st.aortic_cross_clamp = st.cardioplegia_arrest = False
            # Total prime enters the shared blood+reservoir pool; res_init sits in
            # the hard-shell reservoir while (prime - res_init) fills tubing/patient.
            st.reservoir_volume_ml = min(prime, res_init)
            st.primed_volume_ml = max(0.0, prime - st.reservoir_volume_ml)
        st.reservoir_low_alarm = st.reservoir_volume_ml < self.config.cpb_reservoir_low_ml
        gate = clamp01(st.reservoir_volume_ml / 100.0)
        st.blood_flow_l_min = st.target_blood_flow_l_min * gate
        st.effective_blood_flow_l_min = st.blood_flow_l_min
        self._sync_zero_flow_outputs()
        return prime if fresh else 0.0

    def stop(self, *, core_temp_c: float = 37.0) -> None:
        """Terminate extracorporeal support and reset flow and gas telemetry."""
        preserve_myo = self.cardioplegia.myocardial_temp_tracked
        prev_vasoplegia = self.state.post_cpb_vasoplegia
        self._last_pass = None
        self.oxygenator.reset_warm_start()
        self.sequestration.reset()
        self.cardioplegia.reset(core_temp_c=core_temp_c, preserve_myocardial_temp=preserve_myo)
        self.state = ExtracorporealState(
            membrane_area_m2=self.config.default_membrane_area_m2,
            myocardial_temp_c=self.cardioplegia.myocardial_temp_c,
            arterial_outlet_temp_c=float(core_temp_c) if math.isfinite(core_temp_c) else 37.0,
            post_cpb_vasoplegia=prev_vasoplegia,
        )
        self.oxygenator.area_m2 = self.config.default_membrane_area_m2

    @staticmethod
    def _parse_enum(value, enum_cls, label: str, *, allowed=None):
        if isinstance(value, enum_cls):
            parsed = value
        elif isinstance(value, str):
            parsed = enum_cls(value.strip().lower())
        else:
            raise ValueError(f"Unsupported {label} {value!r}")
        if allowed is not None and parsed not in allowed:
            choices = ", ".join(item.value for item in allowed)
            raise ValueError(f"Unsupported {label} {parsed.value!r}; choose one of: {choices}")
        return parsed

    @classmethod
    def _parse_cannulation(
        cls,
        value: CannulationType | str,
        *,
        allowed: tuple[CannulationType, ...],
    ) -> CannulationType:
        return cls._parse_enum(value, CannulationType, "cannulation", allowed=allowed)

    @classmethod
    def _parse_membrane(cls, value: MembraneType | str) -> MembraneType:
        return cls._parse_enum(value, MembraneType, "membrane type")

    @classmethod
    def _parse_bg_strategy(cls, value: BloodGasManagement | str) -> BloodGasManagement:
        return cls._parse_enum(value, BloodGasManagement, "blood-gas strategy")

    def set_blood_flow(self, l_min: float) -> None:
        if not self.is_active:
            raise ValueError("Extracorporeal blood flow can only be adjusted during active support")
        val = bounded_number("extracorporeal blood flow", l_min, 0.0, 8.0, unit="L/min")
        self.state.target_blood_flow_l_min = 0.0 if val <= 1e-9 else val
        if self.is_cpb:
            gate = clamp01(self.state.reservoir_volume_ml / 100.0)
            self.state.blood_flow_l_min = self.state.target_blood_flow_l_min * gate
            self.state.effective_blood_flow_l_min = self.state.blood_flow_l_min
        else:
            self.state.blood_flow_l_min = self.state.target_blood_flow_l_min
            self.state.effective_blood_flow_l_min = self.state.blood_flow_l_min * (1.0 - self.state.recirculation_fraction)
        if self.state.blood_flow_l_min <= 1e-6:
            self._last_pass = None
        self._sync_zero_flow_outputs()
        if self.is_cpb:
            self._sync_cardioplegia_state()

    def _sync_zero_flow_outputs(self) -> None:
        """Keep oxygenator transfer and exhaust sevo consistent when blood or sweep flow is zero."""
        st = self.state
        if st.sweep_gas_l_min <= 1e-6:
            st.o2_transfer_ml_min = 0.0
            st.co2_removal_ml_min = 0.0
            st.exhaust_sevo_percent = 0.0
        elif st.blood_flow_l_min <= 1e-6:
            st.o2_transfer_ml_min = 0.0
            st.co2_removal_ml_min = 0.0
            st.exhaust_sevo_percent = float(st.sweep_sevo_percent)

    def apply_closed_circuit_drainage_limit(
        self,
        patient_stressed_vol_ml: float,
        patient_blood_volume_ml: float,
        min_patient_blood_volume_ml: float = 500.0,
        *,
        vr_max_l_min: float | None = None,
    ) -> float:
        """Limit closed-circuit VV/VA ECMO pump flow for Guyton venous return and cannula suction."""
        st = self.state
        if not self.is_active or self.is_cpb:
            st.venous_suction_alarm = False
            return st.blood_flow_l_min if self.is_active else 0.0
        min_bv = clamp_finite(min_patient_blood_volume_ml, 0.0, 20000.0, 500.0)
        pat_bv = clamp_finite(patient_blood_volume_ml, 0.0, 20000.0, min_bv)
        vol_margin = max(0.0, pat_bv - min_bv)
        vol_gate = clamp01(vol_margin / 500.0)
        # Active centrifugal suction drainage ceiling (6.0 L/min peripheral, 8.0 L/min central).
        cannula_cap_l_min = 8.0 if st.cannulation is CannulationType.CENTRAL else 6.0
        if vr_max_l_min is not None:
            vr_cap = clamp_finite(vr_max_l_min, 0.0, 100.0, 0.0)
            unclotted = min(st.target_blood_flow_l_min, cannula_cap_l_min, vr_cap) * vol_gate
        else:
            stressed_safe = clamp_finite(patient_stressed_vol_ml, 0.0, 20000.0, 0.0)
            stress_gate = clamp01(stressed_safe / 200.0)
            drain_gate = min(vol_gate, stress_gate)
            unclotted = min(st.target_blood_flow_l_min, cannula_cap_l_min) * drain_gate
        st.venous_suction_alarm = st.target_blood_flow_l_min > 0.5 and unclotted < 0.85 * st.target_blood_flow_l_min
        st.blood_flow_l_min = unclotted
        st.venous_drainage_l_min = st.blood_flow_l_min
        if self.is_va:
            st.effective_blood_flow_l_min = st.blood_flow_l_min
        else:
            st.effective_blood_flow_l_min = st.blood_flow_l_min * (1.0 - st.recirculation_fraction)
        self._sync_zero_flow_outputs()
        return st.blood_flow_l_min

    def set_sweep_gas(self, l_min: float) -> None:
        if not self.is_active:
            raise ValueError("Sweep gas flow can only be adjusted during active support")
        val = bounded_number("sweep gas flow", l_min, 0.0, 15.0, unit="L/min")
        self.state.sweep_gas_l_min = 0.0 if val <= 1e-9 else val
        self._sync_zero_flow_outputs()

    def set_sweep_fio2(self, fio2: float) -> None:
        if not self.is_active:
            raise ValueError("Sweep FiO2 can only be adjusted during active support")
        self.state.sweep_fio2 = bounded_number("sweep FiO2", fio2, 0.21, 1.0)

    def set_sweep_fco2(self, fco2: float) -> None:
        if not self.is_cpb:
            raise ValueError("Sweep CO2 addition is only available during CPB")
        val = bounded_number("sweep FCO2", fco2, 0.0, 0.10)
        self.state.sweep_fco2 = 0.0 if val <= 1e-9 else val

    def set_sweep_sevo(self, percent: float) -> None:
        if not self.is_active:
            raise ValueError("Oxygenator sevoflurane can only be adjusted during active support")
        val = bounded_number("oxygenator sevoflurane", percent, 0.0, 8.0, unit="%")
        self.state.sweep_sevo_percent = 0.0 if val <= 1e-6 else val
        self._sync_zero_flow_outputs()

    def clear_last_pass(self) -> None:
        """Clear cached last oxygenator gas pass (e.g. when circuit flow stops)."""
        self._last_pass = None

    def blend_last_pass_for_low_flow(
        self,
        q_blend: float,
        pre_co2_mmol_l: float,
        pre_o2_l_l: float,
        base_meq_l: float,
        hb_g_dl: float,
        temp_c: float,
        chemistry,
        *,
        methb_fraction: float = 0.0,
    ) -> None:
        """Blend cached post-oxygenator contents toward inlet across ultra-low flow and re-resolve equilibrium."""
        lp = self._last_pass
        if lp is None:
            return
        w = clamp01(q_blend)
        co2_blend = pre_co2_mmol_l + w * (lp.co2_out_mmol_l - pre_co2_mmol_l)
        o2_blend = pre_o2_l_l + w * (lp.o2_out_l_l - pre_o2_l_l)
        methb = clamp01(methb_fraction)
        frac_scale = 1.0 - methb
        hb_o2 = max(0.0, float(hb_g_dl)) * frac_scale
        temp_p50 = temperature_p50(temp_c)
        pco2_scale = temperature_pco2_scale(temp_c)
        solubility = temperature_o2_solubility(temp_c)
        pco2_37, ph_37, po2_out, sat_out, _, _ = _resolve_oxygenator_contents(
            chemistry,
            co2_blend,
            o2_blend,
            base_meq_l,
            hb_o2,
            temp_c,
            pco2_guess=lp.pre_pco2_37 + w * (lp.pco2_out_37 - lp.pre_pco2_37),
            ph_guess=lp.pre_ph_37 + w * (lp.ph_out_37 - lp.pre_ph_37),
            po2_guess=lp.pre_po2 + w * (lp.post_po2 - lp.pre_po2),
            temp_p50=temp_p50,
            pco2_scale=pco2_scale,
            solubility=solubility,
            methb_fraction=methb,
        )
        post_so2 = float(sat_out * frac_scale * 100.0)
        pre_po2 = lp.pre_po2
        pre_so2 = lp.pre_so2
        pre_pco2_37 = lp.pre_pco2_37
        pre_ph_37 = lp.pre_ph_37
        if self.is_vv:
            recirc = clamp01(self.state.recirculation_fraction)
            if recirc >= 1.0 - 1e-9:
                pre_po2 = float(po2_out)
                pre_so2 = post_so2
                pre_pco2_37 = float(pco2_37)
                pre_ph_37 = float(ph_37)
            elif recirc > 0.0:
                pre_co2_eff = pre_co2_mmol_l + recirc * (co2_blend - pre_co2_mmol_l)
                pre_o2_eff = pre_o2_l_l + recirc * (o2_blend - pre_o2_l_l)
                p_pre_co2, p_pre_ph, p_pre_po2, sat_pre, _, _ = _resolve_oxygenator_contents(
                    chemistry,
                    pre_co2_eff,
                    pre_o2_eff,
                    base_meq_l,
                    hb_o2,
                    temp_c,
                    pco2_guess=lp.pre_pco2_37,
                    ph_guess=lp.pre_ph_37,
                    po2_guess=lp.pre_po2,
                    temp_p50=temp_p50,
                    pco2_scale=pco2_scale,
                    solubility=solubility,
                    methb_fraction=methb,
                )
                pre_po2 = float(p_pre_po2)
                pre_so2 = float(sat_pre * frac_scale * 100.0)
                pre_pco2_37 = float(p_pre_co2)
                pre_ph_37 = float(p_pre_ph)
        o2_transfer_l_min = lp.o2_transfer_l_min * w
        co2_removal_l_min = lp.co2_removal_l_min * w
        self._last_pass = OxygenatorPassResult(
            co2_out_mmol_l=co2_blend,
            o2_out_l_l=o2_blend,
            pco2_out_37=float(pco2_37),
            ph_out_37=float(ph_37),
            o2_transfer_l_min=o2_transfer_l_min,
            co2_removal_l_min=co2_removal_l_min,
            pre_po2=pre_po2,
            pre_so2=pre_so2,
            post_po2=float(po2_out),
            post_so2=post_so2,
            pre_pco2_37=pre_pco2_37,
            pre_ph_37=pre_ph_37,
        )
        self.state.o2_transfer_ml_min = o2_transfer_l_min * 1000.0
        self.state.co2_removal_ml_min = co2_removal_l_min * 1000.0
        self.state.pre_oxy_po2 = pre_po2
        self.state.pre_oxy_so2 = pre_so2
        self.state.post_oxy_po2 = float(po2_out)
        self.state.post_oxy_so2 = post_so2

    def set_heater_cooler(self, on: bool, target_c: float | None = None) -> None:
        if not self.is_active:
            raise ValueError("Heater-cooler can only be adjusted during active support")
        on_bool = require_bool("heater_cooler_on", on)
        validated_target = (
            bounded_number("heater-cooler target", target_c, 18.0, 38.5, unit="°C")
            if target_c is not None
            else None
        )
        self.state.heater_cooler_on = on_bool
        if validated_target is not None:
            self.state.water_target_c = validated_target

    def set_venous_clamp(self, open_fraction: float) -> None:
        if not self.is_cpb:
            raise ValueError("Venous line clamp can only be adjusted during active CPB")
        val = bounded_number("venous clamp", open_fraction, 0.0, 1.0)
        self.state.venous_clamp_open = 0.0 if val <= 1e-9 else val

    @property
    def vasoplegia_svr_factor(self) -> float:
        """Post-CPB SIRS/nitric-oxide vasoplegia SVR multiplier (Leyh 2003: SVR <600 dyn*s*cm^-5)."""
        sev = clamp01(self.state.post_cpb_vasoplegia)
        return 1.0 - 0.42 * sev if sev > 0.0 else 1.0

    def reset_vasoplegia(self) -> None:
        """Clear cumulative CPB vasoplegia exposure and active post-CPB vasoplegia."""
        self._cpb_elapsed_s = 0.0
        self.state.post_cpb_vasoplegia = 0.0

    def step_vasoplegia(self, dt: float, *, circulation: float = 1.0) -> float:
        """Track cumulative CPB exposure and gradual post-CPB vasoplegia recovery (Leyh 2003; Levin 2004)."""
        if not math.isfinite(dt) or dt <= 0.0:
            return self.state.post_cpb_vasoplegia
        circ = clamp_finite(circulation, 0.0, 1.0, 0.0)
        cpb_flow_frac = clamp01(self.state.blood_flow_l_min / 0.5) if self.is_cpb else 0.0
        if cpb_flow_frac > 0.0:
            prev_elapsed = self._cpb_elapsed_s
            self._cpb_elapsed_s += dt * cpb_flow_frac
            mid_elapsed = 0.5 * (prev_elapsed + self._cpb_elapsed_s)
            # Prolonged CPB (>60 min) primes inflammatory vasoplegia.
            target = clamp01((mid_elapsed - 3600.0) / 5400.0) * 0.45
            if target > self.state.post_cpb_vasoplegia:
                self.state.post_cpb_vasoplegia += (target - self.state.post_cpb_vasoplegia) * (
                    -math.expm1(-dt * cpb_flow_frac * max(0.2, circ) / 1800.0)
                )
        elif self.state.post_cpb_vasoplegia > 0.0 and circ > 0.0:
            # Post-CPB vasoplegia resolves slowly over hours (tau ~4 h); pressors/MB counteract the SVR fall downstream.
            self.state.post_cpb_vasoplegia *= math.exp(-dt * circ / 14400.0)
            if self.state.post_cpb_vasoplegia < 1e-4:
                self.state.post_cpb_vasoplegia = 0.0
        return self.state.post_cpb_vasoplegia

    def _sync_cardioplegia_state(self) -> None:
        cpg = self.cardioplegia
        st = self.state
        st.cardioplegia_protocol = cpg.protocol
        st.cardioplegia_route = cpg.route
        actually_infusing = cpg.active_infusion and not cpg.infusion_stalled
        st.cardioplegia_active_infusion = actually_infusing
        st.cardioplegia_remaining_ml = cpg.remaining_ml
        st.cardioplegia_crystalloid_ml = cpg.total_crystalloid_ml
        st.cardioplegia_protection = cpg.protection
        st.cardioplegia_redose_due_s = cpg.redose_due_s
        st.cardioplegia_breakthrough = cpg.breakthrough
        st.coronary_sinus_pressure_mmhg = cpg.last_cs_pressure_mmhg
        st.coronary_sinus_high_alarm = cpg.last_cs_pressure_mmhg > CORONARY_SINUS_HIGH_MMHG
        st.myocardial_temp_c = cpg.myocardial_temp_c
        st.cardioplegia_arrest = bool(cpg.arrest_maintained)

    def sync_paused_cardioplegia(
        self, *, isolated: bool = False, viscosity_ratio: float = 1.0,
    ) -> None:
        """Refresh paused cardioplegia stall state and retrograde CS pressure after flow/clamp/reservoir changes."""
        if not self.is_cpb:
            return
        cpg = self.cardioplegia
        if cpg.active_infusion and cpg.remaining_ml > 1e-6:
            rec = cpg.recipe(cpg.protocol, cpg.phase)
            blood_frac = 1.0 - rec.crystalloid_fraction
            blood_avail, max_delivered = self.cardioplegia_delivery_limits(
                blood_frac, isolated=isolated,
            )
            can_infuse = (blood_frac <= 0.0 or blood_avail) and (
                max_delivered is None or max_delivered > 1e-6
            )
            cpg.infusion_stalled = not can_infuse
            cpg.last_cs_pressure_mmhg = (
                cpg.estimate_cs_pressure(viscosity_ratio=viscosity_ratio)
                if can_infuse and cpg.route == "retrograde"
                else 0.0
            )
        else:
            cpg.infusion_stalled = False
            cpg.last_cs_pressure_mmhg = 0.0
        self._sync_cardioplegia_state()

    def set_aortic_cross_clamp(self, clamped: bool) -> None:
        clamped = require_bool("aortic_cross_clamp", clamped)
        if not self.is_cpb:
            raise ValueError("Aortic cross-clamp can only be adjusted during active CPB")
        self.state.aortic_cross_clamp = clamped
        if not clamped:
            self.cardioplegia.on_unclamp()
            self._sync_cardioplegia_state()

    def set_cardioplegia_arrest(self, arrested: bool) -> None:
        arrested = require_bool("cardioplegia_arrest", arrested)
        if not self.is_cpb:
            raise ValueError("Cardioplegia arrest can only be adjusted during active CPB")
        if arrested and self.state.blood_flow_l_min <= 1e-6 and self.state.venous_clamp_open <= 1e-9:
            raise ValueError("Cardioplegia cannot be delivered while CPB circuit is isolated")
        if arrested and not self.state.aortic_cross_clamp:
            self.state.aortic_cross_clamp = True
        self.cardioplegia.set_manual_hold(arrested)
        self._sync_cardioplegia_state()

    def cardioplegia_delivery_limits(
        self,
        blood_frac: float,
        *,
        mean_pump_flow_l_min: float | None = None,
        isolated: bool = False,
        dt_s: float | None = None,
    ) -> tuple[bool, float | None]:
        """Compute aligned (blood_supply_available, max_delivered_ml) for CPB cardioplegia.

        Net reservoir volume change per mL of delivered cardioplegia is
        (return_frac - blood_frac), where return_frac = clamp01(venous_clamp_open):
        open venous drainage returns autologous blood and adds crystalloid to the reservoir,
        while a clamped venous line draws autologous blood out of the reservoir into the patient.
        """
        if isolated or not math.isfinite(blood_frac):
            return False, 0.0
        st = self.state
        if mean_pump_flow_l_min is None:
            pump_flow = st.blood_flow_l_min
        else:
            pump_flow = clamp_finite(mean_pump_flow_l_min, 0.0, 100.0, 0.0)
        return_frac = clamp01(st.venous_clamp_open)
        res_ml = max(0.0, float(st.reservoir_volume_ml))
        headroom_ml = max(0.0, self.config.cpb_reservoir_max_ml - res_ml)
        bf = clamp01(blood_frac)
        net_res_per_ml = return_frac - bf
        max_delivered: float | None = None
        if bf > 0.0:
            supply_l_min = max(pump_flow, return_frac * max(0.0, float(st.venous_drainage_l_min)))
            eff_supply_l_min = supply_l_min + 0.5 * clamp01(res_ml / 20.0)
            if dt_s is not None and math.isfinite(dt_s) and dt_s > 0.0:
                max_by_supply = (eff_supply_l_min * 1000.0 * (dt_s / 60.0)) / bf
            else:
                max_by_supply = (eff_supply_l_min * 1000.0) / bf
            if net_res_per_ml < -1e-9:
                blood_avail = res_ml > 1e-6
                max_by_blood = min(res_ml / (-net_res_per_ml), max_by_supply)
                max_delivered = max_by_blood if max_delivered is None else min(max_delivered, max_by_blood)
            else:
                blood_avail = eff_supply_l_min > 1e-6
                max_delivered = max_by_supply if max_delivered is None else min(max_delivered, max_by_supply)
        else:
            blood_avail = True
        if net_res_per_ml > 1e-9:
            max_by_room = headroom_ml / net_res_per_ml
            max_delivered = max_by_room if max_delivered is None else min(max_delivered, max_by_room)
        return blood_avail, max_delivered

    def start_cardioplegia(
        self,
        protocol: str = "buckberg",
        *,
        route: str = "antegrade",
        phase: str = "induction",
        volume_ml: float | None = None,
        flow_ml_min: float | None = None,
        temp_c: float | None = None,
        viscosity_ratio: float = 1.0,
    ):
        """Start an antegrade or retrograde Buckberg or del Nido cardioplegia dose."""
        if not self.is_cpb:
            raise ValueError("Cardioplegia can only be delivered during active CPB")
        if self.state.blood_flow_l_min <= 1e-6 and self.state.venous_clamp_open <= 1e-9:
            raise ValueError("Cardioplegia cannot be delivered while CPB circuit is isolated")
        rec_preview = self.cardioplegia.recipe(protocol, phase)
        blood_frac = 1.0 - rec_preview.crystalloid_fraction
        blood_avail, max_delivered = self.cardioplegia_delivery_limits(blood_frac)
        can_infuse = (blood_frac <= 0.0 or blood_avail) and (
            max_delivered is None or max_delivered > 1e-6
        )
        rec = self.cardioplegia.start_dose(
            protocol,
            route=route,
            phase=phase,
            volume_ml=volume_ml,
            flow_ml_min=flow_ml_min,
            temp_c=temp_c,
            viscosity_ratio=viscosity_ratio,
            can_infuse=can_infuse,
        )
        if not self.state.aortic_cross_clamp:
            self.state.aortic_cross_clamp = True
        self._sync_cardioplegia_state()
        return rec

    def stop_cardioplegia(self) -> None:
        """Stop an active cardioplegia infusion without releasing aortic cross-clamp."""
        if not self.is_cpb:
            raise ValueError("Cardioplegia can only be stopped during active CPB")
        self.cardioplegia.stop_infusion()
        self._sync_cardioplegia_state()

    def step_cardioplegia(
        self,
        dt: float,
        *,
        core_temp_c: float,
        coronary_flow_reserve: float = 3.5,
        viscosity_ratio: float = 1.0,
        max_delivered_ml: float | None = None,
        blood_supply_available: bool = True,
        coronary_perfusion: float = 1.0,
        oxygen_availability: float = 1.0,
    ) -> CardioplegiaStepOutput:
        """Advance CPB cardioplegia delivery, pressures, and redose protection."""
        out = self.cardioplegia.step(
            dt,
            cross_clamped=self.is_cpb and self.state.aortic_cross_clamp,
            core_temp_c=core_temp_c,
            coronary_flow_reserve=coronary_flow_reserve,
            viscosity_ratio=viscosity_ratio,
            max_delivered_ml=max_delivered_ml,
            blood_supply_available=blood_supply_available,
            coronary_perfusion=coronary_perfusion,
            oxygen_availability=oxygen_availability,
        )
        self._sync_cardioplegia_state()
        return out

    def set_lv_vent(self, l_min: float) -> None:
        val = bounded_number("LV vent flow", l_min, 0.0, 3.0, unit="L/min")
        val = 0.0 if val <= 1e-9 else val
        if val > 0.0 and not self.is_arterial_support:
            raise ValueError("LV vent requires active VA ECMO or CPB")
        self.state.lv_vent_l_min = val

    def set_blood_gas_strategy(self, strategy: BloodGasManagement | str) -> None:
        if not self.is_cpb:
            raise ValueError("Blood-gas management strategy can only be changed during active CPB")
        self.state.blood_gas_strategy = self._parse_bg_strategy(strategy)

    def set_bypass_alarm_mode(self, enabled: bool) -> None:
        enabled = require_bool("bypass_alarm_mode", enabled)
        if not self.is_arterial_support:
            raise ValueError("Bypass alarm mode requires active VA ECMO or CPB")
        self.state.bypass_alarm_mode = enabled

    def compute_heat_exchanger_watts(
        self,
        core_temp_c: float,
        *,
        blood_flow_override_l_min: float | None = None,
    ) -> float:
        """Sensible heat rate (W) delivered to blood by the circuit heater-cooler.

        Applies a <=10 °C water-to-blood clinical perfusion safety ceiling. On VV ECMO,
        only effective non-recirculated blood flow exchanges heat with systemic circulation.
        """
        st = self.state
        if blood_flow_override_l_min is not None:
            eff_flow = clamp_finite(blood_flow_override_l_min, 0.0, 100.0, 0.0)
        else:
            eff_flow = st.effective_blood_flow_l_min if self.is_vv else st.blood_flow_l_min
        if not self.is_active or not st.heater_cooler_on or eff_flow <= 1e-6 or not math.isfinite(core_temp_c):
            st.arterial_outlet_temp_c = float(core_temp_c) if math.isfinite(core_temp_c) else st.arterial_outlet_temp_c
            st.rewarming_gradient_alarm = False
            return 0.0
        # Water bath approaches target within safe gradient of core blood temperature.
        delta_t = clamp(st.water_target_c - core_temp_c, -self.config.hx_max_gradient_c, self.config.hx_max_gradient_c)
        flow_taper = clamp01(eff_flow / 0.10)
        outlet_temp = core_temp_c + flow_taper * self.config.hx_effectiveness * delta_t
        st.arterial_outlet_temp_c = outlet_temp
        # Engelman 2015 CPB temperature guidelines: during active warming, cap arterial
        # outlet <=37.0 °C (Class I) and arterial-venous rewarming gradient <=4.0 °C once
        # arterial outlet >=30.0 °C (Class IIa); active cooling does not trigger rewarm alarms.
        st.rewarming_gradient_alarm = bool(
            eff_flow >= 0.05
            and delta_t > 0.0
            and (
                outlet_temp > 37.05
                or (outlet_temp >= 30.0 and (outlet_temp - core_temp_c) > 4.05)
            )
        )
        return (eff_flow / 60.0) * _BLOOD_HEAT_CAP_J_PER_L_C * self.config.hx_effectiveness * delta_t

    def _cpb_drain_rate(
        self, pos_stressed: float, mcfp_mmhg: float, drain_cond: float, back_p: float,
    ) -> float:
        fill_gate = clamp01(pos_stressed / 250.0)
        driving_head = max(0.0, max(0.0, mcfp_mmhg) + self.config.cpb_drain_siphon_mmhg * fill_gate - back_p)
        return drain_cond * self.state.venous_clamp_open * driving_head * fill_gate

    def estimate_cpb_venous_drainage(
        self,
        patient_stressed_vol_ml: float,
        patient_mcfp_mmhg: float,
        patient_blood_volume_ml: float,
        min_patient_blood_volume_ml: float,
        *,
        drain_conductance_scale: float = 1.0,
        outflow_backpressure_mmhg: float = 0.0,
    ) -> float:
        """Instantaneous passive CPB gravity/VAVD venous drainage rate (L/min) for paused sync."""
        st = self.state
        cfg = self.config
        if not self.is_cpb:
            return 0.0
        if not (
            math.isfinite(patient_stressed_vol_ml)
            and math.isfinite(patient_mcfp_mmhg)
            and math.isfinite(patient_blood_volume_ml)
            and math.isfinite(min_patient_blood_volume_ml)
        ):
            return 0.0
        avail_patient_ml = max(0.0, patient_blood_volume_ml - min_patient_blood_volume_ml)
        if avail_patient_ml <= 1e-6 or st.venous_clamp_open <= 1e-9:
            return 0.0
        cond_scale = clamp(float(drain_conductance_scale), 0.0, 2.0) if math.isfinite(drain_conductance_scale) else 1.0
        back_p = max(0.0, float(outflow_backpressure_mmhg)) if math.isfinite(outflow_backpressure_mmhg) else 0.0
        drain_cond = cfg.cpb_drain_conductance_l_min_mmhg * cond_scale
        drain_l_min = min(self._cpb_drain_rate(max(0.0, patient_stressed_vol_ml), patient_mcfp_mmhg, drain_cond, back_p), 8.0)
        if st.reservoir_volume_ml >= cfg.cpb_reservoir_max_ml - 1e-6:
            return min(drain_l_min, max(0.0, st.blood_flow_l_min))
        return drain_l_min

    def compute_cpb_reservoir_step(
        self,
        dt: float,
        patient_stressed_vol_ml: float,
        patient_mcfp_mmhg: float,
        patient_blood_volume_ml: float,
        min_patient_blood_volume_ml: float,
        *,
        venous_compliance_ml_mmhg: float = 125.0,
        drain_conductance_scale: float = 1.0,
        outflow_backpressure_mmhg: float = 0.0,
    ) -> tuple[float, float]:
        """Compute CPB passive venous drainage and arterial pump return over dt.

        Substeps at <= 0.25 s for step-size invariance. Returns
        (delta_patient_volume_ml, mean_actual_pump_flow_l_min).
        Strict conservation: delta_reservoir_ml = -delta_patient_volume_ml.
        """
        st = self.state
        cfg = self.config
        if (
            not self.is_cpb
            or not math.isfinite(dt)
            or dt <= 0.0
            or not (
                math.isfinite(patient_blood_volume_ml)
                and math.isfinite(patient_stressed_vol_ml)
                and math.isfinite(patient_mcfp_mmhg)
                and math.isfinite(venous_compliance_ml_mmhg)
            )
        ):
            return 0.0, st.blood_flow_l_min if self.is_active else 0.0

        dt = min(dt, 3600.0)
        n_sub = max(1, math.ceil(dt / 0.25))
        sub_dt = dt / n_sub
        res_ml = st.reservoir_volume_ml
        min_bv = clamp_finite(min_patient_blood_volume_ml, 0.0, 20000.0, 0.0)
        pat_bv = clamp_finite(patient_blood_volume_ml, 0.0, 20000.0, min_bv)
        # Keep stressed volume signed across substeps so deficits below unstressed volume
        # absorb arterial return before regenerating positive drainage head (dt-invariant).
        stressed = clamp_finite(patient_stressed_vol_ml, -20000.0, 20000.0, 0.0)
        cv = clamp_finite(venous_compliance_ml_mmhg, 10.0, 5000.0, 100.0)
        safe_mcfp = clamp_finite(patient_mcfp_mmhg, 0.0, 200.0, 0.0)
        cond_scale = clamp(float(drain_conductance_scale), 0.0, 2.0) if math.isfinite(drain_conductance_scale) else 1.0
        back_p = max(0.0, float(outflow_backpressure_mmhg)) if math.isfinite(outflow_backpressure_mmhg) else 0.0
        mcfp_offset = safe_mcfp - max(0.0, stressed) / cv
        start_res_ml = res_ml
        pump_sum = 0.0
        drain_last = 0.0
        pump_last = 0.0

        drain_cond = cfg.cpb_drain_conductance_l_min_mmhg * cond_scale
        for _ in range(n_sub):
            avail_patient_ml = max(0.0, pat_bv - min_bv)
            pos_stressed = max(0.0, stressed)
            mcfp = max(0.0, pos_stressed / cv + mcfp_offset)
            # Passive gravity/VAVD drainage from patient stressed venous pool (Magder and De Varennes 1998).
            drain_l_min = self._cpb_drain_rate(pos_stressed, mcfp, drain_cond, back_p)
            max_drain_l_min = avail_patient_ml / 1000.0 * (60.0 / sub_dt)
            drain_l_min = min(drain_l_min, max_drain_l_min, 8.0)

            # Pump flow cannot draw reservoir below 0 mL; smooth low-level ramp below 100 mL prevents air entrainment.
            # Evaluate the low-level gate at midpoint reservoir volume rather than res_ml + drain * sub_dt
            # so empty-reservoir flow throttling stays independent of sub_dt.
            avail_res_ml = res_ml + drain_l_min * 1000.0 * (sub_dt / 60.0)
            max_pump_l_min = max(0.0, avail_res_ml / 1000.0 * (60.0 / sub_dt))
            pump_guess = min(st.target_blood_flow_l_min * clamp01(res_ml / 100.0), max_pump_l_min)
            res_mid = clamp(
                res_ml + 0.5 * (drain_l_min - pump_guess) * 1000.0 * (sub_dt / 60.0),
                0.0,
                cfg.cpb_reservoir_max_ml,
            )
            low_level_gate = clamp01(res_mid / 100.0)
            actual_pump = min(st.target_blood_flow_l_min * low_level_gate, max_pump_l_min)

            net_to_res_ml = (drain_l_min - actual_pump) * 1000.0 * (sub_dt / 60.0)
            next_res = clamp(res_ml + net_to_res_ml, 0.0, cfg.cpb_reservoir_max_ml)
            delta_res = next_res - res_ml
            realized_drain_l_min = max(0.0, actual_pump + delta_res / 1000.0 * (60.0 / sub_dt))
            res_ml = next_res
            pat_bv -= delta_res
            stressed -= delta_res
            pump_sum += actual_pump
            drain_last = realized_drain_l_min
            pump_last = actual_pump

        st.reservoir_volume_ml = res_ml
        st.venous_drainage_l_min = drain_last
        st.blood_flow_l_min = pump_last
        st.effective_blood_flow_l_min = pump_last
        st.reservoir_low_alarm = res_ml < cfg.cpb_reservoir_low_ml
        return -(res_ml - start_res_ml), pump_sum / n_sub

    def step_gas_exchange(
        self,
        native_co_l_min: float,
        venous_co2_mmol_l: float,
        venous_o2_l_l: float,
        base_meq_l: float,
        hb_g_dl: float,
        temp_c: float,
        chemistry,
        *,
        pco2_v_guess: float = 46.0,
        ph_v_guess: float = 7.36,
        po2_v_guess: float = 40.0,
        methb_fraction: float = 0.0,
        blood_flow_override_l_min: float | None = None,
    ) -> OxygenatorPassResult | None:
        """Advance oxygenator gas transfer and update telemetry."""
        st = self.state
        if not self.is_active:
            self._last_pass = None
            return None
        q_flow = st.blood_flow_l_min if blood_flow_override_l_min is None else max(0.0, float(blood_flow_override_l_min))
        if self.is_vv:
            result, recirc = self.oxygenator.solve_vv_exchange(
                q_flow,
                native_co_l_min,
                st.sweep_gas_l_min,
                st.sweep_fio2,
                venous_co2_mmol_l,
                venous_o2_l_l,
                base_meq_l,
                hb_g_dl,
                temp_c,
                chemistry,
                cannulation=st.cannulation,
                sweep_fco2=st.sweep_fco2,
                area_m2=st.membrane_area_m2,
                pco2_v_guess=pco2_v_guess,
                ph_v_guess=ph_v_guess,
                po2_v_guess=po2_v_guess,
                methb_fraction=methb_fraction,
            )
            st.recirculation_fraction = recirc
            st.effective_blood_flow_l_min = st.blood_flow_l_min * (1.0 - recirc)
        else:
            result = self.oxygenator.solve_pass(
                q_flow,
                st.sweep_gas_l_min,
                st.sweep_fio2,
                venous_co2_mmol_l,
                venous_o2_l_l,
                base_meq_l,
                hb_g_dl,
                temp_c,
                chemistry,
                sweep_fco2=st.sweep_fco2,
                area_m2=st.membrane_area_m2,
                pco2_in_guess=pco2_v_guess,
                ph_in_guess=ph_v_guess,
                po2_in_guess=po2_v_guess,
                methb_fraction=methb_fraction,
            )
            st.recirculation_fraction = 0.0
            st.effective_blood_flow_l_min = st.blood_flow_l_min

        self._last_pass = result
        st.o2_transfer_ml_min = result.o2_transfer_l_min * 1000.0
        st.co2_removal_ml_min = result.co2_removal_l_min * 1000.0
        st.pre_oxy_po2 = result.pre_po2
        st.pre_oxy_so2 = result.pre_so2
        st.post_oxy_po2 = result.post_po2
        st.post_oxy_so2 = result.post_so2
        return result
