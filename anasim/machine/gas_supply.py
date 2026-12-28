"""Medical gas pipelines, backup E-cylinders, and ventilator drive-gas consumption.

Pipeline pressures, secondary cylinder regulator switchover, liquefied N2O
vapor-pressure plateau, and oxygen-pressure fail-safe follow NFPA 99 / ISO
7396-1 anesthesia workstation architecture. Pneumatic bellows ventilator
drive-gas consumption follows Szpisjak 2008.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from anasim.core.utils import clamp01, clamp_finite, saturate_nonneg
from anasim.patient.domain import bounded_number

GAS_NAMES = ("o2", "air", "n2o")
DRIVE_GAS_MODES = ("o2", "o2_only", "air", "electric")

PIPELINE_NOMINAL_PSIG = 50.0
PIPELINE_LOW_PSIG = 35.0
CYLINDER_REGULATOR_PSIG = 45.0
FAILSAFE_CUTOFF_PSIG = 25.0

O2_CYLINDER_CAPACITY_L = 660.0
O2_CYLINDER_FULL_PSIG = 1900.0
O2_CYLINDER_LOW_PSIG = 500.0

AIR_CYLINDER_CAPACITY_L = 625.0
AIR_CYLINDER_FULL_PSIG = 1900.0
AIR_CYLINDER_LOW_PSIG = 500.0

N2O_CYLINDER_CAPACITY_L = 1590.0
N2O_CYLINDER_FULL_PSIG = 745.0
# Liquefied N2O holds ~745 psig at 20 °C until liquid exhausts near 25% remaining (~400 L).
N2O_LIQUID_EXHAUSTION_L = 400.0
N2O_CYLINDER_LOW_PSIG = 500.0

# Combined ventilator-bellows and breathing-circuit internal compliance (L/cmH2O; typical workstation estimate).
CIRCUIT_VENT_COMPLIANCE_L_CMH2O = 0.005


@dataclass(slots=True)
class GasSource:
    """Single medical gas supply with central pipeline and backup E-cylinder."""

    gas: str
    cylinder_capacity_l: float
    cylinder_full_psig: float
    cylinder_low_psig: float
    liquid_exhaustion_l: float = 0.0
    pipeline_connected: bool = True
    pipeline_pressure_psig: float = PIPELINE_NOMINAL_PSIG
    cylinder_valve_open: bool = False
    cylinder_volume_l: float = -1.0
    regulator_psig: float = CYLINDER_REGULATOR_PSIG
    last_flow_l_min: float = 0.0
    last_drive_flow_l_min: float = 0.0
    last_available_fraction: float = 1.0

    def __post_init__(self) -> None:
        for name in ("cylinder_capacity_l", "cylinder_full_psig", "regulator_psig"):
            val = getattr(self, name)
            if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            setattr(self, name, float(val))
        for name in ("cylinder_low_psig", "liquid_exhaustion_l", "pipeline_pressure_psig"):
            val = getattr(self, name)
            if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            setattr(self, name, float(val))
        if isinstance(self.cylinder_volume_l, bool) or not math.isfinite(float(self.cylinder_volume_l)):
            raise ValueError("cylinder_volume_l must be finite")
        self.cylinder_volume_l = float(self.cylinder_volume_l)
        if self.cylinder_volume_l < 0.0:
            self.cylinder_volume_l = self.cylinder_capacity_l

    @property
    def effective_pipeline_psig(self) -> float:
        """Pipeline pressure seen at the workstation inlet gauge (psig)."""
        return max(0.0, self.pipeline_pressure_psig) if self.pipeline_connected else 0.0

    @property
    def cylinder_pressure_psig(self) -> float:
        """Cylinder contents gauge pressure (psig); flat for liquefied N2O until liquid exhausts."""
        vol = max(0.0, self.cylinder_volume_l)
        if vol <= 0.0:
            return 0.0
        if self.liquid_exhaustion_l > 0.0:
            if vol >= self.liquid_exhaustion_l:
                return self.cylinder_full_psig
            return self.cylinder_full_psig * (vol / self.liquid_exhaustion_l)
        return self.cylinder_full_psig * (vol / max(1e-6, self.cylinder_capacity_l))

    @property
    def supply_pressure_psig(self) -> float:
        """Manifold pressure feeding flowmeters and pneumatic subsystems (psig)."""
        pipe_p = self.pipeline_pressure_psig if (self.pipeline_connected and self.pipeline_pressure_psig > 0.0) else 0.0
        if not self.cylinder_valve_open or self.cylinder_volume_l <= 0.0:
            return pipe_p
        cyl_p = min(self.regulator_psig, self.cylinder_pressure_psig)
        return pipe_p if pipe_p >= cyl_p else cyl_p

    @property
    def active_source(self) -> str:
        """Currently supplying source: 'pipeline', 'cylinder', or 'none'."""
        pipe_p = self.pipeline_pressure_psig if (self.pipeline_connected and self.pipeline_pressure_psig > 0.0) else 0.0
        cyl_p = min(self.regulator_psig, self.cylinder_pressure_psig) if (self.cylinder_valve_open and self.cylinder_volume_l > 0.0) else 0.0
        if pipe_p >= cyl_p and pipe_p > 1e-6:
            return "pipeline"
        if cyl_p > 1e-6:
            return "cylinder"
        return "none"

    @property
    def available(self) -> bool:
        """Whether downstream supply pressure meets the workstation fail-safe threshold."""
        return self.supply_pressure_psig >= FAILSAFE_CUTOFF_PSIG

    @property
    def delivery_scale(self) -> float:
        """Fractional flowmeter delivery at current manifold pressure, 0-1 (orifice square-root drop below cutoff)."""
        p = self.supply_pressure_psig
        if p >= FAILSAFE_CUTOFF_PSIG:
            return 1.0
        if p <= 0.0:
            return 0.0
        return math.sqrt(clamp01(p / FAILSAFE_CUTOFF_PSIG))

    @property
    def pipeline_low(self) -> bool:
        """Whether the central wall pipeline gauge is below the low-pressure alarm limit."""
        return self.effective_pipeline_psig < PIPELINE_LOW_PSIG

    @property
    def cylinder_low(self) -> bool:
        """Whether an open backup E-cylinder gauge has fallen below its low-reserve limit."""
        return self.cylinder_valve_open and self.cylinder_pressure_psig < self.cylinder_low_psig

    @property
    def total_draw_l_min(self) -> float:
        """Total gas draw during the last step (fresh gas + flush + drive gas), L/min."""
        return self.last_flow_l_min + self.last_drive_flow_l_min

    @property
    def cylinder_minutes_remaining(self) -> float | None:
        """Estimated usable E-cylinder runtime above fail-safe cutoff (min), math.inf when active with zero draw, or None when the cylinder is not active."""
        if self.active_source != "cylinder":
            return None
        if not self.available:
            return 0.0
        ref_vol = self.liquid_exhaustion_l if self.liquid_exhaustion_l > 0.0 else self.cylinder_capacity_l
        cutoff_l = ref_vol * (FAILSAFE_CUTOFF_PSIG / max(1e-6, self.cylinder_full_psig))
        usable_l = max(0.0, self.cylinder_volume_l - cutoff_l)
        rate = self.total_draw_l_min
        if rate <= 1e-6:
            return math.inf if usable_l > 0.0 else 0.0
        return usable_l / rate

    def set_pipeline(self, connected: bool, pressure_psig: float | None = None) -> None:
        if not isinstance(connected, bool):
            raise ValueError(f"{self.gas} pipeline connected must be a boolean")
        conn = connected
        if pressure_psig is not None:
            p = bounded_number(f"{self.gas} pipeline pressure", pressure_psig, 0.0, 100.0, unit="psig")
        else:
            p = None
        self.pipeline_connected = conn and (p is None or p > 0.0)
        if not self.pipeline_connected:
            self.pipeline_pressure_psig = 0.0
        elif p is not None:
            self.pipeline_pressure_psig = p
        elif self.pipeline_pressure_psig < PIPELINE_LOW_PSIG:
            self.pipeline_pressure_psig = PIPELINE_NOMINAL_PSIG

    def set_pipeline_pressure(self, pressure_psig: float) -> None:
        p = bounded_number(f"{self.gas} pipeline pressure", pressure_psig, 0.0, 100.0, unit="psig")
        self.pipeline_pressure_psig = p
        self.pipeline_connected = p > 0.0

    def set_cylinder_valve(self, open_: bool) -> None:
        if not isinstance(open_, bool):
            raise ValueError(f"{self.gas} cylinder valve open_ must be a boolean")
        self.cylinder_valve_open = open_

    def replace_cylinder(self, fraction: float = 1.0) -> None:
        frac = bounded_number(f"{self.gas} cylinder fraction", fraction, 0.0, 1.0)
        self.cylinder_volume_l = frac * self.cylinder_capacity_l

    def consume(self, dt: float, flow_l_min: float, drive_l_min: float = 0.0) -> tuple[float, float]:
        """Withdraw gas over dt seconds; return actually delivered (flow_l_min, drive_l_min)."""
        flow = saturate_nonneg(float(flow_l_min), 1e4)
        drive = saturate_nonneg(float(drive_l_min), 1e4)
        total = flow + drive
        pipe_p = self.pipeline_pressure_psig if (self.pipeline_connected and self.pipeline_pressure_psig > 0.0) else 0.0
        cyl_p = (
            min(self.regulator_psig, self.cylinder_pressure_psig)
            if (self.cylinder_valve_open and self.cylinder_volume_l > 0.0)
            else 0.0
        )
        if pipe_p >= cyl_p and pipe_p > 1e-6:
            source = "pipeline"
            p = pipe_p
        elif cyl_p > 1e-6:
            source = "cylinder"
            p = cyl_p
        else:
            self.last_flow_l_min = 0.0
            self.last_drive_flow_l_min = 0.0
            self.last_available_fraction = 0.0
            return 0.0, 0.0
        avail = p >= FAILSAFE_CUTOFF_PSIG
        scale = 1.0 if avail else math.sqrt(clamp01(p / FAILSAFE_CUTOFF_PSIG))
        if source == "pipeline" or not math.isfinite(dt) or dt <= 0.0 or total <= 1e-12:
            deliv_flow = flow * scale
            # Pneumatic ventilator drive shuts off below FAILSAFE_CUTOFF_PSIG (25 psig).
            deliv_drive = drive if avail else 0.0
            self.last_flow_l_min = deliv_flow
            self.last_drive_flow_l_min = deliv_drive
            self.last_available_fraction = 1.0 if avail else 0.0
            return deliv_flow, deliv_drive
        dt_min = dt / 60.0
        vol0 = self.cylinder_volume_l
        ref_vol = self.liquid_exhaustion_l if self.liquid_exhaustion_l > 0.0 else self.cylinder_capacity_l
        full_psig = max(1e-6, self.cylinder_full_psig)
        v_cutoff = ref_vol * (FAILSAFE_CUTOFF_PSIG / full_psig)
        v_pipe = ref_vol * (pipe_p / full_psig) if pipe_p > 1e-6 else 0.0
        rem_min = dt_min
        vol = vol0
        t_above = 0.0
        delivered_flow_l = 0.0
        delivered_drive_l = 0.0

        # Phase 1: cylinder supplies full flow + drive while above both failsafe cutoff and pipeline switchover.
        v_phase1_floor = max(v_cutoff, v_pipe)
        if self.regulator_psig >= FAILSAFE_CUTOFF_PSIG and vol > v_phase1_floor and rem_min > 0.0:
            t_to_floor = (vol - v_phase1_floor) / total
            if t_to_floor <= rem_min:
                t_p1 = t_to_floor
                vol = v_phase1_floor
            else:
                t_p1 = rem_min
                vol -= total * t_p1
            rem_min -= t_p1
            t_above += t_p1
            delivered_flow_l += flow * t_p1
            delivered_drive_l += drive * t_p1
        elif self.regulator_psig < FAILSAFE_CUTOFF_PSIG and flow > 0.0 and rem_min > 0.0:
            # Degraded regulator below failsafe cutoff: no drive gas; flow caps at regulator scale down to v_reg.
            v_reg = max(v_pipe, ref_vol * (max(0.0, self.regulator_psig) / full_psig))
            if vol > v_reg:
                reg_flow = flow * math.sqrt(clamp01(self.regulator_psig / FAILSAFE_CUTOFF_PSIG))
                if reg_flow > 0.0:
                    t_to_reg = (vol - v_reg) / reg_flow
                    t_reg = min(rem_min, t_to_reg)
                    vol = v_reg if t_to_reg <= rem_min else (vol - reg_flow * t_reg)
                    delivered_flow_l += reg_flow * t_reg
                    rem_min -= t_reg

        # If a degraded pipeline sits at or above FAILSAFE_CUTOFF_PSIG, it takes over cleanly at v_pipe.
        if rem_min > 0.0 and pipe_p >= FAILSAFE_CUTOFF_PSIG and vol <= v_pipe + 1e-12:
            t_above += rem_min
            delivered_flow_l += flow * rem_min
            delivered_drive_l += drive * rem_min
            rem_min = 0.0

        # Phase 2: cylinder below FAILSAFE_CUTOFF_PSIG (drive valve closed) down to v_pipe (or 0).
        if rem_min > 0.0 and vol > v_pipe and flow > 0.0:
            # Exact orifice discharge dV/dt = -flow * sqrt(V / v_cutoff) down to max(0, v_pipe).
            sqrt_vol = math.sqrt(vol)
            sqrt_floor = math.sqrt(max(0.0, v_pipe))
            sqrt_cutoff = math.sqrt(max(1e-9, v_cutoff))
            t_to_floor = 2.0 * max(0.0, sqrt_vol - sqrt_floor) * sqrt_cutoff / flow
            if rem_min <= t_to_floor:
                sqrt_next = max(sqrt_floor, sqrt_vol - 0.5 * flow * rem_min / sqrt_cutoff)
                vol_next = sqrt_next * sqrt_next
                if v_pipe <= 0.0 and vol_next < 1e-9:
                    vol_next = 0.0
                delivered_flow_l += max(0.0, vol - vol_next)
                vol = vol_next
                rem_min = 0.0
            else:
                delivered_flow_l += max(0.0, vol - v_pipe)
                vol = v_pipe
                rem_min -= t_to_floor

        # Prevent exact-cutoff deadlock when pneumatic drive draws with zero flowmeter draw.
        if rem_min > 0.0 and drive > 0.0 and pipe_p < FAILSAFE_CUTOFF_PSIG and vol <= v_cutoff + 1e-12:
            vol = min(vol, v_cutoff * (1.0 - 1e-6))
            if vol < 1e-9:
                vol = 0.0

        # Phase 3: degraded pipeline below FAILSAFE_CUTOFF_PSIG supplies scaled flowmeter gas only.
        if rem_min > 0.0 and pipe_p > 1e-6 and vol <= v_pipe + 1e-12:
            pipe_scale = math.sqrt(clamp01(pipe_p / FAILSAFE_CUTOFF_PSIG))
            delivered_flow_l += flow * pipe_scale * rem_min
            rem_min = 0.0

        self.cylinder_volume_l = vol
        deliv_flow = delivered_flow_l / dt_min
        deliv_drive = delivered_drive_l / dt_min
        self.last_flow_l_min = deliv_flow
        self.last_drive_flow_l_min = deliv_drive
        self.last_available_fraction = clamp01(t_above / dt_min)
        return deliv_flow, deliv_drive


class GasSupplySystem:
    """Workstation O2, Air, and N2O pipelines, E-cylinders, and ventilator drive gas."""

    def __init__(self, drive_gas_mode: str = "o2") -> None:
        self.o2 = GasSource(
            gas="o2",
            cylinder_capacity_l=O2_CYLINDER_CAPACITY_L,
            cylinder_full_psig=O2_CYLINDER_FULL_PSIG,
            cylinder_low_psig=O2_CYLINDER_LOW_PSIG,
        )
        self.air = GasSource(
            gas="air",
            cylinder_capacity_l=AIR_CYLINDER_CAPACITY_L,
            cylinder_full_psig=AIR_CYLINDER_FULL_PSIG,
            cylinder_low_psig=AIR_CYLINDER_LOW_PSIG,
        )
        self.n2o = GasSource(
            gas="n2o",
            cylinder_capacity_l=N2O_CYLINDER_CAPACITY_L,
            cylinder_full_psig=N2O_CYLINDER_FULL_PSIG,
            cylinder_low_psig=N2O_CYLINDER_LOW_PSIG,
            liquid_exhaustion_l=N2O_LIQUID_EXHAUSTION_L,
        )
        self._sources = {"o2": self.o2, "air": self.air, "n2o": self.n2o}
        self.drive_gas_mode: str = "o2"
        self.set_drive_gas_mode(drive_gas_mode)
        self.last_drive_gas_l_min: float = 0.0

    def source(self, gas: str) -> GasSource:
        norm = str(gas).strip().lower()
        if norm not in self._sources:
            choices = ", ".join(GAS_NAMES)
            raise ValueError(f"Unknown medical gas {gas!r}; choose one of: {choices}")
        return self._sources[norm]

    def set_drive_gas_mode(self, mode: str) -> None:
        norm = str(mode).strip().lower()
        if norm not in DRIVE_GAS_MODES:
            choices = ", ".join(DRIVE_GAS_MODES)
            raise ValueError(f"Unknown ventilator drive gas mode {mode!r}; choose one of: {choices}")
        self.drive_gas_mode = norm

    def resolve_drive_gas(self) -> tuple[str, bool]:
        """Return (active_drive_source, vent_drive_available)."""
        mode = self.drive_gas_mode
        if mode == "electric":
            return "electric", True
        if mode == "o2":
            if self.o2.available:
                return "o2", True
            if self.air.available:
                return "air", True
            return "none", False
        if mode == "o2_only":
            return ("o2", True) if self.o2.available else ("none", False)
        if self.air.available:
            return "air", True
        if self.o2.available:
            return "o2", True
        return "none", False

    @property
    def vent_drive_available(self) -> bool:
        """Whether pneumatic or electric drive power is available to cycle the ventilator."""
        return self.resolve_drive_gas()[1]

    @staticmethod
    def ventilator_drive_gas_demand_l_min(
        *,
        vent_is_on: bool,
        mode: str,
        rr: float,
        vt_l: float,
        ie_ratio: float,
        t_insp: float,
        pip_cmh2o: float,
        fgf_l_min: float,
        mv_supported_l_min: float | None = None,
    ) -> float:
        """Estimated pneumatic bellows drive-gas consumption (L/min; mechanism from Szpisjak 2008).

        Per breath: DG = max(0, VT - FGF * t_I) + C_circuit_vent * PIP,
        with calibrated C_circuit_vent = 5 mL/cmH2O.
        """
        if not vent_is_on or mode == "CPAP" or math.isnan(rr) or rr <= 0.0:
            return 0.0
        rr_safe = clamp_finite(float(rr), 0.0, 200.0, 0.0)
        if rr_safe <= 0.0:
            return 0.0
        period = 60.0 / rr_safe
        if mode.startswith("SIMV") or mode == "PSV":
            t_insp_safe = clamp_finite(float(t_insp), 0.0, 0.8 * period, 1.0)
            t_i = min(t_insp_safe, 0.8 * period)
        else:
            ie_safe = clamp_finite(float(ie_ratio), 0.05, 20.0, 0.5)
            t_i = period * ie_safe / (1.0 + ie_safe)
        eff_vt_l = saturate_nonneg(float(vt_l), 10.0)
        if mv_supported_l_min is not None:
            mv_safe = saturate_nonneg(float(mv_supported_l_min), 200.0)
            eff_vt_l = mv_safe / rr_safe
        fgf_safe = saturate_nonneg(float(fgf_l_min), 1e4)
        pip_safe = saturate_nonneg(float(pip_cmh2o), 150.0)
        fgf_insp_l = fgf_safe * (t_i / 60.0)
        dg_breath_l = max(0.0, eff_vt_l - fgf_insp_l) + CIRCUIT_VENT_COMPLIANCE_L_CMH2O * pip_safe
        return max(0.0, dg_breath_l * rr_safe)

    @staticmethod
    def _consume_with_failover(
        source: GasSource, dt: float, flow_req: float, failover_frac: float, failover_drive: float,
    ) -> tuple[float, float]:
        if failover_frac <= 1e-12 or not math.isfinite(dt) or dt <= 0.0:
            return source.consume(dt, flow_req, 0.0)
        if failover_frac >= 1.0 - 1e-12:
            return source.consume(dt, flow_req, failover_drive)
        t1 = dt * (1.0 - failover_frac)
        t2 = dt * failover_frac
        f1, d1 = source.consume(t1, flow_req, 0.0)
        a1 = source.last_available_fraction
        f2, d2 = source.consume(t2, flow_req, failover_drive)
        a2 = source.last_available_fraction
        w1 = 1.0 - failover_frac
        w2 = failover_frac
        deliv_f = f1 * w1 + f2 * w2
        deliv_d = d1 * w1 + d2 * w2
        source.last_flow_l_min = deliv_f
        source.last_drive_flow_l_min = deliv_d
        source.last_available_fraction = clamp01(a1 * w1 + a2 * w2)
        return deliv_f, deliv_d

    def step(
        self,
        dt: float,
        *,
        o2_fgf: float,
        o2_flush: float,
        air_fgf: float,
        n2o_fgf: float,
        drive_demand_l_min: float = 0.0,
        aux_o2_flow_l_min: float = 0.0,
    ) -> tuple[float, float, float, float]:
        """Consume supplied gases over dt; return delivered (o2_fgf, o2_flush, air_fgf, n2o_fgf)."""
        req_o2_fgf = saturate_nonneg(float(o2_fgf), 1e4)
        req_o2_flush = saturate_nonneg(float(o2_flush), 1e4)
        req_aux_o2 = saturate_nonneg(float(aux_o2_flow_l_min), 1e4)
        req_air_fgf = saturate_nonneg(float(air_fgf), 1e4)
        req_n2o_fgf = saturate_nonneg(float(n2o_fgf), 1e4)
        req_drive = saturate_nonneg(float(drive_demand_l_min), 1e4)

        drive_src, drive_ok = self.resolve_drive_gas()
        drive_req = req_drive if drive_ok and drive_src in ("o2", "air") else 0.0
        o2_avail_before = self.o2.available
        o2_total_flow_req = req_o2_fgf + req_o2_flush + req_aux_o2

        if drive_src == "air":
            deliv_air_fgf, deliv_air_drive = self.air.consume(dt, req_air_fgf, drive_req)
            if (
                drive_req > 0.0
                and self.drive_gas_mode == "air"
                and self.air.last_available_fraction < 1.0 - 1e-9
                and self.o2.available
            ):
                deliv_o2_total, deliv_o2_drive = self._consume_with_failover(
                    self.o2, dt, o2_total_flow_req, 1.0 - self.air.last_available_fraction, drive_req,
                )
            else:
                deliv_o2_total, deliv_o2_drive = self.o2.consume(dt, o2_total_flow_req, 0.0)
        else:
            o2_drive_req = drive_req if drive_src == "o2" else 0.0
            deliv_o2_total, deliv_o2_drive = self.o2.consume(dt, o2_total_flow_req, o2_drive_req)
            if (
                drive_req > 0.0
                and drive_src == "o2"
                and self.drive_gas_mode == "o2"
                and self.o2.last_available_fraction < 1.0 - 1e-9
                and self.air.available
            ):
                deliv_air_fgf, deliv_air_drive = self._consume_with_failover(
                    self.air, dt, req_air_fgf, 1.0 - self.o2.last_available_fraction, drive_req,
                )
            else:
                deliv_air_fgf, deliv_air_drive = self.air.consume(dt, req_air_fgf, 0.0)

        if o2_total_flow_req > 1e-12:
            o2_ratio = deliv_o2_total / o2_total_flow_req
            deliv_o2_fgf = req_o2_fgf * o2_ratio
            deliv_o2_flush = req_o2_flush * o2_ratio
        else:
            deliv_o2_fgf = 0.0
            deliv_o2_flush = 0.0

        # Oxygen-pressure fail-safe and 25% O2 hypoxic guard limit N2O delivery
        # over the exact fraction of dt spent above FAILSAFE_CUTOFF_PSIG.
        o2_avail_frac = self.o2.last_available_fraction if o2_avail_before else 0.0
        o2_fgf_while_avail = req_o2_fgf if o2_avail_frac > 0.0 else 0.0
        req_n2o = min(req_n2o_fgf, 3.0 * o2_fgf_while_avail) * o2_avail_frac
        deliv_n2o_fgf, _ = self.n2o.consume(dt, req_n2o, 0.0)

        self.last_drive_gas_l_min = deliv_o2_drive + deliv_air_drive
        return deliv_o2_fgf, deliv_o2_flush, deliv_air_fgf, deliv_n2o_fgf

    def sync_draw_rates(
        self,
        *,
        o2_fgf: float,
        air_fgf: float,
        n2o_fgf: float,
        drive_demand_l_min: float = 0.0,
        aux_o2_flow_l_min: float = 0.0,
        o2_flush: float = 0.0,
    ) -> tuple[float, float, float, float]:
        """Recompute instantaneous gas draw rates without consuming cylinder volume (dt = 0)."""
        return self.step(
            0.0,
            o2_fgf=o2_fgf,
            o2_flush=o2_flush,
            air_fgf=air_fgf,
            n2o_fgf=n2o_fgf,
            drive_demand_l_min=drive_demand_l_min,
            aux_o2_flow_l_min=aux_o2_flow_l_min,
        )
