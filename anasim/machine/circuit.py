import math
from dataclasses import dataclass

from anasim.core.utils import clamp, clamp01, clamp_finite
from anasim.machine.gas_supply import GasSupplySystem
from anasim.patient.domain import finite_number


@dataclass
class GasComposition:
    fio2: float = 0.21
    fin2: float = 0.79
    fin2o: float = 0.0
    fi_agent: float = 0.0


class CircleSystem:
    """Well-mixed circle with patient uptake and spill of surplus fresh gas."""

    def __init__(self, volume_l: float = 6.0):
        volume_l = finite_number("volume_l", volume_l)
        if volume_l <= 0.0:
            raise ValueError("volume_l must be greater than zero")
        self.volume = volume_l  # Including the bag
        self.reservoir_capacity = min(3.0, 0.5 * volume_l)
        self.reservoir_volume = self.reservoir_capacity
        self.deliverable_flow_l_min = math.inf
        self.last_net_flow = 0.0  # L/min
        self.last_spill_flow = 0.0  # L/min
        self.last_o2_flush_flow = 0.0  # L/min delivered pure O2 flush
        self.last_uptake_scale = 1.0
        self.composition = GasComposition()
        self.fgf_o2 = 2.0  # L/min
        self.fgf_air = 0.0
        self.fgf_n2o = 0.0
        self.o2_flush_flow = 0.0  # L/min; bypasses vaporizer and N2O proportioning
        self.gas_supply = GasSupplySystem()
        self.vaporizer_setting = 0.0  # %
        self.vaporizer_on = False

    @property
    def oxygen_supply_connected(self) -> bool:
        """Whether adequate oxygen supply pressure (pipeline or backup cylinder) is present."""
        return self.gas_supply.o2.available

    @oxygen_supply_connected.setter
    def oxygen_supply_connected(self, connected: bool) -> None:
        if bool(connected):
            self.gas_supply.o2.set_pipeline(True)
        else:
            self.gas_supply.o2.set_pipeline(False)
            self.gas_supply.o2.set_cylinder_valve(False)

    @property
    def bellows_fraction(self) -> float:
        """Deliverable tidal fraction remaining before the reservoir bag/bellows collapses."""
        return clamp01(self.reservoir_volume / 0.5)

    def delivered_o2_flow(self) -> float:
        """Return oxygen flow reaching the circuit from the supply."""
        if self.fgf_o2 <= 0.0:
            return 0.0
        return self.fgf_o2 * self.gas_supply.o2.delivery_scale

    def delivered_air_flow(self) -> float:
        """Return medical air flow reaching the circuit from the supply."""
        if self.fgf_air <= 0.0:
            return 0.0
        return self.fgf_air * self.gas_supply.air.delivery_scale

    def delivered_o2_flush_flow(self) -> float:
        """Return pure O2 flush flow reaching the circuit (bypasses vaporizer)."""
        if self.o2_flush_flow <= 0.0:
            return 0.0
        return self.o2_flush_flow * self.gas_supply.o2.delivery_scale

    def delivered_n2o_flow(self) -> float:
        """Return N2O flow after the oxygen-pressure fail-safe and 25% O2 guard."""
        if self.fgf_n2o <= 0.0 or not self.gas_supply.o2.available:
            return 0.0
        return min(self.fgf_n2o, 3.0 * self.delivered_o2_flow()) * self.gas_supply.n2o.delivery_scale

    def fgf_total(self) -> float:
        """Return delivered carrier flow before added vapor, L/min."""
        o2 = self.fgf_o2 * self.gas_supply.o2.delivery_scale if self.fgf_o2 > 0.0 else 0.0
        air = self.fgf_air * self.gas_supply.air.delivery_scale if self.fgf_air > 0.0 else 0.0
        if self.fgf_n2o > 0.0 and self.gas_supply.o2.available:
            n2o = min(self.fgf_n2o, 3.0 * o2) * self.gas_supply.n2o.delivery_scale
        else:
            n2o = 0.0
        return o2 + air + n2o

    def vapor_flow(self) -> float:
        """Return vaporizer output flow added to fresh carrier gas, L/min."""
        if not self.vaporizer_on or self.vaporizer_setting <= 0.0:
            return 0.0
        fg_agent = self.vaporizer_setting / 100.0
        return max(0.0, self.fgf_total()) * fg_agent / max(1e-6, 1.0 - fg_agent)

    def total_inflow(
        self, vapor_flow: float | None = None, *, fgf: float | None = None,
    ) -> float:
        """Return total fresh gas inflow including O2 flush and added vapor, L/min."""
        fgf_eff = max(0.0, self.fgf_total() if fgf is None else fgf)
        if vapor_flow is None:
            if self.vaporizer_on and self.vaporizer_setting > 0.0 and fgf_eff > 0.0:
                fg_agent = self.vaporizer_setting / 100.0
                vapor_flow = fgf_eff * fg_agent / max(1e-6, 1.0 - fg_agent)
            else:
                vapor_flow = 0.0
        return fgf_eff + self.delivered_o2_flush_flow() + vapor_flow

    def deliverable_flow(
        self, dt: float, vapor_flow: float | None = None, *, inflow: float | None = None,
    ) -> float:
        """Maximum gas flow (L/min) available from fresh gas plus the reservoir over dt."""
        reservoir_rate = (
            self.reservoir_volume * 60.0 / dt
            if dt > 0.0
            else (math.inf if self.reservoir_volume > 0.0 else 0.0)
        )
        return (self.total_inflow(vapor_flow) if inflow is None else inflow) + reservoir_rate

    def equilibrate(self, uptake_o2: float, fi_agent: float | None = None) -> None:
        """Set steady composition at the supplied agent fraction (or vaporizer steady state) and zero N2O uptake."""
        uptake_o2 = finite_number("uptake_o2", uptake_o2)
        total_fgf = self.fgf_total()
        net_o2 = self.delivered_o2_flow() + 0.21 * self.delivered_air_flow() - uptake_o2
        if total_fgf <= uptake_o2 or net_o2 < 0.0:
            raise ValueError("Circuit equilibrium requires enough oxygen flow and positive spill")
        if fi_agent is None:
            fg_agent = clamp_finite(float(self.vaporizer_setting), 0.0, 99.0, 0.0) / 100.0 if self.vaporizer_on else 0.0
            vapor_flow = total_fgf * fg_agent / (1.0 - fg_agent) if fg_agent > 0.0 else 0.0
            spill = total_fgf + vapor_flow - uptake_o2
            resolved_fi_agent = vapor_flow / spill if spill > 0.0 else 0.0
        else:
            fi_agent = finite_number("fi_agent", fi_agent)
            if not (0.0 <= fi_agent < 1.0):
                raise ValueError("fi_agent must be finite and in [0, 1)")
            resolved_fi_agent = fi_agent
            # Carrier gases occupy 1-Fi_agent of the spill flow. Agent uptake is
            # implicit in the requested Fi_agent, which may differ from the dial.
            spill = (total_fgf - uptake_o2) / (1.0 - resolved_fi_agent)
        composition = self.composition
        composition.fi_agent = resolved_fi_agent
        composition.fin2o = self.delivered_n2o_flow() / spill
        composition.fio2 = net_o2 / spill
        composition.fin2 = max(0.0, 1.0 - resolved_fi_agent - composition.fin2o - composition.fio2)

    def step(
        self,
        dt: float,
        uptake_o2: float,
        uptake_agent: float,
        uptake_n2o: float = 0.0,
        uptake_n2: float = 0.0,
        leak_l_min: float = 0.0,
        rebreathed_share: float = 1.0,
        *,
        drive_gas_l_min: float = 0.0,
        aux_o2_flow_l_min: float = 0.0,
        vaporizer=None,
    ):
        """Advance dt seconds. Uptakes are L/min and negative during washout.

        d(V F)/dt = supplied gas - uptake - (spill + leak) * F for each gas.
        Spill and outward circuit leaks leave at the current circuit composition,
        except exhaled N2 vented directly at the expiratory APL valve before
        rebreathing.
        """
        if not math.isfinite(dt) or dt <= 0.0:
            return
        if math.isfinite(
            uptake_o2 + uptake_agent + uptake_n2o + uptake_n2 + leak_l_min + drive_gas_l_min + aux_o2_flow_l_min
        ):
            uptake_o2 = -1e4 if uptake_o2 < -1e4 else (1e4 if uptake_o2 > 1e4 else uptake_o2)
            uptake_agent = -1e4 if uptake_agent < -1e4 else (1e4 if uptake_agent > 1e4 else uptake_agent)
            uptake_n2o = -1e4 if uptake_n2o < -1e4 else (1e4 if uptake_n2o > 1e4 else uptake_n2o)
            uptake_n2 = -1e4 if uptake_n2 < -1e4 else (1e4 if uptake_n2 > 1e4 else uptake_n2)
            leak_l_min = 0.0 if leak_l_min < 0.0 else (1e4 if leak_l_min > 1e4 else leak_l_min)
            drive_gas_l_min = 0.0 if drive_gas_l_min < 0.0 else (1e4 if drive_gas_l_min > 1e4 else drive_gas_l_min)
            aux_o2_flow_l_min = 0.0 if aux_o2_flow_l_min < 0.0 else (1e4 if aux_o2_flow_l_min > 1e4 else aux_o2_flow_l_min)
        else:
            uptake_o2 = clamp_finite(uptake_o2, -1e4, 1e4, 0.0)
            uptake_agent = clamp_finite(uptake_agent, -1e4, 1e4, 0.0)
            uptake_n2o = clamp_finite(uptake_n2o, -1e4, 1e4, 0.0)
            uptake_n2 = clamp_finite(uptake_n2, -1e4, 1e4, 0.0)
            leak_l_min = clamp_finite(leak_l_min, 0.0, 1e4, 0.0)
            drive_gas_l_min = clamp_finite(drive_gas_l_min, 0.0, 1e4, 0.0)
            aux_o2_flow_l_min = clamp_finite(aux_o2_flow_l_min, 0.0, 1e4, 0.0)
        delivered_o2, delivered_flush, delivered_air, delivered_n2o = self.gas_supply.step(
            dt,
            o2_fgf=self.fgf_o2,
            o2_flush=self.o2_flush_flow,
            air_fgf=self.fgf_air,
            n2o_fgf=self.fgf_n2o,
            drive_demand_l_min=drive_gas_l_min,
            aux_o2_flow_l_min=aux_o2_flow_l_min,
        )
        self.last_o2_flush_flow = delivered_flush
        total_fgf = max(0.0, delivered_o2 + delivered_air + delivered_n2o)
        rebreathed_share = clamp01(rebreathed_share)
        if vaporizer is not None:
            delivered_setting = vaporizer.step(dt, total_fgf)
            self.vaporizer_on = bool(vaporizer.state.is_on)
            self.vaporizer_setting = float(vaporizer.state.setting) if self.vaporizer_on else 0.0
            fg_agent = clamp(delivered_setting / 100.0, 0.0, 0.99) if delivered_setting > 0.0 else 0.0
        else:
            # The dial specifies vapor as a fraction of carrier plus added vapor.
            # O2 flush bypasses the vaporizer and dilutes circuit agent and N2O.
            fg_agent = clamp_finite(float(self.vaporizer_setting), 0.0, 99.0, 0.0) / 100.0 if self.vaporizer_on else 0.0
        vapor_flow = total_fgf * fg_agent / (1.0 - fg_agent) if fg_agent > 0.0 else 0.0
        dt_min = dt / 60.0
        prev_reservoir = self.reservoir_volume
        # Record pre-debit capacity so downstream lung exchange receives this step's gas.
        reservoir_rate = prev_reservoir * 60.0 / dt
        self.deliverable_flow_l_min = total_fgf + delivered_flush + vapor_flow + reservoir_rate
        o2_flow = delivered_o2 + delivered_flush + 0.21 * delivered_air
        n2_flow = 0.79 * delivered_air
        eff_volume = max(1e-6, self.volume - (self.reservoir_capacity - prev_reservoir))
        inv_dt_vol = eff_volume / dt_min
        comp = self.composition
        if uptake_o2 > 0.0:
            max_o2 = o2_flow + comp.fio2 * inv_dt_vol
            if uptake_o2 > max_o2:
                uptake_o2 = max_o2
        if uptake_agent > 0.0:
            max_agent = vapor_flow + comp.fi_agent * inv_dt_vol
            if uptake_agent > max_agent:
                uptake_agent = max_agent
        if uptake_n2o > 0.0:
            max_n2o = delivered_n2o + comp.fin2o * inv_dt_vol
            if uptake_n2o > max_n2o:
                uptake_n2o = max_n2o
        if uptake_n2 > 0.0:
            max_n2 = n2_flow + comp.fin2 * inv_dt_vol
            if uptake_n2 > max_n2:
                uptake_n2 = max_n2
        avail = (
            self.deliverable_flow_l_min
            - min(0.0, uptake_o2)
            - min(0.0, uptake_agent)
            - min(0.0, uptake_n2o)
            - min(0.0, uptake_n2)
        )
        pos_demand = (
            max(0.0, uptake_o2)
            + max(0.0, uptake_agent)
            + max(0.0, uptake_n2o)
            + max(0.0, uptake_n2)
            + leak_l_min
        )
        uptake_scale = 1.0
        if pos_demand > avail and pos_demand > 1e-12:
            uptake_scale = max(0.0, avail) / pos_demand
            if uptake_o2 > 0.0:
                uptake_o2 *= uptake_scale
            if uptake_agent > 0.0:
                uptake_agent *= uptake_scale
            if uptake_n2o > 0.0:
                uptake_n2o *= uptake_scale
            if uptake_n2 > 0.0:
                uptake_n2 *= uptake_scale
            leak_l_min *= uptake_scale
        self.last_uptake_scale = uptake_scale
        bag_flow = (
            total_fgf + delivered_flush + vapor_flow
            - uptake_o2 - uptake_agent - uptake_n2o - uptake_n2 - leak_l_min
        )
        self.last_net_flow = bag_flow
        self.reservoir_volume = min(
            self.reservoir_capacity,
            max(0.0, self.reservoir_volume + bag_flow * dt_min),
        )
        bag_change_rate = (self.reservoir_volume - prev_reservoir) / dt_min
        spill_bulk = max(0.0, bag_flow - max(0.0, bag_change_rate))
        self.last_spill_flow = spill_bulk
        bypassed_n2 = (
            min(-uptake_n2 * (1.0 - rebreathed_share), spill_bulk)
            if uptake_n2 < 0.0 and spill_bulk > 0.0
            else 0.0
        )
        spill = spill_bulk - bypassed_n2
        total_vent = spill + leak_l_min
        next_eff_volume = max(1e-6, self.volume - (self.reservoir_capacity - self.reservoir_volume))
        eff_change_rate = (next_eff_volume - eff_volume) / dt_min
        outflow = total_vent + eff_change_rate
        # Exact constant-rate integration of d(V F)/dt = inflow - uptake - total_vent * F.
        if abs(eff_change_rate) <= 1e-9:
            mixing = (
                -math.expm1(-total_vent * dt_min / eff_volume) / total_vent
                if total_vent > 1e-9
                else dt_min / eff_volume
            )
        elif total_vent <= 1e-9:
            mixing = dt_min / next_eff_volume
        elif abs(outflow) <= 1e-9:
            mixing = -math.log(eff_volume / next_eff_volume) / eff_change_rate
        else:
            mixing = -math.expm1(outflow * math.log(eff_volume / next_eff_volume) / eff_change_rate) / outflow
        self.composition.fio2 += (o2_flow - uptake_o2 - outflow * self.composition.fio2) * mixing
        self.composition.fi_agent += (vapor_flow - uptake_agent - outflow * self.composition.fi_agent) * mixing
        self.composition.fin2o += (delivered_n2o - uptake_n2o - outflow * self.composition.fin2o) * mixing

        # N2 is the balance gas.
        self.composition.fi_agent = clamp01(self.composition.fi_agent)
        self.composition.fio2 = clamp01(self.composition.fio2)
        self.composition.fin2o = clamp01(self.composition.fin2o)

        available = max(0.0, 1.0 - self.composition.fi_agent)
        non_n2 = self.composition.fio2 + self.composition.fin2o
        if non_n2 > available and non_n2 > 0:
            scale = available / non_n2
            self.composition.fio2 *= scale
            self.composition.fin2o *= scale
            non_n2 = self.composition.fio2 + self.composition.fin2o
        self.composition.fin2 = max(0.0, available - non_n2)
