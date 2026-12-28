"""Respiratory system mechanics and inspiratory muscle effort."""

import math
from bisect import bisect_right
from typing import TYPE_CHECKING

from anasim.core.utils import clamp_finite
from anasim.patient.domain import finite_number

from .fatigue import RespiratoryFatigue

if TYPE_CHECKING:
    from .lung import LungAeration


class RespiratoryMechanics:
    """Equation of motion: Paw + Pmus = R x flow + V/C + P2 (+ Pcpr during CPR), above PEEP.

    P2 is tissue stress adaptation, a spring in series with a dashpot that lies
    parallel to the static elastance: dP2/dt = E2 x flow - P2/tau2. Volume is
    measured from the current reference at the set PEEP. Each segment is
    integrated exactly; aeration and expiratory coefficients update on fixed
    physical clocks.
    """

    EXPIRATORY_INTERVAL = 0.02  # s; volume-dependent coefficients use a physical clock

    def __init__(self, compliance: float = 0.05, resistance: float = 10.0,
                 aeration: "LungAeration | None" = None,
                 max_inspiratory_pressure: float = RespiratoryFatigue.MAX_PRESSURE):
        """Static compliance in L/cmH2O; airway and tube resistance in cmH2O/(L/s)."""
        compliance = finite_number("compliance", compliance)
        resistance = finite_number("resistance", resistance)
        max_inspiratory_pressure = finite_number("max_inspiratory_pressure", max_inspiratory_pressure)
        if compliance <= 0.0:
            raise ValueError("compliance must be greater than zero")
        if resistance <= 0.0:
            raise ValueError("resistance must be greater than zero")
        if max_inspiratory_pressure <= 0.0:
            raise ValueError("max_inspiratory_pressure must be greater than zero")
        self.resistance = resistance
        self.reference_resistance = resistance  # Before acute airway obstruction.
        self.tube_k2_insp = 0.0  # Rohrer quadratic inspiratory coefficient, cmH2O/(L/s)^2
        self.tube_k2_exp = 0.0  # Rohrer quadratic expiratory coefficient, cmH2O/(L/s)^2
        self.glottic_exp_resistance = 0.0  # Intact-glottis expiratory laryngeal braking, cmH2O/(L/s)
        self.collapse_resistance = 0.0  # Passive inspiratory pharyngeal Starling collapse
        self.bronchospasm = 0.0
        self.bronch_resistance = 0.0
        self.chronic_obstruction = 0.0  # COPD severity
        self.chronic_resistance = 0.0  # COPD resistance that narrows with deflation
        self.aeration = aeration
        self.peep = 0.0
        if aeration is not None:
            self.compliance = aeration.static_compliance
            self.volume_offset = aeration.relaxed_volume - aeration.reference_volume
        else:
            self.compliance = compliance
            self.volume_offset = 0.0  # Shift of the static curve relative to the initial relaxed volume
        # Healthy anesthetized adults: viscoelastic compliance 4x static
        # compliance, time constant 0.82 s (Jonson 1993).
        self.viscoelastic_ratio = 0.25  # E2 / static elastance
        self._base_viscoelastic_tau = 0.82  # s
        self.viscoelastic_tau = self._base_viscoelastic_tau  # s
        self.volume = 0.0  # L
        self._unrefilled_absorption_l = 0.0  # L BTPS subatmospheric gas loss awaiting refill
        self._prev_ee_excess_l: float | None = None
        self._exp_trough_vol: float | None = None
        self._mandatory_ventilating = False
        self._ventilator_managed = False
        self._time_triggered_fraction = 0.0
        self.p2 = 0.0  # cmH2O
        self.effort = PatientEffort(max_inspiratory_pressure=max_inspiratory_pressure)

    def note_volume(self, volume: float) -> None:
        """Record the lowest lung volume reached during the current expiratory phase."""
        if not math.isfinite(volume):
            return
        self._exp_trough_vol = volume if self._exp_trough_vol is None else min(self._exp_trough_vol, volume)

    def _transmitted_peep(self, peep: float) -> float:
        if self.aeration is None:
            return peep
        return peep * max(0.0, min(1.0, self.aeration.pressure_transmission))

    def absorb_gas(self, volume_l: float) -> float:
        """Remove unreplaced alveolar gas absorbed into blood (BTPS L) and return applied volume.

        Clamps sub-atmospheric circuit/lung recoil at a -8 cmH2O negative-pressure
        relief threshold (ISO 80601-2-13) so empty-bellows zero-FGF absorption
        cannot build unphysical deep vacuum.
        """
        if not math.isfinite(volume_l) or volume_l <= 0.0:
            return 0.0
        min_vol = -(self.peep + 8.0) * self.compliance
        applied = min(volume_l, max(0.0, self.volume - min_vol))
        if applied <= 0.0:
            return 0.0
        self.volume -= applied
        self._unrefilled_absorption_l += applied
        if self._exp_trough_vol is not None:
            self._exp_trough_vol -= applied
        self.effort.shift_volume_reference(-applied)
        return applied

    def _clamp_absorption(self) -> float:
        cur = self._unrefilled_absorption_l
        if cur <= 0.0:
            return 0.0
        cap = -self.volume if self.volume < 0.0 else 0.0
        if cur > cap:
            self._unrefilled_absorption_l = cap
            return cap
        return cur

    def _absolute_volume(self, peep: float) -> float:
        assert self.aeration is not None
        return self.aeration.reference_volume + self.volume_offset + self.compliance * peep + self.volume

    def update_aeration(self, dt: float, pressure_area: float, peep: float, *, cpr_active: bool = False) -> float:
        """Return the coordinate shift after updating the static curve, conserving gas volume."""
        aeration = self.aeration
        if aeration is None or dt < 0.0 or not math.isfinite(dt + peep):
            if aeration is None or not math.isfinite(dt) or dt < 0.0 or not math.isfinite(peep):
                return 0.0
        peep = 0.0 if peep < 0.0 else float(peep)
        pressure_area = float(pressure_area) if math.isfinite(pressure_area) else 0.0
        absorbed = self._clamp_absorption() if self._unrefilled_absorption_l > 0.0 else 0.0
        absolute = aeration.reference_volume + self.volume_offset + self.compliance * peep + self.volume
        if not cpr_active:
            frc_cap = absolute + absorbed
            if frc_cap < aeration.frc:
                aeration.frc = frc_cap
        if self._prev_ee_excess_l is not None:
            vol_pos = self.volume if self.volume > 0.0 else 0.0
            if vol_pos < self._prev_ee_excess_l:
                self._prev_ee_excess_l = vol_pos
        if not aeration.advance(dt, pressure_area, end_expiratory_pressure=peep):
            return 0.0
        recoil, compliance = aeration.static_mechanics(absolute)
        volume = compliance * (recoil - peep)
        shift = volume - self.volume
        self.compliance, self.volume = compliance, volume
        if (
            aeration.extra_shunt > 0.0
            or aeration.flooded > 0.0
            or self.viscoelastic_tau != self._base_viscoelastic_tau
        ):
            self.sync_viscoelastic_tau()
        self.volume_offset = absolute - aeration.reference_volume - compliance * peep - volume
        if self._unrefilled_absorption_l > 0.0:
            self._clamp_absorption()
        if cpr_active:
            static_frc = aeration.reference_volume + self.volume_offset + self.compliance * peep + self._unrefilled_absorption_l
            aeration.frc = min(aeration.frc, static_frc)
        if self._exp_trough_vol is not None:
            self._exp_trough_vol += shift
        if shift != 0.0:
            self.effort.shift_volume_reference(shift)
        return shift

    def sync_viscoelastic_tau(self) -> None:
        """Update viscoelastic stress-relaxation time constant from parenchymal lung injury."""
        if self.aeration is None:
            self.viscoelastic_tau = self._base_viscoelastic_tau
            return
        # Eissa 1991 (n=8 ARDS vs n=16 normals): E2/Est stays ~constant (0.34 vs 0.31),
        # while tau2 ~doubles in ARDS (2.56 vs 1.31 s, P < 0.0001) and correlates with
        # parenchymal shunt Qs/QT (P < 0.02), not Est alone.
        injury = min(1.0, max(0.0, self.aeration.extra_shunt / 0.35, self.aeration.flooded / 0.50))
        self.viscoelastic_tau = self._base_viscoelastic_tau * (1.0 + 0.95 * injury)

    def note_end_expiration(self, peep: float, *, settled: bool = False, cpr_active: bool = False) -> None:
        if self.aeration is None or not math.isfinite(peep):
            return
        peep = max(0.0, float(peep))
        absorbed = self._clamp_absorption()
        static_frc = self.aeration.reference_volume + self.volume_offset + self.compliance * peep + absorbed
        # Anchor end-expiratory FRC to the expiratory trough rather than the
        # already-rising volume when inspiratory flow crosses the trigger threshold.
        raw_vol = self.volume if (settled or self._exp_trough_vol is None) else min(self.volume, self._exp_trough_vol)
        self._exp_trough_vol = None
        volume = max(0.0, raw_vol) if cpr_active else raw_vol
        dual_source = self._mandatory_ventilating and self.effort.rr > 0.0 and self.effort.amplitude > 0.0
        if settled or volume <= 0.0 or not dual_source:
            self._prev_ee_excess_l = max(0.0, volume)
            self.aeration.frc = static_frc + volume
            return
        excess = volume
        prev = self._prev_ee_excess_l
        self._prev_ee_excess_l = excess
        # Require sustained end-expiratory hyperinflation across consecutive breaths
        # so single-breath phase overlap between spontaneous and mandatory breaths
        # does not ratchet FRC up and down.
        eff_excess = excess if prev is None else min(excess, prev)
        self.aeration.frc = static_frc + eff_excess

    @property
    def expiratory_obstruction(self) -> float:
        """Combined acute bronchospasm and chronic obstruction, 0-1."""
        if self.bronchospasm == 0.0 and self.chronic_obstruction == 0.0:
            return 0.0
        return 1.0 - (1.0 - self.bronchospasm) * (1.0 - self.chronic_obstruction)

    @property
    def reference_compliance(self) -> float:
        """Low-inflation compliance at the reference aeration, L/cmH2O.

        Integrated patients use this to change stiffness; compliance is the
        current tangent of their changing pressure-volume curve.
        """
        return self.compliance if self.aeration is None else self.aeration.reference_compliance

    @reference_compliance.setter
    def reference_compliance(self, value: float) -> None:
        if self.aeration is None:
            self.compliance = value
        else:
            self.aeration.reference_compliance = value

    @property
    def elastic_pressure(self) -> float:
        """Static recoil pressure above PEEP, as an end-expiratory hold measures it."""
        return self.volume / self.compliance

    def inspiratory_drop(self, flow: float) -> float:
        """Resistive airway and device pressure drop (cmH2O) for signed flow (L/s)."""
        k2 = self.tube_k2_insp if flow >= 0.0 else self.tube_k2_exp
        return (self.resistance + k2 * abs(flow)) * flow

    def configure_airway_device(self, mode: str = "ETT", *, sex: str = "male") -> None:
        """Set adult Rohrer quadratic device coefficients (K2I, K2E) in cmH2O/(L/s)^2."""
        key = mode.strip().upper()
        sex_key = sex.strip().lower()
        if key == "ETT":
            if sex_key == "male":
                self.tube_k2_insp, self.tube_k2_exp = 2.4, 2.0
            elif sex_key == "female":
                self.tube_k2_insp, self.tube_k2_exp = 3.2, 2.7
            else:
                self.tube_k2_insp, self.tube_k2_exp = 2.8, 2.35
        elif key == "SGA":
            self.tube_k2_insp, self.tube_k2_exp = 0.8, 0.8
        elif key == "FONA":
            self.tube_k2_insp, self.tube_k2_exp = 7.9, 6.8
        else:
            self.tube_k2_insp, self.tube_k2_exp = 0.0, 0.0

    def flow_segment(
        self,
        flow: float,
        pmus: tuple[float, float] = (0.0, 0.0),
        *,
        elastance: float | None = None,
        airway_resistance: float | None = None,
        recoil_offset: float = 0.0,
        cpr_pressure: tuple[float, float] = (0.0, 0.0),
    ) -> "FlowSegment":
        """Constant inspiratory flow (L/s) set by the ventilator, or a pause at zero flow."""
        return FlowSegment(
            self, flow, pmus,
            elastance=elastance, airway_resistance=airway_resistance,
            recoil_offset=recoil_offset, cpr_pressure=cpr_pressure,
        )

    def sine_segment(
        self,
        volume: float,
        duration: float,
        start: float,
        pmus: tuple[float, float] = (0.0, 0.0),
        *,
        elastance: float | None = None,
        airway_resistance: float | None = None,
        recoil_offset: float = 0.0,
        cpr_pressure: tuple[float, float] = (0.0, 0.0),
    ) -> "SineSegment":
        """Half-sine flow delivering volume (L) over duration, from start seconds in."""
        return SineSegment(
            self, volume, duration, start, pmus,
            elastance=elastance, airway_resistance=airway_resistance,
            recoil_offset=recoil_offset, cpr_pressure=cpr_pressure,
        )

    def pressure_segment(
        self,
        pressure: tuple[float, float],
        pmus: tuple[float, float] = (0.0, 0.0),
        series_resistance: float = 0.0,
        *,
        elastance: float | None = None,
        airway_resistance: float | None = None,
        recoil_offset: float = 0.0,
        cpr_pressure: tuple[float, float] = (0.0, 0.0),
    ) -> "PressureSegment":
        """Pressure p0 + p1 t applied through series_resistance, such as a circuit limb."""
        if airway_resistance is None and (self.collapse_resistance > 0.0 or self.glottic_exp_resistance > 0.0):
            recoil = self.elastic_pressure + self.p2
            if pressure[0] + pmus[0] - cpr_pressure[0] < recoil:
                # Positive intrapharyngeal expiratory pressure splints passive soft-tissue
                # pharyngeal collapse open (Starling resistor; Eastwood 2005; Hillman 2009),
                # while an unbypassed glottis retains expiratory adductor braking.
                airway_resistance = (
                    max(
                        self.reference_resistance,
                        self.resistance - 0.85 * self.collapse_resistance,
                    )
                    + self.glottic_exp_resistance
                )
        return PressureSegment(
            self, pressure, pmus, series_resistance,
            elastance=elastance, airway_resistance=airway_resistance,
            recoil_offset=recoil_offset, cpr_pressure=cpr_pressure,
        )

    def _expiratory_collapse_offset(self) -> float:
        """Transpulmonary pressure margin (cmH2O) before equal-pressure-point flow limitation."""
        return 5.0 * (1.0 - 0.8 * self.expiratory_obstruction)

    def _expiratory_core(
        self,
        extra_resistance: float = 0.0,
        static_recoil: float | None = None,
    ) -> tuple[float, float, float, float]:
        """Return (intrathoracic_r, ceiling_resistance, recoil, collapse_offset)."""
        aeration = self.aeration
        inflation = self.volume + self.compliance * self.peep
        if aeration is not None:
            inflation += self.volume_offset + aeration.reference_volume - aeration.relaxed_volume
            scale = 10.0 * aeration.reference_compliance
        else:
            scale = 10.0 * self.compliance
        exp_r_diff = self.resistance - 0.85 * self.collapse_resistance
        exp_base_r = (
            self.reference_resistance if self.reference_resistance >= exp_r_diff else exp_r_diff
        ) + self.glottic_exp_resistance
        denom = 1.0 + (inflation / scale if inflation > 0.0 else 0.0)
        intrathoracic_r = (
            exp_base_r
            + extra_resistance
            + 2.0 * (self.bronch_resistance + self.chronic_resistance) / (denom * denom)
        )
        obst = self.expiratory_obstruction
        ceiling_resistance = intrathoracic_r * (1.0 + 0.75 * obst * obst)
        recoil = (self.volume / self.compliance if static_recoil is None else static_recoil) + self.p2
        collapse_offset = 5.0 * (1.0 - 0.8 * obst)
        return intrathoracic_r, ceiling_resistance, recoil, collapse_offset

    def expiration_parameters(
        self,
        pressure,
        pmus,
        series_resistance,
        *,
        extra_resistance: float = 0.0,
        tube_resistance: float = 0.0,
        cpr_pressure: float = 0.0,
        static_recoil: float | None = None,
        _core: tuple[float, float, float, float] | None = None,
    ) -> tuple[float, float, bool]:
        """Expiratory resistance and a recoil-dependent flow ceiling.

        Narrowed airways lose radial traction as the lung empties. A simplified
        equal-pressure-point model limits flow independently of downstream
        pressure (Mead 1967; Lourens 2000). Severe chronic or acute obstruction
        reduces the transpulmonary pressure margin so passive ZEEP tidal
        expiration becomes flow-limited.
        """
        if _core is None:
            intrathoracic_r, ceiling_resistance, recoil, collapse_offset = self._expiratory_core(
                extra_resistance=extra_resistance, static_recoil=static_recoil,
            )
        else:
            intrathoracic_r, ceiling_resistance, recoil, collapse_offset = _core
        resistance = intrathoracic_r + tube_resistance
        free_flow = (pressure[0] + pmus[0] - cpr_pressure - recoil) / (resistance + series_resistance)
        if free_flow >= 0.0:
            # Effort or chest recoil can draw gas through the open circuit before a trigger.
            return self.resistance + extra_resistance + tube_resistance, ceiling_resistance, False
        raw_ceiling = (self.peep + recoil + collapse_offset) / ceiling_resistance
        limited = free_flow < -(raw_ceiling if raw_ceiling > 0.0 else 0.0)
        return resistance, ceiling_resistance, limited


class FlowSegment:
    """Flow is set; Paw = R x flow + V/C + P2 - Pmus + Pcpr. Times are seconds from the segment start."""

    __slots__ = (
        "asymptote",
        "e2",
        "elastance",
        "last_exp",
        "last_t",
        "lung",
        "m0",
        "m1",
        "p20",
        "q",
        "recoil_offset",
        "resistance",
        "tau",
        "v0",
    )

    def __init__(
        self,
        lung: RespiratoryMechanics,
        q: float,
        pmus: tuple[float, float],
        *,
        elastance: float | None = None,
        airway_resistance: float | None = None,
        recoil_offset: float = 0.0,
        cpr_pressure: tuple[float, float] = (0.0, 0.0),
    ):
        self.lung = lung
        self.v0, self.p20 = lung.volume, lung.p2
        self.q = q
        self.recoil_offset = recoil_offset
        self.m0 = pmus[0] - recoil_offset - cpr_pressure[0]
        self.m1 = pmus[1] - cpr_pressure[1]
        base_elastance = 1.0 / lung.compliance
        self.elastance = base_elastance if elastance is None else elastance
        self.e2 = lung.viscoelastic_ratio * base_elastance
        if airway_resistance is None:
            k2 = lung.tube_k2_insp if q >= 0.0 else lung.tube_k2_exp
            self.resistance = lung.resistance + k2 * abs(q)
        else:
            self.resistance = airway_resistance
        self.tau = lung.viscoelastic_tau
        self.asymptote = self.e2 * q * self.tau
        self.last_t: float | None = None
        self.last_exp = 1.0

    def _exp(self, t: float) -> float:
        if t == 0.0:
            return 1.0
        if t == self.last_t:
            return self.last_exp
        val = math.exp(-t / self.tau)
        self.last_t = t
        self.last_exp = val
        return val

    def volume(self, t: float) -> float:
        return self.v0 + self.q * t

    def flow(self, t: float) -> float:
        return self.q

    def dflow(self, t: float) -> float:
        return 0.0

    def p2(self, t: float) -> float:
        return self.asymptote + (self.p20 - self.asymptote) * self._exp(t)

    def paw(self, t: float) -> float:
        return (self.resistance * self.flow(t) + self.elastance * self.volume(t) + self.p2(t)
                - self.m0 - self.m1 * t)

    def sample(self, t: float) -> tuple[float, float, float]:
        """Return lung volume, flow, and airway pressure with one evaluation of each."""
        volume, flow = self.volume(t), self.flow(t)
        paw = self.resistance * flow + self.elastance * volume + self.p2(t) - self.m0 - self.m1 * t
        return volume, flow, paw

    def append_samples(
        self,
        start: float,
        end: float,
        step_dt: float,
        n: int,
        vol_start: float,
        is_final: bool,
        vt: float,
        f1_val: float,
        paw1: float,
        connected: bool,
        peep: float,
        vol_base: float,
        min_paw: float,
        samples_append,
    ) -> None:
        """Append uniform-step ventilator samples using exponential recurrence."""
        previous_volume = vol_start
        q = self.q
        v0 = self.v0
        if not connected:
            for i in range(1, n + 1):
                if i == n and is_final:
                    volume = vt
                else:
                    u = end if i == n else start + step_dt * i
                    volume = v0 + q * u
                samples_append((step_dt, volume - previous_volume, 0.0, 0.0, 0.0))
                previous_volume = volume
            return
        flow_lpm = q * 60.0
        base_const = self.resistance * q + self.asymptote - self.m0
        p2_amp = self.p20 - self.asymptote
        elastance = self.elastance
        m1 = self.m1
        inv_tau = -1.0 / self.tau
        d_exp = math.exp(step_dt * inv_tau)
        e_val = 1.0 if start == 0.0 else math.exp(start * inv_tau)
        for i in range(1, n + 1):
            if i == n and is_final:
                volume = vt
                f_lpm = f1_val * 60.0
                p_val = peep + paw1
            else:
                if i == n:
                    u = end
                    e_val = math.exp(u * inv_tau)
                else:
                    u = start + step_dt * i
                    e_val *= d_exp
                volume = v0 + q * u
                p_val = peep + base_const + elastance * volume + p2_amp * e_val - m1 * u
                f_lpm = flow_lpm
            samples_append((
                step_dt,
                volume - previous_volume,
                min_paw if p_val < min_paw else p_val,
                f_lpm,
                volume + vol_base,
            ))
            previous_volume = volume

    def dpaw(self, t: float) -> float:
        return self.elastance * self.q + (self.asymptote - self.p20) / self.tau * self._exp(t) - self.m1

    def _volume_area(self, t: float) -> float:
        return self.v0 * t + 0.5 * self.q * t * t

    def area(self, t: float) -> float:
        """Integral of Paw over [0, t]."""
        # dP2/dt = E2 x flow - P2/tau integrates to tau (E2 dV - dP2).
        dv = self.volume(t) - self.v0
        p2_area = self.tau * (self.e2 * dv - (self.p2(t) - self.p20))
        return (self.resistance * dv + self.elastance * self._volume_area(t) + p2_area
                - self.m0 * t - 0.5 * self.m1 * t * t)

    def distending_area(self, t: float) -> float:
        """Integral of static recoil plus tissue pressure, above PEEP."""
        dv = self.volume(t) - self.v0
        p2_area = self.tau * (self.e2 * dv - (self.p2(t) - self.p20))
        return self.elastance * self._volume_area(t) + self.recoil_offset * t + p2_area


class SineSegment(FlowSegment):
    """Flow (V/2) w sin(w u), w = pi/duration, where u is time since the flow began."""

    __slots__ = ("amplitude", "gain", "offset", "tube_k2", "u0", "w")

    def __init__(
        self,
        lung,
        volume,
        duration,
        start,
        pmus,
        *,
        elastance: float | None = None,
        airway_resistance: float | None = None,
        recoil_offset: float = 0.0,
        cpr_pressure: tuple[float, float] = (0.0, 0.0),
    ):
        super().__init__(
            lung, 0.0, pmus,
            elastance=elastance, airway_resistance=airway_resistance,
            recoil_offset=recoil_offset, cpr_pressure=cpr_pressure,
        )
        if (
            isinstance(volume, bool)
            or isinstance(duration, bool)
            or isinstance(start, bool)
            or not math.isfinite(float(volume))
            or not math.isfinite(float(duration))
            or not math.isfinite(float(start))
            or float(duration) <= 0.0
        ):
            raise ValueError("SineSegment volume, duration (> 0), and start must be finite")
        vol_f = float(volume)
        self.w = math.pi / float(duration)
        self.amplitude = 0.5 * vol_f
        self.u0 = float(start)
        self.tube_k2 = (
            (lung.tube_k2_insp if vol_f >= 0.0 else lung.tube_k2_exp)
            if airway_resistance is None
            else 0.0
        )
        # P2 = offset exp(-t/tau) + gain F(u), with F the particular solution for sin(w u).
        self.gain = self.e2 * self.amplitude * self.w
        self.offset = self.p20 - self.gain * self._forced(start)

    def _forced(self, u: float) -> float:
        rate = 1.0 / self.tau
        return (rate * math.sin(self.w * u) - self.w * math.cos(self.w * u)) / (rate * rate + self.w * self.w)

    def volume(self, t: float) -> float:
        u = self.u0 + t
        return self.v0 + self.amplitude * (math.cos(self.w * self.u0) - math.cos(self.w * u))

    def flow(self, t: float) -> float:
        return self.amplitude * self.w * math.sin(self.w * (self.u0 + t))

    def dflow(self, t: float) -> float:
        return self.amplitude * self.w * self.w * math.cos(self.w * (self.u0 + t))

    def p2(self, t: float) -> float:
        return self.offset * self._exp(t) + self.gain * self._forced(self.u0 + t)

    def paw(self, t: float) -> float:
        flow = self.flow(t)
        r_eff = self.resistance + self.tube_k2 * abs(flow)
        return r_eff * flow + self.elastance * self.volume(t) + self.p2(t) - self.m0 - self.m1 * t

    def sample(self, t: float) -> tuple[float, float, float]:
        volume, flow = self.volume(t), self.flow(t)
        r_eff = self.resistance + self.tube_k2 * abs(flow)
        paw = r_eff * flow + self.elastance * volume + self.p2(t) - self.m0 - self.m1 * t
        return volume, flow, paw

    def append_samples(
        self,
        start: float,
        end: float,
        step_dt: float,
        n: int,
        vol_start: float,
        is_final: bool,
        vt: float,
        f1_val: float,
        paw1: float,
        connected: bool,
        peep: float,
        vol_base: float,
        min_paw: float,
        samples_append,
    ) -> None:
        previous_volume = vol_start
        if connected:
            for i in range(1, n + 1):
                if i == n and is_final:
                    volume, flow, paw = vt, f1_val, paw1
                else:
                    u = end if i == n else start + step_dt * i
                    volume, flow, paw = self.sample(u)
                p_val = peep + paw
                samples_append((
                    step_dt,
                    volume - previous_volume,
                    min_paw if p_val < min_paw else p_val,
                    flow * 60.0,
                    volume + vol_base,
                ))
                previous_volume = volume
        else:
            for i in range(1, n + 1):
                if i == n and is_final:
                    volume = vt
                else:
                    u = end if i == n else start + step_dt * i
                    volume = self.volume(u)
                samples_append((step_dt, volume - previous_volume, 0.0, 0.0, 0.0))
                previous_volume = volume

    def dpaw(self, t: float) -> float:
        flow = self.flow(t)
        dflow = self.dflow(t)
        dp2 = self.e2 * flow - self.p2(t) / self.tau
        return (self.resistance + 2.0 * self.tube_k2 * abs(flow)) * dflow + self.elastance * flow + dp2 - self.m1

    def area(self, t: float) -> float:
        base_area = super().area(t)
        if self.tube_k2 == 0.0 or t == 0.0:
            return base_area
        u0, u1 = self.u0, self.u0 + t
        aw = self.amplitude * self.w
        sign_a = 1.0 if self.amplitude >= 0.0 else -1.0
        sin2_int = 0.5 * t - 0.25 * (math.sin(2.0 * self.w * u1) - math.sin(2.0 * self.w * u0)) / self.w
        return base_area + sign_a * self.tube_k2 * (aw * aw) * sin2_int

    def _volume_area(self, t: float) -> float:
        u0, u1 = self.u0, self.u0 + t
        return (self.v0 + self.amplitude * math.cos(self.w * u0)) * t - self.amplitude * (
            math.sin(self.w * u1) - math.sin(self.w * u0)) / self.w


class PressureSegment:
    """Pressure P(t) = p0 + p1 t drives flow through the series and airway resistances.

    With x = (V, P2) and drive D = P + Pmus - Pcpr - recoil_offset, x' = A x + b D.
    For a linear drive the solution is exp(At)(x0 - p) + p + q t, with the particular
    solution p + q t below. Paw at the airway is P - series resistance x flow.
    The ventilator queries the same few times repeatedly, so the start and the
    latest time are kept.
    """

    __slots__ = (
        "_half_inv_w",
        "_smw",
        "_spw",
        "az1",
        "d0",
        "d1",
        "gaz1",
        "gy1",
        "gy2",
        "gz1",
        "last",
        "last_t",
        "lung",
        "p0",
        "p1",
        "pp",
        "pv",
        "recoil_offset",
        "rs",
        "rt",
        "s",
        "slope",
        "start",
        "v0",
        "w",
        "y1",
        "y2",
        "z1",
    )

    def __init__(
        self,
        lung: RespiratoryMechanics,
        pressure,
        pmus,
        series_resistance,
        *,
        elastance: float | None = None,
        airway_resistance: float | None = None,
        recoil_offset: float = 0.0,
        cpr_pressure: tuple[float, float] = (0.0, 0.0),
    ):
        self.lung = lung
        v0 = self.v0 = lung.volume
        p20 = lung.p2
        self.p0, self.p1 = pressure
        self.recoil_offset = recoil_offset
        self.d0 = self.p0 + pmus[0] - recoil_offset - cpr_pressure[0]
        self.d1 = self.p1 + pmus[1] - cpr_pressure[1]
        self.rs = series_resistance
        if elastance is None:
            inv_e = lung.compliance
            e = base_elastance = 1.0 / inv_e
        else:
            base_elastance = 1.0 / lung.compliance
            e = elastance
            inv_e = 1.0 / e
        tau = lung.viscoelastic_tau
        e2 = lung.viscoelastic_ratio * base_elastance
        r_aw = lung.resistance if airway_resistance is None else airway_resistance
        rt = self.rt = r_aw + series_resistance
        inv_rt = 1.0 / rt
        inv_tau = 1.0 / tau
        a11 = -e * inv_rt
        a12 = -inv_rt
        a21 = e2 * a11
        a22 = -e2 * inv_rt - inv_tau
        s = 0.5 * (a11 + a22)
        disc = s * s - e * inv_rt * inv_tau
        w = math.sqrt(disc) if disc > 0.0 else 0.0
        self.s = s
        self.w = w
        self._spw = s + w
        self._smw = s - w
        self._half_inv_w = 0.5 / w if w > 0.0 else 0.0
        # Slow drive changes leave V lagging by (R + R2) / E behind D/E.
        e2_tau = e2 * tau
        slope = self.slope = self.d1 * inv_e
        self.pv = self.d0 * inv_e - (rt + e2_tau) * slope * inv_e
        self.pp = e2_tau * slope
        y1 = self.y1 = v0 - self.pv
        y2 = self.y2 = p20 - self.pp
        z1 = self.z1 = a11 * y1 + a12 * y2
        z2 = a21 * y1 + a22 * y2
        az1 = self.az1 = a11 * z1 + a12 * z2
        az2 = a21 * z1 + a22 * z2
        self.gy1 = z1 - s * y1
        self.gy2 = z2 - s * y2
        self.gz1 = az1 - s * z1
        self.gaz1 = a11 * az1 + a12 * az2 - s * az1
        self.start = (v0, p20, z1 + self.slope, az1)
        self.last_t: float | None = None
        self.last: tuple[float, float, float, float] | None = None

    def _evaluate(self, t: float) -> tuple[float, float, float, float]:
        """(V, P2, flow, d flow/dt) at t, using exp(At) x = e^{st} (cosh(wt) x + sinh(wt)/w (A - sI) x)."""
        if t == 0.0:
            return self.start
        if t == self.last_t and self.last is not None:
            return self.last
        wt = self.w * t
        if wt < 1e-4:
            decay = math.exp(self.s * t)
            wt2 = wt * wt
            c = decay * (1.0 + 0.5 * wt2)
            g = decay * t * (1.0 + wt2 / 6.0)
        else:
            fast = math.exp(self._spw * t)
            slow = math.exp(self._smw * t)
            c = 0.5 * (fast + slow)
            g = (fast - slow) * self._half_inv_w
        res = (
            c * self.y1 + g * self.gy1 + self.pv + self.slope * t,
            c * self.y2 + g * self.gy2 + self.pp,
            c * self.z1 + g * self.gz1 + self.slope,
            c * self.az1 + g * self.gaz1,
        )
        self.last_t = t
        self.last = res
        return res

    def state(self, t: float):
        ev = self.start if t == 0.0 else (self.last if (t == self.last_t and self.last is not None) else self._evaluate(t))
        return ev[0], ev[1]

    def volume(self, t: float) -> float:
        if t == 0.0:
            return self.start[0]
        if t == self.last_t and self.last is not None:
            return self.last[0]
        return self._evaluate(t)[0]

    def flow(self, t: float) -> float:
        if t == 0.0:
            return self.start[2]
        if t == self.last_t and self.last is not None:
            return self.last[2]
        return self._evaluate(t)[2]

    def dflow(self, t: float) -> float:
        if t == 0.0:
            return self.start[3]
        if t == self.last_t and self.last is not None:
            return self.last[3]
        return self._evaluate(t)[3]

    def paw(self, t: float) -> float:
        if self.rs == 0.0:
            return self.p0 + self.p1 * t
        f = self.start[2] if t == 0.0 else (self.last[2] if (t == self.last_t and self.last is not None) else self._evaluate(t)[2])
        return self.p0 + self.p1 * t - self.rs * f

    def sample(self, t: float) -> tuple[float, float, float]:
        ev = self.start if t == 0.0 else (self.last if (t == self.last_t and self.last is not None) else self._evaluate(t))
        flow = ev[2]
        return ev[0], flow, self.p0 + self.p1 * t - self.rs * flow

    def append_samples(
        self,
        start: float,
        end: float,
        step_dt: float,
        n: int,
        vol_start: float,
        is_final: bool,
        vt: float,
        f1_val: float,
        paw1: float,
        connected: bool,
        peep: float,
        vol_base: float,
        min_paw: float,
        samples_append,
    ) -> None:
        """Append uniform-step ventilator samples using multiplicative exponential recurrence."""
        previous_volume = vol_start
        if n == 1 and is_final:
            if connected:
                p_val = peep + paw1
                samples_append((
                    step_dt,
                    vt - previous_volume,
                    min_paw if p_val < min_paw else p_val,
                    f1_val * 60.0,
                    vt + vol_base,
                ))
            else:
                samples_append((step_dt, vt - previous_volume, 0.0, 0.0, 0.0))
            return
        w = self.w
        y1 = self.y1
        gy1 = self.gy1
        pv = self.pv
        slope = self.slope
        if w * step_dt >= 1e-4:
            df = math.exp(self._spw * step_dt)
            ds = math.exp(self._smw * step_dt)
            fast = 1.0 if start == 0.0 else math.exp(self._spw * start)
            slow = 1.0 if start == 0.0 else math.exp(self._smw * start)
            half_inv_w = self._half_inv_w
            if connected:
                z1 = self.z1
                gz1 = self.gz1
                p0_peep = peep + self.p0
                p1 = self.p1
                rs = self.rs
                for i in range(1, n + 1):
                    if i == n and is_final:
                        volume = vt
                        flow = f1_val
                        p_val = peep + paw1
                    else:
                        if i == n:
                            u = end
                            fast = math.exp(self._spw * u)
                            slow = math.exp(self._smw * u)
                        else:
                            u = start + step_dt * i
                            fast *= df
                            slow *= ds
                        c = 0.5 * (fast + slow)
                        g = (fast - slow) * half_inv_w
                        volume = c * y1 + g * gy1 + pv + slope * u
                        flow = c * z1 + g * gz1 + slope
                        p_val = p0_peep + p1 * u - rs * flow
                    samples_append((
                        step_dt,
                        volume - previous_volume,
                        min_paw if p_val < min_paw else p_val,
                        flow * 60.0,
                        volume + vol_base,
                    ))
                    previous_volume = volume
            else:
                for i in range(1, n + 1):
                    if i == n and is_final:
                        volume = vt
                    else:
                        if i == n:
                            u = end
                            fast = math.exp(self._spw * u)
                            slow = math.exp(self._smw * u)
                        else:
                            u = start + step_dt * i
                            fast *= df
                            slow *= ds
                        c = 0.5 * (fast + slow)
                        g = (fast - slow) * half_inv_w
                        volume = c * y1 + g * gy1 + pv + slope * u
                    samples_append((step_dt, volume - previous_volume, 0.0, 0.0, 0.0))
                    previous_volume = volume
            return
        if w * end < 1e-4:
            s = self.s
            d_decay = math.exp(s * step_dt)
            decay = 1.0 if start == 0.0 else math.exp(s * start)
            if connected:
                z1 = self.z1
                gz1 = self.gz1
                p0_peep = peep + self.p0
                p1 = self.p1
                rs = self.rs
                for i in range(1, n + 1):
                    if i == n and is_final:
                        volume = vt
                        flow = f1_val
                        p_val = peep + paw1
                    else:
                        if i == n:
                            u = end
                            decay = math.exp(s * u)
                        else:
                            u = start + step_dt * i
                            decay *= d_decay
                        wu = w * u
                        wu2 = wu * wu
                        c = decay * (1.0 + 0.5 * wu2)
                        g = decay * u * (1.0 + wu2 / 6.0)
                        volume = c * y1 + g * gy1 + pv + slope * u
                        flow = c * z1 + g * gz1 + slope
                        p_val = p0_peep + p1 * u - rs * flow
                    samples_append((
                        step_dt,
                        volume - previous_volume,
                        min_paw if p_val < min_paw else p_val,
                        flow * 60.0,
                        volume + vol_base,
                    ))
                    previous_volume = volume
            else:
                for i in range(1, n + 1):
                    if i == n and is_final:
                        volume = vt
                    else:
                        if i == n:
                            u = end
                            decay = math.exp(s * u)
                        else:
                            u = start + step_dt * i
                            decay *= d_decay
                        wu = w * u
                        wu2 = wu * wu
                        c = decay * (1.0 + 0.5 * wu2)
                        g = decay * u * (1.0 + wu2 / 6.0)
                        volume = c * y1 + g * gy1 + pv + slope * u
                    samples_append((step_dt, volume - previous_volume, 0.0, 0.0, 0.0))
                    previous_volume = volume
            return
        # Crossover band where w * step_dt < 1e-4 <= w * end.
        if connected:
            for i in range(1, n + 1):
                if i == n and is_final:
                    volume, flow, paw = vt, f1_val, paw1
                else:
                    u = end if i == n else start + step_dt * i
                    volume, flow, paw = self.sample(u)
                p_val = peep + paw
                samples_append((
                    step_dt,
                    volume - previous_volume,
                    min_paw if p_val < min_paw else p_val,
                    flow * 60.0,
                    volume + vol_base,
                ))
                previous_volume = volume
        else:
            for i in range(1, n + 1):
                if i == n and is_final:
                    volume = vt
                else:
                    u = end if i == n else start + step_dt * i
                    volume = self.volume(u)
                samples_append((step_dt, volume - previous_volume, 0.0, 0.0, 0.0))
                previous_volume = volume

    def dpaw(self, t: float) -> float:
        if self.rs == 0.0:
            return self.p1
        df = self.start[3] if t == 0.0 else (self.last[3] if (t == self.last_t and self.last is not None) else self._evaluate(t)[3])
        return self.p1 - self.rs * df

    def area(self, t: float) -> float:
        if self.rs == 0.0:
            return self.p0 * t + 0.5 * self.p1 * t * t
        vol = self.start[0] if t == 0.0 else (self.last[0] if (t == self.last_t and self.last is not None) else self._evaluate(t)[0])
        return self.p0 * t + 0.5 * self.p1 * t * t - self.rs * (vol - self.v0)

    def distending_area(self, t: float) -> float:
        vol = self.start[0] if t == 0.0 else (self.last[0] if (t == self.last_t and self.last is not None) else self._evaluate(t)[0])
        return (self.d0 + self.recoil_offset) * t + 0.5 * self.d1 * t * t - self.rt * (vol - self.v0)


class ExpiratorySegment(PressureSegment):
    """Exact segment with frozen expiratory resistance or an active flow ceiling.

    When limited, recoil rather than downstream pressure drives flow through
    an upstream resistance. The virtual boundary offset comes from
    `lung._expiratory_collapse_offset()` (5 cmH2O unobstructed down to 1 cmH2O
    at full obstruction). Physical Paw still includes the circuit's actual
    pressure drop.
    """

    __slots__ = (
        "ceiling_resistance",
        "cpr_p0",
        "cpr_p1",
        "elastance",
        "exp_resistance",
        "limited",
        "pmus0",
        "pmus1",
    )

    def __init__(
        self,
        lung,
        pressure,
        pmus,
        series_resistance,
        parameters,
        *,
        elastance: float | None = None,
        recoil_offset: float = 0.0,
        cpr_pressure: tuple[float, float] = (0.0, 0.0),
    ):
        resistance, ceiling_resistance, limited = parameters
        e_eff = (1.0 / lung.compliance) if elastance is None else elastance
        if limited:
            recoil_now = recoil_offset + e_eff * lung.volume + lung.p2
            collapse_p = -lung.peep - lung._expiratory_collapse_offset()
            if recoil_now <= collapse_p:
                # Zero-ceiling airway collapse prevents viscoelastic p2 relaxation from
                # drawing positive inspiratory flow through a collapsed segment.
                super().__init__(
                    lung, (recoil_now, 0.0), (0.0, 0.0),
                    0.0,
                    elastance=elastance, airway_resistance=1e6, recoil_offset=recoil_offset,
                )
            else:
                super().__init__(
                    lung, (collapse_p, 0.0), (0.0, 0.0),
                    ceiling_resistance - lung.resistance,
                    elastance=elastance, recoil_offset=recoil_offset,
                )
        else:
            super().__init__(
                lung, pressure, pmus, series_resistance,
                elastance=elastance, airway_resistance=resistance,
                recoil_offset=recoil_offset, cpr_pressure=cpr_pressure,
            )
        self.p0, self.p1 = pressure
        self.rs = series_resistance
        self.elastance = e_eff
        self.limited = limited
        self.exp_resistance = resistance
        self.ceiling_resistance = ceiling_resistance
        self.pmus0, self.pmus1 = pmus
        self.cpr_p0, self.cpr_p1 = cpr_pressure

    def free_flow_margin(self, t: float) -> float:
        """Signed excess of free-flow drive over the expiratory flow-limitation ceiling (L/s)."""
        vol_t, p2_t = self.state(t)
        recoil_t = self.recoil_offset + self.elastance * vol_t + p2_t
        drive_t = (self.p0 + self.p1 * t) + (self.pmus0 + self.pmus1 * t) - (self.cpr_p0 + self.cpr_p1 * t)
        free_flow_t = (drive_t - recoil_t) / (self.exp_resistance + self.rs)
        raw_ceil = (self.lung.peep + recoil_t + self.lung._expiratory_collapse_offset()) / self.ceiling_resistance
        return free_flow_t + (raw_ceil if raw_ceil > 0.0 else 0.0)


class PatientEffort:
    """Inspiratory muscle pressure with gradual relaxation and support unloading.

    Ti/Ttot is about 0.4 in quiet breathing (Tobin 1983). Opioids slow the rate
    mainly by lengthening expiration, so Ti stops growing at 1.6 s. Unassisted,
    the muscles draw the half-sine flow of quiet breathing, then relax over half
    of Ti. Delivered assistance shortens and weakens contraction; the unloading
    fraction is a teaching approximation based on delivered pressure during
    the previous contraction relative to the unassisted elastic pressure.

    Inflation feedback strengthens with unconsciousness. Its awake threshold
    is twice resting VT (Clark and von Euler 1972); under anesthesia, reaching resting VT
    ends contraction (Polacheck 1980). A breath due while a mechanical breath
    keeps the lungs inflated can wait up to one period for deflation, allowing
    synchronization under anesthesia (Graves 1986).

    Fixed knots approximate the curve with linear drives, retaining exact
    mechanics integration and the same profile at every outer step size.
    """

    TI_FRACTION = 0.4
    TI_MAX = 1.6  # s
    RELEASE_FRACTION = 0.5
    PROFILE_POINTS = 64
    ONSET_FRACTION = 0.1  # Of VT above the lowest volume since the last breath, holding off the next
    AWAKE_INFLATION_VT = 2.0

    def __init__(self, max_inspiratory_pressure: float = RespiratoryFatigue.MAX_PRESSURE):
        self.muscle = RespiratoryFatigue(max_pressure=max_inspiratory_pressure)
        self.rr = 0.0
        self.target_vt = 0.0  # L
        self.amplitude = 0.0  # cmH2O
        self._load_scale = 1.0  # Reciprocal surviving muscle capacity for fatigue load scaling
        self.clock = 0.0  # s since this breath began
        self.period = math.inf
        self.ti = self.release = 0.0
        self._active_end = 0.0
        self.support_pressure = 0.0  # Mean delivered pressure above PEEP during the previous contraction
        self._assistance_area = self._assistance_time = 0.0
        self.unconscious = 0.0  # 0 awake, 1 unconscious; interpolates inflation feedback
        self.bucking = 0.0  # 0-1 Stage II emergence tracheal tube coughing/bucking intensity
        self._waiting = False  # The next breath is due, but the lungs are still inflated
        self._wait_end = math.inf  # Clock time at which it begins regardless
        self._trough = 0.0  # L, lowest lung volume since this breath began
        self._reference_shift = 0.0
        self._release_slope = 0.0
        self._knots: tuple[float, ...] = (math.inf,)
        self._values: tuple[float, ...] = (0.0, 0.0)
        self._unit_clock = -1.0
        self._unit_cached = (0.0, 0.0)

    def set_drive(self, rr: float, vt_l: float) -> None:
        """Rate and unassisted volume for the breaths that follow."""
        self.rr = clamp_finite(float(rr), 0.0, 200.0, 0.0)
        self.target_vt = clamp_finite(float(vt_l), 0.0, 5.0, 0.0)

    def note_assistance(self, dt: float, pressure_area: float) -> None:
        """Accumulate delivered airway pressure above PEEP during contraction."""
        if not math.isfinite(dt) or dt <= 0.0 or not math.isfinite(pressure_area):
            return
        self._assistance_area += pressure_area
        self._assistance_time += dt

    def time_to_break(self) -> float:
        """Seconds to the next change of slope, where segments must split."""
        if self._waiting:
            return self._wait_end - self.clock
        if len(self._knots) == 1 and self._knots[0] == math.inf:
            return math.inf
        i = bisect_right(self._knots, self.clock + 1e-12)
        return self._knots[i] - self.clock if i < len(self._knots) else math.inf

    def pmus(self) -> tuple[float, float]:
        """(value, slope) at the current time until the next breakpoint."""
        if self.amplitude == 0.0:
            return 0.0, 0.0
        if self.clock == self._unit_clock:
            value, slope = self._unit_cached
        else:
            value, slope = self._unit_drive(self.clock)
            self._unit_clock = self.clock
            self._unit_cached = (value, slope)
        return self.amplitude * value, self.amplitude * slope

    def advance(
        self, dt: float, lung: RespiratoryMechanics, series_resistance: float, pmus_area: float | None = None,
    ) -> None:
        if not math.isfinite(dt) or dt < 0.0:
            return
        if pmus_area is None:
            pressure, slope = self.pmus()
            pmus_area = pressure * dt + 0.5 * slope * dt * dt
        self.muscle.step(dt, pmus_area, load_scale=self._load_scale)
        self.clock += dt
        if self.rr > 0.0:
            desired_period = 60.0 / self.rr
            if self.period > desired_period and math.isfinite(self.period):
                min_period = max(self._active_end, self.clock)
                new_period = max(min_period, desired_period)
                if new_period < self.period:
                    self.period = new_period
                    if len(self._knots) >= 2 and self._knots[-1] > self.period:
                        if self.period > self._knots[-2] + 1e-12:
                            self._knots = (*self._knots[:-1], self.period)
                        elif self.period >= self._knots[-2] - 1e-12:
                            self._knots = self._knots[:-1]
                            self._values = self._values[:-1]
            if self._waiting:
                self._wait_end = min(self._wait_end, self.clock + desired_period)
        if self._waiting:
            if self.clock >= self._wait_end - 1e-12:
                self.resume(lung, series_resistance)
        elif self.clock >= self.period - 1e-12:
            if self.rr > 0.0 and lung.volume > self._onset_threshold():
                self._waiting, self._wait_end = True, self.clock + (60.0 / self.rr)
            else:
                self._begin(lung, series_resistance)

    def start(self, lung: RespiratoryMechanics, series_resistance: float) -> None:
        """Begin a breath now if none is in progress, as when breathing resumes after apnea."""
        if self.period == math.inf:
            self._begin(lung, series_resistance)

    def off_switch_volume(self) -> float | None:
        """Inflation above relaxed volume that ends contraction, with stronger feedback under anesthesia."""
        fraction = self.AWAKE_INFLATION_VT + (1.0 - self.AWAKE_INFLATION_VT) * self.unconscious
        return (fraction * self.target_vt + self._reference_shift
                if self.amplitude > 0.0 and self.clock < self.ti - 1e-12 else None)

    def shift_volume_reference(self, shift: float) -> None:
        self._trough += shift
        self._reference_shift += shift

    def shift_peep_reference(self, shift: float) -> None:
        """Shift tracked trough into a new PEEP equilibrium coordinate frame."""
        self._trough += shift

    def end_contraction(self) -> None:
        """Relax from the present pressure."""
        value = self._unit_drive(self.clock)[0]
        kept = bisect_right(self._knots, self.clock - 1e-12)
        self.ti = self.clock
        self._knots = self._knots[:kept] + (self.clock,)
        self._values = self._values[:kept + 1] + (value,)
        self._unit_clock = -1.0
        self._relax(value)
        self._append_bucking_cough()

    def onset_volume(self) -> float | None:
        """Lung volume (L above relaxed volume) below which a waiting breath begins."""
        return self._onset_threshold() if self._waiting else None

    def note_volume(self, volume: float) -> None:
        """Record the lowest lung volume reached in the latest interval."""
        self._trough = min(self._trough, volume)

    def resume(self, lung: RespiratoryMechanics, series_resistance: float) -> None:
        self._waiting = False
        self._begin(lung, series_resistance)

    def _onset_threshold(self) -> float:
        # Measure inflation above the relaxed volume at the current PEEP.
        fraction = self.AWAKE_INFLATION_VT + (self.ONSET_FRACTION - self.AWAKE_INFLATION_VT) * self.unconscious
        return max(self._trough, self._reference_shift) + fraction * self.target_vt

    def _unit_drive(self, t: float) -> tuple[float, float]:
        i = bisect_right(self._knots, t + 1e-12)
        if i >= len(self._knots) or self._knots[i] == math.inf:
            return 0.0, 0.0
        start = self._knots[i - 1] if i else 0.0
        slope = (self._values[i + 1] - self._values[i]) / (self._knots[i] - start)
        return self._values[i] + slope * (t - start), slope

    def _begin(self, lung: RespiratoryMechanics, series_resistance: float) -> None:
        if self._assistance_time > 0.0:
            self.support_pressure = max(0.0, self._assistance_area / self._assistance_time)
        elif not (self.period < math.inf and self.ti <= 1e-9):
            self.support_pressure = 0.0
        self._assistance_area = self._assistance_time = 0.0
        self._unit_clock = -1.0
        if self.rr <= 0.0 or self.target_vt <= 0.0:
            self.clock, self.period, self.amplitude = 0.0, math.inf, 0.0
            self._load_scale = 1.0
            self.ti = self.release = 0.0
            self._active_end = 0.0
            self._knots, self._values = (math.inf,), (0.0, 0.0)
            self.support_pressure = 0.0
            return
        self.clock = 0.0
        self.period = 60.0 / self.rr
        if not lung._mandatory_ventilating and not lung._ventilator_managed:
            lung.note_end_expiration(lung.peep)
        self._trough = lung.volume
        self._reference_shift = 0.0
        recoil = self.target_vt / lung.compliance
        # On patient-triggered breaths, intrinsic PEEP imposes an inspiratory
        # threshold load that pressure support cannot unload (Brochard 1989; Jubran 1995).
        # Time-triggered mandatory breaths bypass patient triggering proportionally.
        time_trig = max(0.0, min(1.0, lung._time_triggered_fraction))
        trigger_load = (1.0 - time_trig) * 0.45 * max(0.0, lung.elastic_pressure)
        elastic_unloading = recoil / (recoil + self.support_pressure)
        unloading = (trigger_load + recoil * elastic_unloading) / max(1e-6, trigger_load + recoil)
        # Upper-airway inspiratory resistive loads prolong inspiratory duty cycle
        # (Ti/Ttot) to defend tidal volume (Im Hof 1986; Hillman 2009);
        # distal expiratory bronchospasm does not prolong inspiration.
        upper_r = max(0.0, lung.resistance - lung.reference_resistance - lung.bronch_resistance)
        load_ti_frac = self.TI_FRACTION + 0.15 * upper_r / (upper_r + 20.0)
        load_ti_max = self.TI_MAX * (load_ti_frac / self.TI_FRACTION)
        self.ti = min(load_ti_frac * self.period, load_ti_max) * math.sqrt(unloading)
        self.release = self.RELEASE_FRACTION * self.ti
        n = self.PROFILE_POINTS
        ti = self.ti
        w_sine = math.pi / ti
        elastance = 1.0 / lung.compliance
        rate = 1.0 / lung.viscoelastic_tau
        gain = lung.viscoelastic_ratio * elastance * 0.5 * w_sine / (rate * rate + w_sine * w_sine)
        r_tot = self._effective_effort_resistance(lung) + series_resistance
        eff_vt = unloading * self.target_vt
        k2_unit = lung.tube_k2_insp * eff_vt
        sin_fn = math.sin
        cos_fn = math.cos
        exp_fn = math.exp
        rising = []
        knots_list = []
        for i in range(n + 1):
            t_i = ti * i / n
            wt = w_sine * t_i
            sin_wt = sin_fn(wt)
            cos_wt = cos_fn(wt)
            flow = 0.5 * w_sine * sin_wt
            volume = 0.5 * (1.0 - cos_wt)
            p2 = gain * (rate * sin_wt - w_sine * cos_wt + w_sine * exp_fn(-rate * t_i))
            rising.append((r_tot + k2_unit * flow) * flow + elastance * volume + p2)
            if i > 0:
                knots_list.append(t_i)
        peak = max(rising)
        self._knots = tuple(knots_list)
        self._values = tuple(value / peak for value in rising)
        # Relaxation continues the final slope, so flow reverses smoothly.
        self._release_slope = max(-3.0, n * self.RELEASE_FRACTION * (rising[-1] - rising[-2]) / rising[-1])
        self._relax(self._values[-1])
        requested = eff_vt / self._unit_volume(lung, series_resistance, eff_vt=eff_vt)
        recoil_ee = (
            lung.aeration.static_mechanics(lung._absolute_volume(lung.peep) + lung._clamp_absorption())[0]
            if lung.aeration is not None
            else lung.peep + lung.elastic_pressure
        )
        # Diaphragmatic length-tension capacity collapses at severe hyperinflation near TLC.
        hyperinflation_scale = min(1.0, max(0.0, 1.0 - max(0.0, recoil_ee - 15.0) / 35.0))
        # Apply fatigue continuously to inspiratory drive so connected (ETT/Mask)
        # breaths match unconnected effort_vt without an extubation cliff, while
        # _load_scale preserves relative neural load on fatigued fibers.
        fatigue_keep = max(0.0, 1.0 - self.muscle.fatigue)
        self.amplitude = min(
            requested * fatigue_keep,
            self.muscle.available_pressure * hyperinflation_scale,
        )
        self._load_scale = (
            1.0 / max(0.25, fatigue_keep)
            if self.amplitude > 1e-6 and self.muscle.fatigue > 0.0
            else 1.0
        )
        self._append_bucking_cough()

    def _relax(self, value: float) -> None:
        """Append relaxation from a unit value at Ti to zero over the release time.

        A cubic Hermite with the breath's release slope, which levels off at zero
        and stays positive for normalized slopes above -3.
        """
        n, m = self.PROFILE_POINTS, self._release_slope
        rel = min(self.release, max(0.0, self.period - self.ti))
        if rel > 1e-12:
            steps = [i / n for i in range(1, n + 1)]
            self._knots += tuple(self.ti + rel * s for s in steps)
            self._values += tuple(value * (1.0 - s) ** 2 * (1.0 + (2.0 + m) * s) for s in steps)
        self._active_end = self._knots[-1] if self._knots else 0.0
        if not self._knots or self.period > self._knots[-1] + 1e-12:
            self._knots += (self.period,)
            self._values += (0.0,)

    def _append_bucking_cough(self) -> None:
        """Append an active expiratory abdominal cough surge (Pmus < 0) during Stage II ETT bucking."""
        if self.bucking <= 1e-3 or self.amplitude <= 1e-3 or not math.isfinite(self.period):
            return
        knots = self._knots
        values = self._values
        if knots and abs(knots[-1] - self.period) <= 1e-12 and abs(values[-1]) <= 1e-12:
            knots = knots[:-1]
            values = values[:-1]
        t_rel_end = knots[-1] if knots else 0.0
        rem_exp = self.period - t_rel_end
        if rem_exp < 0.40:
            return
        cough_cmh2o = 18.0 * clamp_finite(self.bucking, 0.0, 1.0, 0.0) * min(
            1.0, self.muscle.available_pressure / 45.0,
        )
        if cough_cmh2o <= 0.1:
            return
        unit_cough = -min(4.0, cough_cmh2o / self.amplitude)
        latency = min(0.06, 0.12 * rem_exp)
        t_onset = t_rel_end + latency
        dur = min(0.42, 0.72 * (self.period - t_onset))
        if dur < 0.22:
            return
        extra_k: list[float] = []
        extra_v: list[float] = []
        if latency > 1e-6:
            extra_k.append(t_onset)
            extra_v.append(0.0)
        n_cough = 12
        for k in range(1, n_cough + 1):
            s = k / n_cough
            if k == n_cough:
                shape = 0.0
            elif s <= 0.35:
                shape = 0.5 * (1.0 - math.cos(math.pi * s / 0.35))
            else:
                shape = 0.5 * (1.0 + math.cos(math.pi * (s - 0.35) / 0.65))
            extra_k.append(t_onset + dur * s)
            extra_v.append(unit_cough * shape)
        self._active_end = extra_k[-1]
        if self.period > extra_k[-1] + 1e-12:
            extra_k.append(self.period)
            extra_v.append(0.0)
        self._knots = knots + tuple(extra_k)
        self._values = values + tuple(extra_v)
        self._unit_clock = -1.0

    @staticmethod
    def _effective_effort_resistance(lung: RespiratoryMechanics) -> float:
        """Intrinsic force-velocity and partial reflex load compensation for acute resistance."""
        acute_added = max(0.0, lung.resistance - lung.reference_resistance)
        upper_added = max(0.0, acute_added - lung.bronch_resistance)
        upper_comp = 30.0 * math.tanh(0.75 * upper_added / 30.0)
        total_comp = min(30.0, 0.45 * max(0.0, acute_added - 66.0))
        return lung.reference_resistance + max(upper_comp, total_comp)

    def _unit_volume(
        self,
        lung: RespiratoryMechanics,
        series_resistance: float,
        *,
        eff_vt: float = 0.0,
    ) -> float:
        """Peak volume from rest for a unit amplitude, breathing at the baseline pressure."""
        r_aw = self._effective_effort_resistance(lung)
        if lung.tube_k2_insp > 0.0 and eff_vt > 0.0 and self.ti > 1e-6:
            r_aw += (4.0 / 3.0) * lung.tube_k2_insp * eff_vt / self.ti
        e = 1.0 / lung.compliance
        tau = lung.viscoelastic_tau
        e2 = lung.viscoelastic_ratio * e
        rt = r_aw + series_resistance
        a11, a12 = -e / rt, -1.0 / rt
        a21, a22 = -e2 * e / rt, -e2 / rt - 1.0 / tau
        s = 0.5 * (a11 + a22)
        determinant = e / (rt * tau)
        w = math.sqrt(max(0.0, s * s - determinant))
        spw = s + w
        smw = s - w
        half_inv_w = 0.5 / w if w > 0.0 else 0.0
        ee = e * e
        rt_e2_tau = rt + e2 * tau
        e2_tau = e2 * tau
        exp_fn = math.exp

        def _cg(t_val: float) -> tuple[float, float]:
            wt = w * t_val
            if wt < 1e-4:
                decay = exp_fn(s * t_val)
                wt2 = wt * wt
                return decay * (1.0 + 0.5 * wt2), decay * t_val * (1.0 + wt2 / 6.0)
            fast = exp_fn(spw * t_val)
            slow = exp_fn(smw * t_val)
            return 0.5 * (fast + slow), (fast - slow) * half_inv_w

        knots = self._knots
        values = self._values
        v = 0.0
        p2 = 0.0
        start = 0.0
        cg_cache: dict[float, tuple[float, float]] = {}
        for idx, end in enumerate(knots):
            duration = end - start
            if end != math.inf and duration > 1e-12:
                d0 = values[idx]
                d1 = (values[idx + 1] - d0) / duration
            else:
                d0, d1 = self._unit_drive(start)
            slope = d1 / e
            pv = d0 / e - rt_e2_tau * d1 / ee
            pp = e2_tau * d1 / e
            y1 = v - pv
            y2 = p2 - pp
            z1 = a11 * y1 + a12 * y2
            z2 = a21 * y1 + a22 * y2
            az1 = a11 * z1 + a12 * z2
            gy1 = z1 - s * y1
            gy2 = z2 - s * y2
            gz1 = az1 - s * z1
            flow0 = z1 + slope
            cg = cg_cache.get(duration)
            if cg is None:
                c, g = _cg(duration)
                cg_cache[duration] = (c, g)
            else:
                c, g = cg
            flow_end = c * z1 + g * gz1 + slope
            if flow0 > 0.0 >= flow_end:
                def _seg_flow(
                    t_val: float,
                    z1_cur: float = z1,
                    gz1_cur: float = gz1,
                    slope_cur: float = slope,
                ) -> float:
                    c_t, g_t = _cg(t_val)
                    return c_t * z1_cur + g_t * gz1_cur + slope_cur

                t_peak = find_root(_seg_flow, 0.0, duration, flow0, flow_end)
                c_p, g_p = _cg(t_peak)
                return c_p * y1 + g_p * gy1 + pv + slope * t_peak
            v = c * y1 + g * gy1 + pv + slope * duration
            p2 = c * y2 + g * gy2 + pp
            start = end
        return v


def find_root(f, a: float, b: float, fa: float | None = None, fb: float | None = None) -> float:
    """Return t in [a, b] where f changes sign (Illinois false position)."""
    fa = f(a) if fa is None else fa
    fb = f(b) if fb is None else fb
    if fa == 0.0:
        return a
    side = 0
    for _ in range(100):
        if fb == fa:
            break
        c = (a * fb - b * fa) / (fb - fa)
        fc = f(c)
        if fc * fb > 0.0:
            b, fb = c, fc
            if side == -1:
                fa *= 0.5
            side = -1
        elif fc * fa > 0.0:
            a, fa = c, fc
            if side == 1:
                fb *= 0.5
            side = 1
        else:
            return c
        if abs(b - a) < 1e-13:
            break
    return b
