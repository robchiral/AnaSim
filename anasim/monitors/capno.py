"""Sidestream capnography at the Y-piece."""

import math
from collections import deque
from collections.abc import Sequence

from anasim.core.utils import clamp_finite


class Capnograph:
    """CO2 at the Y-piece after dead-space washout and analyzer lag.

    Exhalation displaces inspired gas, then alveolar gas with a phase III slope.
    Unequal airway paths spread phase II around the Fowler dead space.
    Inspiration draws fresh gas past the sampling port.
    """

    # Fitted to Dräger Primus VitalDB recordings (5-fold CV choice: 15 mmHg/L)
    # with obstructive steepening informed by time-based capnographic slope (mmHg/s)
    # in acute asthma (Yaron 1996).
    ANALYZER_TAU = 0.12  # s, each of two first-order stages
    PHASE_II_VOLUME = 0.10  # L, spread of path dead spaces
    PHASE_II_CLEFT_VOLUME = 0.005  # L, cylindrical airway-front re-entry spread after a sub-dead-space cleft
    PHASE_III_SLOPE = 15.0  # mmHg/L at normal alveolar PCO2
    PHASE_III_TIME_DEFICIT = 0.55  # mmHg; early-to-late alveolar CO2 excretion rise (DuBois 1952)
    PHASE_III_TIME_OBS_DEFICIT = 5.5  # mmHg; added slow-compartment rise during expiratory obstruction
    PHASE_III_TIME_TAU = 0.80  # s; normal alveolar progression time constant
    PHASE_III_TIME_OBS_TAU = 1.35  # s; slow-compartment progression time constant during obstruction
    PHASE_III_REF_ETCO2 = 38.0  # mmHg; slope scales proportionally below normal PCO2
    MIN_FLOW_L_S = 0.002  # L/s (0.12 L/min); analyzer no-flow floor
    PASSIVE_CREEP_L_S = 0.015  # L/s (0.9 L/min); post-expiratory apneic drift
    # Calibrated Y-piece washout volume and conducting-airway oscillatory mixing
    # parameters for CPR flow reversals (Deakin 2007; Grieco 2019a; Lesimple 2022).
    PORT_WASH_VOL = 0.007  # L; turbulent CPR port washout volume
    PORT_WASH_LAMINAR_VOL = 0.0025  # L; laminar sub-dead-space Y-piece tee washout volume
    STREAM_MIX_VOL = 0.45  # L
    STREAM_FRESH_FRAC = 0.25

    @staticmethod
    def _validate_dead_space(dead_space_l: float) -> float:
        if isinstance(dead_space_l, bool):
            raise ValueError("Capnograph dead_space_l must be finite and greater than zero")
        try:
            val = float(dead_space_l)
        except (TypeError, ValueError) as exc:
            raise ValueError("Capnograph dead_space_l must be finite and greater than zero") from exc
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError("Capnograph dead_space_l must be finite and greater than zero")
        return val

    def __init__(self, dead_space_l: float):
        self.dead_space = self._validate_dead_space(dead_space_l)
        self._col_len = max(1e-3, self.dead_space - 0.5 * self.PHASE_II_VOLUME)
        self._last_dt = -1.0
        self._last_z = 0.0
        self._last_decay = 1.0
        self._last_noflow_dt = -1.0
        self._last_noflow_decay = 1.0
        self._column: deque[list[float]] = deque()
        self.reset()

    @property
    def inhaled_l(self) -> float:
        """Cumulative inspired gas volume (L) during the current inspiration."""
        return self._inhaled

    @property
    def exhaled_l(self) -> float:
        """Cumulative exhaled gas volume (L) during the current expiration."""
        return self._exhaled_alveolar

    def set_dead_space(self, dead_space_l: float) -> None:
        """Update conducting dead space (L) while maintaining the airway column length."""
        new_ds = self._validate_dead_space(dead_space_l)
        new_len = max(1e-3, new_ds - 0.5 * self.PHASE_II_VOLUME)
        if new_ds == self.dead_space and new_len == self._col_len:
            return
        old_len = self._col_len
        self.dead_space = new_ds
        self._col_len = new_len
        if not self._column:
            self._column = deque([[new_len, 0.0]])
            return
        if new_len > old_len:
            self._column[-1][0] += new_len - old_len
        else:
            rem = old_len - new_len
            while rem > 0.0 and self._column:
                if self._column[-1][0] <= rem + 1e-12:
                    rem -= self._column.pop()[0]
                else:
                    self._column[-1][0] -= rem
                    rem = 0.0
            if not self._column:
                self._column = deque([[new_len, 0.0]])

    def reset(self) -> None:
        """Discard the airway gas and analyzer history when exhaled gas is unavailable."""
        # (volume L, PCO2 mmHg) slugs from the Y-piece inward; the column is
        # shorter than the dead space by half the phase II spread.
        self._column = deque([[self._col_len, 0.0]])
        self._window: deque[list[float]] = deque()  # Recently exhaled gas, Y-piece end first
        self._window_volume = self._window_co2 = 0.0  # L and L x mmHg
        self._exhaled_alveolar = 0.0
        self._exhale_t = 0.0
        self._cleft_reentry_rem = 0.0
        self._breath_volume = 0.0  # Inspired volume of the current breath, L.
        self._inhaled = 0.0
        self._inhale_dur_s = 0.0
        self._port_co2 = 0.0
        self._reentry_co2 = 0.0
        self.breath_index = 0
        self._no_flow_s = 0.0
        self._stages = [0.0, 0.0]
        self.co2 = 0.0
        self.exhaling = False

    def _is_fresh_breath(self, cpr_oscillating: bool) -> bool:
        """True once inspired volume has cleanly flushed dead space beyond CPR recoil."""
        if self._inhaled <= self.dead_space:
            return False
        if not cpr_oscillating:
            return True
        return self._inhaled > 1.35 * self.dead_space or self._inhale_dur_s + 1e-9 >= 0.45

    def step(
        self,
        dt: float,
        volume_change: float,
        end_tidal: float,
        obstruction: float = 0.0,
        *,
        cpr_oscillating: bool = False,
    ) -> float:
        """Advance by dt with net lung volume change volume_change (L); return displayed PCO2.

        end_tidal is the PCO2 reached by the current breath. Obstruction (0-1)
        steepens phase III; previous breath sizes do not change its endpoint.
        When cpr_oscillating is True, rapid bidirectional CPR flow reversals
        apply Y-piece port mixing and conducting-airway oscillatory dispersion.
        """
        if not (0.0 < dt < math.inf) or not (-math.inf < volume_change < math.inf):
            return self.co2
        end_tidal = clamp_finite(end_tidal, 0.0, 1000.0, 0.0)
        obstruction = clamp_finite(obstruction, 0.0, 1.0, 0.0)
        exhaled = -volume_change
        passive_creep = (
            0.0 < exhaled <= self.PASSIVE_CREEP_L_S * dt
            and self._inhaled <= self.dead_space
            and self._exhaled_alveolar >= self._breath_volume
        )
        flow_floor = self.PASSIVE_CREEP_L_S * dt if passive_creep else self.MIN_FLOW_L_S * dt
        active_flow = abs(exhaled) > flow_floor and abs(exhaled) > 1e-15
        self.exhaling = active_flow and exhaled > 0.0
        prev_no_flow_s = self._no_flow_s
        if active_flow:
            self._no_flow_s = 0.0
        else:
            self._no_flow_s += dt
        if self.exhaling:
            if self._is_fresh_breath(cpr_oscillating):
                # Fresh gas reached the alveoli, so this is a new exhalation.
                self._breath_volume = self._inhaled
                self._exhaled_alveolar = 0.0
                self._exhale_t = 0.0
                self._cleft_reentry_rem = 0.0
                self.breath_index += 1
                self._inhaled = 0.0
                self._inhale_dur_s = 0.0
            elif cpr_oscillating:
                # A brief compression reversal pushes the fresh-gas front back
                # without erasing prior inspiratory progress in the same breath.
                self._inhaled = max(0.0, self._inhaled - exhaled)
                if self._inhaled <= 1e-9:
                    self._inhale_dur_s = 0.0
            else:
                # A brief sub-dead-space cleft interrupts this expiration. Its
                # returning gas crosses a narrow front only until the cleft volume clears.
                if (
                    0.0 < self._inhaled <= 0.75 * self.dead_space
                    and self._inhale_dur_s <= 0.65 + 1e-9
                    and self._exhaled_alveolar > self.dead_space
                    and prev_no_flow_s <= 1.5 + 1e-9
                ):
                    self._cleft_reentry_rem = self._inhaled + self.PHASE_II_CLEFT_VOLUME
                self._exhaled_alveolar = max(0.0, self._exhaled_alveolar - self._inhaled)
                self._inhaled = 0.0
                self._inhale_dur_s = 0.0
            slope_scale = min(1.0, max(0.0, end_tidal) / self.PHASE_III_REF_ETCO2)
            slope = self.PHASE_III_SLOPE * slope_scale * (1.0 + 3.5 * obstruction)
            # Allow for transit through dead space, using this inspiration's
            # volume, plus ongoing alveolar CO2 excretion over exhalation time.
            leaving = self._exhaled_alveolar + 0.5 * exhaled
            remaining = max(0.0, self._breath_volume - leaving - self.dead_space)
            t_mid = self._exhale_t + 0.5 * dt
            time_drop = slope_scale * (
                self.PHASE_III_TIME_DEFICIT * math.exp(-t_mid / self.PHASE_III_TIME_TAU)
                + (
                    self.PHASE_III_TIME_OBS_DEFICIT
                    * obstruction
                    * math.exp(-t_mid / self.PHASE_III_TIME_OBS_TAU)
                    if obstruction > 0.0
                    else 0.0
                )
            )
            pco2 = max(0.0, end_tidal - slope * remaining - time_drop)
            self._exhaled_alveolar += exhaled
            self._exhale_t = min(60.0, self._exhale_t + dt)
            col = self._column
            win = self._window
            self._push(col, exhaled, pco2, right=True)
            rem = exhaled
            while rem > 1e-12 and col:
                slug = col[0]
                part = rem if rem < slug[0] else slug[0]
                slug_co2 = slug[1]
                self._push(win, part, slug_co2, right=True)
                self._window_volume += part
                self._window_co2 += part * slug_co2
                slug[0] -= part
                rem -= part
                if slug[0] <= 1e-12:
                    col.popleft()
            cleft_active = self._cleft_reentry_rem > 0.0 and not cpr_oscillating
            if cleft_active:
                self._cleft_reentry_rem = max(0.0, self._cleft_reentry_rem - exhaled)
            eff_phase_ii_vol = (
                self.PHASE_II_CLEFT_VOLUME if cleft_active else self.PHASE_II_VOLUME
            ) * (1.0 + 1.4 * obstruction)
            excess = self._window_volume - eff_phase_ii_vol
            if excess > 0.0:
                while excess > 1e-12 and win:
                    slug = win[0]
                    part = excess if excess < slug[0] else slug[0]
                    self._window_volume -= part
                    self._window_co2 -= part * slug[1]
                    slug[0] -= part
                    excess -= part
                    if slug[0] <= 1e-12:
                        win.popleft()
            sample = self._window_co2 / self._window_volume if self._window_volume > 0.0 else 0.0
            self._port_co2 = sample
            if sample > self._reentry_co2:
                self._reentry_co2 = sample
        elif active_flow:
            inhaled = -exhaled
            was_fresh = self._is_fresh_breath(cpr_oscillating)
            self._inhaled += inhaled
            self._inhale_dur_s += dt
            if cpr_oscillating:
                self._exhaled_alveolar = max(0.0, self._exhaled_alveolar - inhaled)
            col = self._column
            if self._is_fresh_breath(cpr_oscillating):
                # Sustained inspiration past dead space flushes the column cleanly.
                if cpr_oscillating and not was_fresh:
                    col.clear()
                    col.append([self._col_len, 0.0])
                elif not (len(col) == 1 and col[0][1] == 0.0):
                    self._shift_column_inward(col, inhaled, 0.0)
                if self._window:
                    self._window.clear()
                self._window_volume = self._window_co2 = 0.0
                self._port_co2 = 0.0
                self._reentry_co2 = 0.0
                sample = 0.0
            else:
                # Sub-dead-space inward flow (curare cleft, pre-trigger draw, or CPR recoil):
                # fresh circuit gas washes the Y-piece port exponentially over PORT_WASH_VOL (CPR) or PORT_WASH_LAMINAR_VOL.
                wash_vol = self.PORT_WASH_VOL if cpr_oscillating else self.PORT_WASH_LAMINAR_VOL
                xw = inhaled / wash_vol
                avg_wash = -math.expm1(-xw) / xw if xw > 1e-6 else 1.0 - 0.5 * xw
                sample = self._port_co2 * avg_wash
                self._port_co2 *= math.exp(-xw)
                if cpr_oscillating:
                    xm = inhaled / self.STREAM_MIX_VOL
                    avg_mix = -math.expm1(-xm) / xm if xm > 1e-6 else 1.0 - 0.5 * xm
                    c_enter = (1.0 - self.STREAM_FRESH_FRAC) * self._reentry_co2 * avg_mix
                    self._reentry_co2 *= math.exp(-xm)
                else:
                    c_enter = 0.0
                    self._reentry_co2 = 0.0
                if not (len(col) == 1 and col[0][1] == 0.0 and c_enter == 0.0):
                    self._shift_column_inward(col, inhaled, c_enter)
                if self._window:
                    self._window.clear()
                self._window_volume = self._window_co2 = 0.0
        else:
            if self._no_flow_s > 1.5:
                self._cleft_reentry_rem = 0.0
                if dt != self._last_noflow_dt:
                    self._last_noflow_dt = dt
                    self._last_noflow_decay = math.exp(-dt / 1.8)
                self._decay_window(self._last_noflow_decay)
                self._port_co2 *= self._last_noflow_decay
                self._reentry_co2 *= self._last_noflow_decay
                sample = self._window_co2 / self._window_volume if self._window_volume > 0.0 else 0.0
            else:
                sample = self._window_co2 / self._window_volume if self._window_volume > 0.0 else self._stages[0]
        # Exact coupled response of two identical first-order stages to a
        # constant sample, using both stages' values at the interval start.
        if dt != self._last_dt:
            self._last_dt = dt
            self._last_z = dt / self.ANALYZER_TAU
            self._last_decay = math.exp(-self._last_z)
        z = self._last_z
        decay = self._last_decay
        first, second = self._stages
        self._stages[0] = sample + (first - sample) * decay
        self._stages[1] = sample + (second - sample + z * (first - sample)) * decay
        if self._no_flow_s > 1.5 and self._stages[1] < 0.25 and sample < 0.25:
            self._decay_window(0.0)
            self._port_co2 = 0.0
            self._reentry_co2 = 0.0
            self._stages[0] = self._stages[1] = 0.0
        self.co2 = self._stages[1]
        return self.co2

    def _decay_window(self, factor: float) -> None:
        self._window_co2 = 0.0
        for slug in self._window:
            slug[1] *= factor
            self._window_co2 += slug[0] * slug[1]

    @classmethod
    def _shift_column_inward(cls, column: deque, inhaled: float, pco2: float) -> None:
        rem = inhaled
        moved = 0.0
        while rem > 1e-12 and column:
            slug = column[-1]
            part = rem if rem < slug[0] else slug[0]
            moved += part
            slug[0] -= part
            rem -= part
            if slug[0] <= 1e-12:
                column.pop()
        cls._push(column, moved, pco2, right=False)

    @staticmethod
    def _push(column: deque, volume: float, pco2: float, right: bool) -> None:
        end = column[-1] if right and column else column[0] if column else None
        if end is not None and abs(end[1] - pco2) < 0.05:
            end[0] += volume
        elif right:
            column.append([volume, pco2])
        else:
            column.appendleft([volume, pco2])


class EtCO2Readout:
    """End-tidal CO2 numeric from the peak of each completed exhalation.

    The value holds between breaths and blanks once no breath has completed
    for the timeout, or when the sampling line is disconnected.
    """

    # Require inspired volume > 1.35 * dead space before treating an exhalation
    # as a full alveolar plateau breath that immediately overrides a recent full peak.
    FULL_BREATH_DEAD_SPACE_MULT: float = 1.35

    def __init__(self, timeout_s: float = 15.0, peak_window_s: float = 11.0):
        if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s <= 0.0:
            raise ValueError("EtCO2Readout timeout_s must be finite and greater than zero")
        if isinstance(peak_window_s, bool) or not math.isfinite(peak_window_s) or peak_window_s <= 0.0:
            raise ValueError("EtCO2Readout peak_window_s must be finite and greater than zero")
        self.timeout_s = float(timeout_s)
        self.peak_window_s = float(peak_window_s)
        self.value = 0.0  # mmHg
        self.et_gases: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._peak = 0.0
        self._peak_gases: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._exhale_gases: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._saw_exhale_gases = False
        self._age_s = 0.0
        self._gas_age_s = 0.0
        self._clock = 0.0
        self._last_interval_s = 0.0
        self._effective_timeout_s = timeout_s
        self._recent_peaks: deque[tuple[float, float, tuple[float, float, float, float]]] = deque()
        self._exhaling = True
        self._has_sample = False
        self._has_gas_sample = False
        self._ever_sampled = False
        self._latched = False
        self._had_exhalation_peak = False
        self._last_breath_index = 0
        self._latched_breath_index: int | None = None
        self._last_full_breath_clock: float | None = None
        self._consecutive_low_peaks = 0
        self._breath_was_full = False
        self._had_shallow_insp = False
        self._insp_max_l = 0.0
        self._exh_max_l = 0.0
        self._has_exh_vol = False
        self._inhale_dur_s = 0.0
        self._exhale_dur_s = 0.0
        self._breath_peaks: deque[float] = deque(maxlen=16)

    @property
    def valid(self) -> bool:
        return self._has_sample and self._age_s <= self._effective_timeout_s

    def consecutive_breaths_above(self, threshold_mmhg: float) -> int:
        """Return consecutive trailing measured exhalations exceeding threshold_mmhg."""
        if not self.valid or not math.isfinite(threshold_mmhg):
            return 0
        count = 0
        for peak in reversed(self._breath_peaks):
            if peak > threshold_mmhg:
                count += 1
            else:
                break
        return count

    @property
    def gas_valid(self) -> bool:
        """Whether end-tidal O2/volatile/N2O/MAC readings have a fresh completed breath."""
        return self._has_gas_sample and self._gas_age_s <= self._effective_timeout_s

    @property
    def awaiting_first_breath(self) -> bool:
        return not self._ever_sampled and not self._has_sample and self._age_s < self._effective_timeout_s

    def seed(self, value: float, *, et_gases: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)) -> None:
        val = clamp_finite(value, 0.0, 200.0, 0.0)
        self.value = val
        self._age_s = 0.0
        self._gas_age_s = 0.0
        self._clock = 0.0
        self._last_interval_s = 0.0
        self._effective_timeout_s = self.timeout_s
        self._peak = 0.0
        self._has_sample = val > 0.0
        self._has_gas_sample = self._has_sample
        self._ever_sampled = self._has_sample
        self._latched = False
        self._had_exhalation_peak = False
        self._latched_breath_index = None
        self._last_full_breath_clock = 0.0 if self._has_sample else None
        self._consecutive_low_peaks = 0
        self._breath_was_full = False
        self._had_shallow_insp = False
        self._insp_max_l = 0.0
        self._exh_max_l = 0.0
        self._has_exh_vol = False
        self._inhale_dur_s = 0.0
        self._exhale_dur_s = 0.0
        self.et_gases = et_gases if self._has_sample else (0.0, 0.0, 0.0, 0.0)
        self._peak_gases = self.et_gases
        self._exhale_gases = self.et_gases
        self._saw_exhale_gases = False
        self._recent_peaks.clear()
        self._breath_peaks.clear()
        if self._has_sample:
            self._recent_peaks.append((0.0, val, self.et_gases))

    def reset(self) -> None:
        """Clear latched EtCO2, gas samples, and breath history."""
        self.seed(0.0)
        self._exhaling = True
        self._last_breath_index = 0

    def interrupt(self, dt: float, disconnected: bool, *, idle_airway: bool = False) -> None:
        """Advance without exhaled gas at the sampling port."""
        if not math.isfinite(dt) or dt < 0.0:
            return
        self._clock += dt
        self._peak = 0.0
        self._exhaling = False
        self._latched = False
        self._had_exhalation_peak = self._has_sample
        self._saw_exhale_gases = False
        self._breath_was_full = False
        self._had_shallow_insp = False
        self._insp_max_l = 0.0
        self._exh_max_l = 0.0
        self._has_exh_vol = False
        self._inhale_dur_s = 0.0
        self._exhale_dur_s = 0.0
        if disconnected:
            self._has_sample = False
            self._has_gas_sample = False
            if idle_airway:
                self._age_s = 0.0
                self._gas_age_s = 0.0
                self._ever_sampled = False
            else:
                self._age_s += dt
                self._gas_age_s += dt
        else:
            self._age_s += dt
            self._gas_age_s += dt
        if disconnected or (idle_airway and not self._has_sample):
            self._recent_peaks.clear()
            self._breath_peaks.clear()
            self._last_interval_s = 0.0
            self._effective_timeout_s = self.timeout_s
            self._latched_breath_index = None
            self._last_full_breath_clock = None
        self._expire()

    def _latch_gas_only(self, *, clear_peaks: bool = True) -> None:
        """Refresh end-tidal O2/agent readings on a full breath with < 1 mmHg CO2 (e.g. arrest)."""
        if not self._saw_exhale_gases:
            return
        if clear_peaks:
            self._breath_peaks.clear()
        self.et_gases = self._exhale_gases
        self._gas_age_s = 0.0
        self._has_gas_sample = True
        self._saw_exhale_gases = False

    def _clear_decaying_zero_breath(self) -> None:
        """Clear latched CO2 on a zero-CO2 breath when decaying esophageal waveforms are accepted."""
        self._recent_peaks.clear()
        self._last_full_breath_clock = None
        self._consecutive_low_peaks = 0
        self.value = 0.0
        self._has_sample = False
        self._latch_gas_only()

    def _latch_peak(
        self,
        breath_index: int | None = None,
        *,
        shallow: bool = False,
        accept_decaying: bool = False,
    ) -> None:
        same_breath = (
            not shallow
            and breath_index is not None
            and breath_index == self._latched_breath_index
            and bool(self._recent_peaks)
        )
        if same_breath:
            if self._peak <= self._recent_peaks[-1][1]:
                return
            self._recent_peaks[-1] = (self._clock, self._peak, self._peak_gases)
        else:
            if self._has_sample and self._age_s > 0.5:
                self._last_interval_s = min(25.0, self._age_s)
            self._recent_peaks.append((self._clock, self._peak, self._peak_gases))
            self._latched_breath_index = breath_index
        while len(self._recent_peaks) > 1 and self._clock - self._recent_peaks[0][0] > self.peak_window_s:
            self._recent_peaks.popleft()
        best = max(self._recent_peaks, key=lambda entry: entry[1])
        if not shallow:
            self._last_full_breath_clock = self._clock
        has_recent_full = (
            self._last_full_breath_clock is not None
            and (self._clock - self._last_full_breath_clock) <= self.peak_window_s
        )
        # Track the newest valid breath immediately on full-VT breaths (> 1.35 * dead space)
        # so abrupt CO2 drops (e.g., cardioplegia arrest, PE) are not masked for
        # peak_window_s.
        # Filter shallow interposed breaths (<70% of the rolling peak) while full breaths
        # continue within peak_window_s, accepting sustained shallow breaths once no
        # recent full breath is present.
        is_low_vs_best = self._peak < 0.70 * best[1] and (not self._has_sample or self._peak < 0.70 * self.value)
        accepted = True
        if not shallow or accept_decaying or not is_low_vs_best:
            self._consecutive_low_peaks = 0
            best = self._recent_peaks[-1]
        else:
            self._consecutive_low_peaks += 1
            if not has_recent_full and self._consecutive_low_peaks >= 2:
                self._consecutive_low_peaks = 0
                best = self._recent_peaks[-1]
            else:
                accepted = False
                if self._has_sample and self.value < best[1]:
                    best = (self._clock, self.value, self.et_gases)
        if same_breath:
            if self._breath_peaks:
                self._breath_peaks[-1] = float(self._peak)
            else:
                self._breath_peaks.append(float(self._peak))
        elif accepted:
            self._breath_peaks.append(float(self._peak))
        self.value = best[1]
        self.et_gases = best[2]
        if not same_breath:
            self._age_s = 0.0
            self._gas_age_s = 0.0
        self._has_sample = True
        self._has_gas_sample = True
        self._saw_exhale_gases = False
        self._ever_sampled = True
        self._had_exhalation_peak = True

    def update(
        self,
        dt: float,
        exhaling: bool,
        co2: float,
        *,
        inhaled_l: float = 0.0,
        exhaled_l: float | None = None,
        dead_space_l: float = 0.0,
        breath_index: int | None = None,
        et_gases: tuple[float, float, float, float] | None = None,
        expected_period_s: float | None = None,
        cpr_oscillating: bool = False,
        accept_decaying: bool = False,
    ) -> None:
        """Advance with one capnograph sample, latching completed and shallow breaths."""
        if not (0.0 < dt < math.inf):
            return
        co2 = clamp_finite(co2, 0.0, 1000.0, 0.0)
        inhaled_l = clamp_finite(inhaled_l, 0.0, 1000.0, 0.0)
        exhaled_val: float | None = (
            None if exhaled_l is None else clamp_finite(exhaled_l, 0.0, 1000.0, 0.0)
        )
        dead_space_l = clamp_finite(dead_space_l, 0.0, 1000.0, 0.0)
        self._clock += dt
        self._age_s += dt
        self._gas_age_s += dt
        if expected_period_s is not None and 0.0 < expected_period_s < math.inf:
            period_hint = 30.0 if expected_period_s > 30.0 else expected_period_s
        else:
            period_hint = self._last_interval_s
        if period_hint > 0.0:
            eff_t = 1.25 * period_hint
            if eff_t > 32.0:
                eff_t = 32.0
            self._effective_timeout_s = eff_t if eff_t > self.timeout_s else self.timeout_s
        else:
            self._effective_timeout_s = self.timeout_s
        # While actively exhaling rising/plateau alveolar CO2 during slow breaths
        # (e.g., RR 2-5/min), hold expiration age just below timeout until exhalation ends.
        if (
            exhaling
            and co2 > 1.0
            and co2 >= self._peak - 0.5
            and self._has_sample
            and (expected_period_s is None or expected_period_s <= 32.0)
        ):
            cap_age = max(0.0, self._effective_timeout_s - 1e-6)
            if self._age_s > cap_age:
                self._age_s = cap_age
            if self._has_gas_sample and self._gas_age_s > cap_age:
                self._gas_age_s = cap_age
        full_dead_space = self.FULL_BREATH_DEAD_SPACE_MULT * dead_space_l
        if breath_index is not None and breath_index != self._last_breath_index:
            cpr_sustained = not cpr_oscillating or self._exhale_dur_s + 1e-9 >= 0.45
            if self._peak > 1.0 and not self._latched:
                if cpr_sustained:
                    exh_shallow = (
                        not cpr_oscillating
                        and dead_space_l > 0.0
                        and self._has_exh_vol
                        and self._exh_max_l <= full_dead_space
                    )
                    self._latch_peak(
                        self._last_breath_index,
                        shallow=(self._had_shallow_insp and not self._breath_was_full) or exh_shallow,
                        accept_decaying=accept_decaying,
                    )
            elif accept_decaying and not self._latched and not self._had_exhalation_peak:
                self._clear_decaying_zero_breath()
            elif not self._latched and not self._had_exhalation_peak:
                # Chest-compression oscillations briefly reverse dead-space flow between
                # breaths (~0.25-0.30 s half-cycle, Leturiondo 2018); only sustained
                # zero-CO2 exhalations clear trailing breath history.
                self._latch_gas_only(clear_peaks=cpr_sustained)
            self._last_breath_index = breath_index
            self._peak = 0.0
            self._latched = False
            self._had_exhalation_peak = False
            was_full = (
                cpr_oscillating
                or dead_space_l <= 0.0
                or self._insp_max_l <= 0.0
                or self._insp_max_l > full_dead_space
            )
            self._breath_was_full = was_full
            self._had_shallow_insp = not was_full
            self._insp_max_l = 0.0
            self._exh_max_l = 0.0
            self._has_exh_vol = False
            self._inhale_dur_s = 0.0
            self._exhale_dur_s = 0.0
        if exhaling and not self._exhaling and not cpr_oscillating:
            if self._insp_max_l > 0.0:
                if dead_space_l <= 0.0 or self._insp_max_l > full_dead_space:
                    self._breath_was_full = True
                    self._had_shallow_insp = False
                else:
                    self._breath_was_full = False
                    self._had_shallow_insp = True
                    if self._latched:
                        self._peak = 0.0
                        self._latched = False
                        self._saw_exhale_gases = False
                self._insp_max_l = 0.0
        if exhaling:
            self._exhale_dur_s += dt
            if exhaled_val is not None:
                self._has_exh_vol = True
                if exhaled_val > self._exh_max_l:
                    self._exh_max_l = exhaled_val
            if inhaled_l <= 1e-9:
                self._inhale_dur_s = 0.0
        elif inhaled_l > 0.0:
            self._inhale_dur_s += dt
        else:
            self._inhale_dur_s = 0.0
        exhalation_ended = self._exhaling and not exhaling
        new_inspiration = (
            not exhaling
            and dead_space_l > 0.0
            and (
                (inhaled_l > 1.35 * dead_space_l or (inhaled_l > dead_space_l and self._inhale_dur_s + 1e-9 >= 0.45))
                if cpr_oscillating
                else inhaled_l > dead_space_l
            )
        )
        insp_started = exhalation_ended and inhaled_l > 0.0
        end_pause = exhalation_ended and inhaled_l <= 0.0
        breath_is_full = self._breath_was_full or dead_space_l <= 0.0
        # During CPR, chest-compression rebounds interrupt exhalation on ~0.25-0.30 s
        # half-cycles (Leturiondo 2018); wait for full alveolar plateau development
        # (>= 1.2 s cumulative exhalation) before latching on an expiratory pause.
        eff_end_pause = end_pause and (
            not cpr_oscillating or (breath_is_full and self._exhale_dur_s + 1e-9 >= 1.2)
        )
        # Shallow breaths that move less than dead_space_l past the port (e.g. partial
        # mask leak or shallow ETT breaths) still cycle a measurable capnogram (> 3 mmHg);
        # classify from the breath's own inspired volume rather than the next breath's first sample.
        shallow_cycle = (
            not cpr_oscillating
            and not breath_is_full
            and (
                (insp_started and dead_space_l > 0.0 and inhaled_l <= dead_space_l)
                or (end_pause and self._had_shallow_insp)
            )
            and self._peak > 3.0
        )
        full_transition = (
            not cpr_oscillating
            and breath_is_full
            and insp_started
            and dead_space_l > 0.0
            and inhaled_l <= dead_space_l
        )
        if exhaling and not cpr_oscillating:
            self._had_exhalation_peak = False
        if exhaling and et_gases is not None:
            self._exhale_gases = et_gases
            self._saw_exhale_gases = True
        if (
            exhaling
            or (cpr_oscillating and self._exhale_dur_s > 0.0 and not new_inspiration)
        ) and co2 > self._peak:
            self._peak = co2
            if et_gases is not None:
                self._peak_gases = et_gases
                if self._has_sample and co2 > 1.0 and co2 >= self.value - 1.0:
                    self.et_gases = et_gases
            self._latched = False
        if (eff_end_pause or new_inspiration or full_transition or shallow_cycle) and not self._latched:
            cpr_sustained = not cpr_oscillating or self._exhale_dur_s + 1e-9 >= 0.45
            if self._peak > 1.0 and cpr_sustained and (not cpr_oscillating or breath_is_full or eff_end_pause or new_inspiration):
                if not cpr_oscillating or breath_is_full or new_inspiration or not (dead_space_l > 0.0 and eff_end_pause and not self._breath_was_full):
                    exh_shallow = (
                        not cpr_oscillating
                        and dead_space_l > 0.0
                        and self._has_exh_vol
                        and self._exh_max_l <= full_dead_space
                    )
                    self._latch_peak(
                        breath_index,
                        shallow=shallow_cycle or (not cpr_oscillating and not breath_is_full) or exh_shallow,
                        accept_decaying=accept_decaying,
                    )
                    self._latched = True
            elif accept_decaying and not self._had_exhalation_peak and (eff_end_pause or new_inspiration or full_transition):
                self._clear_decaying_zero_breath()
                self._latched = True
            elif new_inspiration or full_transition:
                self._latch_gas_only(
                    clear_peaks=(not cpr_oscillating or (cpr_sustained and not self._had_exhalation_peak)),
                )
                self._latched = True
        if new_inspiration or full_transition or shallow_cycle or (eff_end_pause and dead_space_l <= 0.0):
            self._peak = 0.0
            self._latched = False
            self._exhale_dur_s = 0.0
            self._exh_max_l = 0.0
            self._has_exh_vol = False
            if shallow_cycle:
                self._had_shallow_insp = False
        if not exhaling:
            if new_inspiration:
                if cpr_oscillating or dead_space_l <= 0.0 or inhaled_l > full_dead_space:
                    self._breath_was_full = True
                    self._had_shallow_insp = False
                else:
                    self._breath_was_full = False
                    self._had_shallow_insp = True
                self._insp_max_l = max(self._insp_max_l, inhaled_l)
            elif not cpr_oscillating and inhaled_l > 0.0:
                if inhaled_l > self._insp_max_l:
                    self._insp_max_l = inhaled_l
        self._exhaling = exhaling
        self._expire()

    def _expire(self) -> None:
        eff_timeout = self._effective_timeout_s
        if not (self._has_sample and self._age_s <= eff_timeout):
            self.value = 0.0
            if self._recent_peaks:
                self._recent_peaks.clear()
            if self._breath_peaks:
                self._breath_peaks.clear()
            self._last_full_breath_clock = None
            self._consecutive_low_peaks = 0
            self._breath_was_full = False
            self._had_shallow_insp = False
            self._exh_max_l = 0.0
            self._has_exh_vol = False
        if not (self._has_gas_sample and self._gas_age_s <= eff_timeout):
            self.et_gases = (0.0, 0.0, 0.0, 0.0)


def step_capno_batch(
    capno: Capnograph,
    readout: EtCO2Readout,
    samples: Sequence[tuple[float, float] | tuple[float, float, float, float, float]],
    *,
    dt: float,
    substeps: int,
    port_share: float,
    end_tidal: float,
    obstruction: float = 0.0,
    et_gases: tuple[float, float, float, float] | None = None,
    expected_period_s: float | None = None,
    cpr_oscillating: bool = False,
    accept_decaying: bool = False,
    coalesce: bool = True,
    emit_waves: bool = True,
) -> list[float]:
    """Fused Capnograph + EtCO2Readout batch advance across ventilator sub-samples."""
    _inf = math.inf
    _exp = math.exp
    _expm1 = math.expm1
    end_tidal_val = clamp_finite(end_tidal, 0.0, 1000.0, 0.0)
    obstruction_val = clamp_finite(obstruction, 0.0, 1.0, 0.0)
    slope_scale = min(1.0, end_tidal_val / capno.PHASE_III_REF_ETCO2)
    slope = capno.PHASE_III_SLOPE * slope_scale * (1.0 + 3.5 * obstruction_val)
    time_def_base = capno.PHASE_III_TIME_DEFICIT * slope_scale
    time_def_obs = capno.PHASE_III_TIME_OBS_DEFICIT * obstruction_val * slope_scale
    inv_time_tau = 1.0 / capno.PHASE_III_TIME_TAU
    inv_time_obs_tau = 1.0 / capno.PHASE_III_TIME_OBS_TAU
    dead_space = capno.dead_space
    phase_ii_vol = capno.PHASE_II_VOLUME * (1.0 + 1.4 * obstruction_val)
    phase_ii_cleft_vol = capno.PHASE_II_CLEFT_VOLUME * (1.0 + 1.4 * obstruction_val)
    min_flow_rate = capno.MIN_FLOW_L_S
    passive_creep_rate = capno.PASSIVE_CREEP_L_S
    analyzer_tau = capno.ANALYZER_TAU
    port_wash_vol = capno.PORT_WASH_VOL if cpr_oscillating else capno.PORT_WASH_LAMINAR_VOL
    stream_mix_vol = capno.STREAM_MIX_VOL
    stream_keep_frac = 1.0 - capno.STREAM_FRESH_FRAC

    has_expected_period = expected_period_s is not None and 0.0 < expected_period_s < _inf
    fixed_period_hint = (
        (30.0 if expected_period_s > 30.0 else expected_period_s)
        if has_expected_period and expected_period_s is not None
        else 0.0
    )
    allow_age_hold = expected_period_s is None or expected_period_s <= 32.0
    readout_timeout = readout.timeout_s
    fixed_eff_timeout = (
        max(readout_timeout, min(32.0, 1.25 * fixed_period_hint))
        if has_expected_period and fixed_period_hint > 0.0
        else readout_timeout
    )

    col = capno._column
    win = capno._window
    shift_inward = capno._shift_column_inward
    s0, s1 = capno._stages
    last_dt = capno._last_dt
    last_z = capno._last_z
    last_decay = capno._last_decay
    last_nf_dt = capno._last_noflow_dt
    last_nf_decay = capno._last_noflow_decay

    waves: list[float] = []
    waves_append = waves.append
    n_waves = 0
    elapsed = 0.0
    substep_dt = dt / substeps if substeps > 0 else dt
    next_t = substep_dt - 1e-9
    max_hold = (substeps - 1) if emit_waves else 0
    coalesce_active = coalesce and not cpr_oscillating
    coalesce_dt_thresh = substep_dt - 1e-12

    c_inhaled = capno._inhaled
    c_inhale_dur_s = capno._inhale_dur_s
    c_exhaled_alv = capno._exhaled_alveolar
    c_exhale_t = capno._exhale_t
    c_cleft_rem = capno._cleft_reentry_rem
    c_breath_vol = capno._breath_volume
    c_breath_idx = capno.breath_index
    c_exhaling = capno.exhaling
    c_no_flow_s = capno._no_flow_s
    c_win_vol = capno._window_volume
    c_win_co2 = capno._window_co2
    c_port_co2 = capno._port_co2
    c_reentry_co2 = capno._reentry_co2
    c_col_len = capno._col_len
    dead_space_cpr = 1.35 * dead_space
    full_dead_space = readout.FULL_BREATH_DEAD_SPACE_MULT * dead_space

    r_clock = readout._clock
    r_age_s = readout._age_s
    r_gas_age_s = readout._gas_age_s
    r_last_interval_s = readout._last_interval_s
    r_eff_timeout = readout._effective_timeout_s
    r_peak = readout._peak
    r_has_sample = readout._has_sample
    r_has_gas_sample = readout._has_gas_sample
    r_saw_exhale_gases = readout._saw_exhale_gases
    r_last_breath_idx = readout._last_breath_index
    r_latched = readout._latched
    r_exhale_dur_s = readout._exhale_dur_s
    r_inhale_dur_s = readout._inhale_dur_s
    r_had_shallow_insp = readout._had_shallow_insp
    r_breath_was_full = readout._breath_was_full
    r_had_exh_peak = readout._had_exhalation_peak
    r_exhaling = readout._exhaling
    r_insp_max_l = readout._insp_max_l
    r_exh_max_l = readout._exh_max_l
    r_has_exh_vol = readout._has_exh_vol
    r_value = readout.value

    if has_expected_period:
        cur_eff_timeout = fixed_eff_timeout
    elif r_last_interval_s > 0.0:
        eff_t = 1.25 * r_last_interval_s
        if eff_t > 32.0:
            eff_t = 32.0
        cur_eff_timeout = eff_t if eff_t > readout_timeout else readout_timeout
    else:
        cur_eff_timeout = readout_timeout

    def _flush_latch_peak(idx_arg: int, shallow_arg: bool) -> None:
        nonlocal r_age_s, r_gas_age_s, r_last_interval_s, r_has_sample
        nonlocal r_has_gas_sample, r_saw_exhale_gases, r_had_exh_peak, r_value, cur_eff_timeout
        readout._clock = r_clock
        readout._age_s = r_age_s
        readout._gas_age_s = r_gas_age_s
        readout._last_interval_s = r_last_interval_s
        readout._peak = r_peak
        readout._has_sample = r_has_sample
        readout._has_gas_sample = r_has_gas_sample
        readout._saw_exhale_gases = r_saw_exhale_gases
        readout._had_exhalation_peak = r_had_exh_peak
        readout.value = r_value
        readout._latch_peak(idx_arg, shallow=shallow_arg, accept_decaying=accept_decaying)
        r_age_s = readout._age_s
        r_gas_age_s = readout._gas_age_s
        r_last_interval_s = readout._last_interval_s
        r_has_sample = readout._has_sample
        r_has_gas_sample = readout._has_gas_sample
        r_saw_exhale_gases = readout._saw_exhale_gases
        r_had_exh_peak = readout._had_exhalation_peak
        r_value = readout.value
        if not has_expected_period:
            if r_last_interval_s > 0.0:
                eff_t2 = 1.25 * r_last_interval_s
                if eff_t2 > 32.0:
                    eff_t2 = 32.0
                cur_eff_timeout = eff_t2 if eff_t2 > readout_timeout else readout_timeout
            else:
                cur_eff_timeout = readout_timeout

    def _flush_zero_breath() -> None:
        nonlocal r_value, r_has_sample, r_gas_age_s, r_has_gas_sample, r_saw_exhale_gases
        readout._gas_age_s = r_gas_age_s
        readout._has_gas_sample = r_has_gas_sample
        readout._saw_exhale_gases = r_saw_exhale_gases
        readout._clear_decaying_zero_breath()
        r_value = 0.0
        r_has_sample = False
        r_gas_age_s = readout._gas_age_s
        r_has_gas_sample = readout._has_gas_sample
        r_saw_exhale_gases = False

    def _flush_gas_only(clear_peaks_arg: bool) -> None:
        nonlocal r_gas_age_s, r_has_gas_sample, r_saw_exhale_gases
        readout._gas_age_s = r_gas_age_s
        readout._has_gas_sample = r_has_gas_sample
        readout._saw_exhale_gases = True
        readout._latch_gas_only(clear_peaks=clear_peaks_arg)
        r_gas_age_s = readout._gas_age_s
        r_has_gas_sample = readout._has_gas_sample
        r_saw_exhale_gases = readout._saw_exhale_gases

    # Coalesce adjacent flow-class-matched sub-samples per output bin on the fly when not oscillating under CPR.
    n_samples = len(samples)
    s_idx = 0
    bin_end = substep_dt
    tot_t = 0.0
    wrote_exhale_gases = False
    while s_idx < n_samples:
        item = samples[s_idx]
        s_idx += 1
        d = item[0]
        raw_change = item[1]
        if not (0.0 < d < _inf and -_inf < raw_change < _inf):
            continue
        if coalesce_active:
            tot_t += d
            if d < coalesce_dt_thresh and s_idx < n_samples and tot_t < bin_end - 1e-12:
                nxt0 = samples[s_idx]
                nd0 = nxt0[0]
                if tot_t + nd0 <= bin_end + 1e-9 or not (0.0 < nd0 < _inf and -_inf < nxt0[1] < _inf):
                    rate = -raw_change * port_share / d
                    acc_cls = (
                        2 if rate > passive_creep_rate
                        else (1 if rate > min_flow_rate else (-2 if rate < -min_flow_rate else 0))
                    )
                    while s_idx < n_samples:
                        nxt = samples[s_idx]
                        nd = nxt[0]
                        nc = nxt[1]
                        if not (0.0 < nd < _inf and -_inf < nc < _inf):
                            s_idx += 1
                            continue
                        if tot_t + nd > bin_end + 1e-9:
                            break
                        nrate = -nc * port_share / nd
                        ncls = (
                            2 if nrate > passive_creep_rate
                            else (1 if nrate > min_flow_rate else (-2 if nrate < -min_flow_rate else 0))
                        )
                        if ncls != acc_cls:
                            break
                        d += nd
                        raw_change += nc
                        tot_t += nd
                        s_idx += 1
            if bin_end <= tot_t + 1e-9:
                bin_end += substep_dt
                while bin_end <= tot_t + 1e-9:
                    bin_end += substep_dt
        vol_change = raw_change * port_share
        if -_inf < vol_change < _inf:
            exhaled = -vol_change
            passive_creep = (
                0.0 < exhaled <= passive_creep_rate * d
                and c_inhaled <= dead_space
                and c_exhaled_alv >= c_breath_vol
            )
            flow_floor = passive_creep_rate * d if passive_creep else min_flow_rate * d
            abs_exh = exhaled if exhaled >= 0.0 else -exhaled
            active_flow = abs_exh > flow_floor and abs_exh > 1e-15
            c_exhaling = active_flow and exhaled > 0.0
            prev_no_flow_s = c_no_flow_s
            if active_flow:
                c_no_flow_s = 0.0
            else:
                c_no_flow_s += d
            if c_exhaling:
                if c_inhaled > 0.0:
                    is_fresh = (
                        c_inhaled > dead_space
                        and (not cpr_oscillating or c_inhaled > dead_space_cpr or c_inhale_dur_s + 1e-9 >= 0.45)
                    )
                    if is_fresh:
                        c_breath_vol = c_inhaled
                        c_exhaled_alv = 0.0
                        c_exhale_t = 0.0
                        c_cleft_rem = 0.0
                        c_breath_idx += 1
                        c_inhaled = 0.0
                        c_inhale_dur_s = 0.0
                    elif cpr_oscillating:
                        rem_inh = c_inhaled - exhaled
                        c_inhaled = rem_inh if rem_inh > 0.0 else 0.0
                        if c_inhaled <= 1e-9:
                            c_inhale_dur_s = 0.0
                    else:
                        if (
                            c_inhaled <= 0.75 * dead_space
                            and c_inhale_dur_s <= 0.65 + 1e-9
                            and c_exhaled_alv > dead_space
                            and prev_no_flow_s <= 1.5 + 1e-9
                        ):
                            c_cleft_rem = c_inhaled + capno.PHASE_II_CLEFT_VOLUME
                        exh_alv = c_exhaled_alv - c_inhaled
                        c_exhaled_alv = exh_alv if exh_alv > 0.0 else 0.0
                        c_inhaled = 0.0
                        c_inhale_dur_s = 0.0
                elif c_inhale_dur_s != 0.0:
                    c_inhale_dur_s = 0.0
                leaving = c_exhaled_alv + 0.5 * exhaled
                remaining = c_breath_vol - leaving - dead_space
                if remaining < 0.0:
                    remaining = 0.0
                t_mid = c_exhale_t + 0.5 * d
                time_drop = time_def_base * _exp(-t_mid * inv_time_tau)
                if time_def_obs > 0.0:
                    time_drop += time_def_obs * _exp(-t_mid * inv_time_obs_tau)
                pco2 = end_tidal_val - slope * remaining - time_drop
                if pco2 < 0.0:
                    pco2 = 0.0
                c_exhaled_alv += exhaled
                c_exhale_t = c_exhale_t + d
                if c_exhale_t > 60.0:
                    c_exhale_t = 60.0
                if (
                    len(col) == 1
                    and len(win) == 1
                    and c_cleft_rem <= 0.0
                    and exhaled > 1e-12
                ):
                    c0 = col[0]
                    c0_co2 = c0[1]
                    diff_c = c0_co2 - pco2
                    w0 = win[0]
                    w0_co2 = w0[1]
                    diff_w = w0_co2 - c0_co2
                    if -0.05 < diff_c < 0.05 and -0.05 < diff_w < 0.05 and c0[0] > 1e-9:
                        c0[0] = (c0[0] + exhaled) - exhaled
                        w0[0] += exhaled
                        c_win_vol += exhaled
                        c_win_co2 += exhaled * c0_co2
                        excess = c_win_vol - phase_ii_vol
                        if excess > 1e-12:
                            if excess < w0[0] - 1e-12:
                                c_win_vol -= excess
                                c_win_co2 -= excess * w0_co2
                                w0[0] -= excess
                            else:
                                while excess > 1e-12 and win:
                                    slug = win[0]
                                    part = excess if excess < slug[0] else slug[0]
                                    c_win_vol -= part
                                    c_win_co2 -= part * slug[1]
                                    slug[0] -= part
                                    excess -= part
                                    if slug[0] <= 1e-12:
                                        win.popleft()
                        sample = c_win_co2 / c_win_vol if c_win_vol > 0.0 else 0.0
                    else:
                        if -0.05 < diff_c < 0.05:
                            c0[0] += exhaled
                        else:
                            col.append([exhaled, pco2])
                        rem = exhaled
                        while rem > 1e-12 and col:
                            slug = col[0]
                            part = rem if rem < slug[0] else slug[0]
                            slug_co2 = slug[1]
                            if win:
                                end_w = win[-1]
                                diff_w2 = end_w[1] - slug_co2
                                if -0.05 < diff_w2 < 0.05:
                                    end_w[0] += part
                                else:
                                    win.append([part, slug_co2])
                            else:
                                win.append([part, slug_co2])
                            c_win_vol += part
                            c_win_co2 += part * slug_co2
                            slug[0] -= part
                            rem -= part
                            if slug[0] <= 1e-12:
                                col.popleft()
                        excess = c_win_vol - phase_ii_vol
                        if excess > 0.0:
                            while excess > 1e-12 and win:
                                slug = win[0]
                                part = excess if excess < slug[0] else slug[0]
                                c_win_vol -= part
                                c_win_co2 -= part * slug[1]
                                slug[0] -= part
                                excess -= part
                                if slug[0] <= 1e-12:
                                    win.popleft()
                        sample = c_win_co2 / c_win_vol if c_win_vol > 0.0 else 0.0
                else:
                    if col:
                        end_c = col[-1]
                        diff_c = end_c[1] - pco2
                        if -0.05 < diff_c < 0.05:
                            end_c[0] += exhaled
                        else:
                            col.append([exhaled, pco2])
                    else:
                        col.append([exhaled, pco2])
                    rem = exhaled
                    while rem > 1e-12 and col:
                        slug = col[0]
                        part = rem if rem < slug[0] else slug[0]
                        slug_co2 = slug[1]
                        if win:
                            end_w = win[-1]
                            diff_w = end_w[1] - slug_co2
                            if -0.05 < diff_w < 0.05:
                                end_w[0] += part
                            else:
                                win.append([part, slug_co2])
                        else:
                            win.append([part, slug_co2])
                        c_win_vol += part
                        c_win_co2 += part * slug_co2
                        slug[0] -= part
                        rem -= part
                        if slug[0] <= 1e-12:
                            col.popleft()
                    cleft_active = c_cleft_rem > 0.0 and not cpr_oscillating
                    if cleft_active:
                        rem_cleft = c_cleft_rem - exhaled
                        c_cleft_rem = rem_cleft if rem_cleft > 0.0 else 0.0
                    eff_p2 = phase_ii_cleft_vol if cleft_active else phase_ii_vol
                    excess = c_win_vol - eff_p2
                    if excess > 0.0:
                        while excess > 1e-12 and win:
                            slug = win[0]
                            part = excess if excess < slug[0] else slug[0]
                            c_win_vol -= part
                            c_win_co2 -= part * slug[1]
                            slug[0] -= part
                            excess -= part
                            if slug[0] <= 1e-12:
                                win.popleft()
                    sample = c_win_co2 / c_win_vol if c_win_vol > 0.0 else 0.0
                c_port_co2 = sample
                if sample > c_reentry_co2:
                    c_reentry_co2 = sample
            elif active_flow:
                inhaled = -exhaled
                inh_before = c_inhaled
                was_fresh = (
                    inh_before > dead_space
                    and (not cpr_oscillating or inh_before > dead_space_cpr or c_inhale_dur_s + 1e-9 >= 0.45)
                )
                inh_after = inh_before + inhaled
                c_inhaled = inh_after
                c_inhale_dur_s += d
                if cpr_oscillating:
                    exh_alv = c_exhaled_alv - inhaled
                    c_exhaled_alv = exh_alv if exh_alv > 0.0 else 0.0
                now_fresh = (
                    inh_after > dead_space
                    and (not cpr_oscillating or inh_after > dead_space_cpr or c_inhale_dur_s + 1e-9 >= 0.45)
                )
                if now_fresh:
                    if cpr_oscillating and not was_fresh:
                        col.clear()
                        col.append([c_col_len, 0.0])
                    elif not (len(col) == 1 and col[0][1] == 0.0):
                        shift_inward(col, inhaled, 0.0)
                    if win:
                        win.clear()
                    c_win_vol = c_win_co2 = 0.0
                    c_port_co2 = 0.0
                    c_reentry_co2 = 0.0
                    sample = 0.0
                else:
                    xw = inhaled / port_wash_vol
                    avg_wash = -_expm1(-xw) / xw if xw > 1e-6 else 1.0 - 0.5 * xw
                    sample = c_port_co2 * avg_wash
                    c_port_co2 *= _exp(-xw)
                    if cpr_oscillating:
                        xm = inhaled / stream_mix_vol
                        avg_mix = -_expm1(-xm) / xm if xm > 1e-6 else 1.0 - 0.5 * xm
                        c_enter = stream_keep_frac * c_reentry_co2 * avg_mix
                        c_reentry_co2 *= _exp(-xm)
                    else:
                        c_enter = 0.0
                        c_reentry_co2 = 0.0
                    if not (len(col) == 1 and col[0][1] == 0.0 and c_enter == 0.0):
                        shift_inward(col, inhaled, c_enter)
                    if win:
                        win.clear()
                    c_win_vol = c_win_co2 = 0.0
            else:
                if c_no_flow_s > 1.5:
                    c_cleft_rem = 0.0
                    if d != last_nf_dt:
                        last_nf_dt = d
                        last_nf_decay = _exp(-d / 1.8)
                    capno._decay_window(last_nf_decay)
                    c_win_co2 = capno._window_co2
                    c_port_co2 *= last_nf_decay
                    c_reentry_co2 *= last_nf_decay
                    sample = c_win_co2 / c_win_vol if c_win_vol > 0.0 else 0.0
                else:
                    sample = c_win_co2 / c_win_vol if c_win_vol > 0.0 else s0
            if d != last_dt:
                last_dt = d
                last_z = d / analyzer_tau
                last_decay = _exp(-last_z)
            diff0 = s0 - sample
            s0 = sample + diff0 * last_decay
            s1 = sample + (s1 - sample + last_z * diff0) * last_decay
            if c_no_flow_s > 1.5 and s1 < 0.25 and sample < 0.25:
                capno._decay_window(0.0)
                c_win_co2 = 0.0
                c_port_co2 = 0.0
                c_reentry_co2 = 0.0
                s0 = s1 = 0.0
            value = s1
        else:
            value = s1

        # Inline EtCO2Readout.update with step-constant validation and scalar state hoisted.
        exhaling_r = c_exhaling
        inhaled_r = c_inhaled
        breath_idx = c_breath_idx
        r_clock += d
        r_age_s += d
        r_gas_age_s += d
        eff_timeout = cur_eff_timeout
        r_eff_timeout = eff_timeout
        if (
            not cpr_oscillating
            and breath_idx == r_last_breath_idx
            and exhaling_r
            and r_exhaling
        ):
            # Fast path: steady intra-exhalation (same breath, no phase transition).
            if (
                value > 1.0
                and value >= r_peak - 0.5
                and r_has_sample
                and allow_age_hold
            ):
                cap_age = eff_timeout - 1e-6
                if cap_age < 0.0:
                    cap_age = 0.0
                if r_age_s > cap_age:
                    r_age_s = cap_age
                if r_has_gas_sample and r_gas_age_s > cap_age:
                    r_gas_age_s = cap_age
            r_exhale_dur_s += d
            r_has_exh_vol = True
            if c_exhaled_alv > r_exh_max_l:
                r_exh_max_l = c_exhaled_alv
            if inhaled_r <= 1e-9:
                r_inhale_dur_s = 0.0
            r_had_exh_peak = False
            if et_gases is not None:
                if not wrote_exhale_gases:
                    readout._exhale_gases = et_gases
                    wrote_exhale_gases = True
                r_saw_exhale_gases = True
            if value > r_peak:
                r_peak = value
                if et_gases is not None:
                    readout._peak_gases = et_gases
                    if r_has_sample and value > 1.0 and value >= r_value - 1.0:
                        readout.et_gases = et_gases
                r_latched = False
        elif (
            not cpr_oscillating
            and breath_idx == r_last_breath_idx
            and not exhaling_r
            and not r_exhaling
            and (
                inhaled_r <= dead_space
                or r_latched
                or (r_peak <= 1.0 and not r_saw_exhale_gases and not accept_decaying)
            )
        ):
            # Fast path: steady intra-inspiration or expiratory pause (no latch event).
            if inhaled_r > dead_space:
                r_inhale_dur_s += d
                r_peak = 0.0
                r_latched = False
                r_exhale_dur_s = 0.0
                r_exh_max_l = 0.0
                r_has_exh_vol = False
                if inhaled_r > full_dead_space:
                    r_breath_was_full = True
                    r_had_shallow_insp = False
                else:
                    r_breath_was_full = False
                    r_had_shallow_insp = True
                if inhaled_r > r_insp_max_l:
                    r_insp_max_l = inhaled_r
            elif inhaled_r > 0.0:
                r_inhale_dur_s += d
                if inhaled_r > r_insp_max_l:
                    r_insp_max_l = inhaled_r
            else:
                r_inhale_dur_s = 0.0
        else:
            if (
                exhaling_r
                and value > 1.0
                and value >= r_peak - 0.5
                and r_has_sample
                and allow_age_hold
            ):
                cap_age = eff_timeout - 1e-6
                if cap_age < 0.0:
                    cap_age = 0.0
                if r_age_s > cap_age:
                    r_age_s = cap_age
                if r_has_gas_sample and r_gas_age_s > cap_age:
                    r_gas_age_s = cap_age
            if breath_idx != r_last_breath_idx:
                cpr_sustained = not cpr_oscillating or r_exhale_dur_s + 1e-9 >= 0.45
                if r_peak > 1.0 and not r_latched:
                    if cpr_sustained:
                        exh_shallow = (
                            not cpr_oscillating
                            and dead_space > 0.0
                            and r_has_exh_vol
                            and r_exh_max_l <= full_dead_space
                        )
                        _flush_latch_peak(
                            r_last_breath_idx,
                            (r_had_shallow_insp and not r_breath_was_full) or exh_shallow,
                        )
                elif accept_decaying and not r_latched and not r_had_exh_peak:
                    _flush_zero_breath()
                elif not r_latched and not r_had_exh_peak and r_saw_exhale_gases:
                    # Chest-compression oscillations briefly reverse dead-space flow between
                    # breaths (~0.25-0.30 s half-cycle, Leturiondo 2018); only sustained
                    # zero-CO2 exhalations clear trailing breath history.
                    _flush_gas_only(cpr_sustained)
                r_last_breath_idx = breath_idx
                r_peak = 0.0
                r_latched = False
                r_had_exh_peak = False
                was_full = (
                    cpr_oscillating
                    or dead_space <= 0.0
                    or r_insp_max_l <= 0.0
                    or r_insp_max_l > full_dead_space
                )
                r_breath_was_full = was_full
                r_had_shallow_insp = not was_full
                r_insp_max_l = 0.0
                r_exh_max_l = 0.0
                r_has_exh_vol = False
                r_inhale_dur_s = 0.0
                r_exhale_dur_s = 0.0
            if exhaling_r and not r_exhaling and not cpr_oscillating:
                if r_insp_max_l > 0.0:
                    if r_insp_max_l > full_dead_space:
                        r_breath_was_full = True
                        r_had_shallow_insp = False
                    else:
                        r_breath_was_full = False
                        r_had_shallow_insp = True
                        if r_latched:
                            r_peak = 0.0
                            r_latched = False
                            r_saw_exhale_gases = False
                    r_insp_max_l = 0.0
            if exhaling_r:
                r_exhale_dur_s += d
                r_has_exh_vol = True
                if c_exhaled_alv > r_exh_max_l:
                    r_exh_max_l = c_exhaled_alv
                if inhaled_r <= 1e-9:
                    r_inhale_dur_s = 0.0
            elif inhaled_r > 0.0:
                r_inhale_dur_s += d
            else:
                r_inhale_dur_s = 0.0
            exhalation_ended = r_exhaling and not exhaling_r
            new_inspiration = (
                not exhaling_r
                and (
                    (inhaled_r > dead_space_cpr or (inhaled_r > dead_space and r_inhale_dur_s + 1e-9 >= 0.45))
                    if cpr_oscillating
                    else inhaled_r > dead_space
                )
            )
            insp_started = exhalation_ended and inhaled_r > 0.0
            end_pause = exhalation_ended and inhaled_r <= 0.0
            breath_is_full = r_breath_was_full
            eff_end_pause = end_pause and (
                not cpr_oscillating or (breath_is_full and r_exhale_dur_s + 1e-9 >= 1.2)
            )
            shallow_cycle = (
                not cpr_oscillating
                and not breath_is_full
                and (
                    (insp_started and inhaled_r <= dead_space)
                    or (end_pause and r_had_shallow_insp)
                )
                and r_peak > 3.0
            )
            full_transition = (
                not cpr_oscillating
                and breath_is_full
                and insp_started
                and inhaled_r <= dead_space
            )
            if exhaling_r and not cpr_oscillating:
                r_had_exh_peak = False
            if exhaling_r and et_gases is not None:
                if not wrote_exhale_gases:
                    readout._exhale_gases = et_gases
                    wrote_exhale_gases = True
                r_saw_exhale_gases = True
            if (
                exhaling_r
                or (cpr_oscillating and r_exhale_dur_s > 0.0 and not new_inspiration)
            ) and value > r_peak:
                r_peak = value
                if et_gases is not None:
                    readout._peak_gases = et_gases
                    if r_has_sample and value > 1.0 and value >= r_value - 1.0:
                        readout.et_gases = et_gases
                r_latched = False
            if (eff_end_pause or new_inspiration or full_transition or shallow_cycle) and not r_latched:
                cpr_sustained = not cpr_oscillating or r_exhale_dur_s + 1e-9 >= 0.45
                if r_peak > 1.0 and cpr_sustained and (
                    not cpr_oscillating or breath_is_full or eff_end_pause or new_inspiration
                ):
                    if not cpr_oscillating or breath_is_full or new_inspiration or not (
                        eff_end_pause and not r_breath_was_full
                    ):
                        exh_shallow = (
                            not cpr_oscillating
                            and dead_space > 0.0
                            and r_has_exh_vol
                            and r_exh_max_l <= full_dead_space
                        )
                        _flush_latch_peak(
                            breath_idx,
                            shallow_cycle or (not cpr_oscillating and not breath_is_full) or exh_shallow,
                        )
                        r_latched = True
                elif accept_decaying and not r_had_exh_peak and (
                    eff_end_pause or new_inspiration or full_transition
                ):
                    _flush_zero_breath()
                    r_latched = True
                elif new_inspiration or full_transition:
                    if r_saw_exhale_gases:
                        _flush_gas_only(not cpr_oscillating or (cpr_sustained and not r_had_exh_peak))
                    r_latched = True
            if new_inspiration or full_transition or shallow_cycle:
                r_peak = 0.0
                r_latched = False
                r_exhale_dur_s = 0.0
                r_exh_max_l = 0.0
                r_has_exh_vol = False
                if shallow_cycle:
                    r_had_shallow_insp = False
            if not exhaling_r:
                if new_inspiration:
                    if cpr_oscillating or inhaled_r > full_dead_space:
                        r_breath_was_full = True
                        r_had_shallow_insp = False
                    else:
                        r_breath_was_full = False
                        r_had_shallow_insp = True
                    if inhaled_r > r_insp_max_l:
                        r_insp_max_l = inhaled_r
                elif not cpr_oscillating and inhaled_r > 0.0:
                    if inhaled_r > r_insp_max_l:
                        r_insp_max_l = inhaled_r
            r_exhaling = exhaling_r
        if (not r_has_sample or r_age_s > eff_timeout) and (
            r_value != 0.0
            or r_breath_was_full
            or r_had_shallow_insp
            or r_exh_max_l != 0.0
            or r_has_exh_vol
            or readout._recent_peaks
            or readout._breath_peaks
            or readout._last_full_breath_clock is not None
            or readout._consecutive_low_peaks != 0
        ):
            r_value = 0.0
            readout.value = 0.0
            if readout._recent_peaks:
                readout._recent_peaks.clear()
            if readout._breath_peaks:
                readout._breath_peaks.clear()
            readout._last_full_breath_clock = None
            readout._consecutive_low_peaks = 0
            r_breath_was_full = False
            r_had_shallow_insp = False
            r_exh_max_l = 0.0
            r_has_exh_vol = False
        if (not r_has_gas_sample or r_gas_age_s > eff_timeout) and readout.et_gases != (0.0, 0.0, 0.0, 0.0):
            readout.et_gases = (0.0, 0.0, 0.0, 0.0)

        elapsed += d
        if max_hold > 0 and elapsed >= next_t:
            while n_waves < max_hold and elapsed >= next_t:
                waves_append(value)
                n_waves += 1
                next_t = (n_waves + 1) * substep_dt - 1e-9

    readout._clock = r_clock
    readout._age_s = r_age_s
    readout._gas_age_s = r_gas_age_s
    readout._last_interval_s = r_last_interval_s
    readout._effective_timeout_s = r_eff_timeout
    readout._peak = r_peak
    readout._has_sample = r_has_sample
    readout._has_gas_sample = r_has_gas_sample
    readout._saw_exhale_gases = r_saw_exhale_gases
    readout._last_breath_index = r_last_breath_idx
    readout._latched = r_latched
    readout._exhale_dur_s = r_exhale_dur_s
    readout._inhale_dur_s = r_inhale_dur_s
    readout._had_shallow_insp = r_had_shallow_insp
    readout._breath_was_full = r_breath_was_full
    readout._had_exhalation_peak = r_had_exh_peak
    readout._exhaling = r_exhaling
    readout._insp_max_l = r_insp_max_l
    readout._exh_max_l = r_exh_max_l
    readout._has_exh_vol = r_has_exh_vol
    readout.value = r_value

    capno._inhaled = c_inhaled
    capno._inhale_dur_s = c_inhale_dur_s
    capno._exhaled_alveolar = c_exhaled_alv
    capno._exhale_t = c_exhale_t
    capno._cleft_reentry_rem = c_cleft_rem
    capno._breath_volume = c_breath_vol
    capno.breath_index = c_breath_idx
    capno.exhaling = c_exhaling
    capno._no_flow_s = c_no_flow_s
    capno._window_volume = c_win_vol
    capno._window_co2 = c_win_co2
    capno._port_co2 = c_port_co2
    capno._reentry_co2 = c_reentry_co2
    capno._stages[0] = s0
    capno._stages[1] = s1
    capno.co2 = s1
    capno._last_dt = last_dt
    capno._last_z = last_z
    capno._last_decay = last_decay
    capno._last_noflow_dt = last_nf_dt
    capno._last_noflow_decay = last_nf_decay
    if emit_waves:
        rem_waves = substeps - n_waves
        if rem_waves > 0:
            waves.extend([s1] * rem_waves)
    return waves
