"""Sidestream capnography at the Y-piece."""

import math
from collections import deque


class Capnograph:
    """CO2 at the Y-piece after dead-space washout and analyzer lag.

    Exhalation displaces inspired gas, then alveolar gas with a phase III slope.
    Unequal airway paths spread phase II around the Fowler dead space.
    Inspiration draws fresh gas past the sampling port.
    """

    # Fitted to Dräger Primus VitalDB recordings (5-fold CV choice: 15 mmHg/L)
    # with obstructive steepening calibrated to Yaron 1996.
    ANALYZER_TAU = 0.12  # s, each of two first-order stages
    PHASE_II_VOLUME = 0.10  # L, spread of path dead spaces
    PHASE_III_SLOPE = 15.0  # mmHg/L at normal alveolar PCO2
    PHASE_III_REF_ETCO2 = 38.0  # mmHg; slope scales proportionally below normal PCO2
    MIN_FLOW_L_S = 0.002  # L/s (0.12 L/min); analyzer no-flow floor
    PASSIVE_CREEP_L_S = 0.015  # L/s (0.9 L/min); post-expiratory apneic drift
    # Calibrated Y-piece washout volume and conducting-airway oscillatory mixing
    # parameters for CPR flow reversals (Deakin 2007; Grieco 2019; Lesimple 2022).
    PORT_WASH_VOL = 0.007  # L
    STREAM_MIX_VOL = 0.45  # L
    STREAM_FRESH_FRAC = 0.25

    def __init__(self, dead_space_l: float):
        if not math.isfinite(dead_space_l) or dead_space_l <= 0.0:
            raise ValueError("Capnograph dead_space_l must be finite and greater than zero")
        self.dead_space = float(dead_space_l)
        self._col_len = max(1e-3, self.dead_space - 0.5 * self.PHASE_II_VOLUME)
        self._last_dt = -1.0
        self._last_z = 0.0
        self._last_decay = 1.0
        self._last_noflow_dt = -1.0
        self._last_noflow_decay = 1.0
        self.reset()

    @property
    def inhaled_l(self) -> float:
        """Cumulative inspired gas volume (L) during the current inspiration."""
        return self._inhaled

    def reset(self) -> None:
        """Discard the airway gas and analyzer history when exhaled gas is unavailable."""
        # (volume L, PCO2 mmHg) slugs from the Y-piece inward; the column is
        # shorter than the dead space by half the phase II spread.
        self._column = deque([[self._col_len, 0.0]])
        self._window: deque[list[float]] = deque()  # Recently exhaled gas, Y-piece end first
        self._window_volume = self._window_co2 = 0.0  # L and L x mmHg
        self._exhaled_alveolar = 0.0
        self._breath_volume = 0.0  # Inspired volume of the current breath, L.
        self._inhaled = 0.0
        self._port_co2 = 0.0
        self._reentry_co2 = 0.0
        self.breath_index = 0
        self._no_flow_s = 0.0
        self._stages = [0.0, 0.0]
        self.co2 = 0.0
        self.exhaling = False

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
        exhaled = -volume_change
        passive_creep = (
            0.0 < exhaled <= self.PASSIVE_CREEP_L_S * dt
            and self._inhaled <= self.dead_space
            and self._exhaled_alveolar >= self._breath_volume
        )
        flow_floor = self.PASSIVE_CREEP_L_S * dt if passive_creep else self.MIN_FLOW_L_S * dt
        active_flow = abs(exhaled) > flow_floor
        self.exhaling = active_flow and exhaled > 0.0
        if active_flow:
            self._no_flow_s = 0.0
        else:
            self._no_flow_s += dt
        if self.exhaling:
            if self._inhaled > self.dead_space:
                # Fresh gas reached the alveoli, so this is a new exhalation.
                self._breath_volume = self._inhaled
                self._exhaled_alveolar = 0.0
                self.breath_index += 1
                self._inhaled = 0.0
            elif cpr_oscillating:
                # A brief compression reversal pushes the fresh-gas front back
                # without erasing prior inspiratory progress in the same breath.
                self._inhaled = max(0.0, self._inhaled - exhaled)
            else:
                # A small effort interrupts this expiration. Its returning gas
                # must not advance the alveolar concentration profile twice.
                self._exhaled_alveolar = max(0.0, self._exhaled_alveolar - self._inhaled)
                self._inhaled = 0.0
            slope_scale = min(1.0, max(0.0, end_tidal) / self.PHASE_III_REF_ETCO2)
            slope = self.PHASE_III_SLOPE * slope_scale * (1.0 + 3.5 * obstruction)
            # Allow for transit through dead space, using this inspiration's
            # volume. Bound the source concentration at the current endpoint.
            leaving = self._exhaled_alveolar + 0.5 * exhaled
            remaining = max(0.0, self._breath_volume - leaving - self.dead_space)
            pco2 = max(0.0, end_tidal - slope * remaining)
            self._exhaled_alveolar += exhaled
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
            excess = self._window_volume - self.PHASE_II_VOLUME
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
            prev_inhaled = self._inhaled
            self._inhaled += inhaled
            if cpr_oscillating:
                self._exhaled_alveolar = max(0.0, self._exhaled_alveolar - inhaled)
            col = self._column
            if not cpr_oscillating or self._inhaled > self.dead_space:
                # Laminar inspiration or full breath (> dead_space) flushes the column cleanly.
                if cpr_oscillating and prev_inhaled <= self.dead_space:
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
                # Rapid CPR decompression reversal (<= dead_space): fresh gas washes
                # the Y-piece port proportionally to inward volume, while oscillatory
                # mixing preserves CO2 return on the subsequent compression stroke.
                xw = inhaled / self.PORT_WASH_VOL
                avg_wash = -math.expm1(-xw) / xw if xw > 1e-6 else 1.0 - 0.5 * xw
                sample = self._port_co2 * avg_wash
                self._port_co2 *= math.exp(-xw)
                xm = inhaled / self.STREAM_MIX_VOL
                avg_mix = -math.expm1(-xm) / xm if xm > 1e-6 else 1.0 - 0.5 * xm
                c_enter = (1.0 - self.STREAM_FRESH_FRAC) * self._reentry_co2 * avg_mix
                self._reentry_co2 *= math.exp(-xm)
                if not (len(col) == 1 and col[0][1] == 0.0 and c_enter == 0.0):
                    self._shift_column_inward(col, inhaled, c_enter)
                if self._window:
                    self._window.clear()
                self._window_volume = self._window_co2 = 0.0
        else:
            if self._no_flow_s > 1.5:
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

    def __init__(self, timeout_s: float = 15.0, peak_window_s: float = 11.0):
        if not math.isfinite(timeout_s) or timeout_s <= 0.0:
            raise ValueError("EtCO2Readout timeout_s must be finite and greater than zero")
        if not math.isfinite(peak_window_s) or peak_window_s <= 0.0:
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

    def record_measured_breath(self, value: float, *, count: int = 1) -> None:
        """Record completed exhalation peak(s) during lightweight monitor-free stepping."""
        if not math.isfinite(value) or value <= 1.0 or count <= 0:
            self._breath_peaks.clear()
            return
        n = min(int(count), self._breath_peaks.maxlen or int(count))
        for _ in range(n):
            self._breath_peaks.append(float(value))

    @property
    def gas_valid(self) -> bool:
        """Whether end-tidal O2/volatile/N2O/MAC readings have a fresh completed breath."""
        return self._has_gas_sample and self._gas_age_s <= self._effective_timeout_s

    @property
    def awaiting_first_breath(self) -> bool:
        return not self._ever_sampled and not self._has_sample and self._age_s < self._effective_timeout_s

    def seed(self, value: float, *, et_gases: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)) -> None:
        self.value = value
        self._age_s = 0.0
        self._gas_age_s = 0.0
        self._clock = 0.0
        self._last_interval_s = 0.0
        self._effective_timeout_s = self.timeout_s
        self._peak = 0.0
        self._has_sample = value > 0.0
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
        self.et_gases = et_gases if self._has_sample else (0.0, 0.0, 0.0, 0.0)
        self._peak_gases = self.et_gases
        self._exhale_gases = self.et_gases
        self._saw_exhale_gases = False
        self._recent_peaks.clear()
        self._breath_peaks.clear()
        if self._has_sample:
            self._recent_peaks.append((0.0, value, self.et_gases))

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
        self._had_exhalation_peak = False
        self._saw_exhale_gases = False
        self._breath_was_full = False
        self._had_shallow_insp = False
        self._insp_max_l = 0.0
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

    def _latch_gas_only(self) -> None:
        """Refresh end-tidal O2/agent readings on a full breath with < 1 mmHg CO2 (e.g. arrest)."""
        if not self._saw_exhale_gases:
            return
        self._breath_peaks.clear()
        self.et_gases = self._exhale_gases
        self._gas_age_s = 0.0
        self._has_gas_sample = True
        self._saw_exhale_gases = False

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
        # Track the newest valid breath immediately on full-VT breaths (> dead space)
        # so abrupt CO2 drops (e.g., cardioplegia arrest, PE) are not masked for 15 s.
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
        dead_space_l: float = 0.0,
        breath_index: int | None = None,
        et_gases: tuple[float, float, float, float] | None = None,
        expected_period_s: float | None = None,
        cpr_oscillating: bool = False,
        accept_decaying: bool = False,
    ) -> None:
        """Advance with one capnograph sample, latching completed and shallow breaths."""
        if not (0.0 <= dt < math.inf):
            return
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
        if breath_index is not None and breath_index != self._last_breath_index:
            if self._peak > 1.0 and not self._latched:
                self._latch_peak(
                    self._last_breath_index,
                    shallow=self._had_shallow_insp and not self._breath_was_full,
                    accept_decaying=accept_decaying,
                )
            elif accept_decaying and not self._latched and not self._had_exhalation_peak:
                self._recent_peaks.clear()
                self._last_full_breath_clock = None
                self._consecutive_low_peaks = 0
                self.value = 0.0
                self._has_sample = False
                self._latch_gas_only()
            elif not self._latched:
                self._latch_gas_only()
            self._last_breath_index = breath_index
            self._peak = 0.0
            self._latched = False
            self._breath_was_full = True
            self._had_shallow_insp = False
            self._insp_max_l = 0.0
        if exhaling and not self._exhaling and not cpr_oscillating:
            if self._insp_max_l > 0.0:
                if dead_space_l <= 0.0 or self._insp_max_l > dead_space_l:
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
        exhalation_ended = self._exhaling and not exhaling
        new_inspiration = not exhaling and dead_space_l > 0.0 and inhaled_l > dead_space_l
        insp_started = exhalation_ended and inhaled_l > 0.0
        end_pause = exhalation_ended and inhaled_l <= 0.0
        breath_is_full = self._breath_was_full or dead_space_l <= 0.0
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
        if exhaling:
            self._had_exhalation_peak = False
        if exhaling and et_gases is not None:
            self._exhale_gases = et_gases
            self._saw_exhale_gases = True
        if exhaling and co2 > self._peak:
            self._peak = co2
            if et_gases is not None:
                self._peak_gases = et_gases
                if self._has_sample and co2 > 1.0 and co2 >= self.value - 1.0:
                    self.et_gases = et_gases
            self._latched = False
        if (end_pause or new_inspiration or full_transition or shallow_cycle) and not self._latched:
            if self._peak > 1.0 and (not cpr_oscillating or breath_is_full or end_pause or new_inspiration):
                if not cpr_oscillating or breath_is_full or new_inspiration or not (dead_space_l > 0.0 and end_pause and not self._breath_was_full):
                    self._latch_peak(breath_index, shallow=shallow_cycle, accept_decaying=accept_decaying)
                    self._latched = True
            elif accept_decaying and not self._had_exhalation_peak and (end_pause or new_inspiration or full_transition):
                self._recent_peaks.clear()
                self._last_full_breath_clock = None
                self._consecutive_low_peaks = 0
                self.value = 0.0
                self._has_sample = False
                self._latch_gas_only()
                self._latched = True
            elif new_inspiration or full_transition:
                self._latch_gas_only()
                self._latched = True
        if new_inspiration or full_transition or shallow_cycle or (end_pause and dead_space_l <= 0.0):
            self._peak = 0.0
            self._latched = False
            if shallow_cycle:
                self._had_shallow_insp = False
        if not exhaling:
            if new_inspiration:
                self._breath_was_full = True
                self._had_shallow_insp = False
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
        if not (self._has_gas_sample and self._gas_age_s <= eff_timeout):
            self.et_gases = (0.0, 0.0, 0.0, 0.0)
