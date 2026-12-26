import math
from collections import deque
from typing import NamedTuple

import numpy as np

from anasim.core.enums import RhythmType
from anasim.core.utils import clamp01
from anasim.physiology.resuscitation import COMPRESSION_RATE

ORGANIZED_RHYTHMS = frozenset(
    {
        RhythmType.SINUS,
        RhythmType.SINUS_BRADY,
        RhythmType.AFIB,
        RhythmType.SVT,
        RhythmType.VTACH,
    }
)

# Bedside monitors average recent R-R intervals.
DISPLAY_HR_BEATS = 12


# AF R-R intervals are uniform within +/-35% of the mean (rMSSD ~0.29 x mean R-R,
# as measured by Corino 2015), narrowed so none is shorter than the AV node passes
# (about 250 ms, 240/min).
AF_RR_SPREAD = 0.35
AF_MIN_RR_S = 0.25
# Late in ischemic conduction failure (the coronary model's energy failure,
# 0-1), the slow escape rhythm becomes irregular. Teaching calibrations.
AGONAL_FAILURE = 0.85
AGONAL_RR_SPREAD = 0.3
_SYSTOLE_S = 0.25
_FILLING_TAU_S = 0.25


def _af_spread(mean_rr_s: float) -> float:
    return min(AF_RR_SPREAD, max(0.0, 1.0 - AF_MIN_RR_S / mean_rr_s))


def _filling(rr_s: float) -> float:
    """Relative ventricular filling after about 250 ms of systole."""
    return 1.0 - math.exp(-max(rr_s - _SYSTOLE_S, 0.0) / _FILLING_TAU_S)


def _mean_af_filling(mean_rr_s: float) -> float:
    """Average filling over AF R-R intervals uniform within the spread."""
    spread = _af_spread(mean_rr_s)
    if spread <= 0.0:
        return _filling(mean_rr_s)
    low = max(mean_rr_s * (1.0 - spread), _SYSTOLE_S)
    high = max(mean_rr_s * (1.0 + spread), _SYSTOLE_S)
    decay = math.exp(-(low - _SYSTOLE_S) / _FILLING_TAU_S) - math.exp(-(high - _SYSTOLE_S) / _FILLING_TAU_S)
    return (high - low - _FILLING_TAU_S * decay) / (2.0 * spread * mean_rr_s)


class CardiacCycleSample(NamedTuple):
    """Timing information shared by beat-synchronous monitor renderers."""

    phase: float
    beat_started: bool
    rr_interval_s: float
    mean_rr_s: float
    stroke_fraction: float
    measured_hr: float
    display_hr: float
    organized: bool
    rhythm_type: RhythmType
    elapsed_s: float = 0.0
    previous_rr_s: float | None = None


class CardiacCycle:
    """Own the organized beat clock used by ECG, ART, and pleth renderers."""

    def __init__(self, rng: np.random.Generator | None = None):
        self.rng = rng if rng is not None else np.random.default_rng()
        self._initialized = False
        self._organized = False
        self._rhythm_organized = True
        self._rhythm_type = RhythmType.SINUS
        self._elapsed_s = 0.0
        self._rr_interval_s = 60.0 / 70.0
        self._previous_rr_s = self._rr_interval_s
        self._mean_rr_s = self._rr_interval_s
        self._stroke_fraction = 1.0
        self._measured_hr = 70.0
        self._recent_rr: deque[float] = deque(maxlen=DISPLAY_HR_BEATS)
        self._recent_rr_total = 0.0
        self._display_hr = self._measured_hr
        self._agonal_spread = 0.0
        self._paced_capture = False
        self._last_beats_started = 0
        self._last_beat_events: list[tuple[float, float, float]] = []
        self._last_hr = -1.0
        self._last_hr_mean_rr = self._rr_interval_s
        self._last_cond_failure = -1.0
        self._last_cond_paced = False

    @staticmethod
    def _mean_rr(hr: float) -> float:
        return 60.0 / float(hr)

    def _next_rr(self, hr: float, rhythm_type: RhythmType, *, paced_capture: bool = False) -> float:
        mean_rr = 60.0 / float(hr)
        if paced_capture:
            return mean_rr
        if rhythm_type is RhythmType.AFIB:
            spread = _af_spread(mean_rr)
            factor = float(self.rng.uniform(1.0 - spread, 1.0 + spread))
            return mean_rr * factor
        if self._agonal_spread > 0.0:
            return mean_rr * float(self.rng.uniform(1.0 - self._agonal_spread, 1.0 + self._agonal_spread))
        return mean_rr

    def _beat_stroke_fraction(
        self, preceding_rr_s: float, rhythm_type: RhythmType, *, paced_capture: bool = False,
    ) -> float:
        """Stroke volume relative to the rhythm's average beat.

        SV rises curvilinearly with the preceding R-R in AF (Hardman 1998), and more
        steeply at faster rates (Kerr 1998).
        """
        if paced_capture or preceding_rr_s == self._mean_rr_s:
            return 1.0
        if rhythm_type is RhythmType.AFIB:
            average = _mean_af_filling(self._mean_rr_s)
        else:
            average = _filling(self._mean_rr_s)
        return min(1.5, _filling(preceding_rr_s) / max(average, 0.05))

    def _sample(self, *, beat_started: bool) -> CardiacCycleSample:
        organized = self._organized
        rr = self._rr_interval_s
        if organized:
            phase = (self._elapsed_s / rr) % 1.0
            return CardiacCycleSample(
                phase,
                beat_started,
                rr,
                self._mean_rr_s,
                self._stroke_fraction,
                self._measured_hr,
                self._display_hr,
                True,
                self._rhythm_type,
                phase * rr,
                self._previous_rr_s,
            )
        return CardiacCycleSample(
            0.0,
            beat_started,
            rr,
            self._mean_rr_s,
            0.0,
            0.0,
            0.0,
            False,
            self._rhythm_type,
            0.0,
            self._previous_rr_s,
        )

    @property
    def current(self) -> CardiacCycleSample:
        """Current phase without advancing time or emitting another R event."""
        return self._sample(beat_started=False)

    def _restart(
        self, hr: float, rhythm_type: RhythmType, *, paced_capture: bool = False,
    ) -> CardiacCycleSample:
        safe_hr = min(400.0, float(hr)) if math.isfinite(hr) else (400.0 if hr > 0.0 else 0.0)
        self._initialized = True
        self._rhythm_type = rhythm_type
        self._paced_capture = bool(paced_capture)
        self._rhythm_organized = rhythm_type is RhythmType.SINUS or rhythm_type in ORGANIZED_RHYTHMS
        self._organized = self._rhythm_organized and safe_hr > 0.0
        self._elapsed_s = 0.0
        self._stroke_fraction = 1.0
        if self._organized:
            self._mean_rr_s = self._mean_rr(safe_hr)
            self._last_hr = safe_hr
            self._last_hr_mean_rr = self._mean_rr_s
            self._rr_interval_s = self._next_rr(safe_hr, rhythm_type, paced_capture=self._paced_capture)
            self._previous_rr_s = self._rr_interval_s
            self._measured_hr = 60.0 / self._rr_interval_s
        else:
            self._measured_hr = 0.0
            self._recent_rr.clear()
            self._recent_rr_total = 0.0
        self._update_display_hr()
        self._last_beats_started = 1 if self._organized else 0
        return self._sample(beat_started=self._organized)

    def _update_display_hr(self) -> None:
        if self._elapsed_s + 1e-9 >= 8.0:
            self._recent_rr.clear()
            self._recent_rr_total = 0.0
            self._display_hr = 0.0
            return
        recent = self._recent_rr
        if not recent:
            if self._elapsed_s > max(1.5 * self._mean_rr_s, 1.0):
                self._display_hr = min(self._measured_hr, 60.0 / self._elapsed_s)
            else:
                self._display_hr = self._measured_hr
            return
        total = self._recent_rr_total
        popped = False
        while len(recent) > 1 and total - recent[0] + self._elapsed_s + 1e-9 >= 8.0:
            total -= recent.popleft()
            popped = True
        if popped:
            total = self._recent_rr_total = sum(recent)
        last_rr = recent[-1]
        if self._elapsed_s > 1.5 * last_rr:
            span = max(total, total - recent[0] + self._elapsed_s)
            self._display_hr = min(60.0 * len(recent) / span, 60.0 / self._elapsed_s)
        else:
            self._display_hr = 60.0 * len(recent) / total

    def clear_rate_history(self) -> None:
        """Discard prior R-R intervals when an unsynchronized shock or rhythm override changes the rhythm."""
        self._recent_rr.clear()
        self._recent_rr_total = 0.0

    def seed(
        self, hr: float, rhythm_type: RhythmType, *, paced_capture: bool = False,
    ) -> CardiacCycleSample:
        """Initialize timing at a ventricular depolarization."""
        self._recent_rr.clear()
        self._recent_rr_total = 0.0
        return self._restart(hr, rhythm_type, paced_capture=paced_capture)

    def _step_internal(
        self,
        dt: float,
        hr: float,
        rhythm_type: RhythmType,
        conduction_failure: float,
        paced: bool,
    ) -> bool:
        """Advance beat clock with pre-validated inputs; return beat_started."""
        if conduction_failure != self._last_cond_failure or paced is not self._last_cond_paced:
            self._last_cond_failure = conduction_failure
            self._last_cond_paced = paced
            self._agonal_spread = (
                0.0
                if paced or conduction_failure <= AGONAL_FAILURE
                else AGONAL_RR_SPREAD * clamp01((conduction_failure - AGONAL_FAILURE) / (1.0 - AGONAL_FAILURE))
            )
        rhythm_org = (
            self._rhythm_organized
            if (self._initialized and rhythm_type is self._rhythm_type)
            else (rhythm_type is RhythmType.SINUS or rhythm_type in ORGANIZED_RHYTHMS)
        )
        organized = rhythm_org and hr >= 1e-3
        seeded_beat = False
        self._last_beats_started = 0
        if self._last_beat_events:
            self._last_beat_events.clear()
        if not self._initialized or rhythm_type is not self._rhythm_type or organized != self._organized:
            # An organized rhythm change keeps the monitor's rate history.
            self._restart(hr, rhythm_type, paced_capture=paced)
            if not self._organized:
                return False
            seeded_beat = True
            self._last_beat_events.append((0.0, self._rr_interval_s, self._stroke_fraction))

        if not organized:
            return False

        prev_mean_rr = self._mean_rr_s
        if hr != self._last_hr:
            self._last_hr = hr
            self._last_hr_mean_rr = 60.0 / hr
        new_mean_rr = self._last_hr_mean_rr
        self._mean_rr_s = new_mean_rr
        if paced and not self._paced_capture:
            self._rr_interval_s = max(self._elapsed_s + 1e-6, min(self._rr_interval_s, new_mean_rr))
        elif prev_mean_rr > 0.0 and new_mean_rr < prev_mean_rr:
            # Rescale remaining wait proportionally when HR accelerates so recovery
            # from agonal bradycardia does not stall behind a stale long R-R interval.
            remaining = self._rr_interval_s - self._elapsed_s
            if remaining > 0.0:
                self._rr_interval_s = self._elapsed_s + remaining * (new_mean_rr / prev_mean_rr)
        self._paced_capture = paced
        if dt > 3600.0:
            dt = 3600.0
        self._elapsed_s += dt
        beats_started = 1 if seeded_beat else 0
        beat_started = False
        while self._elapsed_s + 1e-9 >= self._rr_interval_s:
            completed_rr = self._rr_interval_s
            self._previous_rr_s = completed_rr
            self._elapsed_s -= completed_rr
            if self._elapsed_s < 0.0:
                self._elapsed_s = 0.0
            if completed_rr < 8.0:
                self._measured_hr = 60.0 / completed_rr
                self._recent_rr.append(completed_rr)
            else:
                self._recent_rr.clear()
                self._recent_rr_total = 0.0
                self._measured_hr = 60.0 / new_mean_rr
            self._stroke_fraction = self._beat_stroke_fraction(
                completed_rr, rhythm_type, paced_capture=paced,
            )
            self._rr_interval_s = self._next_rr(hr, rhythm_type, paced_capture=paced)
            self._last_beat_events.append((dt - self._elapsed_s, self._rr_interval_s, self._stroke_fraction))
            beat_started = True
            beats_started += 1
        self._last_beats_started = beats_started
        if beat_started:
            self._recent_rr_total = sum(self._recent_rr)

        recent = self._recent_rr
        if beat_started or self._elapsed_s + 1e-9 >= 8.0 or (
            self._elapsed_s > 1.5 * recent[-1]
            or (len(recent) > 1 and self._recent_rr_total - recent[0] + self._elapsed_s + 1e-9 >= 8.0)
            if recent
            else self._elapsed_s > max(1.5 * self._mean_rr_s, 1.0)
        ):
            self._update_display_hr()
        return seeded_beat or beat_started

    def step(
        self,
        dt: float,
        hr: float,
        rhythm_type: RhythmType,
        conduction_failure: float = 0.0,
        *,
        paced_capture: bool = False,
    ) -> CardiacCycleSample:
        """Advance the beat clock and report any beat boundaries crossed."""
        if isinstance(dt, bool) or not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("cardiac cycle dt must be finite and greater than zero")
        dt = min(float(dt), 3600.0)
        hr = min(400.0, float(hr)) if math.isfinite(hr) else (400.0 if hr > 0.0 else 0.0)
        conduction_failure = (
            conduction_failure
            if math.isfinite(conduction_failure)
            else (1.0 if conduction_failure > 0.0 else 0.0)
        )
        beat_started = self._step_internal(dt, hr, rhythm_type, conduction_failure, bool(paced_capture))
        return self._sample(beat_started=beat_started)


class CompressionClock:
    """Chest compression timing for arterial pressure pulses and ECG compression artifact."""

    def __init__(self, rate: float = COMPRESSION_RATE):
        if isinstance(rate, bool) or not math.isfinite(rate) or rate <= 0.0:
            raise ValueError("CompressionClock rate must be finite and greater than zero")
        self.rate = max(30.0, min(300.0, float(rate)))
        self.period_s = 60.0 / self.rate
        self._elapsed_s = 0.0
        self.active = False

    def set_rate(self, rate: float) -> None:
        if isinstance(rate, bool) or not math.isfinite(rate) or rate <= 0.0:
            return
        new_rate = max(30.0, min(300.0, float(rate)))
        if new_rate != self.rate:
            phase = self._elapsed_s / self.period_s if self.period_s > 0.0 else 0.0
            self.rate = new_rate
            self.period_s = 60.0 / new_rate
            self._elapsed_s = (phase % 1.0) * self.period_s

    def stop(self) -> None:
        self.active = False

    def sample(self, rhythm_type: RhythmType) -> CardiacCycleSample:
        """Return the current compression phase without advancing time."""
        return CardiacCycleSample(
            self._elapsed_s / self.period_s, False, self.period_s,
            self.period_s, 1.0, self.rate, self.rate,
            True, rhythm_type, self._elapsed_s,
        )

    def step(self, dt: float, rhythm_type: RhythmType, *, rate: float | None = None) -> CardiacCycleSample:
        if rate is not None and math.isfinite(rate):
            self.set_rate(rate)
        if not math.isfinite(dt) or dt <= 0.0:
            return self.sample(rhythm_type)
        started = not self.active
        if started:
            self.active = True
            self._elapsed_s = 0.0
        else:
            self._elapsed_s += dt
            if self._elapsed_s + 1e-9 >= self.period_s:
                self._elapsed_s %= self.period_s
                if self._elapsed_s + 1e-9 >= self.period_s:
                    self._elapsed_s = 0.0
                started = True
        return CardiacCycleSample(
            self._elapsed_s / self.period_s, started, self.period_s,
            self.period_s, 1.0, self.rate, self.rate,
            True, rhythm_type, self._elapsed_s,
        )
