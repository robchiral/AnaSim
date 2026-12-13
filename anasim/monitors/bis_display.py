"""Auxiliary BIS monitor readouts: suppression ratio, EMG power, and signal quality."""

import math

from anasim.core.utils import clamp, clamp01

# Burst suppression dominates the index once SR reaches 40%, where BIS is
# about 50 - SR/2 (Bruhn 2000); between BIS 40 and 30 suppression ramps in.
_SR_ONSET_BIS = 40.0
_SR_DOMINANT_BIS = 30.0
# Frontalis EMG power (70-110 Hz) spans about 30-55 dB on the BIS display.
EMG_FLOOR_DB = 26.0
EMG_RANGE_DB = 22.0


def suppression_ratio(bis: float) -> float:
    """Percent of the last 63 s with a suppressed (isoelectric) EEG implied by the displayed BIS."""
    if not math.isfinite(bis) or bis >= _SR_ONSET_BIS:
        return 0.0
    if bis > _SR_DOMINANT_BIS:
        return 40.0 * (_SR_ONSET_BIS - bis) / (_SR_ONSET_BIS - _SR_DOMINANT_BIS)
    return clamp(100.0 - 2.0 * bis, 40.0, 100.0)


def emg_power_db(muscle_strength: float, unresponsiveness: float, *, shivering: float = 0.0, seizure: float = 0.0) -> float:
    """Frontalis EMG power (dB): highest awake, lower under anesthesia, minimal with neuromuscular block."""
    tone = clamp01(muscle_strength)
    arousal = 1.0 - clamp01(unresponsiveness)
    activity = tone * (0.2 + 0.8 * arousal + 0.6 * max(clamp01(shivering), clamp01(seizure)))
    return EMG_FLOOR_DB + EMG_RANGE_DB * clamp01(activity)


def signal_quality(*, compressions: bool = False, shivering: float = 0.0, seizure: float = 0.0) -> float:
    """Signal quality index (%), reduced by motion and muscle artifact."""
    loss = (0.7 if compressions else 0.0) + 0.6 * clamp01(seizure) + 0.3 * clamp01(shivering)
    return 100.0 * clamp(1.0 - loss, 0.1, 1.0)
