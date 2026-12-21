"""Auxiliary BIS monitor readouts: suppression ratio, EMG power, and signal quality."""

import math

from anasim.core.utils import clamp, clamp01, clamp_finite

# Burst suppression dominates the index once SR reaches 40%, where BIS is
# about 50 - SR/2 (Bruhn 2000); between BIS 40 and 30 suppression ramps in.
_SR_ONSET_BIS = 40.0
_SR_DOMINANT_BIS = 30.0
# Frontalis EMG power (70-110 Hz): bar spans 30-55 dB (<=30 dB empty), with
# deep neuromuscular block at ~26 dB (27 +/- 3 dB in sedated ICU patients,
# Vivien 2003), unparalyzed GA at ~33-34 dB (Panousis 2007; Jin 2021), awake
# baseline at ~49-50 dB (Schuller 2015), and a calibrated 55-60 dB ceiling
# for shivering or motor convulsions.
EMG_FLOOR_DB = 26.0
EMG_MAX_DB = 60.0


def suppression_ratio(bis: float) -> float:
    """Percent of the last 63 s with a suppressed (isoelectric) EEG implied by the displayed BIS."""
    if math.isnan(bis) or bis >= _SR_ONSET_BIS:
        return 0.0
    if bis <= 0.0:
        return 100.0
    if bis > _SR_DOMINANT_BIS:
        return 40.0 * (_SR_ONSET_BIS - bis) / (_SR_ONSET_BIS - _SR_DOMINANT_BIS)
    return clamp(100.0 - 2.0 * bis, 40.0, 100.0)


def emg_power_db(
    muscle_strength: float,
    unresponsiveness: float,
    *,
    shivering: float = 0.0,
    seizure: float = 0.0,
    brainstem_viability: float = 1.0,
    temp_c: float = 37.0,
) -> float:
    """Frontalis EMG power (dB): highest awake or shivering, lower under GA, floor (~26 dB) under NMB, brain death, or DHCA."""
    viability = clamp_finite(brainstem_viability, 0.0, 1.0, 1.0)
    t_safe = clamp_finite(temp_c, 18.0, 45.0, 37.0)
    cold_atten = clamp01((t_safe - 22.0) / 10.0)
    tone = clamp01(muscle_strength) * viability * cold_atten
    arousal = 1.0 - clamp01(unresponsiveness)
    artifact = max(clamp01(shivering), clamp01(seizure))
    delta_db = tone * (7.5 + 16.0 * arousal + 22.0 * artifact)
    return clamp(EMG_FLOOR_DB + delta_db, EMG_FLOOR_DB, EMG_MAX_DB)


def signal_quality(*, compressions: bool = False, shivering: float = 0.0, seizure: float = 0.0) -> float:
    """Signal quality index (%), reduced by motion and neuromuscular artifact."""
    loss = (0.7 if compressions else 0.0) + 0.6 * clamp01(seizure) + 0.3 * clamp01(shivering)
    return 100.0 * clamp(1.0 - loss, 0.1, 1.0)
