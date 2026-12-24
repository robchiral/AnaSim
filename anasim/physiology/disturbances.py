import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import numpy as np

from anasim.patient.pd.anesthesia import (
    LARYNGOSCOPY_INTENSITY,
    OPA_INTENSITY,
    SGA_INTENSITY,
)


@dataclass(frozen=True, slots=True)
class DisturbanceEffects:
    bis: float = 0.0
    svr: float = 0.0
    sv: float = 0.0
    hr: float = 0.0


@dataclass(frozen=True, slots=True)
class DisturbanceProfileSpec:
    """One time-varying stimulus and its lifecycle.

    `sympathetic_intensity` scales the drug concentration needed to blunt the
    HR and MAP response. Anchored to Albertin 2005 (at propofol 3.4 mcg/mL,
    remifentanil blocked a 15% rise in half of patients at 5.0 ng/mL for
    intubation and 2.1 ng/mL for skin incision), tracheal intubation uses 1.64
    and skin incision uses 1.25. Laryngoscopy movement uses 0.83.
    """

    label: str
    points: np.ndarray
    sympathetic_intensity: float
    tonic_svr_fraction: float = 0.0  # Plateau rise in resistance that anesthetics do not block
    tonic_hr_fraction: float = 0.0  # Plateau rise in HR that anesthetics do not block
    tonic_onset_s: float = 0.0  # Time constant of that rise
    finite: bool = False
    airway_stimulus_s: float = 0.0  # Instrumentation that can provoke laryngospasm
    airway_reflex_intensity: float = LARYNGOSCOPY_INTENSITY
    airway_reflex_scale: float = 1.0  # Fraction of maximal glottic-spasm drive
    cranial_reflex: bool = False  # Cranial IX/X reflex requiring intact brainstem
    user_selectable: bool = True

    @property
    def duration_s(self) -> float | None:
        """Return the endpoint for a finite profile."""
        return float(self.points[-1, 0]) if self.finite else None

    @property
    def established_s(self) -> float:
        """Elapsed time after which a sustained profile has reached its plateau."""
        return max(float(self.points[-1, 0]), 5.0 * self.tonic_onset_s)

    def _tonic_progress(self, elapsed_s: float) -> float:
        elapsed = max(0.0, float(elapsed_s))
        if elapsed <= 0.0 and self.tonic_onset_s > 0.0:
            return 0.0
        return -math.expm1(-elapsed / self.tonic_onset_s) if self.tonic_onset_s > 0.0 else 1.0

    def tonic_svr(self, elapsed_s: float, tpr_wood: float) -> float:
        """Unblocked vasoconstriction (Wood units) `elapsed_s` into the profile."""
        if self.tonic_svr_fraction == 0.0:
            return 0.0
        return self.tonic_svr_fraction * tpr_wood * self._tonic_progress(elapsed_s)

    def tonic_hr(self, elapsed_s: float, hr_base: float) -> float:
        """Unblocked chronotropic drive (bpm) `elapsed_s` into the profile."""
        if self.tonic_hr_fraction == 0.0:
            return 0.0
        return self.tonic_hr_fraction * hr_base * self._tonic_progress(elapsed_s)


CLINICAL_STRETCH = 3.0
CLINICAL_INTENSITY = 1.64

# Without opioid, intubation after propofol or at 1 MAC sevoflurane raised HR
# 36-38 bpm and MAP 35-40 mmHg (Ebert 1992; Ebert 1995), with HR peaking
# around 35-44 s ahead of the arterial pressure peak near 45-55 s
# (Takahashi 2002b). HR recovers within 3 min and pressure within 5; recovery
# and the SV/SVR split are calibrated to Billard 1994 and Sawano 2013.
PROFILE_SPECS = {
    "stim_intubation_pulse": DisturbanceProfileSpec(
        label="Brief stimulus",
        sympathetic_intensity=1.64,
        finite=True,
        airway_stimulus_s=40.0,
        cranial_reflex=True,
        points=np.array([
            # time, BIS, HR (bpm), SVR (Wood units), SV (mL)
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [15.0, 10.8, 14.0, 0.18, 5.8],
            [35.0, 17.2, 36.0, 0.25, 8.0],
            [45.0, 18.0, 24.0, 0.46, 14.7],
            [90.0, 10.8, 10.0, 0.28, 8.8],
            [180.0, 4.5, 0.0, 0.115, 3.7],
            [300.0, 0.0, 0.0, 0.0, 0.0],
        ]),
    ),
    # Routine clinical intubation keeps HR and MAP above the isolated pulse for several minutes (tube
    # tolerance, airway care, and line placement). In VitalDB TIVA and propofol-sevoflurane
    # inductions, the same peak and literature blunting intensity (1.64) with a 3-fold slower decay
    # after 45 s was unanimously selected across all 5 subject-grouped CV folds for cuff MAP and
    # ECG HR over the 7 min after intubation while still returning to baseline within 5 min after
    # etomidate and fentanyl. Clinical replays use it; the isolated pulse above stays for learner
    # intubation and the literature calibrations.
    "stim_intubation_clinical": DisturbanceProfileSpec(
        label="Intubation sequence",
        sympathetic_intensity=CLINICAL_INTENSITY,
        finite=True,
        airway_stimulus_s=40.0,
        cranial_reflex=True,
        user_selectable=False,
        points=np.array([
            # time, BIS, HR (bpm), SVR (Wood units), SV (mL)
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [15.0, 10.8, 14.0, 0.18, 5.8],
            [35.0, 17.2, 36.0, 0.25, 8.0],
            [45.0, 18.0, 24.0, 0.46, 14.7],
            [45.0 + 45.0 * CLINICAL_STRETCH, 10.8, 10.0, 0.28, 8.8],
            [45.0 + 135.0 * CLINICAL_STRETCH, 4.5, 0.0, 0.115, 3.7],
            [45.0 + 255.0 * CLINICAL_STRETCH, 0.0, 0.0, 0.0, 0.0],
        ]),
    ),
    # Surgery adds opioid-attenuated sympathetic activation (HR, SV/CI, and SVR;
    # Inada 1997; Jung 2012; Katoh 1999a; Albertin 2005) and a slower
    # unblocked vasoconstrictor plateau (Jung 2012 showed opioids block sustained HR
    # rise while SVR/MAP stay raised; VitalDB TIVA open supine +10.1 mmHg).
    # The acute skin-incision phasic surge holds across the 5-min MAC-BAR window
    # (Katoh 1999a; Albertin 2005) and adapts moderately over 5-15 min as tonic
    # surgical vasoconstriction establishes.
    "stim_sustained_surgery": DisturbanceProfileSpec(
        label="Sustained surgery",
        sympathetic_intensity=1.25,
        tonic_svr_fraction=0.155,
        tonic_hr_fraction=0.0,
        tonic_onset_s=300.0,
        points=np.array(
            [
                # time, BIS, HR (bpm), SVR (Wood units), SV (mL)
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [10.0, 4.0, 4.0, 0.85, 0.8],
                [60.0, 8.0, 7.2, 1.60, 1.5],
                [300.0, 8.0, 7.2, 1.60, 1.5],
                [900.0, 8.0, 6.4, 1.00, 1.0],
            ]
        ),
    ),
    # Model calibration for emergency scalpel-bougie-tube cricothyrotomy (no
    # human pressor trial exists): matches tracheal intubation peak sympathetic
    # and BIS arousal magnitudes and opioid blunting threshold (1.64), via a
    # somatic cervical incision pathway that bypasses glottic laryngospasm.
    "stim_fona_pulse": DisturbanceProfileSpec(
        label="Emergency cricothyrotomy",
        sympathetic_intensity=1.64,
        finite=True,
        airway_stimulus_s=0.0,
        cranial_reflex=False,
        user_selectable=False,
        points=np.array([
            # time, BIS, HR (bpm), SVR (Wood units), SV (mL)
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [15.0, 10.8, 14.0, 0.18, 5.8],
            [35.0, 17.2, 36.0, 0.25, 8.0],
            [45.0, 18.0, 24.0, 0.46, 14.7],
            [90.0, 10.8, 10.0, 0.28, 8.8],
            [180.0, 4.5, 0.0, 0.115, 3.7],
            [300.0, 0.0, 0.0, 0.0, 0.0],
        ]),
    ),
    # Supraglottic airway placement elicits roughly half the arterial pressor
    # surge of tracheal intubation with faster HR recovery after 1 min
    # (Wilson 1992: +22.9% vs +51.3% SAP, +27.7% vs +53.2% DAP; Hickey 1990:
    # peak BP ~29 s, HR ~42 s, back to baseline by 60 s). Light-plane placement
    # provokes coughing and laryngospasm (Tanaka 1999; Casati 1999; Tagaito 1998).
    "stim_sga_pulse": DisturbanceProfileSpec(
        label="Supraglottic airway placement",
        sympathetic_intensity=1.25,
        finite=True,
        airway_stimulus_s=25.0,
        airway_reflex_intensity=SGA_INTENSITY,
        airway_reflex_scale=0.85,
        cranial_reflex=True,
        user_selectable=False,
        points=np.array([
            # time, BIS, HR (bpm), SVR (Wood units), SV (mL)
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [15.0, 4.0, 11.0, 0.11, 3.5],
            [30.0, 6.0, 18.0, 0.19, 6.0],
            [45.0, 4.5, 13.0, 0.14, 4.5],
            [65.0, 1.5, 3.0, 0.04, 1.3],
            [90.0, 0.0, 0.0, 0.0, 0.0],
        ]),
    ),
    # Guedel oral airway insertion produces a brief BP/HR rise under unopioided
    # propofol (Hickey 1990: peak 40-51 s, resolved by 60 s) that is strongly
    # blunted by opioid + deep anesthesia (Kazama 1998a) and carries lower
    # airway-reflex depth and laryngospasm incidence than LMA (Tanaka 1999;
    # Casati 1999).
    "stim_opa_pulse": DisturbanceProfileSpec(
        label="Oral airway placement",
        sympathetic_intensity=0.95,
        finite=True,
        airway_stimulus_s=15.0,
        airway_reflex_intensity=OPA_INTENSITY,
        airway_reflex_scale=0.45,
        cranial_reflex=True,
        user_selectable=False,
        points=np.array([
            # time, BIS, HR (bpm), SVR (Wood units), SV (mL)
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [15.0, 2.5, 7.0, 0.08, 2.5],
            [35.0, 5.0, 13.0, 0.15, 4.8],
            [50.0, 3.0, 8.0, 0.09, 2.9],
            [65.0, 0.8, 1.5, 0.02, 0.6],
            [75.0, 0.0, 0.0, 0.0, 0.0],
        ]),
    ),
    # Tracheal extubation elicits a transient sympathoadrenal surge over 1-5 min
    # (Lowrie 1992: HR +22 bpm, MAP +7-10 mmHg; Shajar 1999: MAP +10 mmHg, HR +16 bpm;
    # Nishina 1995: SBP +30%, DBP +34% unopioided, blunted by fentanyl 2 mcg/kg;
    # Dyson 1990: esmolol 1.5 mg/kg attenuates HR and SBP; Lee 2009a: remifentanil
    # Ce 1.5-2.1 ng/mL blunts emergence responses). Stage II laryngospasm uses the
    # separate _extubation_stimulus_until window so awake extubation does not trigger spasm.
    "stim_extubation_pulse": DisturbanceProfileSpec(
        label="Tracheal extubation",
        sympathetic_intensity=0.90,
        finite=True,
        airway_stimulus_s=0.0,
        cranial_reflex=True,
        user_selectable=False,
        points=np.array([
            # time, BIS, HR (bpm), SVR (Wood units), SV (mL)
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [15.0, 4.0, 12.0, 0.08, 2.2],
            [45.0, 8.0, 22.0, 0.14, 4.0],
            [90.0, 6.0, 17.0, 0.11, 3.2],
            [150.0, 3.0, 10.0, 0.06, 1.8],
            [240.0, 1.0, 4.0, 0.02, 0.6],
            [300.0, 0.0, 0.0, 0.0, 0.0],
        ]),
    ),
}


def list_disturbance_profiles() -> list[tuple[str, str]]:
    """Return (label, key) pairs for UI/selection."""
    return [(spec.label, key) for key, spec in PROFILE_SPECS.items() if spec.user_selectable]


class Disturbances:
    """Surgical stimulation profile, timed in seconds from when it starts."""

    def __init__(self, dist_profile: str | None = None):
        if dist_profile is None:
            self.spec = None
            self._plateau = DisturbanceEffects()
            self._times: tuple[float, ...] = ()
            self._rows: tuple[tuple[float, float, float, float], ...] = ()
            return
        if not isinstance(dist_profile, str) or dist_profile not in PROFILE_SPECS:
            choices = ", ".join(PROFILE_SPECS)
            raise ValueError(f"dist_profile must be one of {choices} or None")
        self.spec = PROFILE_SPECS[dist_profile]
        pts = self.spec.points
        self._times = tuple(float(row[0]) for row in pts)
        self._rows = tuple((float(row[1]), float(row[2]), float(row[3]), float(row[4])) for row in pts)
        self._plateau = self._effects(self._rows[-1])

    @staticmethod
    def _effects(values) -> DisturbanceEffects:
        bis, hr, svr, sv = values
        return DisturbanceEffects(bis=float(bis), hr=float(hr), svr=float(svr), sv=float(sv))

    def _interp_row(self, time: float) -> tuple[float, float, float, float]:
        times = self._times
        rows = self._rows
        if not math.isfinite(time):
            return rows[0] if (math.isnan(time) or time < 0.0) else rows[-1]
        if time <= times[0]:
            return rows[0]
        if time >= times[-1]:
            return rows[-1]
        idx = bisect_right(times, time)
        t0 = times[idx - 1]
        frac = (time - t0) / (times[idx] - t0)
        r0 = rows[idx - 1]
        r1 = rows[idx]
        return (
            r0[0] + frac * (r1[0] - r0[0]),
            r0[1] + frac * (r1[1] - r0[1]),
            r0[2] + frac * (r1[2] - r0[2]),
            r0[3] + frac * (r1[3] - r0[3]),
        )

    def stimulates_airway(self, elapsed_s: float) -> bool:
        """Return whether airway instrumentation is still under way."""
        return self.spec is not None and 0.0 <= elapsed_s < self.spec.airway_stimulus_s

    def is_complete(self, elapsed_s: float) -> bool:
        """Return whether a finite profile has reached its configured end."""
        duration_s = self.spec.duration_s if self.spec else None
        return duration_s is not None and elapsed_s + 1e-9 >= duration_s

    def compute_dist(self, time: float) -> DisturbanceEffects:
        """Return the BIS, HR, SVR, and SV deltas `time` seconds into the profile."""
        if self.spec is None:
            return self._plateau
        if math.isnan(time):
            return DisturbanceEffects()
        if time >= self._times[-1]:
            return self._plateau
        if time <= self._times[0]:
            return self._effects(self._rows[0])
        return self._effects(self._interp_row(time))

    def compute_average(self, start_s: float, end_s: float) -> DisturbanceEffects:
        """Return the time-weighted average effect over one simulation step."""
        if self.spec is None:
            return self._plateau
        if math.isnan(start_s) or math.isnan(end_s):
            return DisturbanceEffects()
        if start_s >= self._times[-1]:
            return self._plateau
        if end_s <= start_s:
            return self.compute_dist(start_s)
        if math.isinf(end_s):
            return self._plateau
        if math.isinf(start_s):
            return self._effects(self._rows[0])

        times = self._times
        first = bisect_right(times, start_s)
        last = bisect_left(times, end_s)
        if first >= last:
            return self._effects(self._interp_row(0.5 * (start_s + end_s)))
        rows = self._rows
        inv_span = 0.5 / (end_s - start_s)
        prev_t = start_s
        prev_r = self._interp_row(start_s)
        a0 = a1 = a2 = a3 = 0.0
        for k in range(first, last):
            t = times[k]
            r = rows[k]
            w = t - prev_t
            a0 += (prev_r[0] + r[0]) * w
            a1 += (prev_r[1] + r[1]) * w
            a2 += (prev_r[2] + r[2]) * w
            a3 += (prev_r[3] + r[3]) * w
            prev_t = t
            prev_r = r
        end_r = self._interp_row(end_s)
        w = end_s - prev_t
        a0 += (prev_r[0] + end_r[0]) * w
        a1 += (prev_r[1] + end_r[1]) * w
        a2 += (prev_r[2] + end_r[2]) * w
        a3 += (prev_r[3] + end_r[3]) * w
        return DisturbanceEffects(bis=a0 * inv_span, hr=a1 * inv_span, svr=a2 * inv_span, sv=a3 * inv_span)
