"""Temporary cardiac pacing (transcutaneous and epicardial) physiology.

Capture thresholds and conscious transcutaneous tolerance follow Zoll 1985.
Metabolic acid-base capture-threshold shifts follow canine heart-block data in
Hughes 1975. Atrial-kick stroke-volume loss during VVI/VOO versus AAI/DDD pacing
across filling pressures follows Greenberg 1979. Paced cardiac-output
flattening and high-rate decline follow Ross 1965, Tweed 1972, and Hogue 1996.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from anasim.core.enums import RhythmType
from anasim.core.utils import clamp, clamp01
from anasim.patient.domain import bounded_number
from anasim.physiology.toxicity import SILENT_BLOCK

PACING_MODES = ("off", "vvi", "voo", "aai", "ddd", "doo")
PACING_ROUTES = ("transcutaneous", "epicardial")
TRANSCUTANEOUS_MODES = frozenset({"off", "vvi", "voo"})

DEMAND_MODES = frozenset({"vvi", "aai", "ddd"})
ASYNC_MODES = frozenset({"voo", "doo"})
VENTRICULAR_MODES = frozenset({"vvi", "voo"})
DUAL_CHAMBER_MODES = frozenset({"ddd", "doo"})

PACING_RATE_RANGE = (30.0, 180.0)  # bpm (Zoll 1985; Ross 1965)
TRANSCUTANEOUS_OUTPUT_RANGE_MA = (0.0, 200.0)
EPICARDIAL_OUTPUT_RANGE_MA = (0.0, 25.0)

# Base capture thresholds (Zoll 1985: transcutaneous 40-70 mA typical; epicardial 1-5 mA).
TRANSCUTANEOUS_BASE_THRESHOLD_MA = 55.0
EPICARDIAL_BASE_THRESHOLD_MA = 3.0


@dataclass(slots=True)
class PacingStatus:
    """Instantaneous pacing capture, sensing, and hemodynamic modifier summary."""

    mode: str = "off"
    route: str = "transcutaneous"
    rate_bpm: float = 70.0
    output_ma: float = 0.0
    threshold_ma: float = TRANSCUTANEOUS_BASE_THRESHOLD_MA
    delivering_spikes: bool = False
    inhibited: bool = False
    captured: bool = False
    paced_hr: float = 0.0
    capture_ratio: int = 1
    av_synchrony: bool = True
    wide_qrs: bool = False
    sv_multiplier: float = 1.0
    async_competition: bool = False
    discomfort_stress: float = 0.0  # 0-1 awake transcutaneous stimulation stress


class CardiacPacemaker:
    """Temporary external pacemaker supporting transcutaneous and epicardial modes."""

    def __init__(self, bmi: float = 24.0) -> None:
        self.bmi = max(12.0, float(bmi))
        self.mode: str = "off"
        self.route: str = "transcutaneous"
        self.rate_bpm: float = 70.0
        self.output_ma: float = 0.0
        self.status = PacingStatus()
        self._spike_elapsed_s: float = 0.0
        self._silent_latched: bool = False
        self._smoothed_discomfort: float = 0.0
        self._competition_threshold: float | None = None

    @property
    def is_on(self) -> bool:
        return self.mode != "off"

    def max_output_ma(self, route: str | None = None) -> float:
        r = self.route if route is None else route
        return EPICARDIAL_OUTPUT_RANGE_MA[1] if r == "epicardial" else TRANSCUTANEOUS_OUTPUT_RANGE_MA[1]

    def configure(
        self,
        *,
        mode: str | None = None,
        route: str | None = None,
        rate_bpm: float | None = None,
        output_ma: float | None = None,
    ) -> None:
        """Validate and update pacemaker mode, route, rate, and output current."""
        new_route = self.route
        if route is not None:
            norm_route = str(route).strip().lower()
            if norm_route not in PACING_ROUTES:
                choices = ", ".join(PACING_ROUTES)
                raise ValueError(f"Unknown pacing route {route!r}; choose one of: {choices}")
            new_route = norm_route
        new_mode = self.mode
        if mode is not None:
            norm_mode = str(mode).strip().lower()
            if norm_mode not in PACING_MODES:
                choices = ", ".join(PACING_MODES)
                raise ValueError(f"Unknown pacing mode {mode!r}; choose one of: {choices}")
            new_mode = norm_mode
        if new_route == "transcutaneous" and new_mode not in TRANSCUTANEOUS_MODES:
            if mode is not None:
                raise ValueError(
                    "Transcutaneous pacing only supports ventricular modes (off, vvi, voo)"
                )
            new_mode = "voo" if new_mode == "doo" else "vvi"
        new_rate = self.rate_bpm
        if rate_bpm is not None:
            new_rate = bounded_number("pacing rate", rate_bpm, *PACING_RATE_RANGE, unit="bpm")
        max_ma = self.max_output_ma(new_route)
        new_output = self.output_ma
        if output_ma is not None:
            new_output = bounded_number("pacing output", output_ma, 0.0, max_ma, unit="mA")
        elif new_route != self.route:
            # Clamp output current to the new route's upper limit.
            new_output = min(new_output, max_ma)
        self.route = new_route
        self.mode = new_mode
        self.rate_bpm = new_rate
        self.output_ma = new_output
        if self.mode == "off":
            self._competition_threshold = None
            self.status = PacingStatus(
                mode="off",
                route=self.route,
                rate_bpm=self.rate_bpm,
                output_ma=self.output_ma,
                threshold_ma=self.capture_threshold_ma(),
                discomfort_stress=self._smoothed_discomfort,
            )

    def capture_threshold_ma(
        self,
        *,
        ischemia: float = 0.0,
        hypoxia: float = 0.0,
        energy_failure: float = 0.0,
        hyperkalemia_block: float = 0.0,
        sodium_block: float = 0.0,
        magnesium_block: float = 0.0,
        temp_c: float = 37.0,
        base_excess: float = 0.0,
    ) -> float:
        """Myocardial capture threshold (mA); rises with ischemia, hypoxia, hyperK, hypothermia, and metabolic acid-base shifts."""
        if self.route == "epicardial":
            base = EPICARDIAL_BASE_THRESHOLD_MA
        else:
            base = TRANSCUTANEOUS_BASE_THRESHOLD_MA + 1.2 * max(0.0, self.bmi - 25.0)
        if (
            ischemia <= 0.0
            and hypoxia <= 0.0
            and energy_failure <= 0.0
            and hyperkalemia_block <= 0.0
            and sodium_block <= 0.0
            and magnesium_block <= 0.0
            and temp_c >= 34.0
            and -2.0 <= base_excess <= 2.0
        ):
            return base
        # Hughes 1975 (canine): metabolic acidosis and alkalosis (BE +-15 mEq/L) both elevate
        # ventricular capture threshold symmetrically (~+56% voltage); scaled conservatively
        # so metabolic acidemia does not double-count concurrent hyperkalemia_block.
        metabolic_shift = 0.40 * clamp01((abs(base_excess) - 2.0) / 13.0)
        mult = (
            1.0
            + 0.70 * clamp01(ischemia)
            + 0.90 * clamp01(hypoxia)
            + 1.50 * clamp01(energy_failure)
            + 1.80 * clamp01(hyperkalemia_block)
            + 1.50 * clamp01(sodium_block)
            + 0.80 * clamp01(magnesium_block)
            + 0.60 * clamp01((34.0 - temp_c) / 6.0)
            + 0.50 * clamp01((28.0 - temp_c) / 10.0)
            + metabolic_shift
        )
        return base * mult

    @staticmethod
    def max_one_to_one_rate_bpm(temp_c: float) -> float:
        """Maximal 1:1 ventricular capture rate limited by hypothermic ERP prolongation.

        Anchored to ~260 ms human ventricular ERP at 37 °C and scaled with cooling using
        porcine ventricular ERP (+47% from 38.7 to 32 °C; Kudlicka 2015) and isolated rabbit
        APD90 (136% at 31 °C, 242% at 17 °C; Dietrichs 2020) as animal extrapolations.
        """
        t = clamp(float(temp_c), 15.0, 37.0)
        erp_ms = 260.0 * (1.0 + 0.075 * max(0.0, 37.0 - t))
        return 60000.0 / erp_ms

    def evaluate(
        self,
        *,
        intrinsic_rhythm: RhythmType,
        intrinsic_hr: float,
        lap: float = 9.0,
        ischemia: float = 0.0,
        hypoxia: float = 0.0,
        energy_failure: float = 0.0,
        hyperkalemia_block: float = 0.0,
        sodium_block: float = 0.0,
        magnesium_block: float = 0.0,
        temp_c: float = 37.0,
        base_excess: float = 0.0,
        cardioplegia_arrest: bool = False,
        stimulus_tolerance: float = 1.0,
        dt: float | None = None,
    ) -> PacingStatus:
        """Evaluate sensing, capture, AV synchrony SV modifier, and transcutaneous discomfort."""
        threshold = self.capture_threshold_ma(
            ischemia=ischemia,
            hypoxia=hypoxia,
            energy_failure=energy_failure,
            hyperkalemia_block=hyperkalemia_block,
            sodium_block=sodium_block,
            magnesium_block=magnesium_block,
            temp_c=temp_c,
            base_excess=base_excess,
        )
        if self.mode == "off":
            self._silent_latched = False
            self._competition_threshold = None
            if dt is None:
                self._smoothed_discomfort = 0.0
            elif math.isfinite(dt) and dt > 0.0 and self._smoothed_discomfort > 0.0:
                self._smoothed_discomfort *= math.exp(-dt / 35.0)
                if self._smoothed_discomfort < 1e-6:
                    self._smoothed_discomfort = 0.0
            discomfort = self._smoothed_discomfort
            st = self.status
            if (
                st.mode == "off"
                and st.route == self.route
                and st.rate_bpm == self.rate_bpm
                and st.output_ma == self.output_ma
                and st.threshold_ma == threshold
                and st.discomfort_stress == discomfort
            ):
                return st
            self.status = PacingStatus(
                mode="off",
                route=self.route,
                rate_bpm=self.rate_bpm,
                output_ma=self.output_ma,
                threshold_ma=threshold,
                discomfort_stress=discomfort,
            )
            return self.status

        mode = self.mode
        max_block = max(energy_failure, hyperkalemia_block, sodium_block, magnesium_block)
        # Hysteresis prevents step-rate capture chatter near the SILENT_BLOCK threshold
        # when rate-dependent Na+-channel block (e.g., severe bupivacaine LAST) shifts with HR.
        if max_block >= SILENT_BLOCK:
            self._silent_latched = True
        elif max_block < SILENT_BLOCK - 0.04:
            self._silent_latched = False
        electrically_silent = cardioplegia_arrest or self._silent_latched
        eff_intrinsic_hr = 0.0 if (
            electrically_silent or intrinsic_rhythm in (RhythmType.ASYSTOLE, RhythmType.VFIB)
        ) else max(0.0, float(intrinsic_hr))

        max_1to1 = self.max_one_to_one_rate_bpm(temp_c)
        capture_div = max(2, math.ceil(self.rate_bpm / max_1to1)) if self.rate_bpm > max_1to1 else 1
        eff_paced_hr = self.rate_bpm / capture_div

        discomfort_blend = (
            clamp01(self._smoothed_discomfort / 0.25) if self.route == "transcutaneous" else 0.0
        )
        if self.status.captured:
            inhibit_margin = 2.0 + 3.0 * discomfort_blend
        else:
            inhibit_margin = -1e-6
        inhibited = mode in DEMAND_MODES and eff_intrinsic_hr >= self.rate_bpm + inhibit_margin
        delivering_spikes = (not inhibited) and self.output_ma > 0.0

        av_conduction_block = max(hyperkalemia_block, sodium_block, magnesium_block) >= 0.40
        can_capture_chamber = (
            not electrically_silent
            and intrinsic_rhythm not in (RhythmType.VFIB, RhythmType.VTACH, RhythmType.SVT)
            and not (
                mode == "aai"
                and (intrinsic_rhythm in (RhythmType.AFIB, RhythmType.ASYSTOLE) or av_conduction_block)
            )
        )
        suprathreshold = delivering_spikes and self.output_ma >= threshold
        # Demand modes compare effective post-ERP capture rate against intrinsic rate so
        # hypothermic 2:1 exit block never slows a faster native rhythm; asynchronous modes
        # overdrive-capture only when effective paced rate exceeds intrinsic rate.
        if mode in DEMAND_MODES:
            overrides_rate = (not inhibited) and (eff_intrinsic_hr < eff_paced_hr + inhibit_margin)
        else:
            overrides_rate = eff_paced_hr > eff_intrinsic_hr - 1e-6
        captured = bool(suprathreshold and can_capture_chamber and overrides_rate)
        # Dual-chamber DOO overdrive well above intrinsic sinus rate (at 1:1 capture)
        # suppresses competing native beats; VOO, under-driving DOO, exit-block DOO,
        # or async spikes during SVT/VTACH compete and risk R-on-T VF.
        doo_overdrive = (
            mode == "doo"
            and captured
            and capture_div == 1
            and intrinsic_rhythm in (RhythmType.SINUS, RhythmType.SINUS_BRADY)
            and eff_paced_hr >= eff_intrinsic_hr + 10.0
        )
        async_competition = bool(
            mode in ASYNC_MODES
            and suprathreshold
            and not electrically_silent
            and eff_intrinsic_hr > 0.0
            and intrinsic_rhythm not in (RhythmType.ASYSTOLE, RhythmType.VFIB)
            and not doo_overdrive
        )
        if not async_competition:
            self._competition_threshold = None

        # Greenberg 1979: losing atrial kick in VVI/VOO (or AFib) drops SV ~24% at normal
        # PCWP (<20 mmHg) and ~10% at high PCWP (>=20 mmHg); AAI and DDD/DOO preserve AV synchrony.
        av_synchrony = (
            mode not in VENTRICULAR_MODES
            and intrinsic_rhythm != RhythmType.AFIB
        )
        wide_qrs = captured and mode != "aai"
        paced_hr = eff_paced_hr if captured else 0.0
        sv_mult = 1.0
        if captured:
            if not av_synchrony:
                kick_loss = 0.24 - 0.14 * clamp01((lap - 14.0) / 10.0)
                sv_mult *= 1.0 - kick_loss
            # Ross 1965: rapid atrial/dual-chamber pacing flattens CI across 80-120 bpm
            # and reduces CI ~12-15% (SVI -53%) by ~148 bpm.
            if paced_hr > 105.0:
                excess = (paced_hr - 105.0) / 45.0
                sv_mult /= 1.0 + 0.55 * (excess ** 1.7)

        # Zoll 1985: conscious transcutaneous pacing produces skeletal-muscle discomfort
        # proportional to current output when not sedated/analgesed; smooth over a brief
        # autonomic time constant so demand sensing does not chatter step-to-step.
        raw_discomfort = 0.0
        if self.route == "transcutaneous" and delivering_spikes and self.output_ma >= 20.0:
            intensity = clamp01((self.output_ma - 20.0) / 70.0)
            raw_discomfort = intensity * clamp01(1.0 - stimulus_tolerance)
        if dt is None:
            self._smoothed_discomfort = raw_discomfort
            discomfort = raw_discomfort
        elif math.isfinite(dt) and dt > 0.0:
            tau_d = 5.0 if raw_discomfort > self._smoothed_discomfort else 35.0
            self._smoothed_discomfort += (raw_discomfort - self._smoothed_discomfort) * -math.expm1(-dt / tau_d)
            discomfort = self._smoothed_discomfort
        else:
            discomfort = self._smoothed_discomfort

        self.status = PacingStatus(
            mode=mode,
            route=self.route,
            rate_bpm=self.rate_bpm,
            output_ma=self.output_ma,
            threshold_ma=threshold,
            delivering_spikes=delivering_spikes,
            inhibited=inhibited,
            captured=captured,
            paced_hr=paced_hr,
            capture_ratio=capture_div if captured else 1,
            av_synchrony=av_synchrony,
            wide_qrs=wide_qrs,
            sv_multiplier=sv_mult,
            async_competition=async_competition,
            discomfort_stress=discomfort,
        )
        return self.status

    def step_unpaced_spike(self, dt: float) -> bool:
        """Advance free-running pacer clock for non-captured spikes on the ECG; returns True on spike."""
        if (
            not math.isfinite(dt)
            or dt <= 0.0
            or not self.status.delivering_spikes
            or self.status.captured
            or self.rate_bpm <= 0.0
        ):
            self._spike_elapsed_s = 0.0
            return False
        period = 60.0 / self.rate_bpm
        self._spike_elapsed_s += dt
        if self._spike_elapsed_s >= period:
            self._spike_elapsed_s %= period
            return True
        return False

    def spike_offsets_s(self) -> tuple[float, ...]:
        """Spike timings relative to R-peak (s) when actively capturing beats, including intermediate exit-block spikes."""
        if not self.status.captured:
            return ()
        base: tuple[float, ...]
        if self.mode == "aai":
            base = (-0.210,)
        elif self.mode in DUAL_CHAMBER_MODES and self.status.av_synchrony:
            base = (-0.230, -0.095)
        else:
            base = (-0.095,)
        ratio = max(1, self.status.capture_ratio)
        if ratio <= 1 or self.rate_bpm <= 0.0:
            return base
        pacer_period = 60.0 / self.rate_bpm
        offsets: list[float] = list(base)
        for k in range(1, ratio):
            shift = k * pacer_period
            for off in base:
                offsets.append(off + shift)
        return tuple(offsets)

    def step_competition_vf(self, dt: float, rng) -> bool:
        """Advance dt-invariant R-on-T VF hazard during competing asynchronous pacing."""
        if not self.status.async_competition or not math.isfinite(dt) or dt <= 0.0:
            self._competition_threshold = None
            return False
        if self._competition_threshold is None:
            self._competition_threshold = float(rng.exponential(1.0))
        self._competition_threshold -= 0.012 * dt
        if self._competition_threshold <= 0.0:
            self._competition_threshold = None
            return True
        return False
