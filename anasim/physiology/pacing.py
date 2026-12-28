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
from anasim.core.utils import clamp, clamp01, clamp_finite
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
    afib_tracked: bool = False
    discomfort_stress: float = 0.0  # 0-1 awake transcutaneous stimulation stress


class CardiacPacemaker:
    """Temporary external pacemaker supporting transcutaneous and epicardial modes."""

    def __init__(self, bmi: float = 24.0) -> None:
        if isinstance(bmi, bool):
            raise ValueError("bmi must be a number, not a boolean")
        self.bmi = clamp_finite(float(bmi), 12.0, 80.0, 24.0)
        self.mode: str = "off"
        self.route: str = "transcutaneous"
        self.rate_bpm: float = 70.0
        self.output_ma: float = 0.0
        # Reade 2007 (Parts 1 & 2): temporary epicardial DDD lacks automatic mode
        # switch and tracks AFib up to the upper tracking rate (default 130 bpm).
        self.upper_tracking_rate_bpm: float = 130.0
        self.status = PacingStatus()
        self._spike_elapsed_s: float = 0.0
        self._unpaced_rate_bpm: float = 70.0
        self._silent_latched: bool = False
        self._smoothed_discomfort: float = 0.0
        self._smoothed_sv_mult: float = 1.0
        self._sv_transition_active: bool = False
        self._last_intrinsic_rhythm: RhythmType | None = None
        self._competition_threshold: float | None = None
        self._competition_vulnerability: float = 0.0
        self._last_off_threshold_key: tuple[object, ...] | None = None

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
        upper_tracking_rate_bpm: float | None = None,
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
            new_output = min(new_output, max_ma)
        new_utr = self.upper_tracking_rate_bpm
        if upper_tracking_rate_bpm is not None:
            new_utr = bounded_number(
                "upper tracking rate", upper_tracking_rate_bpm, 80.0, 180.0, unit="bpm",
            )
        self.upper_tracking_rate_bpm = new_utr
        self.route = new_route
        self.mode = new_mode
        self.rate_bpm = new_rate
        self.output_ma = new_output
        self._unpaced_rate_bpm = new_rate
        self._last_off_threshold_key = None
        if self.mode == "off":
            self._competition_threshold = None
            self._competition_vulnerability = 0.0
            self.status = PacingStatus(
                mode="off",
                route=self.route,
                rate_bpm=self.rate_bpm,
                output_ma=self.output_ma,
                threshold_ma=self.capture_threshold_ma(),
                sv_multiplier=self._smoothed_sv_mult,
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
        if math.isfinite(
            ischemia
            + hypoxia
            + energy_failure
            + hyperkalemia_block
            + sodium_block
            + magnesium_block
            + temp_c
            + base_excess
        ):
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
            isch = clamp01(ischemia)
            hyp = clamp01(hypoxia)
            ef = clamp01(energy_failure)
            hk = clamp01(hyperkalemia_block)
            sb = clamp01(sodium_block)
            mg = clamp01(magnesium_block)
            t_c = float(temp_c)
            be = float(base_excess)
        else:
            isch = clamp01(ischemia) if math.isfinite(ischemia) else (1.0 if ischemia > 0.0 else 0.0)
            hyp = clamp01(hypoxia) if math.isfinite(hypoxia) else (1.0 if hypoxia > 0.0 else 0.0)
            ef = clamp01(energy_failure) if math.isfinite(energy_failure) else (1.0 if energy_failure > 0.0 else 0.0)
            hk = clamp01(hyperkalemia_block) if math.isfinite(hyperkalemia_block) else (1.0 if hyperkalemia_block > 0.0 else 0.0)
            sb = clamp01(sodium_block) if math.isfinite(sodium_block) else (1.0 if sodium_block > 0.0 else 0.0)
            mg = clamp01(magnesium_block) if math.isfinite(magnesium_block) else (1.0 if magnesium_block > 0.0 else 0.0)
            t_c = clamp_finite(float(temp_c), 15.0, 42.0, 37.0)
            be = float(base_excess) if math.isfinite(base_excess) else (100.0 if (be_val := float(base_excess)) == math.inf or be_val == -math.inf else 0.0)
            if (
                isch <= 0.0
                and hyp <= 0.0
                and ef <= 0.0
                and hk <= 0.0
                and sb <= 0.0
                and mg <= 0.0
                and t_c >= 34.0
                and -2.0 <= be <= 2.0
            ):
                return base
        # Hughes 1975 (canine): metabolic acidosis and alkalosis (BE +-15 mEq/L) both elevate
        # ventricular capture threshold symmetrically (~+56% voltage); scaled conservatively
        # so metabolic acidemia does not double-count concurrent hyperkalemia_block.
        metabolic_shift = 0.40 * clamp01((abs(be) - 2.0) / 13.0)
        mult = (
            1.0
            + 0.70 * isch
            + 0.90 * hyp
            + 1.50 * ef
            + 1.80 * hk
            + 1.50 * sb
            + 0.80 * mg
            + 0.60 * clamp01((34.0 - t_c) / 6.0)
            + 0.50 * clamp01((28.0 - t_c) / 10.0)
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
        t = clamp_finite(float(temp_c), 15.0, 37.0, 37.0)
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
        adenosine_av_block: float = 0.0,
        temp_c: float = 37.0,
        base_excess: float = 0.0,
        cardioplegia_arrest: bool = False,
        stimulus_tolerance: float = 1.0,
        unpaced_sv_mult: float = 1.0,
        stiff_lv_atrial_kick: bool = False,
        dt: float | None = None,
    ) -> PacingStatus:
        """Evaluate sensing, capture, AV synchrony SV modifier, and transcutaneous discomfort."""
        base_sv = clamp_finite(float(unpaced_sv_mult), 0.1, 1.5, 1.0)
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
        rhythm_changed_to_arrhythmia = (
            self._last_intrinsic_rhythm is not None
            and intrinsic_rhythm != self._last_intrinsic_rhythm
            and intrinsic_rhythm in (
                RhythmType.VTACH, RhythmType.SVT, RhythmType.AFIB, RhythmType.VFIB, RhythmType.ASYSTOLE,
            )
        )
        if self.mode == "off":
            self._silent_latched = False
            self._competition_threshold = None
            if rhythm_changed_to_arrhythmia:
                self._smoothed_sv_mult = base_sv
                self._sv_transition_active = False
            if dt is None:
                self._smoothed_discomfort = 0.0
                self._smoothed_sv_mult = base_sv
                self._sv_transition_active = False
            elif math.isfinite(dt) and dt > 0.0:
                if self._smoothed_discomfort > 0.0:
                    self._smoothed_discomfort *= math.exp(-dt / 35.0)
                    if self._smoothed_discomfort < 1e-6:
                        self._smoothed_discomfort = 0.0
                if self._sv_transition_active:
                    self._smoothed_sv_mult += (base_sv - self._smoothed_sv_mult) * -math.expm1(-dt / 2.5)
                    if abs(base_sv - self._smoothed_sv_mult) < 1e-6:
                        self._smoothed_sv_mult = base_sv
                        self._sv_transition_active = False
                else:
                    self._smoothed_sv_mult = base_sv
            elif not self._sv_transition_active:
                self._smoothed_sv_mult = base_sv
            self._last_intrinsic_rhythm = intrinsic_rhythm
            discomfort = self._smoothed_discomfort
            st = self.status
            if st.mode == "off":
                st.route = self.route
                st.rate_bpm = self.rate_bpm
                st.output_ma = self.output_ma
                st.threshold_ma = threshold
                st.discomfort_stress = discomfort
                st.sv_multiplier = self._smoothed_sv_mult
                return st
            self.status = PacingStatus(
                mode="off",
                route=self.route,
                rate_bpm=self.rate_bpm,
                output_ma=self.output_ma,
                threshold_ma=threshold,
                discomfort_stress=discomfort,
                sv_multiplier=self._smoothed_sv_mult,
            )
            return self.status

        mode = self.mode
        if math.isfinite(
            ischemia + hypoxia + energy_failure + hyperkalemia_block + sodium_block + magnesium_block + lap + stimulus_tolerance
        ):
            isch = clamp01(ischemia)
            hyp = clamp01(hypoxia)
            ef = clamp01(energy_failure)
            hk = clamp01(hyperkalemia_block)
            sb = clamp01(sodium_block)
            mg = clamp01(magnesium_block)
            lap_safe = float(lap)
            tol_safe = clamp01(stimulus_tolerance)
        else:
            isch = clamp_finite(float(ischemia), 0.0, 1.0, 0.0)
            hyp = clamp_finite(float(hypoxia), 0.0, 1.0, 0.0)
            ef = clamp_finite(float(energy_failure), 0.0, 1.0, 0.0)
            hk = clamp_finite(float(hyperkalemia_block), 0.0, 1.0, 0.0)
            sb = clamp_finite(float(sodium_block), 0.0, 1.0, 0.0)
            mg = clamp_finite(float(magnesium_block), 0.0, 1.0, 0.0)
            lap_safe = clamp_finite(float(lap), 0.0, 100.0, 9.0)
            tol_safe = clamp_finite(float(stimulus_tolerance), 0.0, 1.0, 1.0)
        self._competition_vulnerability = max(isch, hyp, hk, sb, mg)
        max_block = max(ef, hk, sb, mg)
        # Hysteresis prevents step-rate capture chatter near the SILENT_BLOCK threshold
        # when rate-dependent Na+-channel block (e.g., severe bupivacaine LAST) shifts with HR.
        if max_block >= SILENT_BLOCK:
            self._silent_latched = True
        elif max_block < SILENT_BLOCK - 0.03:
            self._silent_latched = False
        electrically_silent = cardioplegia_arrest or self._silent_latched
        if electrically_silent or intrinsic_rhythm in (RhythmType.ASYSTOLE, RhythmType.VFIB):
            eff_intrinsic_hr = 0.0
        elif not math.isfinite(intrinsic_hr):
            # Non-finite intrinsic rate on an organized rhythm inhibits demand firing safely.
            eff_intrinsic_hr = math.inf
        else:
            eff_intrinsic_hr = max(0.0, float(intrinsic_hr))

        max_1to1 = self.max_one_to_one_rate_bpm(temp_c)
        capture_div = max(2, math.ceil(self.rate_bpm / max_1to1)) if self.rate_bpm > max_1to1 else 1
        eff_paced_hr = self.rate_bpm / capture_div

        adeno_av = clamp_finite(float(adenosine_av_block), 0.0, 1.0, 0.0) if adenosine_av_block else 0.0
        av_conduction_block = max(hk, sb, mg, ef, adeno_av) >= 0.40
        atrial_standstill = hk >= 0.55
        av_synchrony = (
            mode not in VENTRICULAR_MODES
            and intrinsic_rhythm not in (RhythmType.AFIB, RhythmType.SVT)
            and not atrial_standstill
        )
        discomfort_blend = (
            clamp01(self._smoothed_discomfort / 0.25) if self.route == "transcutaneous" else 0.0
        )
        if self.status.captured:
            inhibit_margin = 2.0 + 3.0 * discomfort_blend
        else:
            inhibit_margin = -1e-6
        # Reade 2007 Part 2: temporary epicardial DDD generators lack automatic mode switch,
        # so atrial fibrillation is sensed on the atrial lead and tracked up to the UTR,
        # except when severe hyperkalemic atrial standstill eliminates atrial electrical activity.
        afib_tracked = bool(
            mode == "ddd"
            and intrinsic_rhythm == RhythmType.AFIB
            and not electrically_silent
            and not atrial_standstill
        )
        if afib_tracked:
            utr_target = max(self.rate_bpm, self.upper_tracking_rate_bpm)
            if utr_target > max_1to1:
                capture_div = max(2, math.ceil(utr_target / max_1to1))
                eff_paced_hr = min(utr_target / capture_div, max_1to1)
            else:
                capture_div = 1
                eff_paced_hr = utr_target
            self._unpaced_rate_bpm = utr_target
        else:
            utr_target = self.rate_bpm
            self._unpaced_rate_bpm = self.rate_bpm
        inhibited = (
            mode in DEMAND_MODES
            and not afib_tracked
            and eff_intrinsic_hr >= self.rate_bpm + inhibit_margin
        ) or (
            afib_tracked and eff_intrinsic_hr >= utr_target + inhibit_margin
        )
        delivering_spikes = (not inhibited) and self.output_ma > 0.0

        can_capture_chamber = (
            not electrically_silent
            and intrinsic_rhythm not in (RhythmType.VFIB, RhythmType.VTACH)
            and not (intrinsic_rhythm == RhythmType.SVT and eff_intrinsic_hr > 0.0)
            and not (
                mode == "aai"
                and (
                    intrinsic_rhythm in (RhythmType.AFIB, RhythmType.ASYSTOLE, RhythmType.SVT)
                    or av_conduction_block
                    or atrial_standstill
                )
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
        # Dual-chamber DOO overdrive well above intrinsic sinus rate (at 1:1 capture with
        # excitable atria) suppresses competing native beats; VOO, under-driving DOO,
        # exit-block DOO, atrial standstill, or async spikes during SVT/VTACH compete.
        doo_overdrive = (
            mode == "doo"
            and captured
            and capture_div == 1
            and not atrial_standstill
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
        # PCWP (<20 mmHg) and ~10% at high PCWP (>=20 mmHg) in dilated/compliant hearts;
        # concentric LVH in severe AS remains strongly atrial-kick dependent (Burup Kristensen 2012;
        # Tashiro 2014). AAI and DDD/DOO preserve AV synchrony.
        wide_qrs = captured and mode != "aai"
        paced_hr = eff_paced_hr if captured else 0.0
        if captured:
            target_sv_mult = 1.0
            if not av_synchrony:
                if stiff_lv_atrial_kick:
                    kick_loss = 0.28
                else:
                    kick_loss = 0.24 - 0.14 * clamp01((lap_safe - 14.0) / 10.0)
                target_sv_mult *= 1.0 - kick_loss
            # Ross 1965: rapid atrial/dual-chamber pacing flattens CI across 80-120 bpm
            # and reduces CI ~12-15% (SVI -53%) by ~148 bpm.
            if paced_hr > 105.0:
                excess = (paced_hr - 105.0) / 45.0
                target_sv_mult /= 1.0 + 0.55 * (excess ** 1.7)
            if intrinsic_rhythm == RhythmType.AFIB and paced_hr >= eff_intrinsic_hr - 1e-6:
                cap_hr = max(105.0, eff_intrinsic_hr)
                rate_cap = cap_hr / paced_hr if paced_hr > cap_hr else 1.0
                target_sv_mult = min(target_sv_mult, base_sv * rate_cap)
            if not self._sv_transition_active:
                self._smoothed_sv_mult = (
                    target_sv_mult
                    if (eff_intrinsic_hr <= 0.0 or intrinsic_rhythm in (RhythmType.ASYSTOLE, RhythmType.VFIB))
                    else base_sv
                )
                self._sv_transition_active = True
        else:
            target_sv_mult = base_sv
            if rhythm_changed_to_arrhythmia:
                self._smoothed_sv_mult = base_sv
                self._sv_transition_active = False
        if dt is None:
            self._smoothed_sv_mult = target_sv_mult
            self._sv_transition_active = captured
        elif math.isfinite(dt) and dt > 0.0:
            if self._sv_transition_active:
                self._smoothed_sv_mult += (target_sv_mult - self._smoothed_sv_mult) * -math.expm1(-dt / 2.5)
                if not captured and abs(target_sv_mult - self._smoothed_sv_mult) < 1e-6:
                    self._smoothed_sv_mult = target_sv_mult
                    self._sv_transition_active = False
            else:
                self._smoothed_sv_mult = target_sv_mult
        elif not self._sv_transition_active:
            self._smoothed_sv_mult = target_sv_mult
        self._last_intrinsic_rhythm = intrinsic_rhythm
        sv_mult = self._smoothed_sv_mult

        # Zoll 1985: conscious transcutaneous pacing produces skeletal-muscle discomfort
        # proportional to current output when not sedated/analgesed; smooth over a brief
        # autonomic time constant so demand sensing does not chatter step-to-step.
        raw_discomfort = 0.0
        if self.route == "transcutaneous" and delivering_spikes and self.output_ma >= 20.0:
            intensity = clamp01((self.output_ma - 20.0) / 70.0)
            raw_discomfort = intensity * clamp01(1.0 - tol_safe)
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
            afib_tracked=bool(afib_tracked and captured),
            discomfort_stress=discomfort,
        )
        return self.status

    def step_unpaced_spikes(self, dt: float) -> int:
        """Advance free-running pacer clock for non-captured spikes; returns count of spikes emitted."""
        if not math.isfinite(dt) or dt <= 0.0:
            return 0
        unpaced_rate = self._unpaced_rate_bpm if self._unpaced_rate_bpm > 0.0 else self.rate_bpm
        if (
            not self.status.delivering_spikes
            or self.status.captured
            or unpaced_rate <= 0.0
        ):
            self._spike_elapsed_s = 0.0
            return 0
        period = 60.0 / unpaced_rate
        self._spike_elapsed_s += dt
        eps = 1e-9 * max(1.0, period)
        if self._spike_elapsed_s + eps >= period:
            count = int((self._spike_elapsed_s + eps) // period)
            self._spike_elapsed_s = max(0.0, self._spike_elapsed_s - count * period)
            return count
        return 0

    def step_unpaced_spike(self, dt: float) -> bool:
        """Advance free-running pacer clock for non-captured spikes on the ECG; returns True on spike."""
        return self.step_unpaced_spikes(dt) > 0

    @property
    def atrial_capture(self) -> bool:
        """Whether captured beats are atrially paced (AAI, or dual chamber with AV synchrony)."""
        return self.status.captured and (
            self.mode == "aai" or (self.mode in DUAL_CHAMBER_MODES and self.status.av_synchrony)
        )

    def spike_offsets_s(self) -> tuple[float, ...]:
        """Spike timings relative to R-peak (s) when actively capturing beats, including intermediate exit-block spikes."""
        if not self.status.captured:
            return ()
        base: tuple[float, ...]
        if self.mode == "aai":
            base = (-0.210,)
        elif self.atrial_capture:
            base = (-0.230, -0.095)
        else:
            base = (-0.095,)
        ratio = max(1, self.status.capture_ratio)
        pace_rate = self._unpaced_rate_bpm if self._unpaced_rate_bpm > 0.0 else self.rate_bpm
        if ratio <= 1 or pace_rate <= 0.0:
            return base
        pacer_period = 60.0 / pace_rate
        offsets: list[float] = list(base)
        for k in range(1, ratio):
            shift = k * pacer_period
            for off in base:
                offsets.append(off + shift)
        return tuple(offsets)

    def step_competition_vf(
        self,
        dt: float,
        rng,
        *,
        vulnerability: float | None = None,
    ) -> bool:
        """Advance dt-invariant R-on-T VF hazard during competing asynchronous pacing.

        Crossley 2011 (HRS/ASA Expert Consensus) notes that competing asynchronous
        pacing can rarely provoke ventricular arrhythmia, with greatest risk in
        myocardial ischemia. AnaSim calibrates a small 0.0001/s baseline hazard
        that ramps up under ischemia, hypoxia, hyperkalemia, or Na+-channel toxicity.
        """
        if not math.isfinite(dt) or dt <= 0.0:
            return False
        if not self.status.async_competition:
            self._competition_threshold = None
            return False
        vuln = (
            clamp01(vulnerability)
            if (vulnerability is not None and math.isfinite(vulnerability))
            else self._competition_vulnerability
        )
        hazard_per_s = 0.0001 + 0.0149 * (vuln ** 1.2)
        if self._competition_threshold is None:
            exp_fn = getattr(rng, "exponential", None)
            if callable(exp_fn):
                self._competition_threshold = float(exp_fn(1.0))
            else:
                u = clamp(float(rng.random()), 1e-12, 1.0 - 1e-12)
                self._competition_threshold = -math.log(1.0 - u)
        self._competition_threshold -= hazard_per_s * dt
        if self._competition_threshold <= 0.0:
            self._competition_threshold = None
            return True
        return False
