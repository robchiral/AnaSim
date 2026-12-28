"""Acute and subacute cardiac tamponade (pericardial compression physiology).

Models the nonlinear J-shaped pericardial pressure-volume curve (canine data in
Holt 1960, Freeman and LeWinter 1984, and Freeman and Little 1986; human review
in Shabetai 2004), asymmetric pleural-to-pericardial pressure transmission
(baboon 0.37 negative vs 1.08 positive, modeled as 1.0; Möller 1979), three-phase
diastolic pressure equalization (Reddy 1990; Boltwood 1987; canine Fowler 1988),
alpha-adrenergic SVR compensation (canine Cogswell 1986),
spontaneous pulsus paradoxus vs positive-pressure reversal (Curtiss 1988;
Massumi 1973; Faehnrich 2003), bedside echocardiographic staging (Armstrong 1982b;
Gillam 1983; Appleton 1988; Himelman 1988), and pericardiocentesis / surgical
drainage kinetics (Madhivathanan 2020).
"""

from __future__ import annotations

import math

from anasim.core.utils import clamp, clamp01, clamp_finite
from anasim.patient.domain import bounded_number, finite_number

MAX_PERICARDIAL_VOLUME_ML = 2000.0
PERICARDIOCENTESIS_TAU_S = 7.0  # Rapid aspiration / pigtail decompression
SURGICAL_WINDOW_TAU_S = 5.0  # Open subxiphoid / sternotomy evacuation
SYMPATHETIC_ON_TAU_S = 15.0
SYMPATHETIC_OFF_TAU_S = 90.0  # Washout drives transient post-drainage rebound hypertension


class CardiacTamponadeModel:
    """Pericardial effusion volume, intrapericardial pressure, and tamponade mechanics."""

    def __init__(self, *, bsa: float = 1.8) -> None:
        bsa_val = clamp(finite_number("bsa", bsa), 0.8, 3.2)
        self.v_heart_0_ml: float = clamp(480.0 * (bsa_val / 1.8), 320.0, 680.0)
        self._scale: float = self.v_heart_0_ml / 480.0
        self.reset()

    def reset(self) -> None:
        """Reset all pericardial tamponade state back to neutral baseline."""
        self.active: bool = False  # Ongoing pericardial fluid accumulation
        self.chronic: bool = False
        self.drained: bool = False  # Continuous catheter or surgical window open
        self.surgical_window: bool = False
        self.accumulation_rate_ml_min: float = 0.0
        self.effusion_ml: float = 0.0
        self._pending_aspiration_ml: float = 0.0
        self.total_drained_ml: float = 0.0
        self._unreported_drained_ml: float = 0.0

        # Coupled cardiac-volume and pleural-transmission inputs
        self._v_heart_delta_ml: float = 0.0
        self._pit_0: float = -2.0
        self._pit_smooth: float = -2.0
        self._pit_inst: float = -2.0
        self._baseline_lap_mmhg: float = 9.0
        self._insp_depth_mean: float = 0.30
        self._ppv_active: bool = False
        self._spont_effort_active: bool = True
        self._pulsatile_ejection: bool = True
        self._last_cvp_mmhg: float = 5.0
        self._last_rap_tm_mmhg: float = 5.0
        self._last_co_loss_frac: float = 0.0
        self._last_sbp_mmhg: float = 120.0
        self._native_flow_share: float = 1.0

        # Dynamic sympathetic compensation (washes out slowly -> rebound HTN post-drainage)
        self.sympathetic_tone: float = 0.0

        # Instantaneous waveform and echo outputs (neutral when inactive)
        self.arterial_stroke_scale: float = 1.0
        self.arterial_sbp_delta_mmhg: float = 0.0
        self.pulsus_paradoxus_mmhg: float = 0.0

    @property
    def is_present(self) -> bool:
        return self.active or self.effusion_ml > 1e-4 or self.sympathetic_tone > 1e-4

    def _elastic_curve_params(self) -> tuple[float, float, float]:
        """Return (v_reserve_ml, v_ref_ml, beta) for this patient's acute or chronic pericardium."""
        if self.chronic:
            return 380.0 * self._scale, 960.0 * self._scale, 4.6
        return 40.0 * self._scale, 480.0 * self._scale, 8.6

    def volume_for_pressure_mmhg(self, target_p_mmhg: float) -> float:
        """Invert the J-shaped elastic P-V curve for this patient's pericardial scale."""
        p_t = clamp(finite_number("target pericardial pressure", target_p_mmhg), 0.0, 38.0)
        v_reserve, v_ref, beta = self._elastic_curve_params()
        if p_t <= 1e-6:
            return clamp(v_reserve - self._v_heart_delta_ml, 0.0, MAX_PERICARDIAL_VOLUME_ML)
        v_excess = (max(100.0, v_ref) / beta) * math.log1p(p_t / 0.60)
        return clamp(v_reserve + v_excess - self._v_heart_delta_ml, 0.0, MAX_PERICARDIAL_VOLUME_ML)

    @property
    def transpericardial_pressure_mmhg(self) -> float:
        """Elastic transpericardial pressure P_tperi (mmHg) from the J-shaped P-V curve."""
        if self.effusion_ml <= 1e-6:
            return 0.0
        v_reserve, v_ref, beta = self._elastic_curve_params()
        v_excess = max(0.0, self.effusion_ml + self._v_heart_delta_ml - v_reserve)
        if v_excess <= 0.0:
            return 0.0
        arg = min(4.35, beta * v_excess / max(100.0, v_ref))
        return min(38.0, 0.60 * math.expm1(arg))

    def _transmit_pleural(self, pit_mmhg: float, p_tperi: float) -> float:
        """Asymmetric pleural-to-pericardial transmission (baboon 0.37 neg / 1.08 pos, modeled as 1.00; Möller 1979)."""
        if p_tperi <= 1e-6:
            return 0.0
        d_pit = pit_mmhg - self._pit_0
        tense = clamp01(p_tperi / 7.0)
        pos_tense = clamp01(p_tperi / 2.5)
        k_neg = 1.0 - 0.63 * tense
        delta_trans = (k_neg * d_pit) if d_pit < 0.0 else (pos_tense * d_pit)
        return max(0.0, p_tperi + delta_trans)

    @property
    def pericardial_pressure_mmhg(self) -> float:
        """Mean intrapericardial pressure P_peri (mmHg) seen by the cardiac chambers."""
        p_tperi = self.transpericardial_pressure_mmhg
        if p_tperi <= 1e-6:
            return 0.0
        return self._transmit_pleural(self._pit_smooth, p_tperi)

    @property
    def diastolic_filling_keep(self) -> float:
        """Direct biventricular diastolic constraint factor (0.22-1.0) on Starling stroke volume."""
        p_peri = self.pericardial_pressure_mmhg
        if p_peri <= 4.0:
            return 1.0
        # Progressive diastolic compliance restriction calibrated with venous-return loss
        # to canine Fowler 1988 combined tamponade (CO -39% at 10, -55% at 15, -67% at 20 mmHg).
        excess = clamp01((p_peri - 4.0) / 18.0)
        return clamp(1.0 - 0.68 * (excess ** 1.05), 0.22, 1.0)

    @property
    def cvp_y_descent_scale(self) -> float:
        """CVP y-descent amplitude multiplier (1.0 normal -> 0.05 blunted/absent in tamponade)."""
        p_peri = self.pericardial_pressure_mmhg
        if p_peri <= 5.0:
            return 1.0
        return clamp(1.0 - 0.95 * clamp01((p_peri - 5.0) / 9.0), 0.05, 1.0)

    @property
    def cvp_x_descent_scale(self) -> float:
        """CVP x-descent amplitude multiplier (1.0 normal -> 1.38 prominent systolic x descent)."""
        return 1.0 + 0.38 * (1.0 - self.cvp_y_descent_scale)

    @property
    def effusion_size_cm(self) -> float:
        """Approximate bedside echocardiographic circumferential effusion thickness (cm)."""
        if self.effusion_ml <= 5.0:
            return 0.0
        # Standard echo grading: <1 cm (~50-100 mL), 1-2 cm (~100-500 mL), >2 cm (>500 mL).
        if self.effusion_ml <= 100.0:
            return 0.9 * (self.effusion_ml / 100.0)
        if self.effusion_ml <= 500.0:
            return 0.9 + 1.1 * ((self.effusion_ml - 100.0) / 400.0)
        return min(4.0, 2.0 + 1.5 * ((self.effusion_ml - 500.0) / 700.0))

    @property
    def effusion_grade(self) -> str:
        cm = self.effusion_size_cm
        if cm < 0.25:
            return "none"
        if cm < 1.0:
            return "small"
        if cm < 2.0:
            return "moderate"
        return "large"

    @property
    def ra_systolic_collapse(self) -> bool:
        """Right atrial systolic collapse (Gillam 1983: RAITI > 0.34, precedes RVDC)."""
        p_peri = self.pericardial_pressure_mmhg
        return self.effusion_ml >= 60.0 and p_peri >= 7.5 and self._last_rap_tm_mmhg <= 2.2

    @property
    def rv_diastolic_collapse(self) -> bool:
        """Early-diastolic RV free-wall collapse (Armstrong 1982b)."""
        p_peri = self.pericardial_pressure_mmhg
        return self.effusion_ml >= 75.0 and p_peri >= 10.0 and self._last_rap_tm_mmhg <= 1.6

    @property
    def ivc_plethora(self) -> bool:
        """Dilated (>2.1 cm) non-collapsing IVC (Himelman 1988; absent in low-pressure hypovolemia)."""
        return self.effusion_ml >= 60.0 and self._last_cvp_mmhg >= 11.0

    @property
    def mitral_doppler_variation_pct(self) -> float:
        """Inspiratory fall in mitral E velocity (%); >25-30% diagnostic during spontaneous breathing."""
        p_peri = self.pericardial_pressure_mmhg
        if p_peri < 8.0 or self.effusion_ml < 60.0:
            return 8.0
        equil = clamp01((p_peri - max(6.0, self._baseline_lap_mmhg - 3.0)) / 8.0)
        spont_var = 10.0 + 34.0 * clamp01((p_peri - 8.0) / 12.0) * (0.45 + 0.55 * equil)
        if self._ppv_active and not self._spont_effort_active:
            # Faehnrich 2003: PPV blunts and reverses mitral inflow variation (36% -> 16%).
            return clamp(spont_var * 0.42, 6.0, 20.0)
        return clamp(spont_var, 8.0, 48.0)

    @property
    def tricuspid_doppler_variation_pct(self) -> float:
        """Inspiratory rise in tricuspid E velocity (%); >40-60% diagnostic during spontaneous breathing."""
        p_peri = self.pericardial_pressure_mmhg
        if p_peri < 8.0 or self.effusion_ml < 60.0:
            return 14.0
        spont_var = 18.0 + 62.0 * clamp01((p_peri - 8.0) / 12.0)
        if self._ppv_active and not self._spont_effort_active:
            return clamp(spont_var * 0.35, 10.0, 28.0)
        return clamp(spont_var, 14.0, 85.0)

    def start(
        self,
        *,
        rate_ml_min: float = 12.0,
        initial_volume_ml: float = 190.0,
        chronic: bool = False,
    ) -> None:
        """Start pericardial effusion accumulation / acute tamponade."""
        rate = bounded_number("tamponade rate", rate_ml_min, 0.0, 250.0, unit="mL/min")
        init_vol = bounded_number("tamponade initial volume", initial_volume_ml, 0.0, MAX_PERICARDIAL_VOLUME_ML, unit="mL")
        if rate <= 1e-6 and init_vol <= 1e-6:
            raise ValueError("Tamponade requires a positive accumulation rate or initial volume")
        self.active = True
        self.chronic = bool(chronic)
        self.drained = False
        self.surgical_window = False
        self._pending_aspiration_ml = 0.0
        self._unreported_drained_ml = 0.0
        self.accumulation_rate_ml_min = 0.0 if rate <= 1e-6 else rate
        if self.effusion_ml < init_vol:
            self.effusion_ml = init_vol

    def stop(self) -> None:
        """Stop active pericardial fluid re-accumulation without draining existing fluid."""
        self.active = False
        self.accumulation_rate_ml_min = 0.0

    def pericardiocentesis(
        self,
        *,
        volume_ml: float = 150.0,
        continuous_drain: bool = True,
    ) -> float:
        """Order pericardiocentesis; returns newly scheduled mL (0 if already covered)."""
        vol = bounded_number("pericardiocentesis volume", volume_ml, 10.0, MAX_PERICARDIAL_VOLUME_ML, unit="mL")
        if continuous_drain:
            if self.drained:
                return 0.0
            prev_pending = min(self.effusion_ml, self._pending_aspiration_ml)
            self.drained = True
            self.active = False
            self.accumulation_rate_ml_min = 0.0
            self._pending_aspiration_ml = self.effusion_ml
            return float(max(0.0, self.effusion_ml - prev_pending))
        if self.drained:
            return 0.0
        prev_pending = min(self.effusion_ml, self._pending_aspiration_ml)
        available = max(0.0, self.effusion_ml - prev_pending)
        newly_scheduled = min(available, vol)
        self._pending_aspiration_ml = prev_pending + newly_scheduled
        return float(newly_scheduled)

    def create_surgical_window(self) -> float:
        """Perform definitive surgical pericardial drainage / window; returns newly scheduled mL."""
        was_drained = self.drained
        prev_pending = min(self.effusion_ml, self._pending_aspiration_ml)
        self.active = False
        self.accumulation_rate_ml_min = 0.0
        self.drained = True
        self.surgical_window = True
        if was_drained:
            return 0.0
        self._pending_aspiration_ml = self.effusion_ml
        return float(max(0.0, self.effusion_ml - prev_pending))

    def consume_completed_drainage(self) -> float:
        """Return and clear actual drained mL once an active drain or aspiration finishes."""
        if self._unreported_drained_ml < 1.0:
            return 0.0
        finished = (
            (self.drained and self.effusion_ml <= 1e-6)
            or (not self.drained and self._pending_aspiration_ml <= 1e-6)
        )
        if not finished:
            return 0.0
        amount = float(self._unreported_drained_ml)
        self._unreported_drained_ml = 0.0
        return amount

    def update_hemodynamic_feedback(
        self,
        *,
        cvp_mmhg: float,
        rap_tm_mmhg: float,
        co_loss_frac: float,
        sbp_mmhg: float,
        baseline_lap_mmhg: float = 9.0,
        pulsatile_ejection: bool = True,
        native_flow_share: float = 1.0,
    ) -> None:
        """Record observed hemodynamic state for echo grading and pulsus paradoxus amplitude."""
        self._last_cvp_mmhg = clamp_finite(cvp_mmhg, -5.0, 60.0, 5.0)
        self._last_rap_tm_mmhg = clamp_finite(rap_tm_mmhg, 0.0, 40.0, 5.0)
        self._last_co_loss_frac = clamp01(clamp_finite(co_loss_frac, 0.0, 1.0, 0.0))
        self._last_sbp_mmhg = clamp_finite(sbp_mmhg, 0.0, 300.0, 120.0)
        self._baseline_lap_mmhg = clamp_finite(baseline_lap_mmhg, 4.0, 35.0, 9.0)
        self._pulsatile_ejection = bool(pulsatile_ejection)
        self._native_flow_share = clamp01(native_flow_share) if math.isfinite(native_flow_share) else 1.0
        self._update_pulsus_outputs()

    def _clear_pulsus_outputs(self) -> None:
        self.pulsus_paradoxus_mmhg = 0.0
        self.arterial_stroke_scale = 1.0
        self.arterial_sbp_delta_mmhg = 0.0

    def _update_pulsus_outputs(self) -> None:
        p_peri = self.pericardial_pressure_mmhg
        if p_peri <= 5.0 or self.effusion_ml <= 20.0 or not self._pulsatile_ejection:
            self._clear_pulsus_outputs()
            return
        # Pulsus paradoxus requires biventricular equilibration and is blunted when baseline
        # LVEDP greatly exceeds P_peri (e.g. severe HFrEF; Reddy 1978).
        equil_gate = clamp01((p_peri - max(6.0, self._baseline_lap_mmhg - 5.0)) / 6.0)
        # Adapted from Curtiss 1988 Fig. 3 (0.38*(%dCO) - 0.0012*(%dCO)^2 + 8 mmHg on
        # post-drainage % CO increase), calibrated here with a +6.0 mmHg intercept on % CO loss.
        co_pct = 100.0 * self._last_co_loss_frac
        severity_ppx = max(
            0.38 * co_pct - 0.0012 * co_pct * co_pct + 6.0,
            6.0 + 1.35 * max(0.0, p_peri - 8.0),
        )
        # Positive-pressure ventilation without spontaneous effort reverses/abolishes classic PPx (Massumi 1973).
        if self._ppv_active and not self._spont_effort_active:
            self.pulsus_paradoxus_mmhg = 0.0
            d_pit_swing = clamp(self._pit_inst - self._pit_smooth, -8.0, 8.0)
            # Mild reversed pulsus paradoxus: early-inspiratory lung squeeze augments LV stroke slightly.
            rev_amp = 0.08 * clamp01((p_peri - 8.0) / 10.0) * equil_gate * self._native_flow_share
            self.arterial_stroke_scale = clamp(1.0 + rev_amp * (d_pit_swing / 2.5), 0.88, 1.14)
            self.arterial_sbp_delta_mmhg = clamp(
                4.0 * equil_gate * self._native_flow_share * (d_pit_swing / 2.5), -6.0, 6.0,
            )
            return

        if not self._spont_effort_active:
            self._clear_pulsus_outputs()
            return

        ppx_target = clamp(
            severity_ppx * equil_gate * self._native_flow_share,
            0.0,
            min(42.0, max(0.0, 0.48 * self._last_sbp_mmhg * self._native_flow_share)),
        )
        self.pulsus_paradoxus_mmhg = ppx_target
        # Zero-mean respiratory-phase modulation around the breath-averaged inspiratory depth
        # preserves full peak-to-trough pulsus paradoxus without biasing cycle-averaged MAP.
        insp_depth = clamp01((self._pit_0 - self._pit_inst) / 2.2)
        phase_exp_minus_insp = self._insp_depth_mean - insp_depth
        sbp_delta = phase_exp_minus_insp * ppx_target
        self.arterial_sbp_delta_mmhg = sbp_delta
        self.arterial_stroke_scale = clamp(1.0 + sbp_delta / max(32.0, self._last_sbp_mmhg), 0.35, 1.38)

    def step(
        self,
        dt: float,
        *,
        pit_inst: float = -2.0,
        pit_smooth: float = -2.0,
        pit_0: float = -2.0,
        ppv_active: bool = False,
        spont_effort_active: bool = True,
        mcfp_ratio: float = 1.0,
        inotropic_support: float = 1.0,
        paco2_mmhg: float = 40.0,
        circulation: float = 1.0,
        arterial_support_frac: float = 0.0,
        aortic_cross_clamp: bool = False,
    ) -> None:
        """Advance effusion accumulation/drainage, pericardial pressure, and sympathetic tone."""
        if not self.is_present and self._pending_aspiration_ml <= 1e-6:
            return
        if not math.isfinite(dt) or dt < 0.0:
            return
        dt = min(dt, 3600.0)
        self._pit_0 = clamp_finite(pit_0, -10.0, 5.0, -2.0)
        self._pit_inst = clamp_finite(pit_inst, -25.0, 45.0, self._pit_0)
        self._pit_smooth = clamp_finite(pit_smooth, -25.0, 45.0, self._pit_0)
        self._ppv_active = bool(ppv_active)
        self._spont_effort_active = bool(spont_effort_active)

        # Cardiac volume coupling inside the stiff pericardial sac (canine Holt 1960,
        # Hoit 1990, Millard 1983, and Koller 1983 hypercarbia; human Sagristà-Sauleda 2008).
        mcfp_r = clamp_finite(mcfp_ratio, 0.3, 2.5, 1.0)
        ino_s = clamp_finite(inotropic_support, 0.5, 2.0, 1.0)
        co2_v = clamp_finite(paco2_mmhg, 15.0, 120.0, 40.0)
        v_heart_base = (
            36.0 * clamp(mcfp_r - 1.0, -0.35, 0.65)
            - 26.0 * clamp(ino_s - 1.0, 0.0, 0.60)
            + 14.0 * clamp01((co2_v - 44.0) / 18.0)
        ) * self._scale
        # Sustained positive pleural pressure reduces venous return and cardiac chamber volume
        # (human Smiseth 1996: LV EDA -4/-15/-26% and net dP_peri/dP_pl ~0.52-0.62 at PEEP 5-15 cmH2O;
        # canine Kingma 1987: stronger P_tperi unloading at higher baseline tension), tapered as
        # tense fluid tamponade leaves less cardiac volume to unload (baboon Möller 1979).
        d_pit_pos = max(0.0, self._pit_smooth - self._pit_0)
        if d_pit_pos > 0.0:
            self._v_heart_delta_ml = v_heart_base
            p0 = self.transpericardial_pressure_mmhg
            heart_fill_reserve = clamp(1.0 - max(0.0, p0 - 4.0) / 8.0, 0.12, 1.0)
            unload_gate = clamp01((p0 - 1.5) / 2.5)
            d_pit_eff = 7.5 * (1.0 - math.exp(-d_pit_pos / 7.5))
            v_peep_unload = 6.0 * d_pit_eff * heart_fill_reserve * unload_gate * self._scale
            self._v_heart_delta_ml = v_heart_base - v_peep_unload
        else:
            self._v_heart_delta_ml = v_heart_base

        if dt > 0.0:
            circ = clamp_finite(circulation, 0.0, 1.0, 0.0)
            art_supp = clamp01(arterial_support_frac) if math.isfinite(arterial_support_frac) else 0.0
            insp_depth = clamp01((self._pit_0 - self._pit_inst) / 2.2)
            self._insp_depth_mean += (insp_depth - self._insp_depth_mean) * (-math.expm1(-dt / 12.0))
            substeps = max(1, math.ceil(dt / 0.5))
            sub_dt = dt / substeps
            for _ in range(substeps):
                if self.active and self.accumulation_rate_ml_min > 0.0 and not self.drained and not aortic_cross_clamp:
                    p_now = self.transpericardial_pressure_mmhg
                    head_keep = clamp(1.0 - p_now / 42.0, 0.15, 1.0)
                    eff_circ = circ
                    add_ml = self.accumulation_rate_ml_min * (sub_dt / 60.0) * head_keep * eff_circ
                    self.effusion_ml = min(MAX_PERICARDIAL_VOLUME_ML, self.effusion_ml + add_ml)

                if self.drained and self.effusion_ml > 0.0:
                    prev_eff = self.effusion_ml
                    tau_drain = SURGICAL_WINDOW_TAU_S if self.surgical_window else PERICARDIOCENTESIS_TAU_S
                    self.effusion_ml *= math.exp(-sub_dt / tau_drain)
                    if self.effusion_ml < 0.25:
                        self.effusion_ml = 0.0
                        self._pending_aspiration_ml = 0.0
                    removed_now = max(0.0, prev_eff - self.effusion_ml)
                    self._pending_aspiration_ml = max(0.0, self._pending_aspiration_ml - removed_now)
                    self.total_drained_ml += removed_now
                    self._unreported_drained_ml += removed_now
                elif self._pending_aspiration_ml > 1e-4 and self.effusion_ml > 0.0:
                    frac = -math.expm1(-sub_dt / PERICARDIOCENTESIS_TAU_S)
                    removed_now = min(self.effusion_ml, self._pending_aspiration_ml * frac)
                    if self._pending_aspiration_ml - removed_now < 0.1:
                        removed_now = min(self.effusion_ml, self._pending_aspiration_ml)
                    self.effusion_ml = max(0.0, self.effusion_ml - removed_now)
                    self._pending_aspiration_ml = max(0.0, self._pending_aspiration_ml - removed_now)
                    if self._pending_aspiration_ml < 1e-6 or self.effusion_ml <= 1e-6:
                        self._pending_aspiration_ml = 0.0
                    self.total_drained_ml += removed_now
                    self._unreported_drained_ml += removed_now

                p_peri_now = self.pericardial_pressure_mmhg
                symp_target = (
                    clamp01((p_peri_now - 6.0) / 14.0)
                    * clamp01(circ / 0.10)
                    * (1.0 - art_supp)
                )
                tau_symp = SYMPATHETIC_ON_TAU_S if symp_target >= self.sympathetic_tone else SYMPATHETIC_OFF_TAU_S
                self.sympathetic_tone += (symp_target - self.sympathetic_tone) * (-math.expm1(-sub_dt / tau_symp))
                if symp_target == 0.0 and self.sympathetic_tone < 1e-4:
                    self.sympathetic_tone = 0.0

        self._update_pulsus_outputs()
