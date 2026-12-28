"""Massive pulmonary thromboembolism (PE) and venous air embolism (VAE).

Pulmonary thromboembolism obstruction thresholds and parallel alveolar dead
space are informed by McIntyre and Sasahara 1971 (angiographic obstruction vs
mPAP/RAP in men without prior cardiopulmonary disease) and Eriksson 1989
(synchronous dead space widens PaCO2-EtCO2 without increasing capnogram phase
III slope). Venous air embolism lethal volume, N2O bubble expansion
(1 / max(0.24, 1 - 0.94 * F_A_N2O)), 100% O2 nitrogen washout, Durant
positioning, and multiorifice CVC aspiration are calibrated from Mirski 2007
and Munson and Merrick 1966 (rabbit lethal air dose under 72-76% N2O).
"""

from __future__ import annotations

import math

from anasim.core.utils import clamp, clamp01, clamp_finite
from anasim.patient.domain import finite_number

PE_ONSET_TAU_S = 25.0
# Calibrated to Dalla-Volta 1992 (PAIMS 2) and Meneveau 1998: systemic alteplase
# (100 mg over 2 h) achieves ~89% of its 2 h TPR reduction (-34% of -38%) within
# the first hour with ~29 +/- 13% (SD) residual perfusion-scan defect at 36-48 h
# (effective tau ~18-20 min under PE hypoperfusion), whereas heparin alone yields
# minimal acute dissolution.
PE_THROMBOLYSIS_TAU_S = 720.0
PE_HEPARIN_LYSIS_TAU_S = 14400.0
PE_RESIDUAL_AFTER_LYSIS = 0.18
# Surgical hemorrhage amplification from systemic thrombolysis (calibrated from Marti 2015 OR 2.91).
THROMBOLYSIS_BLEED_MULTIPLIER = 0.65

VAE_N2O_TAU_S = 20.0
VAE_ASPIRATE_FRACTION = 0.45  # Multiorifice right-atrial catheter range 30-60% (Mirski 2007)
# Calibrated partial RVOT air-lock relief for traditional Durant positioning
# (Mirski 2007 notes mixed/negative hemodynamic evidence in canine studies).
VAE_DURANT_RELIEF_MULT = 0.78


class PulmonaryEmbolismModel:
    """Combined model for massive PE and venous air embolism (VAE)."""

    def __init__(self, reference_weight_kg: float = 70.0) -> None:
        if isinstance(reference_weight_kg, bool) or not math.isfinite(float(reference_weight_kg)) or float(reference_weight_kg) <= 0.0:
            raise ValueError("reference_weight_kg must be finite and positive")
        # Scale central RV/PA air capacity with lean/reference weight rather than adipose mass.
        self.weight_kg = clamp(float(reference_weight_kg), 40.0, 110.0)
        # PE state
        self.pe_active: bool = False
        self.pe_target_obstruction: float = 0.0
        self.pe_obstruction: float = 0.0
        self.thrombolysis_active: bool = False
        self._pending_thrombolysis: bool = False
        self._thrombolysis_deferred_immature: bool = False
        self._thrombolysis_delivery: float = 0.0
        self._pe_reducing_to_target: bool = False
        self._thrombolysis_bleed_level: float = 0.0
        self._pending_thrombolysis_bleed: float = 0.0
        # VAE state
        self.vae_active: bool = False
        self.vae_entrainment_ml_min: float = 0.0
        self.vae_air_ml: float = 0.0
        self._pending_vae_bolus_ml: float = 0.0
        self._vae_distal_ml: float = 0.0
        self._vae_aspirate_cooldown_s: float = 0.0
        self.vae_n2o_factor: float = 1.0
        self._durant_active: bool = False
        self._last_position: str = "supine"

    @property
    def thrombolysis_level(self) -> float:
        """Circulating systemic thrombolytic activity (0-1), driving fibrinogenolysis and bleeding."""
        return clamp01(self._thrombolysis_bleed_level)

    @property
    def thrombolysis_bleeding_multiplier(self) -> float:
        """Surgical hemorrhage amplification from systemic thrombolysis (calibrated from Marti 2015 OR 2.91)."""
        return 1.0 + THROMBOLYSIS_BLEED_MULTIPLIER * clamp01(self._thrombolysis_bleed_level)

    @property
    def vae_effective_ml(self) -> float:
        """Effective intravascular gas volume after N2O bubble expansion (Munson and Merrick 1966)."""
        return self.vae_air_ml * self.vae_n2o_factor

    @property
    def vae_obstruction(self) -> float:
        """Effective pulmonary vascular / RVOT obstruction from intravascular air (0-0.90).

        Durant left-lateral positioning relieves only the proximal right-atrial / RVOT
        air-lock fraction; air already lodged distally in the pulmonary microvasculature
        remains unaffected (Mirski 2007).
        """
        if self.vae_air_ml <= 1e-4:
            return 0.0
        # Mirski 2007: ~3-5 mL/kg (~200-300 mL adult) causes severe RV air-lock / arrest.
        ref_lethal_ml = 3.5 * self.weight_kg
        distal_ml = clamp(self._vae_distal_ml, 0.0, self.vae_air_ml)
        proximal_ml = max(0.0, self.vae_air_ml - distal_ml)
        pos_mult = VAE_DURANT_RELIEF_MULT if self._durant_active else 1.0
        eff_weighted_ml = (proximal_ml * pos_mult + distal_ml) * self.vae_n2o_factor
        return clamp((eff_weighted_ml / ref_lethal_ml) * 0.92, 0.0, 0.90)

    @property
    def total_obstruction(self) -> float:
        """Combined pulmonary vascular obstruction from PE and VAE (0-0.90)."""
        if self.pe_obstruction <= 0.0 and self.vae_air_ml <= 1e-4:
            return 0.0
        pe = clamp(self.pe_obstruction, 0.0, 0.88)
        vae = self.vae_obstruction
        if pe <= 0.0 and vae <= 0.0:
            return 0.0
        return clamp(1.0 - (1.0 - pe) * (1.0 - vae), 0.0, 0.90)

    @property
    def pvr_factor(self) -> float:
        """Calibrated PVR multiplier (1.0-11.0); sharp rise above 25-40% obstruction (McIntyre and Sasahara 1971)."""
        obs = self.total_obstruction
        if obs <= 0.0:
            return 1.0
        excess = max(0.0, obs - 0.25)
        return clamp(1.0 + 1.5 * obs + 16.0 * (excess ** 1.8), 1.0, 11.0)

    @property
    def alveolar_deadspace(self) -> float:
        """Synchronous parallel alveolar dead space fraction (0-0.76; Eriksson 1989)."""
        obs = self.total_obstruction
        if obs <= 0.0:
            return 0.0
        return clamp(0.82 * obs, 0.0, 0.76)

    @property
    def extra_shunt(self) -> float:
        """Reflex V/Q redistribution and microvascular edema shunt (0-0.30)."""
        obs = self.total_obstruction
        if obs <= 0.0:
            return 0.0
        return clamp(0.32 * (obs ** 1.3), 0.0, 0.30)

    def start_pe(self, obstruction: float = 0.60) -> None:
        """Trigger acute pulmonary thromboembolism (obstruction 0.15-0.85)."""
        obs = clamp(finite_number("PE obstruction", obstruction), 0.15, 0.85)
        self.pe_active = True
        self.thrombolysis_active = False
        self._pending_thrombolysis = False
        self._thrombolysis_deferred_immature = False
        self._thrombolysis_delivery = 0.0
        self._pe_reducing_to_target = obs < self.pe_obstruction
        self.pe_target_obstruction = obs

    def stop_pe(self) -> None:
        """Clear PE event and resolve clot."""
        self.pe_active = False
        self.thrombolysis_active = False
        self._pending_thrombolysis = False
        self._thrombolysis_deferred_immature = False
        self._thrombolysis_delivery = 0.0
        self._pe_reducing_to_target = False
        self._thrombolysis_bleed_level = 0.0
        self._pending_thrombolysis_bleed = 0.0
        self.pe_target_obstruction = 0.0
        self.pe_obstruction = 0.0

    def give_thrombolysis(
        self, *, circulation: float = 1.0, pulmonary_circulation: float | None = None,
    ) -> None:
        """Administer systemic thrombolysis (e.g. alteplase), accelerating PE clot lysis."""
        circ = clamp_finite(circulation, 0.0, 1.0, 0.0)
        pulm_circ = circ if pulmonary_circulation is None else clamp_finite(pulmonary_circulation, 0.0, 1.0, 0.0)
        if circ > 0.0:
            self._thrombolysis_bleed_level = max(self._thrombolysis_bleed_level, circ)
            self._pending_thrombolysis_bleed = max(self._pending_thrombolysis_bleed, 1.0 - circ)
        else:
            self._pending_thrombolysis_bleed = 1.0
        if self.pe_obstruction > 0.0 or self.pe_active:
            est_thresh = max(0.01, min(0.04, 0.5 * self.pe_target_obstruction)) if self.pe_active else 0.0
            self._thrombolysis_delivery = max(self._thrombolysis_delivery, pulm_circ)
            if pulm_circ >= 0.05 and self.pe_obstruction >= est_thresh:
                self.thrombolysis_active = True
                self._pending_thrombolysis = False
                self._thrombolysis_deferred_immature = False
                self.pe_target_obstruction = min(0.5 * self.pe_obstruction, PE_RESIDUAL_AFTER_LYSIS)
            else:
                # Defer clot-target reduction until pulmonary flow delivers thrombolytic and clot establishes.
                self._pending_thrombolysis = True
                if self.pe_active and self.pe_obstruction < est_thresh:
                    self._thrombolysis_deferred_immature = True

    def start_vae(
        self,
        rate_ml_min: float = 55.0,
        *,
        initial_bolus_ml: float = 45.0,
        pulmonary_circulation: float = 1.0,
    ) -> None:
        """Start continuous surgical venous air entrainment with an optional initial bolus."""
        rate = clamp(finite_number("VAE entrainment rate", rate_ml_min), 0.0, 300.0)
        bolus = finite_number("VAE initial bolus", initial_bolus_ml)
        if bolus < 0.0:
            raise ValueError("VAE initial bolus must be non-negative")
        pulm_circ = clamp_finite(pulmonary_circulation, 0.0, 1.0, 0.0)
        if self.vae_air_ml <= 1e-4:
            self.vae_n2o_factor = 1.0
        self.vae_active = True
        self.vae_entrainment_ml_min = rate
        if bolus > 0.0:
            imm = bolus * pulm_circ
            deferred = bolus - imm
            if imm > 0.0:
                self.vae_air_ml = clamp(self.vae_air_ml + imm, 0.0, 600.0)
            if deferred > 0.0:
                self._pending_vae_bolus_ml = clamp(self._pending_vae_bolus_ml + deferred, 0.0, 600.0)

    def stop_vae(self) -> None:
        """Stop surgical venous air entrainment (surgeon floods field / lowers surgical site)."""
        self.vae_active = False
        self.vae_entrainment_ml_min = 0.0
        self._pending_vae_bolus_ml = 0.0

    def clear_vae(self) -> None:
        """Clear all intravascular air immediately."""
        self.vae_active = False
        self.vae_entrainment_ml_min = 0.0
        self.vae_air_ml = 0.0
        self._pending_vae_bolus_ml = 0.0
        self._vae_distal_ml = 0.0
        self._vae_aspirate_cooldown_s = 0.0
        self.vae_n2o_factor = 1.0

    def aspirate_vae(self) -> float:
        """Aspirate right-atrial air via multiorifice CVC; returns mL of air removed."""
        if self._vae_aspirate_cooldown_s > 0.0 or self.vae_air_ml <= 0.1:
            return 0.0
        aspirable_ml = max(0.0, self.vae_air_ml - self._vae_distal_ml)
        if aspirable_ml <= 0.1:
            return 0.0
        removed = aspirable_ml * VAE_ASPIRATE_FRACTION
        self.vae_air_ml = max(0.0, self.vae_air_ml - removed)
        # Unrecovered fraction of the bolus lies distally in the RVOT/PA beyond the RA catheter tip.
        self._vae_distal_ml = min(self.vae_air_ml, self._vae_distal_ml + (aspirable_ml - removed))
        self._vae_aspirate_cooldown_s = 10.0
        return removed

    def step(
        self,
        dt: float,
        *,
        p_alv_n2o: float = 0.0,
        alveolar_o2_fraction: float = 0.21,
        position: str = "supine",
        heparin_u_ml: float = 0.0,
        circulation: float = 1.0,
        pulmonary_circulation: float | None = None,
        pulmonary_ventilation: bool | float = True,
        cvp_mmhg: float | None = None,
        peep_cmh2o: float = 0.0,
        pneumoperitoneum_iap_mmhg: float = 0.0,
    ) -> None:
        """Advance PE clot kinetics and VAE entrainment, N2O expansion, and washout."""
        if not math.isfinite(dt) or dt <= 0.0:
            return
        dt = min(dt, 3600.0)
        if position != self._last_position:
            norm_pos = str(position).strip().lower()
            self._last_position = norm_pos
            self._durant_active = norm_pos == "left_lateral"
        if (
            self._vae_aspirate_cooldown_s <= 0.0
            and self._pending_thrombolysis_bleed <= 0.0
            and self._thrombolysis_bleed_level <= 0.0
            and not self._pending_thrombolysis
            and not self.thrombolysis_active
            and not self.pe_active
            and self.pe_obstruction <= 0.0
            and not self.vae_active
            and self.vae_air_ml <= 0.0
            and self._pending_vae_bolus_ml <= 0.0
        ):
            self.vae_n2o_factor = 1.0
            return
        circ = clamp_finite(circulation, 0.0, 1.0, 0.0)
        pulm_circ = circ if pulmonary_circulation is None else clamp_finite(pulmonary_circulation, 0.0, 1.0, 0.0)
        vent_raw = 1.0 if pulmonary_ventilation is True else (0.0 if pulmonary_ventilation is False else float(pulmonary_ventilation))
        vent_factor = clamp_finite(vent_raw, 0.0, 1.0, 0.0)
        heparin_safe = clamp_finite(heparin_u_ml, 0.0, 100.0, 0.0)
        o2_frac_safe = clamp_finite(alveolar_o2_fraction, 0.0, 1.0, 0.21)
        # Hydrostatic entrainment gradient: raising CVP (directly or via PEEP-transmitted
        # right-atrial pressure) reduces venous air suction; low/negative CVP increases it.
        # Only add a PEEP proxy when measured CVP is unavailable to avoid double-counting PEEP.
        if cvp_mmhg is not None and not math.isnan(cvp_mmhg):
            eff_venous = clamp_finite(float(cvp_mmhg), -4.0, 30.0, 5.0)
        else:
            eff_venous = 5.0 + 0.40 * clamp_finite(peep_cmh2o, 0.0, 30.0, 0.0)
        if self._last_position == "trendelenburg":
            # Head-down tilt reduces the surgical-site-to-RA hydrostatic air entrainment gradient.
            pos_head_mmhg = 8.5
            max_scale = 1.25
        elif self._last_position == "left_lateral":
            pos_head_mmhg = 11.0
            max_scale = 1.25
        elif self._last_position == "reverse_trendelenburg":
            pos_head_mmhg = 15.5
            max_scale = 1.45
        elif self._last_position == "sitting":
            # Sitting / beach-chair places cranial venous sinuses ~25-30 cm above RA,
            # creating subatmospheric venous pressure and high VAE entrainment (Black 1988; Mirski 2007).
            pos_head_mmhg = 24.0
            max_scale = 1.85
        else:
            pos_head_mmhg = 13.0
            max_scale = 1.25
        iap_safe = clamp_finite(pneumoperitoneum_iap_mmhg, 0.0, 35.0, 0.0)
        if iap_safe > 0.0:
            # Pressurized CO2 pneumoperitoneum adds cavity driving pressure directly at open
            # abdominal veins, preventing IAP-elevated CVP from falsely suppressing laparoscopic VAE.
            pos_head_mmhg += 0.65 * iap_safe
            max_scale = max(max_scale, min(1.90, 1.0 + 0.06 * iap_safe))
        entrainment_gradient_scale = clamp((pos_head_mmhg - eff_venous) / 8.0, 0.0, max_scale)
        if not self._pending_thrombolysis:
            self._step_once(
                dt,
                p_alv_n2o=p_alv_n2o,
                o2_frac_safe=o2_frac_safe,
                heparin_safe=heparin_safe,
                circ=circ,
                pulm_circ=pulm_circ,
                vent_factor=vent_factor,
                entrainment_gradient_scale=entrainment_gradient_scale,
            )
            return
        rem = dt
        for _ in range(4096):
            if rem <= 1e-12:
                break
            if not self._pending_thrombolysis:
                h = rem
            else:
                h = min(rem, 1.0)
                if pulm_circ > 0.0:
                    t_act = self._pending_thrombolysis_crossing_s(pulm_circ)
                    if 0.0 <= t_act < h:
                        h = min(rem, max(1e-9, t_act + 1e-9))
            self._step_once(
                h,
                p_alv_n2o=p_alv_n2o,
                o2_frac_safe=o2_frac_safe,
                heparin_safe=heparin_safe,
                circ=circ,
                pulm_circ=pulm_circ,
                vent_factor=vent_factor,
                entrainment_gradient_scale=entrainment_gradient_scale,
            )
            rem -= h

    def _pending_thrombolysis_crossing_s(self, pulm_circ: float) -> float:
        """Return exact time (s) until pending thrombolysis reaches both delivery and clot thresholds."""
        if pulm_circ <= 0.0:
            return math.inf
        t_del = 0.0
        if self._thrombolysis_delivery < 0.05:
            t_del = -(15.0 / pulm_circ) * math.log(0.95 / max(1e-12, 1.0 - self._thrombolysis_delivery))
        est_thresh = max(0.01, min(0.04, 0.5 * self.pe_target_obstruction)) if self.pe_active else 0.0
        t_obs = 0.0
        if self.pe_obstruction < est_thresh:
            if self.pe_active and self.pe_target_obstruction > est_thresh:
                t_obs = -(PE_ONSET_TAU_S / pulm_circ) * math.log(
                    (self.pe_target_obstruction - est_thresh)
                    / max(1e-12, self.pe_target_obstruction - self.pe_obstruction)
                )
            else:
                return math.inf
        return t_del if t_del >= t_obs else t_obs

    def _activate_pending_thrombolysis(self, est_thresh: float) -> None:
        sys_avail = clamp01(self._thrombolysis_bleed_level + self._pending_thrombolysis_bleed)
        if sys_avail < 0.05:
            self._pending_thrombolysis = False
            self._thrombolysis_deferred_immature = False
            self._thrombolysis_delivery = 0.0
            return
        if self._thrombolysis_delivery >= 0.05 and self.pe_obstruction >= est_thresh:
            self.thrombolysis_active = True
            self._pending_thrombolysis = False
            ref_obs = est_thresh if self._thrombolysis_deferred_immature else self.pe_obstruction
            self._thrombolysis_deferred_immature = False
            full_target = min(0.5 * ref_obs, PE_RESIDUAL_AFTER_LYSIS)
            self.pe_target_obstruction = max(
                full_target,
                self.pe_obstruction - sys_avail * max(0.0, self.pe_obstruction - full_target),
            )

    def _step_once(
        self,
        dt: float,
        *,
        p_alv_n2o: float,
        o2_frac_safe: float,
        heparin_safe: float,
        circ: float,
        pulm_circ: float,
        vent_factor: float,
        entrainment_gradient_scale: float = 1.0,
    ) -> None:
        if self._vae_aspirate_cooldown_s > 0.0:
            self._vae_aspirate_cooldown_s = max(0.0, self._vae_aspirate_cooldown_s - dt)
        if self._pending_thrombolysis_bleed > 0.0 and circ > 0.0:
            flush = self._pending_thrombolysis_bleed * -math.expm1(-dt * circ / 15.0)
            self._pending_thrombolysis_bleed = max(0.0, self._pending_thrombolysis_bleed - flush)
            if self._pending_thrombolysis_bleed < 1e-4:
                flush += self._pending_thrombolysis_bleed
                self._pending_thrombolysis_bleed = 0.0
            self._thrombolysis_bleed_level = clamp01(self._thrombolysis_bleed_level + flush)
        if self._thrombolysis_bleed_level > 0.0 and circ > 0.0:
            self._thrombolysis_bleed_level *= math.exp(-dt * circ / 1800.0)
            if self._thrombolysis_bleed_level < 1e-4 and self._pending_thrombolysis_bleed <= 0.0:
                self._thrombolysis_bleed_level = 0.0

        # Pulmonary thromboembolism kinetics require pulmonary perfusion to deliver drug and lyse clot;
        # systemic clearance during zero pulmonary flow (e.g. beating-heart CPB) expires undelivered drug.
        est_thresh = max(0.01, min(0.04, 0.5 * self.pe_target_obstruction)) if self.pe_active else 0.0
        if self._pending_thrombolysis:
            sys_avail = clamp01(self._thrombolysis_bleed_level + self._pending_thrombolysis_bleed)
            if sys_avail < 0.05:
                self._pending_thrombolysis = False
                self._thrombolysis_deferred_immature = False
                self._thrombolysis_delivery = 0.0
            elif pulm_circ > 0.0:
                self._thrombolysis_delivery = clamp01(
                    self._thrombolysis_delivery
                    + (1.0 - self._thrombolysis_delivery) * -math.expm1(-dt * pulm_circ / 15.0)
                )
        if self.thrombolysis_active:
            if pulm_circ > 0.0:
                target = clamp(self.pe_target_obstruction, 0.0, 1.0)
                self.pe_obstruction += (target - self.pe_obstruction) * -math.expm1(
                    -dt * pulm_circ / PE_THROMBOLYSIS_TAU_S
                )
                frac = clamp01(target / max(1e-6, PE_RESIDUAL_AFTER_LYSIS))
                done_thresh = target + 0.005 + 0.010 * frac
                if self.pe_obstruction <= done_thresh:
                    if target <= PE_RESIDUAL_AFTER_LYSIS + 1e-6:
                        self.pe_active = False
                    self.thrombolysis_active = False
                    self._pending_thrombolysis = False
                    self._thrombolysis_deferred_immature = False
                    self._thrombolysis_delivery = 0.0
        elif self.pe_active:
            anticoag_eff = clamp01((heparin_safe - 0.10) / 0.20)
            if anticoag_eff > 0.0 and pulm_circ > 0.0 and self.pe_target_obstruction > PE_RESIDUAL_AFTER_LYSIS:
                # Therapeutic anticoagulation halts propagation and permits slow endogenous lysis.
                self.pe_target_obstruction += (
                    (PE_RESIDUAL_AFTER_LYSIS - self.pe_target_obstruction)
                    * -math.expm1(-dt * pulm_circ * anticoag_eff / PE_HEPARIN_LYSIS_TAU_S)
                )
            if self.pe_obstruction < self.pe_target_obstruction and pulm_circ > 0.0:
                self._pe_reducing_to_target = False
                self.pe_obstruction += (
                    (self.pe_target_obstruction - self.pe_obstruction) * -math.expm1(-dt * pulm_circ / PE_ONSET_TAU_S)
                )
            elif self.pe_obstruction > self.pe_target_obstruction and pulm_circ > 0.0:
                if self._pe_reducing_to_target:
                    self.pe_obstruction += (
                        (self.pe_target_obstruction - self.pe_obstruction)
                        * -math.expm1(-dt * pulm_circ / PE_ONSET_TAU_S)
                    )
                    if self.pe_obstruction <= self.pe_target_obstruction + 1e-4:
                        self._pe_reducing_to_target = False
                elif anticoag_eff > 0.0:
                    # Single-order decay: pe_target_obstruction already decays at PE_HEPARIN_LYSIS_TAU_S,
                    # so pe_obstruction tracks it directly without a cascaded second-order lag.
                    self.pe_obstruction += (
                        (self.pe_target_obstruction - self.pe_obstruction)
                        * -math.expm1(-dt * pulm_circ / PE_ONSET_TAU_S)
                    )
        elif self.pe_obstruction > self.pe_target_obstruction and pulm_circ > 0.0:
            target_post = clamp(self.pe_target_obstruction, 0.0, 1.0)
            tau_post = PE_THROMBOLYSIS_TAU_S if target_post > 0.0 else 600.0
            self.pe_obstruction += (target_post - self.pe_obstruction) * -math.expm1(
                -dt * pulm_circ / tau_post
            )
            if self.pe_obstruction < target_post + 1e-4:
                self.pe_obstruction = target_post
                if target_post <= 0.0:
                    self._pending_thrombolysis = False
                    self._thrombolysis_deferred_immature = False
                    self._thrombolysis_delivery = 0.0
        if self._pending_thrombolysis and pulm_circ > 0.0:
            est_thresh = max(0.01, min(0.04, 0.5 * self.pe_target_obstruction)) if self.pe_active else 0.0
            self._activate_pending_thrombolysis(est_thresh)

        # Venous air embolism kinetics (Munson and Merrick 1966; Mirski 2007).
        if self._pending_vae_bolus_ml > 0.0 and pulm_circ > 0.0:
            flush_bolus = self._pending_vae_bolus_ml * -math.expm1(-dt * pulm_circ / 5.0)
            self._pending_vae_bolus_ml = max(0.0, self._pending_vae_bolus_ml - flush_bolus)
            if self._pending_vae_bolus_ml < 1e-3:
                flush_bolus += self._pending_vae_bolus_ml
                self._pending_vae_bolus_ml = 0.0
            self.vae_air_ml = clamp(self.vae_air_ml + flush_bolus, 0.0, 600.0)
        if self.vae_active or self.vae_air_ml > 0.0:
            # Surgical venous entrainment into the RV/PA requires active right-heart/pulmonary venous return
            # and a subatmospheric venous hydrostatic gradient at the surgical site.
            entrainment_scale = clamp01(pulm_circ / 0.20) * entrainment_gradient_scale
            inflow_ml_s = (self.vae_entrainment_ml_min / 60.0) * entrainment_scale if self.vae_active else 0.0
            if pulm_circ > 0.0 and vent_factor > 0.0:
                # 100% O2 widens the N2 washout gradient across the alveolar membrane (Mirski 2007);
                # tau_clear = 330 s on 100% O2 vs 720 s on air (calibrated to canine recovery times).
                tau_clear = 720.0 - 390.0 * clamp01((o2_frac_safe - 0.21) / 0.79)
                k_clear = pulm_circ * vent_factor / max(60.0, tau_clear)
                decay = math.exp(-k_clear * dt)
                inflow_integral = -math.expm1(-k_clear * dt) / k_clear
                self.vae_air_ml = clamp(self.vae_air_ml * decay + inflow_ml_s * inflow_integral, 0.0, 600.0)
                self._vae_distal_ml = min(self.vae_air_ml, self._vae_distal_ml * decay)
            elif inflow_ml_s > 0.0:
                self.vae_air_ml = clamp(self.vae_air_ml + inflow_ml_s * dt, 0.0, 600.0)
            if not self.vae_active and self.vae_air_ml < 0.05:
                self.vae_air_ml = 0.0
                self._vae_distal_ml = 0.0
                self.vae_n2o_factor = 1.0
            elif self.vae_air_ml > 1e-4 and pulm_circ > 0.0:
                f_n2o = clamp_finite(p_alv_n2o, 0.0, 0.80, 0.0)
                # Munson and Merrick 1966 (rabbit, 72-76% N2O): ~3.4x lethal-dose reduction -> 1/(1 - 0.94*F_N2O).
                target_n2o_factor = 1.0 / max(0.24, 1.0 - 0.94 * f_n2o)
                self.vae_n2o_factor += (target_n2o_factor - self.vae_n2o_factor) * -math.expm1(
                    -dt * pulm_circ / VAE_N2O_TAU_S
                )
        else:
            self.vae_n2o_factor = 1.0
