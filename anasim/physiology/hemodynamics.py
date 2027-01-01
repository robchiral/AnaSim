import math
from collections.abc import Callable
from dataclasses import replace

from anasim.core.constants import (
    ARREST_CO_L_MIN,
    ARREST_CONFIRM_S,
    BLOOD_VOLUME_MIN,
    CIRCULATION_LIMIT_FRACTION,
    HR_MAX,
    HR_MIN,
    TEMP_TPR_COEFFICIENT,
)
from anasim.core.enums import PULSELESS_RHYTHMS, RhythmType
from anasim.core.numerics import brentq
from anasim.core.utils import (
    advance_arterial_lag,
    bounded_saturation_pool,
    clamp,
    clamp01,
    clamp_finite,
    commit_arterial_step,
    hill_function,
    saturate_nonneg,
)
from anasim.patient.conditions import HEART_FAILURE_PROFILES
from anasim.patient.domain import finite_number
from anasim.patient.patient import Patient
from anasim.patient.pd.anesthesia import KETAMINE_MAC_EQUIVALENT
from anasim.patient.pk_models import NorepinephrinePK
from anasim.patient.variability import HemodynamicVariability

from .coronary import CoronaryModel
from .fluid_balance import FluidBalance
from .fluids import CrystalloidKinetics
from .hemo_config import DEFAULT_HEMO_CONFIG, HemodynamicConfig
from .hemo_drugs import (
    ReceptorBlockade,
)
from .hemo_drugs import (
    calc_epi_effects as _drug_calc_epi_effects,
)
from .hemo_drugs import (
    calc_nore_effects_split as _drug_calc_nore_effects_split,
)
from .hemo_drugs import (
    calc_phenyl_effects as _drug_calc_phenyl_effects,
)
from .hemo_drugs import (
    combine_positive_gains as _drug_combine_positive_gains,
)
from .hemo_drugs import (
    combine_saturating_factors as _drug_combine_saturating_factors,
)
from .hemo_drugs import (
    combine_saturating_gains as _drug_combine_saturating_gains,
)
from .hemo_drugs import (
    compute_anesthetic_factors as _drug_compute_anesthetic_factors,
)
from .hemo_drugs import (
    compute_receptor_blockade as _drug_compute_receptor_blockade,
)
from .hemo_drugs import (
    compute_step_ephedrine as _drug_compute_step_ephedrine,
)
from .hemo_drugs import (
    interpolate_piecewise as _interpolate,
)
from .hemo_drugs import (
    saturate_alpha_svr as _drug_saturate_alpha_svr,
)
from .hemo_drugs import (
    saturate_total_pressor_svr as _drug_saturate_total_pressor_svr,
)
from .hemo_types import HemoState
from .hemo_volume import (
    MAX_HEMATOCRIT,
)
from .hemo_volume import (
    add_volume as _volume_add_volume,
)
from .hemo_volume import (
    step_intravascular_volume as _volume_step_intravascular,
)
from .hemo_volume import (
    vasodil_refill_target_ml as _volume_vasodil_refill_target_ml,
)
from .resuscitation import (
    COMPRESSION_AFTERLOAD_COUPLING,
    COMPRESSION_DEPTH_CM,
    COMPRESSION_OUTPUT_FRACTION,
    COMPRESSION_RATE,
    COMPRESSION_RECOIL,
    compression_mean_pressure,
    compression_pressures,
    compression_quality_factors,
)
from .thermal import age_vasoconstriction_shift, cold_vasoparesis
from .toxicity import SILENT_BLOCK

_REFERENCE_BLOOD_VOLUME_ML = Patient().estimate_blood_volume()
_REFERENCE_BASE_TPR = 0.01658  # Reference adult resting TPR (mmHg·min/mL; ~16.6 Wood units)

# Ventricular rates set by the rhythm: SVT 150-220, VT 150-250 bpm.
FIXED_RHYTHM_RATE = {
    RhythmType.SVT: 160.0,
    RhythmType.VTACH: 180.0,
    RhythmType.VFIB: 0.0,
    RhythmType.ASYSTOLE: 0.0,
}
# Stroke volume relative to sinus rhythm at the same filling.
RHYTHM_SV_FACTOR = {
    RhythmType.AFIB: 0.74,  # Lost atrial kick and R-R irregularity (~15% CO loss at controlled rate; Clark 1997)
    RhythmType.SVT: 0.50,  # CO about 80-90% of baseline
    RhythmType.VTACH: 0.25,  # Fast monomorphic VT; perfusing in healthy hearts, pulseless with myocardial depression
    RhythmType.VFIB: 0.0,
    RhythmType.ASYSTOLE: 0.0,
}


class HemodynamicModel:
    """Su 2023 drug effects from hemodynamic effect sites
    on slow turnover tone, with volume, pulmonary circulation, reflexes,
    vasoactive drugs, and distributive shock.

    Units: MAP mmHg, HR bpm, SV mL, CO L/min, SVR Wood units (mmHg·min/L),
    internal TPR mmHg·min/mL. Sources are listed in docs/REFERENCES.md.
    """
    def __init__(self, patient: Patient, config: HemodynamicConfig | None = None):
        self.patient = patient
        cfg = config or DEFAULT_HEMO_CONFIG
        eta = patient.variability.hemodynamics
        if eta != HemodynamicVariability():
            cfg = replace(
                cfg,
                ec50_prop_tpr=cfg.ec50_prop_tpr * eta.propofol_tpr_c50,
                propofol_sympathetic_cp=cfg.propofol_sympathetic_cp * eta.propofol_tpr_c50,
                emax_remi_tpr=cfg.emax_remi_tpr * eta.opioid_tpr_emax,
                sevo_ec50_tpr=cfg.sevo_ec50_tpr * eta.sevoflurane_tpr_c50,
            )
        self.config = cfg
        self.failure = HEART_FAILURE_PROFILES[patient.heart_failure]
        self._aortic_stenosis = bool(patient.aortic_stenosis)
        self._pulmonary_hypertension = bool(patient.pulmonary_hypertension)
        self._chronic_acei_arb = bool(patient.chronic_acei_arb)
        self._chronic_beta_blocker = bool(patient.chronic_beta_blocker)
        self._anaph_cofactor = (
            1.35
            if (self._chronic_acei_arb and self._chronic_beta_blocker)
            else (1.20 if self._chronic_acei_arb else (1.18 if self._chronic_beta_blocker else 1.0))
        )
        # Heart failure applies afterload through ventricular-arterial coupling; severe
        # aortic stenosis has fixed valvular resistance dominating afterload so phenylephrine
        # and NE do not depress LV SV/FAC (Goertz 1993, 1994).
        no_alpha_al = patient.heart_failure != "none" or self._aortic_stenosis
        self._phenyl_afterload_gain = 0.0 if no_alpha_al else cfg.phenyl_afterload_gain
        self._nore_afterload_gain = 0.0 if no_alpha_al else cfg.nore_afterload_gain
        self.position = patient.position
        # Supine preload giving pregnancy positional CO loss on the Frank-Starling curve
        # at normal filling (Humphries 2019), weighted across postures (Milsom and Forssman
        # 1984; Higuchi 2015; Saravanakumar 2016).
        loss = patient.pregnancy.supine_output_loss
        self._supine_output_loss = loss
        self._supine_preload = -math.log(1.0 - (1.0 - loss) * (1.0 - math.exp(-2.0))) / 2.0 if loss else 1.0
        self._last_acei_anest_gate = 0.0
        self._acei_venous_pool_frac = 0.0
        self._rv_ischemia = 0.0
        self._reset_position_levels()
        self._height_hydro_scale = clamp(patient.height / 170.0, 0.75, 1.30)
        self._cached_state: HemoState | None = None
        self._cached_state_bv: float = 0.0

        self.baseline_hb = patient.baseline_hb
        assert patient.baseline_hct is not None  # Patient derives it from hemoglobin when omitted.
        self.baseline_hct = patient.baseline_hct

        # Chronic perioperative beta-blocker lowers resting HR ~18% (Sear 1994; Pontén 1983; Stone 1988).
        self.base_hr = (
            patient.baseline_hr
            * patient.pregnancy.heart_rate
            * (0.82 if self._chronic_beta_blocker else 1.0)
        )
        # Pregnancy lowers and chronic COPD raises the PaCO2 the chemoreflex defends.
        self._paco2_set = cfg.paco2_set + patient.pregnancy.paco2 - 40.0 + 6.0 * patient.copd_severity
        years = patient.age - cfg.age_reference
        self._age_chronotropy = 1.0 + cfg.age_sympathetic_hr * years
        self._age_vagal_baroreflex = math.exp(cfg.age_vagal_baroreflex * years)
        self._default_blockade: ReceptorBlockade = _drug_compute_receptor_blockade(
            cfg, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, self._age_chronotropy, 1.0,
            chronic_beta_blocker=self._chronic_beta_blocker,
            chronic_acei_arb=self._chronic_acei_arb,
        )
        self._chronic_beta_occ = self._default_blockade.beta_occ
        # Maximal vagolytic HR gain (Dauchot and Gravenstein 1971) and central
        # cardiovagal opioid slowing (Kardos 2001) decline with age alongside
        # intrinsic heart rate (118.1 - 0.57 * age; Jose and Collison 1970).
        self._age_antimuscarinic = clamp(1.0 - 0.010 * (patient.age - 40.0), 0.50, 1.15)
        self._age_vagal_opioid = clamp(1.0 - 0.015 * max(0.0, patient.age - 65.0), 0.60, 1.0)
        # Resting endogenous norepinephrine (Li 2024 Eq. 2) is already embodied in
        # baseline MAP/HR and resting sympathetic tone; exogenous increments act above it.
        self._basal_nore_ce = NorepinephrinePK.resting_concentration(patient.age)

        # Baseline SV from cardiac index and BSA.
        # Charkoudian 2005, 2006; Keir 2020: resting sympathetic tone varies between
        # healthy individuals while resting MAP stays invariant via reciprocal TPR-CO
        # balancing (higher MSNA -> higher resting TPR, lower resting CO).
        symp_tone = clamp(eta.resting_sympathetic_tone, 0.5, 2.0)
        ph_co_factor = 0.88 if self._pulmonary_hypertension else 1.0
        co_0 = cfg.cardiac_index * patient.bsa * patient.cardiac_output_factor * ph_co_factor / (symp_tone ** 0.55)
        self.base_sv = (co_0 * 1000.0) / self.base_hr

        flow_ml_min = self.base_hr * self.base_sv
        self.base_tpr = patient.baseline_map / flow_ml_min
        self.base_co_l_min = flow_ml_min / 1000.0
        self.baseline_do2 = self.calc_oxygen_content(self.baseline_hb, 0.98, 95.0) * self.base_co_l_min * 10.0
        self._emax_prop_sv_age = cfg.emax_prop_sv_typ * math.exp(cfg.age_emax_sv * (patient.age - 35.0))
        # Share of propofol's sympathetic withdrawal relative to a patient at the reference pressure.
        self._sympathetic_gain = clamp(
            (1.0 + cfg.propofol_baseline_sensitivity * (patient.baseline_map - cfg.propofol_baseline_map_ref))
            * symp_tone,
            *cfg.propofol_baseline_gain_range,
        )
        self._inv_base_rmap_denom = 1.0 / (self.base_hr * self.base_sv * self.base_tpr)
        self._inv_base_hr = 1.0 / self.base_hr
        self._inv_base_tpr = 1.0 / self.base_tpr
        self._inv_base_co_l_min = 1.0 / max(0.1, self.base_co_l_min)
        self._inv_circ_denom = 1.0 / (
            CIRCULATION_LIMIT_FRACTION * max(0.1, self.base_co_l_min / self.failure.output_factor)
        )
        self._pulm_alpha_cache: tuple[float, float, float, float] | None = None
        self._fast_neural_cache: tuple[float, float, float, float, float] | None = None
        self._co2_tpr_alpha_cache: tuple[float, float, float, float, float] | None = None
        self._fb_alpha_cache: tuple[float, float] | None = None
        self._sinus_ceil = min(HR_MAX, max(168.0, 208.0 - 0.7 * patient.age))
        self._sinus_knee = self._sinus_ceil - 22.0
        self._tpr_scale = self.base_tpr / _REFERENCE_BASE_TPR
        self._tpr_floor = 0.006 * self._tpr_scale
        self._base_vc_threshold = max(patient.baseline_temp, 37.0) - 0.3
        self._age_vc_shift = age_vasoconstriction_shift(patient.age)
        self._hct_ref = min(0.28, self.baseline_hct)
        self._hb_ref = min(9.5, self.baseline_hb)
        self._hf_anemia_reserve = (
            0.0 if patient.heart_failure == "hfref" else (0.5 if patient.heart_failure == "hfpef" else 1.0)
        )
        self._hf_beta_sv, self._hf_beta_hr = (
            (0.40, 0.65)
            if patient.heart_failure == "hfref"
            else ((0.75, 1.0) if patient.heart_failure == "hfpef" else (1.0, 1.0))
        )
        self._prop_symp_k = math.log(2.0) / cfg.propofol_sympathetic_half_time

        self.delta_tpr_vasopressors = 0.0
        self._reset_transient_effects()
        # Adrenoceptor occupancy and muscarinic block, 0-1.
        self._beta_occupancy = self._default_blockade.beta_occ
        self._acute_beta_occupancy = 0.0
        self._vagal_block = 0.0

        # Fast HR effects (chemoreflex, baroreflex, vasoactive chronotropy).
        self.smoothed_epi_hr = 0.0
        self._adrenergic_chrono = 0.0
        self.smoothed_chemo_hr = 0.0
        self.smoothed_baro_hr = 0.0
        self.smoothed_baro_vasc = 0.0
        self._unstim_rate = 0.0
        self._unstim_rate_unloaded = 0.0
        self._last_vagal_hr = 0.0
        self._baro_setpoint = patient.baseline_map
        self._stim_map = 0.0  # MAP attributable to noxious stimulation
        self._rmap_fb = 1.0  # Turnover feedback, (MAP / baseline) ** fb
        self.acidosis_factor = 1.0
        self._acidosis_vasodilation = 1.0
        self._alkalosis_vasodilation = 1.0
        self._last_pit = cfg.pit_0
        self._cpr_pit_smooth = cfg.pit_0

        # Slow tone: baselines adjusted by MAP feedback, chemoreflex, blood
        # loss, and temperature. Anesthetic effects multiply it from their own
        # effect sites, so drug onset and homeostatic recovery keep separate rates.
        self.sv_tone = self.base_sv
        self.hr_tone = self.base_hr
        self.tpr_tone = self.base_tpr
        self._drug_tpr = self._drug_sv = self._drug_hr = 1.0
        self.ce_prop_cv = self._ce_prop_auton = self._ce_prop_baro = self.ce_opioid_cv = self._ce_remi_cv = self.ce_remi_vagal = 0.0
        self._ce_opioid_vagal = 0.0
        self.ce_etom_cv = 0.0
        self._prop_symp_venous_depth = 0.0
        self._sympathetic_venous_depth = 0.0
        self._ke0_prop_cv = math.log(2.0) / _interpolate(patient.age, cfg.prop_cv_half_time_by_age)
        self._ke0_prop_auton = math.log(2.0) / cfg.prop_autonomic_half_time
        self._ke0_prop_baro = math.log(2.0) / (3.0 / 60.0)  # Arterial-to-baroreflex transit (t1/2 3 s)
        self._prop_cv_potency = _interpolate(patient.age, cfg.prop_cv_potency_by_age)
        self._ke0_opioid_cv = math.log(2.0) / cfg.opioid_cv_half_time
        self._ke0_etom_cv = math.log(2.0) / cfg.etomidate_cv_half_time
        self._etom_age_gain = 1.0 + cfg.etomidate_age_sensitivity * max(0.0, patient.age - 45.0)
        self._frank_starling_baseline_raw = 1.0 - math.exp(-2.0)
        self._is_hf = patient.heart_failure != "none"
        self._has_stiff_lv = self._is_hf or self._aortic_stenosis
        lap_stiff = max(self.failure.stiffness_factor, 1.45 if self._aortic_stenosis else 1.0)
        lap_fill = max(self.failure.filling_pressure, 16.5 if self._aortic_stenosis else 0.0)
        self._lap_hf_gain = cfg.lap_preload_gain * lap_stiff
        self._lap_hf_scale = (
            lap_fill / math.expm1(self._lap_hf_gain)
            if self._has_stiff_lv
            else cfg.lap_scale
        )
        # Chronic precapillary PH: baseline PVR ~7.2 WU (6.0x normal 1.2 WU), mPAP ~43-45 mmHg,
        # compensated chronic RV hypertrophy at rest sitting near the Ees/Ea 0.805 uncoupling cliff
        # (Tello 2019; Trip 2015; Oakland 2021).
        self._ph_base_pvr_factor = 6.0 if self._pulmonary_hypertension else 1.0
        self._last_mpap_mmhg = 15.0 + (30.0 if self._pulmonary_hypertension else 0.0)
        self._delivery_alpha_dt: float = -1.0
        self._delivery_alphas: tuple[float, float, float, float, float, float, float, float] = (
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        )
        # Production rates that give equilibrium at RMAP = 1.
        self.kin_tpr = cfg.kout * self.base_tpr
        self.kin_sv = cfg.kout * self.base_sv
        self.kin_hr = cfg.kout * self.base_hr
        self.ce_sevo = 0.0

        self.blood_volume = patient.estimate_blood_volume()
        self.blood_volume_0 = self.blood_volume
        self.extracorporeal_volume_ml = 0.0
        self._ecmo_arterial_flow_l_min = 0.0
        self._ecmo_venous_drain_l_min = 0.0
        self._ecmo_lv_vent_l_min = 0.0
        self._aortic_cross_clamp = False
        self._cardioplegia_arrest = False
        self._cpb_open_drainage = False
        self._cpb_reservoir_ml = 0.0
        self.cpr_rate = COMPRESSION_RATE
        self.cpr_depth_cm = COMPRESSION_DEPTH_CM
        self.cpr_recoil = COMPRESSION_RECOIL
        self._pacing_captured = False
        self._pacing_mode = "off"
        self._pacing_rate_bpm = 0.0
        self._pacing_sv_mult = 1.0
        self._pacing_sv_unified = False
        self._last_eff_tpr = self.base_tpr
        self.total_osmotic_plasma_shift_ml = 0.0
        self._vasodil_refill_ml = 0.0
        self._vasodil_ga_gate = 0.0
        self.hb_mass = self.baseline_hb * (self.blood_volume / 100.0)  # g
        self.red_cell_volume_ml = self.baseline_hct * self.blood_volume
        self.hb_conc = self.baseline_hb
        self._arterial_hct = self._last_central_hct = self.baseline_hct
        self._arterial_hb_conc = self._last_central_hb_conc = self.baseline_hb
        # Hemorrhage depletes stressed volume first, lowering MCFP and preload.
        # Preoperative functional preload variability (Jacob 2008; Bundgaard-Nielsen 2010)
        # shifts resting venous capacitance around the euvolemic stressed-volume reference
        # without triggering acute hemorrhage reflexes.
        unstressed_frac = clamp(
            cfg.unstressed_volume_fraction - (clamp(eta.preop_volume_fraction, 0.90, 1.10) - 1.0),
            0.60,
            0.80,
        )
        self.unstressed_volume = self.blood_volume * unstressed_frac
        self._venous_tone = 1.0  # Share of reflex venoconstriction left after alpha block
        self._reflex_alpha_tone = 1.0  # Peripheral alpha effector tone without brainstem double-scaling
        self.cv = cfg.venous_compliance * (self.blood_volume_0 / _REFERENCE_BLOOD_VOLUME_ML)  # mL/mmHg
        # Guyton MCFP = stressed volume / venous compliance, about 10-15 mmHg.
        stressed_vol_0 = max(0.0, self.blood_volume_0 * (1.0 - cfg.unstressed_volume_fraction))
        self._baseline_stressed_volume = stressed_vol_0
        self._venous_stressed_fraction = 1.0
        self._pressor_recruitment_ml = 0.0
        self._venous_reference_mcfp = stressed_vol_0 / self.cv
        self.mcfp_0 = max(cfg.mcfp_floor, stressed_vol_0 / self.cv)

        # Venous return resistance (Wood units) calibrated to baseline CO.
        delta_p_vr = max(0.1, self.mcfp_0 - cfg.rap_baseline)
        self.venous_return_resistance = delta_p_vr / max(0.1, self.base_co_l_min)
        self._baseline_venous_resistance = self.venous_return_resistance
        self._pulm_flow_factor = 1.0
        self._pulm_reference_factor = 1.0
        self._rv_pit_preload = 1.0
        self._lv_pit_preload = 1.0
        self._last_mcfp = self.mcfp_0
        pos_icp_init = self._trend_icp_add()
        self._last_rap = max(-2.0, cfg.rap_baseline + pos_icp_init)
        self._last_rap_tm = cfg.rap_baseline
        self._last_pvr = cfg.pvr_wood_baseline
        self._last_eff_pvr = 1.0
        self._last_ph_rel_pvr = 1.0
        self._last_rv_overload_keep = 1.0
        self._last_starling_keep = 1.0
        self._last_rv_co = self.base_co_l_min
        self._last_lv_inflow = self.base_co_l_min
        self._last_pao2 = 95.0
        self._last_peep_cmh2o: float | None = None
        self._last_intrinsic_co = self.base_co_l_min
        self._last_pulmonary_flow = self.base_co_l_min
        self._brainstem_viability = 1.0
        self._last_venous_preload = self._position_preload
        self._last_preload_factor = self._position_preload
        self._last_preload_sv_factor = self._frank_starling(self._position_preload)
        self._last_cpr_filling = self._frank_starling(self._position_preload, passive_cpr=True)
        self._last_lap_tm = self._lap(self._position_preload)
        self._last_lap = max(0.0, self._last_lap_tm + pos_icp_init)
        self._nore_anesthetic_depth = 0.0
        resting_lap = self._lap(1.0)
        self._resting_lap = resting_lap
        # Chronic left atrial hypertension raises lymph flow, partially offsetting
        # elevated resting LAP while leaving less reserve before acute edema.
        normal_lap = cfg.lap_scale * math.expm1(cfg.lap_preload_gain)
        self._lung_water_threshold = cfg.lung_water_lap_threshold + 0.62 * max(0.0, resting_lap - normal_lap)
        self.coronary = CoronaryModel(
            patient.coronary_flow_reserve,
            self.base_hr,
            patient.baseline_map,
            resting_lap,
            baseline_hb=self.baseline_hb,
            aortic_stenosis=self._aortic_stenosis,
        )
        self._pbw = patient.predicted_body_weight()
        self.lung_water_ml = 0.0  # Extravascular lung water above normal

        self.total_crystalloid_in_ml = 0.0
        self.total_colloid_in_ml = 0.0
        self.total_blood_in_ml = 0.0
        self.total_urine_out_ml = 0.0
        self.total_blood_out_ml = 0.0
        self.total_third_space_ml = 0.0
        self._protein_third_space_ml = 0.0
        self.capillary_protein_leak_ml = 0.0
        self.crystalloid = CrystalloidKinetics()
        normal_weight = 25.0 * (patient.height / 100.0) ** 2
        excess_fat_kg = max(0.0, patient.weight - normal_weight)
        self.fluids = FluidBalance(
            patient.weight, self.blood_volume, self.red_cell_volume_ml,
            patient.pregnancy.ph, patient.pregnancy.extracellular_water,
            excess_fat_kg=excess_fat_kg,
            baseline_glucose_mg_dl=(
                90.0 if patient.baseline_glucose is None else patient.baseline_glucose
            ),
        )

        self._rhythm_type = RhythmType.SINUS
        self.sodium_block = 0.0
        self.toxic_contractility_loss = 0.0
        self.hyperkalemia_block = 0.0
        self.effective_potassium = self.fluids.concentration("potassium")
        self.hyperkalemia_arrhythmia = 0.0
        self.effective_magnesium = self.fluids.concentration("magnesium")
        self._ca_sv_factor = 1.0
        self._ca_tpr_factor = 1.0
        self._co2_pvr_factor = 1.0
        self._hpv_keep_factor = 1.0
        self._non_volatile_hpv_keep_factor = 1.0
        self._hypothermia_hr_factor, self._hypothermia_sv_factor = self._hypothermia_factors(
            patient.baseline_temp
        )
        self._shiver_level = 0.0
        self._asystole_recovery_s = 0.0
        self._silent_arrest_s = 0.0
        self._toxic_asystole = False
        self.post_shock_asystole = False
        self._compressions = False
        self.f_preload_pit = 1.0
        self.renal_perfusion = 1.0  # Share of normal renal blood flow, from MAP
        self.vasopressor_sv_factor = 1.0
        self._non_phenyl_sv_factor = 1.0
        self._prev_co: float | None = None
        self._renal_clearance_factor: float = float(patient.renal_clearance_factor)
        initial_state = self.state
        self._prev_map = initial_state.map

    def _reset_transient_effects(self) -> None:
        """Reset transient crisis, drug-effector, and reflex modifiers to neutral baselines."""
        self.dist_hr = self.dist_sv = self.dist_svr = 0.0
        self.crisis_hr = self.crisis_svr = 0.0
        self._sepsis_severity = 0.0
        self._anaphylaxis_severity = 0.0
        self._anaph_vaso_sev = 0.0
        self.myocardial_hypoxia = 0.0
        self.tde_sv = 0.0
        self._last_uncapped_intrinsic_co = self.base_co_l_min
        self._pulm_rv_boost = 0.0
        self._last_elec_key: tuple[float, float, float, float] | None = None
        self._ephedrine_tolerance_ce = 0.0
        self._epi_pressor_ce = self._epi_high_pressor_ce = 0.0
        self._epi_chrono_effect = self._epi_beta2_effect = 0.0
        self._epi_pulse_factor = self._alpha_pulse_factor = 1.0
        self._smoothed_epi_only_hr = 0.0
        self._phenyl_art_ce = self._phenyl_venous_ce = 0.0
        self._phenyl_svr_factor = self._nore_svr_factor = 1.0
        self._protamine_svr_factor = self._protamine_pvr_factor = 1.0
        self._protamine_venous_pool_frac = 0.0
        self._embolic_pvr_factor = 1.0
        self._olv_pvr_factor = 1.0
        self._tamponade_p_peri = 0.0
        self._tamponade_diastolic_keep = 1.0
        self._tamponade_symp_tone = 0.0
        self._tamponade_venous_keep = 1.0
        self._pneumo_svr_factor = self._pneumo_pvr_factor = self._pneumo_rvr_factor = 1.0
        self._pneumo_mcfp_add = self._pneumo_icp_add = self._pneumo_vagal_hr_delta = 0.0
        self._pneumo_renal_factor = self._pneumo_humoral_gain = 1.0
        self._extra_vasoplegia_svr_factor = self._mb_svr_factor = self._lipid_svr_factor = 1.0
        self._mil_pvr_factor = self._dobu_pvr_factor = 1.0
        self._ntg_pvr_factor = 1.0
        self._nicardipine_pvr_drop = self._clevidipine_pvr_drop = 0.0
        self._adenosine_pvr_factor = 1.0
        self._adenosine_av_block = 0.0
        self._ntg_tolerance_state = 0.0
        self._vasodilator_hpv_inhib = 0.0
        self._non_volatile_hpv_keep_factor = 1.0
        self._ntg_epicardial_dilation = 0.0
        self._microvascular_coronary_dilation = 0.0
        self._adenosine_coronary_hyperemia = 0.0
        self._ntg_icp_add = 0.0
        self._last_ce_vaso = 0.0
        self._last_ce_dex_cv = 0.0
        self._neuraxial_svr_factor = 1.0
        self._neuraxial_venous_pool_frac = self._neuraxial_symp_vasc_block = 0.0
        self._neuraxial_cardioaccel_block = self._neuraxial_vasomotor_frac = self._neuraxial_hr_effect = 0.0
        self._pulmonary_congestion_ml = self._pulm_arrest_blend = 0.0
        self._midaz_high_opioid_pooling = self._epi_venous_alpha = 0.0
        self._amiodarone_ees_factor = 1.0
        self._amiodarone_hr_effect = self._amiodarone_vasc_adapted = 0.0
        self._hyperosmolar_load = self._pending_hyperosmolar_load = 0.0
        self._hyperosmolar_svr_factor = self._hct_viscosity_tpr = 1.0
        self._co2_tpr_factor = self._co2_sv_factor = self._anemia_sv_factor = 1.0
        self._anemia_hr_boost = self._hemorrhage_fast_hr = 0.0
        self._last_lv_emptying = 1.0
        self._morphine_svr_factor = 1.0
        self._morphine_venous_pool_frac = self._anaphylaxis_leak_ml = 0.0
        self._n2o_pvr_factor = self._ketamine_pvr_factor = self._alpha_pvr_factor = self._dex_pvr_factor = 1.0
        self._dex_symp = self._last_phenyl_afterload = 0.0
        self._rv_ischemia = 0.0
        self._sitting_hbe_drive = 0.0
        self._acei_venous_pool_frac = 0.0
        self._last_acei_anest_gate = 0.0
        self.magnesium_block = 0.0
        self._silent_block_latched = False
        self._mg_svr_factor = self._mg_sv_factor = 1.0
        self._acute_beta_occupancy = 0.0

    def _calc_rv_pulmonary_outflow(
        self,
        vr_flow_factor: float,
        vr_rap: float,
        mcfp: float,
        pit: float,
        f_preload_pit: float,
        pvr_factor: float,
        base_pvr_factor: float,
        inotropic_support: float,
        *,
        congestion_lap: float = 0.0,
        rap_drain: float = 0.0,
    ) -> tuple[float, float, float, float, float, float]:
        """Compute RV afterload-limited pulmonary outflow and transmural/intracavitary RAP."""
        # Normal right ventricles maintain forward output across mild vasomotor PVR
        # shifts (hypercapnia, N2O, ketamine, alpha-1 pressors) via Anrep homeometric
        # reserve (Kiely 1996; Cullen and Eger 1974), whereas COPD, HF, PE, protamine,
        # or severe hypoxia exhaust RV reserve so vasomotor PVR directly lowers RV output.
        rv_ph_vuln = clamp01(
            0.30 * self.patient.copd_severity
            + (0.22 if self._is_hf else 0.0)
            + (0.85 if self._pulmonary_hypertension else 0.0)
            + clamp01((base_pvr_factor - 1.25) / 1.25)
        )
        vaso_pvr_ratio = pvr_factor / max(0.2, base_pvr_factor)
        eff_pvr_for_flow = max(1.0, base_pvr_factor * (1.0 + (vaso_pvr_ratio - 1.0) * rv_ph_vuln))
        # Chronic PH has baseline compensated RV hypertrophy (ph_base_pvr_factor 6.0x)
        # while incremental PVR rises above baseline, high thoracic neuraxial block (T1-T4;
        # porcine Missant 2011), sevoflurane >1 MAC (porcine Kerbaul 2006), or RV ischemia
        # (MAP - mPAP < 30 mmHg) precipitate steep RV-PA uncoupling (Tello 2019; Pilkington 2015).
        ph_rel_pvr = (
            eff_pvr_for_flow / self._ph_base_pvr_factor
            if self._pulmonary_hypertension
            else eff_pvr_for_flow
        )
        # Positive beta-1/inotropic RV support modestly relieves RV overdistension and afterload
        # flow loss in acute PVR elevation (Jardin 1985b dobutamine; canine Ghignone 1984 NE).
        rv_ino_drive = clamp01((inotropic_support - 1.0) / 0.40) * clamp01((eff_pvr_for_flow - 1.2) / 1.5)
        rv_ino_rap_relief = 2.5 * rv_ino_drive * clamp01((eff_pvr_for_flow - 1.5) / 2.0)
        pvr_rap_add = (
            3.5 + 3.2 * max(0.0, ph_rel_pvr - 1.0)
            if self._pulmonary_hypertension
            else 2.0 * max(0.0, pvr_factor - 1.15)
        )
        rap_tm = max(
            0.0,
            vr_rap
            + (0.85 if self._pulmonary_hypertension else 0.45) * max(0.0, mcfp - self.mcfp_0)
            + pvr_rap_add
            + 0.35 * max(0.0, congestion_lap - 2.0)
            - rap_drain
            - rv_ino_rap_relief,
        )
        # Intracavitary RAP/CVP rises with positive intrathoracic pressure (PEEP/PTX)
        # and pneumoperitoneum, while transmural rap_tm tracks true RV filling/distension.
        pit_cvp_add = max(0.0, (1.0 - f_preload_pit) * 10.0)
        rap = max(-2.0, max(pit, rap_tm + pit_cvp_add) + self._pneumo_icp_add + self._trend_icp_add())
        # Normal low-resistance pulmonary beds do not augment venous return below baseline PVR;
        # under acute RV afterload (massive PE, Type III protamine) or chronic PH, hypervolemia
        # hits an RV Starling plateau and overdistension/septal shift impairs LV filling above
        # transmural RAP ~10-12 mmHg.
        eff_vr_flow = vr_flow_factor
        rv_overload_keep = 1.0
        if eff_pvr_for_flow > 1.8:
            rv_afterload = clamp01((eff_pvr_for_flow - 1.8) / 2.2)
            overdist_thresh = 10.0 if self._pulmonary_hypertension else 12.0
            overdist = clamp01((rap_tm - overdist_thresh) / 7.5) if rap_tm > overdist_thresh else 0.0
            vr_cap = 1.0 / (1.0 + 0.65 * rv_afterload * overdist)
            excess_vr = max(0.0, vr_flow_factor - vr_cap)
            eff_vr_flow = vr_flow_factor - 0.90 * rv_afterload * excess_vr
            if overdist > 0.0:
                rv_overload_keep = 1.0 - (0.65 if self._pulmonary_hypertension else 0.55) * rv_afterload * (overdist ** 1.2)
        if self._pulmonary_hypertension:
            eff_pvr_exp = self.config.pvr_flow_exponent * (1.45 if ph_rel_pvr > 1.0 else 0.55) * (1.0 - 0.28 * rv_ino_drive)
            pvr_trans = ph_rel_pvr ** (-eff_pvr_exp) if ph_rel_pvr > 0.1 else 1.0
            # Positive RV beta-1/PDE3 inotropy augments RV pumping headroom in chronic PH.
            pvr_trans = clamp(pvr_trans * (1.0 + 0.25 * rv_ino_drive), 0.25, 1.45)
            # High thoracic neuraxial block (T1-T4) abolishes RV homeometric reserve (porcine Missant 2011);
            # sevoflurane >1 MAC modestly depresses RV contractility (porcine Kerbaul 2006); RV coronary
            # ischemia (MAP - mPAP < 30 mmHg) drives downward RV failure spiral (Pilkington 2015).
            ph_nx_keep = 1.0 - 0.34 * self._neuraxial_cardioaccel_block
            ph_sevo_keep = 1.0 - 0.14 * clamp01((self.ce_sevo - 0.5) / 1.0)
            ph_isch_keep = 1.0 - 0.58 * self._rv_ischemia
            pvr_trans *= ph_nx_keep * ph_sevo_keep * ph_isch_keep
        else:
            eff_pvr_exp = self.config.pvr_flow_exponent * (1.0 - 0.25 * rv_ino_drive)
            pvr_trans = eff_pvr_for_flow ** (-eff_pvr_exp) if eff_pvr_for_flow != 1.0 else 1.0
            if self._rv_ischemia > 0.0:
                # Acute RV subendocardial ischemia under severe RV afterload (massive PE,
                # Type III protamine; canine Vlahakes 1981, Brooks 1971) depresses RV output.
                pvr_trans *= 1.0 - 0.25 * self._rv_ischemia
        return eff_vr_flow * rv_overload_keep * pvr_trans, eff_pvr_for_flow, rap_tm, rap, rv_overload_keep, pvr_trans

    def _compute_chemoreflex_drives(
        self,
        *,
        pao2: float,
        co2_symp_drive: float,
        o2_symp_drive: float,
        ce_sevo: float,
        ce_prop_auton: float,
        ce_opioid_cv: float,
        eff_tachy_depth: float,
        hypo_tachy_depth: float,
        etom_occ: float = 0.0,
        midaz_symp: float = 0.0,
        remim_symp: float = 0.0,
        cns_depression: float = 0.0,
        dex_symp: float = 0.0,
        need_co2_keep: bool = True,
    ) -> tuple[float, float, float, float, float, float]:
        """Compute O2/CO2 chemoreflex keep factors, synergy, and raw HR/TPR/SV drives."""
        cfg = self.config
        # Extend anesthetic carotid-body chemoreflex depression (halothane HVR in
        # Knill and Gelb 1978; propofol HVR in Blouin 1993) to hypoxic tachycardia
        # and inotropy (Kontos 1967; Somers 1989), with breakthrough below PaO2 55 mmHg.
        if o2_symp_drive > 0.0:
            prop_o2_depth = (
                hill_function(ce_prop_auton, cfg.prop_symp_c50, cfg.prop_symp_gamma)
                if ce_prop_auton > 0.0
                else 0.0
            )
            o2_anesthetic_depth = max(eff_tachy_depth, prop_o2_depth)
            severe_o2_break = clamp01((55.0 - pao2) / 15.0)
            o2_keep = 1.0 - 0.80 * o2_anesthetic_depth * (1.0 - severe_o2_break)
        else:
            o2_keep = 0.0
        co2_symp_keep = (
            self._co2_symp_keep(
                ce_sevo,
                ce_prop_auton,
                ce_opioid_cv,
                etom_occ=etom_occ,
                midaz_symp=midaz_symp,
                remim_symp=remim_symp,
                hypo_tachy_depth=hypo_tachy_depth,
                cns_depression=cns_depression,
                dex_symp=dex_symp,
            )
            if need_co2_keep
            else 0.0
        )
        # Hypoxic-hypercapnic chemoreflex pressor/sympathetic synergy (Somers 1989).
        chemo_synergy = (
            co2_symp_drive * o2_symp_drive * min(co2_symp_keep, o2_keep)
            if (co2_symp_drive > 0.0 and o2_symp_drive > 0.0)
            else 0.0
        )
        raw_tpr_add = (
            cfg.k_tpr_co2_symp * co2_symp_drive * co2_symp_keep
            + cfg.k_tpr_o2_symp * o2_symp_drive * o2_keep
            + cfg.chemo_synergy_tpr * chemo_synergy
        )
        raw_hr_add = (
            cfg.g_hr_co2 * co2_symp_drive * co2_symp_keep
            + cfg.g_hr_o2 * o2_symp_drive * o2_keep
            + cfg.chemo_synergy_hr * chemo_synergy
        ) * self._hf_beta_hr
        raw_sv_drive = (
            cfg.k_sv_co2 * co2_symp_drive * co2_symp_keep
            + cfg.k_sv_o2 * o2_symp_drive * o2_keep
        )
        return co2_symp_keep, o2_keep, chemo_synergy, raw_tpr_add, raw_hr_add, raw_sv_drive

    @property
    def normal_base_co_l_min(self) -> float:
        """Resting cardiac output before heart-failure scaling (L/min)."""
        return self.base_co_l_min / self.failure.output_factor

    @property
    def resting_lap_mmhg(self) -> float:
        """Patient resting left atrial / LV filling pressure (mmHg), including AS diastolic stiffness."""
        return float(self._resting_lap)

    def circulation_fraction(self, co: float | None = None) -> float:
        """Transport scaling fraction (0-1) relative to the 30% low-flow threshold."""
        current_co = self.state.co if co is None else co
        x = current_co * self._inv_circ_denom
        if x > 0.0:
            return 1.0 if x >= 1.0 else x
        return 0.0

    def calibrate_coronary(self, sbp_mmhg: float, dbp_mmhg: float) -> None:
        """Calibrate resting coronary reserve against steady-state arterial SBP and DBP."""
        self.coronary = CoronaryModel(
            self.patient.coronary_flow_reserve,
            self.base_hr,
            self.patient.baseline_map,
            self._resting_lap,
            sbp_mmhg=sbp_mmhg,
            dbp_mmhg=dbp_mmhg,
            baseline_hb=self.baseline_hb,
            aortic_stenosis=self._aortic_stenosis,
        )
        self.invalidate_state_cache()

    @property
    def as_peak_gradient_mmhg(self) -> float:
        """Peak systolic transvalvular LV-to-aortic pressure gradient (mmHg) in severe AS."""
        if not self._aortic_stenosis or self._cardioplegia_arrest or self._aortic_cross_clamp:
            return 0.0
        sv_now = self.state.sv
        if sv_now <= 0.0:
            return 0.0
        flow_ratio = sv_now / max(20.0, self.base_sv)
        return 75.0 * clamp(flow_ratio * flow_ratio, 0.0, 2.2)

    @property
    def estimated_mpap_mmhg(self) -> float:
        """Estimated mean pulmonary arterial pressure (mmHg)."""
        return float(self._last_mpap_mmhg)

    def _estimate_mpap_mmhg(self, lap_base: float, q_pa: float, cvp_eff: float) -> float:
        """Estimate mPAP with a continuous PVR-scaled pulmonary closing pressure and RA back-pressure floor."""
        pvr_wood = self._last_pvr
        pvr_mult = pvr_wood / max(1e-6, self.config.pvr_wood_baseline)
        flow_active = clamp01(q_pa / 0.25)
        if flow_active <= 0.0:
            return max(lap_base, cvp_eff)
        cvp_floor = cvp_eff + 2.0 * flow_active
        if self._pulmonary_hypertension:
            # Hypertrophied RV sustains elevated pulmonary closing pressure (Starling-resistor
            # waterfall) that rises monotonically with relative PVR even as CO falls during acute
            # PH crises and drops cleanly with pulmonary vasodilators.
            p_close = 22.5 * (max(0.2, self._last_ph_rel_pvr) ** 1.15) * flow_active
            return max(lap_base, cvp_floor, p_close) + 0.50 * q_pa * pvr_wood
        # Smoothly transition from static zero-flow equilibration max(lap, cvp) into active-flow
        # CVP back-pressure and acute pulmonary obstruction closing pressure (McIntyre and Sasahara
        # 1971; Jardin 1985b) without step discontinuities across flow or PVR thresholds.
        w_cvp = clamp01((pvr_mult - 1.10) / 0.25)
        active_floor = lap_base + w_cvp * max(0.0, cvp_floor - lap_base)
        floor_p = max(lap_base, (1.0 - flow_active) * max(lap_base, cvp_eff) + flow_active * active_floor)
        w_acute = clamp01((pvr_mult - 1.50) / 0.50)
        p_close_acute = 18.0 * clamp01((pvr_mult - 1.50) / 4.5) * flow_active
        back_p = lap_base + w_acute * max(0.0, max(cvp_floor, p_close_acute) - lap_base)
        raw_mpap = max(back_p + q_pa * pvr_wood, floor_p)
        if w_acute > 0.0:
            acute_cap = max(cvp_floor + 4.0, lap_base + 4.0, 42.0)
            if raw_mpap > acute_cap:
                capped = acute_cap + 6.0 * math.tanh((raw_mpap - acute_cap) / 6.0)
                return raw_mpap + w_acute * (capped - raw_mpap)
        return raw_mpap

    @property
    def rv_ischemia(self) -> float:
        """Right-ventricular coronary ischemia severity (0-1) in chronic PH or acute severe RV afterload."""
        return float(self._rv_ischemia)

    def invalidate_state_cache(self) -> None:
        """Drop the cached state after an external change."""
        self._cached_state = None
        self._prev_co = None

    def reset_epinephrine_lags(self) -> None:
        """Clear residual epinephrine hemodynamic lags without disturbing norepinephrine HR."""
        self._epi_pressor_ce = 0.0
        self._epi_high_pressor_ce = 0.0
        self._epi_chrono_effect = 0.0
        self.smoothed_epi_hr -= self._smoothed_epi_only_hr
        self._smoothed_epi_only_hr = 0.0
        self._epi_beta2_effect = 0.0
        self._epi_venous_alpha = 0.0
        self._epi_pulse_factor = 1.0

    def reset_settle_accumulators(
        self, nore_ce: float, temp_c: float, sepsis_severity: float,
    ) -> None:
        """Clear acute edema, coronary, and adrenergic drift accumulated during hidden settle."""
        self._pulmonary_congestion_ml = 0.0
        self.lung_water_ml = 0.0
        self.coronary.reset_injury_state()
        self.reset_epinephrine_lags()
        pr, bpr = self._nore_preload_reserves()
        nore_hr = self._calc_nore_effects(
            nore_ce,
            anesthetic_depth=self._nore_anesthetic_depth,
            preload_reserve=pr,
            basal_preload_reserve=bpr,
        )[0]
        self.smoothed_epi_hr = nore_hr + self._hyperthermia_hr_add(temp_c, sepsis_severity)
        self._adrenergic_chrono = max(0.0, nore_hr)
        self.invalidate_state_cache()

    @property
    def sepsis_severity(self) -> float:
        return self._sepsis_severity

    @sepsis_severity.setter
    def sepsis_severity(self, value: float) -> None:
        value = clamp01(value)
        if value != self._sepsis_severity:
            self._sepsis_severity = value
            self.invalidate_state_cache()

    @property
    def anaphylaxis_severity(self) -> float:
        return self._anaphylaxis_severity

    @anaphylaxis_severity.setter
    def anaphylaxis_severity(self, value: float) -> None:
        value = clamp01(value)
        prev = self._anaphylaxis_severity
        if value != prev:
            self._anaphylaxis_severity = value
            if value == 0.0:
                self._anaph_vaso_sev = 0.0
                self._anaphylaxis_leak_ml = 0.0
            elif prev > 0.0:
                self._anaph_vaso_sev = clamp01(self._anaph_vaso_sev * (value / prev))
            else:
                self._anaph_vaso_sev = value
            self.invalidate_state_cache()

    @property
    def hpv_keep_factor(self) -> float:
        """Fraction (0.25-1.0) of hypoxic pulmonary vasoconstriction preserved under volatiles/vasodilators."""
        return self._hpv_keep_factor

    @property
    def non_volatile_hpv_keep_factor(self) -> float:
        """Fraction (0.25-1.0) of hypoxic pulmonary vasoconstriction preserved under non-volatile vasodilators."""
        return self._non_volatile_hpv_keep_factor

    @property
    def vasodilator_hpv_inhib(self) -> float:
        """Direct IV vasodilator (nitroglycerin/nicardipine/clevidipine) HPV inhibition fraction (0-1)."""
        return self._vasodilator_hpv_inhib

    @property
    def epicardial_coronary_dilation(self) -> float:
        """Tolerance-adjusted nitroglycerin epicardial coronary dilation (0-1)."""
        return self._ntg_epicardial_dilation

    @property
    def microvascular_coronary_dilation(self) -> float:
        """Direct arteriolar coronary dilation from nicardipine or clevidipine (0-1)."""
        return self._microvascular_coronary_dilation

    @property
    def adenosine_coronary_hyperemia(self) -> float:
        """Adenosine A2A arteriolar hyperemia drive (0-1)."""
        return self._adenosine_coronary_hyperemia

    @property
    def vasodilator_icp_add(self) -> float:
        """Cerebral venodilator ICP elevation (mmHg) from nitroglycerin."""
        return self._ntg_icp_add

    @property
    def adenosine_av_block(self) -> float:
        """Transient A1-receptor AV-nodal conduction block (0-1) from adenosine."""
        return self._adenosine_av_block

    @property
    def trendelenburg_level(self) -> float:
        """Smoothed head-down Trendelenburg engagement (0-1, tau 12 s)."""
        return self._trendelenburg_level

    @property
    def reverse_trend_level(self) -> float:
        """Smoothed head-up reverse Trendelenburg engagement (0-1, tau 12 s)."""
        return self._reverse_trend_level

    @property
    def prone_level(self) -> float:
        """Smoothed prone position engagement (0-1, tau 12 s)."""
        return self._prone_level

    @property
    def sitting_level(self) -> float:
        """Smoothed sitting (beach-chair) engagement (0-1, tau 12 s)."""
        return self._sitting_level

    @property
    def head_hydrostatic_offset_mmhg(self) -> float:
        """Heart-to-brain arterial hydrostatic pressure drop (mmHg; positive when head above heart).

        Uses the blood column gradient (~0.78 mmHg/cm; Drummond 2019; Pohl and Cullen 2005)
        scaled by patient height: ~+21.8 mmHg at 170 cm in sitting (65-80 deg,
        ~28 cm phlebostatic-to-EAM), ~+8.5 mmHg in reverse Trendelenburg (20-25 deg),
        -4.5 mmHg in head-down Trendelenburg, and 0 in supine, lateral, and prone.
        """
        return (
            21.8 * self._height_hydro_scale * self._sitting_level
            + 8.5 * self._height_hydro_scale * self._reverse_trend_level
            - 4.5 * self._trendelenburg_level
        )

    @property
    def position_frc_scale(self) -> float:
        """Positional FRC multiplier relative to supine (Valenza 2007; Pelosi 1995, 1996; Ibañez and Raurich 1982)."""
        bmi_ob = clamp01((self.patient.bmi - 25.0) / 18.0)
        rt_add = (0.06 + 0.62 * bmi_ob) * self._reverse_trend_level
        prone_add = (0.38 + 0.42 * bmi_ob) * self._prone_level
        sit_add = (0.28 + 0.25 * bmi_ob) * self._sitting_level
        return 1.0 + rt_add + prone_add + sit_add

    def _position_rvr_factor(self) -> float:
        """Venous return resistance multiplier from prone bolster/IVC compression (Toyota and Amaki 1998; Sudheer 2006)."""
        return 1.0 + 0.36 * self._prone_level if self._prone_level > 0.0 else 1.0

    def _position_svr_add(self, *, alpha_occ: float = 0.0, viability: float = 1.0) -> float:
        """Positional cardiopulmonary/orthostatic SVR compensation and prone bolster resistance.

        Head-up tilt and sitting unload central venous volume and evoke cardiopulmonary
        baroreflex vasoconstriction (Ebert 1985, 1988; Hirvonen 2000 +16% SVRI;
        Buhre 2000 +23% SVRI; Dalrymple 1979 +52% TPR). Volatile and propofol
        anesthesia attenuate this reflex ~50-70% (Ebert 1985, 1992; Sellgren 1994;
        Keyl 2000; Nagasaki 2001), whereas benzodiazepine-opioid regimens preserve it
        (Ebert 1988). Prone positioning combines bolster vascular compression with
        reflex vasoconstriction that preserves MAP despite lower CO (Wadsworth 1996
        +12-23%; Pump 2002 +23%; Yokoyama 1991 +18-20%; Sudheer 2006 +15-24%).
        """
        symp_keep = (
            (1.0 - 0.65 * self._nore_anesthetic_depth)
            * (1.0 - 0.70 * alpha_occ)
            * viability
        )
        prone_mech = 0.06 * self._prone_level
        return (
            prone_mech
            + (
                0.13 * self._reverse_trend_level
                + 0.12 * self._prone_level
                + 0.22 * self._sitting_level
            )
            * symp_keep
            - 0.24 * self._sitting_hbe_drive * viability
        )

    def _position_hr_add(
        self,
        sympathetic_hr_response: float,
        eff_tachy_depth: float,
        viability: float = 1.0,
    ) -> float:
        """Awake upright sitting carotid-unloading tachycardia (bpm).

        Awake 60-degree head-up tilt raises HR +9 bpm (SV -23%, CO -14%), whereas
        20-degree head-up tilt leaves HR unchanged (Bundgaard-Nielsen 2009;
        van Lieshout 2005). General anesthesia, opioids, and beta-blockade blunt
        this response (Ebert 1988; Buhre 2000; Soeding 2013; Nagasaki 2001), and
        a Bezold-Jarisch HBE reverses it.
        """
        if self._sitting_level <= 0.0:
            return 0.0
        return (
            11.5
            * self._sitting_level
            * (1.0 - clamp01(eff_tachy_depth))
            * (1.0 - self._sitting_hbe_drive)
            * sympathetic_hr_response
            * viability
        )

    def _trend_icp_add(self) -> float:
        """Juxtacardiac hydrostatic/compression intracavitary CVP/LAP shift (mmHg) across positions.

        Trendelenburg raises intracavitary CVP/PAOP +4.0 mmHg (Odeberg 1994; Mavrocordatos 2000),
        prone bolster/thoracic compression raises CVP +2.8 mmHg despite lower transmural EDV
        (Toyota and Amaki 1998; McNulty 1992), reverse Trendelenburg lowers CVP -2.6 mmHg (Hirvonen 2000),
        and sitting lowers CVP -3.4 mmHg (Buhre 2000; Dalrymple 1979).
        """
        return (
            4.0 * self._trendelenburg_level
            + 2.8 * self._prone_level
            - 2.6 * self._reverse_trend_level
            - 3.4 * self._sitting_level
        )

    def _trend_mcfp_add(self, mcfp: float | None = None) -> float:
        """Gravitational venous autotransfusion or dependent pooling MCFP shift (mmHg).

        Trendelenburg produces a brief ~+7-9% CO bump fading toward ~+3-4% by 10 min
        (Terai 1995; Geerts 2012). Head-up reverse Trendelenburg and sitting increase
        dependent venous capacitance, scaling the MCFP drop with available filling
        pressure (`mcfp / mcfp_0`) so normovolemic propofol sympatholytic venodilation
        (Robinson 1997; Hoka 1998) produces a proportional venous-return reduction
        rather than double-collapsing driving pressure (Odeberg 1994; Gannedahl 1996;
        Hirvonen 2000; Min 2014; Buhre 2000; Larsen 2014).
        """
        lvl = self._trendelenburg_level
        adp = self._trendelenburg_adapted
        trend_add = 0.0
        if lvl > 0.0 or adp > 0.0:
            surge = max(0.0, lvl - adp)
            unload = max(0.0, adp - lvl)
            hypo_reserve = 1.0 - 0.70 * clamp01((self._volume_deficit_fraction - 0.08) / 0.22)
            trend_add = (0.55 * lvl + 1.25 * surge - 0.55 * unload) * hypo_reserve
        if self._reverse_trend_level > 0.0 or self._sitting_level > 0.0:
            mcfp_ref = self._last_mcfp if mcfp is None else mcfp
            mcfp_scale = clamp(mcfp_ref / self.mcfp_0, 0.25, 1.35)
            rt_drop = -1.95 * self._reverse_trend_level * mcfp_scale
            sit_drop = -3.45 * self._sitting_level * mcfp_scale
        else:
            rt_drop = 0.0
            sit_drop = 0.0
        return trend_add + rt_drop + sit_drop

    def _effective_mcfp(self, mcfp: float, *, include_pneumo: bool = True) -> float:
        """Effective mean circulatory filling pressure (mmHg) including gravitational and splanchnic shifts.

        Positive gravitational/splanchnic additions taper smoothly to zero as stressed
        volume empties (mcfp -> 0), preventing phantom venous return from an empty
        vasculature while leaving normal and mildly hypovolemic filling (mcfp >= 2) unchanged.
        """
        mcfp_add = (self._pneumo_mcfp_add if include_pneumo else 0.0) + self._trend_mcfp_add(mcfp)
        if mcfp_add > 0.0:
            mcfp_add *= clamp01(mcfp / 2.0)
        return max(0.0, mcfp + mcfp_add)

    def trend_elastance_add_for_peep(
        self, peep_cmh2o: float, *, bmi: float = 24.0, pneumo_elastance: float = 0.0,
    ) -> float:
        """Additive chest-wall elastance (cmH2O/L at 60 kg PBW) across surgical positions.

        Head-down Trendelenburg adds visceral load (Fahy 1996; Brandão 2019; Shono 2020),
        prone bolster/sternal support stiffens the anterior chest wall (+5.2 cmH2O/L;
        Palmon 1998; Kumaresan 2018), and head-up reverse Trendelenburg unloads abdominal
        chest-wall load in obesity (Perilli 2000; Valenza 2007).
        """
        peep_val = clamp_finite(float(peep_cmh2o), 0.0, 35.0, 0.0)
        bmi_excess = max(0.0, min(25.0, clamp_finite(float(bmi), 12.0, 80.0, 24.0) - 25.0))
        ecw_add = 0.0
        lvl = self._trendelenburg_level
        if lvl > 0.0:
            peep_keep = 1.0 - 0.38 * clamp01((peep_val - 5.0) / 10.0)
            pneumo_couple = clamp01(max(0.0, float(pneumo_elastance)) / 8.0)
            ecw_add += ((1.2 + 0.08 * bmi_excess) + pneumo_couple * (3.6 + 0.16 * bmi_excess)) * lvl * peep_keep
        if self._prone_level > 0.0:
            # Palmon 1998 / Kumaresan 2018: prone chest-wall elastance rises ~35-50% on standard bolsters.
            ecw_add += (5.2 + 0.06 * bmi_excess) * self._prone_level
        return ecw_add

    def position_chest_wall_stiffness_scale(self, *, bmi: float | None = None) -> float:
        """Multiplicative chest-wall unloading factor (<1 in obese reverse Trendelenburg; Perilli 2000; Valenza 2007)."""
        if self._reverse_trend_level <= 0.0:
            return 1.0
        bmi_val = self.patient.bmi if bmi is None else clamp_finite(float(bmi), 12.0, 80.0, 24.0)
        ob_f = clamp01((bmi_val - 28.0) / 16.0)
        return 1.0 - 0.22 * ob_f * self._reverse_trend_level

    def trend_lung_elastance_add_for_peep(
        self, peep_cmh2o: float, *, bmi: float = 24.0, pneumo_elastance: float = 0.0,
    ) -> float:
        """Additive PEEP-reversible lung elastance (cmH2O/L at 60 kg PBW) from Trendelenburg low FRC.

        Calibrated to isolated Trendelenburg (Fahy 1996) and Trendelenburg plus
        pneumoperitoneum across BMI strata (Brandão 2019; Shono 2020; Tharp 2020; Covotta 2024).
        """
        lvl = self._trendelenburg_level
        if lvl <= 0.0:
            return 0.0
        peep_val = clamp_finite(float(peep_cmh2o), 0.0, 35.0, 0.0)
        bmi_excess = max(0.0, min(25.0, clamp_finite(float(bmi), 12.0, 80.0, 24.0) - 25.0))
        peep_unload_max = 0.72 - 0.25 * clamp01(bmi_excess / 17.0)
        peep_keep = 1.0 - peep_unload_max * clamp01((peep_val - 4.0) / 11.0)
        pneumo_amp = 1.0 + 0.30 * clamp01(max(0.0, float(pneumo_elastance)) / 8.0)
        return (2.8 + 0.18 * bmi_excess) * pneumo_amp * lvl * peep_keep

    def trend_resistance_add_for_peep(self, peep_cmh2o: float, *, bmi: float = 24.0) -> float:
        """Additive small-airway resistance (cmH2O/(L/s)) from Trendelenburg FRC reduction."""
        lvl = self._trendelenburg_level
        if lvl <= 0.0:
            return 0.0
        peep_val = clamp_finite(float(peep_cmh2o), 0.0, 35.0, 0.0)
        bmi_scale = 1.0 + 0.02 * max(0.0, clamp_finite(float(bmi), 12.0, 80.0, 24.0) - 25.0)
        peep_keep = 1.0 - 0.45 * clamp01((peep_val - 5.0) / 10.0)
        return 1.4 * lvl * bmi_scale * peep_keep

    @property
    def trend_closing_pressure_add_cmh2o(self) -> float:
        """Additive BMI-dependent airway closing pressure shift (cmH2O) across positions.

        Head-down Trendelenburg raises closing pressure (Tharp 2020; Ukere 2016), whereas
        obese head-up reverse Trendelenburg (Valenza 2007; Boyce 2003) and prone positioning
        (Kumaresan 2018: end-expiratory PL +5 cmH2O) unload dependent airway closure.
        """
        bmi_excess = max(0.0, min(25.0, self.patient.bmi - 25.0))
        ob_f = clamp01((self.patient.bmi - 26.0) / 18.0)
        shift = 0.0
        if self._trendelenburg_level > 0.0:
            shift += (1.5 + 0.14 * bmi_excess) * self._trendelenburg_level
        if self._reverse_trend_level > 0.0:
            shift -= (0.4 + 3.6 * ob_f) * self._reverse_trend_level
        if self._prone_level > 0.0:
            shift -= (1.5 + 3.0 * ob_f) * self._prone_level
        if self._sitting_level > 0.0:
            shift -= (0.8 + 2.6 * ob_f) * self._sitting_level
        return shift

    def trend_airway_opening_pressure_add_cmh2o(
        self, iap_mmhg: float = 0.0, *, bmi: float | None = None,
    ) -> float:
        """Additive airway opening pressure (cmH2O) in Trendelenburg and Trendelenburg+PnP.

        Calibrated to non-obese (Covotta 2024; Tharp 2020) and obese head-down
        pneumoperitoneum complete airway closure (Grieco 2019b, 2023).
        """
        lvl = self._trendelenburg_level
        if lvl <= 0.0:
            return 0.0
        bmi_val = self.patient.bmi if bmi is None else clamp_finite(float(bmi), 12.0, 80.0, 24.0)
        bmi_excess = max(0.0, min(25.0, bmi_val - 25.0))
        iap_f = clamp01(clamp_finite(float(iap_mmhg), 0.0, 35.0, 0.0) / 15.0)
        return ((1.5 + 0.10 * bmi_excess) + (2.2 + 0.10 * bmi_excess) * iap_f) * lvl

    @property
    def compressions(self) -> bool:
        """Whether chest compressions are in progress."""
        return self._compressions

    @compressions.setter
    def compressions(self, value: bool) -> None:
        if value != self._compressions:
            self._compressions = value
            self.invalidate_state_cache()

    @property
    def rhythm_type(self) -> RhythmType:
        return self._rhythm_type

    @rhythm_type.setter
    def rhythm_type(self, value: RhythmType) -> None:
        if value != self._rhythm_type:
            prev = self._rhythm_type
            self._rhythm_type = value
            self._asystole_recovery_s = 0.0
            self._silent_arrest_s = 0.0
            self._toxic_asystole = False
            if (prev in PULSELESS_RHYTHMS) != (value in PULSELESS_RHYTHMS):
                self._update_pulmonary_coupling(
                    dt=0.0,
                    pao2=self._last_pao2,
                    peep_cmH2O=self._last_peep_cmh2o,
                    f_preload_pit=self.f_preload_pit,
                    sepsis_sev=self.sepsis_severity,
                    pit=self._last_pit,
                )
            self.invalidate_state_cache()

    @property
    def patient_blood_volume(self) -> float:
        """Intravascular blood volume (mL) inside the patient's own vessels (excludes circuit/reservoir)."""
        return max(0.0, self.blood_volume - self.extracorporeal_volume_ml)

    def add_volume(
        self,
        amount_ml: float,
        hematocrit: float = 0.0,
        retention_fraction: float | None = None,
        label: str = "crystalloid",
        *,
        suppress_tde: bool = False,
    ):
        """Add fluid or blood (positive) or remove blood (negative).

        Retained volume above baseline also gives a transient Frank-Starling SV rise
        via tde_sv (unless suppress_tde is set or the patient has HFrEF).
        """
        _volume_add_volume(
            self,
            amount_ml,
            hematocrit,
            retention_fraction,
            label,
            suppress_tde=suppress_tde,
        )

    @property
    def active_blood_volume_ml(self) -> float:
        """Circulating blood volume available for mixing (mL)."""
        return max(1e-6, self.blood_volume)

    @property
    def active_red_cell_volume_ml(self) -> float:
        """Circulating red cell volume available for mixing (mL)."""
        return max(0.0, self.red_cell_volume_ml)

    def _sync_arterial_blood_markers(
        self,
        hct_now: float,
        hb_now: float,
        *,
        circulation: float,
        dt: float | None = None,
    ) -> None:
        """Commit or lag arterial Hct/Hb relative to central blood values."""
        if dt is None or (circulation > 0.0 and dt > 0.0):
            if circulation >= 1.0 and self._arterial_hct == self._last_central_hct and math.isfinite(hct_now):
                self._arterial_hct = clamp(hct_now, 0.0, MAX_HEMATOCRIT)
            elif dt is None:
                self._arterial_hct = clamp(
                    commit_arterial_step(self._arterial_hct, self._last_central_hct, hct_now, circulation),
                    0.0,
                    MAX_HEMATOCRIT,
                )
            else:
                self._arterial_hct = clamp(
                    advance_arterial_lag(
                        self._arterial_hct, self._last_central_hct, hct_now, dt, circulation, 8.0,
                    ),
                    0.0,
                    MAX_HEMATOCRIT,
                )
            if circulation >= 1.0 and self._arterial_hb_conc == self._last_central_hb_conc and math.isfinite(hb_now):
                self._arterial_hb_conc = hb_now if hb_now > 0.0 else 0.0
            elif dt is None:
                self._arterial_hb_conc = max(
                    0.0,
                    commit_arterial_step(self._arterial_hb_conc, self._last_central_hb_conc, hb_now, circulation),
                )
            else:
                self._arterial_hb_conc = max(
                    0.0,
                    advance_arterial_lag(
                        self._arterial_hb_conc, self._last_central_hb_conc, hb_now, dt, circulation, 8.0,
                    ),
                )
        self._last_central_hct = hct_now
        self._last_central_hb_conc = hb_now

    def _update_hb_conc(self, *, commit_arterial: bool = True):
        self.hb_conc = max(0.0, self.hb_mass) / (self.active_blood_volume_ml / 100.0)
        if not commit_arterial:
            return
        self._sync_arterial_blood_markers(
            self.get_hematocrit(), self.hb_conc, circulation=self.fluids._circulation,
        )

    @property
    def arterial_hematocrit(self) -> float:
        """Arterial-sample hematocrit (0-0.70); frozen during zero-flow arrest."""
        hct_now = self.get_hematocrit()
        circ = self.fluids._circulation
        if circ >= 1.0 and self._arterial_hct == self._last_central_hct:
            return hct_now
        return clamp(
            commit_arterial_step(self._arterial_hct, self._last_central_hct, hct_now, circ),
            0.0,
            MAX_HEMATOCRIT,
        )

    @property
    def _vasodil_active_refill_ml(self) -> float:
        """GA-gated active vasodilatory plasma refill water (mL), independent of stressed/unstressed partition."""
        if self._vasodil_refill_ml <= 0.0 or self._vasodil_ga_gate <= 0.0:
            return 0.0
        return self._vasodil_ga_gate * self._vasodil_refill_ml

    @property
    def _vasodil_unstressed_ml(self) -> float:
        """Unstressed venous capacitance occupied by reversible vasodilatory plasma refill (mL)."""
        refill = self._vasodil_refill_ml
        gate = self._vasodil_ga_gate
        if refill <= 0.0 or gate <= 0.0:
            return 0.0
        s_frac = self.config.vasodil_refill_stressed_fraction
        s_clamped = 0.0 if s_frac <= 0.0 else (1.0 if s_frac >= 1.0 else s_frac)
        return (1.0 - s_clamped) * (gate * refill)

    @property
    def coag_plasma_volume_ml(self) -> float:
        """Active plasma volume excluding reversible GA vasodilatory refill (mL)."""
        return max(500.0, self.fluids.active_plasma_l * 1000.0 - self._vasodil_active_refill_ml)

    @property
    def coag_blood_volume_ml(self) -> float:
        """Active blood volume excluding reversible GA vasodilatory refill (mL)."""
        return max(1000.0, self.active_blood_volume_ml - self._vasodil_active_refill_ml)

    @property
    def systemic_interstitial_l(self) -> float:
        """Systemic interstitial fluid volume excluding alveolar extravascular lung water (L)."""
        return max(1e-3, self.fluids.interstitial_l - self.lung_water_ml / 1000.0)

    @property
    def effective_protein_albumin_g_l(self) -> float:
        """Arterial plasma albumin adjusted to exclude reversible GA vasodilatory water dilution (g/L)."""
        pv_l = max(1e-3, self.fluids.active_plasma_l)
        vr_l = min(pv_l - 1e-3, self._vasodil_active_refill_ml / 1000.0)
        return clamp(
            self.fluids.arterial_plasma_albumin_g_l * (pv_l / max(1e-3, pv_l - vr_l)),
            10.5,
            63.0,
        )

    def _endogenous_venous_recruitment(self) -> float:
        """Reflex splanchnic venoconstriction (mL) mobilized by a blood-volume deficit."""
        deficit = max(0.0, (self.blood_volume_0 + self._vasodil_unstressed_ml) - self.patient_blood_volume)
        if deficit <= 0.0:
            return 0.0
        cfg = self.config
        early_deficit = min(deficit, 0.3 * self.blood_volume_0)
        return (
            cfg.venous_recruitment_fraction * early_deficit
            + cfg.severe_venous_recruitment_fraction * (deficit - early_deficit)
        ) * self._venous_tone

    def _anaphylaxis_venous_pool_frac(self) -> float:
        if self._anaphylaxis_severity <= 0.0 or self._anaph_vaso_sev <= 0.0:
            return 0.0
        return min(0.09, self.config.anaphylaxis_pooling_fraction * self._anaph_vaso_sev * self._anaph_cofactor)

    def _non_symp_venous_pooling_frac(
        self, sepsis_sev: float | None = None, *, include_neuraxial: bool = True,
    ) -> float:
        sev = clamp01(self.sepsis_severity) if sepsis_sev is None else sepsis_sev
        total = (
            self.config.sepsis_pooling_fraction * sev
            + self._anaphylaxis_venous_pool_frac()
            + self._protamine_venous_pool_frac
            + self._morphine_venous_pool_frac
            + self._acei_venous_pool_frac
        )
        return total + self._neuraxial_venous_pool_frac if include_neuraxial else total

    def _venous_recruit_availability(
        self,
        *,
        recruited: float | None = None,
        pooling_frac: float | None = None,
    ) -> float:
        """Remaining share (0-1) of unstressed venous capacitance mobilizable by pressors.

        Intact reflex venoconstriction exhausts recruitable splanchnic reserve by
        ~40% blood loss (porcine hemorrhage in Meybohm 2007), whereas sympathetic
        blockade leaves unrecruited unstressed blood mobilizable by exogenous
        alpha-1 agonists above the non-recruitable anatomical floor (canine data
        in Appleton 1985).
        """
        cfg = self.config
        bv0 = max(1.0, self.blood_volume_0)
        min_unstressed = cfg.min_unstressed_volume_fraction * bv0
        pool_f = self._non_symp_venous_pooling_frac() if pooling_frac is None else pooling_frac
        pooling = pool_f * bv0
        rec = self._endogenous_venous_recruitment() if recruited is None else recruited
        shiver_recruit = 0.05 * bv0 * self._shiver_level * self._reflex_alpha_tone
        net_endog = max(0.0, rec + shiver_recruit - pooling)
        endog_exhaustion = clamp01((net_endog / bv0 - 0.045) / 0.105)
        bv_margin = clamp01(((self.patient_blood_volume - self._vasodil_unstressed_ml) - min_unstressed) / (0.15 * bv0))
        return (1.0 - endog_exhaustion) * bv_margin

    def _calc_stressed_volume_impl(self, sepsis_sev: float | None = None, *, signed: bool = False) -> float:
        cfg = self.config
        bv0 = self.blood_volume_0
        non_symp_pool_frac = self._non_symp_venous_pooling_frac(sepsis_sev, include_neuraxial=False)
        non_symp_pooling = non_symp_pool_frac * bv0
        nx_pool_ml = self._neuraxial_venous_pool_frac * bv0
        vasodil_unstressed = self._vasodil_unstressed_ml
        patient_bv = self.patient_blood_volume
        deficit = (bv0 + vasodil_unstressed) - patient_bv
        if deficit > 0.0:
            early_deficit = deficit if deficit < 0.3 * bv0 else 0.3 * bv0
            recruited = (
                cfg.venous_recruitment_fraction * early_deficit
                + cfg.severe_venous_recruitment_fraction * (deficit - early_deficit)
            ) * self._venous_tone
        else:
            recruited = 0.0
        shiver_recruit = 0.05 * bv0 * self._shiver_level * self._reflex_alpha_tone if self._shiver_level > 0.0 else 0.0
        min_unstressed = cfg.min_unstressed_volume_fraction * bv0
        epi_recruit_avail: float | None = None
        anaph_pool_frac = self._anaphylaxis_venous_pool_frac()
        if anaph_pool_frac > 0.0 and self._epi_venous_alpha > 0.0:
            epi_recruit_avail = self._venous_recruit_availability(
                recruited=recruited,
                pooling_frac=non_symp_pool_frac + self._neuraxial_venous_pool_frac,
            )
            # Epinephrine alpha-1 venoconstriction mobilizes a substantial fraction of
            # acute anaphylactic venous pooling back into stressed volume (Dewachter 2009;
            # canine Pwp recovery in Bautista 2002).
            non_symp_pooling = max(
                0.0,
                non_symp_pooling - 0.75 * self._epi_venous_alpha * epi_recruit_avail * (anaph_pool_frac * bv0),
            )
        base_unstressed_raw = self.unstressed_volume + vasodil_unstressed + non_symp_pooling - recruited - shiver_recruit
        base_unstressed = base_unstressed_raw if base_unstressed_raw > min_unstressed else min_unstressed
        if nx_pool_ml > 0.0:
            eff_raw = base_unstressed_raw + nx_pool_ml
            effective_unstressed = eff_raw if eff_raw > min_unstressed else min_unstressed
            nx_effective_ml = effective_unstressed - base_unstressed
            if nx_effective_ml < 0.0:
                nx_effective_ml = 0.0
        else:
            effective_unstressed = base_unstressed
            nx_effective_ml = 0.0
        base_gap = patient_bv - base_unstressed
        if base_gap > 0.0:
            viability = self._brainstem_viability
            base_symp_pool = (
                cfg.propofol_sympathetic_pooling * self._sympathetic_venous_depth * self._sympathetic_gain * viability
            )
            # Midazolam high-opioid venous pooling overlaps non-additively with propofol
            # and caps total sympathetic withdrawal so normovolemic co-induction retains a passive MCFP floor.
            midaz_extra_pool = (
                self._midaz_high_opioid_pooling
                * (1.0 - 0.5 * self._prop_symp_venous_depth)
                * (0.65 + 0.35 * self._sympathetic_gain)
                * viability
            )
            total_symp_pool = min(0.62, base_symp_pool + midaz_extra_pool)
            if total_symp_pool > 0.0:
                if self._epi_venous_alpha > 0.0:
                    if epi_recruit_avail is None:
                        epi_recruit_avail = self._venous_recruit_availability(
                            recruited=recruited,
                            pooling_frac=non_symp_pool_frac + self._neuraxial_venous_pool_frac,
                        )
                    epi_venous = self._epi_venous_alpha * epi_recruit_avail
                else:
                    epi_venous = 0.0
                prop_symp_ml = total_symp_pool * (1.0 - epi_venous) * min(base_gap, self._baseline_stressed_volume)
            else:
                prop_symp_ml = 0.0
            # Neuraxial sympathetic block and propofol/adjunct sympatholysis act on the same
            # splanchnic and lower-body venous capacitance; combine sub-additively while
            # preserving exact single-agent behavior when either pathway is absent.
            if nx_effective_ml > 0.0 and prop_symp_ml > 0.0:
                combined_symp_ml = _drug_combine_positive_gains(
                    (nx_effective_ml, prop_symp_ml), cfg.neuraxial_venous_overlap_p,
                )
            else:
                combined_symp_ml = nx_effective_ml + prop_symp_ml
            available = base_gap - combined_symp_ml
            if available > 0.0:
                raw_stressed = available * self._venous_stressed_fraction + self._pressor_recruitment_ml
            else:
                raw_stressed = available + self._pressor_recruitment_ml
        else:
            # Venous pressor recruitment must overcome any unstressed-capacity deficit
            # continuously before generating positive stressed volume.
            raw_stressed = (patient_bv - effective_unstressed) + self._pressor_recruitment_ml
        signed_stressed = min(raw_stressed, patient_bv - min_unstressed)
        return signed_stressed if signed else max(0.0, signed_stressed)

    def _calc_stressed_volume(self, sepsis_sev: float | None = None) -> float:
        """Stressed volume after drug effects, sepsis pooling, and venous reflexes.

        Sepsis shifts part of baseline volume to unstressed. Propofol's loss of
        sympathetic venous tone pools a share of stressed blood, up to that
        share of the baseline stressed volume, so blood loss mobilizes it and
        fluid loading does not refill it; epinephrine's alpha tone restores it.
        Venoconstriction returns part of any blood-volume deficit to the
        stressed pool, bounded by the non-recruitable anatomical floor so
        vasopressors cannot reverse severe exsanguination without volume.
        """
        return self._calc_stressed_volume_impl(sepsis_sev, signed=False)

    def _update_venous_drug_effects(
        self,
        ce_prop: float,
        ce_phenyl: float,
        pressor_gain: float = 1.0,
        ce_nore: float = 0.0,
        *,
        nore_scale: float = 1.0,
        ce_mil: float = 0.0,
        dex_vasc: float = 0.0,
        ntg_venous_eff: float = 0.0,
        furo_venous_eff: float = 0.0,
    ) -> None:
        """Venous drug effects, normalized to preserve Su's normal-volume response."""
        cfg = self.config
        if (
            ce_prop <= 0.0
            and ce_phenyl <= 0.0
            and ce_mil <= 0.0
            and dex_vasc <= 0.0
            and ntg_venous_eff <= 0.0
            and furo_venous_eff <= 0.0
            and ce_nore <= 1.5 * self._basal_nore_ce
        ):
            self._venous_stressed_fraction = 1.0
            self.venous_return_resistance = self._baseline_venous_resistance
            self._venous_reference_mcfp = self._baseline_stressed_volume / self.cv
            self._pressor_recruitment_ml = 0.0
            return
        propofol = clamp(ce_prop, 0.0, 6.5)
        if propofol > 0.0:
            prop_ref_frac = math.exp(-cfg.propofol_venous_pooling_slope * propofol)
            stressed_fraction = prop_ref_frac
            self.venous_return_resistance = self._baseline_venous_resistance * math.exp(
                -cfg.propofol_venous_resistance_slope * propofol
            )
        else:
            prop_ref_frac = 1.0
            stressed_fraction = 1.0
            self.venous_return_resistance = self._baseline_venous_resistance
        # Nitroglycerin and early extrarenal furosemide venodilation act fractionally on
        # remaining venous stressed volume (preventing unphysical over-drainage when stacked
        # on top of anesthetic sympatholysis; Armstrong 1983; Kaplan 1976; Dikshit 1973).
        if ntg_venous_eff > 0.0:
            stressed_fraction *= 1.0 - cfg.ntg_venous_pooling_fraction * clamp01(ntg_venous_eff)
        if furo_venous_eff > 0.0:
            stressed_fraction *= 1.0 - cfg.furosemide_venous_pooling_fraction * clamp01(furo_venous_eff)
        self._venous_stressed_fraction = stressed_fraction
        # Keep Guyton venous reference normalized to the anesthetic-only baseline so
        # venodilators reduce preload and filling pressures (CVP/LAP).
        self._venous_reference_mcfp = self._baseline_stressed_volume * prop_ref_frac / self.cv
        # Only exogenous norepinephrine above the propofol-shifted baseline recruits veins.
        eff_nore = max(0.0, ce_nore - 1.5 * self._basal_nore_ce) * nore_scale
        nore_recruitment = (
            cfg.nore_venous_recruitment_fraction * self._baseline_stressed_volume * hill_function(
                eff_nore, cfg.nore_c50 * cfg.nore_venous_potency_ratio, 1.0,
            )
            if eff_nore > 0.0
            else 0.0
        )
        phenyl_recruitment = (
            cfg.phenyl_venous_recruitment_fraction * self._baseline_stressed_volume * hill_function(
                ce_phenyl, cfg.phenyl_c50 * cfg.phenyl_venous_potency_ratio, 1.0,
            )
            if ce_phenyl > 0.0
            else 0.0
        )
        # Milrinone PDE-3 venodilation expands unstressed venous capacitance, lowering filling pressure.
        dilator_pooling = (
            cfg.mil_venous_pooling_fraction * self._baseline_stressed_volume * hill_function(
                ce_mil, cfg.mil_c50, cfg.mil_gamma,
            )
            if ce_mil > 0.0
            else 0.0
        )
        # Endogenous venoconstriction exhausts recruitable venous capacitance during
        # intact-reflex hemorrhage (porcine hemorrhage in Meybohm 2007; human venous
        # return in Maas 2013), whereas sympathetic blockade preserves mobilizable
        # capacitance above the anatomical floor (canine data in Appleton 1985).
        if nore_recruitment > 0.0 and phenyl_recruitment > 0.0:
            pressors_raw = _drug_combine_positive_gains(
                (nore_recruitment, phenyl_recruitment), cfg.alpha_venous_overlap_p,
            )
        else:
            pressors_raw = nore_recruitment + phenyl_recruitment
        if dex_vasc > 0.0:
            dex_recruitment = cfg.dex_vasc_venous_fraction * self._baseline_stressed_volume * dex_vasc
            if pressors_raw > 0.0:
                pressors_raw = _drug_combine_positive_gains(
                    (pressors_raw, dex_recruitment), cfg.alpha_venous_overlap_p,
                )
            else:
                pressors_raw = dex_recruitment
        endog_recruited: float | None = None
        pool_frac: float | None = None
        if pressors_raw > 0.0 and pressor_gain > 0.0:
            endog_recruited = self._endogenous_venous_recruitment()
            pool_frac = self._non_symp_venous_pooling_frac()
            vol_recruit_avail = self._venous_recruit_availability(
                recruited=endog_recruited, pooling_frac=pool_frac,
            )
            recruitment = pressors_raw * pressor_gain * vol_recruit_avail - dilator_pooling
        else:
            recruitment = -dilator_pooling
        if recruitment > 0.0:
            if endog_recruited is None:
                endog_recruited = self._endogenous_venous_recruitment()
            if pool_frac is None:
                pool_frac = self._non_symp_venous_pooling_frac()
            min_unstressed = cfg.min_unstressed_volume_fraction * self.blood_volume_0
            max_recruit = (
                max(0.0, self.unstressed_volume - endog_recruited - min_unstressed)
                + self._baseline_stressed_volume * (1.0 - stressed_fraction)
                + pool_frac * self.blood_volume_0
            )
            self._pressor_recruitment_ml = min(recruitment, max_recruit)
        else:
            self._pressor_recruitment_ml = recruitment

    @property
    def cpr_filling_factor(self) -> float:
        """Cardiac filling fraction (0-1) available to generate a compression pulse."""
        return clamp01(self._last_cpr_filling)

    def lumen_map(self, intrinsic_map: float, venous_pressure: float) -> float:
        """Mean arterial lumen pressure (mmHg), floored at venous equilibrium pressure."""
        return clamp(max(intrinsic_map, venous_pressure), 0.0, 300.0)

    @staticmethod
    def _shivering_drive(shiver: float, chronotropy: float, beta_response: float) -> tuple[float, float, float]:
        """Return (delta_hr bpm, sv_factor, svr_factor) from shivering metabolic demand (Ralley 1988)."""
        return 36.0 * shiver * chronotropy, 1.0 + 0.28 * shiver * beta_response, 1.0 / (1.0 + 0.60 * shiver)

    def _compute_renal_perfusion(self, map_mmhg: float, co_l_min: float, sepsis_sev: float) -> float:
        """Renal perfusion fraction (0-1) from MAP, CO, volume deficit, alpha vasoconstriction, and sepsis."""
        low_map = clamp01((map_mmhg - 30.0) / 20.0)
        mid_map = clamp01((map_mmhg - 50.0) / 15.0)
        renal_map_factor = 0.55 * (low_map ** 1.4) + 0.45 * mid_map
        renal_co_factor = clamp01(co_l_min / max(0.2, 0.70 * self.base_co_l_min)) ** 0.7
        hypovol_oliguria = 1.0 - 0.75 * clamp01((self._volume_deficit_fraction - 0.08) / 0.22)
        pressor_svr_est = max(1.0, 1.0 + self.delta_tpr_vasopressors / max(1e-6, self.base_tpr))
        alpha_renal_vasoc = 1.0 - 0.25 * clamp01((pressor_svr_est - 1.35) / 1.2)
        return (
            renal_map_factor
            * renal_co_factor
            * hypovol_oliguria
            * alpha_renal_vasoc
            * (1.0 - 0.12 * sepsis_sev)
            * self._pneumo_renal_factor
        )

    def _crystalloid_elimination_factor(self, co_l_min: float, sepsis_sev: float) -> float:
        """Non-MAP crystalloid elimination suppression from hypovolemia, low CO, and sepsis.

        Drobin and Hahn 1999: 450 and 900 mL hemorrhage reduced Ringer's elimination
        by 59% and 68% despite modest MAP drops, whereas normovolemic phenylephrine
        preserves or raises k10 via pressure diuresis (ovine data in Vane 2004; human data in Li 2012).
        """
        renal_co_factor = clamp01(co_l_min / max(0.2, 0.70 * self.base_co_l_min)) ** 0.7
        non_cryst_bv = max(
            0.0,
            self._circulating_blood_volume - self._vasodil_unstressed_ml - self.crystalloid.central_ml,
        )
        non_cryst_deficit = max(
            0.0, (self.blood_volume_0 - non_cryst_bv) / max(1.0, self.blood_volume_0)
        )
        eff_deficit = max(self._volume_deficit_fraction, non_cryst_deficit)
        hypovol_k10 = 1.0 - 0.80 * eff_deficit / (eff_deficit + 0.045)
        return renal_co_factor * hypovol_k10 * (1.0 - 0.12 * sepsis_sev) * self._pneumo_renal_factor

    def get_hematocrit(self) -> float:
        rc = self.red_cell_volume_ml
        bv = self.blood_volume
        hct = (rc if rc > 0.0 else 0.0) / (bv if bv > 1e-6 else 1e-6)
        return 0.0 if hct < 0.0 else (MAX_HEMATOCRIT if hct > MAX_HEMATOCRIT else hct)

    @staticmethod
    def calc_oxygen_content(hb_g_dl: float, sao2_frac: float, pao2: float) -> float:
        sao2_frac = clamp01(sao2_frac)
        return hb_g_dl * 1.34 * sao2_frac + 0.003 * pao2

    def compute_do2_ratio(self, sao2_frac: float, pao2: float, co_l_min: float) -> float:
        caO2 = self.calc_oxygen_content(self.hb_conc, sao2_frac, pao2)
        do2 = caO2 * max(0.0, co_l_min) * 10.0
        if self.baseline_do2 <= 0:
            return 1.0
        ratio = do2 / self.baseline_do2
        return clamp(ratio, 0.0, 2.0)

    def _tamponade_vr_terms(self) -> tuple[float, float]:
        """Return (tamp_mcfp_add, vr_floor_rap) for Guyton venous-return ceiling under tamponade."""
        p_peri_tamp = self._tamponade_p_peri
        if p_peri_tamp <= 0.0:
            return 0.0, 0.0
        tamp_mcfp_add = (
            16.0
            * math.tanh(0.68 * max(0.0, p_peri_tamp - self.config.rap_baseline) / 16.0)
            * self._tamponade_venous_keep
        )
        return tamp_mcfp_add, max(0.0, p_peri_tamp - 1.0)

    def closed_circuit_vr_max_l_min(self, sepsis_sev: float | None = None) -> float:
        """Maximum Guyton venous return (RAP -> 0 Starling-resistor plateau, L/min)."""
        stressed_vol = self._calc_stressed_volume(sepsis_sev)
        mcfp = stressed_vol / self.cv if self.cv > 0.0 else self.mcfp_0
        tamp_mcfp_add, vr_floor_rap = self._tamponade_vr_terms()
        eff_mcfp = self._effective_mcfp(mcfp) + tamp_mcfp_add
        eff_rvr = max(0.1, self.venous_return_resistance * self._pneumo_rvr_factor * self._position_rvr_factor())
        return max(0.0, eff_mcfp - vr_floor_rap) * self._last_starling_keep / eff_rvr

    def cpb_venous_drainage_inputs(self) -> tuple[float, float, float, float]:
        """Return (signed_stressed_ml, eff_mcfp, drain_conductance_scale, outflow_backpressure_mmhg)."""
        stressed_ml = self._calc_stressed_volume_impl(signed=True)
        mcfp_raw = max(0.0, stressed_ml) / self.cv if self.cv > 0.0 else self.mcfp_0
        tamp_mcfp_add, vr_floor_rap = self._tamponade_vr_terms()
        eff_mcfp = self._effective_mcfp(mcfp_raw) + tamp_mcfp_add
        rvr_scale = max(1.0, self._pneumo_rvr_factor * self._position_rvr_factor())
        drain_conductance_scale = clamp(self._last_starling_keep / rvr_scale, 0.0, 1.0)
        return stressed_ml, eff_mcfp, drain_conductance_scale, vr_floor_rap

    def _lap(self, preload_factor: float) -> float:
        """Left atrial pressure (mmHg) from LV filling relative to baseline."""
        if self._has_stiff_lv:
            return self._lap_hf_scale * math.expm1(self._lap_hf_gain * preload_factor)
        return self.config.lap_scale * math.expm1(self.config.lap_preload_gain * preload_factor)

    @property
    def lung_water_ml_kg(self) -> float:
        """Extravascular lung water above normal, mL/kg predicted body weight."""
        return self.lung_water_ml / self._pbw

    @property
    def _circulating_blood_volume(self) -> float:
        """Systemic circulating blood volume (mL), counting open-CPB reservoir blood in the pool."""
        ext = max(0.0, self.extracorporeal_volume_ml)
        circ_ext = max(0.0, ext - self._cpb_reservoir_ml) if self._cpb_open_drainage else ext
        return max(0.0, self.blood_volume - circ_ext)

    @property
    def _volume_deficit_fraction(self) -> float:
        """Fractional blood-volume deficit below resting baseline (0 when normo/hypervolemic)."""
        bv0 = self.blood_volume_0
        if bv0 <= 0.0:
            return 0.0
        ext = self.extracorporeal_volume_ml
        if ext <= 0.0:
            circ_bv = self.blood_volume if self.blood_volume > 0.0 else 0.0
        else:
            circ_ext = max(0.0, ext - self._cpb_reservoir_ml) if self._cpb_open_drainage else ext
            circ_bv = self.blood_volume - circ_ext
            if circ_bv < 0.0:
                circ_bv = 0.0
        eff_circ = circ_bv - self._vasodil_unstressed_ml
        diff = bv0 - eff_circ
        return diff / bv0 if diff > 0.0 else 0.0

    def apply_osmotic_plasma_shift(self, delta_ml: float) -> None:
        """Apply the intravascular plasma share of transcellular osmotic free-water movement."""
        if not math.isfinite(delta_ml) or delta_ml == 0.0:
            return
        ext_vol = max(0.0, self.extracorporeal_volume_ml)
        min_bv = max(
            BLOOD_VOLUME_MIN + ext_vol,
            self.active_red_cell_volume_ml / MAX_HEMATOCRIT,
        )
        max_gain = max(0.0, (self.systemic_interstitial_l - 1.0) * 1000.0)
        applied = clamp(delta_ml, min(0.0, min_bv - self.blood_volume), max_gain)
        if applied == 0.0:
            return
        if applied < 0.0 and (self.crystalloid.central_ml > 0.0 or self.crystalloid.interstitial_ml > 0.0):
            active_pl = self.fluids.active_plasma_l
            plasma_share = active_pl / max(1e-6, active_pl + self.fluids.interstitial_l)
            ecf_out_ml = -applied / max(0.05, plasma_share)
            isf_out_ml = max(0.0, ecf_out_ml + applied)
            c_take = min(self.crystalloid.central_ml, -applied)
            self.crystalloid.central_ml -= c_take
            i_need = isf_out_ml + (-applied - c_take)
            i_take = min(self.crystalloid.interstitial_ml, i_need)
            self.crystalloid.interstitial_ml -= i_take
            rem = i_need - i_take
            if rem > 0.0 and self.crystalloid.central_ml > 0.0:
                self.crystalloid.central_ml = max(0.0, self.crystalloid.central_ml - rem)
        self.fluids.shift_osmotic_plasma_water(applied)
        self.blood_volume += applied
        self.total_osmotic_plasma_shift_ml += applied
        self._update_hb_conc()

    @property
    def _reversible_o2_loss(self) -> float:
        """Shared ceiling for acute coronary ischemia, post-ischemic stunning, and myocardial hypoxia."""
        return max(
            0.50 * self.coronary.ischemia,
            self.coronary.ischemic_stunning,
            self.config.hypoxia_sv_depression * self.myocardial_hypoxia,
        )

    def _frank_starling(
        self, preload_factor: float, inotropy: float = 1.0, *, passive_cpr: bool = False,
    ) -> float:
        """Preload response with a plateau at normal filling (Rebet 2016; Sherry 1995)."""
        pf = clamp(preload_factor, 0.0, 1.0)
        if not passive_cpr and self.patient.heart_failure == "hfref" and pf > 0.0:
            # HFrEF starts on a flatter upper Starling limb (Sherry 1995).
            pf += pf * pf * (1.0 - pf)
        elif not passive_cpr and self._aortic_stenosis and 0.0 < pf < 1.0:
            # Concentric LVH in severe AS sits on a steeper diastolic filling curve,
            # making stroke volume more sensitive to venous preload loss.
            pf = pf ** 1.30
        normalized = (1.0 - math.exp(-2.0 * pf)) / self._frank_starling_baseline_raw
        return max(0.0, inotropy * normalized)

    def _calc_hemorrhage_response(self, vol_deficit: float | None = None) -> tuple:
        """HR and TPR multipliers by ATLS hemorrhage class, added to the baroreflex."""
        if self.blood_volume_0 <= 0:
            return 1.0, 1.0

        if vol_deficit is None:
            vol_deficit = self._volume_deficit_fraction
        if vol_deficit <= 0.0:
            return 1.0, 1.0

        if vol_deficit < 0.15:
            # Class I
            hr_mult = 1.0 + 0.15 * (vol_deficit / 0.15)
            tpr_mult = 1.0 + 0.08 * (vol_deficit / 0.15)
        elif vol_deficit < 0.30:
            # Class II
            progress = (vol_deficit - 0.15) / 0.15
            hr_mult = 1.15 + 0.20 * progress
            tpr_mult = 1.08 + 0.12 * progress
        elif vol_deficit < 0.45:
            # Class III: peak compensation
            progress = (vol_deficit - 0.30) / 0.15
            hr_mult = 1.35 + 0.25 * progress
            tpr_mult = 1.20 + 0.10 * progress
        else:
            # Class IV: decompensation
            progress = min(1.0, (vol_deficit - 0.45) / 0.25)
            hr_mult = max(0.8, 1.60 - 0.80 * progress)
            tpr_mult = max(0.5, 1.30 - 0.80 * progress)

        return hr_mult, tpr_mult

    def _calc_epi_effects(
        self, ce_epi: float, ce_pressor: float, ce_high_pressor: float,
        beta1_dr: float = 1.0, alpha_dr: float = 1.0,
        *, distributive_tpr_offset: float | None = None,
        vol_deficit: float | None = None,
    ) -> tuple[float, float, float]:
        """Return direct chronotropy, SV factor, and baseline-relative SVR factor."""
        dist_offset = (
            self._distributive_tpr_offset(
                clamp01(self._sepsis_severity),
                self._anaph_vaso_sev if self._anaphylaxis_severity > 0.0 else 0.0,
            )
            if distributive_tpr_offset is None
            else distributive_tpr_offset
        )
        vasc_tone_ratio = clamp((self.tpr + dist_offset) * self._inv_base_tpr, 0.15, 1.0)
        return _drug_calc_epi_effects(
            self.config,
            ce_epi,
            ce_pressor,
            ce_high_pressor,
            self._epi_beta2_effect,
            self.ce_sevo,
            self._age_chronotropy,
            self._hf_beta_hr,
            self._hf_beta_sv,
            vasc_tone_ratio,
            self._volume_deficit_fraction if vol_deficit is None else vol_deficit,
            beta1_dr=beta1_dr,
            alpha_dr=alpha_dr,
        )

    def _chronic_pvr_baseline(self) -> float:
        """Baseline chronic structural PVR multiplier (chronic PH and COPD remodeling)."""
        return self._ph_base_pvr_factor * (1.0 + 0.45 * self.patient.copd_severity)

    def _pvr_upper_cap(self) -> float:
        """Maximum pre-vasodilator PVR multiplier for current chronic and acute load."""
        cfg = self.config
        base_pvr_cap = (
            self._chronic_pvr_baseline() * 2.5
            if self._pulmonary_hypertension
            else cfg.pvr_max_factor
        )
        prot_pvr = self._protamine_pvr_factor
        emb_pvr = self._embolic_pvr_factor
        if prot_pvr <= 1.1 and emb_pvr <= 1.1:
            return base_pvr_cap
        return max(
            base_pvr_cap,
            base_pvr_cap + (6.0 - cfg.pvr_max_factor) * clamp01((prot_pvr - 1.1) / 0.5),
            base_pvr_cap + (15.0 - cfg.pvr_max_factor) * clamp01((emb_pvr - 1.1) / 0.5),
        )

    def _pulmonary_vasodilator_multiplier(self, pre_dil_pvr: float) -> float:
        """Combined pulmonary vasodilator multiplier evaluated on pre-vasodilator PVR tone."""
        dil = 1.0
        if self._mil_pvr_factor != 1.0:
            dil *= self._mil_pvr_factor
        if self._dobu_pvr_factor != 1.0:
            dil *= self._dobu_pvr_factor
        if self._ntg_pvr_factor != 1.0:
            dil *= self._ntg_pvr_factor
        if self._nicardipine_pvr_drop > 0.0 or self._clevidipine_pvr_drop > 0.0:
            # Nicardipine and clevidipine share vascular L-type Ca2+ channels and reduce
            # PVR more strongly when pulmonary vascular tone is elevated (Aroney 1989;
            # Bernard 1992; Vincent 1997; Kieler-Jensen 2000).
            tone_excess = clamp01((pre_dil_pvr - 1.0) / 0.50)
            nic_pvr_d = self._nicardipine_pvr_drop * (0.35 + 0.65 * tone_excess)
            clev_pvr_d = self._clevidipine_pvr_drop * (0.55 + 0.45 * tone_excess)
            dhp_pvr_cap = 0.22 + 0.13 * tone_excess
            dhp_pvr_drop = bounded_saturation_pool(dhp_pvr_cap, nic_pvr_d, clev_pvr_d)
            dil *= max(0.65, 1.0 - dhp_pvr_drop)
        if self._adenosine_pvr_factor != 1.0:
            dil *= self._adenosine_pvr_factor
        return dil

    def _calc_base_pvr_pre_dil(self, pao2: float, peep_cmH2O: float | None = None) -> float:
        """Structural, hypoxic, PEEP, embolic, protamine, OLV, pneumoperitoneum, and prone PVR before vasodilators."""
        cfg = self.config
        chronic_pvr = self._chronic_pvr_baseline()
        pvr_factor = chronic_pvr
        if pao2 < cfg.pvr_o2_threshold:
            denom = max(1.0, cfg.pvr_o2_threshold - cfg.pvr_o2_floor)
            frac = clamp01((cfg.pvr_o2_threshold - pao2) / denom)
            # Volatile anesthetics and milrinone blunt HPV (Lumb and Slinger 2015; Beck 2001; Kellow 1995).
            pvr_factor *= 1.0 + (cfg.pvr_o2_max_factor - 1.0) * frac * self._hpv_keep_factor
        if peep_cmH2O is not None:
            peep_excess = max(0.0, peep_cmH2O - cfg.pvr_peep_ref)
            pvr_factor *= 1.0 + cfg.pvr_peep_slope * peep_excess

        if self._protamine_pvr_factor != 1.0:
            pvr_factor *= self._protamine_pvr_factor
        if self._embolic_pvr_factor != 1.0:
            pvr_factor *= self._embolic_pvr_factor
        if self._olv_pvr_factor != 1.0:
            pvr_factor *= self._olv_pvr_factor
        if self._pneumo_pvr_factor != 1.0:
            pvr_factor *= self._pneumo_pvr_factor
        if self._prone_level > 0.0:
            # Vieillard-Baron 2007: prone dorsal recruitment unloads acute elevated PVR/RV afterload,
            # normalized against chronic PH/COPD remodeling so normal-lung chronic PH does not drop.
            acute_ratio = pvr_factor / max(1.0, chronic_pvr)
            if acute_ratio > 1.35:
                pvr_factor = max(
                    chronic_pvr,
                    pvr_factor * (1.0 - 0.18 * self._prone_level * clamp01((acute_ratio - 1.35) / 1.0)),
                )
        return pvr_factor

    def _calc_base_pvr_factor(
        self,
        pao2: float,
        peep_cmH2O: float | None = None,
        *,
        pre_dil: float | None = None,
    ) -> float:
        """Structural, hypoxic, PEEP, embolic, protamine, pneumoperitoneum, and inodilator PVR multiplier."""
        base_pre = self._calc_base_pvr_pre_dil(pao2, peep_cmH2O) if pre_dil is None else pre_dil
        capped_pre_dil = min(base_pre, self._pvr_upper_cap())
        return max(0.2, capped_pre_dil * self._pulmonary_vasodilator_multiplier(capped_pre_dil))

    def _calc_pvr_factor(
        self,
        pao2: float,
        peep_cmH2O: float | None = None,
        *,
        base_pre_dil: float | None = None,
    ) -> float:
        """PVR multiplier from structural/crisis load plus PaCO2, N2O, ketamine, alpha-1 pressor, and dexmedetomidine vasomotor tone."""
        pre_dil = self._calc_base_pvr_pre_dil(pao2, peep_cmH2O) if base_pre_dil is None else base_pre_dil
        # Vasomotor PVR modifiers act on recruitable/muscular pulmonary vessels;
        # under extreme fixed mechanical embolism, fractional vasomotor modulation tapers modestly.
        mech_open = 1.0 / (1.0 + 0.15 * max(0.0, self._embolic_pvr_factor - 1.0))
        if self._co2_pvr_factor != 1.0:
            pre_dil *= 1.0 + (self._co2_pvr_factor - 1.0) * mech_open
        if self._n2o_pvr_factor != 1.0:
            pre_dil *= 1.0 + (self._n2o_pvr_factor - 1.0) * mech_open
        if self._ketamine_pvr_factor != 1.0:
            pre_dil *= 1.0 + (self._ketamine_pvr_factor - 1.0) * mech_open
        if self._alpha_pvr_factor != 1.0:
            pre_dil *= 1.0 + (self._alpha_pvr_factor - 1.0) * mech_open
        if self._dex_pvr_factor != 1.0:
            pre_dil *= 1.0 + (self._dex_pvr_factor - 1.0) * mech_open
        # Cap pre-vasodilator vasoconstrictor load before applying pulmonary vasodilators so
        # rescue milrinone/NTG/DHP remain responsive when structural+vasomotor load exceeds max_pvr.
        max_pvr = self._pvr_upper_cap()
        capped_pre_dil = min(pre_dil, max_pvr)
        pvr_factor = capped_pre_dil * self._pulmonary_vasodilator_multiplier(capped_pre_dil)
        return clamp(pvr_factor, 0.2, max_pvr)

    @property
    def _electrically_silent(self) -> bool:
        max_block = max(self.sodium_block, self.hyperkalemia_block, self.magnesium_block)
        if max_block >= SILENT_BLOCK:
            self._silent_block_latched = True
        elif max_block < SILENT_BLOCK - 0.03:
            self._silent_block_latched = False
        return self.coronary.electrically_silent or self._silent_block_latched

    def _effective_lap(self) -> float:
        eq_p = max(
            self._last_mcfp,
            self._last_pit + self._pneumo_icp_add + max(0.0, self._trend_icp_add()),
            self._last_rap,
        )
        return self._last_lap + self._pulm_arrest_blend * (eq_p - self._last_lap)

    def _effective_lap_tm(self) -> float:
        eq_tm = max(0.0, self._last_mcfp - max(0.0, self._last_pit) - self._tamponade_p_peri)
        return self._last_lap_tm + self._pulm_arrest_blend * (eq_tm - self._last_lap_tm)

    def _pit_preload_factor(self, pit: float) -> float:
        delta_pit = pit - self.config.pit_0
        raw = (
            1.0 / (1.0 + self.config.alpha_peep * delta_pit)
            if delta_pit >= 0.0
            else 1.0 + self.config.alpha_peep * (-delta_pit)
        )
        return clamp(raw, 0.0, 1.4)

    def sync_electrolyte_effects(
        self,
        ph_for_ca: float | None = None,
        *,
        invalidate_cache: bool = True,
    ) -> None:
        """Synchronize calcium, potassium, and magnesium cardiovascular/conduction modifiers."""
        prev_ca_sv = self._ca_sv_factor
        prev_ca_tpr = self._ca_tpr_factor
        prev_hk = self.hyperkalemia_block
        prev_mg_blk = self.magnesium_block
        prev_mg_svr = self._mg_svr_factor
        prev_mg_sv = self._mg_sv_factor
        eff_ph = (
            self.fluids.resting_ph
            if ph_for_ca is None or not math.isfinite(ph_for_ca)
            else ph_for_ca
        )
        base_ica = self.fluids.calcium_set_point
        # Membrane protection against hyperkalemia depends on exogenous calcium or
        # true pH-independent calcium excess, never acidemia-dissociated iCa.
        ica, ica_membrane = self.fluids.arterial_ionized_calcium_pair(eff_ph)
        potassium = self.fluids.arterial_potassium
        magnesium = self.fluids.arterial_magnesium
        elec_key = (ica, ica_membrane, potassium, magnesium)
        if elec_key == self._last_elec_key:
            return
        self._last_elec_key = elec_key
        # Lang 1988; Denlinger 1975: blood ionized calcium drives myocardial
        # contractility directly without hypercalcemic vasoconstriction.
        hypocalcemia = clamp01((base_ica - ica) / 0.70)
        hypercalcemia = clamp01((ica - base_ica) / 0.42)
        self._ca_sv_factor = 1.0 - 0.42 * hypocalcemia + 0.22 * hypercalcemia
        self._ca_tpr_factor = 1.0 - 0.26 * hypocalcemia
        ca_protection = 1.5 * clamp((ica_membrane - base_ica) / 0.40, -0.4, 1.0)
        eff_k = potassium - ca_protection
        self.effective_potassium = max(0.0, eff_k)
        self.hyperkalemia_block = clamp01((eff_k - 6.2) / 3.0)
        self.hyperkalemia_arrhythmia = clamp01((eff_k - 6.8) / 2.2)

        # Lu and Nightingale 2000: hypermagnesemia causes dose-dependent vasodilation,
        # myocardial depression, PR/QRS widening (>5.5 mmol/L), AV block (>7.5 mmol/L),
        # and asystole (>12.5 mmol/L), directly antagonized by ionized calcium.
        ca_mg_antag = clamp((ica_membrane - base_ica) / 0.45, 0.0, 0.65)
        eff_mg = 0.8 + max(0.0, magnesium - 0.8) * (1.0 - ca_mg_antag)
        self.effective_magnesium = eff_mg
        if eff_mg > 1.2:
            self._mg_svr_factor = 1.0 - 0.38 * clamp01((eff_mg - 1.2) / 6.8)
            self._mg_sv_factor = 1.0 - 0.35 * clamp01((eff_mg - 3.5) / 7.5)
            self.magnesium_block = clamp01((eff_mg - 5.5) / 7.1)
        else:
            self._mg_svr_factor = 1.0
            self._mg_sv_factor = 1.0
            self.magnesium_block = 0.0
        if invalidate_cache and (
            self._ca_sv_factor != prev_ca_sv
            or self._ca_tpr_factor != prev_ca_tpr
            or self.hyperkalemia_block != prev_hk
            or self.magnesium_block != prev_mg_blk
            or self._mg_svr_factor != prev_mg_svr
            or self._mg_sv_factor != prev_mg_sv
        ):
            self.invalidate_state_cache()

    def _compute_blood_viscosity_tpr(self, current_hct: float, temp_c: float) -> float:
        delta_hct = current_hct - self.baseline_hct
        ecmo_visc_share = clamp01(self._ecmo_arterial_flow_l_min / max(1.0, self.base_co_l_min))
        hct_visc_slope = 0.25 + 1.75 * ecmo_visc_share
        base_hct_visc = 1.0 + hct_visc_slope * delta_hct
        if temp_c < 35.0:
            cold_dt = 35.0 - temp_c
            temp_visc = 1.0 + (0.024 * cold_dt + 0.0018 * cold_dt * cold_dt) * (0.55 + 1.1 * current_hct)
            return clamp(base_hct_visc * temp_visc, 0.55, 1.85)
        return clamp(base_hct_visc, 0.55, 1.15)

    def _effective_hct_viscosity_tpr(self, current_hct: float, temp_c: float, *, hct_drop: float | None = None) -> float:
        """Combined viscosity and acute normovolemic anemia vasodilatory TPR multiplier (Ickx 2000)."""
        if hct_drop is None:
            eff_pbv = self.patient_blood_volume - self._vasodil_unstressed_ml
            normo_gate = clamp01((eff_pbv / max(1.0, self.blood_volume_0) - 0.80) / 0.15)
            hct_drop = clamp01((self._hct_ref - current_hct) / 0.12) * normo_gate * self._hf_anemia_reserve
        return self._compute_blood_viscosity_tpr(current_hct, temp_c) * (1.0 - 0.22 * hct_drop)

    def sync_blood_viscosity(self, temp_c: float = 37.0) -> None:
        """Recompute hematocrit/temperature blood viscosity TPR factor immediately."""
        new_visc = self._effective_hct_viscosity_tpr(self.arterial_hematocrit, temp_c)
        if abs(new_visc - self._hct_viscosity_tpr) > 1e-7:
            self._hct_viscosity_tpr = new_visc
            self.invalidate_state_cache()

    def _cpr_flow_factors(self, eff_tpr: float) -> tuple[float, float, float, float, float]:
        """Return (cpr_co, cpr_filling, pulse_mult, rap_leaning_add, pit_excess)."""
        load = max(0.2, eff_tpr * self._inv_base_tpr)
        afterload = (1.0 + COMPRESSION_AFTERLOAD_COUPLING) / (1.0 + COMPRESSION_AFTERLOAD_COUPLING * load)
        cpr_filling = self._last_cpr_filling
        co_mult, pulse_mult, rap_leaning_add = compression_quality_factors(
            self.cpr_rate, self.cpr_depth_cm, self.cpr_recoil,
        )
        # Positive ventilatory intrathoracic pressure during CPR impedes decompression
        # venous return and perfusion: porcine auto-triggering lowered aortic pressure
        # and CPP without raising RAP (Tan 2017), porcine IPPV lowered MAP, CO, and
        # ROSC vs CPAP (Kleinsasser 2002), and canine PEEP lowered carotid flow (Ido 1982).
        pit_excess = max(0.0, self._cpr_pit_smooth + 0.25)
        cpr_itp_flow_keep = 1.0 / (1.0 + 0.16 * pit_excess)
        # Mazer 2003 / Douma 2020: prone chest compressions generate higher systolic
        # (+23 mmHg: 72 vs 48) and mean arterial (+14 mmHg: 46 vs 32) pressure than supine CPR.
        prone_co_boost = 1.0 + 0.48 * self._prone_level
        prone_pulse_boost = 1.0 + 0.35 * self._prone_level
        cpr_co = (
            COMPRESSION_OUTPUT_FRACTION
            * self.base_co_l_min
            * cpr_filling
            * afterload
            * co_mult
            * cpr_itp_flow_keep
            * prone_co_boost
        )
        return cpr_co, cpr_filling, pulse_mult * prone_pulse_boost, rap_leaning_add, pit_excess

    def _cpr_venous_and_leaning(
        self,
        co: float,
        cpr_perf: float,
        cpr_filling: float,
        rap_leaning_add: float,
        pit_excess: float,
    ) -> tuple[float, float]:
        """Return (cpr_venous_pressure, eff_leaning_rap) accounting for Guyton RAP, leaning, and ITP."""
        # Venous return, (MCFP - RAP) / resistance, sets atrial pressure; pleural
        # pressure (PTX; porcine CPR hyperventilation raising diastolic RAP and
        # lowering CPP in Aufderheide 2004, with bounded RAP transmission in porcine
        # ACD+ITV Voelckel 2001) and incomplete chest-wall recoil (porcine Zuercher 2010)
        # raise diastolic RAP and deduct from net coronary/cerebral driving pressure.
        # Deduct pleural elevation already in _last_rap so tension PTX never double-counts.
        guyton_cpr_vp = max(0.0, self._last_mcfp - co * self.venous_return_resistance)
        cpr_base_vp = max(self._last_rap, guyton_cpr_vp)
        pit_already_in_base = max(0.0, self._last_rap - guyton_cpr_vp)
        fill_gate = clamp01(cpr_filling / 0.20)
        cpr_itp_rap = max(0.0, 6.5 * math.tanh(pit_excess / 4.5) - pit_already_in_base) * fill_gate
        raw_rap_add = rap_leaning_add * fill_gate + cpr_itp_rap
        return cpr_base_vp + raw_rap_add, min(raw_rap_add, cpr_perf)

    def _cpr_active_weight(self, eff_tpr: float | None = None, *, intrinsic_co: float | None = None) -> float:
        """Return fresh effective CPR contribution weight (0-1), excluding overridden full-flow pump, beating heart, or clamp."""
        if not self._compressions or self._aortic_cross_clamp or self._cardioplegia_arrest:
            return 0.0
        pump_flow = self._ecmo_arterial_flow_l_min
        if eff_tpr is None and intrinsic_co is None and self._cached_state is not None:
            return self._cached_state.cpr_weight
        tpr_ref = self._last_eff_tpr if eff_tpr is None else eff_tpr
        cpr_co, _, _, _, _ = self._cpr_flow_factors(tpr_ref)
        if cpr_co <= 0.0:
            return 0.0
        ico = self._last_intrinsic_co if intrinsic_co is None else intrinsic_co
        cpr_cut_flow = max(0.1, 1.8 * cpr_co)
        pump_w = 1.0 if pump_flow <= 0.0 else clamp01(1.0 - pump_flow / cpr_cut_flow)
        # Taper CPR hemodynamic weight smoothly as native intrinsic output overtakes CPR flow
        # (porcine pseudo-EMD to beating-heart transition in Paradis 2012; Xu 2016; Marill 2026).
        native_w = clamp01(1.0 - max(0.0, ico - 1.2 * cpr_co) / max(0.1, cpr_co))
        return pump_w * native_w

    @staticmethod
    def _pregnancy_caval_compression_weight(position: str) -> float:
        """Relative gravid IVC compression by posture (left_lateral = 0, supine = 1).

        Milsom and Forssman 1984 (n=20 term): right lateral retains ~62% of supine CO/SV loss,
        whereas upright posture relieves uterine IVC compression. Higuchi 2015 (MRI): >=30 deg
        left tilt relieves IVC compression. Saravanakumar 2016 (obese MRI): 15 deg reverse
        Trendelenburg gives only modest (~10-15%) partial relief while most compression persists.
        """
        if position in ("left_lateral", "sitting"):
            return 0.0
        if position == "prone":
            return 0.20
        if position == "right_lateral":
            return 0.62
        if position == "reverse_trendelenburg":
            return 0.85
        return 1.0

    def _position_preload_target(self) -> float:
        if self._supine_output_loss <= 0.0:
            return 1.0
        w = self._pregnancy_caval_compression_weight(self.position)
        if w <= 0.0:
            return 1.0
        if w >= 1.0:
            return self._supine_preload
        loss_eff = self._supine_output_loss * w
        return -math.log(1.0 - (1.0 - loss_eff) * (1.0 - math.exp(-2.0))) / 2.0

    def _reset_position_levels(self) -> None:
        self._position_preload = self._position_preload_target()
        self._trendelenburg_level = 1.0 if self.position == "trendelenburg" else 0.0
        self._trendelenburg_adapted = self._trendelenburg_level
        self._reverse_trend_level = 1.0 if self.position == "reverse_trendelenburg" else 0.0
        self._prone_level = 1.0 if self.position == "prone" else 0.0
        self._sitting_level = 1.0 if self.position == "sitting" else 0.0
        self._sitting_hbe_drive = 0.0

    @staticmethod
    def _approach_unit(val: float, target: float, alpha: float) -> float:
        if val == target:
            return val
        val += (target - val) * alpha
        if target == 0.0 and val < 1e-5:
            return 0.0
        if target == 1.0 and 1.0 - val < 1e-5:
            return 1.0
        return val

    def _clamp_sinus_hr(self, sinus_raw: float) -> float:
        if sinus_raw > self._sinus_knee:
            sinus_span = max(1.0, self._sinus_ceil - self._sinus_knee)
            sinus_raw = self._sinus_knee + sinus_span * math.tanh((sinus_raw - self._sinus_knee) / sinus_span)
        return clamp(sinus_raw, HR_MIN, HR_MAX)

    def _set_acid_base_factors(self, ph_eff: float) -> None:
        # Severe acidemia depresses myocardial contractility and adrenergic
        # responsiveness (extrapolated from isolated failing human myocardium at pH 7.2
        # in Schotola 2012) plus direct arteriolar tone, evaluated on 37 °C alpha-stat pH.
        self.acidosis_factor = 1.0 - 0.7 * clamp01((7.2 - ph_eff) / 0.4)
        self._acidosis_vasodilation = 1.0 - 0.25 * clamp01((7.10 - ph_eff) / 0.30)
        # Conservative calibration for alkalemic vasodilation above pH 7.50
        # (anchored to 7.5% NaHCO3 in halothane volunteers, Kaplan 1975).
        self._alkalosis_vasodilation = 1.0 - 0.25 * clamp01((ph_eff - 7.50) / 0.20)

    def _compute_co2_pvr_factor(self, paco2: float) -> float:
        # PaCO2 pulmonary vascular reactivity (Kiely 1996: ~+30%/+10 mmHg; Balanos 2003 hypocapnic fall).
        d_paco2 = paco2 - self._paco2_set
        if d_paco2 > 0.0:
            return 1.0 + 0.50 * hill_function(d_paco2, 9.0, 1.5)
        return max(0.82, 1.0 + 0.012 * d_paco2)

    def _compute_vc_threshold(self, thermo_depth: float, opioid_cv: float) -> float:
        opioid_thermo = hill_function(opioid_cv, 3.0, 1.5) if opioid_cv > 0.0 else 0.0
        return self._base_vc_threshold - (2.4 + self._age_vc_shift) * thermo_depth - 0.8 * opioid_thermo

    def _project_lap(
        self,
        lap_preload: float,
        pit: float,
        *,
        congestion_lap: float = 0.0,
    ) -> tuple[float, float]:
        """Return (transmural_lap_mmhg, intracavitary_lap_mmhg) with tanh cap and pleural transmission."""
        raw_lap_tm = self._lap(lap_preload) + congestion_lap
        lap_tm = 34.0 + 8.0 * math.tanh((raw_lap_tm - 34.0) / 8.0) if raw_lap_tm > 34.0 else raw_lap_tm
        # Positive pleural pressure transmits near 1:1 to intracavitary PAOP/LAP
        # (Bellemare 2007: tidal positive-pressure slope 0.94; Teboul 1989: PAOP tracks LVEDP across PEEP).
        pit_lap_add = 0.94 * max(0.0, pit - self.config.pit_0)
        lap_ic = max(0.0, max(pit, lap_tm + pit_lap_add) + self._pneumo_icp_add + self._trend_icp_add())
        return lap_tm, lap_ic

    def _compute_unstim_rate(self, sinus_est: float, vagal_hr: float, cpr_w: float) -> float:
        rhythm = self._rhythm_type
        if (
            rhythm is RhythmType.AFIB
            or ((rhythm is not RhythmType.SINUS and rhythm in RHYTHM_SV_FACTOR) and not self._pacing_captured)
            or cpr_w >= 1.0
        ):
            return 0.0
        rhythm_hr = (
            clamp(self._pacing_rate_bpm, HR_MIN, HR_MAX)
            if (self._pacing_captured and self._pacing_rate_bpm > 0.0)
            else self._rhythm_rate(sinus_est)
        )
        paced_excess = max(0.0, rhythm_hr - sinus_est)
        beating_hr = rhythm_hr if self._pacing_captured else self._effective_beating_hr(rhythm_hr)
        actual_tachy = max(0.0, beating_hr - self.base_hr)
        return (min(max(0.0, vagal_hr + paced_excess), actual_tachy) / self.base_hr) * (1.0 - cpr_w)

    def sync_unstim_rate(self) -> None:
        """Recompute unstimulated tachycardia fraction immediately (e.g., on paused pacing change)."""
        sinus_est = clamp(self._calc_hr() + self.crisis_hr + self.dist_hr, HR_MIN, HR_MAX)
        self._unstim_rate = self._compute_unstim_rate(
            sinus_est, max(0.0, self._last_vagal_hr), self._cpr_active_weight(),
        )
        self.invalidate_state_cache()

    def sync_pulmonary_pressures(
        self,
        *,
        pao2: float = 95.0,
        peep_cmH2O: float = 0.0,
        sepsis_sev: float = 0.0,
        pit: float | None = None,
        settle_pulmonary_transit: bool = False,
    ) -> None:
        """Recompute instantaneous pulmonary coupling (LAP, RAP, PVR) without advancing time."""
        pit_val = self.config.pit_0 if pit is None else pit
        if pit is not None:
            self.f_preload_pit = self._pit_preload_factor(pit_val)
        self._update_pulmonary_coupling(
            dt=0.0,
            pao2=pao2,
            peep_cmH2O=peep_cmH2O,
            f_preload_pit=self.f_preload_pit,
            sepsis_sev=sepsis_sev,
            pit=pit_val,
            settle_transit=settle_pulmonary_transit,
        )
        self.invalidate_state_cache()

    def _update_pulmonary_coupling(
        self,
        dt: float,
        pao2: float,
        peep_cmH2O: float | None,
        f_preload_pit: float,
        sepsis_sev: float,
        pit: float = -2.0,
        *,
        settle_transit: bool = False,
        electrically_silent: bool | None = None,
    ) -> float:
        """Return the Frank-Starling factor after venous return and pulmonary transit.

        Venous return follows MCFP - RAP, is attenuated by PVR, and reaches the
        left heart through a first-order transit delay. Below baseline filling,
        RAP falls in proportion to MCFP, the intersection with a cardiac
        function curve that is linear at low filling pressures.
        """
        cfg = self.config
        self._last_pao2 = pao2
        self._last_peep_cmh2o = peep_cmH2O
        coronary = self.coronary
        rhythm = self._rhythm_type
        silent = self._electrically_silent if electrically_silent is None else electrically_silent
        rhythm_beating = (
            not silent
            and (rhythm not in PULSELESS_RHYTHMS or self._pacing_captured)
        )
        flow_activity = clamp01(self._last_intrinsic_co / ARREST_CO_L_MIN) if rhythm_beating else 0.0
        beating = rhythm_beating and self._last_intrinsic_co > 0.0
        normal_base_co = max(0.1, self.base_co_l_min / self.failure.output_factor)
        lv_output_ratio = self._last_intrinsic_co / normal_base_co
        inotropic_support = clamp(self._non_phenyl_sv_factor, 0.7, 1.5)
        rev_o2_loss = self._reversible_o2_loss
        structural_factor = (
            self.failure.output_factor
            * inotropic_support
            * (1.0 - rev_o2_loss)
            * (1.0 - coronary.shock_stunning)
            * (1.0 - coronary.injury)
            * (1.0 - self.toxic_contractility_loss)
            * self.acidosis_factor
            * min(1.0, self._ca_sv_factor)
            * self._hypothermia_sv_factor
            * (1.0 - 0.55 * self.hyperkalemia_block)
            * self._mg_sv_factor
            * self._amiodarone_ees_factor
        )
        lv_pump_factor = min(1.0, structural_factor, lv_output_ratio)
        lap_cong_thresh = (
            self._lung_water_threshold
            if self._pulmonary_congestion_ml > 1.0 or self.patient.heart_failure != "none"
            else self._lung_water_threshold + 2.0
        )
        lap_cong_deficit = 0.55 * clamp01(max(0.0, self._last_lap_tm - lap_cong_thresh) / 10.0)
        edema_cong_deficit = 0.35 * clamp01((self.lung_water_ml_kg - 2.0) / 8.0)
        ref_norm = max(0.1, self._pulm_reference_factor)
        unthrottled_rv_co = (self._pulm_flow_factor / ref_norm) * self.base_co_l_min
        struct_gate = clamp01((0.92 - structural_factor) / 0.08)
        flow_mismatch = (
            clamp01((unthrottled_rv_co - self._last_intrinsic_co) / max(0.5, unthrottled_rv_co)) * struct_gate
            if beating and struct_gate > 0.0
            else 0.0
        )
        pump_deficit = max(
            clamp01((0.45 - lv_pump_factor) / 0.20),
            lap_cong_deficit,
            edema_cong_deficit,
            clamp01((flow_mismatch - 0.10) / 0.25),
        )
        filling_gate = clamp01((self._last_venous_preload - 0.45) / 0.20)
        congestion_cap = 600.0 * (pump_deficit * pump_deficit) * filling_gate * flow_activity
        cpb_drain_frac = (
            clamp01(self._ecmo_venous_drain_l_min / 0.50) if self._cpb_open_drainage else 0.0
        )
        cpb_draining = cpb_drain_frac > 0.0
        ecmo_art = (
            self._ecmo_arterial_flow_l_min > 0.0
            or self._aortic_cross_clamp
            or self._cardioplegia_arrest
            or cpb_draining
        )
        va_closed = (
            self._ecmo_arterial_flow_l_min > 0.0
            and not self._aortic_cross_clamp
            and cpb_drain_frac < 1.0
        )
        eff_lv_vent = min(self._ecmo_lv_vent_l_min, self._ecmo_arterial_flow_l_min)
        va_support_activity = (
            clamp01(self._ecmo_arterial_flow_l_min / ARREST_CO_L_MIN) * (1.0 - cpb_drain_frac)
            if va_closed
            else 0.0
        )
        stressed_vol = self._calc_stressed_volume(sepsis_sev)
        mcfp = stressed_vol / self.cv if self.cv > 0 else self.mcfp_0
        if dt > 0.0:
            # Keep passive standstill LAP equilibrated toward MCFP whenever intrinsic
            # output is absent, including during closed-chest CPR (except VA ECMO or
            # arterial-only CPB where retrograde afterload can distend the LV).
            arrest_target = 1.0 - max(flow_activity, va_support_activity)
            if arrest_target != self._pulm_arrest_blend:
                blend_tau = 2.5 if arrest_target < self._pulm_arrest_blend else 5.0
                self._pulm_arrest_blend += (arrest_target - self._pulm_arrest_blend) * -math.expm1(-dt / blend_tau)
            if va_closed:
                # Native beating/decay congestion target ensures continuity at pump_flow -> 0+
                # and across congestion_cap -> 0+.
                if beating and (congestion_cap > 0.0 or self._pulmonary_congestion_ml > 0.0):
                    native_imb = self._last_rv_co * flow_activity - self._last_intrinsic_co
                    native_rate = native_imb * (1000.0 / 60.0)
                    native_next = self._pulmonary_congestion_ml + native_rate * dt
                    if native_next > congestion_cap:
                        cap_relaxed = congestion_cap + max(
                            0.0, self._pulmonary_congestion_ml - congestion_cap,
                        ) * math.exp(-dt / 18.0)
                        native_next = min(native_next, cap_relaxed) if native_rate < 0.0 else cap_relaxed
                    native_next_cong = max(0.0, native_next)
                elif self._pulmonary_congestion_ml > 0.0:
                    decay_tau = 15.0 if self._compressions else 20.0
                    native_next_cong = self._pulmonary_congestion_ml * math.exp(-dt / decay_tau)
                else:
                    native_next_cong = 0.0
                # Residual RV output + bronchial/Thebesian return vs native LV ejection + LV vent (Donker 2019).
                rv_active = rhythm_beating and not self._cardioplegia_arrest
                la_inflow = (self._last_rv_co if rv_active else 0.0) + 0.05 * self._ecmo_arterial_flow_l_min
                va_imbalance = la_inflow - self._last_intrinsic_co - eff_lv_vent
                mcfp_ref = max(4.0, self.mcfp_0)
                va_flow_blend = clamp01(self._ecmo_arterial_flow_l_min / ARREST_CO_L_MIN)
                va_cap = 350.0 * clamp01((mcfp / mcfp_ref - 0.15) / 0.85) * va_flow_blend
                rate_ml_s = va_imbalance * (1000.0 / 60.0)
                next_cong = self._pulmonary_congestion_ml + rate_ml_s * dt
                if next_cong > va_cap:
                    # Lower venous filling smoothly decompresses the pulmonary bed without
                    # stalling active LV ejection or LV vent drainage at small dt.
                    cap_relaxed = va_cap + max(0.0, self._pulmonary_congestion_ml - va_cap) * math.exp(-dt / 15.0)
                    next_cong = min(next_cong, cap_relaxed) if rate_ml_s < 0.0 else cap_relaxed
                va_target_cong = max(0.0, next_cong)
                va_next_cong = native_next_cong + va_flow_blend * (va_target_cong - native_next_cong)
                if cpb_drain_frac > 0.0:
                    open_next_cong = self._pulmonary_congestion_ml * math.exp(-dt / 8.0)
                    self._pulmonary_congestion_ml = va_next_cong + cpb_drain_frac * (open_next_cong - va_next_cong)
                else:
                    self._pulmonary_congestion_ml = va_next_cong
            elif ecmo_art:
                # Open CPB drainage or cross-clamp decompresses the pulmonary circuit.
                if self._pulmonary_congestion_ml > 0.0:
                    open_next_cong = self._pulmonary_congestion_ml * math.exp(-dt / 8.0)
                    if not self._aortic_cross_clamp and not self._cardioplegia_arrest and cpb_drain_frac < 1.0:
                        decay_tau = 18.0 if beating else (15.0 if self._compressions else 20.0)
                        native_next_cong = self._pulmonary_congestion_ml * math.exp(-dt / decay_tau)
                        self._pulmonary_congestion_ml = native_next_cong + cpb_drain_frac * (
                            open_next_cong - native_next_cong
                        )
                    else:
                        self._pulmonary_congestion_ml = open_next_cong
            elif beating and (congestion_cap > 0.0 or self._pulmonary_congestion_ml > 0.0):
                imbalance = self._last_rv_co * flow_activity - self._last_intrinsic_co
                rate_ml_s = imbalance * (1000.0 / 60.0)
                next_cong = self._pulmonary_congestion_ml + rate_ml_s * dt
                if next_cong > congestion_cap:
                    # Smoothly drain pulmonary congestion along vascular-decompression
                    # kinetics after transient LV depression resolves rather than
                    # hard-clamping instantaneously when congestion_cap falls.
                    cap_relaxed = congestion_cap + max(
                        0.0, self._pulmonary_congestion_ml - congestion_cap,
                    ) * math.exp(-dt / 18.0)
                    next_cong = min(next_cong, cap_relaxed) if rate_ml_s < 0.0 else cap_relaxed
                self._pulmonary_congestion_ml = max(0.0, next_cong)
            elif self._pulmonary_congestion_ml > 0.0:
                decay_tau = 15.0 if self._compressions else 20.0
                self._pulmonary_congestion_ml *= math.exp(-dt / decay_tau)

        base_pre_dil = self._calc_base_pvr_pre_dil(pao2, peep_cmH2O)
        base_pvr_factor = self._calc_base_pvr_factor(pao2, peep_cmH2O, pre_dil=base_pre_dil)
        if (
            self._co2_pvr_factor == 1.0
            and self._n2o_pvr_factor == 1.0
            and self._ketamine_pvr_factor == 1.0
            and self._alpha_pvr_factor == 1.0
            and self._dex_pvr_factor == 1.0
        ):
            pvr_factor = base_pvr_factor
        else:
            pvr_factor = self._calc_pvr_factor(pao2, peep_cmH2O, base_pre_dil=base_pre_dil)
        congestion_lap = self._pulmonary_congestion_ml / 10.0
        rv_backpressure_factor = (
            1.0 / (1.0 + 0.14 * (congestion_lap - 2.0) ** 1.25)
            if congestion_lap > 2.0
            else 1.0
        )
        vr_rap = cfg.rap_baseline * min(1.0, mcfp / self.mcfp_0)
        pit_starling_gate = clamp01((pit - 2.0) / 3.0)
        raw_starling_keep = (
            clamp01((mcfp - pit) / max(1.0, 0.35 * mcfp))
            if pit > 0.65 * mcfp
            else 1.0
        )
        starling_keep = 1.0 - pit_starling_gate * (1.0 - raw_starling_keep)
        trend_target = 1.0 if self.position == "trendelenburg" else 0.0
        rt_target = 1.0 if self.position == "reverse_trendelenburg" else 0.0
        prone_target = 1.0 if self.position == "prone" else 0.0
        sit_target = 1.0 if self.position == "sitting" else 0.0
        if dt > 0.0:
            if (
                self._trendelenburg_level != trend_target
                or self._reverse_trend_level != rt_target
                or self._prone_level != prone_target
                or self._sitting_level != sit_target
            ):
                pos_alpha = -math.expm1(-dt / 12.0)
                self._trendelenburg_level = self._approach_unit(self._trendelenburg_level, trend_target, pos_alpha)
                self._reverse_trend_level = self._approach_unit(self._reverse_trend_level, rt_target, pos_alpha)
                self._prone_level = self._approach_unit(self._prone_level, prone_target, pos_alpha)
                self._sitting_level = self._approach_unit(self._sitting_level, sit_target, pos_alpha)
            if self._trendelenburg_adapted != self._trendelenburg_level:
                self._trendelenburg_adapted += (self._trendelenburg_level - self._trendelenburg_adapted) * -math.expm1(
                    -dt / 300.0
                )
                if self._trendelenburg_level == 0.0 and self._trendelenburg_adapted < 1e-5:
                    self._trendelenburg_adapted = 0.0
        eff_mcfp = self._effective_mcfp(mcfp)
        p_peri_tamp = self._tamponade_p_peri
        tamp_mcfp_add, vr_floor_rap = self._tamponade_vr_terms()
        if p_peri_tamp > 0.0:
            # Sympathetic venoconstriction raises MCFP partially behind rising intrapericardial
            # pressure (slope < 1 ensures strictly falling net venous return; canine Cogswell 1986).
            eff_mcfp += tamp_mcfp_add
            eff_vr_rap = max(vr_rap, p_peri_tamp)
        else:
            eff_vr_rap = vr_rap
        delta_p = max(0.0, eff_mcfp - eff_vr_rap) * starling_keep
        eff_rvr = self.venous_return_resistance * self._pneumo_rvr_factor * self._position_rvr_factor()
        vr_flow_raw = delta_p / max(0.1, eff_rvr)
        vr_flow_l_min = vr_flow_raw
        vr_max_l_min = max(0.0, eff_mcfp - vr_floor_rap) * starling_keep / max(0.1, eff_rvr)
        # Active ventricular pumping (tachycardia/inotropy in hemorrhage, sepsis, anaphylaxis)
        # lowers RAP below resting vr_rap along the Guyton curve up to vr_max_l_min.
        active_rv_vr = max(vr_flow_raw, min(vr_max_l_min, self._last_uncapped_intrinsic_co))
        rv_vr_eff = vr_flow_raw
        if ecmo_art:
            open_rv_unload = clamp01(1.0 - self._ecmo_venous_drain_l_min / max(0.5, vr_flow_raw))
            open_vr_flow = vr_flow_raw * open_rv_unload
            open_rap_drain = 2.0 * self._ecmo_venous_drain_l_min
            if self._aortic_cross_clamp or cpb_drain_frac >= 1.0:
                vr_flow_l_min = open_vr_flow
                rv_vr_eff = open_vr_flow
                rap_drain = open_rap_drain
            else:
                # Closed-circuit VA ECMO venous cannula unloads RA/RV partially (Donker 2019);
                # total steady-state systemic flow is Q_RV + Q_ECMO (Dickstein 2018), capped by
                # the model's RAP -> 0 venous-return ceiling at fixed MCFP.
                closed_rv_unload = clamp(1.0 - 0.14 * self._ecmo_venous_drain_l_min, 0.25, 1.0)
                vr_rem_cap = max(0.0, vr_max_l_min - self._ecmo_venous_drain_l_min)
                closed_vr_flow = min(vr_flow_raw * closed_rv_unload, vr_rem_cap)
                closed_rv_active = min(active_rv_vr * closed_rv_unload, vr_rem_cap)
                closed_rap_drain = 1.5 * self._ecmo_venous_drain_l_min
                vr_flow_l_min = closed_vr_flow + cpb_drain_frac * (open_vr_flow - closed_vr_flow)
                rv_vr_eff = closed_rv_active + cpb_drain_frac * (open_vr_flow - closed_rv_active)
                rap_drain = closed_rap_drain + cpb_drain_frac * (open_rap_drain - closed_rap_drain)
        else:
            rap_drain = 0.0
            rv_vr_eff = active_rv_vr
        vr_flow_factor = vr_flow_l_min * self._inv_base_co_l_min
        rv_out_target_factor, eff_pvr_for_flow, rap_tm, rap, rv_overload_keep, pvr_trans = (
            self._calc_rv_pulmonary_outflow(
                vr_flow_factor, vr_rap, mcfp, pit, f_preload_pit, pvr_factor, base_pvr_factor,
                inotropic_support, congestion_lap=congestion_lap, rap_drain=rap_drain,
            )
        )
        if p_peri_tamp > 0.0:
            # Phase II/III pericardial compression raises intracavitary RAP toward P_peri
            # while collapsing transmural RA filling pressure (Reddy 1990; Boltwood 1987).
            # Subtract combined external pressure continuously so PEEP/pneumo/Trend do not
            # create a step jump in rap_tm as p_peri_tamp crosses zero.
            ext_non_pit = self._pneumo_icp_add + self._trend_icp_add()
            pit_cvp_add = max(0.0, (1.0 - f_preload_pit) * 10.0)
            ext_rap_pleural = max(0.0, max(pit, rap_tm + pit_cvp_add) - rap_tm)
            eff_p_ext_rap = max(ext_rap_pleural, p_peri_tamp) + ext_non_pit
            rap_ic_tamp = p_peri_tamp + ext_non_pit + 0.7 * clamp01(vr_flow_factor)
            if rap_ic_tamp > rap:
                rap = rap_ic_tamp
            rap_tm = max(0.2, rap - eff_p_ext_rap)
        reference_rap = cfg.rap_baseline * min(1.0, self._venous_reference_mcfp / self.mcfp_0)
        reference_flow_factor = (
            (self._venous_reference_mcfp - reference_rap) / self.venous_return_resistance
            * self._inv_base_co_l_min
        )

        rv_boost_target = max(0.0, rv_vr_eff - vr_flow_l_min) * rv_overload_keep * pvr_trans
        if cfg.pulmonary_transit_time_s > 0 and dt > 0:
            transit_s = cfg.pulmonary_transit_time_s
            pulm_cache = self._pulm_alpha_cache
            if pulm_cache is not None and pulm_cache[0] == dt and pulm_cache[3] == transit_s:
                alpha, pit_alpha = pulm_cache[1], pulm_cache[2]
            else:
                alpha = -math.expm1(-dt / transit_s)
                pit_delay_tau = min(1.1, 0.35 * transit_s)
                pit_alpha = -math.expm1(-dt / pit_delay_tau)
                self._pulm_alpha_cache = (dt, alpha, pit_alpha, transit_s)
            self._pulm_flow_factor += (rv_out_target_factor - self._pulm_flow_factor) * alpha
            self._pulm_reference_factor += (reference_flow_factor - self._pulm_reference_factor) * alpha
            self._pulm_rv_boost += (rv_boost_target - self._pulm_rv_boost) * alpha
            self._rv_pit_preload += (f_preload_pit - self._rv_pit_preload) * pit_alpha
            self._lv_pit_preload = clamp(
                self._rv_pit_preload + 0.25 * (self._rv_pit_preload - f_preload_pit), 0.0, 1.4
            )
        elif cfg.pulmonary_transit_time_s <= 0 or settle_transit:
            self._pulm_flow_factor = rv_out_target_factor
            self._pulm_reference_factor = reference_flow_factor
            self._pulm_rv_boost = rv_boost_target
            self._rv_pit_preload = self._lv_pit_preload = f_preload_pit

        self._pulm_flow_factor = clamp(self._pulm_flow_factor, 0.0, 3.0)

        position_target = self._position_preload_target()
        if dt > 0.0 and self._position_preload != position_target:
            self._position_preload += (position_target - self._position_preload) * -math.expm1(-dt / 10.0)
        venous_preload = self._pulm_flow_factor / self._pulm_reference_factor * self._position_preload
        f_preload = venous_preload * self._lv_pit_preload
        lv_preload = f_preload + self._pulmonary_congestion_ml / 400.0
        f_frank_starling = self._frank_starling(lv_preload)
        if p_peri_tamp > 0.0 and self._tamponade_diastolic_keep < 1.0:
            f_frank_starling *= self._tamponade_diastolic_keep
        self._last_cpr_filling = (
            self._frank_starling(lv_preload, passive_cpr=True)
            * (self._tamponade_diastolic_keep if p_peri_tamp > 0.0 else 1.0)
            if self.patient.heart_failure == "hfref"
            else f_frank_starling
        )

        lap_preload = f_preload
        if self.patient.heart_failure != "none" and self._last_lv_emptying > 1.0:
            lap_preload = f_preload / (1.0 + 0.40 * (self._last_lv_emptying - 1.0))
        if eff_lv_vent > 0.0:
            lap_preload /= 1.0 + 0.45 * eff_lv_vent
        self._last_lap_tm, self._last_lap = self._project_lap(
            lap_preload, pit, congestion_lap=congestion_lap,
        )
        pit_lap_add = 0.94 * max(0.0, pit - cfg.pit_0)
        if p_peri_tamp > 0.0:
            # Phase III equalization: intracavitary LAP tracks P_peri (= CVP) while transmural
            # lap_tm collapses, preventing false hydrostatic pulmonary edema (Reddy 1990).
            ext_non_pit = self._pneumo_icp_add + self._trend_icp_add()
            ext_lap_pleural = max(0.0, max(pit, self._last_lap_tm + pit_lap_add) - self._last_lap_tm)
            eff_p_ext_lap = max(ext_lap_pleural, p_peri_tamp) + ext_non_pit
            lap_ic_tamp = p_peri_tamp + ext_non_pit + 1.0 * clamp01(venous_preload)
            if lap_ic_tamp > self._last_lap:
                self._last_lap = lap_ic_tamp
            self._last_lap_tm = max(0.2, self._last_lap - eff_p_ext_lap)
        self._last_pit = pit
        if dt > 0.0:
            cpr_pit_target = pit if self._compressions else cfg.pit_0
            if cpr_pit_target != self._cpr_pit_smooth:
                self._cpr_pit_smooth += (cpr_pit_target - self._cpr_pit_smooth) * -math.expm1(-dt / 12.0)
        self._last_mcfp = mcfp
        self._last_rap_tm = rap_tm
        self._last_rap = rap
        self._last_pvr = cfg.pvr_wood_baseline * pvr_factor
        self._last_eff_pvr = eff_pvr_for_flow
        self._last_ph_rel_pvr = (
            eff_pvr_for_flow / self._ph_base_pvr_factor
            if self._pulmonary_hypertension
            else eff_pvr_for_flow
        )
        self._last_rv_overload_keep = rv_overload_keep
        self._last_starling_keep = starling_keep
        post_ref_norm = max(0.1, self._pulm_reference_factor)
        rv_beating = rhythm_beating and not self._cardioplegia_arrest
        if rv_beating:
            base_rv = (rv_out_target_factor / post_ref_norm) * rv_backpressure_factor * self.base_co_l_min
            base_lv = (self._pulm_flow_factor / post_ref_norm) * rv_backpressure_factor * self.base_co_l_min
            if va_closed:
                vr_rem_cap = max(0.0, vr_max_l_min - self._ecmo_venous_drain_l_min)
                boost_now = rv_boost_target * rv_backpressure_factor
                boost_lv = self._pulm_rv_boost * rv_backpressure_factor
                self._last_rv_co = min(vr_rem_cap, max(base_rv, vr_flow_l_min * rv_overload_keep * pvr_trans * rv_backpressure_factor + boost_now))
                self._last_lv_inflow = min(vr_rem_cap, max(base_lv, base_lv * post_ref_norm + boost_lv))
            else:
                self._last_rv_co = base_rv
                self._last_lv_inflow = base_lv
        else:
            self._last_rv_co = 0.0
            self._last_lv_inflow = 0.0
        self._last_venous_preload = venous_preload
        self._last_preload_factor = f_preload
        self._last_preload_sv_factor = f_frank_starling

        return f_frank_starling

    def _nore_preload_reserves(self) -> tuple[float, float]:
        """Return (exogenous_reserve, basal_reserve) before pressor recruitment (0-1)."""
        cfg = self.config
        unrecruited_mcfp = max(0.0, self._last_mcfp - max(0.0, self._pressor_recruitment_ml) / self.cv)
        unrecruited_ratio = unrecruited_mcfp / max(1e-3, self.mcfp_0)
        sepsis_reserve = clamp01(self.sepsis_severity / 0.4)
        exo_reserve = max(
            clamp01((cfg.nore_preload_reserve_hi - unrecruited_ratio) / cfg.nore_preload_reserve_span),
            sepsis_reserve,
        )
        basal_reserve = max(
            0.15 + 0.85 * clamp01((1.05 - unrecruited_ratio) / 0.30),
            sepsis_reserve,
        )
        return exo_reserve, basal_reserve

    def _calc_nore_effects(
        self, ce_nore: float, beta1_dr: float = 1.0, alpha_dr: float = 1.0,
        anesthetic_depth: float = 0.0, *, nore_scale: float = 1.0,
        preload_reserve: float | None = None,
        basal_preload_reserve: float | None = None,
    ) -> tuple:
        """Return direct chronotropy, stroke-volume factor, and vascular-resistance factor."""
        if preload_reserve is None or basal_preload_reserve is None:
            exo_pr, basal_pr = self._nore_preload_reserves()
            if preload_reserve is None:
                preload_reserve = exo_pr
            if basal_preload_reserve is None:
                basal_preload_reserve = basal_pr
        delta_hr, _, total_sv, svr = _drug_calc_nore_effects_split(
            self.config,
            ce_nore,
            self._basal_nore_ce,
            self._age_chronotropy,
            beta1_dr=beta1_dr,
            alpha_dr=alpha_dr,
            anesthetic_depth=anesthetic_depth,
            nore_scale=nore_scale,
            hf_beta_hr=self._hf_beta_hr,
            hf_beta_sv=self._hf_beta_sv,
            preload_reserve=preload_reserve,
            basal_preload_reserve=basal_preload_reserve,
        )
        return delta_hr, total_sv, svr

    def _rhythm_sv_factor(self, current_hr: float) -> float:
        rhythm = self._rhythm_type
        if rhythm is RhythmType.SINUS:
            return 1.0
        factor = RHYTHM_SV_FACTOR.get(rhythm, 1.0)
        if rhythm is RhythmType.AFIB:
            # Burup Kristensen 2012 / Tashiro 2014: severe AS relies heavily on atrial kick for LV filling.
            if self._aortic_stenosis:
                factor *= 0.88
            excess = max(0.0, current_hr - 90.0)
            eff_excess = min(excess, 80.0) + 0.25 * max(0.0, excess - 80.0)
            return factor / (1.0 + 0.006 * eff_excess + 0.00018 * eff_excess * eff_excess)
        return factor

    def _co2_symp_keep(
        self,
        ce_sevo: float,
        ce_prop_auton: float,
        ce_opioid_cv: float,
        etom_occ: float = 0.0,
        midaz_symp: float = 0.0,
        remim_symp: float = 0.0,
        hypo_tachy_depth: float = 0.0,
        cns_depression: float = 0.0,
        dex_symp: float = 0.0,
    ) -> float:
        """Retained share of awake hypercapnic sympathetic drive (Cullen and Eger 1974 Table 3; Ebert and Muzi 1994)."""
        cfg = self.config
        prop_dep = clamp01(
            cfg.co2_prop_max_depression * hill_function(ce_prop_auton, cfg.prop_symp_c50, cfg.prop_symp_gamma)
            if ce_prop_auton > 0.0
            else 0.0
        )
        sevo_dep = clamp01(cfg.co2_sevo_depression * clamp01(ce_sevo))
        opioid_dep = clamp01(cfg.co2_opioid_depression * clamp01(ce_opioid_cv / cfg.opioid_reflex_ce))
        etom_dep = clamp01(cfg.co2_etom_depression * clamp01(etom_occ))
        midaz_dep = clamp01(cfg.midazolam_baro_tachy_depth * clamp01(midaz_symp))
        remim_dep = clamp01(cfg.remimazolam_baro_tachy_depth * clamp01(remim_symp)) if remim_symp > 0.0 else 0.0
        dex_dep = clamp01(0.50 * clamp01(dex_symp)) if dex_symp > 0.0 else 0.0
        drug_keep = (
            (1.0 - sevo_dep)
            * (1.0 - prop_dep)
            * (1.0 - opioid_dep)
            * (1.0 - etom_dep)
            * (1.0 - midaz_dep)
            * (1.0 - remim_dep)
            * (1.0 - dex_dep)
        )
        non_drug_dep = max(hypo_tachy_depth, clamp01(cns_depression))
        floor_keep = clamp01(1.0 - cfg.chemo_co2_anesthetic_depression)
        return max(floor_keep, drug_keep * clamp01(1.0 - cfg.chemo_co2_anesthetic_depression * non_drug_dep))

    def _hr_feedback(self, map_feedback: float, tachycardia_depth: float) -> float:
        # Anesthesia removes the tachycardic side of the slow MAP feedback;
        # pressure-induced slowing remains (Takahashi 2002a's late epinephrine fall).
        return map_feedback - max(0.0, map_feedback - 1.0) * clamp01(
            self.config.hr_feedback_anesthetic_depression * tachycardia_depth
        )

    def _update_anesthetic_factors(
        self,
        ce_prop: float,
        ce_opioid: float,
        ce_sevo: float,
        vagal: float = 0.0,
        *,
        adjunct_midaz: float = 0.0,
        adjunct_etom: float = 0.0,
        eff_etom_tpr: float = 0.0,
        eff_etom_sv: float = 0.0,
        brainstem_viability: float = 1.0,
        cardiac_symp_keep: float | None = None,
    ) -> None:
        """Apply combined anesthetic effects on TPR, SV, and HR (Su 2023)."""
        symp_keep = (
            (1.0 - 0.85 * self._neuraxial_cardioaccel_block) * (1.0 - 0.70 * self._beta_occupancy)
            if cardiac_symp_keep is None
            else cardiac_symp_keep
        )
        self._drug_tpr, self._drug_sv, self._drug_hr = _drug_compute_anesthetic_factors(
            self.config,
            ce_prop,
            ce_opioid,
            ce_sevo,
            self._ce_opioid_vagal,
            self._sympathetic_gain,
            self._emax_prop_sv_age,
            vagal=vagal,
            adjunct_midaz=adjunct_midaz,
            adjunct_etom=adjunct_etom,
            eff_etom_tpr=eff_etom_tpr,
            eff_etom_sv=eff_etom_sv,
            brainstem_viability=brainstem_viability,
            age_vagal_tone=self._age_vagal_opioid,
            ce_prop_auton=self._ce_prop_auton * self._prop_cv_potency,
            cardiac_symp_keep=symp_keep,
        )

    @staticmethod
    def _hypothermia_factors(temp_c: float) -> tuple[float, float]:
        # Brown 2012 (NEJM): HR falls progressively below 35 °C to ~50% of baseline at 28 °C.
        return (
            clamp(1.0 - 0.072 * max(0.0, 35.0 - temp_c), 0.25, 1.0),
            clamp(1.0 - 0.05 * max(0.0, 30.0 - temp_c), 0.45, 1.0),
        )

    @staticmethod
    def _hyperthermia_hr_add(temp_c: float, sepsis_sev: float = 0.0) -> float:
        # Karjalainen and Viitasalo 1986 (+8.5 bpm/°C in febrile men, 37.2-39.4 °C) and
        # Lenhardt 1999 (preserved under desflurane); engages smoothly above 37.3 °C and
        # stays non-additive with sepsis_hr_increase.
        if temp_c <= 37.3:
            return 0.0
        dt_warm = min(temp_c - 37.0, 5.0) * clamp01((temp_c - 37.3) / 0.5)
        return 8.5 * dt_warm * (1.0 - 0.85 * clamp01(sepsis_sev))

    @staticmethod
    def _thermo_tpr_mult(temp_c: float, vasoconstriction_threshold: float, sepsis_sev: float = 0.0) -> float:
        if temp_c < vasoconstriction_threshold:
            cold_drop = vasoconstriction_threshold - temp_c
            return min(2.0, 1.0 + TEMP_TPR_COEFFICIENT * min(cold_drop, 2.5) * cold_vasoparesis(temp_c))
        if temp_c > 37.3:
            # Cutaneous thermal vasodilation during non-septic fever/heat stress lowers TPR
            # above the ~37.3 °C heat-loss threshold so MAP stays near baseline as HR-driven
            # CO rises (Rowell 1969; Crandall and González-Alonso 2010).
            warm_above_vc = (
                clamp01((temp_c - vasoconstriction_threshold) / 0.3)
                * clamp01((temp_c - 37.3) / 0.5)
                * (1.0 - clamp01(sepsis_sev))
            )
            return 1.0 / (1.0 + 0.08 * min(temp_c - 37.0, 5.0) * warm_above_vc)
        return 1.0

    def _effective_beating_hr(self, rhythm_hr: float) -> float:
        if (
            self.myocardial_hypoxia <= 0.0
            and self.coronary.electrical_factor == 1.0
            and self._hypothermia_hr_factor == 1.0
            and self.sodium_block <= 0.0
            and self.hyperkalemia_block <= 0.0
            and self.magnesium_block <= 0.0
            and self._adenosine_av_block <= 0.0
        ):
            return rhythm_hr
        adeno_keep = 1.0
        if self._adenosine_av_block > 0.0 and self._rhythm_type is not RhythmType.VTACH:
            thresh = self.config.adenosine_pause_threshold
            if self._adenosine_av_block >= thresh:
                return 0.0
            frac = self._adenosine_av_block / max(1e-6, thresh)
            adeno_keep = (
                1.0 - 0.72 * frac
                if self._rhythm_type is RhythmType.AFIB
                else 1.0 - 0.35 * frac
            )
        return (
            rhythm_hr
            * adeno_keep
            * (1.0 - self.config.hypoxia_hr_depression * self.myocardial_hypoxia)
            * self.coronary.electrical_factor
            * self._hypothermia_hr_factor
            * (1.0 - self.sodium_block)
            * (1.0 - 0.75 * self.hyperkalemia_block)
            * (1.0 - 0.75 * self.magnesium_block)
        )

    def _apply_afterload_coupling(
        self,
        sv: float,
        eff_tpr: float,
        hr: float,
        non_phenyl_sv_factor: float,
        *,
        phenyl_svr_factor: float = 1.0,
        nore_svr_factor: float = 1.0,
        dist_sv: float = 0.0,
        beta_occupancy: float = 0.0,
        acute_beta_occupancy: float | None = None,
        amiodarone_ees_factor: float = 1.0,
        reversible_o2_loss: float | None = None,
    ) -> float:
        """Apply ventricular-arterial coupling (Asanoi 1989; Chen 1998)."""
        coupling = self.failure.coupling_ratio
        if coupling:
            sepsis_ees = 1.0 - 0.35 * clamp01(self.sepsis_severity)
            # Inotropes already scale SV upstream; bound extra Ea/Ees support so
            # beta-1 catecholamines buffer afterload without double-counting SV gain.
            ees_support = 1.0 + 0.65 * min(0.45, max(0.0, non_phenyl_sv_factor - 1.0))
            eff_acute_beta = beta_occupancy if acute_beta_occupancy is None else acute_beta_occupancy
            beta_ees = 1.0 - 0.32 * clamp01(eff_acute_beta)
            # Direct myocardial depressants lower Ees in heart failure as well.
            drug_ees = 1.0 - 0.35 * clamp01((0.82 - self._drug_sv) / 0.45)
            rev_o2 = self._reversible_o2_loss if reversible_o2_loss is None else reversible_o2_loss
            total_cor_loss = 1.0 - (1.0 - rev_o2) * (1.0 - self.coronary.injury)
            myocardial_ees = (
                (1.0 - 0.35 * total_cor_loss)
                * (1.0 - 0.18 * self.coronary.shock_stunning)
                * (1.0 - 0.35 * (1.0 - self.acidosis_factor))
                * drug_ees
            )
            eff_ees = max(0.20, amiodarone_ees_factor * sepsis_ees * ees_support * beta_ees * myocardial_ees)
            load = max(0.2, eff_tpr * self._inv_base_tpr) / eff_ees
            raw_gain = (1.0 + coupling) / (1.0 + coupling * load)
            # Schwartzenberg 2012: vasodilator unloading raises SV substantially in HFrEF
            # but minimally in HFpEF; fixed severe AS stenosis prevents vasodilator SV rise.
            if raw_gain > 1.0:
                if self._aortic_stenosis:
                    raw_gain = 1.0
                elif self.patient.heart_failure == "hfpef":
                    raw_gain = 1.0 + 0.30 * (raw_gain - 1.0)
                else:
                    raw_gain = 1.0 + 0.30 * math.tanh((raw_gain - 1.0) / 0.30)
            return sv * raw_gain
        if self._aortic_stenosis:
            # Fixed valvular stenosis dominates LV systolic load (Goertz 1993, 1994).
            return sv
        r0 = self.config.normal_coupling_ratio
        if r0 <= 0.0:
            return sv
        alpha_tpr_delta = self.base_tpr * (
            max(0.0, phenyl_svr_factor - 1.0) + max(0.0, nore_svr_factor - 1.0)
        )
        non_phenyl_tpr_ratio = max(0.2, (eff_tpr - alpha_tpr_delta) * self._inv_base_tpr)
        if non_phenyl_tpr_ratio <= 1.0:
            return sv
        dist_ees = max(0.0, dist_sv) / max(1.0, self.base_sv)
        ea_excess = (non_phenyl_tpr_ratio - 1.0) * max(1.0, hr * self._inv_base_hr)
        physio_match = (0.45 + dist_ees) * (1.0 - 0.5 * beta_occupancy)
        eff_ea_ratio = 1.0 + max(0.0, ea_excess - physio_match)
        if eff_ea_ratio <= 1.0:
            return sv
        ees_ratio = max(0.25, min(1.65, non_phenyl_sv_factor + dist_ees) * amiodarone_ees_factor)
        return sv * ((ees_ratio + r0) / (ees_ratio + r0 * eff_ea_ratio))

    def _cap_sv_by_venous_return(
        self, sv: float, eff_tpr: float, hr: float, vaso_sv_factor: float,
    ) -> float:
        if sv <= 0.0 or hr <= 0.0:
            return sv
        raw_co = sv * hr / 1000.0
        if (
            vaso_sv_factor > 1.10
            or hr > 130.0
            or raw_co > 1.15 * self.base_co_l_min
            or self._tamponade_p_peri > 4.0
        ):
            hyperdynamic_gate = clamp01((vaso_sv_factor - 1.10) / 0.20)
            hr_vr_gate = clamp01((hr - 130.0) / 35.0)
            tpr_ratio_vr = eff_tpr * self._inv_base_tpr
            eff_rvr = (
                max(0.1, self.venous_return_resistance * self._pneumo_rvr_factor * self._position_rvr_factor())
                * (1.0 + 0.35 * max(0.0, tpr_ratio_vr - 1.0))
            )
            vr_headroom = 1.0 + 0.45 * clamp01(1.15 - tpr_ratio_vr)
            tamp_mcfp_add, vr_floor_rap = self._tamponade_vr_terms()
            ref_scale = 1.0 / max(0.55, self._pulm_reference_factor)
            eff_mcfp = max(0.0, self._effective_mcfp(self._last_mcfp) + tamp_mcfp_add - vr_floor_rap)
            max_vr_co = max(
                0.0,
                eff_mcfp
                / eff_rvr
                * ref_scale
                * max(0.0, self.f_preload_pit)
                * vr_headroom
                * self._last_starling_keep,
            )
            # Do not let the venous-return cap cut below unstimulated Frank-Starling
            # preload flow when catecholamine tachycardia crosses 130 bpm in hypovolemia.
            unstim_sv = sv / max(1.0, vaso_sv_factor)
            unstim_co_floor = unstim_sv * min(hr, 130.0) / 1000.0
            eff_vr_co = max(max_vr_co, unstim_co_floor)
            vr_sv_cap = eff_vr_co * 1000.0 / hr
            vaso_high_svr_gate = hyperdynamic_gate * clamp01((tpr_ratio_vr - 1.15) / 1.0)
            if vaso_high_svr_gate > 0.0:
                vaso_floor = sv * 1.10 / max(1.10, vaso_sv_factor)
                vaso_target = max(vr_sv_cap, vaso_floor)
                if vaso_target < sv:
                    sv += vaso_high_svr_gate * (vaso_target - sv)
            if hr_vr_gate > 0.0 and vr_sv_cap < sv:
                sv += hr_vr_gate * (vr_sv_cap - sv)
            # Enforce an absolute Guyton venous-return ceiling across all SVR levels when
            # hyperdynamic inotropes, tachycardia, or high CO push output beyond venous
            # return capacity (without clipping unstimulated low-output Frank-Starling shock).
            high_co_gate = clamp01(
                (sv * hr / 1000.0 - 1.15 * self.base_co_l_min) / max(0.2, 0.35 * self.base_co_l_min)
            )
            tamp_vr_gate = clamp01((self._tamponade_p_peri - 4.0) / 4.0)
            vr_any_svr_gate = max(hyperdynamic_gate, hr_vr_gate, high_co_gate, tamp_vr_gate)
            abs_vr_sv_cap = (1.02 if self._tamponade_p_peri > 4.0 else 1.15) * vr_sv_cap
            if vr_any_svr_gate > 0.0 and sv > abs_vr_sv_cap:
                soft_margin = 0.08 * abs_vr_sv_cap
                capped = abs_vr_sv_cap + soft_margin * math.tanh((sv - abs_vr_sv_cap) / max(1e-6, soft_margin))
                sv += vr_any_svr_gate * (capped - sv)
        # Under severe acute pulmonary obstruction (massive PE, Type III protamine),
        # decompensated PH crisis/RV ischemia, or pericardial tamponade, LV output cannot
        # exceed venous/pulmonary inflow from the afterload- or compression-limited RV.
        # Compensated chronic PH at baseline/unloaded PVR (ph_rel_pvr <= 1.35) is not
        # hard-clamped so inodilators and inopressors can augment forward output.
        acute_pvr = max(self._embolic_pvr_factor, self._protamine_pvr_factor)
        pvr_excess_blend = (
            clamp01((self._last_ph_rel_pvr - 1.35) / 0.85)
            if self._pulmonary_hypertension
            else clamp01((self._last_eff_pvr - 2.80) / 1.00)
        )
        tamp_inflow_blend = clamp01((self._tamponade_p_peri - 4.0) / 4.0)
        inflow_blend = max(
            clamp01((acute_pvr - 1.50) / 1.00),
            pvr_excess_blend,
            clamp01(self._rv_ischemia / 0.45),
            clamp01((1.0 - self._last_rv_overload_keep) / 0.10),
            tamp_inflow_blend,
        )
        if inflow_blend > 0.0 and self._last_lv_inflow >= 0.0:
            inflow_cap = 1.02 * self._last_lv_inflow
            curr_co = sv * hr / 1000.0
            if curr_co > inflow_cap:
                margin = 0.08 * inflow_cap
                capped_co = (
                    0.0
                    if inflow_cap <= 0.0
                    else inflow_cap + margin * math.tanh((curr_co - inflow_cap) / max(1e-6, margin))
                )
                sv += inflow_blend * (capped_co * 1000.0 / hr - sv)
        return sv

    def _coronary_sv_keep(self) -> float:
        coronary = self.coronary
        return (
            (1.0 - self._reversible_o2_loss)
            * (1.0 - coronary.shock_stunning)
            * (1.0 - coronary.injury)
            * coronary.electrical_factor
        )

    def _compute_co_only(
        self,
        sepsis_sev: float,
        anaph_sev: float,
        distributive_tpr_offset: float,
    ) -> float:
        """Compute current CO without allocating a HemoState when no CPR or arterial pump is active."""
        if self._cached_state is not None:
            return self._cached_state.co
        if (
            self._compressions
            or self._ecmo_arterial_flow_l_min > 0.0
            or self._aortic_cross_clamp
            or self._cardioplegia_arrest
        ):
            return self.state.co
        _, _, _, intrinsic_co, _, _ = self._compute_intrinsic(
            self._last_preload_sv_factor,
            sepsis_sev,
            distributive_tpr_offset,
            self._calc_hr(),
            anaph_sev=anaph_sev,
            include_stim=True,
        )
        return intrinsic_co

    def _compute_intrinsic(
        self,
        preload_sv_factor: float,
        sepsis_sev: float,
        distributive_tpr_offset: float,
        hr_base: float,
        *,
        anaph_sev: float = 0.0,
        include_stim: bool = True,
        electrically_silent: bool | None = None,
        cpr_w: float | None = None,
    ) -> tuple[float, float, float, float, float, bool]:
        cfg = self.config
        coronary = self.coronary
        rhythm = self._rhythm_type
        eff_dist_hr = self.dist_hr if include_stim else 0.0
        eff_dist_sv = self.dist_sv if include_stim else 0.0
        eff_dist_svr = self.dist_svr if include_stim else 0.0
        eff_crisis_hr = self.crisis_hr if include_stim else 0.0
        eff_crisis_svr = self.crisis_svr if include_stim else 0.0
        sinus_hr = self._clamp_sinus_hr(hr_base + eff_crisis_hr + eff_dist_hr)
        silent = self._electrically_silent if electrically_silent is None else electrically_silent
        pacing_active = (
            self._pacing_captured
            and self._pacing_rate_bpm > 0.0
            and not silent
            and not self._cardioplegia_arrest
            and rhythm is not RhythmType.VFIB
        )
        cpr_w_eff = (self._cpr_active_weight() if self._compressions else 0.0) if cpr_w is None else cpr_w
        cpb_vaso_sev = clamp01((1.0 - self._extra_vasoplegia_svr_factor) / 0.42)
        cpb_pressor_keep = 1.0 - 0.65 * cpb_vaso_sev
        reflex_tpr_factor = 1.0
        blocked_hr = 0.0
        if pacing_active:
            current_hr = clamp(self._pacing_rate_bpm, HR_MIN, HR_MAX)
            if not silent and cpr_w_eff < 1.0 and self.smoothed_baro_hr > 0.0:
                reflex_hr = self.smoothed_baro_hr
                blocked_hr = max(0.0, reflex_hr - max(0.0, current_hr - (sinus_hr - reflex_hr)))
        else:
            rhythm_unpatched = "_rhythm_rate" not in self.__dict__
            current_hr = (
                sinus_hr if (rhythm is RhythmType.SINUS and rhythm_unpatched) else self._rhythm_rate(sinus_hr)
            )
            if (
                (rhythm is not RhythmType.SINUS or not rhythm_unpatched)
                and rhythm not in PULSELESS_RHYTHMS
                and not silent
                and cpr_w_eff < 1.0
                and self.smoothed_baro_hr > 0.0
            ):
                # When the rhythm holds rate low during hypotension, vasoconstriction compensates.
                reflex_hr = self.smoothed_baro_hr
                blocked_hr = max(0.0, reflex_hr - (current_hr - self._rhythm_rate(sinus_hr - reflex_hr)))
            current_hr = self._effective_beating_hr(current_hr)
        if blocked_hr > 0.0:
            # Blocked drug chronotropy must not dilute the vascular reflex.
            reflex_hr_base = max(hr_base + eff_crisis_hr + eff_dist_hr - self.smoothed_baro_hr - self.smoothed_epi_hr, HR_MIN)
            anoxic_intact = (1.0 - self.myocardial_hypoxia) * (1.0 - coronary.energy_failure)
            distributive_intact = (
                (1.0 - sepsis_sev)
                * (1.0 - clamp01((anaph_sev - 0.65) / 0.35))
                * cpb_pressor_keep
            )
            reflex_tpr_gain = self._reflex_alpha_tone * distributive_intact * self.acidosis_factor * anoxic_intact
            reflex_tpr_factor = 1.0 + (blocked_hr / reflex_hr_base) * reflex_tpr_gain * (1.0 - cpr_w_eff)

        term = self._hr_sv_factor(current_hr)
        if (
            (rhythm is RhythmType.SINUS or (pacing_active and rhythm is not RhythmType.AFIB) or rhythm not in RHYTHM_SV_FACTOR)
            and (self._unstim_rate > 0.0 or self._unstim_rate_unloaded > 0.0)
        ):
            preload_avail = (
                clamp01((self._last_venous_preload - 0.75) / 0.25)
                if self.patient.heart_failure == "none"
                else 0.0
            )
            depletion = max(0.0, 1.0 - self._last_venous_preload)
            symp_sv = (
                max(0.0, self.vasopressor_sv_factor - 1.0)
                + max(0.0, eff_dist_sv) / max(1.0, self.base_sv)
            )
            unloaded = min(self._unstim_rate_unloaded, self._unstim_rate)
            eff_unloaded = max(0.0, unloaded - 2.5 * symp_sv)
            eff_unstim = max(0.0, self._unstim_rate - 2.5 * symp_sv)
            reservoir_support = cfg.unstim_sv_reservoir * max(0.0, eff_unstim - eff_unloaded) * preload_avail
            unload_loss = cfg.unstim_sv_unload * (eff_unloaded + 4.4 * depletion * eff_unstim)
            term *= (1.0 + reservoir_support) / (1.0 + unload_loss)
        if self.patient.heart_failure == "hfref" or self.tde_sv <= 0.0:
            eff_tde_sv = 0.0
        else:
            tde_cap = (0.10 if self.patient.heart_failure == "hfpef" else 0.35) * self.base_sv
            eff_tde_sv = tde_cap * math.tanh(self.tde_sv / max(1e-6, tde_cap))
            pvr_ratio = self._last_pvr / max(1e-6, cfg.pvr_wood_baseline)
            if pvr_ratio > 1.8 and self._last_rap_tm > 10.0:
                rv_tde_block = (
                    clamp01((pvr_ratio - 1.8) / 2.2)
                    * clamp01((self._last_rap_tm - 10.0) / 4.0)
                )
                eff_tde_sv *= 1.0 - rv_tde_block
        raw_sv = (self.sv_tone * self._drug_sv + eff_tde_sv) * term + eff_dist_sv

        # TPR floor scales with patient baseline TPR (~6 Wood units for reference adult).
        # Apply pneumoperitoneum SVR boost after distributive vasoplegia baseline so mechanical
        # compression + vasoplegia-blunted humoral tone do not over-amplify septic/anaphylactic SVR.
        # Brainstem medullary failure (herniation / brain death) withdraws basal medullary
        # sympathetic vasomotor tone (Meyfroidt 2019), causing neurogenic vasoplegia even
        # when central anesthetic sympatholysis drops off.
        medullary_fail = clamp01((0.35 - self._brainstem_viability) / 0.35)
        brainstem_svr = 1.0 - 0.38 * medullary_fail
        endogenous_no_pneumo = (
            self.tpr_tone
            * self._drug_tpr
            * brainstem_svr
            * self._extra_vasoplegia_svr_factor
            * (1.0 - self.smoothed_baro_vasc)
            * reflex_tpr_factor
            * self._acidosis_vasodilation
            * self._alkalosis_vasodilation
            * self._hyperosmolar_svr_factor
            * self._protamine_svr_factor
            * self._morphine_svr_factor
            * self._neuraxial_svr_factor
            * self._mg_svr_factor
            * self._hct_viscosity_tpr
            * self._co2_tpr_factor
        )
        baseline_vasc_tpr = max(self._tpr_floor, endogenous_no_pneumo + distributive_tpr_offset)
        mb_tpr_add = (
            baseline_vasc_tpr * (self._mb_svr_factor - 1.0)
            if self._mb_svr_factor != 1.0
            else 0.0
        )
        lipid_tpr_add = (
            baseline_vasc_tpr * (self._lipid_svr_factor - 1.0)
            if self._lipid_svr_factor != 1.0
            else 0.0
        )
        if self._pneumo_svr_factor != 1.0:
            pneumo_eff_svr = 1.0 + (self._pneumo_svr_factor - 1.0) * (0.30 + 0.70 * self._pneumo_humoral_gain)
            pneumo_tpr_add = baseline_vasc_tpr * (pneumo_eff_svr - 1.0)
        else:
            pneumo_tpr_add = 0.0
        vaso_neg_tpr = min(0.0, self.delta_tpr_vasopressors)
        vaso_pos_tpr = max(0.0, self.delta_tpr_vasopressors)
        stim_tpr_delta = (eff_crisis_svr + eff_dist_svr) / 1000.0
        stim_neg_tpr = min(0.0, stim_tpr_delta)
        stim_pos_tpr = max(0.0, stim_tpr_delta)
        # Floor vasodilatory tone before adding positive pressor rescue so severe
        # anaphylaxis + ACEi/BB does not bury rescue vasopressors inside _tpr_floor.
        vasc_pre_rescue = (
            max(
                self._tpr_floor,
                endogenous_no_pneumo + distributive_tpr_offset + vaso_neg_tpr + stim_neg_tpr,
            )
            + vaso_pos_tpr
            + stim_pos_tpr
        )
        eff_tpr = max(
            self._tpr_floor,
            (vasc_pre_rescue + mb_tpr_add + lipid_tpr_add + pneumo_tpr_add) * self._ca_tpr_factor,
        )

        rev_o2_loss = self._reversible_o2_loss
        current_sv = raw_sv * preload_sv_factor * self.vasopressor_sv_factor * self._anemia_sv_factor * self._co2_sv_factor
        if self.patient.heart_failure != "none" and self._last_lap_tm > 30.0:
            current_sv *= 1.0 - 0.22 * clamp01((self._last_lap_tm - 30.0) / 18.0)
        current_sv = self._apply_afterload_coupling(
            current_sv,
            eff_tpr,
            current_hr,
            self._non_phenyl_sv_factor,
            phenyl_svr_factor=self._phenyl_svr_factor,
            nore_svr_factor=self._nore_svr_factor,
            dist_sv=eff_dist_sv,
            beta_occupancy=self._beta_occupancy,
            acute_beta_occupancy=self._acute_beta_occupancy,
            amiodarone_ees_factor=self._amiodarone_ees_factor,
            reversible_o2_loss=rev_o2_loss,
        )
        # Reversible O2-supply shortfalls share one ceiling so global hypoxemia
        # is not counted twice; countershock stunning, permanent injury, and
        # electrical failure apply multiplicatively on top.
        current_sv = max(0.0, current_sv) * self._coronary_sv_keep() * self.acidosis_factor

        if self._pacing_sv_unified:
            current_sv *= self._pacing_sv_mult
        else:
            if rhythm is not RhythmType.SINUS and not pacing_active:
                current_sv *= self._rhythm_sv_factor(current_hr)
            if self._pacing_sv_mult != 1.0:
                current_sv *= self._pacing_sv_mult
        current_sv *= (
            (1.0 - self.toxic_contractility_loss)
            * self._ca_sv_factor
            * self._hypothermia_sv_factor
            * (1.0 - 0.55 * self.hyperkalemia_block)
            * self._mg_sv_factor
        )

        if (
            silent
            or (not pacing_active and rhythm is not RhythmType.SINUS and rhythm in PULSELESS_RHYTHMS)
            or current_hr <= 0.0
        ):
            current_hr = current_sv = 0.0
        elif current_sv > 0.0 and (
            self.vasopressor_sv_factor > 1.10
            or current_hr > 130.0
            or current_sv * current_hr / 1000.0 > 1.15 * self.base_co_l_min
            or self._embolic_pvr_factor > 1.50
            or self._protamine_pvr_factor > 1.50
            or (self._last_ph_rel_pvr > 1.35 if self._pulmonary_hypertension else self._last_eff_pvr > 2.80)
            or self._rv_ischemia > 0.0
            or self._last_rv_overload_keep < 1.0
            or self._tamponade_p_peri > 4.0
        ):
            current_sv = self._cap_sv_by_venous_return(
                current_sv, eff_tpr, current_hr, self.vasopressor_sv_factor,
            )
        if current_hr <= 0.0 or current_sv <= 0.0:
            intrinsic_co = intrinsic_map = 0.0
        else:
            intrinsic_co = current_hr * current_sv / 1000.0
            intrinsic_map = clamp(current_hr * current_sv * eff_tpr, 0.0, 300.0)
        return current_hr, current_sv, eff_tpr, intrinsic_co, intrinsic_map, silent

    def _distributive_tpr_offset(self, sepsis_sev: float, anaph_sev: float) -> float:
        cfg = self.config
        return -(
            cfg.sepsis_svr_drop_wood * sepsis_sev
            + cfg.anaphylaxis_svr_drop_wood * anaph_sev * self._anaph_cofactor
        ) * self._tpr_scale / 1000.0

    def _apply_va_ecmo_afterload(
        self,
        current_hr: float,
        current_sv: float,
        eff_tpr: float,
        intrinsic_co: float,
        intrinsic_map: float,
        venous_pressure: float,
        pump_flow: float,
    ) -> tuple[float, float, float]:
        """Solve native LV ejection against retrograde VA ECMO aortic afterload."""
        if current_hr <= 0.0 or current_sv <= 0.0 or pump_flow <= 0.0:
            return current_sv, intrinsic_co, intrinsic_map
        contractility = clamp(
            self._non_phenyl_sv_factor
            * self._drug_sv
            * self._coronary_sv_keep()
            * self.acidosis_factor
            * (1.0 - self.toxic_contractility_loss)
            * min(1.0, self._ca_sv_factor)
            * self._hypothermia_sv_factor
            * (1.0 - 0.55 * self.hyperkalemia_block)
            * self._mg_sv_factor
            * self._amiodarone_ees_factor,
            0.05,
            2.5,
        )
        ees = (
            0.85
            if self.patient.heart_failure == "hfref"
            else (2.5 if self.patient.heart_failure == "hfpef" else 2.2)
        ) * contractility
        sv_0 = current_sv
        imap_0 = intrinsic_map
        p_margin = max(12.0, sv_0 * ees * 1.35)
        # Gate venous-floor elevation smoothly across low pump flows so trickle flow
        # does not close the aortic valve when intrinsic_map < venous_pressure.
        vp_floor = venous_pressure * clamp01(pump_flow / 0.15)
        map_ao_closed = clamp(pump_flow * 1000.0 * eff_tpr, vp_floor, 300.0)
        if map_ao_closed - imap_0 >= p_margin:
            sv_lv = 0.0
        else:
            p_pump = pump_flow * 1000.0 * eff_tpr
            k = current_hr * eff_tpr
            map_ao_full = clamp(p_pump + k * sv_0, vp_floor, 300.0)
            if map_ao_full <= imap_0:
                sv_lv = sv_0
            else:
                # Exact piecewise-linear fixed point of sv = sv_0 * clamp01(1 - (map_ao - imap_0)/p_margin).
                sv_hi = sv_0 * clamp01(1.0 - max(0.0, 300.0 - imap_0) / p_margin)
                sv_lo = sv_0 * clamp01(1.0 - max(0.0, vp_floor - imap_0) / p_margin)
                if p_pump + k * sv_hi >= 300.0:
                    sv_lv = sv_hi
                elif p_pump + k * sv_lo <= vp_floor:
                    sv_lv = sv_lo
                else:
                    sv_lv = clamp(sv_0 * (p_margin + imap_0 - p_pump) / (p_margin + sv_0 * k), 0.0, sv_0)
        co_lv = current_hr * sv_lv / 1000.0
        return sv_lv, co_lv, clamp(co_lv * 1000.0 * eff_tpr, 0.0, 300.0)

    def _apply_va_ecmo_inflow_cap(
        self,
        current_sv: float,
        intrinsic_co: float,
        eff_tpr: float,
        pump_flow: float,
        lv_inflow_val: float,
    ) -> tuple[float, float, float]:
        """Enforce pulmonary venous inflow and Guyton venous-return conservation on VA ECMO."""
        intrinsic_map = clamp(intrinsic_co * 1000.0 * eff_tpr, 0.0, 300.0)
        if intrinsic_co <= 0.0 or lv_inflow_val < 0.0 or pump_flow <= 0.0:
            return current_sv, intrinsic_co, intrinsic_map
        va_inflow_blend = clamp01(pump_flow / 0.25)
        eff_lv_vent = min(self._ecmo_lv_vent_l_min, pump_flow)
        bronchial_inflow = 0.05 * pump_flow
        cong_drain = 0.012 * self._pulmonary_congestion_ml
        eff_rvr_va = max(0.1, self.venous_return_resistance * self._pneumo_rvr_factor * self._position_rvr_factor())
        tamp_mcfp_add, vr_floor_rap = self._tamponade_vr_terms()
        eff_mcfp_va = self._effective_mcfp(self._last_mcfp) + tamp_mcfp_add
        vr_max_rem = max(
            0.0,
            max(0.0, eff_mcfp_va - vr_floor_rap) * self._last_starling_keep / eff_rvr_va
            - self._ecmo_venous_drain_l_min,
        )
        va_inflow_cap = max(
            0.0,
            min(lv_inflow_val, vr_max_rem) + bronchial_inflow - eff_lv_vent + cong_drain,
        )
        if intrinsic_co > va_inflow_cap:
            margin = 0.02 * va_inflow_cap
            capped_co = (
                0.0
                if va_inflow_cap <= 0.0
                else va_inflow_cap + margin * math.tanh((intrinsic_co - va_inflow_cap) / max(1e-6, margin))
            )
            new_co = intrinsic_co + va_inflow_blend * (capped_co - intrinsic_co)
            scale = clamp01(new_co / intrinsic_co)
            current_sv *= scale
            intrinsic_co = new_co
            intrinsic_map = clamp(intrinsic_co * 1000.0 * eff_tpr, 0.0, 300.0)
        return current_sv, intrinsic_co, intrinsic_map

    def _apply_va_ecmo_lv(
        self,
        current_hr: float,
        current_sv: float,
        eff_tpr: float,
        intrinsic_co: float,
        intrinsic_map: float,
        venous_pressure: float,
        pump_flow: float,
        lv_inflow_val: float,
    ) -> tuple[float, float, float]:
        """Apply VA-ECMO retrograde aortic afterload and pulmonary venous inflow cap."""
        sv, co, _ = self._apply_va_ecmo_afterload(
            current_hr, current_sv, eff_tpr, intrinsic_co, intrinsic_map, venous_pressure, pump_flow,
        )
        return self._apply_va_ecmo_inflow_cap(sv, co, eff_tpr, pump_flow, lv_inflow_val)

    def _blend_arrest_venous_pressure(self, co: float, span: float) -> float:
        """Interpolate venous pressure between active RAP and Guyton low-flow equilibrium."""
        arrest_share = 1.0 - clamp01(co / span)
        guyton_vp = max(
            self._last_rap,
            clamp(self._last_mcfp - co * self.venous_return_resistance, 0.0, self._last_mcfp),
        )
        return self._last_rap + arrest_share * (guyton_vp - self._last_rap)

    @staticmethod
    def _smooth_lumen_map(perf_map: float, p_eff: float) -> float:
        return p_eff + (perf_map * perf_map) / (perf_map + p_eff) if (perf_map + p_eff) > 0.0 else 0.0

    def _compute_state(
        self,
        preload_sv_factor: float | None = None,
        sepsis_sev: float | None = None,
        anaph_sev: float | None = None,
        distributive_tpr_offset: float | None = None,
        hr_base: float | None = None,
        *,
        _include_stim: bool = True,
        _update_stim: bool = False,
        _cache: bool = True,
        electrically_silent: bool | None = None,
    ) -> HemoState:
        if sepsis_sev is None:
            sepsis_sev = clamp01(self._sepsis_severity)
        if anaph_sev is None:
            anaph_sev = self._anaph_vaso_sev if self._anaphylaxis_severity > 0.0 else 0.0
        if distributive_tpr_offset is None:
            distributive_tpr_offset = self._distributive_tpr_offset(sepsis_sev, anaph_sev)
        if hr_base is None:
            hr_base = self._calc_hr()
        if preload_sv_factor is None:
            preload_sv_factor = self._last_preload_sv_factor

        current_hr, current_sv, eff_tpr, intrinsic_co, intrinsic_map, silent = self._compute_intrinsic(
            preload_sv_factor,
            sepsis_sev,
            distributive_tpr_offset,
            hr_base,
            anaph_sev=anaph_sev,
            include_stim=_include_stim,
            electrically_silent=electrically_silent,
        )
        self._last_eff_tpr = eff_tpr
        if _cache:
            self._last_uncapped_intrinsic_co = intrinsic_co
        co = intrinsic_co
        map_val = perfusion_map = intrinsic_map
        svr_val = 1000.0 * eff_tpr if co > 0.0 else 0.0
        venous_pressure = self._last_rap
        lap_val = self._effective_lap()
        rv_co_val = self._last_rv_co
        lv_inflow_val = self._last_lv_inflow
        cpr_perfusion_map = 0.0
        cpr_weight = 0.0
        cpr_sbp = 0.0
        cpr_dbp = 0.0
        pump_flow = self._ecmo_arterial_flow_l_min
        nonpulsatile_map = 0.0
        pulmonary_flow = co
        if pump_flow > 0.0 or self._aortic_cross_clamp or self._cardioplegia_arrest:
            if self._aortic_cross_clamp or self._cardioplegia_arrest:
                current_sv = 0.0
                intrinsic_co = 0.0
                intrinsic_map = 0.0
                if self._cardioplegia_arrest:
                    current_hr = 0.0
            elif current_hr > 0.0 and current_sv > 0.0 and pump_flow > 0.0:
                # Retrograde VA ECMO aortic afterload opposes native LV ejection along
                # ventricular elastance Ees (Burkhoff 2015; porcine data in Ostadal 2015;
                # simulation in Donker 2019).
                current_sv, intrinsic_co, intrinsic_map = self._apply_va_ecmo_lv(
                    current_hr, current_sv, eff_tpr, intrinsic_co, intrinsic_map,
                    venous_pressure, pump_flow, lv_inflow_val,
                )
            pump_total_co = intrinsic_co + pump_flow
            arrest_co_span = max(ARREST_CO_L_MIN, 0.25 * self.base_co_l_min)
            pump_vp = (
                self._blend_arrest_venous_pressure(pump_total_co, arrest_co_span)
                if pump_total_co < arrest_co_span
                else venous_pressure
            )
            pump_perf_map = clamp(pump_total_co * 1000.0 * eff_tpr, 0.0, 300.0)
            pump_only_perf = clamp(pump_flow * 1000.0 * eff_tpr, 0.0, 300.0)
            pump_flow_gate = clamp01(pump_flow / 0.15)
            # Static filling pressure floor depends only on intrinsic flow and MCFP/RAP so
            # arterial lumen pressure rises strictly monotonically with pump flow across
            # vasoplegia and hypervolemia while approaching CO * SVR at normal flows.
            intrinsic_arrest = 1.0 - clamp01(intrinsic_co / arrest_co_span)
            p_static = max(self._last_mcfp, self._last_rap)
            p_eff = self._last_rap + intrinsic_arrest * (p_static - self._last_rap)
            np_smooth = self._smooth_lumen_map(pump_only_perf, p_eff)
            nonpulsatile_map = clamp(
                pump_only_perf + (np_smooth - pump_only_perf) * pump_flow_gate,
                0.0,
                300.0,
            )
            smooth_lumen = self._smooth_lumen_map(pump_perf_map, p_eff)
            hard_lumen = max(pump_perf_map, p_eff)
            pump_lumen_map = clamp(
                hard_lumen + intrinsic_arrest * (smooth_lumen - hard_lumen),
                0.0,
                300.0,
            )
            # Keep pump-onset MAP and RAP continuous as pump_flow -> 0+ in low-output beating shock.
            if not self._aortic_cross_clamp and not self._cardioplegia_arrest and pump_flow_gate < 1.0:
                if intrinsic_co <= 0.0:
                    native_vp = max(self._last_rap, self._last_mcfp)
                    native_lumen = native_vp
                elif intrinsic_co < ARREST_CO_L_MIN:
                    native_vp = self._blend_arrest_venous_pressure(intrinsic_co, ARREST_CO_L_MIN)
                    native_lumen = self.lumen_map(intrinsic_map, max(native_vp, self._last_mcfp))
                else:
                    native_vp = venous_pressure
                    native_lumen = self.lumen_map(intrinsic_map, max(native_vp, self._last_mcfp))
                pump_vp = native_vp + pump_flow_gate * (pump_vp - native_vp)
                pump_lumen_map = max(
                    pump_perf_map,
                    native_lumen + pump_flow_gate * (pump_lumen_map - native_lumen),
                )
            co = pump_total_co
            pulmonary_flow = intrinsic_co
            venous_pressure = pump_vp
            perfusion_map = pump_perf_map
            map_val = pump_lumen_map
            svr_val = 1000.0 * eff_tpr if co > 0.0 else 0.0
            if intrinsic_co <= 0.0:
                rv_co_val = lv_inflow_val = 0.0

        if _include_stim and _update_stim:
            if (
                perfusion_map <= 0.0
                or (
                    self.dist_hr == 0.0
                    and self.dist_sv == 0.0
                    and self.dist_svr == 0.0
                    and self.crisis_hr == 0.0
                    and self.crisis_svr == 0.0
                )
            ):
                self._stim_map = 0.0
            else:
                u_hr, u_sv, u_tpr, u_co, u_map, _ = self._compute_intrinsic(
                    preload_sv_factor,
                    sepsis_sev,
                    distributive_tpr_offset,
                    hr_base,
                    anaph_sev=anaph_sev,
                    include_stim=False,
                    electrically_silent=silent,
                )
                if pump_flow > 0.0 or self._aortic_cross_clamp or self._cardioplegia_arrest:
                    if self._aortic_cross_clamp or self._cardioplegia_arrest:
                        u_co_post = 0.0
                    elif u_hr > 0.0 and u_sv > 0.0 and pump_flow > 0.0:
                        _, u_co_post, _ = self._apply_va_ecmo_lv(
                            u_hr, u_sv, u_tpr, u_co, u_map, self._last_rap, pump_flow, self._last_lv_inflow,
                        )
                    else:
                        u_co_post = u_co
                    unstim_perf = clamp((u_co_post + pump_flow) * 1000.0 * u_tpr, 0.0, 300.0)
                else:
                    unstim_perf = u_map
                self._stim_map = clamp(perfusion_map - unstim_perf, 0.0, perfusion_map)

        if pump_flow > 0.0 or self._aortic_cross_clamp or self._cardioplegia_arrest:
            if self._compressions and not self._aortic_cross_clamp and not self._cardioplegia_arrest:
                cpr_co, cpr_filling, pulse_mult, rap_leaning_add, pit_excess = self._cpr_flow_factors(eff_tpr)
                cpr_cut_flow = max(0.1, 1.8 * cpr_co)
                native_cpr_w = (
                    clamp01(1.0 - max(0.0, intrinsic_co - 1.2 * cpr_co) / max(0.1, cpr_co))
                    if cpr_co > 0.0
                    else 0.0
                )
                if cpr_co > 0.0 and pump_flow < cpr_cut_flow and native_cpr_w > 0.0:
                    pump_cpr_w = clamp01(1.0 - pump_flow / cpr_cut_flow)
                    cpr_weight = pump_cpr_w * native_cpr_w
                    residual_cpr_co = cpr_co * pump_cpr_w
                    pulmonary_flow = max(intrinsic_co, residual_cpr_co)
                    co = pulmonary_flow + pump_flow
                    total_perf = clamp(co * 1000.0 * eff_tpr, 0.0, 300.0)
                    cpr_driven_perf = clamp((residual_cpr_co + pump_flow) * 1000.0 * eff_tpr, 0.0, 300.0)
                    svr_val = 1000.0 * eff_tpr if co > 0.0 else 0.0
                    cpr_vp, eff_leaning = self._cpr_venous_and_leaning(
                        co, cpr_driven_perf, cpr_filling, rap_leaning_add, pit_excess,
                    )
                    venous_pressure = pump_vp + cpr_weight * (cpr_vp - pump_vp)
                    raw_sbp, raw_dbp = compression_pressures(
                        cpr_driven_perf,
                        venous_pressure,
                        filling_factor=clamp01(cpr_filling),
                        pulse_scale=pulse_mult,
                        leaning_rap=eff_leaning,
                    )
                    cpr_net_perf = max(0.0, cpr_driven_perf - pump_cpr_w * eff_leaning)
                    base_pump_perf = pump_flow_gate * pump_perf_map
                    cpr_perfusion_map = base_pump_perf + native_cpr_w * (cpr_net_perf - base_pump_perf)
                    total_perf_net = max(0.0, total_perf - cpr_weight * eff_leaning)
                    perfusion_map = max(
                        pump_perf_map,
                        cpr_perfusion_map,
                        pump_perf_map + pump_flow_gate * (total_perf_net - pump_perf_map),
                    )
                    ecpr_p_eff = max(p_eff, venous_pressure)
                    total_np_smooth = self._smooth_lumen_map(perfusion_map, ecpr_p_eff)
                    total_np_hard = max(perfusion_map, ecpr_p_eff)
                    total_np_map = clamp(
                        total_np_hard + intrinsic_arrest * (total_np_smooth - total_np_hard),
                        venous_pressure,
                        300.0,
                    )
                    cpr_static_p = max(venous_pressure, self._last_mcfp)
                    cpr_base_p = cpr_static_p + pump_flow_gate * (
                        max(cpr_static_p, total_np_map) - cpr_static_p
                    )
                    cpr_dbp = max(venous_pressure, cpr_base_p + cpr_weight * (raw_dbp - cpr_base_p))
                    cpr_sbp = max(cpr_dbp, cpr_base_p + cpr_weight * (raw_sbp - cpr_base_p))
                    cpr_art_map = clamp(compression_mean_pressure(cpr_sbp, cpr_dbp), 0.0, 300.0)
                    gated_np_map = pump_lumen_map + pump_flow_gate * (total_np_map - pump_lumen_map)
                    map_val = max(pump_lumen_map, gated_np_map, cpr_art_map)
                    if intrinsic_co < residual_cpr_co:
                        lap_val = max(lap_val, venous_pressure)
                        rv_co_val = lv_inflow_val = pulmonary_flow
        elif self._compressions:
            # Compressions pump what fills the heart against arterial resistance;
            # anchoring to base_co_l_min keeps CPR perfusion pressure consistent
            # with base_tpr across HFrEF without inflating CPR flow.
            cpr_co, cpr_filling, pulse_mult, rap_leaning_add, pit_excess = self._cpr_flow_factors(eff_tpr)
            cpr_weight = (
                clamp01(1.0 - max(0.0, intrinsic_co - 1.2 * cpr_co) / max(0.1, cpr_co))
                if cpr_co > 0.0
                else 0.0
            )
            if cpr_co > 0.0 and cpr_weight > 0.0:
                raw_cpr_perf = clamp(cpr_co * 1000.0 * eff_tpr, 0.0, 300.0)
                co = max(intrinsic_co, cpr_co)
                pulmonary_flow = co
                svr_val = 1000.0 * eff_tpr if co > 0.0 else 0.0
                cpr_vp, eff_leaning = self._cpr_venous_and_leaning(
                    co, raw_cpr_perf, cpr_filling, rap_leaning_add, pit_excess,
                )
                venous_pressure = venous_pressure + cpr_weight * (cpr_vp - venous_pressure)
                raw_cpr_sbp, raw_cpr_dbp = compression_pressures(
                    raw_cpr_perf,
                    venous_pressure,
                    filling_factor=clamp01(cpr_filling),
                    pulse_scale=pulse_mult,
                    leaning_rap=eff_leaning,
                )
                cpr_static_p = max(venous_pressure, self._last_mcfp)
                native_lumen = self.lumen_map(intrinsic_map, cpr_static_p)
                cpr_sbp = max(venous_pressure, cpr_static_p + cpr_weight * (raw_cpr_sbp - cpr_static_p))
                cpr_dbp = max(venous_pressure, cpr_static_p + cpr_weight * (raw_cpr_dbp - cpr_static_p))
                cpr_sbp = max(cpr_sbp, cpr_dbp)
                cpr_perfusion_map = cpr_weight * max(0.0, raw_cpr_perf - eff_leaning)
                perfusion_map = max(intrinsic_map, cpr_perfusion_map)
                cpr_art_map = clamp(compression_mean_pressure(cpr_sbp, cpr_dbp), 0.0, 300.0)
                map_val = max(native_lumen, cpr_art_map)
                if intrinsic_co < cpr_co:
                    lap_val = max(lap_val, venous_pressure)
                    rv_co_val = lv_inflow_val = co
            elif co <= 0.0:
                venous_pressure = max(self._last_rap, self._last_mcfp)
                map_val = clamp(venous_pressure, 0.0, 300.0)
                rv_co_val = lv_inflow_val = 0.0
            else:
                map_val = self.lumen_map(intrinsic_map, max(venous_pressure, self._last_mcfp))
        elif co <= 0.0:
            # Without flow, pressures equilibrate at mean systemic filling pressure
            # (or intrathoracic pleural pressure when positive ITP collapses the venae cavae).
            venous_pressure = max(self._last_rap, self._last_mcfp)
            map_val = clamp(venous_pressure, 0.0, 300.0)
            rv_co_val = lv_inflow_val = 0.0
        elif co < ARREST_CO_L_MIN:
            arrest_share = 1.0 - clamp01(co / ARREST_CO_L_MIN)
            venous_pressure = self._blend_arrest_venous_pressure(co, ARREST_CO_L_MIN)
            map_val = self.lumen_map(intrinsic_map, max(venous_pressure, self._last_mcfp))
            rv_co_val = self._last_rv_co + arrest_share * (co - self._last_rv_co)
            lv_inflow_val = self._last_lv_inflow + arrest_share * (co - self._last_lv_inflow)
        else:
            map_val = self.lumen_map(intrinsic_map, max(venous_pressure, self._last_mcfp))

        rhythm = self._rhythm_type
        adeno_paused = (
            self._adenosine_av_block >= self.config.adenosine_pause_threshold
            and rhythm is not RhythmType.VTACH
            and not silent
            and not self._cardioplegia_arrest
        )
        paced_capture = (
            self._pacing_captured
            and not silent
            and not self._cardioplegia_arrest
            and rhythm is not RhythmType.VFIB
            and current_hr > 0.0
        )
        effective_rhythm = (
            RhythmType.ASYSTOLE
            if (
                silent
                or self._cardioplegia_arrest
                or (current_hr <= 0.0 and not adeno_paused and rhythm is not RhythmType.VFIB)
            )
            else (
                RhythmType.SINUS
                if (paced_capture and rhythm is RhythmType.ASYSTOLE)
                else rhythm
            )
        )
        result = HemoState(
            map=map_val,
            hr=current_hr,
            sv=current_sv,
            pulse_pressure_factor=self._epi_pulse_factor * self._alpha_pulse_factor,
            svr=svr_val,
            co=co,
            tpr=self.tpr_tone * self._drug_tpr,
            sv_star=self.sv_tone * self._drug_sv,
            tde_sv=self.tde_sv,
            ce_sevo=self.ce_sevo,
            mcfp=self._last_mcfp,
            lap=lap_val,
            pvr=self._last_pvr,
            rv_co=rv_co_val,
            lv_inflow=lv_inflow_val,
            preload_factor=self._last_preload_factor,
            rhythm_type=effective_rhythm,
            compressions=self._compressions,
            intrinsic_co=intrinsic_co,
            intrinsic_map=intrinsic_map,
            perfusion_map=perfusion_map,
            cpr_perfusion_map=cpr_perfusion_map,
            cpr_weight=cpr_weight,
            cpr_sbp=cpr_sbp,
            cpr_dbp=cpr_dbp,
            venous_pressure=venous_pressure,
            pulmonary_flow=pulmonary_flow,
            pump_flow=pump_flow,
            nonpulsatile_map=nonpulsatile_map,
            paced_capture=paced_capture,
            paced_mode=self._pacing_mode if paced_capture else "off",
        )
        if _cache:
            self._cached_state = result
            self._cached_state_bv = self.blood_volume
            self._prev_co = result.co
            self._last_pulmonary_flow = result.pulmonary_flow
        return result

    def set_cpr_quality(
        self,
        *,
        rate: float | None = None,
        depth_cm: float | None = None,
        recoil: float | None = None,
    ) -> None:
        """Update CPR compression rate (/min), depth (cm), and full-recoil fraction (0-1)."""
        r_val = finite_number("CPR rate", rate) if rate is not None else None
        d_val = finite_number("CPR depth", depth_cm) if depth_cm is not None else None
        rec_val = finite_number("CPR recoil", recoil) if recoil is not None else None
        changed = False
        if r_val is not None and r_val != self.cpr_rate:
            self.cpr_rate = r_val
            changed = True
        if d_val is not None and d_val != self.cpr_depth_cm:
            self.cpr_depth_cm = d_val
            changed = True
        if rec_val is not None and rec_val != self.cpr_recoil:
            self.cpr_recoil = rec_val
            changed = True
        if changed:
            self.invalidate_state_cache()

    def set_pacing_capture(
        self,
        *,
        captured: bool,
        mode: str = "off",
        rate_bpm: float = 0.0,
        sv_multiplier: float = 1.0,
        unified: bool = False,
    ) -> None:
        """Apply evaluated cardiac pacing capture and SV modifier."""
        cap = bool(captured)
        m = str(mode)
        r = finite_number("pacing rate", rate_bpm) if cap else 0.0
        sv_m = clamp(finite_number("pacing sv_multiplier", sv_multiplier), 0.1, 1.5)
        uni = bool(unified)
        if (
            cap != self._pacing_captured
            or m != self._pacing_mode
            or r != self._pacing_rate_bpm
            or sv_m != self._pacing_sv_mult
            or uni != self._pacing_sv_unified
        ):
            self._pacing_captured = cap
            self._pacing_mode = m
            self._pacing_rate_bpm = r
            self._pacing_sv_mult = sv_m
            self._pacing_sv_unified = uni
            self.invalidate_state_cache()

    def unpaced_rhythm_sv_factor(self) -> float:
        """Unpaced rhythm stroke-volume multiplier (1.0 for sinus or standstill rhythms)."""
        rhythm = self._rhythm_type
        if rhythm is RhythmType.SINUS or rhythm in PULSELESS_RHYTHMS or self._electrically_silent or self._cardioplegia_arrest:
            return 1.0
        return float(self._rhythm_sv_factor(self.intrinsic_rhythm_hr()))

    def intrinsic_rhythm_hr(self) -> float:
        """Return the patient's unpaced intrinsic ventricular rate (bpm) for pacemaker sensing."""
        rhythm = self._rhythm_type
        if self._electrically_silent or self._cardioplegia_arrest or rhythm in PULSELESS_RHYTHMS:
            return 0.0
        sinus_hr = self._clamp_sinus_hr(self._calc_hr() + self.crisis_hr + self.dist_hr)
        return float(self._effective_beating_hr(self._rhythm_rate(sinus_hr)))

    def atrial_rhythm_hr(self) -> float:
        """Underlying atrial depolarization rate (bpm) independent of AV-nodal conduction block.

        Used to render non-conducted P waves during adenosine complete AV block
        (Belardinelli 1989; DiMarco 1983, 1985; Rankin 1989; Glatter 1999).
        """
        rhythm = self._rhythm_type
        if (
            self._electrically_silent
            or self._cardioplegia_arrest
            or rhythm not in (RhythmType.SINUS, RhythmType.SINUS_BRADY, RhythmType.SVT)
        ):
            return 0.0
        sinus_hr = self._clamp_sinus_hr(self._calc_hr() + self.crisis_hr + self.dist_hr)
        rate = self._rhythm_rate(sinus_hr)
        if rhythm in (RhythmType.SINUS, RhythmType.SINUS_BRADY) and self._adenosine_av_block > 0.0:
            rate *= 1.0 - 0.25 * clamp01(self._adenosine_av_block)
        rate *= (
            (1.0 - self.config.hypoxia_hr_depression * self.myocardial_hypoxia)
            * self.coronary.electrical_factor
            * self._hypothermia_hr_factor
            * (1.0 - self.sodium_block)
            * (1.0 - 0.75 * self.hyperkalemia_block)
            * (1.0 - 0.75 * self.magnesium_block)
        )
        return float(clamp(rate, 20.0, 260.0)) if rate > 0.0 else 0.0

    def _rhythm_rate(self, sinus_hr: float) -> float:
        """Ventricular rate from the underlying sinus rate; untreated AF with RVR is 110-180+ bpm."""
        rhythm = self._rhythm_type
        if rhythm is RhythmType.SINUS:
            return sinus_hr
        if rhythm is RhythmType.SVT:
            av_keep = (
                (1.0 - 0.16 * self._beta_occupancy)
                * (1.0 - 0.14 * self._amiodarone_hr_effect)
                * (1.0 - 0.15 * self._dex_symp)
            )
            return max(135.0, FIXED_RHYTHM_RATE[RhythmType.SVT] * av_keep)
        fixed = FIXED_RHYTHM_RATE.get(rhythm)
        if fixed is not None:
            return fixed
        if rhythm is RhythmType.AFIB:
            excess_sinus = max(0.0, sinus_hr - 76.0)
            rvr_drive = 110.0 + 95.0 * math.tanh(1.25 * excess_sinus / 95.0)
            av_keep = (
                (1.0 - self.config.beta_block_af_rate * self._beta_occupancy)
                * (1.0 - self.config.amiodarone_af_rate * self._amiodarone_hr_effect)
                * (1.0 - 0.15 * self._dex_symp)
            )
            return min(HR_MAX, max(sinus_hr, rvr_drive * av_keep))
        if rhythm is RhythmType.SINUS_BRADY:
            return min(
                sinus_hr,
                50.0
                + self.config.glyco_brady_relief * self._vagal_block * self._brainstem_viability
                + self._adrenergic_chrono,
            )
        return sinus_hr

    @property
    def state(self) -> HemoState:
        if self._cached_state is not None:
            return self._cached_state
        return self._compute_state()

    def evaluate_state(self, *, include_stim: bool = True) -> HemoState:
        """Evaluate HemoState without updating the state cache."""
        return self._compute_state(_include_stim=include_stim, _cache=False)

    @property
    def tpr(self) -> float:
        return self.tpr_tone * self._drug_tpr

    def _calc_hr(self):
        base_hr = self.hr_tone * self._drug_hr
        if self._brainstem_viability < 0.50:
            # Autonomically denervated heart shifts toward age-dependent intrinsic HR
            # (Jose and Collison 1970: IHR = 118.1 - 0.57 * age; Meyfroidt 2019),
            # while preserving direct SA-node slowing (e.g. amiodarone).
            ihr = clamp(118.1 - 0.57 * self.patient.age, 75.0, 110.0)
            ihr_eff = ihr * (1.0 - self.config.amiodarone_hr_reduction * self._amiodarone_hr_effect)
            denervation = clamp01((0.50 - self._brainstem_viability) / 0.50)
            base_hr += denervation * (ihr_eff - base_hr)
        pneumo_vagal = self._pneumo_vagal_hr_delta * (1.0 - self._vagal_block)
        return (
            base_hr
            + self.smoothed_chemo_hr
            + self.smoothed_baro_hr
            + self.smoothed_epi_hr
            + self._hemorrhage_fast_hr
            + self._anemia_hr_boost
            + self._neuraxial_hr_effect
            + pneumo_vagal
        )

    def _hr_sv_factor(self, hr: float) -> float:
        # Su Eq. 9 also increases filling when HR falls below baseline. Heart
        # failure, especially HFpEF, loses more filling during tachycardia, and
        # extreme rates (>170 bpm) curtail diastolic ventricular filling.
        inv_base_hr = self._inv_base_hr
        factor = max(0.1, 1.0 - self.config.hr_sv_coupling * math.log(max(35.0, hr) * inv_base_hr))
        severe_tachy = max(0.0, (hr - 170.0) / 45.0)
        diastolic_limit = 1.0 + 1.8 * severe_tachy * severe_tachy
        tachy_gain = max(self.failure.tachycardia_gain, 0.12 if self._aortic_stenosis else 0.0)
        return factor / ((1.0 + tachy_gain * max(0.0, hr * inv_base_hr - 1.0)) * diastolic_limit)

    def step(self, dt: float, cp_prop: float, cp_remi: float, ce_nore: float, pit: float, paco2: float, pao2: float,
             dist_hr: float = 0.0, dist_sv: float = 0.0, dist_svr: float = 0.0,
             mac_sevo: float = 0.0, ce_epi: float = 0.0, ce_phenyl: float = 0.0,
             ce_vaso: float = 0.0, ce_dobu: float = 0.0, ce_mil: float = 0.0,
             ce_ntg: float = 0.0, ce_nicardipine: float = 0.0, ce_clevidipine: float = 0.0,
             ce_furosemide_veno: float = 0.0, furosemide_er_mcg_min: float = 0.0,
             ce_adenosine: float = 0.0,
             ce_esmolol: float = 0.0, ce_labetalol: float = 0.0, ce_glyco: float = 0.0,
             ce_ketamine: float = 0.0, ce_ketamine_hr: float | None = None,
             ce_atropine: float = 0.0, ce_ephedrine: float = 0.0,
             ce_neostigmine: float = 0.0,
             ce_amiodarone: float = 0.0, ce_amiodarone_vasc: float = 0.0, ce_amiodarone_hr: float = 0.0,
             sodium_block: float = 0.0, toxic_contractility_loss: float = 0.0,
             temp_c: float = 37.0, peep_cmH2O: float | None = None, sao2: float = 98.0,
             remifentanil_cp: float | None = None, ph: float = 7.4,
             ph_37: float | None = None,
             ce_midazolam: float = 0.0, ce_remimazolam: float = 0.0, ce_etomidate: float = 0.0,
             mac_n2o: float = 0.0,
             crisis_hr: float = 0.0, crisis_svr: float = 0.0,
             shivering: float = 0.0,
             *,
             ce_dex_cv: float = 0.0,
             ce_dex_vasc: float = 0.0,
             ce_dex_hr: float = 0.0,
             ce_slow_opioid: float = 0.0,
             morphine_histamine: float = 0.0,
             ce_albuterol_sys: float = 0.0,
             ecmo_arterial_flow_l_min: float = 0.0,
             ecmo_venous_drain_l_min: float | None = None,
             lv_vent_l_min: float = 0.0,
             aortic_cross_clamp: bool = False,
             cardioplegia_arrest: bool = False,
             cpb_open_drainage: bool = False,
             cpb_reservoir_ml: float = 0.0,
             protamine_svr_factor: float = 1.0,
             protamine_venous_pool_frac: float = 0.0,
             protamine_pvr_factor: float = 1.0,
             embolic_pvr_factor: float = 1.0,
             olv_pvr_factor: float = 1.0,
             tamponade_p_peri_mmhg: float = 0.0,
             tamponade_diastolic_keep: float = 1.0,
             tamponade_symp_tone: float = 0.0,
             pneumo_svr_factor: float = 1.0,
             pneumo_pvr_factor: float = 1.0,
             pneumo_rvr_factor: float = 1.0,
             pneumo_mcfp_add: float = 0.0,
             pneumo_icp_add: float = 0.0,
             pneumo_renal_factor: float = 1.0,
             pneumo_vagal_hr_delta: float = 0.0,
             extra_vasoplegia_svr_factor: float = 1.0,
             methylene_blue_svr_factor: float = 1.0,
             lipid_svr_factor: float = 1.0,
             ntg_sgc_keep: float = 1.0,
             neuraxial_svr_factor: float = 1.0,
             neuraxial_venous_pool_frac: float = 0.0,
             neuraxial_symp_vasc_block: float = 0.0,
             neuraxial_cardioaccel_block: float = 0.0,
             neuraxial_vasomotor_frac: float = 0.0,
             osmotic_diuresis_ml_min: float = 0.0,
             toxic_lung_water_ml_min: float = 0.0,
             vasoconstriction_threshold_c: float | None = None,
             myocardial_temp_c: float | None = None,
             brainstem_viability: float = 1.0,
             cns_depression: float = 0.0,
             naloxone_dr: float = 1.0,
             pit_series: tuple[float, ...] | list[float] | None = None,
             on_substep: Callable[[float, HemoState, float], None] | None = None) -> HemoState:
        """Advance the model by dt seconds and return the updated HemoState.

        Drug inputs follow their PK model units (mcg/mL for propofol, remimazolam,
        etomidate, ketamine, esmolol, amiodarone, furosemide, and adenosine; ng/mL
        for opioids, midazolam, dexmedetomidine, catecholamines, phenylephrine,
        milrinone, nitroglycerin, nicardipine, clevidipine, labetalol,
        anticholinergics, neostigmine, and ephedrine; effective MDI puffs for
        ce_albuterol_sys; mcg/min for furosemide_er_mcg_min; mU/L for vasopressin;
        MAC for sevoflurane and N2O), pressures are in mmHg except
        peep_cmH2O (cmH2O), temp_c/myocardial_temp_c are in °C, and dist_* are
        stimulation deltas (bpm, mL, Wood units). Optional site fallbacks default
        ce_ketamine_hr to ce_ketamine, remifentanil_cp to cp_remi,
        ecmo_venous_drain_l_min to ecmo_arterial_flow_l_min, ph_37 to ph, and
        myocardial_temp_c to temp_c.
        """
        if not math.isfinite(dt) or dt < 0.0:
            return self.state
        dt = min(dt, 3600.0)
        if not (
            -50.0 <= pit <= 100.0
            and 0.0 <= paco2 <= 300.0
            and 0.0 <= pao2 <= 1000.0
            and 15.0 <= temp_c <= 45.0
            and 0.0 <= sao2 <= 100.0
            and 6.2 <= ph <= 8.0
            and 0.0 <= cp_prop <= 1e6
            and 0.0 <= cp_remi <= 1e6
            and 0.0 <= ce_nore <= 1e6
            and -200.0 <= dist_hr <= 200.0
            and -200.0 <= dist_sv <= 200.0
            and -50.0 <= dist_svr <= 50.0
            and 0.0 <= mac_sevo <= 1e6
            and 0.0 <= ce_epi <= 1e6
            and 0.0 <= ce_phenyl <= 1e6
            and 0.0 <= ce_vaso <= 1e6
            and 0.0 <= ce_dobu <= 1e6
            and 0.0 <= ce_mil <= 1e6
            and 0.0 <= ce_ntg <= 1e6
            and 0.0 <= ce_nicardipine <= 1e6
            and 0.0 <= ce_clevidipine <= 1e6
            and 0.0 <= ce_furosemide_veno <= 1e6
            and 0.0 <= furosemide_er_mcg_min <= 1e6
            and 0.0 <= ce_adenosine <= 1e6
            and 0.0 <= ce_esmolol <= 1e6
            and 0.0 <= ce_labetalol <= 1e6
            and 0.0 <= ce_glyco <= 1e6
            and 0.0 <= ce_ketamine <= 1e6
            and 0.0 <= ce_atropine <= 1e6
            and 0.0 <= ce_ephedrine <= 1e6
            and 0.0 <= ce_neostigmine <= 1e6
            and 0.0 <= ce_amiodarone <= 1e6
            and 0.0 <= ce_amiodarone_vasc <= 1e6
            and 0.0 <= ce_amiodarone_hr <= 1e6
            and 0.0 <= sodium_block <= 1.0
            and 0.0 <= toxic_contractility_loss <= 1.0
            and 0.0 <= ce_midazolam <= 1e6
            and 0.0 <= ce_remimazolam <= 1e6
            and 0.0 <= ce_etomidate <= 1e6
            and 0.0 <= mac_n2o <= 1e6
            and -200.0 <= crisis_hr <= 200.0
            and -50.0 <= crisis_svr <= 50.0
            and 0.0 <= shivering <= 1.0
            and 0.0 <= ce_slow_opioid <= 1e6
            and 0.0 <= morphine_histamine <= 1.0
            and 0.0 <= ce_albuterol_sys <= 1e6
            and 0.0 <= ecmo_arterial_flow_l_min <= 20.0
            and 0.0 <= lv_vent_l_min <= 20.0
            and 0.0 <= cpb_reservoir_ml <= 1e6
            and 0.35 <= protamine_svr_factor <= 1.0
            and 0.0 <= protamine_venous_pool_frac <= 0.20
            and 1.0 <= protamine_pvr_factor <= 6.0
            and 1.0 <= embolic_pvr_factor <= 15.0
            and 0.5 <= olv_pvr_factor <= 5.0
            and 0.0 <= tamponade_p_peri_mmhg <= 50.0
            and 0.1 <= tamponade_diastolic_keep <= 1.0
            and 0.0 <= tamponade_symp_tone <= 1.0
            and 1.0 <= pneumo_svr_factor <= 2.5
            and 1.0 <= pneumo_pvr_factor <= 3.0
            and 1.0 <= pneumo_rvr_factor <= 3.0
            and 0.0 <= pneumo_mcfp_add <= 6.0
            and 0.0 <= pneumo_icp_add <= 12.0
            and 0.15 <= pneumo_renal_factor <= 1.0
            and -35.0 <= pneumo_vagal_hr_delta <= 0.0
            and 0.45 <= extra_vasoplegia_svr_factor <= 1.0
            and 1.0 <= methylene_blue_svr_factor <= 1.55
            and 1.0 <= lipid_svr_factor <= 1.35
            and 0.35 <= ntg_sgc_keep <= 1.0
            and 0.40 <= neuraxial_svr_factor <= 1.0
            and 0.0 <= neuraxial_venous_pool_frac <= 0.20
            and 0.0 <= neuraxial_symp_vasc_block <= 1.0
            and 0.0 <= neuraxial_cardioaccel_block <= 1.0
            and 0.0 <= neuraxial_vasomotor_frac <= 1.0
            and 0.0 <= osmotic_diuresis_ml_min <= 1e4
            and 0.0 <= toxic_lung_water_ml_min <= 1e4
            and 0.0 <= brainstem_viability <= 1.0
            and 0.0 <= cns_depression <= 1.0
            and 1.0 <= naloxone_dr <= 1e6
            and 0.0 <= ce_dex_cv <= 1e6
            and 0.0 <= ce_dex_vasc <= 1e6
            and 0.0 <= ce_dex_hr <= 1e6
        ):
            pit = clamp_finite(pit, -50.0, 100.0, self._last_pit)
            paco2 = clamp_finite(paco2, 0.0, 300.0, self._paco2_set)
            pao2 = clamp_finite(pao2, 0.0, 1000.0, self.config.pao2_set)
            temp_c = clamp_finite(temp_c, 15.0, 45.0, 37.0)
            sao2 = clamp_finite(sao2, 0.0, 100.0, 98.0)
            ph = clamp_finite(ph, 6.2, 8.0, 7.4)
            cp_prop = saturate_nonneg(cp_prop, 1e6)
            cp_remi = saturate_nonneg(cp_remi, 1e6)
            ce_nore = saturate_nonneg(ce_nore, 1e6)
            dist_hr = clamp_finite(dist_hr, -200.0, 200.0, 0.0)
            dist_sv = clamp_finite(dist_sv, -200.0, 200.0, 0.0)
            dist_svr = clamp_finite(dist_svr, -50.0, 50.0, 0.0)
            mac_sevo = saturate_nonneg(mac_sevo, 1e6)
            ce_epi = saturate_nonneg(ce_epi, 1e6)
            ce_phenyl = saturate_nonneg(ce_phenyl, 1e6)
            ce_vaso = saturate_nonneg(ce_vaso, 1e6)
            ce_dobu = saturate_nonneg(ce_dobu, 1e6)
            ce_mil = saturate_nonneg(ce_mil, 1e6)
            ce_ntg = saturate_nonneg(ce_ntg, 1e6)
            ce_nicardipine = saturate_nonneg(ce_nicardipine, 1e6)
            ce_clevidipine = saturate_nonneg(ce_clevidipine, 1e6)
            ce_furosemide_veno = saturate_nonneg(ce_furosemide_veno, 1e6)
            furosemide_er_mcg_min = saturate_nonneg(furosemide_er_mcg_min, 1e6)
            ce_adenosine = saturate_nonneg(ce_adenosine, 1e6)
            ce_esmolol = saturate_nonneg(ce_esmolol, 1e6)
            ce_labetalol = saturate_nonneg(ce_labetalol, 1e6)
            ce_glyco = saturate_nonneg(ce_glyco, 1e6)
            ce_ketamine = saturate_nonneg(ce_ketamine, 1e6)
            ce_atropine = saturate_nonneg(ce_atropine, 1e6)
            ce_ephedrine = saturate_nonneg(ce_ephedrine, 1e6)
            ce_neostigmine = saturate_nonneg(ce_neostigmine, 1e6)
            ce_amiodarone = saturate_nonneg(ce_amiodarone, 1e6)
            ce_amiodarone_vasc = saturate_nonneg(ce_amiodarone_vasc, 1e6)
            ce_amiodarone_hr = saturate_nonneg(ce_amiodarone_hr, 1e6)
            sodium_block = clamp_finite(sodium_block, 0.0, 1.0, 0.0)
            toxic_contractility_loss = clamp_finite(toxic_contractility_loss, 0.0, 1.0, 0.0)
            ce_midazolam = saturate_nonneg(ce_midazolam, 1e6)
            ce_remimazolam = saturate_nonneg(ce_remimazolam, 1e6)
            ce_etomidate = saturate_nonneg(ce_etomidate, 1e6)
            mac_n2o = saturate_nonneg(mac_n2o, 1e6)
            crisis_hr = clamp_finite(crisis_hr, -200.0, 200.0, 0.0)
            crisis_svr = clamp_finite(crisis_svr, -50.0, 50.0, 0.0)
            shivering = clamp_finite(shivering, 0.0, 1.0, 0.0)
            ce_slow_opioid = saturate_nonneg(ce_slow_opioid, 1e6)
            morphine_histamine = clamp_finite(morphine_histamine, 0.0, 1.0, 0.0)
            ce_albuterol_sys = saturate_nonneg(ce_albuterol_sys, 1e6)
            ecmo_arterial_flow_l_min = saturate_nonneg(ecmo_arterial_flow_l_min, 20.0)
            lv_vent_l_min = saturate_nonneg(lv_vent_l_min, 20.0)
            cpb_reservoir_ml = saturate_nonneg(cpb_reservoir_ml, 1e6)
            protamine_svr_factor = clamp_finite(protamine_svr_factor, 0.35, 1.0, 1.0)
            protamine_venous_pool_frac = clamp_finite(protamine_venous_pool_frac, 0.0, 0.20, 0.0)
            protamine_pvr_factor = clamp_finite(protamine_pvr_factor, 1.0, 6.0, 1.0)
            embolic_pvr_factor = clamp_finite(embolic_pvr_factor, 1.0, 15.0, 1.0)
            olv_pvr_factor = clamp_finite(olv_pvr_factor, 0.5, 5.0, 1.0)
            tamponade_p_peri_mmhg = clamp_finite(tamponade_p_peri_mmhg, 0.0, 50.0, 0.0)
            tamponade_diastolic_keep = clamp_finite(tamponade_diastolic_keep, 0.1, 1.0, 1.0)
            tamponade_symp_tone = clamp_finite(tamponade_symp_tone, 0.0, 1.0, 0.0)
            pneumo_svr_factor = clamp_finite(pneumo_svr_factor, 1.0, 2.5, 1.0)
            pneumo_pvr_factor = clamp_finite(pneumo_pvr_factor, 1.0, 3.0, 1.0)
            pneumo_rvr_factor = clamp_finite(pneumo_rvr_factor, 1.0, 3.0, 1.0)
            pneumo_mcfp_add = clamp_finite(pneumo_mcfp_add, 0.0, 6.0, 0.0)
            pneumo_icp_add = clamp_finite(pneumo_icp_add, 0.0, 12.0, 0.0)
            pneumo_renal_factor = clamp_finite(pneumo_renal_factor, 0.15, 1.0, 1.0)
            pneumo_vagal_hr_delta = clamp_finite(pneumo_vagal_hr_delta, -35.0, 0.0, 0.0)
            extra_vasoplegia_svr_factor = clamp_finite(extra_vasoplegia_svr_factor, 0.45, 1.0, 1.0)
            methylene_blue_svr_factor = clamp_finite(methylene_blue_svr_factor, 1.0, 1.55, 1.0)
            lipid_svr_factor = clamp_finite(lipid_svr_factor, 1.0, 1.35, 1.0)
            ntg_sgc_keep = clamp_finite(ntg_sgc_keep, 0.35, 1.0, 1.0)
            neuraxial_svr_factor = clamp_finite(neuraxial_svr_factor, 0.40, 1.0, 1.0)
            neuraxial_venous_pool_frac = clamp_finite(neuraxial_venous_pool_frac, 0.0, 0.20, 0.0)
            neuraxial_symp_vasc_block = clamp_finite(neuraxial_symp_vasc_block, 0.0, 1.0, 0.0)
            neuraxial_cardioaccel_block = clamp_finite(neuraxial_cardioaccel_block, 0.0, 1.0, 0.0)
            neuraxial_vasomotor_frac = clamp_finite(neuraxial_vasomotor_frac, 0.0, 1.0, 0.0)
            osmotic_diuresis_ml_min = saturate_nonneg(osmotic_diuresis_ml_min, 1e4)
            toxic_lung_water_ml_min = saturate_nonneg(toxic_lung_water_ml_min, 1e4)
            brainstem_viability = clamp_finite(brainstem_viability, 0.0, 1.0, 1.0)
            cns_depression = clamp_finite(cns_depression, 0.0, 1.0, 0.0)
            naloxone_dr = clamp_finite(naloxone_dr, 1.0, 1e6, 1.0)
            ce_dex_cv = saturate_nonneg(ce_dex_cv, 1e6)
            ce_dex_vasc = saturate_nonneg(ce_dex_vasc, 1e6)
            ce_dex_hr = saturate_nonneg(ce_dex_hr, 1e6)
        if ph_37 is not None and not (6.2 <= ph_37 <= 8.0):
            ph_37 = clamp_finite(ph_37, 6.2, 8.0, ph)
        if ce_ketamine_hr is not None and not (0.0 <= ce_ketamine_hr <= 1e6):
            ce_ketamine_hr = saturate_nonneg(ce_ketamine_hr, 1e6)
        if peep_cmH2O is not None and not (0.0 <= peep_cmH2O <= 50.0):
            peep_cmH2O = None if math.isnan(peep_cmH2O) else clamp_finite(peep_cmH2O, 0.0, 50.0, 0.0)
        if remifentanil_cp is not None and not (0.0 <= remifentanil_cp <= 1e6):
            remifentanil_cp = saturate_nonneg(remifentanil_cp, 1e6)
        if ecmo_venous_drain_l_min is not None and not (0.0 <= ecmo_venous_drain_l_min <= 20.0):
            ecmo_venous_drain_l_min = saturate_nonneg(ecmo_venous_drain_l_min, 20.0)
        if vasoconstriction_threshold_c is not None and not (15.0 <= vasoconstriction_threshold_c <= 45.0):
            vasoconstriction_threshold_c = (
                None
                if not math.isfinite(vasoconstriction_threshold_c)
                else clamp_finite(vasoconstriction_threshold_c, 15.0, 45.0, self._base_vc_threshold)
            )
        myo_temp = (
            clamp_finite(float(myocardial_temp_c), 15.0, 45.0, temp_c)
            if myocardial_temp_c is not None
            else temp_c
        )
        nal_dr = float(naloxone_dr)
        viability = float(brainstem_viability)
        self._brainstem_viability = viability
        pit_seq = pit_series if (pit_series is not None and len(pit_series) > 1) else None
        if pit_seq is not None:
            count = len(pit_seq)
        else:
            count = min(3600, math.ceil(dt / 0.5)) if dt > 0.5 else 1
        sub_dt = dt / count
        cfg = self.config
        base_co = self.normal_base_co_l_min
        self.sodium_block = float(sodium_block)
        self.toxic_contractility_loss = float(toxic_contractility_loss)
        self._ecmo_arterial_flow_l_min = float(ecmo_arterial_flow_l_min)
        self._ecmo_venous_drain_l_min = (
            self._ecmo_arterial_flow_l_min
            if ecmo_venous_drain_l_min is None
            else float(ecmo_venous_drain_l_min)
        )
        self._ecmo_lv_vent_l_min = float(lv_vent_l_min)
        self._aortic_cross_clamp = bool(aortic_cross_clamp)
        self._cardioplegia_arrest = bool(cardioplegia_arrest)
        self._cpb_open_drainage = bool(cpb_open_drainage)
        self._cpb_reservoir_ml = float(cpb_reservoir_ml) if self._cpb_open_drainage else 0.0
        self._protamine_svr_factor = float(protamine_svr_factor)
        self._protamine_venous_pool_frac = float(protamine_venous_pool_frac)
        self._protamine_pvr_factor = float(protamine_pvr_factor)
        m_hist = float(morphine_histamine)
        # Rapid-bolus morphine mast-cell histamine release lowers SVR up to ~45% with mild venodilation (Rosow 1982; Philbin 1981).
        self._morphine_svr_factor = 1.0 - 0.45 * m_hist
        self._morphine_venous_pool_frac = 0.04 * m_hist
        alb_sys = float(ce_albuterol_sys)
        self._co2_pvr_factor = self._compute_co2_pvr_factor(paco2)
        # N2O raises PVR modestly in normal lungs and more strongly in pulmonary hypertension/COPD/HF (Schulte-Sasse 1982).
        if mac_n2o > 0.0:
            ph_suscept = (
                1.0
                + 1.5 * self.patient.copd_severity
                + (0.8 if self.patient.heart_failure != "none" else 0.0)
                + (1.5 if self._pulmonary_hypertension else 0.0)
            )
            self._n2o_pvr_factor = 1.0 + 0.20 * clamp(mac_n2o, 0.0, 1.2) * ph_suscept
        else:
            self._n2o_pvr_factor = 1.0
        self._embolic_pvr_factor = float(embolic_pvr_factor)
        self._olv_pvr_factor = float(olv_pvr_factor)
        self._tamponade_p_peri = float(tamponade_p_peri_mmhg)
        self._tamponade_diastolic_keep = float(tamponade_diastolic_keep)
        self._tamponade_symp_tone = float(tamponade_symp_tone)
        self._pneumo_svr_factor = float(pneumo_svr_factor)
        self._pneumo_pvr_factor = float(pneumo_pvr_factor)
        self._pneumo_rvr_factor = float(pneumo_rvr_factor)
        self._pneumo_mcfp_add = float(pneumo_mcfp_add)
        self._pneumo_icp_add = float(pneumo_icp_add)
        self._pneumo_renal_factor = float(pneumo_renal_factor)
        self._pneumo_vagal_hr_delta = float(pneumo_vagal_hr_delta)
        if self._chronic_acei_arb and extra_vasoplegia_svr_factor < 1.0:
            # Tuman 1995 / Mekontso-Dessap 2001 / Morales 2003: chronic ACEi/ARB amplifies post-CPB vasoplegia.
            self._extra_vasoplegia_svr_factor = max(
                0.42, 1.0 - (1.0 - float(extra_vasoplegia_svr_factor)) * 1.45,
            )
        else:
            self._extra_vasoplegia_svr_factor = float(extra_vasoplegia_svr_factor)
        self._mb_svr_factor = float(methylene_blue_svr_factor)
        lipid_svr_raw = float(lipid_svr_factor)
        ntg_sgc_keep = float(ntg_sgc_keep)
        self._last_ce_vaso = float(ce_vaso)
        self._last_ce_dex_cv = float(ce_dex_cv)
        # Neuraxial sympathectomy withdraws preganglionic thoracolumbar outflow,
        # which requires intact brainstem vasomotor and cardioaccelerator drive,
        # while spinal transmission-block fractions remain physical axonal barriers.
        self._neuraxial_svr_factor = 1.0 - (1.0 - float(neuraxial_svr_factor)) * viability
        self._neuraxial_venous_pool_frac = float(neuraxial_venous_pool_frac) * viability
        self._neuraxial_symp_vasc_block = float(neuraxial_symp_vasc_block)
        self._neuraxial_cardioaccel_block = float(neuraxial_cardioaccel_block)
        self._neuraxial_vasomotor_frac = float(neuraxial_vasomotor_frac) * viability
        shiver = float(shivering)
        self._shiver_level = shiver
        dt_min = sub_dt / 60.0
        sepsis_sev = clamp01(self._sepsis_severity)
        anaph_sev = clamp01(self._anaphylaxis_severity)
        cp_prop_pos = max(0.0, cp_prop)
        cp_remi_pos = max(0.0, cp_remi)
        ce_slow_opioid_pos = max(0.0, ce_slow_opioid)
        remifentanil = max(0.0, cp_remi if remifentanil_cp is None else remifentanil_cp)
        adjunct_midaz = hill_function(ce_midazolam, 100.0, 1.2) if ce_midazolam > 0.0 else 0.0
        midaz_cv_occ = (
            hill_function(ce_midazolam, cfg.midazolam_cv_c50, cfg.midazolam_cv_gamma)
            if ce_midazolam > 0.0
            else 0.0
        )
        midaz_symp = midaz_cv_occ * viability
        remim_cv_occ = (
            hill_function(ce_remimazolam, cfg.remimazolam_cv_c50, cfg.remimazolam_cv_gamma)
            if ce_remimazolam > 0.0
            else 0.0
        )
        remim_symp = remim_cv_occ * viability
        ce_etom_pos = max(0.0, ce_etomidate)
        adjunct_etom = hill_function(ce_etom_pos, 0.35, 1.5) if ce_etom_pos > 0.0 else 0.0
        etom_fast_occ = (
            hill_function(ce_etom_pos, cfg.etomidate_cv_c50, cfg.etomidate_cv_gamma)
            if ce_etom_pos > 0.0
            else 0.0
        )
        # Etomidate preserves both cardiac and sympathetic baroreflex slopes (Ebert 1992).
        # Remimazolam strongly suppresses cardiovagal baroreflex (Gain-HF -90%, Itaya 2026).
        adjunct_depth = clamp01(
            cfg.midazolam_baro_brady_depth * midaz_symp
            + cfg.remimazolam_baro_brady_depth * remim_symp
        )
        dex_symp = (
            hill_function(ce_dex_cv, cfg.dex_symp_c50, 1.0) * viability
            if ce_dex_cv > 0.0
            else 0.0
        )
        dex_vasc = (
            hill_function(ce_dex_vasc, cfg.dex_vasc_c50, cfg.dex_vasc_gamma)
            if ce_dex_vasc > 0.0
            else 0.0
        )
        dex_hr_occ = (
            hill_function(ce_dex_hr, cfg.dex_vagal_c50, 1.0)
            if ce_dex_hr > 0.0
            else 0.0
        )
        self._dex_symp = dex_symp

        ph_eff = ph if ph_37 is None else ph_37
        self._set_acid_base_factors(ph_eff)
        self._hypothermia_hr_factor, self._hypothermia_sv_factor = self._hypothermia_factors(myo_temp)
        ce_ephedrine_raw = max(0.0, ce_ephedrine)
        ce_nore_raw = max(0.0, ce_nore)
        # Acidemia and anaphylaxis blunt epinephrine efficacy via catechol_gain
        # without dividing concentration into steep alpha vs beta-2 inversion.
        eff_ce_epi = ce_epi
        # Antagonist dose ratios; esmolol is beta-1 selective with partial beta-2 spillover at high boluses.
        has_antagonist = not (
            ce_esmolol <= 0.0
            and ce_labetalol <= 0.0
            and ce_glyco <= 0.0
            and ce_atropine <= 0.0
            and ce_amiodarone <= 0.0
            and ce_amiodarone_hr <= 0.0
            and ce_neostigmine <= 0.0
        )
        blockade_prop_cv = self.ce_prop_cv
        blockade_sevo = self.ce_sevo
        if not has_antagonist:
            blockade = self._default_blockade
        else:
            blockade = _drug_compute_receptor_blockade(
                cfg,
                ce_esmolol,
                ce_labetalol,
                ce_glyco,
                ce_atropine,
                ce_amiodarone,
                ce_amiodarone_hr,
                blockade_prop_cv,
                self._age_chronotropy,
                self._age_antimuscarinic,
                ce_neostigmine=ce_neostigmine,
                brainstem_viability=viability,
                ce_sevo=blockade_sevo,
                chronic_beta_blocker=self._chronic_beta_blocker,
                chronic_acei_arb=self._chronic_acei_arb,
            )
        beta1_dr, beta2_dr, alpha_dr = blockade.beta1_dr, blockade.beta2_dr, blockade.alpha_dr
        # Licker 1996: post-CPB vasoplegia amplifies ACEi/ARB alpha-1 right-shift (~2.4x -> ~3.0x).
        cpb_acei_boost = (
            1.0 + 0.25 * clamp01((1.0 - self._extra_vasoplegia_svr_factor) / 0.35)
            if (self._chronic_acei_arb and self._extra_vasoplegia_svr_factor < 0.98)
            else 1.0
        )
        if cpb_acei_boost != 1.0:
            alpha_dr *= cpb_acei_boost
        # Beta-2 cAMP signaling from therapeutic epinephrine stabilizes mast cells and
        # endothelial junctions during anaphylaxis (Fisher 1986; Harper 2018); non-selective
        # beta blockade antagonizes this dampening. Nassiri 2015: chronic ACEi/ARB and/or
        # beta-blockers synergistically amplify anaphylaxis severity (Grade IV aOR 2.2-2.4).
        epi_mast_damp = (
            hill_function(eff_ce_epi / beta2_dr, 2.2, 1.5)
            if (anaph_sev > 0.0 and eff_ce_epi > 0.0)
            else 0.0
        )
        anaph_vaso_sev = clamp01(anaph_sev * (1.0 - 0.22 * epi_mast_damp))
        self._anaph_vaso_sev = anaph_vaso_sev
        agonist_shift = 1.0 + cfg.anaphylaxis_agonist_shift * anaph_vaso_sev * self._anaph_cofactor
        eff_ce_dobu = ce_dobu * self.acidosis_factor / agonist_shift
        eff_ce_ephedrine = ce_ephedrine_raw * self.acidosis_factor
        self._beta_occupancy = beta_occ = blockade.beta_occ
        acute_beta_occ = (
            max(0.0, beta_occ - self._chronic_beta_occ) / max(1e-6, 1.0 - self._chronic_beta_occ)
            if self._chronic_beta_blocker
            else beta_occ
        )
        self._acute_beta_occupancy = acute_beta_occ
        alpha_occ = blockade.alpha_occ
        self._vagal_block = vagal = blockade.vagal
        vagal_hr = blockade.vagal_hr
        amiodarone = blockade.amiodarone
        self._amiodarone_hr_effect = amiodarone_hr = blockade.amiodarone_hr
        beta_response = blockade.beta_response
        cardioaccel_keep = 1.0 - 0.85 * self._neuraxial_cardioaccel_block
        sympathetic_hr_response = blockade.sympathetic_hr_response * cardioaccel_keep
        sympathetic_sv_response = beta_response * cardioaccel_keep
        alpha_response = blockade.alpha_response
        step_dist_hr = dist_hr * sympathetic_hr_response
        step_dist_sv = dist_sv * sympathetic_sv_response
        # Distributive vasoplegia blunts stimulation-driven vasoconstriction
        # (vasopressin depletion in sepsis; partial alpha resistance in anaphylaxis
        # and post-CPB vasoplegia per Argenziano 1998, Leyh 2003, Hajjar 2017).
        anaph_pressor_keep = 1.0 - clamp01(cfg.anaphylaxis_pressor_resistance * anaph_vaso_sev)
        cpb_vaso_sev = clamp01((1.0 - self._extra_vasoplegia_svr_factor) / 0.42)
        cpb_pressor_keep = 1.0 - clamp01(0.65 * cpb_vaso_sev)
        self._reflex_alpha_tone = alpha_response * (1.0 - self._neuraxial_symp_vasc_block)
        self._venous_tone = self._reflex_alpha_tone * viability
        stim_svr_scale = (
            self._reflex_alpha_tone
            * (1.0 - sepsis_sev)
            * anaph_pressor_keep
            * cpb_pressor_keep
        )
        step_dist_svr = 0.0 if dist_svr == 0.0 else dist_svr * stim_svr_scale
        step_crisis_hr = crisis_hr * sympathetic_hr_response
        step_crisis_svr = 0.0 if crisis_svr == 0.0 else crisis_svr * stim_svr_scale
        pressor_gain = (
            (1.0 - clamp01(cfg.sepsis_pressor_resistance * sepsis_sev))
            * anaph_pressor_keep
            * cpb_pressor_keep
        )
        self._pneumo_humoral_gain = 0.35 + 0.65 * pressor_gain
        nore_scale = self.acidosis_factor / agonist_shift
        acidosis_efficacy = 1.0 - 0.50 * (1.0 - self.acidosis_factor)
        catechol_gain = pressor_gain * acidosis_efficacy
        self._lipid_svr_factor = 1.0 + (lipid_svr_raw - 1.0) * catechol_gain
        if alb_sys > 0.0:
            alb_b2 = hill_function(alb_sys / beta2_dr, 18.0, 2.0)
            albuterol_hr_raw = 22.0 * alb_b2 * self._age_chronotropy * self._hf_beta_hr
            albuterol_svr_factor = 1.0 - 0.14 * alb_b2 * catechol_gain
        else:
            albuterol_hr_raw = 0.0
            albuterol_svr_factor = 1.0
        ce_amio_vasc = max(0.0, ce_amiodarone_vasc)
        ce_ket_hr = ce_ketamine if ce_ketamine_hr is None else ce_ketamine_hr
        pit_preload_const = 0.0 if pit_seq is not None else self._pit_preload_factor(pit)
        d_co2 = max(0.0, paco2 - self._paco2_set)
        co2_symp_drive = (
            hill_function(d_co2, cfg.paco2_symp_c50, cfg.paco2_symp_gamma)
            if d_co2 > 0.0
            else 0.0
        )
        co2_vaso_drive = (
            hill_function(d_co2, cfg.paco2_vaso_c50, cfg.paco2_vaso_gamma)
            if d_co2 > 0.0
            else 0.0
        )
        d_o2 = max(0.0, 78.0 - pao2)
        o2_symp_drive = hill_function(d_o2, 26.0, 2.2) if d_o2 > 0.0 else 0.0
        # Direct hypercapnic arteriolar dilation, mildly blunted by endothelial
        # dysfunction and neurohumoral vasoconstriction in HFrEF.
        co2_direct_vaso = (
            cfg.k_tpr_co2 * (0.55 + 0.45 * self._hf_beta_sv) * co2_vaso_drive
            if co2_vaso_drive > 0.0
            else 0.0
        )
        o2_direct_vaso = cfg.k_tpr_o2_vaso * o2_symp_drive if o2_symp_drive > 0.0 else 0.0
        co2_beta2_drive = (
            hill_function(d_co2, cfg.paco2_beta2_c50, cfg.paco2_beta2_gamma)
            if d_co2 > 0.0
            else 0.0
        )
        co2_beta2_scale = cfg.k_tpr_co2_beta2 * co2_beta2_drive * (1.0 / beta2_dr) * viability if co2_beta2_drive > 0.0 else 0.0
        hypo_tachy_depth = clamp01((32.0 - temp_c) / 6.0)
        hypoxia_target = clamp01(
            (cfg.hypoxia_sao2_onset - sao2) / (cfg.hypoxia_sao2_onset - cfg.hypoxia_sao2_full)
        )
        sepsis_leak_rate_per_s = cfg.sepsis_leak_fraction_per_hr * sepsis_sev / 3600.0
        anaph_leak_rate_per_s = (
            (cfg.anaphylaxis_leak_fraction_per_min * anaph_sev * self._anaph_cofactor / 60.0)
            * (1.0 - 0.28 * epi_mast_damp)
        )
        # Severe acidemia modestly attenuates vasopressin response (Bauer 2022) while
        # preserving markedly greater V1 potency than catecholamines below pH 7.1.
        vaso_acid_keep = 1.0 - 0.12 * clamp01((7.35 - ph_eff) / 0.50)
        if ce_vaso > 0.0:
            vaso_hill = hill_function(ce_vaso, cfg.vaso_c50, cfg.vaso_gamma)
            # Vasopressin bradycardia requires intact central vagal/baroreflex tone
            # (Ebert 1986; absent in brain-dead donors in Pennefather 1995).
            vaso_delta_hr = cfg.vaso_emax_hr * vaso_hill * viability * (1.0 - vagal)
            vaso_svr_factor = 1.0 + (max(0.5, 1.0 + cfg.vaso_emax_svr * vaso_hill) - 1.0) * vaso_acid_keep
        else:
            vaso_hill = 0.0
            vaso_delta_hr, vaso_svr_factor = 0.0, 1.0
        if eff_ce_dobu > 0.0:
            dobu_beta1_hill = hill_function(eff_ce_dobu / beta1_dr, cfg.dobu_c50, cfg.dobu_gamma)
            dobu_sv_factor = 1.0 + cfg.dobu_emax_sv * self._hf_beta_sv * dobu_beta1_hill
            dobu_delta_hr = (
                cfg.dobu_emax_hr
                * self._hf_beta_hr
                * self._age_chronotropy
                * hill_function(eff_ce_dobu / beta1_dr, cfg.dobu_c50_hr, cfg.dobu_gamma_hr)
            )
            dobu_beta2_hill = hill_function(eff_ce_dobu / beta2_dr, cfg.dobu_c50, cfg.dobu_gamma)
            dobu_svr_factor = max(0.2, 1.0 + cfg.dobu_emax_svr * dobu_beta2_hill)
            # Jardin 1985b (human massive PE): dobutamine lowers PVRI ~25%; modeled as beta-2 PVR scaling.
            self._dobu_pvr_factor = max(0.72, 1.0 - 0.28 * dobu_beta2_hill)
        else:
            dobu_delta_hr, dobu_sv_factor, dobu_svr_factor = 0.0, 1.0, 1.0
            self._dobu_pvr_factor = 1.0
        if ce_mil > 0.0:
            mil_hill = hill_function(ce_mil, cfg.mil_c50, cfg.mil_gamma)
            mil_delta_hr = cfg.mil_emax_hr * mil_hill
            mil_sv_factor = 1.0 + cfg.mil_emax_sv * mil_hill
            mil_svr_factor = max(0.5, 1.0 + cfg.mil_emax_svr * mil_hill)
            self._mil_pvr_factor = max(0.5, 1.0 + cfg.mil_emax_pvr * mil_hill)
            mil_hpv_inhib = 0.50 * mil_hill
        else:
            mil_delta_hr, mil_sv_factor, mil_svr_factor = 0.0, 1.0, 1.0
            self._mil_pvr_factor = 1.0
            mil_hpv_inhib = 0.0
        # Nicardipine and clevidipine share vascular L-type Ca2+ channels, so co-infusion
        # saturates on a shared DHP ceiling while preserving exact single-drug responses.
        if ce_nicardipine > 0.0:
            nic_hill = hill_function(ce_nicardipine, cfg.nicardipine_c50, cfg.nicardipine_gamma)
            nic_svr_drop = -cfg.nicardipine_emax_svr * nic_hill
            nic_sv_factor = max(
                0.75,
                1.0 + cfg.nicardipine_emax_sv * hill_function(
                    ce_nicardipine, cfg.nicardipine_sv_c50, cfg.nicardipine_sv_gamma,
                ),
            )
            self._nicardipine_pvr_drop = min(0.35, -cfg.nicardipine_emax_pvr * nic_hill)
            nic_hpv_inhib = cfg.nicardipine_hpv_max_inhib * nic_hill
        else:
            nic_hill = 0.0
            nic_svr_drop = 0.0
            nic_sv_factor = 1.0
            self._nicardipine_pvr_drop = 0.0
            nic_hpv_inhib = 0.0
        if ce_clevidipine > 0.0:
            clev_hill = hill_function(ce_clevidipine, cfg.clevidipine_c50, cfg.clevidipine_gamma)
            clev_svr_drop = -cfg.clevidipine_emax_svr * clev_hill
            self._clevidipine_pvr_drop = min(0.35, -cfg.clevidipine_emax_pvr * clev_hill)
            clev_hpv_inhib = cfg.clevidipine_hpv_max_inhib * clev_hill
        else:
            clev_hill = 0.0
            clev_svr_drop = 0.0
            self._clevidipine_pvr_drop = 0.0
            clev_hpv_inhib = 0.0
        if nic_hill > 0.0 or clev_hill > 0.0:
            dhp_svr_drop = bounded_saturation_pool(0.60, nic_svr_drop, clev_svr_drop)
            dhp_svr_factor = max(0.35, 1.0 - dhp_svr_drop)
            dhp_hpv_inhib = bounded_saturation_pool(0.68, nic_hpv_inhib, clev_hpv_inhib)
            self._microvascular_coronary_dilation = bounded_saturation_pool(1.0, nic_hill, clev_hill)
        else:
            dhp_svr_factor = 1.0
            dhp_hpv_inhib = 0.0
            self._microvascular_coronary_dilation = 0.0
        if ce_ntg > 0.0:
            ntg_tol_drive = hill_function(ce_ntg, cfg.ntg_tol_drive_c50, cfg.ntg_tol_drive_gamma)
            ntg_ven_hill = hill_function(ce_ntg, cfg.ntg_venous_c50, cfg.ntg_venous_gamma)
            ntg_art_hill = hill_function(ce_ntg, cfg.ntg_art_c50, cfg.ntg_art_gamma)
            ntg_pvr_hill = hill_function(ce_ntg, cfg.ntg_pvr_c50, cfg.ntg_pvr_gamma)
            ntg_cor_hill = hill_function(ce_ntg, 3.5, 1.3)
            ntg_icp_hill = hill_function(ce_ntg, 4.0, 1.3)
            # COPD blunts nitroglycerin pulmonary vasodilation and PaO2 drop (Casthely 1982).
            copd_ntg_keep = 1.0 - 0.50 * self.patient.copd_severity
        else:
            ntg_tol_drive = ntg_ven_hill = ntg_art_hill = ntg_pvr_hill = ntg_cor_hill = ntg_icp_hill = 0.0
            copd_ntg_keep = 1.0
        furo_venous_eff = (
            hill_function(ce_furosemide_veno, cfg.furosemide_veno_c50, 1.5)
            if ce_furosemide_veno > 0.0
            else 0.0
        )
        if ce_adenosine > 0.0:
            # During CPB aortic cross-clamp or venous drainage diversion, IV adenosine
            # reaches systemic arteries via the pump while bypassing the isolated heart/lungs.
            if self._aortic_cross_clamp:
                adeno_cardiac_delivery = 0.0
            elif self._ecmo_venous_drain_l_min > 0.0:
                q_pulm_now = max(0.0, self._last_pulmonary_flow)
                adeno_cardiac_delivery = clamp01(q_pulm_now / max(0.5, q_pulm_now + self._ecmo_venous_drain_l_min))
            else:
                adeno_cardiac_delivery = 1.0
            eff_ce_adeno_cardiac = ce_adenosine * adeno_cardiac_delivery
            adeno_av_raw = (
                hill_function(eff_ce_adeno_cardiac, cfg.adenosine_av_c50, cfg.adenosine_av_gamma)
                if eff_ce_adeno_cardiac > 0.0
                else 0.0
            )
            # Beta-blockers, amiodarone, and dexmedetomidine add modest AV-nodal conduction
            # delay alongside adenosine without shifting its A1 block threshold (propranolol
            # additive AH prolongation in Lai 1996; beta-agonist invariance in Lauer 1994).
            adeno_nodal_add = 0.08 * beta_occ + 0.07 * amiodarone_hr + 0.06 * dex_hr_occ
            self._adenosine_av_block = clamp01(
                adeno_av_raw + adeno_nodal_add * adeno_av_raw * (1.0 - adeno_av_raw) * 2.5
            )
            adeno_vasc_hill = hill_function(ce_adenosine, cfg.adenosine_vasc_c50, 1.5)
            adeno_svr_factor = max(0.65, 1.0 + cfg.adenosine_emax_svr * adeno_vasc_hill)
            adeno_pulm_hill = (
                adeno_vasc_hill
                if adeno_cardiac_delivery >= 1.0
                else (
                    hill_function(eff_ce_adeno_cardiac, cfg.adenosine_vasc_c50, 1.5)
                    if eff_ce_adeno_cardiac > 0.0
                    else 0.0
                )
            )
            self._adenosine_pvr_factor = max(0.60, 1.0 + cfg.adenosine_emax_pvr * adeno_pulm_hill)
            self._adenosine_coronary_hyperemia = adeno_pulm_hill
        else:
            self._adenosine_av_block = 0.0
            adeno_svr_factor = 1.0
            self._adenosine_pvr_factor = 1.0
            self._adenosine_coronary_hyperemia = 0.0
        if shiver > 0.0:
            shiver_hr, shiver_sv_factor, shiver_svr_factor = self._shivering_drive(
                shiver, sympathetic_hr_response, beta_response,
            )
        else:
            shiver_hr, shiver_sv_factor, shiver_svr_factor = 0.0, 1.0, 1.0
        distributive_tpr_offset = self._distributive_tpr_offset(sepsis_sev, anaph_vaso_sev)
        ph_for_ca = ph_eff
        vasopressor_support = ce_epi > 0.5 or ce_nore_raw > 5.0 or ce_vaso > 5.0
        self.sync_electrolyte_effects(ph_for_ca, invalidate_cache=False)
        computed_state = self._cached_state
        f_frank_starling = self._last_preload_sv_factor
        hr_base_for_state: float | None = None
        inv_circ_denom = self._inv_circ_denom
        has_antimuscarinic = ce_glyco > 0.0 or ce_atropine > 0.0
        pe_pvr_gain = 0.62 if self._pulmonary_hypertension else 0.26
        ne_pvr_gain = 0.15 if self._pulmonary_hypertension else 0.20
        alpha_pvr_cap = 0.80 if self._pulmonary_hypertension else 0.45
        rv_perf_thresh = 30.0 if self._pulmonary_hypertension else 24.0
        ket_cardiac_beta = beta_response * cardioaccel_keep
        base_vasodil_svr = albuterol_svr_factor * mil_svr_factor * dhp_svr_factor * adeno_svr_factor
        beta_sv_coef = cfg.beta_block_sv * acute_beta_occ * viability
        alpha_block_tpr_coef = cfg.alpha_block_tpr * alpha_occ * viability
        beta_hr_ref = max(cfg.beta_block_hr_ref, self.base_hr) if self._chronic_beta_blocker else cfg.beta_block_hr_ref
        as_sv_fb_scale = 0.25 if self._aortic_stenosis else 1.0
        distributive_intact = (
            (1.0 - sepsis_sev)
            * (1.0 - clamp01((anaph_vaso_sev - 0.65) / 0.35))
            * cpb_pressor_keep
        )
        vasc_reflex_intact = alpha_response * distributive_intact * (1.0 - self._neuraxial_symp_vasc_block)
        sevo_hpv_inhib = 0.60 * hill_function(mac_sevo, 1.80, 3.0) if mac_sevo > 0.0 else 0.0
        if ce_ntg <= 0.0:
            ntg_venous_eff = 0.0
            ntg_svr_factor = 1.0
            self._ntg_pvr_factor = 1.0
            ntg_hpv_inhib = 0.0
            self._ntg_epicardial_dilation = 0.0
            self._ntg_icp_add = 0.0
            self._vasodilator_hpv_inhib = dhp_hpv_inhib
            self._non_volatile_hpv_keep_factor = max(0.25, (1.0 - mil_hpv_inhib) * (1.0 - dhp_hpv_inhib))
            self._hpv_keep_factor = max(0.25, (1.0 - sevo_hpv_inhib) * (1.0 - mil_hpv_inhib) * (1.0 - dhp_hpv_inhib))
            vasodil_svr_const = (
                0.40 - 0.14 * math.tanh((0.40 - base_vasodil_svr) / 0.14)
                if base_vasodil_svr < 0.40
                else base_vasodil_svr
            )
            afterload_unload_const = clamp(
                1.0 / max(0.65, mil_svr_factor * dobu_svr_factor * dhp_svr_factor),
                1.0,
                1.35,
            )
        else:
            vasodil_svr_const = 1.0
            afterload_unload_const = 1.0
        inflam_hr_gate = 0.25 + 0.75 * viability
        sepsis_hr_base = cfg.sepsis_hr_increase * sepsis_sev
        hyperthermia_hr = self._hyperthermia_hr_add(temp_c, sepsis_sev)

        for step_idx in range(count):
            if has_antimuscarinic and step_idx > 0 and (
                self.ce_prop_cv != blockade_prop_cv or self.ce_sevo != blockade_sevo
            ):
                blockade_prop_cv = self.ce_prop_cv
                blockade_sevo = self.ce_sevo
                blockade = _drug_compute_receptor_blockade(
                    cfg,
                    ce_esmolol,
                    ce_labetalol,
                    ce_glyco,
                    ce_atropine,
                    ce_amiodarone,
                    ce_amiodarone_hr,
                    blockade_prop_cv,
                    self._age_chronotropy,
                    self._age_antimuscarinic,
                    ce_neostigmine=ce_neostigmine,
                    brainstem_viability=viability,
                    ce_sevo=blockade_sevo,
                    chronic_beta_blocker=self._chronic_beta_blocker,
                    chronic_acei_arb=self._chronic_acei_arb,
                )
                beta1_dr, beta2_dr, alpha_dr = blockade.beta1_dr, blockade.beta2_dr, blockade.alpha_dr
                if cpb_acei_boost != 1.0:
                    alpha_dr *= cpb_acei_boost
                self._beta_occupancy = beta_occ = blockade.beta_occ
                acute_beta_occ = (
                    max(0.0, beta_occ - self._chronic_beta_occ) / max(1e-6, 1.0 - self._chronic_beta_occ)
                    if self._chronic_beta_blocker
                    else beta_occ
                )
                self._acute_beta_occupancy = acute_beta_occ
                alpha_occ = blockade.alpha_occ
                self._vagal_block = vagal = blockade.vagal
                vagal_hr = blockade.vagal_hr
                amiodarone = blockade.amiodarone
                self._amiodarone_hr_effect = amiodarone_hr = blockade.amiodarone_hr
                beta_response = blockade.beta_response
                sympathetic_hr_response = blockade.sympathetic_hr_response * cardioaccel_keep
                sympathetic_sv_response = beta_response * cardioaccel_keep
                alpha_response = blockade.alpha_response
                step_dist_hr = dist_hr * sympathetic_hr_response
                step_dist_sv = dist_sv * sympathetic_sv_response
                self._reflex_alpha_tone = alpha_response * (1.0 - self._neuraxial_symp_vasc_block)
                self._venous_tone = self._reflex_alpha_tone * viability
                stim_svr_scale = (
                    self._reflex_alpha_tone
                    * (1.0 - sepsis_sev)
                    * anaph_pressor_keep
                    * cpb_pressor_keep
                )
                step_dist_svr = 0.0 if dist_svr == 0.0 else dist_svr * stim_svr_scale
                step_crisis_hr = crisis_hr * sympathetic_hr_response
                step_crisis_svr = 0.0 if crisis_svr == 0.0 else crisis_svr * stim_svr_scale
                if ce_vaso > 0.0:
                    vaso_delta_hr = cfg.vaso_emax_hr * vaso_hill * viability * (1.0 - vagal)
                if shiver > 0.0:
                    shiver_hr, shiver_sv_factor, shiver_svr_factor = self._shivering_drive(
                        shiver, sympathetic_hr_response, beta_response,
                    )
            if pit_seq is not None:
                raw_step_pit = pit_seq[step_idx]
                step_pit = (
                    float(raw_step_pit)
                    if -50.0 <= raw_step_pit <= 100.0
                    else clamp_finite(float(raw_step_pit), -50.0, 100.0, pit)
                )
                self.f_preload_pit = self._pit_preload_factor(step_pit)
            else:
                step_pit = pit
                self.f_preload_pit = pit_preload_const
            co_prev = (
                self._prev_co
                if self._prev_co is not None
                else self._compute_co_only(sepsis_sev, anaph_vaso_sev, distributive_tpr_offset)
            )
            circ_x = co_prev * inv_circ_denom
            circulation = (1.0 if circ_x >= 1.0 else circ_x) if circ_x > 0.0 else 0.0
            self._cached_state = None
            delivery_time = dt_min * circulation
            eff_sub_dt = sub_dt * circulation
            if (self._pending_hyperosmolar_load > 0.0 or self._hyperosmolar_load > 0.0) and circulation > 0.0 and sub_dt > 0.0:
                # Exact 2-stage Bateman update (k1 = 1/40 s^-1 -> k2 = 1/20 s^-1) for dt-invariance.
                e1 = math.exp(-eff_sub_dt / 40.0)
                e2 = e1 * e1
                p0 = self._pending_hyperosmolar_load
                self._hyperosmolar_load = self._hyperosmolar_load * e2 + p0 * (e1 - e2)
                self._pending_hyperosmolar_load = p0 * e1
                if self._pending_hyperosmolar_load < 1e-9:
                    self._pending_hyperosmolar_load = 0.0
            if self._hyperosmolar_load > 0.0:
                if self._hyperosmolar_load < 1e-9 and self._pending_hyperosmolar_load <= 0.0:
                    self._hyperosmolar_load = 0.0
                self._hyperosmolar_svr_factor = 1.0 - 0.25 * clamp01(self._hyperosmolar_load / 0.020) * circulation
            else:
                self._hyperosmolar_svr_factor = 1.0

            # Hemodynamic effect sites: propofol's arterial, cardiac, and de Wit venous
            # effects follow age-dependent SBP equilibration (Kazama 1999; Jeleazcov 2015),
            # while sympathetic venous pooling and reflex depression follow plasma propofol.
            if delivery_time != self._delivery_alpha_dt:
                self._delivery_alpha_dt = delivery_time
                self._delivery_alphas = (
                    -math.expm1(-self._ke0_prop_cv * delivery_time),
                    -math.expm1(-self._ke0_prop_auton * delivery_time),
                    -math.expm1(-self._ke0_prop_baro * delivery_time),
                    -math.expm1(-self._ke0_opioid_cv * delivery_time),
                    -math.expm1(-cfg.ke0_sevo * delivery_time),
                    -math.expm1(-self._ke0_etom_cv * delivery_time),
                    -math.expm1(-self._prop_symp_k * delivery_time),
                    math.exp(-cfg.k_drift * delivery_time),
                )
            (
                a_prop_cv,
                a_prop_auton,
                a_prop_baro,
                a_opioid_cv,
                a_sevo,
                a_etom_cv,
                a_prop_symp,
                tde_decay,
            ) = self._delivery_alphas
            if cp_prop_pos != self.ce_prop_cv:
                self.ce_prop_cv += (cp_prop_pos - self.ce_prop_cv) * a_prop_cv
            if cp_prop_pos != self._ce_prop_auton:
                self._ce_prop_auton += (cp_prop_pos - self._ce_prop_auton) * a_prop_auton
            if cp_prop_pos != self._ce_prop_baro:
                self._ce_prop_baro += (cp_prop_pos - self._ce_prop_baro) * a_prop_baro
            if cp_remi_pos != self._ce_remi_cv or remifentanil != self.ce_remi_vagal:
                if nal_dr > 1.0:
                    k_rec = min(6.0, self._ke0_opioid_cv * nal_dr)
                    k_cv = k_rec if cp_remi_pos < self._ce_remi_cv else self._ke0_opioid_cv
                    k_vag = k_rec if remifentanil < self.ce_remi_vagal else self._ke0_opioid_cv
                    self._ce_remi_cv += (cp_remi_pos - self._ce_remi_cv) * -math.expm1(-k_cv * delivery_time)
                    self.ce_remi_vagal += (remifentanil - self.ce_remi_vagal) * -math.expm1(-k_vag * delivery_time)
                else:
                    self._ce_remi_cv += (cp_remi_pos - self._ce_remi_cv) * a_opioid_cv
                    self.ce_remi_vagal += (remifentanil - self.ce_remi_vagal) * a_opioid_cv
            self.ce_opioid_cv = self._ce_remi_cv + ce_slow_opioid_pos
            self._ce_opioid_vagal = self.ce_remi_vagal + cfg.slow_opioid_vagal_share * ce_slow_opioid_pos
            if mac_sevo != self.ce_sevo:
                self.ce_sevo += (mac_sevo - self.ce_sevo) * a_sevo
            if ce_etom_pos != self.ce_etom_cv:
                self.ce_etom_cv += (ce_etom_pos - self.ce_etom_cv) * a_etom_cv
            ce_prop = self.ce_prop_cv * self._prop_cv_potency
            ce_prop_auton = self._ce_prop_auton * self._prop_cv_potency
            anesthetic_depth = clamp01(self.ce_sevo + self._ce_prop_baro * self._prop_cv_potency / 4.0 + adjunct_depth)
            prop_venous_target = clamp01(cp_prop_pos / cfg.propofol_sympathetic_cp)
            if prop_venous_target != self._prop_symp_venous_depth:
                self._prop_symp_venous_depth += (
                    prop_venous_target - self._prop_symp_venous_depth
                ) * a_prop_symp
            high_opioid_midaz = (
                hill_function(self.ce_opioid_cv, cfg.midazolam_high_opioid_c50, 2.0)
                if midaz_cv_occ > 0.0 and self.ce_opioid_cv > 0.0
                else 0.0
            )
            opioid_remim = (
                hill_function(self.ce_opioid_cv, cfg.remimazolam_opioid_c50, 2.0)
                if remim_cv_occ > 0.0 and self.ce_opioid_cv > 0.0
                else 0.0
            )
            etom_cv_occ = (
                hill_function(self.ce_etom_cv, cfg.etomidate_cv_c50, cfg.etomidate_cv_gamma)
                if self.ce_etom_cv > 0.0
                else 0.0
            )
            opioid_etom = (
                hill_function(self.ce_opioid_cv, cfg.etomidate_opioid_c50, 2.0)
                if (etom_fast_occ > 0.0 or etom_cv_occ > 0.0) and self.ce_opioid_cv > 0.0
                else 0.0
            )
            # Canonical O(N) central sympatholysis pools:
            # 1) primary_arterial_symp: primary GA + neuraxial vasomotor withdrawal.
            # 2) central_cardiac_symp: primary GA + cardioaccelerator block + beta occupancy.
            # Single-agent and two-drug responses stay exact via per-agent contribution
            # pooling rather than pairwise cross-terms.
            primary_symp_core = self.ce_sevo + max(ce_prop / 2.8, 0.75 * self._prop_symp_venous_depth)
            primary_arterial_symp = clamp01(primary_symp_core + self._neuraxial_symp_vasc_block)
            central_cardiac_symp = clamp01(
                primary_symp_core + self._neuraxial_cardioaccel_block + 0.85 * beta_occ
            )
            sevo_midaz_keep = 1.0 - 0.75 * (clamp01(self.ce_sevo) ** 1.5) if self.ce_sevo > 0.0 else 1.0
            midaz_ven_depth = (
                clamp01(cfg.midazolam_venous_scale * cfg.midazolam_venous_gain * midaz_cv_occ * sevo_midaz_keep)
                if midaz_cv_occ > 0.0
                else 0.0
            )
            remim_ven_depth = (
                clamp01(
                    (cfg.remimazolam_venous_gain + cfg.remimazolam_opioid_venous * opioid_remim)
                    * remim_cv_occ
                    * sevo_midaz_keep
                )
                if remim_cv_occ > 0.0
                else 0.0
            )
            bdz_ven_depth = clamp01(_drug_combine_positive_gains((midaz_ven_depth, remim_ven_depth), 2.2))
            sevo_etom_keep = 1.0 - clamp01(self.ce_sevo) ** 2 if self.ce_sevo > 0.0 else 1.0
            etom_ven_depth = (
                cfg.etomidate_opioid_venous * self._etom_age_gain * etom_cv_occ * opioid_etom * sevo_etom_keep
                if etom_cv_occ > 0.0 and opioid_etom > 0.0
                else 0.0
            )
            prop_etom_ven = _drug_combine_positive_gains(
                (self._prop_symp_venous_depth, etom_ven_depth), cfg.etomidate_anesthetic_overlap_p,
            )
            symp_ven = clamp01(
                _drug_combine_positive_gains((prop_etom_ven, bdz_ven_depth), cfg.midazolam_venous_overlap_p)
            )
            if dex_symp > 0.0:
                dex_ven_depth = cfg.dex_symp_venous_gain * dex_symp * (1.0 - 0.85 * primary_arterial_symp)
                symp_ven = clamp01(_drug_combine_positive_gains((symp_ven, dex_ven_depth), 3.5))
            self._sympathetic_venous_depth = symp_ven
            # High-opioid midazolam hemodynamic collapse (Heikkilä 1984) reflects acute
            # central sympatholysis when opioid anesthesia leaves sympathetic tone intact;
            # established propofol, sevoflurane, remimazolam, or dexmedetomidine already
            # withdraws that tone on the shared central arterial pool.
            bdz_op_overlap_pool = (
                primary_arterial_symp + 0.70 * (midaz_symp + remim_symp) + 0.85 * dex_symp
                if (midaz_cv_occ > 0.0 or remim_cv_occ > 0.0)
                else 0.0
            )
            midaz_op_overlap = (
                clamp01(bdz_op_overlap_pool - 0.70 * midaz_symp)
                if midaz_cv_occ > 0.0
                else 0.0
            )
            midaz_high_opioid_keep = 1.0 - 0.75 * midaz_op_overlap
            self._midaz_high_opioid_pooling = (
                cfg.midazolam_venous_scale
                * cfg.midazolam_high_opioid_pooling
                * midaz_cv_occ
                * high_opioid_midaz
                * midaz_high_opioid_keep
                if midaz_cv_occ > 0.0 and high_opioid_midaz > 0.0
                else 0.0
            )

            electrically_silent_now = self._electrically_silent
            if sub_dt > 0.0:
                toxic_cause = self._silent_block_latched and not self.coronary.electrically_silent
                if electrically_silent_now and not self._cardioplegia_arrest:
                    if self._rhythm_type is RhythmType.ASYSTOLE:
                        self._silent_arrest_s = 0.0
                        if toxic_cause:
                            self._toxic_asystole = True
                    else:
                        self._silent_arrest_s += sub_dt
                        if self._silent_arrest_s + 1e-9 >= ARREST_CONFIRM_S:
                            self.rhythm_type = RhythmType.ASYSTOLE
                            self._toxic_asystole = toxic_cause
                else:
                    self._silent_arrest_s = 0.0

                if self._rhythm_type is RhythmType.ASYSTOLE:
                    coronary = self.coronary
                    # Primary asystole requires reversible causes addressed plus CPR or
                    # active mechanical aortic-root coronary perfusion (VA ECMO or unclamped CPB).
                    # Reversible conduction-block asystole (LAST + lipid, extrapolated from rat
                    # bupivacaine resuscitation in Hiller 2009, or hyperkalemia/hypermagnesemia + CaCl2)
                    # can restart once block clears.
                    # CAD + anemia with adequate reserve (Eres >= 0.40) can restart at SD >= 0.75.
                    coronary_ok = (
                        (coronary.supply_demand_ratio >= 1.0 and coronary.energy_reserve > 0.0)
                        or (coronary.supply_demand_ratio >= 0.75 and coronary.energy_reserve >= 0.40)
                    )
                    support_ok = vasopressor_support or (self._toxic_asystole and coronary.energy_reserve >= 0.30)
                    pacing_perfusion = (
                        self._pacing_captured
                        and self._pacing_rate_bpm > 0.0
                        and co_prev > ARREST_CO_L_MIN
                        and not self._aortic_cross_clamp
                        and not self._cardioplegia_arrest
                    )
                    has_perfusion_support = (
                        self._compressions
                        or pacing_perfusion
                        or (
                            self._ecmo_arterial_flow_l_min > ARREST_CO_L_MIN
                            and self._prev_map >= 25.0
                            and not self._aortic_cross_clamp
                            and not self._cardioplegia_arrest
                        )
                    )
                    can_restart = (
                        has_perfusion_support
                        and not self.post_shock_asystole
                        and coronary_ok
                        and not coronary.electrically_silent
                        and not coronary.irreversible
                        and self.sodium_block < 0.70
                        and self.hyperkalemia_block < 0.70
                        and self.magnesium_block < 0.70
                        and myo_temp >= 29.5
                        and self.myocardial_hypoxia < 0.50
                        and ph_eff >= 7.0
                        and support_ok
                    )
                    if not has_perfusion_support or self.post_shock_asystole:
                        self._asystole_recovery_s = 0.0
                    elif can_restart:
                        self._asystole_recovery_s += sub_dt
                    else:
                        self._asystole_recovery_s = max(0.0, self._asystole_recovery_s - 0.5 * sub_dt)
                    if self._asystole_recovery_s + 1e-9 >= cfg.asystole_recovery_time_s:
                        self.rhythm_type = RhythmType.SINUS

            # Resting sympathetic tone withdraws alongside actual cardiovascular
            # anesthetic depression (not raw propofol bolus Cp or etomidate).
            cv_symp_depth = clamp01(
                self.ce_sevo
                + max(ce_prop / 4.0, self._prop_symp_venous_depth)
                + midaz_symp
                + 0.70 * remim_symp
                + (0.55 * dex_symp if dex_symp > 0.0 else 0.0)
            )
            resting_tone = clamp01(1.0 - cfg.sympathetic_anesthetic_depression * cv_symp_depth)
            map_prev = self._prev_map
            cpb_drain_frac_now = (
                clamp01(self._ecmo_venous_drain_l_min / 0.50) if self._cpb_open_drainage else 0.0
            )
            pulm_flow_prev = (
                0.0
                if (self._aortic_cross_clamp or cpb_drain_frac_now >= 1.0)
                else (
                    (1.0 - cpb_drain_frac_now)
                    * (
                        max(self._last_intrinsic_co, self._last_rv_co, self._last_pulmonary_flow)
                        + 0.05 * self._ecmo_arterial_flow_l_min
                    )
                    if self._ecmo_arterial_flow_l_min > 0.0
                    else None
                )
            )
            _volume_step_intravascular(
                self,
                sub_dt,
                dt_min,
                map_prev,
                co_prev,
                circulation,
                sepsis_sev,
                anaph_sev,
                sepsis_leak_rate_per_s,
                base_co,
                anaph_leak_rate_per_s=anaph_leak_rate_per_s,
                pulmonary_flow_prev=pulm_flow_prev,
                osmotic_diuresis_ml_min=osmotic_diuresis_ml_min,
                furosemide_er_mcg_min=furosemide_er_mcg_min,
                furo_venous_eff=furo_venous_eff,
                toxic_lung_water_ml_min=toxic_lung_water_ml_min,
                cv_symp_depth=cv_symp_depth,
            )

            vol_deficit = self._volume_deficit_fraction
            eff_etom_tpr = 0.0
            eff_etom_sv = 0.0
            if etom_fast_occ > 0.0 or etom_cv_occ > 0.0:
                etom_art_occ = 0.5 * etom_fast_occ + 0.5 * etom_cv_occ
                etom_arterial_overlap = clamp01(
                    min(self.ce_sevo, 10.0) ** 2 + min(ce_prop / 2.8, 10.0) ** 3 + self._neuraxial_symp_vasc_block
                )
                etom_tpr_drop = (
                    cfg.etomidate_direct_tpr * etom_fast_occ
                    + (
                        cfg.etomidate_opioid_tpr
                        * self._sympathetic_gain
                        * self._etom_age_gain
                        * opioid_etom
                        * (1.0 - etom_arterial_overlap)
                        * viability
                    )
                    * etom_art_occ
                )
                eff_etom_tpr = -min(0.6, etom_tpr_drop)
                if cfg.etomidate_high_dose_sv > 0.0:
                    etom_sv_ce = max(ce_etom_pos, self.ce_etom_cv)
                    etom_hi_sv = hill_function(etom_sv_ce, 1.20, 4.0)
                    eff_etom_sv = -cfg.etomidate_high_dose_sv * etom_hi_sv
            if (
                ce_prop <= 0.0
                and self._ce_prop_auton <= 0.0
                and self.ce_opioid_cv <= 0.0
                and self.ce_sevo <= 0.0
                and self._ce_opioid_vagal <= 0.0
                and eff_etom_tpr == 0.0
                and eff_etom_sv == 0.0
            ):
                self._drug_tpr = self._drug_sv = self._drug_hr = 1.0
            else:
                self._update_anesthetic_factors(
                    ce_prop, self.ce_opioid_cv, self.ce_sevo, vagal,
                    adjunct_midaz=max(midaz_cv_occ, remim_cv_occ), adjunct_etom=etom_cv_occ,
                    eff_etom_tpr=eff_etom_tpr, eff_etom_sv=eff_etom_sv,
                    brainstem_viability=viability,
                    cardiac_symp_keep=(1.0 - 0.85 * self._neuraxial_cardioaccel_block) * (1.0 - 0.70 * beta_occ),
                )
            midaz_symp_tpr = 0.0
            midaz_extra_tpr = 0.0
            if midaz_cv_occ > 0.0:
                midaz_vasc = cfg.midazolam_vascular_scale * midaz_cv_occ
                # Central arterial sympatholysis overlaps with propofol, sevoflurane,
                # remimazolam, and dexmedetomidine (Wilder-Smith 2001); direct relaxation is
                # minor and opioid-potentiated collapse requires high fentanyl-equivalent doses
                # with remaining sympathetic tone (Heikkilä 1984).
                midaz_symp_tpr = cfg.midazolam_symp_tpr * midaz_vasc * viability
                midaz_extra_tpr = (
                    cfg.midazolam_direct_tpr
                    + cfg.midazolam_high_opioid_tpr * high_opioid_midaz * midaz_high_opioid_keep * viability
                ) * midaz_vasc
            remim_symp_tpr = 0.0
            remim_extra_tpr = 0.0
            remim_vagal_hr = 0.0
            if remim_cv_occ > 0.0:
                # Remimazolam lowers SVR less than propofol while preserving CO through
                # cardiac vagal withdrawal (Itaya 2026; Kleiman 2020; Qiu 2022; Doi 2020).
                # Dexmedetomidine pre-treatment shares central sympatholysis and suppresses
                # the vagolytic HR rise (Wei 2023).
                remim_symp_tpr = cfg.remimazolam_symp_tpr * remim_cv_occ * viability
                remim_op_overlap = clamp01(bdz_op_overlap_pool - 0.70 * remim_symp)
                remim_extra_tpr = (
                    cfg.remimazolam_direct_tpr
                    + cfg.remimazolam_opioid_tpr * opioid_remim * (1.0 - 0.75 * remim_op_overlap) * viability
                ) * remim_cv_occ
                # Cardiac vagal withdrawal (Itaya 2026: HFRRI -98.7%, HR +22.7%; Kleiman 2020: +15 bpm)
                # is attenuated by antimuscarinic block, opioids, propofol/sevoflurane, dexmedetomidine,
                # aging, and beta-blockade.
                remim_op_keep = 1.0 - 0.55 * opioid_remim
                remim_anest_keep = (1.0 / (1.0 + ce_prop / 2.2 + self.ce_sevo / 1.5)) * (1.0 - 0.88 * dex_symp)
                remim_vagal_hr = (
                    cfg.remimazolam_vagal_hr
                    * remim_cv_occ
                    * (1.0 - vagal)
                    * self._age_antimuscarinic
                    * remim_op_keep
                    * remim_anest_keep
                    * (1.0 - 0.50 * beta_occ)
                    * viability
                )
            dex_symp_tpr = cfg.dex_symp_tpr * dex_symp if dex_symp > 0.0 else 0.0
            if midaz_symp_tpr > 0.0 or remim_symp_tpr > 0.0 or dex_symp_tpr > 0.0:
                # Midazolam, remimazolam, and dexmedetomidine withdraw from the same remaining
                # central sympathetic arterial tone, so co-administration saturates monotonically
                # on a shared pool while preserving exact single-drug responses (Wei 2023;
                # Wilder-Smith 2001; Talke 2003; Talke and Stapelfeldt 2006).
                adj_symp_tpr = bounded_saturation_pool(0.62, midaz_symp_tpr, remim_symp_tpr, dex_symp_tpr)
                adj_symp_drop = adj_symp_tpr * self._sympathetic_gain * (1.0 - primary_arterial_symp)
                tpr_floor = max(0.30, min(0.50 - 0.20 * midaz_cv_occ, 0.50 - 0.10 * remim_cv_occ))
                self._drug_tpr *= max(tpr_floor, 1.0 - adj_symp_drop - midaz_extra_tpr - remim_extra_tpr)
            elif midaz_extra_tpr > 0.0 or remim_extra_tpr > 0.0:
                tpr_floor = max(0.30, min(0.50 - 0.20 * midaz_cv_occ, 0.50 - 0.10 * remim_cv_occ))
                self._drug_tpr *= max(tpr_floor, 1.0 - midaz_extra_tpr - remim_extra_tpr)
            dex_hr_mult = 1.0
            if dex_symp > 0.0 or dex_hr_occ > 0.0:
                # Cardiac slowing combines central sympatholysis (attenuating under GA,
                # high thoracic block, or chronic/acute beta-blockade per Talke 2003,
                # Kunisawa 2009, Kaya 2010, and Jalonen 1997) with antimuscarinic-reversible
                # vagal enhancement (Lawrence and De Lange 1997).
                dex_hr_symp = cfg.dex_symp_hr * dex_symp * (1.0 - 0.85 * central_cardiac_symp)
                dex_vagal_eff = (
                    cfg.dex_vagal_hr
                    * dex_hr_occ
                    * (1.0 - vagal)
                    * self._age_vagal_baroreflex
                    * viability
                )
                dex_hr_mult = max(0.45, (1.0 - dex_hr_symp) * (1.0 - dex_vagal_eff))
                self._drug_hr *= dex_hr_mult
            if mac_n2o > 0.0:
                n2o_level = clamp(mac_n2o, 0.0, 1.5)
                # N2O stimulates central sympathetic outflow (Ebert and Kampine 1989;
                # Ebert 1990), preserving or modestly raising MAP and SVR when added to
                # volatile anesthesia (Malan 1995), whereas high-dose opioids blunt this
                # sympathetic activation and unmask mild myocardial depression.
                n2o_opioid_keep = 1.0 - hill_function(self.ce_opioid_cv, 3.5, 1.5) if self.ce_opioid_cv > 0.0 else 1.0
                n2o_symp = (
                    (0.45 + 0.55 * resting_tone)
                    * n2o_opioid_keep
                    * self._reflex_alpha_tone
                    * pressor_gain
                    * viability
                )
                self._drug_tpr *= 1.0 + 0.22 * n2o_level * n2o_symp
                self._drug_sv *= 1.0 - 0.07 * n2o_level
            if ce_amio_vasc > 0.0 or self._amiodarone_vasc_adapted != 0.0 or amiodarone > 0.0 or amiodarone_hr > 0.0:
                self._amiodarone_vasc_adapted += (ce_amio_vasc - self._amiodarone_vasc_adapted) * (
                    -math.expm1(-60.0 * delivery_time / cfg.amiodarone_vasc_adaptation_s)
                )
                amiodarone_vasc = hill_function(
                    max(0.0, ce_amio_vasc - self._amiodarone_vasc_adapted),
                    cfg.amiodarone_vasc_c50, cfg.amiodarone_vasc_gamma,
                )
                self._amiodarone_ees_factor = 1.0 - cfg.amiodarone_ees_reduction * amiodarone
                self._drug_hr *= 1.0 - cfg.amiodarone_hr_reduction * amiodarone_hr
                self._drug_sv *= 1.0 - cfg.amiodarone_sv_reduction * amiodarone
                self._drug_tpr *= 1.0 - cfg.amiodarone_tpr_reduction * amiodarone_vasc
            else:
                self._amiodarone_ees_factor = 1.0
            if self._chronic_acei_arb:
                # Colson 1992 / Coriat 1994 / Brabant 1999 / Bertrand 2001 / Legrand 2024:
                # unheld RAAS blockade removes compensatory Ang II tone during general or neuraxial
                # anesthesia, deepening arterial and venous vasodilation (~11-18 mmHg extra MAP drop).
                acei_anest_gate = clamp01(
                    max(
                        anesthetic_depth,
                        0.75 * midaz_symp,
                        0.75 * remim_symp,
                        0.75 * dex_symp,
                        0.70 * etom_cv_occ,
                        self._neuraxial_symp_vasc_block,
                    )
                )
                self._last_acei_anest_gate = acei_anest_gate
                self._acei_venous_pool_frac = 0.045 * acei_anest_gate
                if acei_anest_gate > 0.0:
                    self._drug_tpr *= max(0.55, 1.0 - 0.16 * acei_anest_gate)
            else:
                self._last_acei_anest_gate = 0.0
                self._acei_venous_pool_frac = 0.0

            epi_active = (
                eff_ce_epi > 0.0
                or self._epi_pressor_ce != 0.0
                or self._epi_high_pressor_ce != 0.0
                or self._epi_beta2_effect != 0.0
                or self._epi_chrono_effect != 0.0
            )
            if epi_active:
                epi_target = max(0.0, eff_ce_epi)
                self._epi_pressor_ce += (epi_target - self._epi_pressor_ce) * (
                    -math.expm1(-eff_sub_dt / cfg.epi_tau_pressor_s)
                )
                # High-alpha kinetics build slowly (180 s) so brief boluses avoid
                # severe MAP overshoot, while perfusing circulation accelerates clearance.
                cpr_share = self._cpr_active_weight() if self._compressions else 0.0
                high_tau = (
                    cfg.epi_tau_alpha_high_s
                    if epi_target >= self._epi_high_pressor_ce
                    else cfg.epi_tau_alpha_high_s * (1.0 - 0.65 * circulation * (1.0 - cpr_share))
                )
                self._epi_high_pressor_ce += (epi_target - self._epi_high_pressor_ce) * (
                    -math.expm1(-eff_sub_dt / max(15.0, high_tau))
                )
                self._epi_venous_alpha = (
                    hill_function(
                        self._epi_pressor_ce / alpha_dr,
                        cfg.epi_c50_alpha * cfg.epi_venous_potency_ratio,
                        cfg.epi_gamma_alpha,
                    )
                    * catechol_gain
                )
            else:
                self._epi_venous_alpha = 0.0
            phenyl_raw = max(0.0, ce_phenyl)
            phenyl_scale = self.acidosis_factor / (agonist_shift * alpha_dr)
            if phenyl_raw > 0.0 or self._phenyl_art_ce > 0.0 or self._phenyl_venous_ce > 0.0:
                if eff_sub_dt > 0.0:
                    if phenyl_raw >= self._phenyl_art_ce:
                        self._phenyl_art_ce = phenyl_raw
                    else:
                        self._phenyl_art_ce += (phenyl_raw - self._phenyl_art_ce) * (
                            -math.expm1(-eff_sub_dt / cfg.phenyl_tau_art_off_s)
                        )
                    tau_ven = (
                        cfg.phenyl_tau_ven_on_s
                        if phenyl_raw >= self._phenyl_venous_ce
                        else cfg.phenyl_tau_ven_off_s
                    )
                    self._phenyl_venous_ce += (phenyl_raw - self._phenyl_venous_ce) * (
                        -math.expm1(-eff_sub_dt / tau_ven)
                    )
            if ce_ntg > 0.0 or self._ntg_tolerance_state > 0.0:
                if delivery_time > 0.0 and ntg_tol_drive != self._ntg_tolerance_state:
                    ntg_half = (
                        cfg.ntg_tol_on_half_min
                        if ntg_tol_drive > self._ntg_tolerance_state
                        else cfg.ntg_tol_off_half_min
                    )
                    self._ntg_tolerance_state += (ntg_tol_drive - self._ntg_tolerance_state) * (
                        -math.expm1(-math.log(2.0) * delivery_time / ntg_half)
                    )
                    if ntg_tol_drive == 0.0 and self._ntg_tolerance_state < 1e-6:
                        self._ntg_tolerance_state = 0.0
                ntg_tol_keep = 1.0 - cfg.ntg_tol_max * hill_function(
                    self._ntg_tolerance_state, cfg.ntg_tol_c50, cfg.ntg_tol_gamma,
                )
            else:
                ntg_tol_keep = 1.0
            if ce_ntg > 0.0:
                ntg_eff_keep = ntg_tol_keep * ntg_sgc_keep
                ntg_venous_eff = ntg_ven_hill * ntg_eff_keep
                ntg_svr_factor = max(0.45, 1.0 + cfg.ntg_emax_svr * ntg_art_hill * ntg_eff_keep)
                self._ntg_pvr_factor = max(0.60, 1.0 + cfg.ntg_emax_pvr * copd_ntg_keep * ntg_pvr_hill * ntg_eff_keep)
                ntg_hpv_inhib = cfg.ntg_hpv_max_inhib * copd_ntg_keep * ntg_pvr_hill * ntg_eff_keep
                self._ntg_epicardial_dilation = ntg_cor_hill * ntg_eff_keep
                self._ntg_icp_add = 6.5 * ntg_icp_hill * ntg_eff_keep
                self._vasodilator_hpv_inhib = 1.0 - (1.0 - ntg_hpv_inhib) * (1.0 - dhp_hpv_inhib)
                self._non_volatile_hpv_keep_factor = max(
                    0.25,
                    (1.0 - mil_hpv_inhib) * (1.0 - self._vasodilator_hpv_inhib),
                )
                self._hpv_keep_factor = max(
                    0.25,
                    (1.0 - sevo_hpv_inhib) * (1.0 - mil_hpv_inhib) * (1.0 - self._vasodilator_hpv_inhib),
                )
            self._update_venous_drug_effects(
                ce_prop, self._phenyl_venous_ce * phenyl_scale, pressor_gain, ce_nore_raw,
                nore_scale=nore_scale / alpha_dr, ce_mil=ce_mil,
                dex_vasc=dex_vasc * acidosis_efficacy,
                ntg_venous_eff=ntg_venous_eff,
                furo_venous_eff=furo_venous_eff,
            )

            # Blood viscosity & acute normovolemic anemia compensation (Ickx 2000;
            # Gordon 1975; Eckmann 2000). Native pulsatile autoregulation buffers mild
            # viscosity changes while non-pulsatile arterial pump support smoothly exposes
            # the full hematocrit-viscosity slope; below 35 °C hypothermia increases viscosity.
            self._sync_arterial_blood_markers(
                self.get_hematocrit(), self.hb_conc, circulation=circulation, dt=sub_dt,
            )
            current_hct = self._arterial_hct
            eff_pbv = self.patient_blood_volume - self._vasodil_unstressed_ml
            normo_gate = clamp01((eff_pbv / max(1.0, self.blood_volume_0) - 0.80) / 0.15)
            hct_drop = clamp01((self._hct_ref - current_hct) / 0.12) * normo_gate * self._hf_anemia_reserve
            hb_drop = clamp01((self._hb_ref - self._arterial_hb_conc) / 4.0) * normo_gate * self._hf_anemia_reserve
            # Acute normovolemic anemia lowers SVR via reduced viscosity and hypoxic
            # metabolic vasodilation, letting CO rise without elevating MAP (Ickx 2000).
            self._hct_viscosity_tpr = self._effective_hct_viscosity_tpr(current_hct, temp_c, hct_drop=hct_drop)
            self._anemia_sv_factor = 1.0 + 0.55 * hct_drop
            anemia_hr_target = 22.0 * hb_drop * (1.0 - 0.85 * anesthetic_depth) * sympathetic_hr_response * viability
            if self._tamponade_p_peri > 0.0:
                tamp_veno_dil = clamp01(
                    0.50 * hill_function(ce_prop, 2.5, 1.5)
                    + 0.45 * clamp01(self.ce_sevo / 1.2)
                    + 0.30 * bdz_ven_depth
                    + 0.55 * ntg_venous_eff
                    + 0.35 * clamp01(ce_mil / 150.0)
                    + 0.25 * clamp01(furo_venous_eff)
                )
                # _reflex_alpha_tone already includes (1 - _neuraxial_symp_vasc_block).
                self._tamponade_venous_keep = clamp01(
                    self._reflex_alpha_tone
                    * viability
                    * (1.0 - 0.70 * tamp_veno_dil)
                )
            else:
                self._tamponade_venous_keep = 1.0
            f_frank_starling = self._update_pulmonary_coupling(
                dt=sub_dt,
                pao2=pao2,
                peep_cmH2O=peep_cmH2O,
                f_preload_pit=self.f_preload_pit,
                sepsis_sev=sepsis_sev,
                pit=step_pit,
                electrically_silent=electrically_silent_now,
            )
            cpr_w_step = self._cpr_active_weight() if self._compressions else 0.0

            if ce_ketamine > 0.0 or ce_ket_hr > 0.0:
                ket_exhaustion = max(
                    clamp01((vol_deficit - 0.28) / 0.12),
                    clamp01((sepsis_sev - 0.30) / 0.35),
                    clamp01((45.0 - map_prev) / 20.0),
                    clamp01(self.coronary.energy_failure / 0.40),
                    clamp01((7.15 - ph_eff) / 0.20),
                    clamp01(1.0 - circulation),
                )
                # Established volatile, propofol, opioid, or midazolam anesthesia suppresses
                # ketamine's central sympathetic outflow (halothane/enflurane in Bidwai 1975
                # extended to sevoflurane; Stanley 1973), while early propofol co-induction
                # (lagged ce_prop_cv) retains offsetting tone (Guit 1991; Hui 1995). Deep
                # central or neuraxial sympathetic block unmasks ketamine's direct negative
                # inotropy (Bidwai 1975; Waxman 1980).
                sevo_ket_keep = (
                    1.0 - hill_function(self.ce_sevo, cfg.ketamine_sevo_c50, cfg.ketamine_sevo_gamma)
                    if self.ce_sevo > 0.0
                    else 1.0
                )
                prop_ket_keep = (
                    1.0 - hill_function(self.ce_prop_cv, cfg.ketamine_prop_c50, cfg.ketamine_prop_gamma)
                    if self.ce_prop_cv > 0.0
                    else 1.0
                )
                opioid_ket_keep = (
                    1.0 - hill_function(self.ce_opioid_cv, cfg.ketamine_opioid_c50, cfg.ketamine_opioid_gamma)
                    if self.ce_opioid_cv > 0.0
                    else 1.0
                )
                midaz_ket_keep = 1.0 - 0.55 * midaz_symp - 0.45 * remim_symp * (1.0 - 0.55 * midaz_symp)
                dex_ket_keep = 1.0 - 0.65 * dex_symp if dex_symp > 0.0 else 1.0
                ket_central_keep = sevo_ket_keep * prop_ket_keep * opioid_ket_keep * midaz_ket_keep * dex_ket_keep
                ket_scale = ket_central_keep * (1.0 - ket_exhaustion) * viability
                ket_raw = hill_function(max(0.0, ce_ketamine), cfg.ketamine_c50, cfg.ketamine_gamma)
                ketamine = ket_raw * ket_scale
                ketamine_hr = (
                    ketamine
                    if ce_ketamine_hr is None
                    else hill_function(max(0.0, ce_ket_hr), cfg.ketamine_c50, cfg.ketamine_gamma) * ket_scale
                )
                ket_eff_cardiac = ket_central_keep * (1.0 - 0.85 * self._neuraxial_cardioaccel_block) * viability
                # Deep central/neuraxial sympathetic block or HFrEF myocardial beta-1
                # downregulation unmasks ketamine's direct negative inotropy (Bidwai 1975;
                # Spotoft 1979; Waxman 1980).
                ket_direct_unmask = max(
                    clamp01((0.44 - ket_eff_cardiac) / 0.34),
                    0.55 * (1.0 - self._hf_beta_sv),
                )
            else:
                ket_exhaustion = ket_raw = ketamine = ketamine_hr = ket_direct_unmask = 0.0
            hr_base_before = self._calc_hr()
            sinus_est = clamp(hr_base_before + step_crisis_hr + step_dist_hr, HR_MIN, HR_MAX)

            # Fast baroreflex. Propofol depresses both limbs (Sato 2005). Anesthetic
            # ketamine depresses gain as much (rat data in Akine 2001), whereas analgesic doses
            # do not (Huang 2020); a calibrated upward shift preserves its pressor
            # rise when vagal block or pacing engages vascular withdrawal. Opioids
            # raise vagal tone, suppressing reflex tachycardia but not slowing.
            reflex_depth = clamp01(anesthetic_depth + max(0.0, ce_ket_hr) / KETAMINE_MAC_EQUIVALENT)
            prop_tachy_depth = (
                hill_function(ce_prop_auton, cfg.prop_tachy_c50, cfg.prop_tachy_gamma)
                if ce_prop_auton > 0.0
                else 0.0
            )
            tachy_base = clamp01(
                self.ce_sevo
                + prop_tachy_depth
                + cfg.midazolam_baro_tachy_depth * midaz_symp
                + cfg.remimazolam_baro_tachy_depth * remim_symp
                + max(0.0, ce_ket_hr) / KETAMINE_MAC_EQUIVALENT
            )
            tachycardia_depth = clamp01(tachy_base + self.ce_opioid_cv / cfg.opioid_reflex_ce)
            eff_tachy_depth = max(tachycardia_depth, hypo_tachy_depth)
            sensed_error = map_prev - self._stim_map - self._baro_setpoint
            reflex_intact = clamp01(1.0 - cfg.baro_anesthetic_depression * reflex_depth)
            baro_vasc = 0.0
            rhythm = self._rhythm_type
            dex_baro_boost = 1.0 + cfg.dex_baro_brady_boost * dex_symp if dex_symp > 0.0 else 1.0
            if sensed_error > 0.0:
                sensed_error = max(0.0, sensed_error - cfg.ketamine_baro_shift * ketamine_hr)
                baro_gain = (
                    cfg.baro_gain_brady
                    * (1.0 - vagal)
                    * self._age_vagal_baroreflex
                    * reflex_intact
                )
                if (
                    rhythm is RhythmType.SINUS or rhythm not in PULSELESS_RHYTHMS or self._pacing_captured
                ) and cpr_w_step < 1.0:
                    if self._pacing_captured:
                        rhythm_slowing_blocked = 1.0
                    elif rhythm is RhythmType.SINUS and "_rhythm_rate" not in self.__dict__:
                        rhythm_slowing_blocked = 0.0
                    else:
                        rhythm_holds_rate_up = self._rhythm_rate(sinus_est - 1.0) > sinus_est - 1.0
                        rhythm_slowing_blocked = (
                            clamp01(1.0 - (self._rhythm_rate(sinus_est) - self._rhythm_rate(sinus_est - 1.0)))
                            if rhythm_holds_rate_up
                            else 0.0
                        )
                    adrenergic_override = clamp01((self._adrenergic_chrono - 55.0) / 30.0) * clamp01(
                        (sensed_error - 65.0) / 30.0
                    )
                    blocked_share = max(rhythm_slowing_blocked, vagal, adrenergic_override)
                    max_drop = cfg.baro_vasc_max * resting_tone * vasc_reflex_intact
                    if blocked_share > 0.0 and max_drop > 1e-6 and cfg.baro_gain_vasc > 0.0 and sensed_error > 0.0:
                        vasc_gain = cfg.baro_gain_vasc * reflex_intact
                        baro_vasc = (
                            max_drop * math.tanh(vasc_gain * sensed_error / max_drop) * blocked_share * (1.0 - cpr_w_step)
                        )
            else:
                # Severe hypotension (<50 mmHg) breaks through partial anesthetic
                # suppression of reflex tachycardia until terminal shock (<18 mmHg),
                # while preserving hypothermic blunting.
                shock_breakthrough = clamp01((50.0 - map_prev) / 18.0) * clamp01((map_prev - 18.0) / 15.0)
                shock_tachy_depth = max(tachycardia_depth * (1.0 - 0.65 * shock_breakthrough), hypo_tachy_depth)
                # Awake hypotension withdraws resting vagal tone even under beta-1 block
                # (Richards 1977); antimuscarinics abolish this limb and anesthesia attenuates it.
                vagal_withdrawal = 0.45 * (1.0 - vagal) * self._age_vagal_baroreflex * (
                    0.55 if self._chronic_beta_blocker else 1.0
                )
                acei_baro_keep = 1.0 - 0.35 * self._last_acei_anest_gate if self._chronic_acei_arb else 1.0
                baro_gain = cfg.baro_gain_tachy * max(sympathetic_hr_response, vagal_withdrawal) * acei_baro_keep
                baro_gain *= clamp01(1.0 - cfg.baro_tachy_anesthetic_depression * shock_tachy_depth)
            # Pure alpha-1 arterial stiffening (phenylephrine) widens systolic stretch at
            # the carotid sinus during awake and neuraxial hypotension before MAP exceeds
            # the pre-block setpoint (Dyer 2009; Stewart 2010; Ngan Kee 2004).
            pe_stiff_excess = max(0.0, cfg.phenyl_pulse_stiffening_gain * self._last_phenyl_afterload)
            if (
                pe_stiff_excess > 0.0
                and not self._aortic_cross_clamp
                and not self._cardioplegia_arrest
                and cpr_w_step < 1.0
            ):
                native_pulse_w = (1.0 - cpr_w_step) * (
                    clamp01(self._last_intrinsic_co / max(0.3, self._last_intrinsic_co + self._ecmo_arterial_flow_l_min))
                    if self._ecmo_arterial_flow_l_min > 0.0
                    else 1.0
                )
                pe_awake_weight = 1.0 - 0.85 * reflex_depth
                nx_boost = 1.0 + 0.55 * self._neuraxial_vasomotor_frac
                pulsatile_baro_hr = (
                    -cfg.baro_gain_brady
                    * 24.0
                    * pe_stiff_excess
                    * pe_awake_weight
                    * nx_boost
                    * native_pulse_w
                    * (1.0 - vagal)
                    * self._age_vagal_baroreflex
                    * clamp01((map_prev - 45.0) / 18.0)
                )
            else:
                pulsatile_baro_hr = 0.0
            # Medullary baroreflex extinguishes in brain death (Conci 2001).
            baro_vasc *= viability
            mean_baro_hr = -baro_gain * sensed_error
            if sensed_error >= 0.0 and pulsatile_baro_hr < 0.0:
                raw_baro_hr = min(mean_baro_hr, pulsatile_baro_hr)
            else:
                raw_baro_hr = mean_baro_hr + pulsatile_baro_hr
            if dex_symp > 0.0 and raw_baro_hr < 0.0:
                # Scale baseline pressor R-R interval lengthening proportionally by dex_baro_boost
                # (Ebert 2000 Fig. 8) so dRR/dMAP rises monotonically across ce_dex_cv > 0 while
                # staying continuous across sensed_error == 0 and as ce_dex_cv -> 0+.
                hr_dex_ref = max(35.0, self.hr_tone * self._drug_hr)
                hr_base_ref = max(35.0, self.hr_tone * (self._drug_hr / max(0.45, dex_hr_mult)))
                b_base = -raw_baro_hr
                b_eff = min(b_base, max(1.0, hr_base_ref - 15.0))
                b_excess = b_base - b_eff
                drr_ratio = dex_baro_boost * b_eff / max(15.0, hr_base_ref - b_eff)
                drr_dex = (hr_dex_ref / hr_base_ref) * drr_ratio
                dex_baro_hr = -(hr_dex_ref * drr_dex / (1.0 + drr_dex) + b_excess)
                dex_baro_w = clamp01(dex_symp / 0.02)
                raw_baro_hr += dex_baro_w * (dex_baro_hr - raw_baro_hr)
            baro_hr = clamp(raw_baro_hr, -cfg.baro_max_hr_change, cfg.baro_max_hr_change) * viability
            # Baroreceptor firing ceases during circulatory standstill/DHCA and below ~50 mmHg,
            # so arrest does not reset the setpoint toward zero.
            prev_co_baro = co_prev
            baro_reset_gate = clamp01((prev_co_baro - 0.22) / (0.45 - 0.22)) * viability * (1.0 - cpr_w_step)
            reset_target = max(min(50.0, self._baro_setpoint), map_prev - self._stim_map)
            if baro_reset_gate > 0.0 and reset_target != self._baro_setpoint:
                awake_homeostatic_return = (
                    anesthetic_depth < 0.05
                    and abs(reset_target - self.patient.baseline_map) < 2.5
                    and (reset_target - self._baro_setpoint) * (self.patient.baseline_map - self._baro_setpoint) > 0.0
                )
                reset_tau = min(cfg.baro_reset_tau_s, 450.0) if awake_homeostatic_return else cfg.baro_reset_tau_s
                self._baro_setpoint += (reset_target - self._baro_setpoint) * -math.expm1(
                    -sub_dt * baro_reset_gate / reset_tau
                )

            # Recovery follows reoxygenation; the coronary model applies the perfusion limit.
            if hypoxia_target != self.myocardial_hypoxia:
                hypoxia_tau = cfg.hypoxia_tau_on_s if hypoxia_target > self.myocardial_hypoxia else cfg.hypoxia_tau_off_s
                self.myocardial_hypoxia += (hypoxia_target - self.myocardial_hypoxia) * -math.expm1(-sub_dt / hypoxia_tau)

            hemorrhage_hr_mult, hemorrhage_tpr_mult = self._calc_hemorrhage_response(vol_deficit)
            # Controlled human blood withdrawal under general anesthesia shows flat HR
            # across 0-20% blood loss (Pizov 2012; Kungys 2009), whereas severe loss
            # (>20% EBV) progressively breaks through anesthetic suppression.
            if hemorrhage_hr_mult > 1.0:
                ga_hem_depth = clamp01(eff_tachy_depth + 0.6 * max(0.0, mac_n2o))
                severe_hem_break = clamp01((vol_deficit - 0.20) / 0.12)
                hem_hr_keep = 1.0 - (0.90 - 0.65 * severe_hem_break) * ga_hem_depth
                hemorrhage_hr_mult = 1.0 + (hemorrhage_hr_mult - 1.0) * sympathetic_hr_response * hem_hr_keep * viability
            elif hemorrhage_hr_mult < 1.0:
                # Class IV paradoxical vagal bradycardia (Bezold-Jarisch reflex) requires
                # intact medullary vagal efferents and is blocked by antimuscarinics.
                hemorrhage_hr_mult = 1.0 - (1.0 - hemorrhage_hr_mult) * (1.0 - vagal) * viability
            if hemorrhage_tpr_mult > 1.0:
                hemorrhage_tpr_mult = 1.0 + (hemorrhage_tpr_mult - 1.0) * vasc_reflex_intact * viability
            elif hemorrhage_tpr_mult < 1.0:
                # Class IV central sympathoinhibitory withdrawal requires medullary outflow.
                hemorrhage_tpr_mult = 1.0 - (1.0 - hemorrhage_tpr_mult) * viability

            # Vascular relaxation develops alongside the cardiac response. An
            # instantaneous beta-2 effect otherwise produces an abrupt early dip, while
            # competitive beta blockade displaces beta-2/beta-1 effects at receptor speed.
            if epi_active:
                beta2_target = cfg.epi_emax_svr_beta * hill_function(eff_ce_epi / beta2_dr, cfg.epi_c50_beta2, 1.0)
                beta2_tau = (
                    max(0.5, cfg.epi_tau_beta2_s / beta2_dr)
                    if (beta2_dr > 1.0 and beta2_target > self._epi_beta2_effect)
                    else cfg.epi_tau_beta2_s
                )
                self._epi_beta2_effect += (beta2_target - self._epi_beta2_effect) * (
                    -math.expm1(-eff_sub_dt / beta2_tau)
                )
                epi_delta_hr, epi_sv_factor, epi_svr_factor = self._calc_epi_effects(
                    eff_ce_epi, self._epi_pressor_ce, self._epi_high_pressor_ce, beta1_dr, alpha_dr,
                    distributive_tpr_offset=distributive_tpr_offset,
                    vol_deficit=vol_deficit,
                )
                self._epi_pulse_factor = 1.0 + cfg.epi_pulse_gain * (epi_sv_factor - 1.0)
                epi_hr_tau = (
                    max(1.0, cfg.epi_tau_hr_s / beta1_dr)
                    if (beta1_dr > 1.0 and epi_delta_hr < self._epi_chrono_effect)
                    else cfg.epi_tau_hr_s
                )
                self._epi_chrono_effect += (epi_delta_hr - self._epi_chrono_effect) * (
                    -math.expm1(-eff_sub_dt / epi_hr_tau)
                )
            else:
                epi_sv_factor = epi_svr_factor = self._epi_pulse_factor = 1.0
            # Lag anesthetic suppression of basal NE subtraction across circulatory transit
            # (~25 s) so a propofol bolus cannot produce an instantaneous MAP spike.
            nore_anest_target = (
                clamp01(anesthetic_depth + cfg.dex_nore_depth * dex_symp)
                if dex_symp > 0.0
                else anesthetic_depth
            )
            if sub_dt > 0.0 and nore_anest_target != self._nore_anesthetic_depth:
                self._nore_anesthetic_depth += (nore_anest_target - self._nore_anesthetic_depth) * (
                    -math.expm1(-sub_dt * circulation / 25.0)
                )
            eff_phenyl_art = self._phenyl_art_ce * phenyl_scale
            phenyl_svr_factor = (
                _drug_calc_phenyl_effects(cfg, eff_phenyl_art, self._nore_anesthetic_depth)
                if eff_phenyl_art > 0.0
                else 1.0
            )
            if (
                ce_nore_raw <= 0.0
                or ce_nore_raw <= self._basal_nore_ce * (1.0 - self._nore_anesthetic_depth)
                or nore_scale <= 0.0
            ):
                nore_preload_reserve = 1.0
                nore_delta_hr, nore_beta1_sv, nore_sv_factor, nore_svr_factor = 0.0, 1.0, 1.0, 1.0
            else:
                nore_preload_reserve, nore_basal_reserve = self._nore_preload_reserves()
                nore_delta_hr, nore_beta1_sv, nore_sv_factor, nore_svr_factor = _drug_calc_nore_effects_split(
                    cfg,
                    ce_nore_raw,
                    self._basal_nore_ce,
                    self._age_chronotropy,
                    beta1_dr,
                    alpha_dr,
                    self._nore_anesthetic_depth,
                    nore_scale=nore_scale,
                    hf_beta_hr=self._hf_beta_hr,
                    hf_beta_sv=self._hf_beta_sv,
                    preload_reserve=nore_preload_reserve,
                    basal_preload_reserve=nore_basal_reserve,
                )
            if ce_ephedrine_raw > 0.0 or self._ephedrine_tolerance_ce != 0.0:
                self._ephedrine_tolerance_ce, ephedrine_svr, ephedrine_sv, ephedrine_hr = _drug_compute_step_ephedrine(
                    cfg,
                    ce_ephedrine_raw,
                    eff_ce_ephedrine,
                    self._ephedrine_tolerance_ce,
                    dt_min,
                    circulation,
                    agonist_shift,
                    alpha_dr,
                    beta1_dr,
                    self.base_hr,
                    self._age_chronotropy,
                    amiodarone_hr,
                    hf_beta_hr=self._hf_beta_hr,
                    hf_beta_sv=self._hf_beta_sv,
                    ce_prop=ce_prop,
                    ce_sevo=self.ce_sevo,
                )
                if self._prone_level > 0.0 and ephedrine_svr > 1.0:
                    # Xia 2016: ephedrine produces a larger pressor response in prone vs supine patients.
                    ephedrine_svr = 1.0 + (ephedrine_svr - 1.0) * (1.0 + 0.45 * self._prone_level)
            else:
                ephedrine_svr = ephedrine_sv = 1.0
                ephedrine_hr = 0.0
            if (
                self._epi_chrono_effect == 0.0
                and nore_delta_hr == 0.0
                and dobu_delta_hr == 0.0
                and ephedrine_hr == 0.0
                and albuterol_hr_raw == 0.0
            ):
                catechol_chrono = 0.0
            else:
                catechol_chrono = _drug_combine_saturating_gains(
                    (self._epi_chrono_effect, nore_delta_hr, dobu_delta_hr, ephedrine_hr, albuterol_hr_raw),
                    cfg.catechol_beta1_hr_scale,
                )
            nore_anest_sv_factor = nore_sv_factor / nore_beta1_sv if nore_sv_factor > nore_beta1_sv else 1.0
            if (
                epi_sv_factor == 1.0
                and nore_beta1_sv == 1.0
                and dobu_sv_factor == 1.0
                and ephedrine_sv == 1.0
            ):
                beta1_sv = 1.0
            else:
                beta1_sv = _drug_combine_saturating_factors(
                    (epi_sv_factor, nore_beta1_sv, dobu_sv_factor, ephedrine_sv),
                    cfg.catechol_beta1_sv_scale,
                )
            catechol_sv = beta1_sv * nore_anest_sv_factor
            # SVR, SV, and HR adrenoceptor responses share septic/anaphylactic blunting
            # (Bellissant and Annane 2000; Hernández 2013) and acidemic Emax depression (Schotola 2012).
            # Alpha-1 vasoconstriction saturates on its shared vascular pool before beta-2
            # vasodilation (dobutamine, low-dose epinephrine) acts in parallel.
            epi_alpha_svr = epi_svr_factor if epi_svr_factor > 1.0 else 1.0
            epi_beta2_svr = epi_svr_factor if epi_svr_factor < 1.0 else 1.0
            raw_alpha_svr = epi_alpha_svr * nore_svr_factor * phenyl_svr_factor * ephedrine_svr
            sat_alpha_unattenuated = (
                raw_alpha_svr if 0.0 <= raw_alpha_svr <= 1.0 else _drug_saturate_alpha_svr(raw_alpha_svr)
            )
            sat_raw_alpha = sat_alpha_unattenuated
            if catechol_gain < 1.0:
                sat_raw_alpha = 1.0 + (sat_raw_alpha - 1.0) * catechol_gain
                dobu_svr_eff = 1.0 + (dobu_svr_factor - 1.0) * catechol_gain
                epi_beta2_eff = 1.0 + (epi_beta2_svr - 1.0) * catechol_gain
                catechol_sv = 1.0 + (catechol_sv - 1.0) * catechol_gain
                catechol_chrono *= catechol_gain
            else:
                dobu_svr_eff = dobu_svr_factor
                epi_beta2_eff = epi_beta2_svr
            if anaph_vaso_sev > 0.0:
                # Already-vasodilated anaphylactic beds resist further exogenous beta-2
                # arterial drop, and maximal endogenous anaphylactic catecholamine surge
                # (Moss 1981; canine Bautista 2002, Mink 2004) blunts exogenous beta-1 SV gain.
                epi_beta2_eff = 1.0 + (epi_beta2_eff - 1.0) * (1.0 - 0.70 * anaph_vaso_sev)
                catechol_sv = 1.0 + (catechol_sv - 1.0) * (1.0 - 0.45 * anaph_vaso_sev)
            # Peripheral alpha-2B vasoconstriction attenuates under acidemia alongside alpha-1
            # (rat cremaster microcirculation in McGillivray-Anderson and Faber 1990).
            dex_svr_factor = (
                1.0 + cfg.dex_vasc_svr_emax * dex_vasc * catechol_gain
                if dex_vasc > 0.0
                else 1.0
            )
            pressor_svr_factor = _drug_saturate_total_pressor_svr(
                sat_raw_alpha * vaso_svr_factor * dex_svr_factor
                if dex_vasc > 0.0
                else sat_raw_alpha * vaso_svr_factor,
                cfg.total_pressor_svr_knee,
                cfg.total_pressor_svr_cap,
            )
            catechol_svr_factor = sat_raw_alpha
            self._adrenergic_chrono = max(0.0, catechol_chrono + mil_delta_hr)

            # Blockade removes resting sympathetic tone; vagal block removes vagal
            # tone; ketamine adds sympathetic tone through intact efferent pathways.
            if ce_ntg > 0.0:
                raw_vasodil_svr = base_vasodil_svr * ntg_svr_factor
                vasodil_svr_factor = (
                    0.40 - 0.14 * math.tanh((0.40 - raw_vasodil_svr) / 0.14)
                    if raw_vasodil_svr < 0.40
                    else raw_vasodil_svr
                )
            else:
                vasodil_svr_factor = vasodil_svr_const
            combined_svr_factor = (
                pressor_svr_factor *
                dobu_svr_eff *
                epi_beta2_eff *
                vasodil_svr_factor *
                shiver_svr_factor *
                (1.0 + cfg.ketamine_emax_svr * ketamine * self._reflex_alpha_tone) *
                (1.0 - 0.15 * ket_raw * ket_exhaustion)
            )
            agonist_sv = catechol_sv * mil_sv_factor * nic_sv_factor * shiver_sv_factor
            ket_sv = 1.0 + cfg.ketamine_emax_sv * ketamine * ket_cardiac_beta * self._hf_beta_sv
            ket_sv_dep = max(0.28 * ket_exhaustion, cfg.ketamine_ga_sv_loss * ket_direct_unmask)
            ket_loss = 1.0 - ket_sv_dep * ket_raw
            pe_ex = max(0.0, phenyl_svr_factor - 1.0)
            if nore_svr_factor > 1.0:
                nore_exo_gate = clamp01(
                    (ce_nore_raw - 1.35 * self._basal_nore_ce) / max(0.05, 0.30 * self._basal_nore_ce)
                )
                ne_ex = nore_exo_gate * (nore_svr_factor - 1.0) if nore_exo_gate > 0.0 else 0.0
            else:
                ne_ex = 0.0
            sv_num = (
                agonist_sv
                * (1.0 - beta_sv_coef * resting_tone)
                * ket_sv
                * ket_loss
            )
            if pe_ex > 0.0 or ne_ex > 0.0:
                # Under stacked alpha-1 pressors, allocate the saturated SVR excess proportionally
                # across active alpha-1 agonists so single-agent responses stay exact while stacked
                # doses remain bounded and monotonic instead of collapsing at saturation.
                epi_ex = max(0.0, epi_svr_factor - 1.0)
                eph_ex = max(0.0, ephedrine_svr - 1.0)
                ne_ex_raw = max(0.0, nore_svr_factor - 1.0)
                sum_alpha_ex = pe_ex + ne_ex_raw + epi_ex + eph_ex
                pe_crowded = pe_ex > 0.0 and sum_alpha_ex > pe_ex + 1e-9
                ne_crowded = ne_ex > 0.0 and sum_alpha_ex > ne_ex_raw + 1e-9
                if pe_crowded or ne_crowded:
                    sat_pressor_ex = max(0.0, sat_alpha_unattenuated - 1.0)
                    if pe_crowded:
                        pe_solo_sat = _drug_saturate_alpha_svr(phenyl_svr_factor) - 1.0
                        pe_alloc = sat_pressor_ex * (pe_ex / sum_alpha_ex)
                        pe_crowd = clamp01(pe_alloc / max(1e-9, pe_solo_sat))
                    else:
                        pe_crowd = 1.0
                    if ne_crowded:
                        ne_solo_sat = _drug_saturate_alpha_svr(nore_svr_factor) - 1.0
                        ne_alloc = sat_pressor_ex * (ne_ex_raw / sum_alpha_ex)
                        ne_crowd = clamp01(ne_alloc / max(1e-9, ne_solo_sat))
                    else:
                        ne_crowd = 1.0
                else:
                    pe_crowd = 1.0
                    ne_crowd = 1.0
                phenyl_afterload = (
                    0.90 * math.tanh(pe_ex * pe_crowd * catechol_gain / 0.90)
                    if pe_ex > 0.0
                    else 0.0
                )
                nore_afterload = (
                    0.90 * math.tanh(ne_ex * ne_crowd * catechol_gain / 0.90)
                    if ne_ex > 0.0
                    else 0.0
                )
                al_div = 1.0
                if phenyl_afterload > 0.0:
                    phenyl_al_eff = self._phenyl_afterload_gain * (
                        cfg.phenyl_awake_afterload_share
                        + (1.0 - cfg.phenyl_awake_afterload_share) * self._nore_anesthetic_depth
                    )
                    al_div *= 1.0 + phenyl_al_eff * phenyl_afterload
                if nore_afterload > 0.0:
                    nore_al_eff = (
                        self._nore_afterload_gain
                        * (
                            cfg.nore_awake_afterload_share
                            + (1.0 - cfg.nore_awake_afterload_share) * self._nore_anesthetic_depth
                        )
                        * (1.0 - 0.75 * nore_preload_reserve)
                    )
                    al_div *= 1.0 + nore_al_eff * nore_afterload
                combined_sv_factor = sv_num / al_div
                # Alpha-1 compliance loss widens pulse pressure during exogenous PE/NE
                # boluses and infusions (Vallée 2017; Martinsson 1986), staying 1.0 at baseline.
                self._alpha_pulse_factor = (
                    1.0
                    + cfg.phenyl_pulse_stiffening_gain * phenyl_afterload
                    + cfg.nore_pulse_stiffening_gain * nore_afterload
                )
                self._last_phenyl_afterload = phenyl_afterload
                raw_pe_ne_gain = (pe_ex + ne_ex) * catechol_gain
                sat_catechol_excess = max(0.0, catechol_svr_factor - 1.0)
                al_svr_cap = min(1.0, sat_catechol_excess / raw_pe_ne_gain) if raw_pe_ne_gain > 1e-9 else 1.0
                self._phenyl_svr_factor = 1.0 + pe_ex * catechol_gain * al_svr_cap
                self._nore_svr_factor = 1.0 + ne_ex * catechol_gain * al_svr_cap
            else:
                combined_sv_factor = sv_num
                self._alpha_pulse_factor = 1.0
                self._last_phenyl_afterload = 0.0
                self._phenyl_svr_factor = 1.0
                self._nore_svr_factor = 1.0
            # Update dynamic vasomotor PVR modifiers: ketamine sympathetic pulmonary
            # constriction (Spotoft 1979), alpha-1 pressor PVR vs vasopressin pulmonary
            # sparing (Currigan 2014), and peripheral alpha-2B dexmedetomidine PVR.
            if sub_dt == 0.0:
                prev_ket_pvr = self._ketamine_pvr_factor
                prev_alpha_pvr = self._alpha_pvr_factor
                prev_dex_pvr = self._dex_pvr_factor
            self._ketamine_pvr_factor = (
                1.0 + 0.24 * ketamine * (0.5 + 0.5 * self._reflex_alpha_tone)
                if ketamine > 0.0
                else 1.0
            )
            # Kwak 2002: in pulmonary hypertension, phenylephrine raises PVRI ~+57-60% and
            # drops CI, whereas norepinephrine raises MAP with preserved CI and lower mPAP/MAP.
            alpha_pvr_excess = (
                max(0.0, self._phenyl_svr_factor - 1.0) * pe_pvr_gain
                + max(0.0, self._nore_svr_factor - 1.0) * ne_pvr_gain
                + max(0.0, epi_svr_factor - 1.0) * catechol_gain * 0.16
            )
            self._alpha_pvr_factor = 1.0 + min(alpha_pvr_cap, alpha_pvr_excess)
            # Track estimated mPAP and RV coronary perfusion (ischemia onset below MAP - mPAP 30 mmHg;
            # Pilkington 2015; Arrigo 2024; McGlothlin 2022; canine acute RV hypertension in Vlahakes 1981,
            # Brooks 1971). On VA-ECMO/CPB, RV outflow can continue into the PA even if aortic valve closes.
            lap_base = max(self._last_lap_tm, self._effective_lap())
            q_pa = (
                max(0.0, self._last_pulmonary_flow, self._last_rv_co)
                if self._ecmo_arterial_flow_l_min > 0.0
                else max(0.0, self._last_pulmonary_flow)
            )
            mpap_now = self._estimate_mpap_mmhg(lap_base, q_pa, self._last_rap)
            self._last_mpap_mmhg = mpap_now
            rv_afterload_isch_gate = (
                1.0
                if self._pulmonary_hypertension
                else clamp01((max(self._embolic_pvr_factor, self._protamine_pvr_factor, self._last_eff_pvr) - 2.2) / 1.8)
            )
            if (rv_afterload_isch_gate > 0.0 or self._rv_ischemia > 0.0) and sub_dt > 0.0:
                rv_perf_margin = map_prev - mpap_now
                # Chronic hypertrophied RV requires higher coronary driving margin (~30 mmHg;
                # Pilkington 2015) than acute unhypertrophied RV (~24 mmHg; canine Vlahakes 1981).
                rv_isch_target = (
                    rv_afterload_isch_gate * clamp01((rv_perf_thresh - rv_perf_margin) / 26.0)
                    if rv_perf_margin < rv_perf_thresh
                    else 0.0
                )
                if rv_isch_target != self._rv_ischemia:
                    rv_tau = 45.0 if rv_isch_target > self._rv_ischemia else 30.0
                    self._rv_ischemia += (rv_isch_target - self._rv_ischemia) * -math.expm1(-sub_dt / rv_tau)
                    if rv_isch_target == 0.0 and self._rv_ischemia < 1e-5:
                        self._rv_ischemia = 0.0
            self._dex_pvr_factor = (
                1.0 + cfg.dex_vasc_pvr_emax * dex_vasc * catechol_gain
                if dex_vasc > 0.0
                else 1.0
            )
            if sub_dt == 0.0 and (
                self._ketamine_pvr_factor != prev_ket_pvr
                or self._alpha_pvr_factor != prev_alpha_pvr
                or self._dex_pvr_factor != prev_dex_pvr
            ):
                f_frank_starling = self._update_pulmonary_coupling(
                    dt=0.0,
                    pao2=pao2,
                    peep_cmH2O=peep_cmH2O,
                    f_preload_pit=self.f_preload_pit,
                    sepsis_sev=sepsis_sev,
                    pit=step_pit,
                    electrically_silent=electrically_silent_now,
                )
            # Split resting sinus tone (<=78 bpm, attenuated under GA) from excess sympathetic
            # tachycardia (>78 bpm; Reilly 1985; Gray 1987; Gold 1989), scaled by age chronotropy (Abernethy 1987).
            hr_star_now = self.hr_tone * self._drug_hr
            hr_base_part = min(hr_star_now, beta_hr_ref)
            hr_excess_part = max(0.0, hr_star_now - beta_hr_ref)
            beta_hr_term = (
                cfg.beta_block_hr * resting_tone * hr_base_part * acute_beta_occ
                + cfg.beta_block_hr_excess * hr_excess_part * beta_occ
            ) * viability * self._age_chronotropy
            # Endogenous sympathoadrenal surge drives anaphylactic tachycardia (Moss 1981)
            # and combines sub-additively with exogenous catecholamine chronotropy.
            anaph_hr_raw = (
                cfg.anaphylaxis_hr_increase * (clamp01((anaph_vaso_sev - 0.55) / 0.45) ** 1.4)
                * (1.0 - 0.70 * clamp01(catechol_chrono / 35.0))
                if anaph_vaso_sev > 0.55
                else 0.0
            )
            # Bezold-Jarisch hypotensive-bradycardic event (HBE) in beach-chair/sitting position:
            # prolonged upright underfilling + high beta-adrenergic ventricular drive triggers
            # vagal bradycardia + sympatholytic vasodilation (Liguori 1998; Sia 2003; Tantry 2020),
            # prevented by beta-blockers or adequate preload and reversed by anticholinergics/fluid/supine.
            if self._sitting_level > 0.5 or self._sitting_hbe_drive > 0.0:
                underfill_hbe = clamp01((0.64 - self._last_preload_factor) / 0.22)
                if self._volume_deficit_fraction > 0.08:
                    underfill_hbe = max(underfill_hbe, clamp01((self._volume_deficit_fraction - 0.06) / 0.14))
                beta_drive_hbe = clamp01(
                    (
                        0.55 * clamp01(ce_epi / 1.5)
                        + 0.40 * clamp01(ce_dobu / 30.0)
                        + 0.18 * clamp01(1.0 - self._nore_anesthetic_depth)
                    )
                    * (1.0 - 0.85 * beta_occ)
                )
                hbe_target = (
                    clamp01((self._sitting_level - 0.5) / 0.5)
                    * underfill_hbe
                    * clamp01((beta_drive_hbe - 0.20) / 0.35)
                    * viability
                )
                if sub_dt > 0.0 and hbe_target != self._sitting_hbe_drive:
                    hbe_tau = 120.0 if hbe_target > self._sitting_hbe_drive else 25.0
                    self._sitting_hbe_drive += (hbe_target - self._sitting_hbe_drive) * -math.expm1(-sub_dt / hbe_tau)
                    if hbe_target == 0.0 and self._sitting_hbe_drive < 1e-5:
                        self._sitting_hbe_drive = 0.0
            hbe_hr_drop = 26.0 * self._sitting_hbe_drive * (1.0 - vagal) * viability
            ortho_svr_add = self._position_svr_add(alpha_occ=alpha_occ, viability=viability)
            if self._tamponade_symp_tone > 0.0:
                # Compensatory alpha-adrenergic SVR surge and tachycardia in cardiac tamponade
                # (canine Cogswell 1986, Fowler 1988); blunted by sympatholytic induction or vasodilators,
                # preserved by ketamine, and washing out slowly after drainage (rebound HTN).
                tamp_anest_keep = 1.0 - 0.75 * clamp01(
                    max(anesthetic_depth, 0.70 * midaz_symp, 0.65 * remim_symp, 0.70 * dex_symp)
                )
                tamp_svr_add = (
                    0.95
                    * self._tamponade_symp_tone
                    * vasc_reflex_intact
                    * viability
                    * tamp_anest_keep
                )
                tamp_hr_add = (
                    42.0
                    * self._tamponade_symp_tone
                    * sympathetic_hr_response
                    * viability
                    * (1.0 - 0.65 * eff_tachy_depth)
                )
                ortho_svr_add += tamp_svr_add
            else:
                tamp_hr_add = 0.0
            # Sepsis and anaphylaxis tachycardia combine central sympathetic drive
            # (gated on brainstem viability) with a smaller direct inflammatory/H2 SA-node share.
            combined_delta_hr = (
                catechol_chrono + vaso_delta_hr + mil_delta_hr
                + (
                    cfg.ketamine_emax_hr * ketamine_hr * self._hf_beta_hr
                    + (sepsis_hr_base + anaph_hr_raw) * inflam_hr_gate
                ) * sympathetic_hr_response
                + tamp_hr_add
                + self._position_hr_add(sympathetic_hr_response, eff_tachy_depth, viability)
                + shiver_hr
                + hyperthermia_hr
                - beta_hr_term
                + vagal_hr
                + remim_vagal_hr
                - hbe_hr_drop
            )
            self.vasopressor_sv_factor = combined_sv_factor
            self._non_phenyl_sv_factor = agonist_sv * ket_sv * ket_loss
            # Track LV systolic emptying from positive inotropes and arterial afterload
            # unloading so inodilators and vasodilators relieve elevated LAP in heart failure.
            afterload_unload = (
                clamp(
                    1.0 / max(0.65, mil_svr_factor * dobu_svr_factor * dhp_svr_factor * ntg_svr_factor),
                    1.0,
                    1.35,
                )
                if ce_ntg > 0.0
                else afterload_unload_const
            )
            self._last_lv_emptying = clamp(max(1.0, self._non_phenyl_sv_factor) * afterload_unload, 1.0, 1.8)
            self.delta_tpr_vasopressors = self.base_tpr * (
                combined_svr_factor - 1.0 + ortho_svr_add - alpha_block_tpr_coef * resting_tone
            )

            self._last_vagal_hr = max(0.0, vagal_hr)
            if (
                rhythm is RhythmType.SINUS
                and "_rhythm_rate" not in self.__dict__
                and not self._pacing_captured
                and vagal_hr <= 0.0
            ):
                self._unstim_rate = 0.0
            else:
                self._unstim_rate = self._compute_unstim_rate(sinus_est, vagal_hr, cpr_w_step)
            if cfg.unstim_sv_tau_s > 0.0 and sub_dt > 0.0:
                if self._unstim_rate != self._unstim_rate_unloaded:
                    unload_tau = (
                        cfg.unstim_sv_tau_s
                        if self._unstim_rate >= self._unstim_rate_unloaded
                        else min(15.0, cfg.unstim_sv_tau_s)
                    )
                    self._unstim_rate_unloaded += (
                        self._unstim_rate - self._unstim_rate_unloaded
                    ) * -math.expm1(-sub_dt / unload_tau)
            elif cfg.unstim_sv_tau_s <= 0.0:
                self._unstim_rate_unloaded = self._unstim_rate

            # Feedback senses the same circulation as the outputs, including
            # rhythm, hypoxia, and preload. Nociception resets it as it does the
            # fast baroreflex, so sustained surgery keeps MAP raised. Without the
            # heart's own output it holds its last value instead of winding up during arrest.
            self.dist_hr, self.dist_sv, self.dist_svr = step_dist_hr, step_dist_sv, step_dist_svr
            self.crisis_hr, self.crisis_svr = step_crisis_hr, step_crisis_svr
            fb_hr, fb_sv, fb_tpr, fb_co, fb_map, _ = self._compute_intrinsic(
                f_frank_starling,
                sepsis_sev,
                distributive_tpr_offset,
                hr_base_before,
                anaph_sev=anaph_vaso_sev,
                electrically_silent=electrically_silent_now,
                cpr_w=cpr_w_step,
            )
            if self._ecmo_arterial_flow_l_min > 0.0 or self._aortic_cross_clamp or self._cardioplegia_arrest:
                if self._aortic_cross_clamp or self._cardioplegia_arrest:
                    fb_co_post = 0.0
                else:
                    _, fb_co_post, _ = self._apply_va_ecmo_lv(
                        fb_hr, fb_sv, fb_tpr, fb_co, fb_map,
                        self._last_rap, self._ecmo_arterial_flow_l_min, self._last_lv_inflow,
                    )
                sensed_co = fb_co_post + self._ecmo_arterial_flow_l_min
                sensed_map = clamp(sensed_co * 1000.0 * fb_tpr, 0.0, 300.0)
            else:
                sensed_co = fb_co
                sensed_map = fb_map
            flow_gate = clamp01((sensed_co - 0.22) / (0.45 - 0.22))
            cpr_w_now = self._cpr_active_weight(eff_tpr=fb_tpr, intrinsic_co=fb_co) if self._compressions else 0.0
            if flow_gate > 0.0 and sub_dt > 0.0:
                rmap = clamp((sensed_map - self._stim_map) * self._inv_base_rmap_denom, 0.1, 5.0)
                rmap_target = rmap ** cfg.fb
                if rmap_target != self._rmap_fb:
                    fb_arg = sub_dt * flow_gate
                    fb_cache = self._fb_alpha_cache
                    if fb_cache is not None and fb_cache[0] == fb_arg:
                        alpha_fb = fb_cache[1]
                    else:
                        alpha_fb = -math.expm1(-fb_arg / 5.0)
                        self._fb_alpha_cache = (fb_arg, alpha_fb)
                    self._rmap_fb += (rmap_target - self._rmap_fb) * alpha_fb
            elif cpr_w_now > 0.0 and sub_dt > 0.0 and self._rmap_fb < 1.0:
                # Baroreceptor hypertensive inhibition releases once arterial pressure
                # collapses during arrest CPR without winding up tone above baseline.
                self._rmap_fb += (1.0 - self._rmap_fb) * -math.expm1(-sub_dt * cpr_w_now / 5.0)
            rmap_fb = self._rmap_fb

            # Thermoregulatory vasoconstriction threshold: uses unified ThermalModel threshold
            # when provided by runtime, or standalone anesthetic/opioid fallback otherwise.
            if vasoconstriction_threshold_c is not None:
                vasoconstriction_threshold = float(vasoconstriction_threshold_c)
            else:
                thermo_depth = clamp01(
                    self.ce_sevo
                    + 0.5 * max(0.0, mac_n2o)
                    + cp_prop / 4.0
                    + 0.15 * max(0.0, ce_ketamine) / KETAMINE_MAC_EQUIVALENT
                    + adjunct_etom
                    + 0.40 * adjunct_midaz
                )
                vasoconstriction_threshold = self._compute_vc_threshold(thermo_depth, self.ce_opioid_cv)
            thermo_tpr_mult = self._thermo_tpr_mult(temp_c, vasoconstriction_threshold, sepsis_sev)

            # Turnover equations; inotropy and preload act on output SV only.
            # Terminal anoxia, receptor blockade, severe acidemia, and distributive
            # vasoplegia blunt compensatory vasoconstriction and slow inotropic rebound.
            anoxic_intact = (1.0 - self.myocardial_hypoxia) * (1.0 - self.coronary.energy_failure)
            dex_fb_keep = clamp01(1.0 - cfg.dex_symp_feedback_suppression * dex_symp) if dex_symp > 0.0 else 1.0
            symp_vasc_gate = anoxic_intact * self.acidosis_factor * vasc_reflex_intact * dex_fb_keep
            rmap_fb_eff = 1.0 + (rmap_fb - 1.0) * viability
            tpr_fb = 1.0 + (rmap_fb_eff - 1.0) * symp_vasc_gate if rmap_fb_eff > 1.0 else rmap_fb_eff
            sv_fb = (
                1.0
                + (rmap_fb_eff - 1.0)
                * anoxic_intact
                * sympathetic_sv_response
                * pressor_gain
                * dex_fb_keep
                * as_sv_fb_scale
                if rmap_fb_eff > 1.0
                else rmap_fb_eff
            )
            if co2_symp_drive > 0.0 or co2_direct_vaso > 0.0 or o2_symp_drive > 0.0:
                co2_symp_keep, _, _, raw_chemo_tpr, raw_chemo_hr, chemo_sv_drive = (
                    self._compute_chemoreflex_drives(
                        pao2=pao2,
                        co2_symp_drive=co2_symp_drive,
                        o2_symp_drive=o2_symp_drive,
                        ce_sevo=self.ce_sevo,
                        ce_prop_auton=ce_prop_auton,
                        ce_opioid_cv=self.ce_opioid_cv,
                        eff_tachy_depth=eff_tachy_depth,
                        hypo_tachy_depth=hypo_tachy_depth,
                        etom_occ=max(etom_fast_occ, etom_cv_occ),
                        midaz_symp=midaz_symp,
                        remim_symp=remim_symp,
                        cns_depression=cns_depression,
                        dex_symp=dex_symp,
                        need_co2_keep=(co2_symp_drive > 0.0 or co2_direct_vaso > 0.0),
                    )
                )
                eff_chemo_tpr = 1.0 + raw_chemo_tpr * symp_vasc_gate * viability
                co2_tpr_target = 1.0 / (
                    1.0
                    + co2_direct_vaso
                    + o2_direct_vaso
                    + co2_beta2_scale * (co2_symp_keep * co2_symp_keep)
                )
            else:
                raw_chemo_hr = 0.0
                chemo_sv_drive = 0.0
                eff_chemo_tpr = 1.0
                co2_tpr_target = 1.0
            eff_thermo_tpr = (
                1.0 + (thermo_tpr_mult - 1.0) * symp_vasc_gate * viability
                if thermo_tpr_mult > 1.0
                else 1.0 - (1.0 - thermo_tpr_mult) * viability
            )
            eff_hemorrhage_tpr = (
                1.0 + (hemorrhage_tpr_mult - 1.0) * anoxic_intact * self.acidosis_factor
                if hemorrhage_tpr_mult > 1.0
                else hemorrhage_tpr_mult
            )
            tpr_production = self.kin_tpr * tpr_fb * eff_chemo_tpr * eff_hemorrhage_tpr * eff_thermo_tpr
            d_tpr_tone = tpr_production - cfg.kout * self.tpr_tone
            d_sv_tone = self.kin_sv * sv_fb - cfg.kout * self.sv_tone
            raw_hr_fb = self._hr_feedback(rmap_fb_eff, eff_tachy_depth)
            class4_decompensate = 1.0 - clamp01((vol_deficit - 0.45) / 0.15)
            hr_feedback = (
                1.0 + (raw_hr_fb - 1.0) * anoxic_intact * sympathetic_hr_response * class4_decompensate * dex_fb_keep
                if raw_hr_fb > 1.0
                else raw_hr_fb
            )
            eff_hemorrhage_hr = (
                1.0 + (hemorrhage_hr_mult - 1.0) * anoxic_intact
                if hemorrhage_hr_mult > 1.0
                else hemorrhage_hr_mult
            )
            # Split acute hypovolemic tachycardia into a fast cardiopulmonary-unloading
            # component (tau 25 s, blunted in hypothermia and terminal catecholamine
            # exhaustion over 35-41% blood loss) plus slow endocrine tone.
            if eff_hemorrhage_hr > 1.0:
                hypo_fast_keep = (
                    (1.0 - 0.85 * hypo_tachy_depth)
                    * (1.0 - clamp01((vol_deficit - 0.35) / 0.06))
                )
                fast_share = 0.25 * hypo_fast_keep
                fast_hem_hr_target = fast_share * (eff_hemorrhage_hr - 1.0) * hr_star_now
                slow_hem_hr = 1.0 + (1.0 - fast_share) * (eff_hemorrhage_hr - 1.0)
            else:
                fast_hem_hr_target = 0.0
                slow_hem_hr = eff_hemorrhage_hr
            d_hr_tone = self.kin_hr * hr_feedback * slow_hem_hr - cfg.kout * self.hr_tone

            chemo_hr_boost = raw_chemo_hr * sympathetic_hr_response * viability
            co2_sv_target = (
                1.0
                + chemo_sv_drive
                * self._hf_anemia_reserve
                * anoxic_intact
                * sympathetic_sv_response
                * pressor_gain
                * (1.0 - self.toxic_contractility_loss)
                * viability
                if chemo_sv_drive > 0.0
                else 1.0
            )
            neural_dt = max(eff_sub_dt, sub_dt * (1.0 - viability))
            if neural_dt > 0.0:
                nc = self._fast_neural_cache
                if nc is not None and nc[0] == neural_dt and nc[1] == cfg.tau_hr_fast:
                    alpha_fast_neural, alpha_hem_neural, alpha_co2_sv = nc[2], nc[3], nc[4]
                else:
                    alpha_fast_neural = -math.expm1(-neural_dt / cfg.tau_hr_fast)
                    alpha_hem_neural = -math.expm1(-neural_dt / 25.0)
                    alpha_co2_sv = -math.expm1(-neural_dt / 20.0)
                    self._fast_neural_cache = (
                        neural_dt, cfg.tau_hr_fast, alpha_fast_neural, alpha_hem_neural, alpha_co2_sv,
                    )
            else:
                alpha_fast_neural = alpha_hem_neural = alpha_co2_sv = 0.0
            if eff_sub_dt == neural_dt:
                alpha_fast_circ = alpha_fast_neural
            elif eff_sub_dt > 0.0:
                alpha_fast_circ = -math.expm1(-eff_sub_dt / cfg.tau_hr_fast)
            else:
                alpha_fast_circ = 0.0
            self.smoothed_chemo_hr += (chemo_hr_boost - self.smoothed_chemo_hr) * alpha_fast_neural
            self._co2_sv_factor += (co2_sv_target - self._co2_sv_factor) * alpha_co2_sv
            if co2_tpr_target != self._co2_tpr_factor and sub_dt > 0.0:
                cc = self._co2_tpr_alpha_cache
                if cc is not None and cc[0] == sub_dt and cc[1] == cfg.co2_tpr_tau_s and cc[2] == cfg.co2_tpr_tau_off_s:
                    alpha_co2_on, alpha_co2_off = cc[3], cc[4]
                else:
                    alpha_co2_on = -math.expm1(-sub_dt / cfg.co2_tpr_tau_s)
                    alpha_co2_off = -math.expm1(-sub_dt / cfg.co2_tpr_tau_off_s)
                    self._co2_tpr_alpha_cache = (
                        sub_dt, cfg.co2_tpr_tau_s, cfg.co2_tpr_tau_off_s, alpha_co2_on, alpha_co2_off,
                    )
                alpha_co2_tpr = alpha_co2_on if co2_tpr_target < self._co2_tpr_factor else alpha_co2_off
                self._co2_tpr_factor += (co2_tpr_target - self._co2_tpr_factor) * alpha_co2_tpr
            self.smoothed_baro_hr += (baro_hr - self.smoothed_baro_hr) * alpha_fast_neural
            self.smoothed_baro_vasc += (baro_vasc - self.smoothed_baro_vasc) * alpha_fast_neural
            self.smoothed_epi_hr += (combined_delta_hr - self.smoothed_epi_hr) * alpha_fast_circ
            epi_hr_part = self._epi_chrono_effect * catechol_gain
            self._smoothed_epi_only_hr += (epi_hr_part - self._smoothed_epi_only_hr) * alpha_fast_circ
            self._hemorrhage_fast_hr += (fast_hem_hr_target - self._hemorrhage_fast_hr) * alpha_hem_neural
            self._anemia_hr_boost += (anemia_hr_target - self._anemia_hr_boost) * alpha_hem_neural
            if self._neuraxial_cardioaccel_block > 0.0 or self._neuraxial_vasomotor_frac > 0.0:
                # High-spinal cardioaccelerator loss + preload-sensitive Bezold-Jarisch
                # vagal bradycardia (Pollard 2001); ordinary mid-thoracic unloading only
                # engages Bezold-Jarisch below 60% preload so phenylephrine preload restoration
                # does not cancel pressor baroreflex slowing (Dyer 2009; Stewart 2010).
                high_preload_drop = clamp01((0.72 - self._last_venous_preload) / 0.35)
                bj_preload_drop = clamp01((0.60 - self._last_venous_preload) / 0.30)
                cardio_drop = -10.0 * self._neuraxial_cardioaccel_block * viability * resting_tone
                bb_nx_mult = 1.35 if self._chronic_beta_blocker else 1.0
                vagal_brady = -(
                    34.0 * self._neuraxial_cardioaccel_block * viability * (0.15 + 0.85 * high_preload_drop)
                    + 24.0 * self._neuraxial_vasomotor_frac * (bj_preload_drop ** 1.5)
                ) * (1.0 - vagal) * bb_nx_mult * clamp(self._age_vagal_baroreflex, 0.45, 1.30)
                neuraxial_hr_target = cardio_drop + vagal_brady
            else:
                neuraxial_hr_target = 0.0
            self._neuraxial_hr_effect += (neuraxial_hr_target - self._neuraxial_hr_effect) * alpha_fast_neural

            # Cap maximal sympathetic tones to physiological shock limits and halt
            # slow tone windup during sustained unresuscitated arrest or agonal PEA.
            tone_gate = max(flow_gate, cpr_w_now)
            self.tpr_tone = min(self.tpr_tone + d_tpr_tone * dt_min * tone_gate, 2.3 * self.base_tpr)
            self.sv_tone = min(self.sv_tone + d_sv_tone * dt_min * tone_gate, 2.1 * self.base_sv)
            self.hr_tone = min(self.hr_tone + d_hr_tone * dt_min * tone_gate, 1.85 * self.base_hr)
            if self.tde_sv != 0.0:
                self.tde_sv *= tde_decay

            hr_base_for_state = self._calc_hr()
            computed_state = self._compute_state(
                preload_sv_factor=f_frank_starling,
                sepsis_sev=sepsis_sev,
                anaph_sev=anaph_vaso_sev,
                distributive_tpr_offset=distributive_tpr_offset,
                hr_base=hr_base_for_state,
                _update_stim=True,
                electrically_silent=electrically_silent_now,
            )
            self._last_intrinsic_co = computed_state.intrinsic_co
            self._prev_map = computed_state.perfusion_map
            self._prev_co = computed_state.co
            if sub_dt == 0.0:
                self.renal_perfusion = self._compute_renal_perfusion(
                    computed_state.perfusion_map, computed_state.co, sepsis_sev,
                )
            if on_substep is not None:
                on_substep(sub_dt, computed_state, self._effective_lap_tm())
        if on_substep is not None and self._cached_state is None:
            computed_state = self._compute_state(
                preload_sv_factor=f_frank_starling,
                sepsis_sev=sepsis_sev,
                anaph_sev=anaph_vaso_sev,
                distributive_tpr_offset=distributive_tpr_offset,
                hr_base=hr_base_for_state,
            )
            self._last_intrinsic_co = computed_state.intrinsic_co
            self._prev_map = computed_state.perfusion_map
            self._prev_co = computed_state.co
        assert computed_state is not None
        return computed_state

    def initialize_steady_state(
        self,
        cp_prop: float,
        cp_remi: float,
        ce_nore: float,
        mac_sevo: float = 0.0,
        remifentanil_cp: float | None = None,
        *,
        ce_slow_opioid: float = 0.0,
        pit: float = -2.0,
        peep_cmH2O: float | None = None,
        shivering: float = 0.0,
        paco2: float | None = None,
        pao2: float = 95.0,
        ph: float | None = None,
        temp_c: float | None = None,
        vasoconstriction_threshold_c: float | None = None,
    ) -> HemoState:
        """Seed tone, drug effects, and the baroreflex at fixed concentrations."""
        cp_prop_pos = saturate_nonneg(float(cp_prop), 1e6)
        cn = saturate_nonneg(float(ce_nore), 1e6)
        cp_remi_pos = saturate_nonneg(float(cp_remi), 1e6)
        ce_slow_pos = saturate_nonneg(float(ce_slow_opioid), 1e6)
        mac_sevo_pos = saturate_nonneg(float(mac_sevo), 1e6)
        pit_init = clamp_finite(float(pit), -20.0, 60.0, self.config.pit_0)
        peep_init = (
            clamp_finite(float(peep_cmH2O), 0.0, 50.0, 0.0)
            if (peep_cmH2O is not None and not math.isnan(peep_cmH2O))
            else None
        )
        if vasoconstriction_threshold_c is not None and not math.isfinite(vasoconstriction_threshold_c):
            vasoconstriction_threshold_c = None
        total_opioid_cv = cp_remi_pos + ce_slow_pos
        shiver = clamp_finite(float(shivering), 0.0, 1.0, 0.0)
        self._shiver_level = shiver
        min_bv_init = max(
            BLOOD_VOLUME_MIN + max(0.0, self.extracorporeal_volume_ml),
            max(0.0, self.red_cell_volume_ml) / MAX_HEMATOCRIT,
        )
        if self._vasodil_refill_ml > 0.0:
            max_removable = min(
                max(0.0, self._circulating_blood_volume - self.blood_volume_0),
                max(0.0, self.blood_volume - min_bv_init),
            )
            max_plasma_rem = max(0.0, (self.fluids.active_plasma_l - 1e-3) * 1000.0)
            applied_rem = min(self._vasodil_refill_ml, max_removable, max_plasma_rem)
            self._vasodil_refill_ml = max(0.0, self._vasodil_refill_ml - applied_rem)
            if applied_rem > 0.0:
                self.blood_volume -= applied_rem
                self.fluids.shift_water(-applied_rem, protein_fraction=0.0)
                self._update_hb_conc()
        ce_prop_init = cp_prop_pos * self._prop_cv_potency
        prop_ven_init = clamp01(cp_prop_pos / max(1e-6, self.config.propofol_sympathetic_cp))
        cv_symp_init = clamp01(mac_sevo_pos + max(ce_prop_init / 4.0, prop_ven_init))
        ga_gate_init = clamp01(cv_symp_init / 0.25)
        if ga_gate_init <= 0.0 and self._vasodil_refill_ml > 0.0:
            # Awake steady state has no GA venous capacitance expansion; clear any residual
            # refill tag left over from hypovolemia without removing water below BV0.
            self._vasodil_refill_ml = 0.0
        self._vasodil_ga_gate = ga_gate_init
        state = self._solve_steady_state(
            cp_prop_pos, cp_remi_pos, cn, mac_sevo_pos, remifentanil_cp,
            ce_slow_pos=ce_slow_pos, total_opioid_cv=total_opioid_cv,
            pit_init=pit_init, peep_init=peep_init, shiver=shiver,
            paco2=paco2, pao2=pao2, ph=ph, temp_c=temp_c,
            vasoconstriction_threshold_c=vasoconstriction_threshold_c,
        )
        # _solve_steady_state() resets transient crises (sepsis/anaphylaxis) first.
        if (
            self.config.vol_clearance is None
            and self.config.vasodil_refill_pv_per_mmhg > 0.0
            and not self._cpb_open_drainage
        ):
            if ga_gate_init > 0.0:
                for _ in range(5):
                    vol_def_ml = max(0.0, (self.blood_volume_0 + self._vasodil_unstressed_ml) - self._circulating_blood_volume)
                    alb_now = self.fluids.plasma_albumin_g_l if self.fluids.active_plasma_l > 0.0 else 42.0
                    _, target_ml = _volume_vasodil_refill_target_ml(
                        self, state.perfusion_map, ga_gate_init, alb_now, vol_def_ml,
                    )
                    delta_ml = target_ml - self._vasodil_refill_ml
                    if delta_ml > 0.0:
                        interstitial_avail_ml = max(0.0, (self.systemic_interstitial_l - 6.0) * 1000.0)
                        delta_ml = min(delta_ml, interstitial_avail_ml)
                    elif delta_ml < 0.0:
                        max_rem = min(
                            self._vasodil_refill_ml,
                            max(0.0, self._circulating_blood_volume - self.blood_volume_0),
                            max(0.0, self.blood_volume - min_bv_init),
                            max(0.0, (self.fluids.active_plasma_l - 1e-3) * 1000.0),
                        )
                        delta_ml = -min(-delta_ml, max_rem)
                    if abs(delta_ml) < 0.1:
                        break
                    self._vasodil_refill_ml = max(0.0, self._vasodil_refill_ml + delta_ml)
                    self.blood_volume += delta_ml
                    self.fluids.shift_water(delta_ml, protein_fraction=0.0)
                    self._update_hb_conc()
                    state = self._solve_steady_state(
                        cp_prop_pos, cp_remi_pos, cn, mac_sevo_pos, remifentanil_cp,
                        ce_slow_pos=ce_slow_pos, total_opioid_cv=total_opioid_cv,
                        pit_init=pit_init, peep_init=peep_init, shiver=shiver,
                        paco2=paco2, pao2=pao2, ph=ph, temp_c=temp_c,
                        vasoconstriction_threshold_c=vasoconstriction_threshold_c,
                    )
        self.renal_perfusion = self._compute_renal_perfusion(
            state.perfusion_map, state.co, clamp01(self._sepsis_severity),
        )
        self._baro_setpoint = state.map
        return state

    def _solve_steady_state(
        self,
        cp_prop_pos: float,
        cp_remi_pos: float,
        cn: float,
        mac_sevo_pos: float,
        remifentanil_cp: float | None,
        *,
        ce_slow_pos: float,
        total_opioid_cv: float,
        pit_init: float,
        peep_init: float | None,
        shiver: float,
        paco2: float | None,
        pao2: float,
        ph: float | None,
        temp_c: float | None,
        vasoconstriction_threshold_c: float | None,
    ) -> HemoState:
        """Solve one fixed-point hemodynamic steady state for the current blood volume."""
        self._reset_transient_effects()
        init_blockade = self._default_blockade
        self._beta_occupancy = init_blockade.beta_occ
        remi_vagal_raw = (
            cp_remi_pos
            if remifentanil_cp is None
            else saturate_nonneg(float(remifentanil_cp), 1e6)
        )
        self.ce_remi_vagal = remi_vagal_raw
        self._ce_opioid_vagal = self.ce_remi_vagal + self.config.slow_opioid_vagal_share * ce_slow_pos
        self._prop_symp_venous_depth = clamp01(cp_prop_pos / self.config.propofol_sympathetic_cp)
        self._sympathetic_venous_depth = self._prop_symp_venous_depth
        pao2_init = clamp_finite(float(pao2), 0.0, 1000.0, 95.0)
        ph_init = (
            clamp_finite(float(ph), 6.2, 8.0, self.patient.pregnancy.ph)
            if ph is not None
            else self.patient.pregnancy.ph
        )
        self._set_acid_base_factors(ph_init)
        self._hpv_keep_factor = max(
            0.25,
            1.0 - (0.60 * hill_function(mac_sevo_pos, 1.80, 3.0) if mac_sevo_pos > 0.0 else 0.0),
        )
        paco2_pvr_init = float(paco2) if (paco2 is not None and math.isfinite(paco2)) else self._paco2_set
        self._co2_pvr_factor = self._compute_co2_pvr_factor(paco2_pvr_init)
        self.effective_magnesium = self.fluids.concentration("magnesium")
        ce_prop = cp_prop_pos * self._prop_cv_potency
        self._ce_prop_auton = self._ce_prop_baro = cp_prop_pos
        self._update_anesthetic_factors(ce_prop, total_opioid_cv, mac_sevo_pos)
        anesthetic_depth = clamp01(mac_sevo_pos + ce_prop / 4.0)
        self._nore_anesthetic_depth = anesthetic_depth
        if self._chronic_acei_arb and anesthetic_depth > 0.0:
            self._last_acei_anest_gate = anesthetic_depth
            self._acei_venous_pool_frac = 0.045 * anesthetic_depth
            self._drug_tpr *= max(0.55, 1.0 - 0.16 * anesthetic_depth)
        else:
            self._last_acei_anest_gate = 0.0
            self._acei_venous_pool_frac = 0.0
        self._rv_ischemia = 0.0
        prop_tachy_depth = (
            hill_function(ce_prop, self.config.prop_tachy_c50, self.config.prop_tachy_gamma)
            if ce_prop > 0.0
            else 0.0
        )
        tachycardia_depth = clamp01(mac_sevo_pos + prop_tachy_depth + total_opioid_cv / self.config.opioid_reflex_ce)
        # Venous return at the drug's stressed volume, relative to the reference
        # that keeps Su's response, sets the steady-state preload before evaluating NE.
        self._update_venous_drug_effects(
            ce_prop, 0.0, 1.0, cn, nore_scale=self.acidosis_factor / init_blockade.alpha_dr,
        )
        self._last_mcfp = self._calc_stressed_volume() / self.cv
        init_nore_preload_reserve, init_nore_basal_reserve = self._nore_preload_reserves()
        nore_delta_hr, nore_sv_factor, nore_svr_factor = self._calc_nore_effects(
            cn,
            beta1_dr=init_blockade.beta1_dr,
            alpha_dr=init_blockade.alpha_dr,
            anesthetic_depth=anesthetic_depth,
            nore_scale=self.acidosis_factor,
            preload_reserve=init_nore_preload_reserve,
            basal_preload_reserve=init_nore_basal_reserve,
        )

        self.f_preload_pit = self._pit_preload_factor(pit_init)
        self._rv_pit_preload = self.f_preload_pit
        self._lv_pit_preload = self.f_preload_pit
        if ph is not None and math.isfinite(ph):
            self.sync_electrolyte_effects(ph_init)
        base_pvr_init = self._calc_base_pvr_factor(pao2_init, peep_init)

        def flow_factor(
            mcfp: float, pit_val: float | None = None, *, mcfp_add: float = 0.0,
        ) -> tuple[float, float]:
            rap = self.config.rap_baseline * min(1.0, mcfp / self.mcfp_0)
            if pit_val is not None:
                pit_gate = clamp01((pit_val - 2.0) / 3.0)
                raw_keep = clamp01((mcfp - pit_val) / max(1.0, 0.35 * mcfp)) if pit_val > 0.65 * mcfp else 1.0
                s_keep = 1.0 - pit_gate * (1.0 - raw_keep)
            else:
                s_keep = 1.0
            delta_p = max(0.0, mcfp + mcfp_add - rap) * s_keep
            return delta_p / self.venous_return_resistance * self._inv_base_co_l_min, s_keep

        shiver_hr, shiver_sv_factor, shiver_svr_factor = self._shivering_drive(
            shiver, init_blockade.sympathetic_hr_response, init_blockade.beta_response,
        )
        base_temp = (
            float(temp_c)
            if (temp_c is not None and math.isfinite(temp_c))
            else self.patient.baseline_temp
        )
        hypo_tachy_init = clamp01((32.0 - base_temp) / 6.0)
        eff_tachy_depth = max(tachycardia_depth, hypo_tachy_init)
        paco2_init = float(paco2) if (paco2 is not None and math.isfinite(paco2)) else self._paco2_set
        d_co2_init = max(0.0, paco2_init - self._paco2_set)
        d_o2_init = max(0.0, 78.0 - pao2_init)
        o2_symp_init = hill_function(d_o2_init, 26.0, 2.2) if d_o2_init > 0.0 else 0.0
        co2_symp_drive = (
            hill_function(d_co2_init, self.config.paco2_symp_c50, self.config.paco2_symp_gamma)
            if d_co2_init > 0.0
            else 0.0
        )
        co2_vaso_drive = (
            hill_function(d_co2_init, self.config.paco2_vaso_c50, self.config.paco2_vaso_gamma)
            if d_co2_init > 0.0
            else 0.0
        )
        co2_symp_keep, _, _, raw_chemo_tpr, raw_chemo_hr, raw_chemo_sv = (
            self._compute_chemoreflex_drives(
                pao2=pao2_init,
                co2_symp_drive=co2_symp_drive,
                o2_symp_drive=o2_symp_init,
                ce_sevo=mac_sevo_pos,
                ce_prop_auton=ce_prop,
                ce_opioid_cv=total_opioid_cv,
                eff_tachy_depth=eff_tachy_depth,
                hypo_tachy_depth=hypo_tachy_init,
                need_co2_keep=(d_co2_init > 0.0),
            )
        )
        init_symp_hr = init_blockade.sympathetic_hr_response
        init_chemo_hr = raw_chemo_hr * init_symp_hr
        init_chemo_tpr = 1.0 + raw_chemo_tpr
        init_co2_sv = 1.0 + raw_chemo_sv * self._hf_anemia_reserve * init_blockade.beta_response
        init_co2_tpr = 1.0 / (
            1.0
            + (
                self.config.k_tpr_co2 * (0.55 + 0.45 * self._hf_beta_sv) * co2_vaso_drive
                + self.config.k_tpr_co2_beta2
                * hill_function(d_co2_init, self.config.paco2_beta2_c50, self.config.paco2_beta2_gamma)
                * (1.0 / init_blockade.beta2_dr)
                * (co2_symp_keep * co2_symp_keep)
                if d_co2_init > 0.0
                else 0.0
            )
            + self.config.k_tpr_o2_vaso * o2_symp_init
        )
        self._co2_sv_factor = init_co2_sv
        self._co2_tpr_factor = init_co2_tpr
        acidosis_efficacy = 1.0 - 0.50 * (1.0 - self.acidosis_factor)
        eff_nore_hr = nore_delta_hr * acidosis_efficacy
        eff_nore_sv = 1.0 + (nore_sv_factor - 1.0) * acidosis_efficacy
        sat_nore_svr = 1.0 + (_drug_saturate_alpha_svr(nore_svr_factor) - 1.0) * acidosis_efficacy
        init_pressor_svr = (
            _drug_saturate_total_pressor_svr(
                sat_nore_svr,
                self.config.total_pressor_svr_knee,
                self.config.total_pressor_svr_cap,
            )
            if sat_nore_svr > self.config.total_pressor_svr_knee
            else sat_nore_svr
        )
        init_epi_hr = eff_nore_hr + shiver_hr + self._hyperthermia_hr_add(base_temp)
        init_delta_hr = init_epi_hr + init_chemo_hr
        init_non_phenyl_sv = eff_nore_sv * shiver_sv_factor
        init_nore_exo_gate = clamp01(
            (cn - 1.35 * self._basal_nore_ce) / max(0.05, 0.30 * self._basal_nore_ce)
        )
        init_ne_ex = (
            init_nore_exo_gate * max(0.0, nore_svr_factor - 1.0)
            if init_nore_exo_gate > 0.0
            else 0.0
        )
        init_nore_afterload = (
            0.90 * math.tanh(init_ne_ex * acidosis_efficacy / 0.90)
            if init_ne_ex > 0.0
            else 0.0
        )
        raw_init_ne_gain = init_ne_ex * acidosis_efficacy
        sat_nore_excess = max(0.0, sat_nore_svr - 1.0)
        init_nore_svr = 1.0 + min(raw_init_ne_gain, sat_nore_excess)
        init_ne_pvr_gain = 0.15 if self._pulmonary_hypertension else 0.20
        init_pvr_cap = 0.80 if self._pulmonary_hypertension else 0.45
        self._alpha_pvr_factor = 1.0 + min(init_pvr_cap, max(0.0, init_nore_svr - 1.0) * init_ne_pvr_gain)
        pvr_factor = self._calc_pvr_factor(pao2_init, peep_init)
        init_nore_al_eff = (
            self._nore_afterload_gain
            * (
                self.config.nore_awake_afterload_share
                + (1.0 - self.config.nore_awake_afterload_share) * anesthetic_depth
            )
            * (1.0 - 0.75 * init_nore_preload_reserve)
        )
        init_sv_factor = init_non_phenyl_sv / (1.0 + init_nore_al_eff * init_nore_afterload)
        self._reset_position_levels()
        pos_hr_init = self._position_hr_add(init_symp_hr, eff_tachy_depth)
        init_epi_hr += pos_hr_init
        init_delta_hr += pos_hr_init
        init_ortho_svr_add = self._position_svr_add()
        init_svr_factor = init_pressor_svr * shiver_svr_factor + init_ortho_svr_add
        self._pulm_reference_factor, _ = flow_factor(self._venous_reference_mcfp)
        trend_init_add = self._trend_mcfp_add(self._last_mcfp)
        if trend_init_add > 0.0:
            trend_init_add *= clamp01(self._last_mcfp / 2.0)
        vr_flow_init, starling_keep_init = flow_factor(
            self._last_mcfp, pit_init, mcfp_add=trend_init_add,
        )
        vr_flow_init /= self._position_rvr_factor()
        vr_rap_init = self.config.rap_baseline * min(1.0, self._last_mcfp / self.mcfp_0)
        self._pulm_flow_factor, eff_pvr_init, rap_tm_init, rap_init, rv_overload_init, _ = (
            self._calc_rv_pulmonary_outflow(
                vr_flow_init, vr_rap_init, self._last_mcfp, pit_init,
                self.f_preload_pit, pvr_factor, base_pvr_init, clamp(init_non_phenyl_sv, 0.7, 1.5),
            )
        )
        self._last_eff_pvr = eff_pvr_init
        self._last_ph_rel_pvr = (
            eff_pvr_init / self._ph_base_pvr_factor
            if self._pulmonary_hypertension
            else eff_pvr_init
        )
        self._last_rv_overload_keep = rv_overload_init
        self._last_starling_keep = starling_keep_init
        self._last_venous_preload = self._pulm_flow_factor / self._pulm_reference_factor * self._position_preload
        f_preload = self._last_venous_preload * self.f_preload_pit
        preload_sv = self._frank_starling(f_preload)
        self._last_lv_emptying = clamp(max(1.0, init_sv_factor), 1.0, 1.8)
        lap_preload = (
            f_preload / (1.0 + 0.40 * (self._last_lv_emptying - 1.0))
            if self.patient.heart_failure != "none" and self._last_lv_emptying > 1.0
            else f_preload
        )
        last_lap_tm, last_lap = self._project_lap(lap_preload, pit_init)
        self._last_lap_tm = last_lap_tm
        self._last_lap = last_lap
        self._last_pit = pit_init
        self._cpr_pit_smooth = self.config.pit_0
        self._last_rap_tm = rap_tm_init
        self._last_rap = rap_init
        self._last_pvr = self.config.pvr_wood_baseline * pvr_factor
        lap_base_init = max(last_lap_tm, last_lap)
        q_pa_init = max(0.0, self.base_co_l_min * self._pulm_flow_factor / max(0.1, self._pulm_reference_factor))
        self._last_mpap_mmhg = self._estimate_mpap_mmhg(lap_base_init, q_pa_init, rap_init)
        lap_factor = (
            1.0 - 0.22 * clamp01((last_lap_tm - 30.0) / 18.0)
            if self.patient.heart_failure != "none" and last_lap_tm > 30.0
            else 1.0
        )

        init_hct = self.get_hematocrit()
        self._arterial_hct = self._last_central_hct = init_hct
        self._arterial_hb_conc = self._last_central_hb_conc = self.hb_conc
        eff_pbv_init = self.patient_blood_volume - self._vasodil_unstressed_ml
        normo_gate_init = clamp01((eff_pbv_init / max(1.0, self.blood_volume_0) - 0.80) / 0.15)
        init_hct_drop = clamp01((self._hct_ref - init_hct) / 0.12) * normo_gate_init * self._hf_anemia_reserve
        init_hb_drop = clamp01((self._hb_ref - self.hb_conc) / 4.0) * normo_gate_init * self._hf_anemia_reserve
        self._hct_viscosity_tpr = self._effective_hct_viscosity_tpr(init_hct, base_temp, hct_drop=init_hct_drop)
        init_anemia_sv = 1.0 + 0.55 * init_hct_drop
        self._anemia_sv_factor = init_anemia_sv
        anemia_hr_target = 22.0 * init_hb_drop * (1.0 - 0.85 * anesthetic_depth) * init_symp_hr
        self._anemia_hr_boost = anemia_hr_target
        init_delta_hr += anemia_hr_target
        hypo_hr, hypo_sv = self._hypothermia_factors(base_temp)
        if vasoconstriction_threshold_c is not None and math.isfinite(vasoconstriction_threshold_c):
            vasoconstriction_threshold = float(vasoconstriction_threshold_c)
        else:
            thermo_depth = clamp01(mac_sevo_pos + cp_prop_pos / 4.0)
            vasoconstriction_threshold = self._compute_vc_threshold(thermo_depth, total_opioid_cv)
        thermo_tpr_mult = self._thermo_tpr_mult(base_temp, vasoconstriction_threshold)
        coronary_keep = 1.0 - 0.50 * self.coronary.ischemia

        tpr_floor = self._tpr_floor
        init_visc = self._hct_viscosity_tpr
        init_ca_sv = self._ca_sv_factor
        init_ca_tpr = self._ca_tpr_factor
        init_acid_sv = self.acidosis_factor
        init_acid_vaso = self._acidosis_vasodilation * self._alkalosis_vasodilation
        eff_chemo_tpr = 1.0 + (init_chemo_tpr - 1.0) * init_acid_sv
        eff_thermo_tpr = (
            1.0 + (thermo_tpr_mult - 1.0) * init_acid_sv
            if thermo_tpr_mult > 1.0
            else thermo_tpr_mult
        )

        init_rhythm = self._rhythm_type
        use_rhythm_mod = init_rhythm is not RhythmType.SINUS and init_rhythm not in PULSELESS_RHYTHMS
        init_beta_hr_ref = (
            max(self.config.beta_block_hr_ref, self.base_hr)
            if self._chronic_beta_blocker
            else self.config.beta_block_hr_ref
        )
        init_symp_sv = init_blockade.beta_response * (0.25 if self._aortic_stenosis else 1.0)

        def residual(z):
            z_fb = max(0.1, z) ** self.config.fb
            raw_hr_fb_z = self._hr_feedback(z_fb, eff_tachy_depth)
            hr_fb_z = (
                1.0 + (raw_hr_fb_z - 1.0) * init_symp_hr
                if raw_hr_fb_z > 1.0
                else raw_hr_fb_z
            )
            hr_tone_z = min(self.base_hr * hr_fb_z, 1.85 * self.base_hr)
            hr_star_z = hr_tone_z * self._drug_hr
            beta_hr_z = (
                self.config.beta_block_hr_excess
                * max(0.0, hr_star_z - init_beta_hr_ref)
                * init_blockade.beta_occ
                * self._age_chronotropy
            )
            sinus_z = self._clamp_sinus_hr(hr_star_z + init_delta_hr - beta_hr_z)
            hr_z = (self._rhythm_rate(sinus_z) if use_rhythm_mod else sinus_z) * hypo_hr
            tpr_fb_z = 1.0 + (z_fb - 1.0) * init_acid_sv if z_fb > 1.0 else z_fb
            tpr_tone_z = min(self.base_tpr * tpr_fb_z * eff_chemo_tpr * eff_thermo_tpr, 2.3 * self.base_tpr)
            endogenous_tpr_z = tpr_tone_z * self._drug_tpr * init_co2_tpr * init_visc * init_acid_vaso
            vaso_tpr_z = self.base_tpr * (init_svr_factor - 1.0)
            vasc_pre_rescue_z = max(tpr_floor, endogenous_tpr_z + min(0.0, vaso_tpr_z)) + max(0.0, vaso_tpr_z)
            tpr_z = max(tpr_floor, vasc_pre_rescue_z * init_ca_tpr)
            sv_fb_z = 1.0 + (z_fb - 1.0) * init_symp_sv if z_fb > 1.0 else z_fb
            sv_tone_z = min(self.base_sv * sv_fb_z, 2.1 * self.base_sv)
            sv_z = (
                sv_tone_z
                * self._drug_sv
                * self._hr_sv_factor(hr_z)
                * init_sv_factor
                * init_anemia_sv
                * init_ca_sv
                * init_co2_sv
                * preload_sv
                * lap_factor
                * hypo_sv
                * coronary_keep
                * init_acid_sv
            )
            if use_rhythm_mod:
                sv_z *= self._rhythm_sv_factor(hr_z)
            sv_z = self._apply_afterload_coupling(
                sv_z, tpr_z, hr_z, init_non_phenyl_sv,
                nore_svr_factor=init_nore_svr,
                beta_occupancy=init_blockade.beta_occ,
                acute_beta_occupancy=0.0,
            )
            sv_z = self._cap_sv_by_venous_return(sv_z, tpr_z, hr_z, init_sv_factor)
            return hr_z * sv_z * tpr_z * self._inv_base_rmap_denom - z

        if preload_sv <= 0.0:
            z_ss = 0.01
        else:
            f_lo = residual(0.01)
            f_hi = residual(5.0)
            if f_lo <= 0.0:
                z_ss = 0.01
            elif f_hi >= 0.0:
                z_ss = 5.0
            else:
                try:
                    z_ss = brentq(residual, 0.01, 5.0)
                except (ValueError, RuntimeError) as exc:
                    raise RuntimeError("Unable to solve hemodynamic steady state") from exc

        z_fb = max(0.1, z_ss) ** self.config.fb
        raw_hr_fb_ss = self._hr_feedback(z_fb, eff_tachy_depth)
        hr_fb_ss = (
            1.0 + (raw_hr_fb_ss - 1.0) * init_symp_hr
            if raw_hr_fb_ss > 1.0
            else raw_hr_fb_ss
        )
        tpr_fb_ss = 1.0 + (z_fb - 1.0) * init_acid_sv if z_fb > 1.0 else z_fb
        sv_fb_ss = 1.0 + (z_fb - 1.0) * init_symp_sv if z_fb > 1.0 else z_fb
        self._rmap_fb = z_fb
        self.hr_tone = min(self.base_hr * hr_fb_ss, 1.85 * self.base_hr)
        self.sv_tone = min(self.base_sv * sv_fb_ss, 2.1 * self.base_sv)
        self.tpr_tone = min(self.base_tpr * tpr_fb_ss * eff_chemo_tpr * eff_thermo_tpr, 2.3 * self.base_tpr)
        hr_star_ss = self.hr_tone * self._drug_hr
        beta_hr_ss = (
            self.config.beta_block_hr_excess
            * max(0.0, hr_star_ss - init_beta_hr_ref)
            * init_blockade.beta_occ
            * self._age_chronotropy
        )
        self.ce_prop_cv = cp_prop_pos
        self._ce_remi_cv = cp_remi_pos
        self.ce_opioid_cv = total_opioid_cv
        self.ce_sevo = mac_sevo_pos
        self.ce_etom_cv = 0.0

        self._adrenergic_chrono = max(0.0, eff_nore_hr)
        self.smoothed_chemo_hr = init_chemo_hr
        self.smoothed_baro_hr = self.smoothed_baro_vasc = 0.0
        self._unstim_rate = self._unstim_rate_unloaded = 0.0
        self.smoothed_epi_hr = init_epi_hr - beta_hr_ss
        self.vasopressor_sv_factor = init_sv_factor
        self._nore_svr_factor = init_nore_svr
        self._alpha_pulse_factor = 1.0 + self.config.nore_pulse_stiffening_gain * init_nore_afterload
        self._non_phenyl_sv_factor = init_non_phenyl_sv
        self.delta_tpr_vasopressors = self.base_tpr * (init_svr_factor - 1.0)

        self.invalidate_state_cache()
        return self.step(
            0.0, cp_prop_pos, cp_remi_pos, cn, pit_init, paco2_init, pao2_init, 0, 0, 0,
            mac_sevo=mac_sevo_pos, remifentanil_cp=remi_vagal_raw,
            ce_slow_opioid=ce_slow_pos,
            temp_c=base_temp, peep_cmH2O=peep_init, ph=ph_init,
            shivering=shiver,
            vasoconstriction_threshold_c=vasoconstriction_threshold_c,
        )
