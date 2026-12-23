import math
from dataclasses import dataclass

from anasim.core.constants import RR_APNEA_THRESHOLD, TEMP_METABOLIC_COEFFICIENT, VT_MIN
from anasim.core.utils import (
    clamp,
    clamp01,
    clamp_finite,
    hill_function,
    saturate_nonneg,
)
from anasim.patient.conditions import SURGICAL_SITE_CLOSURE
from anasim.patient.patient import Patient
from anasim.patient.pd.nmba import ROCURONIUM_T1_EC50

from .blood_chemistry import (
    _PLASMA_CO2_SOLUBILITY,
    MOLAR_GAS_VOLUME_STPD_L_MMOL,
    BloodChemistry,
    extracellular_contents,
    extracellular_nonbicarbonate_ceiling,
    plasma_bicarbonate,
    standard_base_excess,
    step_fraction,
)
from .blood_gas_math import (
    O2_EXP_DECAY as _O2_EXP_DECAY,
)
from .blood_gas_math import (
    O2_PER_HB as _O2_PER_HB,
)
from .blood_gas_math import (
    O2_SOLUBILITY as _O2_SOLUBILITY,
)
from .blood_gas_math import (
    _bohr_shift_update as _blood_bohr_shift_update,
)
from .blood_gas_math import (
    acid_base_p50 as _blood_acid_base_p50,
)
from .blood_gas_math import (
    oxygen_content as _blood_oxygen_content,
)
from .blood_gas_math import (
    po2_and_sat_from_content as _blood_po2_and_sat_from_content,
)
from .blood_gas_math import (
    resolve_blood_contents as _blood_resolve_contents,
)
from .blood_gas_math import (
    saturation_at_p50 as _blood_saturation_at_p50,
)
from .blood_gas_math import (
    saturation_gradient as _blood_saturation_gradient,
)
from .blood_gas_math import (
    temperature_o2_solubility as _blood_temperature_o2_solubility,
)
from .blood_gas_math import (
    temperature_p50 as _blood_temperature_p50,
)
from .blood_gas_math import (
    temperature_pco2_scale as _blood_temperature_pco2_scale,
)
from .fluid_balance import (
    STORED_BLOOD_PCO2,
    STORED_BLOOD_PH,
    STORED_BLOOD_SO2,
    FluidBalance,
)
from .gas_transport import GasTransport, TransportPlan
from .hemo_config import HemodynamicConfig
from .plasma_buffers import PlasmaBuffers, buffer_bases

_HB_G_DL_PER_MMOL_L = 1.61145  # Heme monomer, 16.1145 g/mmol.
_CO2_L_PER_MMOL = MOLAR_GAS_VOLUME_STPD_L_MMOL  # STPD.


@dataclass(slots=True)
class _LowVQUnit:
    ratio: float
    share: float = 0.0  # Fraction of nonshunted pulmonary blood flow.
    po2: float = 40.0  # Previous solution, mmHg.


@dataclass(slots=True)
class RespState:
    """Respiratory outputs. Gas tensions in mmHg, EtO2 in %, VT in mL, MV and VA in L/min."""

    rr: float = 12.0
    vt: float = 500.0
    mv: float = 6.0
    va: float = 4.0
    apnea: bool = False
    p_alveolar_co2: float = 40.0
    pa_co2: float = 40.0
    pa_co2_37: float = 40.0
    etco2: float = 40.0
    eto2: float = 14.0
    p_alveolar_o2: float = 100.0
    p_arterial_o2: float = 95.0
    sao2: float = 98.0  # %
    ph: float = 7.4  # In-vivo blood gas values at patient temperature.
    ph_37: float = 7.4  # 37 °C alpha-stat arterial pH.
    hco3: float = 24.5  # Plasma bicarbonate, mmol/L.
    base_excess: float = 0.0  # Standard (extracellular) base excess, mmol/L.
    pv_co2: float = 46.0
    pv_o2: float = 40.0
    venous_ph: float = 7.36
    venous_ph_37: float = 7.36
    drive_central: float = 1.0
    muscle_factor: float = 1.0
    effort_rr: float = 12.0
    effort_vt: float = 500.0
    neural_rr: float = 12.0
    neural_vt: float = 500.0


@dataclass(slots=True)
class PassiveExchangeTerms:
    """Shared passive FRC-change, apneic-inflow, and gas-washout terms for one step."""

    volume_change_l: float
    exhaled_vc_btps_l: float
    deficit_before_refill_l: float
    deficit_after_refill_l: float
    gas_vol_l: float
    apneic_inflow_stpd_l_min: float
    refill_stpd_l_min: float
    agent_inflow_stpd_l_min: float
    washout_stpd_l: float
    passive_o2_btps_l_min: float
    companion_btps_l_min: float
    passive_stpd_l_min: float
    remaining_flow_limit: float | None = None


class RespiratoryModel:
    """Ventilatory control, anesthetic respiratory depression, and CO2 and O2 exchange."""

    # Under anesthesia the apneic threshold is 4-5 mmHg below resting PaCO2,
    # independent of agent and depth (Hickey 1971); above resting 50 mmHg it
    # softens so propofol induction apnea duration matches Claeys 1988.
    # Wakefulness drive washes out over ~12 s after cortical LOC (Taylor 1986;
    # Goodman 1987; Blouin 1991).
    APNEIC_GAP = 4.5  # mmHg
    APNEIC_RESTING_KNEE = 50.0  # mmHg
    APNEIC_RESTING_SPAN = 3.0  # mmHg (soft ceiling ~53 mmHg -> threshold ~48.5 mmHg)
    WAKEFULNESS_TAU_S = 12.0  # s; brainstem wakefulness-drive washout lag
    LOW_VQ_RATIO = 0.05  # Age, airway closure, and bronchospasm; fitted to Gunnarsson 1991
    COPD_VQ_RATIO = 0.1  # Low V/Q mode in COPD (Wagner 1977, Figs. 3-4)
    LOW_VQ_AIRWAY = 0.2  # Linear base term for airway V/Q mismatch (0.30 on room air at full mismatch, PaO2 ~54 mmHg at age 40)
    RESTING_PCO2_MAX = 100.0  # mmHg; search ceiling for the anesthetized resting PaCO2
    RESTING_PCO2_INTERVAL_S = 1.0  # Drug effects change slowly; recompute the threshold this often
    AWAKE_HYPOCAPNIC_GAIN = 0.2  # Fraction of HCVR; nonlinear depth response, a teaching estimate
    RATE_CO2_GAP = 5.0  # mmHg above the set point before hypercapnia raises frequency
    CO2_CONTROLLER_TAU_S = 150.0  # Olofsen 2010, 2.5 min
    # Fast-opioid hypercapnic slope depression and separate fentanyl respiratory transfer:
    # Babenco 2000 (0.5 mcg/kg remi cuts CO2 slope 73%, VE50 53% mostly via VT with brief 1-min RR dip),
    # Gelberg 2012 (fentanyl 1 mcg/kg ~ remifentanil 0.47 mcg/kg at 5.0 vs 2.9 min),
    # Yassen 2007a (fentanyl respiratory EC50 1.14 ng/mL, saturating mu-opioid curve),
    # Ferguson and Drummond 2006 (0.5 mcg/kg fentanyl under sevoflurane slows RR -42% while raising VT +12%),
    # and Naguib 2005 (n=20 control arm; fentanyl 2 mcg/kg + propofol 2 mg/kg apnea 2.7 ± 1.2 min mean ± SD from LOC).
    REMI_SLOPE_TAU_S = 115.0
    FENTANYL_RESP_TAU_S = 35.0
    FENTANYL_RESP_POTENCY = 1.45
    FENTANYL_SHIFT_MAX = 1.90
    FENTANYL_SHIFT_C50 = 3.0  # ng/mL awake; scaled by propofol synergy remi_c50_ratio
    OPIOID_SLOPE_C50 = 0.62  # ng/mL remifentanil-equivalent
    OPIOID_SLOPE_GAMMA = 1.45
    OPIOID_SLOPE_FLOOR = 0.14
    # O2 extraction at which consumption starts to depend on delivery, in septic
    # and nonseptic patients alike (Ronco 1993).
    CRITICAL_EXTRACTION = 0.6
    # Lung tissue uses about 5% of whole-body O2 (Loer 1997). It takes O2 from
    # alveolar gas, so its metabolism continues without pulmonary flow.
    LUNG_TISSUE_FRACTION = 0.05
    CO2_RESPONSE_EXPONENT = 4.37  # Bouillon 2004b nonlinear CO2 response.
    MAX_ALVEOLAR_DRIVE = 12.0  # Bound demand above the nonlinear response at PCO2 70.
    RR_MAX = 60.0  # breaths/min; physiological ceiling on adult tachypnea.
    # Nieuwenhuijs 2000: acute hypoxic drive followed by ventilatory decline.
    HYPOXIC_GAIN = 0.10  # Fraction of alveolar demand per percentage-point desaturation
    HYPOXIC_TAU_S = 5.0  # Fast response timing is a simulator approximation.
    OPIOID_OVERDOSE_THRESHOLD = 0.35  # Below this controller fraction, CO2 slope flattens
    HYPOXIC_DECLINE_DELAY_S = 180.0
    HYPOXIC_DECLINE_TAU_S = 180.0
    HYPOXIC_RECOVERY_TAU_S = 1200.0  # Estimated; decline persists beyond 2 min of normoxia.
    # Acute somatic/surgical nociception adds chemoreflex-independent tonic ventilatory
    # drive and shifts the CO2 response leftward (Borgbjerg 1996; Sarton 1997; Eger 1972).
    NOCICEPTIVE_DRIVE_TAU_S = 15.0

    def __init__(self, patient: Patient):
        self.patient = patient
        self.baseline_hb = patient.baseline_hb
        # Baseline CO for perfusion effects; the engine sets the hemodynamic model's value.
        self.baseline_co_l_min = HemodynamicConfig().cardiac_index * patient.bsa * patient.cardiac_output_factor

        # Bouillon 2004b respiratory concentration-response curve, using its
        # own effect site (equilibration half-time 2.6 min).
        self.c50_prop = 1.33
        self.gamma_prop = 1.68
        # Olofsen 2010: a linear opioid shift allows apnea at finite Ce.
        self.c50_remi = 1.6
        self.gamma_remi = 1.0  # Used by the separate shivering response.
        self._opioid_drive_fraction = 1.0
        self._remi_eff = 0.0
        self._fent_eff = 0.0
        self._fent_shift = 0.0
        self._apneic_unconscious = 0.0
        self._ventilatory_drive = 1.0
        self._metabolic_compensation = 1.0
        self._central_drive_fraction = 1.0
        self._hypoxic_drive = 0.0
        self._hypoxic_exposure_s = 0.0
        self._hypoxic_decline = 0.0
        self._nociceptive_drive = 0.0
        # Olofsen's low-dose propofol background reduces opioid-controller gain
        # to 0.46. Interpolation to other concentrations is a transfer assumption.
        prop_keep_at_one = 1.0 - hill_function(1.0, self.c50_prop, self.gamma_prop)
        self.prop_co2_gain_exponent = math.log(0.46) / math.log(prop_keep_at_one)

        # Sevoflurane barely changes resting VE or the CO2 response at 0.1 MAC
        # (Pandit 1999) and depresses them at 1.1-1.4 MAC with PaCO2 ~55 mmHg at
        # 1.4 MAC (Doi and Ikeda 1987).
        self.c50_sevo_mac = 1.02
        self.gamma_sevo = 2.6

        # Rocuronium at the central (diaphragm and larynx) effect site. These
        # muscles need about 1.8x the adductor pollicis concentration for the
        # same twitch depression (Cantineau 1994a; Plaud 1995).
        self.c50_nmba = 1.8 * ROCURONIUM_T1_EC50
        self.gamma_nmba = 3.0

        # Awake chemoreflex calibration (Nieuwenhuijs 2000; Nieuwenhuijs 2001;
        # Pandit 1999). Age curves are calibrated to García-Río 2007 and Poulin
        # 1993; other protocols show equal hypoxic and CO2 declines (Peterson
        # 1981) or rising hypoxic responses in older men (Lhuissier 2012).
        self.hcvr_slope_baseline = 2.2 * (1.0 - 0.22 * clamp01((patient.age - 60.0) / 15.0))
        self.hypoxic_gain = self.HYPOXIC_GAIN * (1.0 - 0.60 * clamp01((patient.age - 62.0) / 13.0))
        self.paco2_setpoint = patient.pregnancy.paco2
        self.rq = 0.8

        # Resting VO2 3.6 mL/kg/min at 70 kg, scaled with weight^0.75.
        self.vco2 = 3.6 * 70.0 * (patient.weight / 70.0) ** 0.75 * self.rq * patient.pregnancy.metabolism  # mL/min
        self.frc = patient.functional_residual_capacity()
        # COPD hyperinflation traps poorly communicating gas; rapidly exchangeable
        # alveolar reserve does not double with emphysema severity.
        self._exchangeable_frc_fraction = (
            (1.0 - 0.15 * patient.copd_severity) / (1.0 + patient.copd_severity)
        )
        self.shunt_fraction = 0.0
        self.oxygen_supply_fraction = 1.0  # Share of O2 demand met
        self.oxygen_deficit_l = 0.0  # Unmet O2 demand awaiting the lactate update, STPD L.
        # Gas absorbed behind a closed airway, STPD L. Opening the airway
        # passively refills this deficit (Laviola 2020).
        self._apneic_gas_deficit_l = 0.0
        self._pending_mech_absorption_btps_l = 0.0
        self._parked_circuit_vol_l = 0.0
        self._parked_circuit_o2 = 0.0
        self._parked_circuit_co2 = 0.0
        self._parked_circuit_base = 0.0
        self._parked_circuit_hb = 0.0
        self._parked_circuit_methb = 0.0
        self._parked_circuit_temp_c = 37.0
        self.baseline_blood_volume_ml = patient.estimate_blood_volume()

        # Conducting-airway (anatomic) dead space scales with PBW (with only mild
        # airway-dilation serial addition in COPD); COPD primarily adds parallel
        # alveolar dead space and low V/Q perfusion (Wagner 1977) so shallow
        # volatile breaths retain positive alveolar exchange.
        self.vd_deadspace = 2.2 * patient.predicted_body_weight() / 1000.0 * (1.0 + 0.15 * patient.copd_severity)  # L
        self.copd_alveolar_deadspace = 0.22 * patient.copd_severity
        # Anesthetized supine IPPV parallel alveolar dead space excluding shunt/low-V/Q
        # already modeled explicitly (Nunn and Hill 1960; Fletcher and Jonson 1984 Table VI
        # age slope 0.0019-0.0025/yr; Maisch 2008 PEEP 5 baseline ~8.5-12% at age 41).
        self.ppv_alveolar_deadspace = clamp(0.04 + 0.0018 * patient.age, 0.08, 0.24)
        self.alveolar_deadspace_fraction = self.copd_alveolar_deadspace

        self.atm_p = 760.0
        self.vapor_p = 47.0
        self._atm_dry = self.atm_p - self.vapor_p
        # Lung ventilation/volume is BTPS; VO2 and Hb-bound O2 are STPD.
        self._btps_to_stpd = self._atm_dry / 760.0 * 273.15 / 310.15
        self._gas_capacity_per_l = self._btps_to_stpd / self._atm_dry
        # PACO2 = K x VCO2 / VA, with VCO2 in STPD mL/min and VA in BTPS L/min (K about 0.863).
        self.co2_constant = self._atm_dry / self._btps_to_stpd / 1000.0

        # Anchor resting baseline ventilation at normothermic 37 °C so rewarming or cooling
        # is path-independent, while seeding the initial state at patient.baseline_temp.
        init_awake_metabolism = max(0.25, TEMP_METABOLIC_COEFFICIENT ** (37.0 - patient.baseline_temp))
        self._init_awake_metabolism = init_awake_metabolism
        self._temp_c = patient.baseline_temp
        self._init_temp_vent_scale = self._hypothermic_vent_scale(patient.baseline_temp)
        self._pco2_temp_scale_now = self._temperature_pco2_scale(patient.baseline_temp)
        self._alveolar_pco2_scale = self._pco2_temp_scale_now
        self.rr_0 = patient.baseline_rr
        if patient.baseline_vt is not None:
            self.vt_0 = patient.baseline_vt
        elif self.rr_0 > 0.0:
            resting_va = (
                self.co2_constant * self.vco2 / self.paco2_setpoint
                / (1.0 - self.copd_alveolar_deadspace)
            )
            self.vt_0 = (self.vd_deadspace + resting_va / self.rr_0) * 1000.0
        else:
            self.vt_0 = 0.0
        in_vivo_paco2 = self.paco2_setpoint * self._pco2_temp_scale_now
        init_rr = (
            self.rr_0 * self._init_temp_vent_scale
            if patient.baseline_vt is None and self.rr_0 > 0.0
            else self.rr_0
        )
        if patient.baseline_vt is not None:
            init_vt = patient.baseline_vt
        elif init_rr > 0.0:
            init_va = (
                self.co2_constant * self.vco2 * init_awake_metabolism / in_vivo_paco2
                / (1.0 - self.copd_alveolar_deadspace)
            )
            init_vt = (self.vd_deadspace + init_va / init_rr) * 1000.0
        else:
            init_vt = 0.0
        self._last_published_pa_co2 = in_vivo_paco2
        self.state = RespState(
            rr=init_rr, vt=init_vt, mv=init_rr * init_vt / 1000.0,
            effort_rr=init_rr, effort_vt=init_vt, neural_rr=init_rr, neural_vt=init_vt,
            p_alveolar_co2=in_vivo_paco2, pa_co2=in_vivo_paco2, pa_co2_37=self.paco2_setpoint,
        )
        # A residual gradient plus perfusion of poorly ventilated units. Awake,
        # their share of output rises with age (Gunnarsson 1991), giving Crapo
        # 1999's sea-level A-a gradient on room air. Unconscious, airways also
        # close at end-expiration after age 30 unless PEEP holds them open (opening
        # pressure calibrated below). Closure is fitted
        # to the A-a gradient's rise with age at FiO2 0.4 without PEEP (Gunnarsson
        # 1991) and partly persists after abdominal surgery. COPD adds low V/Q
        # units with little shunt (Wagner 1977), 14% of output at severity 1 for
        # a room-air PaO2 near 70 mmHg at age 65.
        self.aa_grad_base = 5.0
        self.low_vq_awake = 0.001 * max(0.0, patient.age - 34.0)
        self.low_vq_copd = 0.14 * patient.copd_severity
        # Basal PEEP-resistant low-V/Q dispersion under general anesthesia even in young
        # adults (Gunnarsson 1991 Table III nonzero low-V/Q at age 25; Pelosi 1999) plus
        # age-related dependent airway closure matching Gunnarsson's Table III low-V/Q and A-a slope.
        self.low_vq_anesthesia_base = 0.005
        self.low_vq_closure = 0.0024 * max(0.0, patient.age - 30.0)
        self.postoperative_closure = SURGICAL_SITE_CLOSURE[patient.surgical_site]
        self._anesthetized = 0.0  # Deepest unconsciousness so far; surgery follows it
        # Calibrated airway opening pressure (6.0 cmH2O at BMI <= 25 and 8.0 at BMI 30;
        # Hedenstierna and Edmark 2015 6-8 cmH2O rule of thumb and Bergman and Tien 1983),
        # so PEEP 5 opens ~83% of closure in lean adults while obesity needs higher PEEP.
        self.airway_opening_pressure = 6.0 + 0.4 * max(0.0, patient.bmi - 25.0)
        self._low_vq_units = (_LowVQUnit(self.LOW_VQ_RATIO), _LowVQUnit(self.COPD_VQ_RATIO))
        self._p50 = self._temperature_p50(patient.baseline_temp)
        self._temperature_p50_now = self._p50
        self._o2_solubility_now = _blood_temperature_o2_solubility(patient.baseline_temp)
        assert patient.baseline_hct is not None
        self.baseline_hct = patient.baseline_hct
        self._oxygen_hb = self.baseline_hb
        self._arterial_hb = self.baseline_hb
        self._arterial_hb_o2 = self.baseline_hb
        self._pulm_hb = self.baseline_hb
        self._pulm_methb_fraction = 0.0
        self._pulm_dpg_fraction = 1.0
        self._pulm_alb: float | None = None
        self._pulm_pi: float | None = None
        self._methb_fraction = 0.0
        self._arterial_methb_fraction = 0.0
        self.fluids: FluidBalance | None = None
        self._plasma_buffers: PlasmaBuffers | None = None
        self._extracellular_buffers: PlasmaBuffers | None = None
        self._donor_rbc_co2: float = 0.0
        self._urine_carbon_applied: float = 0.0
        self._organic_carbon_applied: float = 0.0
        self._unbuffered_acid_meq: float = 0.0
        self._reference_buffer_base_cache: float | None = None
        self._min_blood_base_200: float | None = None
        self._min_ext_base_200: float | None = None
        self._set_blood_composition(self.baseline_hb, self.baseline_hct)
        self.buffer_base = self._reference_buffer_base
        self.gas_transport = GasTransport(
            patient.weight, self.baseline_blood_volume_ml / 1000.0,
        )
        self._blood_pressures = [self.paco2_setpoint, self.paco2_setpoint, self.paco2_setpoint + 6.0]
        self._blood_ph = [patient.pregnancy.ph, patient.pregnancy.ph, patient.pregnancy.ph - 0.04]
        self._blood_po2 = [100.0, 95.0, 40.0]
        self._blood_saturations = [0.98, 0.98, 0.75]
        self._blood_p50 = [self._p50] * 3
        self._blood_p50_env: list[tuple[float, float, float] | None] = [None, None, None]
        self._blood_pool_cache: list[tuple[tuple, tuple] | None] = [None, None, None]
        self._blood_hco3 = [24.5, 24.5, 24.5]
        self._alpha_sub_dt: float = -1.0
        self._alpha_cache: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)
        self._fluid_synced_for_step: bool = False
        self._synced_fluid_alb: float = 0.0
        self._synced_fluid_pi: float = 0.0
        self._extracellular_ph: float = patient.pregnancy.ph - 0.04
        self._extracellular_pco2: float = self.paco2_setpoint + 6.0
        # Arterial-advected regional content pools for peripheral VA-ECMO watershed lag:
        # 3 lists of [o2, co2, base, hb_o2, methb, dpg, alb, pi] for (upper, lower, coronary).
        self._va_regional_pools: tuple[list[float], list[float], list[float]] | None = None
        self._va_regional_sys_ref: tuple[float, ...] | None = None
        self._regional_upper: tuple[float, float, float, float] | None = None
        self._regional_lower: tuple[float, float, float, float] | None = None
        self._regional_cor: tuple[float, float, float, float] | None = None
        self.alveolar_fn2 = 0.79
        self.equilibrate_oxygen(0.21)
        self.equilibrate_blood_gases(self.baseline_co_l_min, self.vco2 / 1000.0 * self._init_awake_metabolism)
        self._resting_pco2: float | None = None
        self._rate_pco2_reference = self.paco2_setpoint
        self._resting_age_s = 0.0
        self._last_va_ratio = 1.0
        self._rate_pco2_cache: tuple[tuple[float, ...], float] | None = None
        self._resting_pco2_cache: tuple[tuple[float, ...], float] | None = None
        # Perfusion effect on deadspace fraction (low flow increases VD/VT).
        self.perfusion_deadspace_gain = 0.25

    @property
    def _reference_buffer_base(self) -> float:
        if self._reference_buffer_base_cache is None:
            self._reference_buffer_base_cache = self.chemistry.evaluate(
                self.patient.pregnancy.ph, self.paco2_setpoint, 0.98,
            ).buffer_base
        return self._reference_buffer_base_cache

    def _set_blood_composition(self, hb_g_dl: float, hematocrit: float) -> None:
        """Rebuild buffering around the patient's blood composition."""
        self._chemistry_composition = (hb_g_dl, hematocrit)
        self.chemistry = BloodChemistry(
            hb_g_dl / _HB_G_DL_PER_MMOL_L, hematocrit,
            plasma_buffers=self._plasma_buffers, extracellular_buffers=self._extracellular_buffers,
        )
        self._pool_chem_cache: dict[tuple, BloodChemistry] = {}
        self._min_blood_base_200 = None
        self._min_ext_base_200 = None
        self._max_blood_nonbicarb = self.chemistry.nonbicarbonate_ceiling()
        self._max_ext_nonbicarb = extracellular_nonbicarbonate_ceiling(self.chemistry.extracellular_buffers)
        self._reference_buffer_base_cache = None

    def _chemistry_for_composition(self, eff_hb: float, alb: float, pi: float) -> BloodChemistry:
        """Return cached BloodChemistry matched to explicit (Hb, albumin, phosphate) composition."""
        total_hb, total_hct = self._chemistry_composition
        pbuf = self._plasma_buffers
        base_alb = pbuf.albumin_g_l if pbuf is not None else 0.0
        base_pi = pbuf.phosphate_mmol_l if pbuf is not None else 0.0
        hb_diff = eff_hb > 0.0 and total_hb > 1e-6 and abs(eff_hb - total_hb) > 0.02
        buf_diff = pbuf is not None and (abs(alb - base_alb) > 0.05 or abs(pi - base_pi) > 0.005)
        if not hb_diff and not buf_diff:
            return self.chemistry
        use_hb = eff_hb if hb_diff else total_hb
        use_hct = clamp(total_hct * (use_hb / total_hb), 0.02, 0.70) if hb_diff else total_hct
        key = (round(use_hb, 3), round(use_hct, 5), round(alb, 2), round(pi, 3))
        cached = self._pool_chem_cache.get(key)
        if cached is None:
            if len(self._pool_chem_cache) >= 32:
                self._pool_chem_cache.clear()
            plasma_buf = PlasmaBuffers(alb, pi) if buf_diff else pbuf
            cached = BloodChemistry(
                use_hb / _HB_G_DL_PER_MMOL_L,
                use_hct,
                plasma_buffers=plasma_buf,
                extracellular_buffers=self._extracellular_buffers,
            )
            self._pool_chem_cache[key] = cached
        return cached

    def _chemistry_for_pool(self, index: int) -> BloodChemistry:
        """Return BloodChemistry matched to pool index's advected Hb/Hct and plasma buffers."""
        pool_hb = self.gas_transport.hb[index]
        pbuf = self._plasma_buffers
        fluids = self.fluids
        if index == 0 and fluids is not None and pbuf is not None:
            alb = self._pulm_alb if self._pulm_alb is not None else pbuf.albumin_g_l
            pi = self._pulm_pi if self._pulm_pi is not None else pbuf.phosphate_mmol_l
        elif index == 1 and fluids is not None and pbuf is not None:
            if fluids._arterial_synced:
                alb = pbuf.albumin_g_l
                pi = pbuf.phosphate_mmol_l
            else:
                alb = fluids.arterial_plasma_albumin_g_l
                pi = fluids.arterial_phosphate
        else:
            alb = pbuf.albumin_g_l if pbuf is not None else 0.0
            pi = pbuf.phosphate_mmol_l if pbuf is not None else 0.0
        total_hb = self._chemistry_composition[0]
        if (
            (pool_hb <= 0.0 or total_hb <= 1e-6 or abs(pool_hb - total_hb) <= 0.02)
            and (pbuf is None or (abs(alb - pbuf.albumin_g_l) <= 0.05 and abs(pi - pbuf.phosphate_mmol_l) <= 0.005))
        ):
            return self.chemistry
        return self._chemistry_for_composition(pool_hb, alb, pi)

    def attach_fluid_balance(self, fluids: FluidBalance, donor_mchc_g_dl: float) -> None:
        """Seed physical fluid compartments before the engine's maintenance history."""
        self.fluids = fluids
        self._donor_mchc_g_dl = donor_mchc_g_dl
        self._plasma_buffers = fluids.plasma_buffers
        self._extracellular_buffers = fluids.interstitial_buffers
        self._pulm_alb = float(fluids.plasma_albumin_g_l)
        self._pulm_pi = float(fluids.amounts["phosphate"] / fluids.active_ecf_l)
        self._set_blood_composition(self.baseline_hb, self.baseline_hct)
        self.gas_transport = GasTransport(
            self.patient.weight, self.baseline_blood_volume_ml / 1000.0,
            extracellular_volume_l=fluids.interstitial_l,
            extracellular_buffers=self._extracellular_buffers,
        )
        self._fluid_composition = self._composition(
            self.baseline_hb, self.baseline_hct, self._plasma_buffers, self._extracellular_buffers,
        )
        self.equilibrate_blood_gases(self.baseline_co_l_min, self.vco2 / 1000.0 * self._init_awake_metabolism)

    def _solve_extracellular_state(self) -> tuple[float, float]:
        """Solve current interstitial (pH, PCO2) from extracellular CO2 and buffer base."""
        transport = self.gas_transport
        vol = transport.extracellular_volume
        if vol <= 0.0:
            return self._extracellular_ph, self._extracellular_pco2
        target_co2 = transport.extracellular_co2 / vol
        target_base = transport.extracellular_base / vol
        ph, pco2 = self._extracellular_ph, self._extracellular_pco2
        buffers = self.chemistry.extracellular_buffers
        ln10 = math.log(10.0)
        for _ in range(16):
            co2_c, base_c, b_ph, b_p = extracellular_contents(ph, pco2, buffers)
            c_res = co2_c - target_co2
            b_res = base_c - target_base
            if max(abs(c_res), abs(b_res)) < 1e-7:
                self._extracellular_ph, self._extracellular_pco2 = ph, pco2
                return ph, pco2
            c_ph = ln10 * b_p * pco2
            c_p = co2_c / pco2
            det = b_ph * c_p - b_p * c_ph
            if abs(det) < 1e-18:
                break
            d_ph = (b_res * c_p - c_res * b_p) / det
            d_p = (c_res * b_ph - b_res * c_ph) / det
            try:
                frac = step_fraction(ph, d_ph, pco2, d_p)
            except ValueError:
                break
            ph -= frac * d_ph
            pco2 -= frac * d_p
        return ph, pco2

    def _plasma_share(self) -> float:
        """Fraction of total extracellular buffering water residing in blood/plasma."""
        if self.fluids is not None:
            active_ecf = self.fluids.active_ecf_l
            return clamp01(self.fluids.active_plasma_l / active_ecf) if active_ecf > 0.0 else 0.0
        transport = self.gas_transport
        total_vol = transport.blood_volume + transport.extracellular_volume
        return clamp01(transport.blood_volume / total_vol) if total_vol > 0.0 else 0.0

    def discard_parked_circuit_blood(self, discard_l: float) -> float:
        """Discard up to discard_l liters directly from the parked isolated CPB circuit pool.

        Reconciles fluid-balance parked-discard accounting so discarding a clamped-off circuit
        does not disturb active patient venous/arterial gas, buffer base, or pending hemorrhage.
        Returns volume discarded (L).
        """
        vol_p = self._parked_circuit_vol_l
        if vol_p <= 1e-9 or not math.isfinite(discard_l) or discard_l <= 1e-9:
            return 0.0
        d_vol = min(vol_p, float(discard_l))
        d_base = d_vol * self._parked_circuit_base
        fluids = self.fluids
        if fluids is not None:
            park_est_base = fluids.consume_parked_base_est_meq()
            if park_est_base != 0.0:
                fluids.base_meq += park_est_base - d_base
        self._parked_circuit_vol_l = max(0.0, vol_p - d_vol)
        if self._parked_circuit_vol_l <= 1e-9:
            self._parked_circuit_vol_l = 0.0
            self._parked_circuit_o2 = 0.0
            self._parked_circuit_co2 = 0.0
            self._parked_circuit_base = 0.0
            self._parked_circuit_hb = 0.0
            self._parked_circuit_methb = 0.0
            self._parked_circuit_temp_c = 37.0
        return d_vol

    def _unpark_circuit_blood(self) -> None:
        """Merge parked clamped-CPB circuit blood back into the venous pool, conserving mass."""
        vol_p = self._parked_circuit_vol_l
        if vol_p <= 1e-9:
            self._parked_circuit_vol_l = 0.0
            return
        transport = self.gas_transport
        v0, v1, v2 = transport.volumes
        next_v2 = v2 + vol_p
        if next_v2 > 0.0:
            inv_v2 = 1.0 / next_v2
            transport.oxygen[2] = (v2 * transport.oxygen[2] + vol_p * self._parked_circuit_o2) * inv_v2
            transport.co2[2] = (v2 * transport.co2[2] + vol_p * self._parked_circuit_co2) * inv_v2
            transport.base[2] = (v2 * transport.base[2] + vol_p * self._parked_circuit_base) * inv_v2
            transport.hb[2] = (v2 * transport.hb[2] + vol_p * self._parked_circuit_hb) * inv_v2
        transport.set_volumes(v0, v1, next_v2)
        self._parked_circuit_vol_l = 0.0
        self._parked_circuit_o2 = 0.0
        self._parked_circuit_co2 = 0.0
        self._parked_circuit_base = 0.0
        self._parked_circuit_hb = 0.0
        self._parked_circuit_methb = 0.0
        self._parked_circuit_temp_c = 37.0

    def _park_circuit_blood(self, iso_vol_l: float) -> None:
        """Separate clamped-CPB circuit blood out of active pools without altering pool concentrations."""
        transport = self.gas_transport
        cur_vol = transport.blood_volume
        park_vol = clamp(iso_vol_l, 0.0, max(0.0, cur_vol - 0.2))
        if park_vol <= 1e-9:
            return
        keep_frac = (cur_vol - park_vol) / cur_vol
        inv_cur = 1.0 / cur_vol
        self._parked_circuit_vol_l = park_vol
        self._parked_circuit_o2 = transport.blood_amount(transport.oxygen) * inv_cur
        self._parked_circuit_co2 = transport.blood_amount(transport.co2) * inv_cur
        self._parked_circuit_base = transport.blood_amount(transport.base) * inv_cur
        self._parked_circuit_hb = transport.blood_amount(transport.hb) * inv_cur
        self._parked_circuit_methb = self._methb_fraction
        self._parked_circuit_temp_c = self._temp_c
        v0, v1, v2 = transport.volumes
        transport.set_volumes(v0 * keep_frac, v1 * keep_frac, max(1e-6, v2 * keep_frac))

    def parked_circuit_blood_gases(
        self,
        *,
        albumin_g_l: float = 42.0,
        phosphate_mmol_l: float = 1.15,
        dpg_fraction: float = 1.0,
    ) -> tuple[float, float, float, float, float] | None:
        """Resolve (ph_37, pco2_37, po2_invivo, sat_invivo_pct, temp_c) from parked isolated CPB blood."""
        if self._parked_circuit_vol_l <= 1e-9:
            return None
        park_temp = self._parked_circuit_temp_c
        methb = clamp(self._parked_circuit_methb, 0.0, 0.85)
        hb_o2 = max(0.0, self._parked_circuit_hb * (1.0 - methb))
        parked_chem = self._chemistry_for_composition(self._parked_circuit_hb, albumin_g_l, phosphate_mmol_l)
        pco2_p, ph_p, po2_p, sat_p, _, _ = _blood_resolve_contents(
            parked_chem,
            self._parked_circuit_co2,
            self._parked_circuit_o2,
            self._parked_circuit_base,
            hb_o2,
            park_temp,
            self._blood_pressures[2],
            self._blood_ph[2],
            self._blood_po2[2],
            temp_p50=self._temperature_p50(park_temp),
            pco2_scale=self._temperature_pco2_scale(park_temp),
            solubility=_blood_temperature_o2_solubility(park_temp),
            dpg_fraction=dpg_fraction,
            methb_fraction=methb,
        )
        return float(ph_p), float(pco2_p), float(po2_p), float(sat_p * (1.0 - methb) * 100.0), float(park_temp)

    def update_fluid_balance(
        self,
        hb: float,
        hct: float,
        blood_volume_ml: float,
        *,
        circulation: float = 1.0,
        pulmonary_flow: float | None = None,
        isolated_volume_ml: float = 0.0,
    ) -> None:
        """Apply fluid charge and carbon transfers before gas exchange."""
        fluids = self.fluids
        if fluids is None:
            return
        transport = self.gas_transport
        if (
            circulation >= 1.0
            and math.isfinite(circulation)
            and pulmonary_flow is None
            and not (isolated_volume_ml > 0.0)
            and self._parked_circuit_vol_l <= 0.0
            and fluids._blood_sync.is_empty()
            and fluids.bicarbonate_excreted_mmol == self._urine_carbon_applied
            and fluids.metabolized_organic_carbon_mmol == self._organic_carbon_applied
            and self._unbuffered_acid_meq == 0.0
        ):
            total_bv_l = (
                clamp(blood_volume_ml, 200.0, 20000.0) / 1000.0
                if math.isfinite(blood_volume_ml)
                else transport.blood_volume
            )
            ov0, ov1, ov2 = transport.volumes
            vn0 = transport.capillary_fraction * total_bv_l
            vn1 = 0.2 * total_bv_l
            vn2 = total_bv_l - vn0 - vn1
            i_l = fluids.interstitial_l
            if ov0 == vn0 and ov1 == vn1 and ov2 == vn2 and i_l == transport.extracellular_volume and i_l > 0.0:
                tb = transport.base
                old_blood_base = ov0 * tb[0] + ov1 * tb[1] + ov2 * tb[2]
                ext_b = transport.extracellular_base
                if abs(fluids.base_meq - (old_blood_base + ext_b)) <= 1e-12:
                    thb = transport.hb
                    hb_target = hb * total_bv_l
                    if (
                        (thb[0] > 0.0 or thb[1] > 0.0 or thb[2] > 0.0)
                        and thb[0] >= 0.0
                        and thb[1] >= 0.0
                        and thb[2] >= 0.0
                        and abs(ov0 * thb[0] + ov1 * thb[1] + ov2 * thb[2] - hb_target)
                        <= 1e-12 * (hb_target if hb_target > 1.0 else 1.0)
                    ):
                        to2 = transport.oxygen
                        tc = transport.co2
                        b_ph = self._blood_ph
                        if (
                            to2[0] >= 0.0
                            and to2[1] >= 0.0
                            and to2[2] >= 0.0
                            and tc[0] >= 0.5
                            and tc[1] >= 0.5
                            and tc[2] >= 0.5
                            and transport.extracellular_co2 >= 0.5 * i_l
                            and 6.0 <= self._extracellular_ph <= 8.5
                            and 6.0 <= b_ph[0] <= 8.5
                            and 6.0 <= b_ph[1] <= 8.5
                            and 6.0 <= b_ph[2] <= 8.5
                        ):
                            blim = 0.90 * self._max_blood_nonbicarb
                            if (
                                10.0 <= tb[0] <= 100.0
                                and tb[0] <= tc[0] + blim
                                and 10.0 <= tb[1] <= 100.0
                                and tb[1] <= tc[1] + blim
                                and 10.0 <= tb[2] <= 100.0
                                and tb[2] <= tc[2] + blim
                                and 10.0 * i_l <= ext_b <= 100.0 * i_l
                                and ext_b <= transport.extracellular_co2 + 0.90 * self._max_ext_nonbicarb * i_l
                            ):
                                pi_conc = float(fluids.amounts["phosphate"] / fluids.active_ecf_l)
                                p_alb = float(fluids.plasma_albumin_g_l)
                                i_alb = fluids.interstitial_albumin_g / i_l
                                i_cell = fluids.cell_buffer_mmol / i_l
                                fc0, fc1, fc2, fc3, fc4, fc5, fc6, fc7 = self._fluid_composition
                                if (
                                    abs(hb - fc0) <= 1e-4 * max(1.0, abs(fc0))
                                    and abs(hct - fc1) <= 1e-4 * max(1.0, abs(fc1))
                                    and abs(p_alb - fc2) <= 1e-4 * max(1.0, abs(fc2))
                                    and abs(pi_conc - fc3) <= 1e-4 * max(1.0, abs(fc3))
                                    and abs(fc4) <= 1e-4 * max(1.0, abs(fc4))
                                    and abs(i_alb - fc5) <= 1e-4 * max(1.0, abs(fc5))
                                    and abs(pi_conc - fc6) <= 1e-4 * max(1.0, abs(fc6))
                                    and abs(i_cell - fc7) <= 1e-4 * max(1.0, abs(fc7))
                                ):
                                    fluids._running_blood_base_meq = None
                                    self._pulm_hb = thb[0] * (1.0 - self._pulm_methb_fraction)
                                    self._arterial_hb = thb[1]
                                    self._arterial_hb_o2 = thb[1] * (1.0 - self._arterial_methb_fraction)
                                    self._oxygen_hb = thb[2] * (1.0 - self._methb_fraction)
                                    self._pulm_alb = p_alb
                                    self._pulm_pi = pi_conc
                                    self._synced_fluid_alb = p_alb
                                    self._synced_fluid_pi = pi_conc
                                    self._fluid_synced_for_step = True
                                    fluids.blood_base_meq_l = old_blood_base / transport.blood_volume
                                    return
        circ = clamp01(circulation)
        art_mix = circ
        pulm_mix = (
            circ
            if pulmonary_flow is None
            else min(circ, clamp01(max(0.0, pulmonary_flow) / (0.30 * max(0.1, self.baseline_co_l_min))))
        )
        venous_only = art_mix <= 0.0
        no_pulm_flow = not venous_only and pulm_mix <= 0.0
        total_bv_l = clamp(blood_volume_ml, 200.0, 20000.0) / 1000.0 if math.isfinite(blood_volume_ml) else transport.blood_volume
        target_iso_l = (
            clamp(isolated_volume_ml / 1000.0, 0.0, max(0.0, total_bv_l - 0.2))
            if math.isfinite(isolated_volume_ml) and isolated_volume_ml > 0.0
            else 0.0
        )
        # Unpark only when CPB reconnects or stops (target_iso_l -> 0); minor patient volume
        # shifts while clamped off must not mix parked circuit blood back into the patient.
        if self._parked_circuit_vol_l > 0.0 and target_iso_l <= 1e-9:
            self._unpark_circuit_blood()
        park_after = target_iso_l > 1e-9 and self._parked_circuit_vol_l <= 1e-9
        parked_vol = self._parked_circuit_vol_l
        parked_co2 = parked_vol * self._parked_circuit_co2
        parked_base = parked_vol * self._parked_circuit_base
        old_volumes = transport.volumes
        o2_0, o2_1, o2_2 = transport.oxygen
        co2_0, co2_1, co2_2 = transport.co2
        base_0, base_1, base_2 = transport.base
        old_carbon = transport.blood_amount(transport.co2)
        old_blood_base = transport.blood_amount(transport.base)
        old_total_co2 = old_carbon + parked_co2 + transport.extracellular_co2
        old_total_base = transport.base_meq + parked_base

        pi_conc = float(fluids.amounts["phosphate"] / fluids.active_ecf_l)
        p_alb = float(fluids.plasma_albumin_g_l)
        urine_carbon = fluids.bicarbonate_excreted_mmol - self._urine_carbon_applied
        self._urine_carbon_applied = fluids.bicarbonate_excreted_mmol
        organic_carbon = fluids.metabolized_organic_carbon_mmol - self._organic_carbon_applied
        self._organic_carbon_applied = fluids.metabolized_organic_carbon_mmol
        plasma_share = self._plasma_share()

        if fluids._blood_sync.is_empty():
            fluids._running_blood_base_meq = None
            keep_0 = 1.0
            bleed_frac_0 = 0.0
            retained_cells_l = 0.0
            added_carbon = organic_carbon
            blood_infuse_carbon = plasma_share * organic_carbon if organic_carbon != 0.0 else 0.0
            blood_infuse_base = 0.0
            bled_infuse_base = 0.0
            infuse_base_meq = 0.0
            s_ret = 0.0
            shift_co2 = 0.0
            shift_base = 0.0
            lost_carbon = urine_carbon
            bleed_base = 0.0
            urine_base = 0.0
        else:
            sync = fluids.consume_blood_sync()
            keep_0 = clamp01(sync.retention_factor)
            bleed_frac_0 = 1.0 - keep_0
            retained_cells_l = sync.retained_cells_l
            infuse_base_meq = sync.infuse_base_meq

            transfused_rbc_co2 = (
                sync.transfused_rbc_co2_mmol
                if sync.transfused_rbc_co2_mmol > 0.0
                else sync.transfused_cells_l * self._donor_rbc_co2
            )
            retained_rbc_co2 = (
                sync.retained_rbc_co2_mmol
                if sync.retained_rbc_co2_mmol > 0.0 or sync.transfused_rbc_co2_mmol > 0.0
                else sync.retained_cells_l * self._donor_rbc_co2
            )
            bled_rbc_co2 = max(0.0, transfused_rbc_co2 - retained_rbc_co2)
            added_carbon = transfused_rbc_co2 + sync.carbon_mmol
            blood_infuse_carbon = retained_rbc_co2 + sync.blood_carbon_retained_mmol
            bled_infuse_carbon = (
                bled_rbc_co2
                + max(0.0, sync.blood_carbon_in_mmol - sync.blood_carbon_retained_mmol)
            )
            blood_infuse_base = sync.blood_base_retained_meq
            bled_infuse_base = sync.blood_base_in_meq - blood_infuse_base
            if organic_carbon != 0.0:
                added_carbon += organic_carbon
                blood_infuse_carbon += plasma_share * organic_carbon

            need_blood_uf = (
                sync.water_shift_total_l < 0.0
                or sync.water_shift_retained_l < 0.0
                or sync.blood_urine_l > 0.0
            )
            need_ext_uf = (
                sync.water_shift_total_l > 0.0
                or sync.albumin_shift_total_g != 0.0
                or sync.water_shift_retained_l > 0.0
                or sync.albumin_shift_retained_g != 0.0
            )
            if need_blood_uf:
                ph_b = self._blood_ph[2]
                pco2_b = self._blood_pressures[2]
                alb_b, pi_b = buffer_bases(ph_b)
                bicarb_b = plasma_bicarbonate(ph_b, pco2_b)
                uf_co2_b = _PLASMA_CO2_SOLUBILITY * pco2_b + bicarb_b
                uf_base_b = bicarb_b + pi_conc * pi_b
            else:
                uf_co2_b = uf_base_b = alb_b = 0.0
            if need_ext_uf:
                ext_ph, ext_pco2 = self._solve_extracellular_state()
                alb_e, pi_e = buffer_bases(ext_ph)
                bicarb_e = plasma_bicarbonate(ext_ph, ext_pco2)
                uf_co2_e = _PLASMA_CO2_SOLUBILITY * ext_pco2 + bicarb_e
                uf_base_e = bicarb_e + pi_conc * pi_e
            else:
                uf_co2_e = uf_base_e = alb_e = 0.0

            s_tot = sync.water_shift_total_l
            a_tot = sync.albumin_shift_total_g
            if s_tot < 0.0:
                shift_co2_total = s_tot * uf_co2_b
                shift_base_total = s_tot * uf_base_b + a_tot * alb_b
            elif s_tot > 0.0 or a_tot != 0.0:
                shift_co2_total = s_tot * uf_co2_e
                shift_base_total = s_tot * uf_base_e + a_tot * alb_e
            else:
                shift_co2_total = shift_base_total = 0.0

            s_ret = sync.water_shift_retained_l
            a_ret = sync.albumin_shift_retained_g
            if s_ret < 0.0:
                shift_co2 = s_ret * uf_co2_b
                shift_base = s_ret * uf_base_b + a_ret * alb_b
            elif s_ret > 0.0 or a_ret != 0.0:
                shift_co2 = s_ret * uf_co2_e
                shift_base = s_ret * uf_base_e + a_ret * alb_e
            else:
                shift_co2 = shift_base = 0.0

            lost_carbon = bleed_frac_0 * old_carbon + bled_infuse_carbon + (shift_co2_total - shift_co2) + urine_carbon
            bleed_base = bleed_frac_0 * old_blood_base + bled_infuse_base + (shift_base_total - shift_base)
            fluids.base_meq += sync.bled_base_est_meq - bleed_base
            urine_base = sync.blood_urine_l * uf_base_b

        ov0, ov1, ov2 = old_volumes
        amt_o2_0 = ov0 * o2_0
        amt_o2_1 = ov1 * o2_1
        amt_o2_2 = ov2 * o2_2
        if bleed_frac_0 > 0.0:
            amt_o2_0 *= keep_0
            amt_o2_1 *= keep_0
            amt_o2_2 *= keep_0
        if retained_cells_l > 0.0:
            donor_o2_per_l = _O2_PER_HB * self._donor_mchc_g_dl * STORED_BLOOD_SO2 + _O2_SOLUBILITY * 30.0
            amt_o2_2 += retained_cells_l * donor_o2_per_l
        if s_ret < 0.0:
            lost_dissolved_o2 = -s_ret * self._o2_solubility_now * self._blood_po2[2]
            amt_o2_2 = max(0.0, amt_o2_2 - lost_dissolved_o2)
        total_target_o2 = amt_o2_0 + amt_o2_1 + amt_o2_2

        new_vol = max(0.2, total_bv_l - parked_vol)
        thb = transport.hb
        if thb[0] > 0.0 or thb[1] > 0.0 or thb[2] > 0.0:
            c_hb0, c_hb1, c_hb2 = thb[0], thb[1], thb[2]
        else:
            c_hb0 = self._pulm_hb / max(1e-6, 1.0 - self._pulm_methb_fraction)
            c_hb1 = self._arterial_hb
            c_hb2 = hb

        total_target_co2 = old_total_co2 - lost_carbon + added_carbon
        target_blood_co2 = keep_0 * old_carbon + blood_infuse_carbon + shift_co2 - urine_carbon
        target_blood_co2 = clamp(
            target_blood_co2,
            0.5 * new_vol,
            max(0.5 * new_vol, total_target_co2 - parked_co2 - 0.5 * fluids.interstitial_l),
        )
        net_global_base_delta = fluids.base_meq - old_total_base
        ecf_metabolic_delta = net_global_base_delta - (infuse_base_meq - bleed_base)
        infuse_base_for_blood = blood_infuse_base
        retained_infuse_base = max(0.0, infuse_base_meq - bled_infuse_base)
        if self._unbuffered_acid_meq > 0.0 and retained_infuse_base > 0.0:
            repaid = min(self._unbuffered_acid_meq, retained_infuse_base)
            self._unbuffered_acid_meq -= repaid
            fluids.base_meq -= repaid
            blood_share = clamp01(blood_infuse_base / retained_infuse_base)
            infuse_base_for_blood -= repaid * blood_share
            fluids.adjust_running_blood_base(-repaid * blood_share)
        target_blood_base = (
            keep_0 * old_blood_base
            + infuse_base_for_blood
            + shift_base
            - urine_base
            + plasma_share * (ecf_metabolic_delta + urine_base)
        )
        # Hemodynamics already excludes isolated circuit blood from the supplied Hb.
        total_target_hb = hb * new_vol

        if art_mix >= 1.0 and pulm_mix >= 1.0:
            # Fast path when all three blood pools are perfused (standard circulation).
            vk0, vk1, vk2 = ov0 * keep_0, ov1 * keep_0, ov2 * keep_0
            vn0 = transport.capillary_fraction * new_vol
            vn1 = 0.2 * new_vol
            vn2 = max(1e-6, new_vol - vn0 - vn1)
            v_active_new = new_vol
            v_active_kept = vk0 + vk1 + vk2
            vp0, vp1, vp2 = vk0, vk1, vk2
            if v_active_kept > 0.0:
                inv_van = 1.0 / v_active_new
                t0 = v_active_kept * (vn0 * inv_van)
                dv0 = t0 - vk0
                if dv0 > 0.0 and t0 > 0.0:
                    inv_t0 = 1.0 / t0
                    o2_0 = (vk0 * o2_0 + dv0 * o2_2) * inv_t0
                    co2_0 = (vk0 * co2_0 + dv0 * co2_2) * inv_t0
                    base_0 = (vk0 * base_0 + dv0 * base_2) * inv_t0
                    c_hb0 = (vk0 * c_hb0 + dv0 * c_hb2) * inv_t0
                    vp2 = max(1e-9, vp2 - dv0)
                    vp0 = t0
                elif dv0 < 0.0:
                    shed = -dv0
                    next_v2 = vp2 + shed
                    inv_nv2 = 1.0 / next_v2
                    o2_2 = (vp2 * o2_2 + shed * o2_0) * inv_nv2
                    co2_2 = (vp2 * co2_2 + shed * co2_0) * inv_nv2
                    base_2 = (vp2 * base_2 + shed * base_0) * inv_nv2
                    c_hb2 = (vp2 * c_hb2 + shed * c_hb0) * inv_nv2
                    vp2 = next_v2
                    vp0 = t0
                t1 = v_active_kept * (vn1 * inv_van)
                dv1 = t1 - vk1
                if dv1 > 0.0 and t1 > 0.0:
                    inv_t1 = 1.0 / t1
                    o2_1 = (vk1 * o2_1 + dv1 * o2_2) * inv_t1
                    co2_1 = (vk1 * co2_1 + dv1 * co2_2) * inv_t1
                    base_1 = (vk1 * base_1 + dv1 * base_2) * inv_t1
                    c_hb1 = (vk1 * c_hb1 + dv1 * c_hb2) * inv_t1
                    vp2 = max(1e-9, vp2 - dv1)
                    vp1 = t1
                elif dv1 < 0.0:
                    shed = -dv1
                    next_v2 = vp2 + shed
                    inv_nv2 = 1.0 / next_v2
                    o2_2 = (vp2 * o2_2 + shed * o2_1) * inv_nv2
                    co2_2 = (vp2 * co2_2 + shed * co2_1) * inv_nv2
                    base_2 = (vp2 * base_2 + shed * base_1) * inv_nv2
                    c_hb2 = (vp2 * c_hb2 + shed * c_hb1) * inv_nv2
                    vp2 = next_v2
                    vp1 = t1
            inv_vn0, inv_vn1, inv_vn2 = 1.0 / vn0, 1.0 / vn1, 1.0 / vn2
            inv_van = 1.0 / v_active_new
            d_o2 = (total_target_o2 - (vp0 * o2_0 + vp1 * o2_1 + vp2 * o2_2)) * inv_van
            new_o2 = transport.oxygen
            v_o2_0 = (vp0 * o2_0) * inv_vn0 + d_o2
            v_o2_1 = (vp1 * o2_1) * inv_vn1 + d_o2
            v_o2_2 = (vp2 * o2_2) * inv_vn2 + d_o2
            new_o2[0] = v_o2_0 if v_o2_0 > 0.0 else 0.0
            new_o2[1] = v_o2_1 if v_o2_1 > 0.0 else 0.0
            new_o2[2] = v_o2_2 if v_o2_2 > 0.0 else 0.0
            d_co2 = (target_blood_co2 - (vp0 * co2_0 + vp1 * co2_1 + vp2 * co2_2)) * inv_van
            new_co2 = transport.co2
            v_c0 = (vp0 * co2_0) * inv_vn0 + d_co2
            v_c1 = (vp1 * co2_1) * inv_vn1 + d_co2
            v_c2 = (vp2 * co2_2) * inv_vn2 + d_co2
            new_co2[0] = v_c0 if v_c0 > 0.5 else 0.5
            new_co2[1] = v_c1 if v_c1 > 0.5 else 0.5
            new_co2[2] = v_c2 if v_c2 > 0.5 else 0.5
            d_base = (target_blood_base - (vp0 * base_0 + vp1 * base_1 + vp2 * base_2)) * inv_van
            new_base = transport.base
            new_base[0] = (vp0 * base_0) * inv_vn0 + d_base
            new_base[1] = (vp1 * base_1) * inv_vn1 + d_base
            new_base[2] = (vp2 * base_2) * inv_vn2 + d_base
            d_hb = (total_target_hb - (vp0 * c_hb0 + vp1 * c_hb1 + vp2 * c_hb2)) * inv_van
            new_hb = transport.hb
            v_h0 = (vp0 * c_hb0) * inv_vn0 + d_hb
            v_h1 = (vp1 * c_hb1) * inv_vn1 + d_hb
            v_h2 = (vp2 * c_hb2) * inv_vn2 + d_hb
            new_hb[0] = v_h0 if v_h0 > 0.0 else 0.0
            new_hb[1] = v_h1 if v_h1 > 0.0 else 0.0
            new_hb[2] = v_h2 if v_h2 > 0.0 else 0.0
            transport.set_volumes(vn0, vn1, vn2)
        else:
            # Hemorrhage removes blood proportionally from every pool while keeping stagnant
            # pool concentrations unchanged; IV infusions and donor RBCs distribute across
            # pools continuously with flow (pulm_mix, art_mix) so stagnant pools are never
            # raided and low-flow onset has no cliff at Q = 0 -> 1e-6 L/min.
            v_kept = [ov0 * keep_0, ov1 * keep_0, ov2 * keep_0]
            v_kept_total = v_kept[0] + v_kept[1] + v_kept[2]
            v_full_0 = transport.capillary_fraction * new_vol
            v_full_1 = 0.2 * new_vol
            v_new = [
                v_kept[0] + pulm_mix * (v_full_0 - v_kept[0]),
                v_kept[1] + art_mix * (v_full_1 - v_kept[1]),
                0.0,
            ]
            front_sum = v_new[0] + v_new[1]
            max_front = 0.75 * new_vol
            if front_sum > max_front and front_sum > 0.0:
                shrink = max_front / front_sum
                v_new[0] *= shrink
                v_new[1] *= shrink
                front_sum = max_front
            v_new[2] = max(1e-6, new_vol - front_sum)
            c_o2 = [o2_0, o2_1, o2_2]
            c_co2 = [co2_0, co2_1, co2_2]
            c_base = [base_0, base_1, base_2]
            c_hb = [c_hb0, c_hb1, c_hb2]
            v_pre = list(v_kept)
            # If shrinking front pools to max_front reduces v_new[i] below v_kept[i],
            # transfer that displaced blood and its mass into pool 2 before weighted mixing
            # so zero-flow and low-flow pools conserve O2/CO2/base/Hb continuously.
            for i in (0, 1):
                if v_new[i] < v_pre[i]:
                    shed_cap = v_pre[i] - v_new[i]
                    next_v2 = v_pre[2] + shed_cap
                    if next_v2 > 0.0:
                        c_o2[2] = (v_pre[2] * c_o2[2] + shed_cap * c_o2[i]) / next_v2
                        c_co2[2] = (v_pre[2] * c_co2[2] + shed_cap * c_co2[i]) / next_v2
                        c_base[2] = (v_pre[2] * c_base[2] + shed_cap * c_base[i]) / next_v2
                        c_hb[2] = (v_pre[2] * c_hb[2] + shed_cap * c_hb[i]) / next_v2
                    v_pre[i] = v_new[i]
                    v_pre[2] = next_v2
                    v_kept[i] = v_new[i]
                    v_kept[2] = next_v2
            weights = [pulm_mix * v_new[0], art_mix * v_new[1], v_new[2]]
            weight_sum = weights[0] + weights[1] + weights[2]
            v_new_total = v_new[0] + v_new[1] + v_new[2]
            delta_v = v_new_total - v_kept_total
            # Partition net volume change across perfused pools so v_pre[i] + dv_add[i] == v_new[i];
            # uniform blood stays invariant across 0 <= mix_i <= 1 while stagnant pools remain untouched.
            if delta_v > 1e-12:
                dv_add = [0.0, 0.0, 0.0]
                rem_add = delta_v
                cap_add = [v_new[i] if weights[i] > 0.0 else 0.0 for i in range(3)]
                active_w = list(weights)
                for _ in range(3):
                    w_sum = active_w[0] + active_w[1] + active_w[2]
                    if rem_add <= 1e-12 or w_sum <= 1e-12:
                        break
                    capped_any = False
                    for i in range(3):
                        if active_w[i] <= 0.0:
                            continue
                        share = rem_add * (active_w[i] / w_sum)
                        room = cap_add[i] - dv_add[i]
                        if share >= room - 1e-12:
                            dv_add[i] = cap_add[i]
                            rem_add -= room
                            active_w[i] = 0.0
                            capped_any = True
                    if not capped_any:
                        for i in range(3):
                            if active_w[i] > 0.0:
                                dv_add[i] += rem_add * (active_w[i] / w_sum)
                        break
                target_pre = [max(0.0, v_new[i] - dv_add[i]) for i in range(3)]
                dist_weights = dv_add
            elif delta_v < -1e-12 and weight_sum > 1e-12:
                target_pre = [v_new[i] - delta_v * (weights[i] / weight_sum) for i in range(3)]
                dist_weights = weights
            else:
                target_pre = list(v_new)
                dist_weights = weights
            dist_sum = dist_weights[0] + dist_weights[1] + dist_weights[2]
            if v_kept_total > 0.0:
                v2_cur = v_kept[2]
                # Shed front pools into venous pool first so pool 2 holds all transferable volume.
                for i in (0, 1):
                    dv = target_pre[i] - v_kept[i]
                    if dv < 0.0:
                        shed = min(-dv, v_kept[i])
                        next_v2 = v2_cur + shed
                        if shed > 0.0 and next_v2 > 0.0:
                            c_o2[2] = (v2_cur * c_o2[2] + shed * c_o2[i]) / next_v2
                            c_co2[2] = (v2_cur * c_co2[2] + shed * c_co2[i]) / next_v2
                            c_base[2] = (v2_cur * c_base[2] + shed * c_base[i]) / next_v2
                            c_hb[2] = (v2_cur * c_hb[2] + shed * c_hb[i]) / next_v2
                            v2_cur = next_v2
                            v_pre[i] = v_kept[i] - shed
                for i in (0, 1):
                    dv = target_pre[i] - v_kept[i]
                    if dv > 0.0:
                        draw = min(dv, v2_cur)
                        next_vi = v_kept[i] + draw
                        if draw > 0.0 and next_vi > 0.0:
                            c_o2[i] = (v_kept[i] * c_o2[i] + draw * c_o2[2]) / next_vi
                            c_co2[i] = (v_kept[i] * c_co2[i] + draw * c_co2[2]) / next_vi
                            c_base[i] = (v_kept[i] * c_base[i] + draw * c_base[2]) / next_vi
                            c_hb[i] = (v_kept[i] * c_hb[i] + draw * c_hb[2]) / next_vi
                            v2_cur = max(0.0, v2_cur - draw)
                            v_pre[i] = next_vi
                v_pre[2] = v2_cur

            def _distribute_weighted(
                concs: list[float], target_total: float, out: list[float], floor_val: float | None = None,
            ) -> list[float]:
                pre_amts = [v_pre[i] * concs[i] for i in range(3)]
                delta = target_total - (pre_amts[0] + pre_amts[1] + pre_amts[2])
                for i in range(3):
                    if dist_weights[i] <= 0.0 or dist_sum <= 1e-12:
                        out[i] = max(floor_val, concs[i]) if floor_val is not None else concs[i]
                    else:
                        val = (pre_amts[i] + (dist_weights[i] / dist_sum) * delta) / v_new[i]
                        out[i] = max(floor_val, val) if floor_val is not None else val
                return out

            new_o2 = _distribute_weighted(c_o2, total_target_o2, transport.oxygen, 0.0)
            new_co2 = _distribute_weighted(c_co2, target_blood_co2, transport.co2, 0.5)
            new_base = _distribute_weighted(c_base, target_blood_base, transport.base, None)
            new_hb = _distribute_weighted(c_hb, total_target_hb, transport.hb, 0.0)
            transport.set_volumes(v_new[0], v_new[1], v_new[2])
        transport.extracellular_volume = fluids.interstitial_l
        self._pulm_hb = new_hb[0] * (1.0 - self._pulm_methb_fraction)
        self._arterial_hb = new_hb[1]
        self._arterial_hb_o2 = new_hb[1] * (1.0 - self._arterial_methb_fraction)
        self._oxygen_hb = new_hb[2] * (1.0 - self._methb_fraction)
        if self._pulm_alb is None:
            self._pulm_alb = p_alb
            self._pulm_pi = pi_conc
        elif pulm_mix > 0.0:
            self._pulm_alb += pulm_mix * (p_alb - self._pulm_alb)
            self._pulm_pi = (
                pi_conc
                if self._pulm_pi is None
                else self._pulm_pi + pulm_mix * (pi_conc - self._pulm_pi)
            )
        self._synced_fluid_alb = p_alb
        self._synced_fluid_pi = pi_conc
        self._fluid_synced_for_step = True

        transport.extracellular_co2 = total_target_co2 - transport.blood_amount(transport.co2) - parked_co2
        blood_base = transport.blood_amount(transport.base)
        transport.extracellular_base = fluids.base_meq - blood_base - parked_base

        i_l = fluids.interstitial_l
        i_alb = fluids.interstitial_albumin_g / i_l
        i_cell = fluids.cell_buffer_mmol / i_l
        fc0, fc1, fc2, fc3, fc4, fc5, fc6, fc7 = self._fluid_composition
        if (
            abs(hb - fc0) > 1e-4 * max(1.0, abs(fc0))
            or abs(hct - fc1) > 1e-4 * max(1.0, abs(fc1))
            or abs(p_alb - fc2) > 1e-4 * max(1.0, abs(fc2))
            or abs(pi_conc - fc3) > 1e-4 * max(1.0, abs(fc3))
            or abs(fc4) > 1e-4 * max(1.0, abs(fc4))
            or abs(i_alb - fc5) > 1e-4 * max(1.0, abs(fc5))
            or abs(pi_conc - fc6) > 1e-4 * max(1.0, abs(fc6))
            or abs(i_cell - fc7) > 1e-4 * max(1.0, abs(fc7))
        ):
            self._fluid_composition = (hb, hct, p_alb, pi_conc, 0.0, i_alb, pi_conc, i_cell)
            self._plasma_buffers = PlasmaBuffers(p_alb, pi_conc)
            self._extracellular_buffers = PlasmaBuffers(i_alb, pi_conc, i_cell)
            self._set_blood_composition(hb, hct)
        self._rebalance_base_above_floor(venous_only=venous_only, exclude_pulmonary=no_pulm_flow)
        if park_after:
            self._park_circuit_blood(target_iso_l)
            parked_vol = self._parked_circuit_vol_l
            parked_base = parked_vol * self._parked_circuit_base
        fluids.blood_base_meq_l = transport.blood_amount(transport.base) / transport.blood_volume

    def sync_fluid_balance_now(
        self,
        hb: float,
        hct: float,
        blood_volume_ml: float,
        *,
        circulation: float = 1.0,
        pulmonary_flow: float | None = None,
        isolated_volume_ml: float = 0.0,
    ) -> None:
        """Apply immediate fluid-balance acid-base/Hb dilution and publish blood gases without stepping lung gas."""
        self.update_fluid_balance(
            hb,
            hct,
            blood_volume_ml,
            circulation=circulation,
            pulmonary_flow=pulmonary_flow,
            isolated_volume_ml=isolated_volume_ml,
        )
        self._fluid_synced_for_step = False
        circ = clamp01(circulation)
        transport = self.gas_transport
        t_co2 = transport.co2
        t_o2 = transport.oxygen
        t_base = transport.base
        temp_now = self._temp_c
        fluids = self.fluids
        dpg_1 = fluids.arterial_rbc_23dpg_fraction if fluids is not None else 1.0
        dpg_2 = fluids.rbc_23dpg_fraction if fluids is not None else 1.0
        changed = False
        if circ > 0.0:
            hb_1 = self._arterial_hb_o2
            chem_1 = self._chemistry_for_pool(1)
            cached_1 = self._blood_pool_cache[1]
            if cached_1 is not None:
                ck = cached_1[0]
                need_1 = (
                    ck[0] != chem_1
                    or ck[5] != temp_now
                    or ck[6] != dpg_1
                    or ck[7] != self._arterial_methb_fraction
                    or abs(t_co2[1] - ck[1]) > 1e-5
                    or abs(t_o2[1] - ck[2]) > 1e-6
                    or abs(t_base[1] - ck[3]) > 1e-5
                    or abs(hb_1 - ck[4]) > 1e-4
                )
            else:
                need_1 = True
            if need_1:
                self._resolve_blood_pool(1, hb_1, chem=chem_1)
                changed = True
        hb_2 = self._oxygen_hb
        chem_2 = self._chemistry_for_pool(2)
        cached_2 = self._blood_pool_cache[2]
        if cached_2 is not None:
            ck = cached_2[0]
            need_2 = (
                ck[0] != chem_2
                or ck[5] != temp_now
                or ck[6] != dpg_2
                or ck[7] != self._methb_fraction
                or abs(t_co2[2] - ck[1]) > 1e-5
                or abs(t_o2[2] - ck[2]) > 1e-6
                or abs(t_base[2] - ck[3]) > 1e-5
                or abs(hb_2 - ck[4]) > 1e-4
            )
        else:
            need_2 = True
        if need_2:
            self._resolve_blood_pool(2, hb_2, chem=chem_2)
            changed = True
        if changed:
            self._publish_blood_gases()

    def _sync_pool_temperature_fast(self, index: int, hb: float, old_temp: float, old_sol: float) -> bool:
        """Update (po2, sat, p50) via implicit Bohr/solubility shift for tiny temperature deltas.

        Returns True when the pool was just solved at old_temp and the resulting Haldane
        saturation shift is small enough that 37 C (pH, PCO2) stay exact within tolerance.
        """
        old_p50 = self._blood_p50[index]
        if old_p50 <= 0.0 or hb <= 0.0:
            return False
        if index == 1:
            methb = self._arterial_methb_fraction
            dpg = self.fluids.arterial_rbc_23dpg_fraction if self.fluids is not None else 1.0
        else:
            methb = self._methb_fraction
            dpg = self.fluids.rbc_23dpg_fraction if self.fluids is not None else 1.0
        cached = self._blood_pool_cache[index]
        if cached is None:
            return False
        transport = self.gas_transport
        chem = self._chemistry_for_pool(index)
        ck = cached[0]
        if (
            ck[0] != chem
            or ck[5] != old_temp
            or ck[6] != dpg
            or ck[7] != methb
            or abs(transport.co2[index] - ck[1]) > 1e-5
            or abs(transport.oxygen[index] - ck[2]) > 1e-6
            or abs(transport.base[index] - ck[3]) > 1e-5
            or abs(hb - ck[4]) > 1e-4
        ):
            return False
        new_p50 = self._acid_base_p50(
            self._blood_ph[index],
            self._blood_pressures[index],
            methb_fraction=methb,
            dpg_fraction=dpg,
        )
        dsol = self._o2_solubility_now - old_sol
        if abs(new_p50 - old_p50) > 1e-4 * old_p50 or abs(dsol) > 1e-7:
            return False
        shifted = _blood_bohr_shift_update(
            self._blood_po2[index],
            self._blood_saturations[index],
            old_p50,
            new_p50,
            hb,
            self._o2_solubility_now,
            dsol=dsol,
        )
        if shifted is None:
            return False
        new_po2, new_sat = shifted
        if abs(new_sat - self._blood_saturations[index]) > 1e-6:
            return False
        self._blood_po2[index] = new_po2
        self._blood_saturations[index] = new_sat
        self._blood_p50[index] = new_p50
        self._blood_p50_env[index] = (self._temp_c, dpg, methb)
        self._blood_pool_cache[index] = (
            (chem, ck[1], ck[2], ck[3], ck[4], self._temp_c, dpg, methb),
            (self._blood_pressures[index], self._blood_ph[index], new_po2, new_sat, new_p50, self._blood_hco3[index]),
        )
        return True

    def sync_temperature(self, temp_c: float, *, circulation: float = 1.0) -> None:
        """Refresh in-vivo temperature-corrected blood gases without advancing lung exchange."""
        if math.isnan(temp_c):
            return
        new_t = clamp_finite(temp_c, 12.0, 44.0, self._temp_c)
        if abs(new_t - self._temp_c) <= 1e-12:
            return
        old_temp = self._temp_c
        old_o2_solubility = self._o2_solubility_now
        self._temp_c = new_t
        self._pco2_temp_scale_now = self._temperature_pco2_scale(new_t)
        self._temperature_p50_now = self._temperature_p50(new_t)
        self._o2_solubility_now = _blood_temperature_o2_solubility(new_t)
        circ = clamp01(circulation)
        if circ > 0.0:
            if not self._sync_pool_temperature_fast(1, self._arterial_hb_o2, old_temp, old_o2_solubility):
                self._resolve_blood_pool(1, self._arterial_hb_o2)
        else:
            art_dpg = self.fluids.arterial_rbc_23dpg_fraction if self.fluids is not None else 1.0
            art_p50 = self._acid_base_p50(
                self._blood_ph[1],
                self._blood_pressures[1],
                methb_fraction=self._arterial_methb_fraction,
                dpg_fraction=art_dpg,
            )
            if abs(art_p50 - self._blood_p50[1]) > 1e-12 or self._o2_solubility_now != old_o2_solubility:
                art_po2, art_sat = _blood_po2_and_sat_from_content(
                    self.gas_transport.oxygen[1],
                    self._arterial_hb_o2,
                    art_p50,
                    self._blood_po2[1],
                    solubility=self._o2_solubility_now,
                )
                self._blood_p50[1] = art_p50
                self._blood_p50_env[1] = (self._temp_c, art_dpg, self._arterial_methb_fraction)
                self._blood_po2[1] = art_po2
                self._blood_saturations[1] = art_sat
                self._blood_pool_cache[1] = None
        if not self._sync_pool_temperature_fast(2, self._oxygen_hb, old_temp, old_o2_solubility):
            self._resolve_blood_pool(2, self._oxygen_hb)
        self._publish_blood_gases()
        if self._va_regional_pools is not None:
            self._resolve_va_regional_pools(new_t)

    @staticmethod
    def _composition(hb: float, hct: float, plasma: PlasmaBuffers, interstitial: PlasmaBuffers) -> tuple[float, ...]:
        return (hb, hct, plasma.albumin_g_l, plasma.phosphate_mmol_l, plasma.cellular_mmol_l,
                interstitial.albumin_g_l, interstitial.phosphate_mmol_l, interstitial.cellular_mmol_l)

    @property
    def va_baseline(self) -> float:
        """Resting alveolar ventilation derived from baseline breath rate and volume."""
        return max(0.1, (self.vt_0 / 1000.0 - self.vd_deadspace) * self.rr_0)

    def _set_low_vq(
        self,
        unconscious: float,
        airway_pressure: float,
        vq_mismatch: float = 0.0,
        pao2_alv: float | None = None,
    ) -> None:
        unconscious = clamp01(unconscious)
        self._anesthetized = max(self._anesthetized, unconscious)
        closed = max(unconscious, self.postoperative_closure * self._anesthetized)
        closure = closed * clamp01(1.0 - airway_pressure / self.airway_opening_pressure)
        vq_clamped = clamp01(vq_mismatch)
        hyperoxia = (
            clamp01((pao2_alv - 140.0) / 480.0)
            if pao2_alv is not None and vq_clamped > 0.0
            else 0.0
        )
        # Bronchospastic low-V/Q perfusion rises superlinearly with severity and
        # expands under hyperoxia as HPV releases (Ballester 1989; Rodríguez-Roisin 1989).
        bronch_vq = (self.LOW_VQ_AIRWAY + 0.10 * vq_clamped) * vq_clamped
        bronch_vq *= 1.0 + hyperoxia * (1.05 - 0.85 * vq_clamped)
        airway = min(
            0.35,
            self.low_vq_awake
            + unconscious * self.low_vq_anesthesia_base
            + closure * self.low_vq_closure
            + bronch_vq,
        )
        self.low_vq_fraction = min(0.85, airway + self.low_vq_copd)
        self._low_vq_share = min(1.0, self.low_vq_fraction / max(1e-6, 1.0 - self.shunt_fraction))
        scale = self._low_vq_share / self.low_vq_fraction if self.low_vq_fraction else 0.0
        self._low_vq_units[0].share = airway * scale
        self._low_vq_units[1].share = self.low_vq_copd * scale

    def _seed_capillary_oxygen(self, extraction: float) -> tuple[float, float, float]:
        """Capillary O2 content, and the PO2 and saturation of the mixed blood, at a venous extraction."""
        hb, alveolar = self._oxygen_hb, self.state.p_alveolar_o2
        content = _blood_oxygen_content(
            max(0.0, alveolar - self.aa_grad_base), hb, self._p50, solubility=self._o2_solubility_now
        )[0]
        for _ in range(50):
            previous = content
            low = self._low_vq_oxygen(alveolar, max(0.0, content - extraction), hb, self._p50)
            content, _, po2, _ = self._capillary_oxygen(alveolar, hb, self._p50, self.aa_grad_base, low)
            if abs(content - previous) < 1e-12:
                po2, sat = _blood_po2_and_sat_from_content(content, hb, self._p50, po2, solubility=self._o2_solubility_now)
                return content, po2, sat
        raise RuntimeError("Capillary O2 seed did not converge")

    def equilibrate_oxygen(
        self,
        fio2: float,
        unconscious: float = 0.0,
        airway_pressure: float = 0.0,
        fin2: float | None = None,
        *,
        shunt_fraction: float | None = None,
    ) -> None:
        """Seed lung and blood oxygen after an explicitly equilibrated exposure."""
        if math.isnan(fio2):
            return
        fio2 = clamp_finite(fio2, 0.0, 1.0, 0.21)
        unconscious = clamp_finite(unconscious, 0.0, 1.0, 0.0)
        airway_pressure = clamp_finite(airway_pressure, -20.0, 100.0, 0.0)
        if shunt_fraction is not None and not math.isnan(shunt_fraction):
            self.shunt_fraction = clamp_finite(shunt_fraction, 0.0, 0.95, self.shunt_fraction)
        self._set_low_vq(unconscious, airway_pressure)
        self.state.p_alveolar_o2 = max(
            0.0,
            fio2 * self._atm_dry - self.state.p_alveolar_co2 * (fio2 + (1.0 - fio2) / self.rq),
        )
        if fin2 is None or math.isnan(fin2):
            self.alveolar_fn2 = clamp01(1.0 - (self.state.p_alveolar_o2 + self.state.p_alveolar_co2) / self._atm_dry)
        else:
            self.alveolar_fn2 = clamp_finite(fin2, 0.0, 1.0, 0.0)
        hb = self._oxygen_hb
        extraction = self.vco2 / self.rq / 1000.0 / self.baseline_co_l_min
        shunt = self.shunt_fraction
        content = self._seed_capillary_oxygen(extraction / max(0.05, 1.0 - shunt))[0]
        venous = max(0.0, content - extraction / max(0.05, 1.0 - shunt))
        arterial = (1.0 - shunt) * content + shunt * venous
        self.gas_transport.oxygen = [content, arterial, venous]
        self._blood_p50_env = [None, None, None]
        for index, oxygen in enumerate(self.gas_transport.oxygen):
            po2, sat = _blood_po2_and_sat_from_content(
                oxygen, hb, self._blood_p50[index], self._blood_po2[index], solubility=self._o2_solubility_now
            )
            self._blood_po2[index] = po2
            self._blood_saturations[index] = sat
        self.state.p_arterial_o2 = self._blood_po2[1]
        self.state.sao2 = 100.0 * self._blood_saturations[1]
        self._apneic_gas_deficit_l = 0.0
        self._pending_mech_absorption_btps_l = 0.0
        self._arterial_hb = hb
        self._arterial_hb_o2 = hb
        self._pulm_hb = hb
        self.gas_transport.hb = [self.baseline_hb] * 3

    def equilibrate_blood_gases(self, cardiac_output: float, production_l_min: float) -> None:
        """Seed blood and tissues for a specified maintenance history."""
        if (
            not math.isfinite(cardiac_output)
            or not math.isfinite(production_l_min)
            or cardiac_output <= 0.0
            or production_l_min < 0.0
        ):
            return
        self._unbuffered_acid_meq = 0.0
        transport = self.gas_transport
        hb = self._oxygen_hb
        transport.hb = [self.baseline_hb] * 3
        reference = self.chemistry.evaluate(self.patient.pregnancy.ph, self.paco2_setpoint, 0.98)
        transport.base = [reference.buffer_base] * 3
        # Van Slyke equation, as reported by blood gas analyzers.
        self._reference_base_excess = standard_base_excess(reference.ph, reference.plasma_bicarbonate)
        systemic = production_l_min * (1.0 - self.LUNG_TISSUE_FRACTION)
        shunt = self.shunt_fraction
        extraction = systemic / self.rq / cardiac_output
        cap_extract = extraction / max(0.05, 1.0 - shunt)
        oxygen, capillary, saturation = self._seed_capillary_oxygen(cap_extract)
        venous_o2 = max(0.0, oxygen - cap_extract)
        arterial_o2 = (1.0 - shunt) * oxygen + shunt * venous_o2
        transport.oxygen = [oxygen, arterial_o2, venous_o2]
        pco2_37 = self.state.p_alveolar_co2 / self._pco2_temp_scale_now
        arterial = self.chemistry.solve(pco2_37, saturation, reference.buffer_base)
        co2_diff = systemic / _CO2_L_PER_MMOL / cardiac_output
        cap_co2 = max(1.0, arterial.total_co2 - (shunt / max(0.05, 1.0 - shunt)) * co2_diff)
        venous_co2 = arterial.total_co2 + co2_diff
        transport.co2 = [cap_co2, arterial.total_co2, venous_co2]
        _, venous_saturation = _blood_po2_and_sat_from_content(
            transport.oxygen[2], hb, self._p50, 40.0, solubility=self._o2_solubility_now
        )
        venous = self.chemistry.solve_contents(venous_co2, reference.buffer_base, venous_saturation, 46.0, 7.36)
        co2, base, _, _ = extracellular_contents(
            venous.blood.ph, venous.pco2, self._extracellular_buffers,
        )
        transport.extracellular_co2 = transport.extracellular_volume * co2
        transport.extracellular_base = transport.extracellular_volume * base
        self._reference_extracellular_base = base
        self._extracellular_ph = venous.blood.ph
        self._extracellular_pco2 = venous.pco2
        self._blood_pressures[0], self._blood_ph[0] = pco2_37, arterial.ph
        self._blood_po2[0], self._blood_saturations[0] = capillary, saturation
        self._blood_p50_env = [None, None, None]
        self._resolve_blood_pool(1, hb)
        self._resolve_blood_pool(2, hb)
        transport.seed_tissues(arterial.total_co2, cardiac_output, systemic,
                               self.chemistry, self._blood_saturations[2])
        self._pulmonary_o2_uptake = production_l_min / self.rq
        self._pulmonary_co2_delivery = production_l_min
        self._publish_blood_gases()
        if self.fluids is not None:
            donor_chem = BloodChemistry(self._donor_mchc_g_dl * 0.55 / _HB_G_DL_PER_MMOL_L, 0.55)
            donor = donor_chem.evaluate(STORED_BLOOD_PH, STORED_BLOOD_PCO2, STORED_BLOOD_SO2)
            donor_normal = donor_chem.evaluate(7.4, 40.0, 0.98)
            plasma_carbon = donor.plasma_bicarbonate * (1.0 + 10.0**(6.1 - STORED_BLOOD_PH))
            self._donor_rbc_co2 = (donor.total_co2 - 0.45 * plasma_carbon) / 0.55
            self.fluids.seed_base(
                transport.base_meq,
                donor.rbc_base,
                reference.buffer_base,
                donor_normal.rbc_base,
                donor_chem=donor_chem,
                donor_rbc_co2_default=self._donor_rbc_co2,
            )
            self._urine_carbon_applied = 0.0
            self._organic_carbon_applied = self.fluids.metabolized_organic_carbon_mmol

    def _gas_volume_at(self, frc_l: float, deficit_l: float) -> float:
        return max(
            self.vd_deadspace,
            frc_l * self._exchangeable_frc_fraction - deficit_l / self._btps_to_stpd,
        )

    @property
    def gas_volume_l(self) -> float:
        """Lung gas volume, L BTPS.

        Absorption behind a closed airway shrinks the lung at atmospheric
        pressure until only the conducting airways hold gas; further absorption
        lowers alveolar pressure.
        """
        return self._gas_volume_at(self.frc, self._apneic_gas_deficit_l)

    def consume_mechanical_absorption_l(self) -> float:
        """Return and clear pending unreplaced alveolar gas absorption (BTPS L)."""
        absorbed = self._pending_mech_absorption_btps_l
        self._pending_mech_absorption_btps_l = 0.0
        return absorbed

    def reconcile_collapse_deficit(
        self, volume_change: float, deficit_l: float | None = None
    ) -> tuple[float, float]:
        """Return (exhaled BTPS volume change L, remaining STPD deficit L)."""
        deficit = self._apneic_gas_deficit_l if deficit_l is None else deficit_l
        if volume_change < 0.0 and deficit > 0.0:
            absorbed = min(-volume_change, deficit / self._btps_to_stpd)
            return volume_change + absorbed, max(0.0, deficit - absorbed * self._btps_to_stpd)
        return volume_change, deficit

    @property
    def btps_to_stpd(self) -> float:
        """Conversion factor from BTPS lung volume to STPD gas volume."""
        return self._btps_to_stpd

    @staticmethod
    def effective_va(alveolar_ventilation: float, vq_mismatch: float) -> float:
        """Effective alveolar ventilation (L/min) after V/Q mismatch."""
        return max(0.0, alveolar_ventilation) * (1.0 - 0.6 * clamp01(vq_mismatch))

    def _washout_stpd_l(
        self,
        airway_patency: float,
        n2o_uptake_l_min: float,
        dt: float,
        deficit_l: float | None = None,
    ) -> float:
        """Net outward tracheal gas evolution (STPD L) over dt when blood evolves more gas than it absorbs."""
        if dt <= 0.0:
            return 0.0
        patency = clamp01(airway_patency)
        if patency <= 0.0:
            return 0.0
        apneic_patency = clamp01(patency / 0.05)
        metabolic_net = self._pulmonary_o2_uptake - self._pulmonary_co2_delivery
        net_blood_uptake = metabolic_net + n2o_uptake_l_min * self._btps_to_stpd
        if net_blood_uptake >= 0.0:
            return 0.0
        deficit = self._apneic_gas_deficit_l if deficit_l is None else max(0.0, deficit_l)
        evolved_l = -net_blood_uptake * dt / 60.0
        return max(0.0, evolved_l - deficit) * apneic_patency

    def _apneic_inflow_components(
        self,
        airway_patency: float,
        n2o_uptake_l_min: float,
        dt: float,
        remaining_flow_limit: float | None = None,
        deficit_l: float | None = None,
    ) -> tuple[float, float, float]:
        """Return (ongoing_o2_inflow, deficit_refill, n2o_inflow) in STPD L/min."""
        patency = clamp01(airway_patency)
        apneic_patency = clamp01(patency / 0.05)
        n2o_stpd_l_min = n2o_uptake_l_min * self._btps_to_stpd
        metabolic_net = self._pulmonary_o2_uptake - self._pulmonary_co2_delivery
        net_blood_uptake = metabolic_net + n2o_stpd_l_min
        if net_blood_uptake <= 0.0:
            apneic_inflow = 0.0
            n2o_inflow = 0.0
        elif n2o_stpd_l_min >= 0.0:
            if metabolic_net >= 0.0:
                apneic_inflow = metabolic_net * apneic_patency
                n2o_inflow = n2o_stpd_l_min * apneic_patency
            else:
                apneic_inflow = 0.0
                n2o_inflow = net_blood_uptake * apneic_patency
        else:
            apneic_inflow = net_blood_uptake * apneic_patency
            n2o_inflow = 0.0
        deficit = self._apneic_gas_deficit_l if deficit_l is None else max(0.0, deficit_l)
        evolved_l = max(0.0, -net_blood_uptake) * dt / 60.0 if dt > 0.0 else 0.0
        deficit_eff = max(0.0, deficit - evolved_l)
        refill_conductance = patency * patency * patency
        refill_want = (
            deficit_eff * (-math.expm1(-refill_conductance * dt / 0.5)) * 60.0 / dt
            if dt > 0.0 and deficit_eff > 0.0
            else 0.0
        )
        if remaining_flow_limit is not None:
            cap = max(0.0, remaining_flow_limit)
            ongoing = apneic_inflow + n2o_inflow
            if ongoing > cap:
                scale = cap / ongoing
                apneic_inflow *= scale
                n2o_inflow *= scale
                refill_l_min = 0.0
            else:
                refill_l_min = min(refill_want, cap - ongoing)
        else:
            refill_l_min = refill_want
        return apneic_inflow, refill_l_min, n2o_inflow

    def passive_exchange_terms(
        self,
        lung_volume_l: float | None,
        airway_patency: float,
        agent_uptake_l_min: float,
        dt: float,
        apneic_flow_limit_l_min: float | None = None,
        *,
        fallback_flow_cap: float | None = None,
        frc_l: float | None = None,
        deficit_l: float | None = None,
    ) -> PassiveExchangeTerms:
        """Compute FRC volume change, collapse reconciliation, apneic inflow, and washout for one step."""
        patency = clamp01(airway_patency)
        agent_uptake_l_min = clamp_finite(agent_uptake_l_min, -50.0, 50.0, 0.0)
        dt = min(dt, 3600.0) if (math.isfinite(dt) and dt > 0.0) else 0.0
        base_frc = self.frc if frc_l is None else frc_l
        volume_change, remaining_limit = self._frc_volume_change_l(
            lung_volume_l, patency, dt, apneic_flow_limit_l_min, frc_l=base_frc,
        )
        if remaining_limit is None:
            remaining_limit = fallback_flow_cap
        exhaled_vc, deficit_before_refill = self.reconcile_collapse_deficit(
            volume_change * self._exchangeable_frc_fraction, deficit_l,
        )
        apneic_inflow, refill_l_min, agent_inflow = self._apneic_inflow_components(
            patency, agent_uptake_l_min, dt, remaining_limit, deficit_l=deficit_before_refill,
        )
        washout_stpd = self._washout_stpd_l(
            patency, agent_uptake_l_min, dt, deficit_l=deficit_before_refill,
        )
        deficit_after_refill = max(0.0, deficit_before_refill - refill_l_min * dt / 60.0)
        gas_vol = self._gas_volume_at(base_frc + volume_change, deficit_after_refill)
        passive_o2_btps = (apneic_inflow + refill_l_min) / self._btps_to_stpd
        if washout_stpd > 0.0 and dt > 0.0:
            companion_btps = -(washout_stpd * 60.0 / dt) / self._btps_to_stpd
        else:
            companion_btps = agent_inflow / self._btps_to_stpd
        return PassiveExchangeTerms(
            volume_change_l=volume_change,
            exhaled_vc_btps_l=exhaled_vc,
            deficit_before_refill_l=deficit_before_refill,
            deficit_after_refill_l=deficit_after_refill,
            gas_vol_l=gas_vol,
            apneic_inflow_stpd_l_min=apneic_inflow,
            refill_stpd_l_min=refill_l_min,
            agent_inflow_stpd_l_min=agent_inflow,
            washout_stpd_l=washout_stpd,
            passive_o2_btps_l_min=passive_o2_btps,
            companion_btps_l_min=companion_btps,
            passive_stpd_l_min=apneic_inflow + refill_l_min + agent_inflow,
            remaining_flow_limit=remaining_limit,
        )

    def _low_vq_unit(self, unit: _LowVQUnit, alveolar_po2: float, venous_o2: float, hb: float,
                     p50: float) -> tuple[float, float, float, float, float]:
        """Alveolar PO2, and low V/Q end-capillary PO2 and saturation with their slopes per mmHg of it.

        The units draw alveolar gas, and net gas uptake, O2 uptake less CO2 output, draws in more:
        C(P) - Cv = k (PA - P) / (1 - (1 - RQ) PA / Pdry), with k from the unit's V/Q.
        Whole-body RQ stands in for each unit's exchange ratio.
        """
        solubility = self._o2_solubility_now
        net_uptake = 1.0 - self.rq
        denominator = max(self._atm_dry * self.rq, self._atm_dry - net_uptake * alveolar_po2)
        exchange = unit.ratio * self._gas_capacity_per_l * self._atm_dry / denominator
        target = venous_o2 + exchange * alveolar_po2
        bound_capacity = _O2_PER_HB * hb
        sol_plus_ex = solubility + exchange
        lower, upper = 0.0, max(800.0, target / sol_plus_ex)
        pressure = min(max(unit.po2, 1e-6), upper)
        exp_fn = math.exp
        log_fn = math.log
        decay = _O2_EXP_DECAY
        log_p50 = log_fn(p50)
        for _ in range(40):
            correction = 1.20 * exp_fn(-pressure * decay)
            exponent = 2.82 - correction
            log_p_over_p50 = log_fn(pressure) - log_p50
            log_ratio = -exponent * log_p_over_p50
            if log_ratio >= 700.0:
                saturation = 0.0
                slope = 0.0
            elif log_ratio <= -700.0:
                saturation = 1.0
                slope = 0.0
            else:
                saturation = 1.0 / (1.0 + exp_fn(log_ratio))
                raw_slope = exponent / pressure + decay * correction * log_p_over_p50
                d_s = saturation * (1.0 - saturation) * raw_slope
                slope = d_s if d_s > 0.0 else 0.0
            residual = bound_capacity * saturation + sol_plus_ex * pressure - target
            derivative = bound_capacity * slope + sol_plus_ex
            if residual > 0.0:
                upper = pressure
            else:
                lower = pressure
            if abs(residual) < 1e-12:
                break
            step = residual / derivative
            candidate = pressure - step
            if abs(residual) < 1e-7 and lower < candidate < upper:
                pressure = candidate
                saturation = clamp01(saturation - slope * step)
                break
            pressure = candidate if lower < candidate < upper else (lower + upper) / 2.0
        else:
            raise RuntimeError("Low V/Q unit O2 solve did not converge")
        unit.po2 = pressure
        rise = exchange * max(0.0, self._atm_dry - net_uptake * pressure) / denominator / derivative
        return alveolar_po2, pressure, saturation, rise, slope * rise

    def _low_vq_oxygen(self, alveolar_po2: float, venous_o2: float, hb: float,
                       p50: float) -> tuple[float, float, float, float, float] | None:
        """Flow-weighted mix of the low V/Q units, keeping each unit's response to alveolar PO2."""
        if not self._low_vq_share:
            return None
        po2 = saturation = po2_slope = saturation_slope = 0.0
        for unit in self._low_vq_units:
            if unit.share:
                _, pressure, sat, pressure_rise, sat_rise = self._low_vq_unit(unit, alveolar_po2, venous_o2, hb, p50)
                weight = unit.share / self._low_vq_share
                po2 += weight * pressure
                saturation += weight * sat
                po2_slope += weight * pressure_rise
                saturation_slope += weight * sat_rise
        return alveolar_po2, po2, saturation, po2_slope, saturation_slope

    def _capillary_oxygen(
        self,
        alveolar_po2: float,
        hb: float,
        p50: float,
        gradient: float,
        low: tuple[float, float, float, float, float] | None,
        *,
        need_slope: bool = True,
        venous_po2: float | None = None,
    ) -> tuple[float, float, float, float]:
        """Mixed end-capillary O2 content, its slope per mmHg of alveolar PO2, PO2, and saturation.

        Low V/Q units follow a _low_vq_oxygen solution, linear in alveolar PO2. The PO2 weights
        each stream's dissolved O2, so it and the saturation reproduce the content.
        """
        solubility = self._o2_solubility_now
        if venous_po2 is not None and alveolar_po2 < venous_po2 + gradient:
            if alveolar_po2 <= venous_po2:
                po2 = alveolar_po2
                po2_dp = 1.0
            else:
                po2 = venous_po2
                po2_dp = 0.0
        else:
            po2 = alveolar_po2 - gradient
            po2_dp = 1.0
        if po2 < 0.0:
            po2 = 0.0
            po2_dp = 0.0
        if need_slope:
            saturation, slope = _blood_saturation_gradient(po2, p50)
            slope = (_O2_PER_HB * hb * slope + solubility) * po2_dp if po2_dp > 0.0 else 0.0
        else:
            saturation = _blood_saturation_at_p50(po2, p50)
            slope = 0.0
        if low is not None:
            share = self._low_vq_share
            reference, low_po2, low_saturation, po2_slope, saturation_slope = low
            shift = alveolar_po2 - reference
            raw_low_po2 = low_po2 + po2_slope * shift
            raw_low_sat = low_saturation + saturation_slope * shift
            clamped_low_po2 = raw_low_po2 if raw_low_po2 > 0.0 else 0.0
            clamped_low_sat = clamp01(raw_low_sat)
            po2 += share * (clamped_low_po2 - po2)
            saturation += share * (clamped_low_sat - saturation)
            if need_slope:
                eff_po2_slope = po2_slope if raw_low_po2 > 0.0 else 0.0
                eff_sat_slope = saturation_slope if 0.0 < raw_low_sat < 1.0 else 0.0
                slope += share * (_O2_PER_HB * hb * eff_sat_slope + solubility * eff_po2_slope - slope)
        return _O2_PER_HB * hb * saturation + solubility * po2, slope, po2, saturation

    def _resolve_blood_pool(
        self, index: int, hb: float, *, chem: BloodChemistry | None = None,
    ) -> None:
        transport = self.gas_transport
        if index == 0:
            methb = self._pulm_methb_fraction
            dpg = self._pulm_dpg_fraction if self.fluids is not None else 1.0
        elif index == 1:
            methb = self._arterial_methb_fraction
            dpg = self.fluids.arterial_rbc_23dpg_fraction if self.fluids is not None else 1.0
        else:
            methb = self._methb_fraction
            dpg = self.fluids.rbc_23dpg_fraction if self.fluids is not None else 1.0
        if chem is None:
            chem = self._chemistry_for_pool(index)
        co2_val = transport.co2[index]
        o2_val = transport.oxygen[index]
        base_val = transport.base[index]
        cache_key = (chem, co2_val, o2_val, base_val, hb, self._temp_c, dpg, methb)
        cached = self._blood_pool_cache[index]
        if cached is not None and cached[0] == cache_key:
            pco2, ph, po2, saturation, p50, hco3 = cached[1]
            self._blood_pressures[index], self._blood_ph[index] = pco2, ph
            self._blood_po2[index], self._blood_saturations[index] = po2, saturation
            self._blood_p50[index] = p50
            self._blood_p50_env[index] = (self._temp_c, dpg, methb)
            self._blood_hco3[index] = hco3
            if index == 1:
                self.state.hco3 = hco3
            return
        env = (self._temp_c, dpg, methb)
        p50_guess = self._blood_p50[index] if self._blood_p50_env[index] == env else None
        pco2, ph, po2, saturation, p50, hco3 = _blood_resolve_contents(
            chem,
            co2_val,
            o2_val,
            base_val,
            hb,
            self._temp_c,
            self._blood_pressures[index],
            self._blood_ph[index],
            self._blood_po2[index],
            temp_p50=self._temperature_p50_now,
            pco2_scale=self._pco2_temp_scale_now,
            solubility=self._o2_solubility_now,
            dpg_fraction=dpg,
            methb_fraction=methb,
            p50_guess=p50_guess,
        )
        self._blood_pressures[index], self._blood_ph[index] = pco2, ph
        self._blood_po2[index], self._blood_saturations[index] = po2, saturation
        self._blood_p50[index] = p50
        self._blood_p50_env[index] = env
        self._blood_hco3[index] = hco3
        self._blood_pool_cache[index] = (cache_key, (pco2, ph, po2, saturation, p50, hco3))
        if index == 1:
            self.state.hco3 = hco3

    def _exchange_extracellular(self, hb: float, contacted_l: float) -> None:
        """Equilibrate venous blood renewed by flow with extracellular fluid and mix it back.

        The fluid is far larger than the renewed blood, so the blood's saturation is
        taken at the fluid's last affinity. The fluid takes the opposite change, so CO2
        and base are conserved at any tolerance.
        """
        if contacted_l < 1e-12:
            return
        transport = self.gas_transport
        ph, pco2 = self._extracellular_ph, self._extracellular_pco2
        p50 = self._acid_base_p50(ph, pco2)
        pool2_p50 = self._blood_p50[2]
        shifted = (
            _blood_bohr_shift_update(
                self._blood_po2[2],
                self._blood_saturations[2],
                pool2_p50,
                p50,
                hb,
                self._o2_solubility_now,
            )
            if (
                pool2_p50 > 0.0
                and abs(p50 - pool2_p50) <= 1e-4 * pool2_p50
                and self._blood_pool_cache[2] is not None
                and self._blood_pool_cache[2][0][2] == transport.oxygen[2]
                and self._blood_pool_cache[2][0][4] == hb
                and self._blood_pool_cache[2][0][5] == self._temp_c
            )
            else None
        )
        if shifted is not None:
            venous_sat = shifted[1]
        else:
            _, venous_sat = _blood_po2_and_sat_from_content(
                transport.oxygen[2], hb, p50, self._blood_po2[2], solubility=self._o2_solubility_now
            )
        chem = self._chemistry_for_pool(2)
        new_ph, new_pco2, blood_co2, blood_base = chem.solve_contents_fast(
            transport.co2[2] + transport.extracellular_co2 / contacted_l,
            transport.base[2] + transport.extracellular_base / contacted_l,
            venous_sat, pco2, ph, transport.extracellular_volume / contacted_l,
        )
        self._extracellular_ph, self._extracellular_pco2 = new_ph, new_pco2
        carbon_change = contacted_l * (blood_co2 - transport.co2[2])
        base_change = contacted_l * (blood_base - transport.base[2])
        volume = transport.volumes[2]
        transport.co2[2] += carbon_change / volume
        transport.base[2] += base_change / volume
        transport.extracellular_co2 -= carbon_change
        transport.extracellular_base -= base_change

    def _equilibrate_lung(
        self,
        carbon: float,
        oxygen: float,
        hb: float,
        gas_capacity: float,
        aa_gradient: float,
        carbon_plan: TransportPlan,
        oxygen_plan: TransportPlan,
        flow: float,
        *,
        co2_gas_capacity: float | None = None,
        pulmonary_flow: float | None = None,
        art_o2_delta: float = 0.0,
        low_vq_venous_o2: float | None = None,
    ) -> tuple[float, float]:
        """Equilibrate lung gas and pulmonary capillary blood at fixed amounts."""
        state, transport = self.state, self.gas_transport
        shunt = self.shunt_fraction
        pulm_total = flow if pulmonary_flow is None else min(flow, max(0.0, pulmonary_flow))
        pulmonary = pulm_total * (1.0 - shunt)
        volume = transport.volumes[0] + pulmonary
        pco2 = self._blood_pressures[0]
        po2 = state.p_alveolar_o2
        ph, p50 = self._blood_ph[0], self._blood_p50[0]
        base = transport.base[0]
        co2_cap = gas_capacity if co2_gas_capacity is None else co2_gas_capacity
        carbon_volume = _CO2_L_PER_MMOL * (volume - pulmonary * carbon_plan.venous_gain)
        low_vq_vo2 = transport.oxygen[2] if low_vq_venous_o2 is None else low_vq_venous_o2
        low = self._low_vq_oxygen(po2, low_vq_vo2, hb, p50)
        dpg_now = self._pulm_dpg_fraction if self.fluids is not None else 1.0
        methb_now = clamp(self._pulm_methb_fraction, 0.0, 0.70)
        temp_c_now = self._temp_c
        temp_p50_now = self._temperature_p50_now
        pco2_scale_now = self._pco2_temp_scale_now
        solubility_now = self._o2_solubility_now
        if low_vq_venous_o2 is not None:
            pa_in_po2, _ = _blood_po2_and_sat_from_content(
                low_vq_vo2, hb, p50, self._blood_po2[2], solubility=solubility_now,
            )
        else:
            pa_in_po2 = self._blood_po2[2]
        cap_o2_fn = self._capillary_oxygen
        content, _, capillary, saturation = cap_o2_fn(
            po2, hb, p50, aa_gradient, low, need_slope=False, venous_po2=pa_in_po2,
        )
        chem_eval = self._chemistry_for_pool(0)._evaluate_newton
        c_venous_base = carbon_plan.venous_base
        c_venous_gain = carbon_plan.venous_gain
        o2_blood_fn = transport.oxygen_blood
        hb_o2_cap = _O2_PER_HB * hb
        low_vq_share = self._low_vq_share
        lin_po2_floor = pa_in_po2 + aa_gradient
        for _ in range(24):
            total_co2, buffer_base, base_ph, base_co2, content_ph, content_co2, _ = chem_eval(
                ph, pco2, saturation,
            )
            # Newton step in 37 °C pH and PCO2 for fixed buffer base and conserved CO2.
            base_residual = buffer_base - base
            venous_co2 = c_venous_base + c_venous_gain * total_co2
            residual = co2_cap * pco2 + _CO2_L_PER_MMOL * (volume * total_co2 - pulmonary * venous_co2) - carbon
            carbon_ph = carbon_volume * content_ph
            carbon_co2 = co2_cap + carbon_volume * content_co2
            determinant = base_ph * carbon_co2 - base_co2 * carbon_ph
            ph_change = (base_residual * carbon_co2 - residual * base_co2) / determinant
            change = (residual * base_ph - base_residual * carbon_ph) / determinant
            fraction = step_fraction(ph, ph_change, pco2, change)
            ph -= fraction * ph_change
            pco2 -= fraction * change
            p50 = _blood_acid_base_p50(
                ph, pco2, temp_c_now,
                temp_p50=temp_p50_now, pco2_scale=pco2_scale_now,
                dpg_fraction=dpg_now, methb_fraction=methb_now,
            )
            if low is not None and abs(po2 - low[0]) > 15.0:
                low = self._low_vq_oxygen(po2, low_vq_vo2, hb, p50)
            content, derivative, capillary, saturation = cap_o2_fn(
                po2, hb, p50, aa_gradient, low, venous_po2=pa_in_po2,
            )
            _, venous_o2, venous_gain = o2_blood_fn(
                content, oxygen_plan, flow, shunt,
                pulmonary_flow=pulmonary_flow, art_o2_delta=art_o2_delta,
            )
            o2_residual = gas_capacity * po2 + volume * content - pulmonary * venous_o2 - oxygen
            effective_volume = volume - pulmonary * venous_gain
            o2_change = o2_residual / (gas_capacity + effective_volume * derivative)
            prev_po2 = po2
            next_po2 = prev_po2 - o2_change
            if next_po2 < 0.0:
                next_po2 = 0.0
            o2_step = prev_po2 - next_po2
            po2 = next_po2
            o2_converged = abs(o2_change) < 1e-6 or (po2 == 0.0 and o2_change >= 0.0 and abs(o2_step) < 1e-6)
            # Newton converges quadratically, so the step after a 1e-6 mmHg / 2e-6 pH step is negligible.
            if (
                abs(change) < 1e-6
                and o2_converged
                and (abs(base_residual) < 1e-8 or (fraction == 1.0 and abs(ph_change) < 2e-6))
            ):
                if low is not None and abs(po2 - low[0]) > 2.0:
                    low = self._low_vq_oxygen(po2, low_vq_vo2, hb, p50)
                    content, _, capillary, saturation = cap_o2_fn(
                        po2, hb, p50, aa_gradient, low, need_slope=False, venous_po2=pa_in_po2,
                    )
                    continue
                break
            if o2_step != 0.0:
                can_lin = abs(o2_step) < 1e-4 and prev_po2 > lin_po2_floor and po2 > lin_po2_floor
                if can_lin:
                    if low is None:
                        cap_slope = 1.0
                    else:
                        low_ref, low_p, low_s, low_ps, low_ss = low
                        shift_new = po2 - low_ref
                        raw_lp = low_p + low_ps * shift_new
                        raw_ls = low_s + low_ss * shift_new
                        dp_m = abs(low_ps * o2_step)
                        ds_m = abs(low_ss * o2_step)
                        if raw_lp > dp_m and ds_m < raw_ls < 1.0 - ds_m:
                            cap_slope = (1.0 - low_vq_share) + low_vq_share * low_ps
                        else:
                            can_lin = False
                if can_lin:
                    content -= derivative * o2_step
                    capillary -= cap_slope * o2_step
                    if capillary < 0.0:
                        capillary = 0.0
                    if hb_o2_cap > 0.0:
                        s_new = (content - solubility_now * capillary) / hb_o2_cap
                        saturation = 0.0 if s_new <= 0.0 else (1.0 if s_new >= 1.0 else s_new)
                    else:
                        saturation = 0.0
                else:
                    content, _, capillary, saturation = cap_o2_fn(
                        po2, hb, p50, aa_gradient, low, need_slope=False, venous_po2=pa_in_po2,
                    )
        else:
            raise RuntimeError("Pulmonary blood gas equilibrium did not converge")
        # Carry blood CO2 along the final step, as the conserved residual was linearized.
        capillary_co2 = total_co2 - fraction * (content_ph * ph_change + content_co2 * change)
        state.p_alveolar_co2, state.p_alveolar_o2 = pco2, po2
        self._blood_pressures[0], self._blood_ph[0] = pco2, ph
        if o2_step != 0.0:
            can_lin = abs(o2_step) < 1e-6 and prev_po2 > lin_po2_floor and po2 > lin_po2_floor
            if can_lin:
                if low is None:
                    cap_slope = 1.0
                else:
                    low_ref, low_p, low_s, low_ps, low_ss = low
                    shift_new = po2 - low_ref
                    raw_lp = low_p + low_ps * shift_new
                    raw_ls = low_s + low_ss * shift_new
                    dp_m = abs(low_ps * o2_step)
                    ds_m = abs(low_ss * o2_step)
                    if raw_lp > dp_m and ds_m < raw_ls < 1.0 - ds_m:
                        cap_slope = (1.0 - low_vq_share) + low_vq_share * low_ps
                    else:
                        can_lin = False
            if can_lin:
                content -= derivative * o2_step
                capillary -= cap_slope * o2_step
                if capillary < 0.0:
                    capillary = 0.0
                if hb_o2_cap > 0.0:
                    s_new = (content - solubility_now * capillary) / hb_o2_cap
                    saturation = 0.0 if s_new <= 0.0 else (1.0 if s_new >= 1.0 else s_new)
                else:
                    saturation = 0.0
            else:
                content, _, capillary, saturation = cap_o2_fn(
                    po2, hb, p50, aa_gradient, low, need_slope=False, venous_po2=pa_in_po2,
                )
        self._blood_po2[0], self._blood_p50[0], self._blood_saturations[0] = capillary, p50, saturation
        self._blood_p50_env[0] = (temp_c_now, dpg_now, methb_now)
        return capillary_co2, content

    @property
    def functional_sao2_pct(self) -> float:
        """Oxyhemoglobin saturation of functional (non-MetHb) arterial hemoglobin (%)."""
        return 100.0 * self._blood_saturations[1]

    def _publish_blood_gases(self) -> None:
        state = self.state
        delta_t = 37.0 - self._temp_c
        pco2_scale = self._pco2_temp_scale_now
        ph_shift = 0.0147 * delta_t
        state.pa_co2_37 = self._blood_pressures[1]
        state.pa_co2 = self._blood_pressures[1] * pco2_scale
        self._last_published_pa_co2 = state.pa_co2
        state.ph_37 = self._blood_ph[1]
        state.ph = self._blood_ph[1] + ph_shift
        state.p_arterial_o2 = self._blood_po2[1]
        state.sao2 = 100.0 * self._blood_saturations[1] * (1.0 - self._arterial_methb_fraction)
        state.pv_co2 = self._blood_pressures[2] * pco2_scale
        state.pv_o2 = self._blood_po2[2]
        state.venous_ph = self._blood_ph[2] + ph_shift
        state.venous_ph_37 = self._blood_ph[2]
        self._p50 = self._blood_p50[1]
        self.buffer_base = self.gas_transport.base[1]
        if self.fluids is not None:
            transport = self.gas_transport
            self.fluids.blood_base_meq_l = transport.blood_amount(transport.base) / transport.blood_volume
        self._publish_base_excess()

    def _publish_base_excess(self) -> None:
        if self.fluids is not None:
            self.state.base_excess = standard_base_excess(self._blood_ph[1], self.state.hco3)
            return
        # Respiratory changes move base between blood and extracellular fluid,
        # so base excess uses their combined change from the resting reference.
        transport = self.gas_transport
        blood_volume = transport.blood_volume
        acquired_base = (
            transport.base_meq - blood_volume * self._reference_buffer_base
            - transport.extracellular_volume * self._reference_extracellular_base
        )
        self.state.base_excess = self._reference_base_excess + acquired_base / (
            blood_volume + transport.extracellular_volume
        )

    def arterial_po2_and_sat_at_37(self) -> tuple[float, float]:
        """Arterial (PO2 mmHg, fractional SaO2 %) after the analyzer warms the sample to 37 °C."""
        art_dpg = self.fluids.arterial_rbc_23dpg_fraction if self.fluids is not None else 1.0
        p50 = self._acid_base_p50(
            self._blood_ph[1], self._blood_pressures[1],
            at_37=True, methb_fraction=self._arterial_methb_fraction, dpg_fraction=art_dpg,
        )
        po2_37, sat_37 = _blood_po2_and_sat_from_content(
            self.gas_transport.oxygen[1], self._arterial_hb_o2, p50, self._blood_po2[1], solubility=_O2_SOLUBILITY,
        )
        return float(po2_37), float(sat_37 * (1.0 - self._arterial_methb_fraction) * 100.0)

    def arterial_po2_at_37(self) -> float:
        """Arterial PO2 after the analyzer warms the sample to 37 °C, mmHg."""
        return self.arterial_po2_and_sat_at_37()[0]

    def _rebalance_base_above_floor(
        self, *, venous_only: bool = False, exclude_pulmonary: bool = False,
    ) -> None:
        """Keep blood and interstitial buffer base within the pH 5.05-9.90 solver bounds, tracking unbuffered acid below the floor."""
        if self._unbuffered_acid_meq == 0.0:
            b_ph = self._blood_ph
            ext_ph = self._extracellular_ph
            if 6.0 <= ext_ph <= 8.5 and 6.0 <= b_ph[0] <= 8.5 and 6.0 <= b_ph[1] <= 8.5 and 6.0 <= b_ph[2] <= 8.5:
                transport = self.gas_transport
                tb = transport.base
                tc = transport.co2
                blim = 0.90 * self._max_blood_nonbicarb
                bv = transport.blood_volume
                ev = transport.extracellular_volume
                if (
                    bv > 0.0
                    and ev > 0.0
                    and 10.0 <= tb[0] <= 100.0
                    and tb[0] <= tc[0] + blim
                    and 10.0 <= tb[1] <= 100.0
                    and tb[1] <= tc[1] + blim
                    and 10.0 <= tb[2] <= 100.0
                    and tb[2] <= tc[2] + blim
                ):
                    ext_b = transport.extracellular_base
                    if (
                        10.0 * ev <= ext_b <= 100.0 * ev
                        and ext_b <= transport.extracellular_co2 + 0.90 * self._max_ext_nonbicarb * ev
                    ):
                        return
        transport = self.gas_transport
        b_ph = self._blood_ph
        t_base = transport.base
        bv = transport.blood_volume
        ev = transport.extracellular_volume
        ext_conc = transport.extracellular_base / ev if ev > 0.0 else 25.0
        if venous_only:
            min_b = max_b = t_base[2]
        elif exclude_pulmonary:
            b1, b2 = t_base[1], t_base[2]
            min_b = b1 if b1 <= b2 else b2
            max_b = b1 if b1 >= b2 else b2
        else:
            b0, b1, b2 = t_base[0], t_base[1], t_base[2]
            min_b = b0 if b0 <= b1 else b1
            if b2 < min_b:
                min_b = b2
            max_b = b0 if b0 >= b1 else b1
            if b2 > max_b:
                max_b = b2
        ph0, ph1, ph2 = b_ph[0], b_ph[1], b_ph[2]
        min_ph = ph0 if ph0 <= ph1 else ph1
        if ph2 < min_ph:
            min_ph = ph2
        max_ph = ph0 if ph0 >= ph1 else ph1
        if ph2 > max_ph:
            max_ph = ph2
        near_floor = (
            self._unbuffered_acid_meq > 0.0
            or min_ph < 6.0
            or self._extracellular_ph < 6.0
            or (bv > 0.0 and min_b < 10.0)
            or (ev > 0.0 and ext_conc < 10.0)
        )
        t_co2 = transport.co2
        blood_lim = 0.90 * self._max_blood_nonbicarb
        if bv <= 0.0:
            blood_over_ceiling = False
        elif max_b > 100.0:
            blood_over_ceiling = True
        elif venous_only:
            blood_over_ceiling = t_base[2] > t_co2[2] + blood_lim
        elif exclude_pulmonary:
            blood_over_ceiling = (
                t_base[1] > t_co2[1] + blood_lim or t_base[2] > t_co2[2] + blood_lim
            )
        else:
            blood_over_ceiling = (
                t_base[0] > t_co2[0] + blood_lim
                or t_base[1] > t_co2[1] + blood_lim
                or t_base[2] > t_co2[2] + blood_lim
            )
        ext_co2_conc = transport.extracellular_co2 / ev if ev > 0.0 else 25.0
        near_ceiling = (
            max_ph > 8.5
            or self._extracellular_ph > 8.5
            or blood_over_ceiling
            or (
                ev > 0.0
                and (ext_conc > 100.0 or ext_conc > ext_co2_conc + 0.90 * self._max_ext_nonbicarb)
            )
        )
        if not near_floor and not near_ceiling:
            return
        indices = (2,) if venous_only else ((1, 2) if exclude_pulmonary else (0, 1, 2))
        if near_floor:
            pco2_blood = max(200.0, *self._blood_pressures)
            pco2_ext = max(200.0, self._extracellular_pco2)
            if bv > 0.0:
                pco2_blood = max(pco2_blood, max(transport.co2[i] for i in indices) / _PLASMA_CO2_SOLUBILITY)
            if ev > 0.0:
                pco2_ext = max(
                    pco2_ext,
                    (transport.extracellular_co2 / ev) / _PLASMA_CO2_SOLUBILITY,
                )
            if pco2_blood == 200.0:
                if self._min_blood_base_200 is None:
                    self._min_blood_base_200 = self.chemistry.evaluate(5.05, 200.0, 1.0).buffer_base
                min_blood = self._min_blood_base_200
            else:
                min_blood = self.chemistry.evaluate(5.05, pco2_blood, 1.0).buffer_base
            if pco2_ext == 200.0:
                if self._min_ext_base_200 is None:
                    self._min_ext_base_200 = extracellular_contents(5.05, 200.0, self.chemistry.extracellular_buffers)[1]
                min_ext = self._min_ext_base_200
            else:
                min_ext = extracellular_contents(5.05, pco2_ext, self.chemistry.extracellular_buffers)[1]
            ext_floor = min_ext * ev
            if transport.extracellular_base < ext_floor:
                ext_deficit = ext_floor - transport.extracellular_base
                transport.extracellular_base = ext_floor
                active_vol = sum(transport.volumes[idx] for idx in indices)
                if active_vol > 0.0:
                    blood_avail = max(0.0, (min(transport.base[idx] for idx in indices) - min_blood) * active_vol)
                    from_blood = min(ext_deficit, blood_avail)
                    if from_blood > 0.0:
                        shift = from_blood / active_vol
                        updated = list(transport.base)
                        for idx in indices:
                            updated[idx] -= shift
                        transport.base = updated
                        if self.fluids is not None:
                            self.fluids.adjust_running_blood_base(-from_blood)
                else:
                    from_blood = 0.0
                unbuffered = ext_deficit - from_blood
                if unbuffered > 0.0:
                    self._unbuffered_acid_meq += unbuffered
                    if self.fluids is not None:
                        self.fluids.base_meq += unbuffered
            if bv > 0.0 and any(transport.base[idx] < min_blood for idx in indices):
                blood_deficit = 0.0
                updated_base = list(transport.base)
                for idx in indices:
                    base_conc = updated_base[idx]
                    if base_conc < min_blood:
                        blood_deficit += (min_blood - base_conc) * transport.volumes[idx]
                        updated_base[idx] = min_blood
                transport.base = updated_base
                if blood_deficit > 0.0:
                    if self.fluids is not None:
                        self.fluids.adjust_running_blood_base(blood_deficit)
                    ext_avail = max(0.0, transport.extracellular_base - ext_floor)
                    from_ext = min(blood_deficit, ext_avail)
                    transport.extracellular_base -= from_ext
                    unbuffered = blood_deficit - from_ext
                    if unbuffered > 0.0:
                        self._unbuffered_acid_meq += unbuffered
                        if self.fluids is not None:
                            self.fluids.base_meq += unbuffered
        # Symmetric upper-pH ceiling guard so extreme direct alkalosis stays within blood_chemistry._PH_RANGE.
        if near_ceiling:
            pco2_low = max(0.1, min(10.0, *self._blood_pressures))
            pco2_ext_low = max(0.1, min(10.0, self._extracellular_pco2))
            max_blood_p = self.chemistry.evaluate(9.90, pco2_low, 0.0).buffer_base
            max_ext_p = extracellular_contents(9.90, pco2_ext_low, self.chemistry.extracellular_buffers)[1]
            max_ext = min(max_ext_p, 0.98 * ext_co2_conc + self._max_ext_nonbicarb)
            ext_ceil = max_ext * ev
            if transport.extracellular_base > ext_ceil:
                excess = transport.extracellular_base - ext_ceil
                transport.extracellular_base = ext_ceil
                if self.fluids is not None:
                    self.fluids.base_meq -= excess
            if bv > 0.0:
                blood_excess = 0.0
                updated_hi = list(transport.base)
                changed_hi = False
                for idx in indices:
                    max_blood_i = min(max_blood_p, 0.98 * transport.co2[idx] + self._max_blood_nonbicarb)
                    if updated_hi[idx] > max_blood_i:
                        blood_excess += (updated_hi[idx] - max_blood_i) * transport.volumes[idx]
                        updated_hi[idx] = max_blood_i
                        changed_hi = True
                if changed_hi:
                    transport.base = updated_hi
                if blood_excess > 0.0 and self.fluids is not None:
                    self.fluids.adjust_running_blood_base(-blood_excess)
                    self.fluids.base_meq -= blood_excess

    def remove_buffer_base(
        self,
        meq: float,
        *,
        venous_only: bool | float = False,
        exclude_pulmonary: bool = False,
        circulation: float | None = None,
        pulmonary_flow: float | None = None,
    ) -> None:
        """Remove buffer base across extracellular fluid and blood; a negative amount adds base."""
        if not math.isfinite(meq):
            return
        if circulation is not None and not math.isfinite(circulation):
            circulation = None
        if pulmonary_flow is not None and not math.isfinite(pulmonary_flow):
            pulmonary_flow = None
        if meq < 0.0 and self._unbuffered_acid_meq > 0.0:
            repaid = min(self._unbuffered_acid_meq, -meq)
            self._unbuffered_acid_meq -= repaid
            meq += repaid
            if abs(meq) <= 1e-15:
                return
        transport = self.gas_transport
        plasma_share = self._plasma_share()
        if self.fluids is not None:
            self.fluids.base_meq -= meq
        blood_delta = meq * plasma_share
        ven_w = (
            (1.0 if venous_only else 0.0)
            if isinstance(venous_only, bool)
            else (clamp01(float(venous_only)) if math.isfinite(venous_only) else 0.0)
        )
        if transport.blood_volume > 0.0 and blood_delta != 0.0:
            if ven_w >= 1.0 and transport.volumes[2] > 0.0:
                transport.base[2] -= blood_delta / transport.volumes[2]
            elif ven_w > 0.0 or circulation is not None or pulmonary_flow is not None:
                non_ven = 1.0 - ven_w
                art_mix = (1.0 if circulation is None else clamp01(circulation)) * non_ven
                pulm_mix = (
                    0.0
                    if exclude_pulmonary
                    else (
                        art_mix
                        if pulmonary_flow is None
                        else min(art_mix, clamp01(max(0.0, pulmonary_flow) / (0.30 * max(0.1, self.baseline_co_l_min))) * non_ven)
                    )
                )
                w0 = pulm_mix * transport.volumes[0]
                w1 = art_mix * transport.volumes[1]
                w2 = transport.volumes[2]
                w_tot = w0 + w1 + w2
                if w_tot > 0.0:
                    if w0 > 0.0 and transport.volumes[0] > 0.0:
                        transport.base[0] -= blood_delta * (w0 / w_tot) / transport.volumes[0]
                    if w1 > 0.0 and transport.volumes[1] > 0.0:
                        transport.base[1] -= blood_delta * (w1 / w_tot) / transport.volumes[1]
                    if transport.volumes[2] > 0.0:
                        transport.base[2] -= blood_delta * (w2 / w_tot) / transport.volumes[2]
            elif exclude_pulmonary and (transport.volumes[1] + transport.volumes[2]) > 0.0:
                shift = blood_delta / (transport.volumes[1] + transport.volumes[2])
                transport.base[1] -= shift
                transport.base[2] -= shift
            else:
                shift = blood_delta / transport.blood_volume
                tb = transport.base
                tb[0] -= shift
                tb[1] -= shift
                tb[2] -= shift
        transport.extracellular_base -= meq - blood_delta
        if self.fluids is not None and transport.blood_volume > 0.0:
            self.fluids.adjust_running_blood_base(-blood_delta)
        self._rebalance_base_above_floor(
            venous_only=(ven_w >= 1.0 or (circulation is not None and clamp01(circulation) <= 0.0)),
            exclude_pulmonary=(exclude_pulmonary or (pulmonary_flow is not None and pulmonary_flow <= 0.0)),
        )
        if self.fluids is not None and transport.blood_volume > 0.0:
            self.fluids.blood_base_meq_l = transport.blood_amount(transport.base) / transport.blood_volume
        self._publish_base_excess()

    def add_organic_carbon(
        self,
        mmol: float,
        *,
        venous_only: bool = False,
        exclude_pulmonary: bool = False,
        circulation: float | None = None,
        pulmonary_flow: float | None = None,
    ) -> None:
        """Add bicarbonate/CO2 carbon produced by aerobic oxidation of exogenous organic anions."""
        if not math.isfinite(mmol) or mmol <= 0.0:
            return
        if circulation is not None and not math.isfinite(circulation):
            circulation = None
        if pulmonary_flow is not None and not math.isfinite(pulmonary_flow):
            pulmonary_flow = None
        transport = self.gas_transport
        plasma_share = self._plasma_share()
        blood_delta = mmol * plasma_share
        if transport.blood_volume > 0.0 and blood_delta != 0.0:
            if venous_only and transport.volumes[2] > 0.0:
                transport.co2[2] += blood_delta / transport.volumes[2]
            elif circulation is not None or pulmonary_flow is not None:
                art_mix = 1.0 if circulation is None else clamp01(circulation)
                pulm_mix = (
                    0.0
                    if exclude_pulmonary
                    else (
                        art_mix
                        if pulmonary_flow is None
                        else min(art_mix, clamp01(max(0.0, pulmonary_flow) / (0.30 * max(0.1, self.baseline_co_l_min))))
                    )
                )
                w0 = pulm_mix * transport.volumes[0]
                w1 = art_mix * transport.volumes[1]
                w2 = transport.volumes[2]
                w_tot = w0 + w1 + w2
                if w_tot > 0.0:
                    if w0 > 0.0 and transport.volumes[0] > 0.0:
                        transport.co2[0] += blood_delta * (w0 / w_tot) / transport.volumes[0]
                    if w1 > 0.0 and transport.volumes[1] > 0.0:
                        transport.co2[1] += blood_delta * (w1 / w_tot) / transport.volumes[1]
                    if transport.volumes[2] > 0.0:
                        transport.co2[2] += blood_delta * (w2 / w_tot) / transport.volumes[2]
            elif exclude_pulmonary and (transport.volumes[1] + transport.volumes[2]) > 0.0:
                shift = blood_delta / (transport.volumes[1] + transport.volumes[2])
                transport.co2[1] += shift
                transport.co2[2] += shift
            else:
                shift = blood_delta / transport.blood_volume
                tc = transport.co2
                tc[0] += shift
                tc[1] += shift
                tc[2] += shift
        transport.extracellular_co2 += mmol - blood_delta

    def central_nmba_block(self, ce_roc: float, mac_sevo: float = 0.0, mac_n2o: float = 0.0) -> float:
        """Diaphragmatic/central neuromuscular block fraction (0-1) from potentiated free rocuronium."""
        if ce_roc <= 0.0:
            return 0.0
        ratio = ce_roc / self.c50_nmba
        excess = max(0.0, ratio - 1.0)
        mac_pot = clamp01(mac_sevo + 0.5 * mac_n2o)
        gamma = self.gamma_nmba + 3.5 * mac_pot * excess / (0.35 + excess)
        return hill_function(ce_roc, self.c50_nmba, gamma)

    def _substep_count(
        self,
        dt: float,
        cardiac_output: float,
        shunt_fraction: float,
        *,
        ecmo_flow: float = 0.0,
        alveolar_vent_l_min: float = 0.0,
    ) -> int:
        # Crank-Nicolson advection preserves nonnegative contents when
        # no pool exports more than its volume in the explicit half-step.
        if not math.isfinite(dt) or dt <= 0.0:
            return 1
        dt_safe = min(dt, 3600.0)
        max_step = 0.25 if ecmo_flow > 0.0 else 1.0
        if math.isfinite(cardiac_output + ecmo_flow + alveolar_vent_l_min):
            co_safe = 0.0 if cardiac_output < 0.0 else (60.0 if cardiac_output > 60.0 else cardiac_output)
            ecmo_safe = 0.0 if ecmo_flow < 0.0 else (60.0 if ecmo_flow > 60.0 else ecmo_flow)
            alv_vent = (
                0.0
                if alveolar_vent_l_min < 0.0
                else (200.0 if alveolar_vent_l_min > 200.0 else alveolar_vent_l_min)
            )
        else:
            co_safe = clamp_finite(cardiac_output, 0.0, 60.0, 0.0)
            ecmo_safe = clamp_finite(ecmo_flow, 0.0, 60.0, 0.0)
            alv_vent = clamp_finite(alveolar_vent_l_min, 0.0, 200.0, 0.0)
        flow_ref = co_safe if co_safe >= ecmo_safe else ecmo_safe
        if flow_ref > 0.0:
            vp, va, vv = self.gas_transport.volumes
            s_c = (
                0.0
                if (not math.isfinite(shunt_fraction) or shunt_fraction < 0.0)
                else (0.95 if shunt_fraction > 0.95 else shunt_fraction)
            )
            transit_volume = max(0.05, min(vp / (1.0 - s_c), va, vv))
            step_flow = 120.0 * transit_volume / flow_ref
            if step_flow < max_step:
                max_step = step_flow if step_flow > 1e-3 else 1e-3
        if alv_vent > 0.0:
            frc_safe = max(0.15, min(self.frc, self.gas_volume_l))
            step_vent = 30.0 * frc_safe / alv_vent
            if step_vent < max_step:
                max_step = step_vent if step_vent > 1e-3 else 1e-3
        return min(10000, max(1, math.ceil(dt_safe / max_step))) if dt_safe > max_step else 1

    def _frc_volume_change_l(
        self,
        lung_volume_l: float | None,
        airway_patency: float,
        dt: float,
        flow_limit: float | None = None,
        frc_l: float | None = None,
    ) -> tuple[float, float | None]:
        """Return (BTPS FRC delta L, remaining STPD flow allowance L/min)."""
        remaining = None if flow_limit is None else max(0.0, flow_limit)
        if lung_volume_l is None or not math.isfinite(dt) or dt <= 0.0 or not math.isfinite(lung_volume_l):
            return 0.0, remaining
        dt = min(dt, 3600.0)
        lung_volume_l = clamp(float(lung_volume_l), 0.10, 50.0)
        patency = clamp01(airway_patency)
        if patency >= 0.10:
            patency_gate = 1.0
        elif patency <= 0.0:
            patency_gate = 0.0
        else:
            tau_patency = 0.10 * (0.10 / patency - 1.0)
            patency_gate = -math.expm1(-dt / tau_patency)
        exch = self._exchangeable_frc_fraction
        base_frc = self.frc if frc_l is None else frc_l
        volume_change = (lung_volume_l - base_frc) * patency_gate
        if volume_change > 0.0 and remaining is not None and exch > 0.0:
            volume_change = min(volume_change, remaining * dt / 60.0 / (self._btps_to_stpd * exch))
            remaining = max(0.0, remaining - volume_change * exch * self._btps_to_stpd * 60.0 / dt)
        return volume_change, remaining

    def _step_nitrogen_store(
        self,
        lung_n2: float,
        fn2: float,
        target_fn2: float,
        ventilation: float,
        inflow: float,
        washout_l: float,
        gas_stpd_l: float,
        dt: float,
    ) -> tuple[float, float, float]:
        if washout_l <= 0.0:
            washout_n2_l = 0.0
        else:
            washout_n2_l = min(
                max(0.0, 0.85 * lung_n2),
                washout_l * clamp01(lung_n2 / max(1e-9, gas_stpd_l)),
            )
        if dt > 0.0 and gas_stpd_l > 0.0:
            vent_stpd_l = ventilation * self._btps_to_stpd * dt / 60.0
            mixing_n2 = vent_stpd_l / (2.0 * gas_stpd_l)
            passive_n2_l = inflow * target_fn2 * dt / 60.0 - washout_n2_l
            tidal_n2_l = (
                vent_stpd_l * (target_fn2 - (lung_n2 + 0.5 * passive_n2_l) / gas_stpd_l)
                / (1.0 + mixing_n2)
            )
            lung_n2 = max(0.0, lung_n2 + passive_n2_l + tidal_n2_l)
            fn2 = clamp01(lung_n2 / gas_stpd_l)
        return lung_n2, fn2, washout_n2_l

    def exchange_va(self, alveolar_ventilation: float, vq_mismatch: float) -> float:
        """Return effective alveolar ventilation matching step(), including residual V/Q and zone-1 losses."""
        va = clamp_finite(alveolar_ventilation, 0.0, 200.0, 0.0)
        if va <= 0.0:
            return 0.0
        vq = clamp_finite(vq_mismatch, 0.0, 1.0, 0.0)
        if self.state.va > 1e-9:
            return va * self._last_va_ratio
        return self.effective_va(va, vq)

    def _exchange_substep_count(
        self,
        dt: float,
        cardiac_output: float,
        shunt_fraction: float,
        *,
        ecmo_flow: float = 0.0,
        alveolar_vent_l_min: float = 0.0,
        airway_patency: float = 1.0,
        apneic_flow_limit_l_min: float | None = None,
    ) -> int:
        """Shared substep count for step(), oxygen_exchange_l_min(), and nitrogen_exchange_l_min()."""
        refill_cfl_est = 0.0
        if self._apneic_gas_deficit_l > 1e-6 and airway_patency > 0.0 and dt > 0.0:
            refill_dt = min(dt, 0.25 if ecmo_flow > 0.0 else 0.5)
            _, refill_est_stpd, _ = self._apneic_inflow_components(
                clamp01(airway_patency), 0.0, refill_dt, apneic_flow_limit_l_min,
            )
            refill_cfl_est = refill_est_stpd / self._btps_to_stpd
        return self._substep_count(
            dt,
            cardiac_output,
            shunt_fraction,
            ecmo_flow=ecmo_flow,
            alveolar_vent_l_min=max(0.0, alveolar_vent_l_min) + refill_cfl_est,
        )

    def _prepare_exchange_inputs(
        self, gas_fraction: float, alveolar_ventilation: float, airway_patency: float,
        vq_mismatch: float, dt: float, apneic_flow_limit_l_min: float | None,
        n2o_uptake_l_min: float, lung_volume_l: float | None, cardiac_output: float,
        shunt_fraction: float, effective_va_l_min: float | None, ecmo_flow: float,
        alveolar_vent_l_min: float | None,
    ) -> tuple[float, float, float, float | None, float | None, float, int]:
        patency = clamp01(airway_patency)
        gas_fraction = clamp_finite(gas_fraction, 0.0, 1.0, 0.0)
        alveolar_ventilation = clamp_finite(alveolar_ventilation, 0.0, 200.0, 0.0)
        vq_mismatch = clamp_finite(vq_mismatch, 0.0, 1.0, 0.0)
        n2o_uptake_l_min = clamp_finite(n2o_uptake_l_min, -50.0, 50.0, 0.0)
        cardiac_output = clamp_finite(cardiac_output, 0.0, 60.0, 0.0)
        shunt_fraction = clamp_finite(shunt_fraction, 0.0, 0.95, 0.0)
        ecmo_flow = clamp_finite(ecmo_flow, 0.0, 60.0, 0.0)
        if apneic_flow_limit_l_min is not None and not math.isfinite(apneic_flow_limit_l_min):
            apneic_flow_limit_l_min = None
        if lung_volume_l is not None:
            lung_volume_l = clamp(float(lung_volume_l), 0.10, 50.0) if math.isfinite(lung_volume_l) else None
        if effective_va_l_min is not None:
            effective_va_l_min = clamp_finite(effective_va_l_min, 0.0, 200.0, 0.0)
        ventilation = (
            max(0.0, effective_va_l_min)
            if effective_va_l_min is not None
            else self.effective_va(alveolar_ventilation, vq_mismatch)
        )
        vent_cfl = (
            max(0.0, float(alveolar_vent_l_min))
            if (alveolar_vent_l_min is not None and math.isfinite(alveolar_vent_l_min))
            else max(alveolar_ventilation, self.state.va)
        )
        count = self._exchange_substep_count(
            dt, cardiac_output, shunt_fraction,
            ecmo_flow=ecmo_flow, alveolar_vent_l_min=vent_cfl,
            airway_patency=patency, apneic_flow_limit_l_min=apneic_flow_limit_l_min,
        )
        return patency, gas_fraction, n2o_uptake_l_min, lung_volume_l, apneic_flow_limit_l_min, ventilation, count

    def oxygen_exchange_l_min(
        self, fio2: float, alveolar_ventilation: float,
        airway_patency: float, vq_mismatch: float, dt: float = 1.0,
        apneic_flow_limit_l_min: float | None = None,
        n2o_uptake_l_min: float = 0.0,
        lung_volume_l: float | None = None,
        cardiac_output: float = 5.0,
        shunt_fraction: float = 0.0,
        *,
        exchange: PassiveExchangeTerms | None = None,
        effective_va_l_min: float | None = None,
        ecmo_flow: float = 0.0,
        alveolar_vent_l_min: float | None = None,
    ) -> float:
        """Net O2 transport from inspired gas into the lung and blood stores, STPD L/min."""
        if math.isnan(airway_patency) or airway_patency <= 0.0 or not math.isfinite(dt) or dt <= 0.0:
            return 0.0
        dt = min(dt, 3600.0)
        patency, fio2, n2o_uptake_l_min, lung_volume_l, apneic_flow_limit_l_min, ventilation, count = (
            self._prepare_exchange_inputs(
                fio2, alveolar_ventilation, airway_patency, vq_mismatch, dt,
                apneic_flow_limit_l_min, n2o_uptake_l_min, lung_volume_l,
                cardiac_output, shunt_fraction, effective_va_l_min, ecmo_flow, alveolar_vent_l_min,
            )
        )
        if count == 1:
            terms = (
                exchange
                if exchange is not None
                else self.passive_exchange_terms(
                    lung_volume_l, patency, n2o_uptake_l_min, dt, apneic_flow_limit_l_min,
                )
            )
            exhaled_vc = terms.exhaled_vc_btps_l
            frc_o2_l_min = 0.0
            if exhaled_vc != 0.0 and dt > 0.0:
                gas_o2 = fio2 * self._atm_dry if exhaled_vc > 0.0 else self.state.p_alveolar_o2
                frc_o2_l_min = exhaled_vc * self._gas_capacity_per_l * gas_o2 * 60.0 / dt
            washout_l = terms.washout_stpd_l
            washout_o2_l_min = 0.0
            if washout_l > 0.0 and dt > 0.0:
                lung_o2 = (
                    self.gas_volume_l * self._gas_capacity_per_l * self.state.p_alveolar_o2
                    + frc_o2_l_min * dt / 60.0
                )
                washout_o2_l_min = (
                    min(max(0.0, 0.85 * lung_o2), washout_l * clamp01(self.state.p_alveolar_o2 / self._atm_dry))
                    * 60.0
                    / dt
                )
            initial_flux = (
                ventilation * self._btps_to_stpd
                * (fio2 - self.state.p_alveolar_o2 / self._atm_dry)
                + terms.passive_stpd_l_min * fio2
                - washout_o2_l_min
            )
            mixing = ventilation * dt / (120.0 * terms.gas_vol_l)
            flux = frc_o2_l_min + (initial_flux + mixing * self._pulmonary_o2_uptake) / (1.0 + mixing)
            return min(0.0, flux) if fio2 <= 0.0 else flux

        sub_dt = dt / count
        start_frc = self.frc
        sim_frc = self.frc
        sim_deficit = self._apneic_gas_deficit_l
        sim_pao2 = self.state.p_alveolar_o2
        total_o2_l = 0.0
        for i in range(count):
            sub_target_vol = (
                start_frc + (lung_volume_l - start_frc) * (i + 1) / count
                if lung_volume_l is not None and patency >= 0.10
                else lung_volume_l
            )
            terms = self.passive_exchange_terms(
                sub_target_vol, patency, n2o_uptake_l_min, sub_dt, apneic_flow_limit_l_min,
                frc_l=sim_frc, deficit_l=sim_deficit,
            )
            gas_vol_before = self._gas_volume_at(sim_frc, sim_deficit)
            exhaled_vc = terms.exhaled_vc_btps_l
            frc_o2_l = 0.0
            if exhaled_vc != 0.0:
                gas_o2 = fio2 * self._atm_dry if exhaled_vc > 0.0 else sim_pao2
                frc_o2_l = exhaled_vc * self._gas_capacity_per_l * gas_o2
            frc_o2_l_min = frc_o2_l * 60.0 / sub_dt
            lung_o2_pre = gas_vol_before * self._gas_capacity_per_l * sim_pao2 + frc_o2_l
            washout_l = terms.washout_stpd_l
            washout_o2_l_min = (
                min(max(0.0, 0.85 * lung_o2_pre), washout_l * clamp01(sim_pao2 / self._atm_dry)) * 60.0 / sub_dt
                if washout_l > 0.0
                else 0.0
            )
            initial_flux = (
                ventilation * self._btps_to_stpd * (fio2 - sim_pao2 / self._atm_dry)
                + terms.passive_stpd_l_min * fio2
                - washout_o2_l_min
            )
            mixing = ventilation * sub_dt / (120.0 * terms.gas_vol_l)
            sub_flux = frc_o2_l_min + (initial_flux + mixing * self._pulmonary_o2_uptake) / (1.0 + mixing)
            if fio2 <= 0.0 and sub_flux > 0.0:
                sub_flux = 0.0
            sub_o2_total = sub_flux * sub_dt / 60.0
            total_o2_l += sub_o2_total
            sim_frc += terms.volume_change_l
            sim_deficit = terms.deficit_after_refill_l
            gas_cap_after = terms.gas_vol_l * self._gas_capacity_per_l
            next_lung_o2 = max(0.0, lung_o2_pre + (sub_o2_total - frc_o2_l) - self._pulmonary_o2_uptake * sub_dt / 60.0)
            if gas_cap_after > 1e-9:
                sim_pao2 = clamp(next_lung_o2 / gas_cap_after, 0.0, self._atm_dry)
        flux = total_o2_l * 60.0 / dt
        return min(0.0, flux) if fio2 <= 0.0 else flux

    def nitrogen_exchange_l_min(
        self,
        target_fn2: float,
        alveolar_ventilation: float,
        airway_patency: float,
        vq_mismatch: float,
        dt: float = 1.0,
        apneic_flow_limit_l_min: float | None = None,
        n2o_uptake_l_min: float = 0.0,
        lung_volume_l: float | None = None,
        cardiac_output: float = 5.0,
        shunt_fraction: float = 0.0,
        *,
        exchange: PassiveExchangeTerms | None = None,
        effective_va_l_min: float | None = None,
        ecmo_flow: float = 0.0,
        alveolar_vent_l_min: float | None = None,
    ) -> float:
        """Net N2 transport from inspired gas into the lung gas store, STPD L/min."""
        if math.isnan(airway_patency) or airway_patency <= 0.0 or not math.isfinite(dt) or dt <= 0.0:
            return 0.0
        dt = min(dt, 3600.0)
        patency, target_fn2, n2o_uptake_l_min, lung_volume_l, apneic_flow_limit_l_min, ventilation, count = (
            self._prepare_exchange_inputs(
                target_fn2, alveolar_ventilation, airway_patency, vq_mismatch, dt,
                apneic_flow_limit_l_min, n2o_uptake_l_min, lung_volume_l,
                cardiac_output, shunt_fraction, effective_va_l_min, ecmo_flow, alveolar_vent_l_min,
            )
        )
        sub_dt = dt / count
        start_frc = self.frc
        sim_frc = self.frc
        sim_deficit = self._apneic_gas_deficit_l
        sim_fn2 = self.alveolar_fn2
        initial_n2_l = self._gas_volume_at(sim_frc, sim_deficit) * self._btps_to_stpd * sim_fn2
        sim_lung_n2 = initial_n2_l
        for i in range(count):
            if count == 1 and exchange is not None:
                terms = exchange
            else:
                sub_target_vol = (
                    start_frc + (lung_volume_l - start_frc) * (i + 1) / count
                    if lung_volume_l is not None and patency >= 0.10
                    else lung_volume_l
                )
                terms = self.passive_exchange_terms(
                    sub_target_vol, patency, n2o_uptake_l_min, sub_dt, apneic_flow_limit_l_min,
                    frc_l=sim_frc, deficit_l=sim_deficit,
                )
            if terms.exhaled_vc_btps_l != 0.0:
                gas_n2 = target_fn2 if terms.exhaled_vc_btps_l > 0.0 else sim_fn2
                sim_lung_n2 += terms.exhaled_vc_btps_l * self._btps_to_stpd * gas_n2
            sim_frc += terms.volume_change_l
            sim_deficit = terms.deficit_after_refill_l
            gas_stpd_l = terms.gas_vol_l * self._btps_to_stpd
            sim_lung_n2, sim_fn2, _ = self._step_nitrogen_store(
                sim_lung_n2,
                sim_fn2,
                target_fn2,
                ventilation,
                terms.passive_stpd_l_min,
                terms.washout_stpd_l,
                gas_stpd_l,
                sub_dt,
            )
        return (sim_lung_n2 - initial_n2_l) * 60.0 / dt

    def o2_and_n2_exchange_l_min(
        self,
        fio2: float,
        fin2: float,
        va: float,
        patency: float,
        vq_mismatch: float,
        dt: float = 1.0,
        *,
        n2o_uptake_l_min: float = 0.0,
        apneic_flow_limit_l_min: float | None = None,
        lung_volume_l: float | None = None,
        cardiac_output: float | None = None,
        shunt_fraction: float | None = None,
        exchange: PassiveExchangeTerms | None = None,
        effective_va_l_min: float | None = None,
        ecmo_flow: float = 0.0,
        alveolar_vent_l_min: float | None = None,
    ) -> tuple[float, float]:
        """Net (O2, N2) transport from inspired gas into the lung and blood stores, STPD L/min."""
        if math.isnan(patency) or patency <= 0.0 or not math.isfinite(dt) or dt <= 0.0:
            return 0.0, 0.0
        dt = min(dt, 3600.0)
        patency_c, fio2_c, n2o_uptake_l_min, lung_volume_l, apneic_flow_limit_l_min, ventilation, count = (
            self._prepare_exchange_inputs(
                fio2, va, patency, vq_mismatch, dt,
                apneic_flow_limit_l_min, n2o_uptake_l_min, lung_volume_l,
                5.0 if cardiac_output is None else cardiac_output,
                0.0 if shunt_fraction is None else shunt_fraction,
                effective_va_l_min, ecmo_flow, alveolar_vent_l_min,
            )
        )
        fin2_c = clamp_finite(fin2, 0.0, 1.0, 0.0)
        if count == 1:
            terms = (
                exchange
                if exchange is not None
                else self.passive_exchange_terms(
                    lung_volume_l, patency_c, n2o_uptake_l_min, dt, apneic_flow_limit_l_min,
                )
            )
            exhaled_vc = terms.exhaled_vc_btps_l
            frc_o2_l_min = 0.0
            if exhaled_vc != 0.0 and dt > 0.0:
                gas_o2 = fio2_c * self._atm_dry if exhaled_vc > 0.0 else self.state.p_alveolar_o2
                frc_o2_l_min = exhaled_vc * self._gas_capacity_per_l * gas_o2 * 60.0 / dt
            washout_l = terms.washout_stpd_l
            washout_o2_l_min = 0.0
            if washout_l > 0.0 and dt > 0.0:
                lung_o2 = (
                    self.gas_volume_l * self._gas_capacity_per_l * self.state.p_alveolar_o2
                    + frc_o2_l_min * dt / 60.0
                )
                washout_o2_l_min = (
                    min(max(0.0, 0.85 * lung_o2), washout_l * clamp01(self.state.p_alveolar_o2 / self._atm_dry))
                    * 60.0
                    / dt
                )
            initial_flux = (
                ventilation * self._btps_to_stpd
                * (fio2_c - self.state.p_alveolar_o2 / self._atm_dry)
                + terms.passive_stpd_l_min * fio2_c
                - washout_o2_l_min
            )
            mixing = ventilation * dt / (120.0 * terms.gas_vol_l)
            o2_flux = frc_o2_l_min + (initial_flux + mixing * self._pulmonary_o2_uptake) / (1.0 + mixing)
            o2_flux = min(0.0, o2_flux) if fio2_c <= 0.0 else o2_flux

            sim_fn2 = self.alveolar_fn2
            initial_n2_l = self._gas_volume_at(self.frc, self._apneic_gas_deficit_l) * self._btps_to_stpd * sim_fn2
            sim_lung_n2 = initial_n2_l
            if exhaled_vc != 0.0:
                gas_n2 = fin2_c if exhaled_vc > 0.0 else sim_fn2
                sim_lung_n2 += exhaled_vc * self._btps_to_stpd * gas_n2
            gas_stpd_l = terms.gas_vol_l * self._btps_to_stpd
            sim_lung_n2, _, _ = self._step_nitrogen_store(
                sim_lung_n2,
                sim_fn2,
                fin2_c,
                ventilation,
                terms.passive_stpd_l_min,
                terms.washout_stpd_l,
                gas_stpd_l,
                dt,
            )
            return o2_flux, (sim_lung_n2 - initial_n2_l) * 60.0 / dt

        sub_dt = dt / count
        start_frc = self.frc
        sim_frc = self.frc
        sim_deficit = self._apneic_gas_deficit_l
        sim_pao2 = self.state.p_alveolar_o2
        total_o2_l = 0.0
        sim_fn2 = self.alveolar_fn2
        initial_n2_l = self._gas_volume_at(sim_frc, sim_deficit) * self._btps_to_stpd * sim_fn2
        sim_lung_n2 = initial_n2_l
        for i in range(count):
            sub_target_vol = (
                start_frc + (lung_volume_l - start_frc) * (i + 1) / count
                if lung_volume_l is not None and patency_c >= 0.10
                else lung_volume_l
            )
            terms = self.passive_exchange_terms(
                sub_target_vol, patency_c, n2o_uptake_l_min, sub_dt, apneic_flow_limit_l_min,
                frc_l=sim_frc, deficit_l=sim_deficit,
            )
            gas_vol_before = self._gas_volume_at(sim_frc, sim_deficit)
            exhaled_vc = terms.exhaled_vc_btps_l
            frc_o2_l = 0.0
            if exhaled_vc != 0.0:
                gas_o2 = fio2_c * self._atm_dry if exhaled_vc > 0.0 else sim_pao2
                frc_o2_l = exhaled_vc * self._gas_capacity_per_l * gas_o2
            frc_o2_l_min = frc_o2_l * 60.0 / sub_dt
            lung_o2_pre = gas_vol_before * self._gas_capacity_per_l * sim_pao2 + frc_o2_l
            washout_l = terms.washout_stpd_l
            washout_o2_l_min = (
                min(max(0.0, 0.85 * lung_o2_pre), washout_l * clamp01(sim_pao2 / self._atm_dry)) * 60.0 / sub_dt
                if washout_l > 0.0
                else 0.0
            )
            initial_flux = (
                ventilation * self._btps_to_stpd * (fio2_c - sim_pao2 / self._atm_dry)
                + terms.passive_stpd_l_min * fio2_c
                - washout_o2_l_min
            )
            mixing = ventilation * sub_dt / (120.0 * terms.gas_vol_l)
            sub_flux = frc_o2_l_min + (initial_flux + mixing * self._pulmonary_o2_uptake) / (1.0 + mixing)
            if fio2_c <= 0.0 and sub_flux > 0.0:
                sub_flux = 0.0
            sub_o2_total = sub_flux * sub_dt / 60.0
            total_o2_l += sub_o2_total
            gas_cap_after = terms.gas_vol_l * self._gas_capacity_per_l
            next_lung_o2 = max(0.0, lung_o2_pre + (sub_o2_total - frc_o2_l) - self._pulmonary_o2_uptake * sub_dt / 60.0)
            if gas_cap_after > 1e-9:
                sim_pao2 = clamp(next_lung_o2 / gas_cap_after, 0.0, self._atm_dry)

            if exhaled_vc != 0.0:
                gas_n2 = fin2_c if exhaled_vc > 0.0 else sim_fn2
                sim_lung_n2 += exhaled_vc * self._btps_to_stpd * gas_n2
            gas_stpd_l = terms.gas_vol_l * self._btps_to_stpd
            sim_lung_n2, sim_fn2, _ = self._step_nitrogen_store(
                sim_lung_n2,
                sim_fn2,
                fin2_c,
                ventilation,
                terms.passive_stpd_l_min,
                terms.washout_stpd_l,
                gas_stpd_l,
                sub_dt,
            )

            sim_frc += terms.volume_change_l
            sim_deficit = terms.deficit_after_refill_l
        o2_flux = total_o2_l * 60.0 / dt
        o2_flux = min(0.0, o2_flux) if fio2_c <= 0.0 else o2_flux
        return o2_flux, (sim_lung_n2 - initial_n2_l) * 60.0 / dt

    def _reconcile_functional_hb_pool(
        self,
        idx: int,
        old_hb_o2: float,
        pool_hb_o2: float,
        pool_methb: float,
        solubility: float,
    ) -> None:
        """Update pool O2 content at fixed dissolved PO2 when functional Hb changes (MetHb or Hb rescale).

        Resolves current PO2/saturation from conserved pool content if fluid transfers shifted it,
        and preserves mixed low-V/Q end-capillary saturation on pool 0 by scaling only the
        affinity shift rather than re-evaluating concave sat(mean_PO2).
        """
        if self.fluids is not None:
            if idx == 0:
                pool_dpg = self._pulm_dpg_fraction
            elif idx == 1:
                pool_dpg = self.fluids.arterial_rbc_23dpg_fraction
            else:
                pool_dpg = self.fluids.rbc_23dpg_fraction
        else:
            pool_dpg = 1.0
        old_p50 = self._blood_p50[idx]
        c_old = self.gas_transport.oxygen[idx]
        po2_cur = self._blood_po2[idx]
        sat_cur = self._blood_saturations[idx]
        expected_c = _O2_PER_HB * old_hb_o2 * sat_cur + solubility * po2_cur
        if abs(expected_c - c_old) > 1e-10:
            po2_cur, sat_cur = _blood_po2_and_sat_from_content(
                c_old, old_hb_o2, old_p50, po2_cur, solubility=solubility,
            )
        p50 = self._acid_base_p50(
            self._blood_ph[idx],
            self._blood_pressures[idx],
            methb_fraction=pool_methb,
            dpg_fraction=pool_dpg,
        )
        if abs(p50 - old_p50) > 1e-12:
            sat_ref_old = _blood_saturation_at_p50(po2_cur, old_p50)
            sat_ref_new = _blood_saturation_at_p50(po2_cur, p50)
            sat = (
                clamp01(sat_cur * (sat_ref_new / sat_ref_old))
                if sat_ref_old > 1e-12
                else sat_ref_new
            )
        else:
            sat = sat_cur
        self._blood_po2[idx] = po2_cur
        self._blood_p50[idx] = p50
        self._blood_p50_env[idx] = (self._temp_c, pool_dpg, pool_methb)
        self._blood_saturations[idx] = sat
        self.gas_transport.oxygen[idx] = _O2_PER_HB * pool_hb_o2 * sat + solubility * po2_cur

    def sync_methemoglobin(
        self,
        methb_fraction: float,
        arterial_methb_fraction: float | None = None,
        *,
        hb_g_dl: float | None = None,
        cardiac_output: float = 5.0,
        pulmonary_flow: float | None = None,
        force_all_pools: bool = False,
    ) -> None:
        """Synchronize methemoglobin fraction and functional blood O2 content immediately (including paused)."""
        methb = clamp_finite(methb_fraction, 0.0, 0.85, self._methb_fraction)
        art_methb = (
            methb
            if arterial_methb_fraction is None
            else clamp_finite(arterial_methb_fraction, 0.0, 0.85, self._arterial_methb_fraction)
        )
        self._methb_fraction = methb
        self._arterial_methb_fraction = art_methb
        hb = (
            self.baseline_hb
            if (hb_g_dl is None or math.isnan(hb_g_dl))
            else clamp_finite(hb_g_dl, 1.0, 25.0, self.baseline_hb)
        )
        cardiac_output = clamp_finite(cardiac_output, 0.0, 60.0, 0.0)
        pulm_co = (
            cardiac_output
            if pulmonary_flow is None
            else clamp_finite(pulmonary_flow, 0.0, 60.0, 0.0)
        )
        transport = self.gas_transport
        if force_all_pools or self.fluids is None:
            transport.hb = [hb, hb, hb]
        co_ref = 0.30 * max(0.1, self.baseline_co_l_min)
        circ_est = clamp01(max(0.0, cardiac_output) / co_ref)
        pulm_mix = min(circ_est, clamp01(pulm_co / co_ref))
        if force_all_pools:
            self._pulm_methb_fraction = methb
        elif pulm_mix > 0.0:
            self._pulm_methb_fraction += pulm_mix * (methb - self._pulm_methb_fraction)
        hb0_total, hb1_total, hb2_total = transport.hb
        hb0_o2 = hb0_total * (1.0 - self._pulm_methb_fraction)
        hb1_o2 = hb1_total * (1.0 - art_methb)
        hb2_o2 = hb2_total * (1.0 - methb)
        sol = self._o2_solubility_now
        if force_all_pools or (pulm_mix > 0.0 and abs(hb0_o2 - self._pulm_hb) > 1e-12):
            if not force_all_pools and hb0_o2 > self._pulm_hb:
                # MetHb reduction yields deoxy-Hb while conserving blood O2 content.
                self._pulm_hb = hb0_o2
                self._resolve_blood_pool(0, hb0_o2)
            else:
                self._reconcile_functional_hb_pool(0, self._pulm_hb, hb0_o2, self._pulm_methb_fraction, sol)
                self._pulm_hb = hb0_o2
        if force_all_pools or (cardiac_output > 0.0 and abs(hb1_o2 - self._arterial_hb_o2) > 1e-12):
            if not force_all_pools and hb1_o2 > self._arterial_hb_o2:
                self._arterial_hb = hb1_total
                self._arterial_hb_o2 = hb1_o2
                self._resolve_blood_pool(1, hb1_o2)
            else:
                self._reconcile_functional_hb_pool(1, self._arterial_hb_o2, hb1_o2, art_methb, sol)
                self._arterial_hb = hb1_total
                self._arterial_hb_o2 = hb1_o2
        if force_all_pools or abs(hb2_o2 - self._oxygen_hb) > 1e-12:
            if not force_all_pools and hb2_o2 > self._oxygen_hb:
                self._oxygen_hb = hb2_o2
                self._resolve_blood_pool(2, hb2_o2)
            else:
                self._reconcile_functional_hb_pool(2, self._oxygen_hb, hb2_o2, methb, sol)
                self._oxygen_hb = hb2_o2
        if self._va_regional_pools is not None and (force_all_pools or cardiac_output > 0.0):
            art_dpg_now = self.fluids.arterial_rbc_23dpg_fraction if self.fluids is not None else 1.0
            for pool in self._va_regional_pools:
                o2_c, co2_c, base_c, old_hb_o2, old_methb, pool_dpg, pool_alb, pool_phos = pool
                total_hb = hb if force_all_pools else (old_hb_o2 / max(1e-6, 1.0 - old_methb))
                new_hb_o2 = total_hb * (1.0 - art_methb)
                new_dpg = art_dpg_now if force_all_pools else pool_dpg
                if force_all_pools or abs(new_hb_o2 - old_hb_o2) > 1e-12 or abs(art_methb - old_methb) > 1e-12:
                    if force_all_pools or new_hb_o2 <= old_hb_o2:
                        pool_chem = self._chemistry_for_composition(total_hb, pool_alb, pool_phos)
                        pco2_p, ph_p, po2_p, _, _, _ = _blood_resolve_contents(
                            pool_chem, co2_c, o2_c, base_c, old_hb_o2, self._temp_c,
                            self._blood_pressures[1], self._blood_ph[1], self._blood_po2[1],
                            temp_p50=self._temperature_p50_now, pco2_scale=self._pco2_temp_scale_now,
                            solubility=sol, dpg_fraction=pool_dpg, methb_fraction=old_methb,
                        )
                        new_p50 = self._acid_base_p50(
                            ph_p, pco2_p, methb_fraction=art_methb, dpg_fraction=new_dpg,
                        )
                        new_sat = _blood_saturation_at_p50(po2_p, new_p50)
                        pool[0] = _O2_PER_HB * new_hb_o2 * new_sat + sol * po2_p
                    pool[3] = new_hb_o2
                    pool[4] = art_methb
                    pool[5] = new_dpg
            if self._va_regional_sys_ref is not None:
                ref = list(self._va_regional_sys_ref)
                ref[0] = self.gas_transport.oxygen[1]
                ref[3] = self._arterial_hb_o2
                ref[4] = art_methb
                ref[5] = art_dpg_now
                self._va_regional_sys_ref = tuple(ref)
            self._resolve_va_regional_pools(self._temp_c)
        if force_all_pools and self._parked_circuit_vol_l > 0.0:
            # Refresh parked isolated-CPB blood O2 content at constant PO2 when MetHb is cleared.
            old_p_methb = self._parked_circuit_methb
            old_p_hb_o2 = self._parked_circuit_hb * (1.0 - old_p_methb)
            new_p_hb_o2 = self._parked_circuit_hb * (1.0 - methb)
            if abs(new_p_hb_o2 - old_p_hb_o2) > 1e-12 or abs(methb - old_p_methb) > 1e-12:
                alb_p = self.fluids.plasma_albumin_g_l if self.fluids is not None else 42.0
                phos_p = (
                    self.fluids.amounts["phosphate"] / self.fluids.active_ecf_l
                    if self.fluids is not None
                    else 1.15
                )
                dpg_p = self.fluids._parked_dpg if self.fluids is not None else 1.0
                parked_chem = self._chemistry_for_composition(self._parked_circuit_hb, alb_p, phos_p)
                pco2_p, ph_p, po2_p, _, _, _ = _blood_resolve_contents(
                    parked_chem, self._parked_circuit_co2, self._parked_circuit_o2,
                    self._parked_circuit_base, old_p_hb_o2, self._temp_c,
                    self._blood_pressures[2], self._blood_ph[2], self._blood_po2[2],
                    temp_p50=self._temperature_p50_now, pco2_scale=self._pco2_temp_scale_now,
                    solubility=sol, dpg_fraction=dpg_p, methb_fraction=old_p_methb,
                )
                new_p50 = self._acid_base_p50(ph_p, pco2_p, methb_fraction=methb, dpg_fraction=dpg_p)
                new_sat = _blood_saturation_at_p50(po2_p, new_p50)
                self._parked_circuit_o2 = _O2_PER_HB * new_p_hb_o2 * new_sat + sol * po2_p
                self._parked_circuit_methb = methb
        self._publish_blood_gases()

    def step(self, dt: float, ce_prop: float, ce_remi: float, mech_vent_mv: float = 0.0,
             fio2: float = 0.21, ce_roc: float = 0.0, mac_sevo: float = 0.0,
             mech_rr: float = 0.0, mech_vt_l: float = 0.0,
             airway_patency: float = 1.0, ventilation_efficiency: float = 1.0,
             vq_mismatch: float = 0.0,
             hb_g_dl: float | None = None, hematocrit: float | None = None,
             cardiac_output: float = 5.0,
             metabolic_factor: float = 1.0,
             blood_volume_ml: float | None = None,
             measured_breaths: bool = False,
             unconscious: float = 0.0, lung_volume_l: float | None = None,
             shunt_fraction: float = 0.0, temp_c: float = 37.0,
             opioid_controller_fraction: float = 1.0, neuromuscular_strength: float = 1.0,
             opioid_rate_fraction: float = 1.0, airway_pressure: float = 0.0,
             central_drive_fraction: float = 1.0,
             ketamine_cp: float = 0.0,
             ketamine_ce: float = 0.0,
             mac_n2o: float = 0.0,
             n2o_uptake_l_min: float = 0.0,
             fin2: float | None = None,
             apneic_flow_limit_l_min: float | None = None,
             mech_supported_fraction: float = 1.0,
             mech_va_l_min: float | None = None,
             muscle_fatigue: float = 0.0,
             exchange: PassiveExchangeTerms | None = None,
             pulmonary_flow: float | None = None,
             extracorporeal=None,
             embolic_alveolar_deadspace: float = 0.0,
             ppv_alveolar_deadspace: float = 0.0,
             exogenous_co2_ml_min: float = 0.0,
             ce_fentanyl: float = 0.0,
             methb_fraction: float = 0.0,
             arterial_methb_fraction: float | None = None,
             extracorporeal_flow_l_min: float | None = None,
             naloxone_dr: float = 1.0,
             opioid_hvr_fraction: float | None = None,
             nociceptive_drive: float = 0.0,
             ce_dex: float = 0.0) -> RespState:
        """Advance ventilatory control and blood-lung gas exchange by dt seconds."""
        if not math.isfinite(dt) or dt < 0.0:
            return self.state
        dt = min(dt, 3600.0)
        fluid_synced = self._fluid_synced_for_step
        self._fluid_synced_for_step = False
        if math.isfinite(
            ce_prop + ce_remi + ce_fentanyl + mech_vent_mv + fio2 + ce_roc + mac_sevo + mac_n2o
            + mech_rr + mech_vt_l + airway_patency + ventilation_efficiency + vq_mismatch
            + metabolic_factor + unconscious + temp_c + opioid_controller_fraction
            + neuromuscular_strength + opioid_rate_fraction + airway_pressure
            + central_drive_fraction + ketamine_cp + ketamine_ce + n2o_uptake_l_min
            + mech_supported_fraction + muscle_fatigue + embolic_alveolar_deadspace
            + ppv_alveolar_deadspace + exogenous_co2_ml_min + methb_fraction + naloxone_dr
            + cardiac_output + shunt_fraction + nociceptive_drive
        ):
            if ce_prop > 1e6:
                ce_prop = 1e6
            if ce_remi > 1e6:
                ce_remi = 1e6
            if ce_fentanyl > 1e6:
                ce_fentanyl = 1e6
            if mech_vent_mv < 0.0:
                mech_vent_mv = 0.0
            elif mech_vent_mv > 200.0:
                mech_vent_mv = 200.0
            if fio2 < 0.0:
                fio2 = 0.0
            elif fio2 > 1.0:
                fio2 = 1.0
            if ce_roc < 0.0:
                ce_roc = 0.0
            elif ce_roc > 1e6:
                ce_roc = 1e6
            if mac_sevo < 0.0:
                mac_sevo = 0.0
            elif mac_sevo > 1e6:
                mac_sevo = 1e6
            if mac_n2o < 0.0:
                mac_n2o = 0.0
            elif mac_n2o > 1e6:
                mac_n2o = 1e6
            if mech_rr < 0.0:
                mech_rr = 0.0
            elif mech_rr > 200.0:
                mech_rr = 200.0
            if mech_vt_l < 0.0:
                mech_vt_l = 0.0
            elif mech_vt_l > 10.0:
                mech_vt_l = 10.0
            if metabolic_factor > 20.0:
                metabolic_factor = 20.0
            if airway_pressure < -50.0:
                airway_pressure = -50.0
            elif airway_pressure > 150.0:
                airway_pressure = 150.0
            if ketamine_cp > 1e6:
                ketamine_cp = 1e6
            if ketamine_ce > 1e6:
                ketamine_ce = 1e6
            if n2o_uptake_l_min < -50.0:
                n2o_uptake_l_min = -50.0
            elif n2o_uptake_l_min > 50.0:
                n2o_uptake_l_min = 50.0
            if exogenous_co2_ml_min < 0.0:
                exogenous_co2_ml_min = 0.0
            elif exogenous_co2_ml_min > 5000.0:
                exogenous_co2_ml_min = 5000.0
            if temp_c < 12.0:
                temp_c = 12.0
            elif temp_c > 44.0:
                temp_c = 44.0
            nal_dr = 1.0 if naloxone_dr < 1.0 else (1e6 if naloxone_dr > 1e6 else float(naloxone_dr))
            if cardiac_output < 0.0:
                cardiac_output = 0.0
            elif cardiac_output > 60.0:
                cardiac_output = 60.0
            if shunt_fraction < 0.0:
                shunt_fraction = 0.0
            elif shunt_fraction > 0.95:
                shunt_fraction = 0.95
        else:
            ce_prop = clamp_finite(ce_prop, 0.0, 1e6, 0.0)
            ce_remi = clamp_finite(ce_remi, 0.0, 1e6, 0.0)
            ce_fentanyl = clamp_finite(ce_fentanyl, 0.0, 1e6, 0.0)
            mech_vent_mv = clamp_finite(mech_vent_mv, 0.0, 200.0, 0.0)
            fio2 = clamp_finite(fio2, 0.0, 1.0, 0.21)
            ce_roc = clamp_finite(ce_roc, 0.0, 1e6, 0.0)
            mac_sevo = clamp_finite(mac_sevo, 0.0, 1e6, 0.0)
            mac_n2o = clamp_finite(mac_n2o, 0.0, 1e6, 0.0)
            mech_rr = clamp_finite(mech_rr, 0.0, 200.0, 0.0)
            mech_vt_l = clamp_finite(mech_vt_l, 0.0, 10.0, 0.0)
            airway_patency = clamp_finite(airway_patency, 0.0, 1.0, 1.0)
            ventilation_efficiency = clamp_finite(ventilation_efficiency, 0.0, 1.0, 1.0)
            vq_mismatch = clamp_finite(vq_mismatch, 0.0, 1.0, 0.0)
            metabolic_factor = clamp_finite(metabolic_factor, 0.1, 20.0, 1.0)
            unconscious = clamp_finite(unconscious, 0.0, 1.0, 0.0)
            temp_c = clamp_finite(temp_c, 12.0, 44.0, self._temp_c)
            opioid_controller_fraction = clamp_finite(opioid_controller_fraction, 0.0, 1.0, 1.0)
            neuromuscular_strength = clamp_finite(neuromuscular_strength, 0.0, 1.0, 1.0)
            opioid_rate_fraction = clamp_finite(opioid_rate_fraction, 0.0, 1.0, 1.0)
            airway_pressure = clamp_finite(airway_pressure, -50.0, 150.0, 0.0)
            central_drive_fraction = clamp_finite(central_drive_fraction, 0.0, 1.0, 1.0)
            ketamine_cp = clamp_finite(ketamine_cp, 0.0, 1e6, 0.0)
            ketamine_ce = clamp_finite(ketamine_ce, 0.0, 1e6, 0.0)
            n2o_uptake_l_min = clamp_finite(n2o_uptake_l_min, -50.0, 50.0, 0.0)
            mech_supported_fraction = clamp_finite(mech_supported_fraction, 0.0, 1.0, 1.0)
            muscle_fatigue = clamp_finite(muscle_fatigue, 0.0, 1.0, 0.0)
            embolic_alveolar_deadspace = clamp_finite(embolic_alveolar_deadspace, 0.0, 1.0, 0.0)
            ppv_alveolar_deadspace = clamp_finite(ppv_alveolar_deadspace, 0.0, 1.0, 0.0)
            exogenous_co2_ml_min = clamp_finite(exogenous_co2_ml_min, 0.0, 5000.0, 0.0)
            methb_fraction = clamp_finite(methb_fraction, 0.0, 0.85, self._methb_fraction)
            nal_dr = clamp_finite(naloxone_dr, 1.0, 1e6, 1.0)
            cardiac_output = clamp_finite(cardiac_output, 0.0, 60.0, 0.0)
            shunt_fraction = clamp_finite(shunt_fraction, 0.0, 0.95, self.shunt_fraction)
            nociceptive_drive = clamp_finite(nociceptive_drive, 0.0, 1.0, 0.0)
        if hb_g_dl is not None:
            hb_g_dl = None if math.isnan(hb_g_dl) else clamp_finite(hb_g_dl, 1.0, 25.0, self.baseline_hb)
        if hematocrit is not None:
            hematocrit = None if math.isnan(hematocrit) else clamp_finite(hematocrit, 0.03, 0.75, self.baseline_hct)
        if lung_volume_l is not None:
            lung_volume_l = clamp(float(lung_volume_l), 0.10, 50.0) if math.isfinite(lung_volume_l) else None
        if fin2 is not None:
            fin2 = None if math.isnan(fin2) else clamp_finite(fin2, 0.0, 1.0, 0.0)
        if apneic_flow_limit_l_min is not None and not math.isfinite(apneic_flow_limit_l_min):
            apneic_flow_limit_l_min = None
        if mech_va_l_min is not None:
            mech_va_l_min = None if math.isnan(mech_va_l_min) else clamp_finite(mech_va_l_min, 0.0, 200.0, 0.0)
        if arterial_methb_fraction is not None:
            arterial_methb_fraction = clamp_finite(arterial_methb_fraction, 0.0, 0.85, self._arterial_methb_fraction)
        if pulmonary_flow is not None:
            pulmonary_flow = clamp_finite(pulmonary_flow, 0.0, 60.0, 0.0)
        transport = self.gas_transport
        raw_bv = self.baseline_blood_volume_ml if blood_volume_ml is None else blood_volume_ml
        blood_volume = clamp_finite(raw_bv, 200.0, 20000.0, self.baseline_blood_volume_ml)
        if self.fluids is None or abs(transport.blood_volume - blood_volume / 1000.0) > 1e-9:
            transport.resize_blood(blood_volume / 1000.0)
        ecmo_active = extracorporeal is not None and extracorporeal.is_active
        raw_ecmo_flow = (
            (
                float(extracorporeal_flow_l_min)
                if extracorporeal_flow_l_min is not None
                else extracorporeal.state.blood_flow_l_min
            )
            if ecmo_active
            else 0.0
        )
        ecmo_flow_ref = clamp_finite(raw_ecmo_flow, 0.0, 60.0, 0.0)
        pulm_co = cardiac_output if pulmonary_flow is None else clamp(pulmonary_flow, 0.0, 60.0)
        vent_cfl_est = max(
            mech_vent_mv,
            mech_rr * mech_vt_l,
            mech_va_l_min if mech_va_l_min is not None else 0.0,
            self.state.va,
        )
        count = self._exchange_substep_count(
            dt,
            cardiac_output,
            shunt_fraction,
            ecmo_flow=ecmo_flow_ref,
            alveolar_vent_l_min=vent_cfl_est,
            airway_patency=airway_patency,
            apneic_flow_limit_l_min=apneic_flow_limit_l_min,
        )
        sub_dt = dt / count
        start_frc = self.frc
        state = self.state

        ce_remi_pos = max(0.0, ce_remi)
        ce_fent_pos = max(0.0, ce_fentanyl)
        raw_opioid = ce_remi_pos + self.FENTANYL_RESP_POTENCY * ce_fent_pos
        prop_keep = 1.0 - hill_function(ce_prop, self.c50_prop, self.gamma_prop)
        sevo_apnea = clamp01((2.0 - mac_sevo) / 0.6)
        sevo_keep = (1.0 - hill_function(mac_sevo, self.c50_sevo_mac, self.gamma_sevo)) * sevo_apnea
        nmba_factor = (
            (1.0 - self.central_nmba_block(ce_roc, mac_sevo, mac_n2o))
            * clamp01(neuromuscular_strength)
        )
        fatigue_keep = 1.0 - clamp01(muscle_fatigue)
        muscle_factor = nmba_factor * fatigue_keep
        airway_patency = clamp01(airway_patency)
        ventilation_efficiency = clamp01(ventilation_efficiency)
        unconscious = clamp01(unconscious)
        noc_target = clamp01(nociceptive_drive)
        alpha_noc = -math.expm1(-sub_dt / self.NOCICEPTIVE_DRIVE_TAU_S) if sub_dt > 0.0 else 0.0
        # Rapid high-dose IV ketamine push (Cp > 6.5 mcg/mL under Kamp 2020 V1)
        # can cause brief central depression; steady-state ketamine shifts the
        # CO2 response rightward ~2 mmHg without flattening its slope (Bourke 1987).
        ket_bolus_keep = 1.0 / (1.0 + max(0.0, ketamine_cp - 6.5) / 5.0)
        ket_co2_shift = 2.0 * clamp01(max(0.0, ketamine_ce) / 2.2)
        dex_pos = clamp_finite(ce_dex, 0.0, 1e6, 0.0)
        # Belleville 1992 / Hsu 2004 / Lodenius 2016: dexmedetomidine produces a
        # modest sleep-like PaCO2 rise (+4-5 mmHg) and moderate HCVR slope
        # attenuation (-18% at 0.66 ng/mL, up to -35% at higher doses) while
        # preserving rhythmic drive and mildly raising RR at TCI concentrations.
        dex_co2_shift = 4.5 * hill_function(dex_pos, 0.85, 1.2) if dex_pos > 0.0 else 0.0
        dex_hcvr_keep = 1.0 - 0.35 * hill_function(dex_pos, 0.70, 1.2) if dex_pos > 0.0 else 1.0
        dex_rate = 1.0 + 0.30 * hill_function(dex_pos, 1.5, 1.5) if dex_pos > 0.0 else 1.0
        self._central_drive_fraction = clamp01(central_drive_fraction * ket_bolus_keep)

        # At Ce_prop=1 the opioid C50 is 0.84 * 1.6 ng/mL (Olofsen 2010); sub-anesthetic
        # sevoflurane shifts resting hypercapnic opioid C50 leftward too (Dahan 2001
        # alfentanil-sevoflurane data extended across opioids).
        remi_c50 = self.c50_remi * self._anesthetic_opioid_c50_factor(ce_prop, mac_sevo)
        baseline_gain = self.hcvr_slope_baseline / 2.2 * (0.42 / 7.2)
        gain = baseline_gain * prop_keep ** (self.prop_co2_gain_exponent - 1.0) * sevo_keep * dex_hcvr_keep
        long_opioid_keep = clamp01(opioid_controller_fraction)
        long_opioid_hvr = (
            long_opioid_keep
            if opioid_hvr_fraction is None
            else clamp_finite(opioid_hvr_fraction, 0.0, 1.0, long_opioid_keep)
        )
        long_opioid_rate = clamp01(opioid_rate_fraction)
        # Above therapeutic opioid analgesia (long_opioid_keep < OPIOID_OVERDOSE_THRESHOLD),
        # morphine and hydromorphone shift the apneic threshold and flatten CO2 sensitivity.
        long_opioid_shift = (
            7.5 * (self.OPIOID_OVERDOSE_THRESHOLD - long_opioid_keep) / max(0.05, long_opioid_keep)
            if long_opioid_keep < self.OPIOID_OVERDOSE_THRESHOLD
            else 0.0
        )
        remi_c50_ratio = remi_c50 / self.c50_remi
        fent_shift_target = self._fentanyl_shift_target(ce_fent_pos, remi_c50_ratio)
        remi_shift = 0.5 * ce_remi_pos / remi_c50 + long_opioid_shift
        opioid_shift_eq = remi_shift + fent_shift_target
        vd = self.vd_deadspace + 0.0025 * max(0.0, airway_pressure - 12.0)
        # Assisted volumes arrive net of any mask leak; upper-airway stenosis
        # increases turbulent dead-space mixing while distal bronchospasm lowers
        # alveolar exchange efficiency on supported breaths without double-counting
        # mechanics resistance on spontaneous breaths or V/Q dead space downstream.
        upper_eff = max(0.1, 1.0 - 0.2 * (1.0 - airway_patency))
        bronch_eff = clamp01(ventilation_efficiency / upper_eff)
        resistive_keep = 1.0 / (1.0 + 1.25 * (1.0 - bronch_eff))
        mech_bronch_eff = 1.0 - clamp01(mech_supported_fraction) * (1.0 - bronch_eff)
        alveolar_vt_mech = max(0.0, mech_vt_l - vd) * upper_eff * mech_bronch_eff
        if mech_vt_l <= 0 and mech_vent_mv > 0 and mech_rr > 0:
            inferred_vt = mech_vent_mv / mech_rr
            alveolar_vt_mech = max(0.0, inferred_vt - vd) * upper_eff * mech_bronch_eff
        ref_rr_mech = max(0.0, mech_rr)
        vq_mismatch = clamp01(vq_mismatch)
        metabolic_factor = max(0.1, float(metabolic_factor))
        perfusion_ratio = 1.0
        if self.baseline_co_l_min > 0:
            perfusion_ratio = clamp(pulm_co / self.baseline_co_l_min, 0.05, 1.2)
        perfusion_excess = self.perfusion_deadspace_gain * clamp01(1.0 - perfusion_ratio)
        hb = self.baseline_hb if hb_g_dl is None else hb_g_dl
        hct = self.baseline_hct if hematocrit is None else hematocrit
        methb = clamp(float(methb_fraction), 0.0, 0.85)
        art_methb = methb if arterial_methb_fraction is None else clamp(float(arterial_methb_fraction), 0.0, 0.85)
        prev_methb = self._methb_fraction
        prev_art_methb = self._arterial_methb_fraction
        self._methb_fraction = methb
        self._arterial_methb_fraction = art_methb
        if self.fluids is None:
            thb = transport.hb
            thb[0] = thb[1] = thb[2] = hb
        dpg_ven = self.fluids.rbc_23dpg_fraction if self.fluids is not None else 1.0
        if pulm_co > 0.0 and cardiac_output > 0.0 and dt > 0.0:
            pulm_rate = pulm_co / (60.0 * max(1e-4, transport.volumes[0]))
            pulm_decay = math.exp(-pulm_rate * dt)
            self._pulm_methb_fraction = methb + (self._pulm_methb_fraction - methb) * pulm_decay
            self._pulm_dpg_fraction = dpg_ven + (self._pulm_dpg_fraction - dpg_ven) * pulm_decay
            if self.fluids is not None:
                if fluid_synced:
                    alb_ven = self._synced_fluid_alb
                    pi_ven = self._synced_fluid_pi
                else:
                    alb_ven = float(self.fluids.plasma_albumin_g_l)
                    pi_ven = float(self.fluids.amounts["phosphate"] / self.fluids.active_ecf_l)
                self._pulm_alb = (
                    alb_ven if self._pulm_alb is None else alb_ven + (self._pulm_alb - alb_ven) * pulm_decay
                )
                self._pulm_pi = (
                    pi_ven if self._pulm_pi is None else pi_ven + (self._pulm_pi - pi_ven) * pulm_decay
                )
        hb0_o2 = transport.hb[0] * (1.0 - self._pulm_methb_fraction)
        art_hb = transport.hb[1]
        hb_art_o2 = art_hb * (1.0 - art_methb)
        hb_o2 = transport.hb[2] * (1.0 - methb)
        prev_pulm_hb = self._pulm_hb
        prev_art_hb_o2 = self._arterial_hb_o2
        prev_oxy_hb = self._oxygen_hb
        old_o2_solubility = self._o2_solubility_now
        temp_changed = temp_c != self._temp_c
        new_solubility = _blood_temperature_o2_solubility(temp_c) if temp_changed else old_o2_solubility
        old_hb, old_hct = self._chemistry_composition
        standalone_hb_changed = self.fluids is None and abs(hb - old_hb) > 1e-6 * old_hb
        if standalone_hb_changed or (cardiac_output > 0.0 and pulm_co > 0.0 and abs(hb0_o2 - self._pulm_hb) > 1e-12):
            if not standalone_hb_changed and hb0_o2 > self._pulm_hb:
                self._pulm_hb = hb0_o2
            else:
                self._reconcile_functional_hb_pool(0, self._pulm_hb, hb0_o2, self._pulm_methb_fraction, old_o2_solubility)
                self._pulm_hb = hb0_o2
        if standalone_hb_changed or (cardiac_output > 0.0 and abs(hb_art_o2 - self._arterial_hb_o2) > 1e-12):
            if not standalone_hb_changed and hb_art_o2 > self._arterial_hb_o2:
                self._arterial_hb = art_hb
                self._arterial_hb_o2 = hb_art_o2
            else:
                self._reconcile_functional_hb_pool(1, self._arterial_hb_o2, hb_art_o2, art_methb, old_o2_solubility)
                self._arterial_hb = art_hb
                self._arterial_hb_o2 = hb_art_o2
        elif self.fluids is None and cardiac_output > 0.0:
            self._arterial_hb = hb
        if standalone_hb_changed or abs(hb_o2 - self._oxygen_hb) > 1e-12:
            if not standalone_hb_changed and hb_o2 > self._oxygen_hb:
                # MetHb reduction yields deoxy-Hb while conserving blood O2 across all flows.
                self._oxygen_hb = hb_o2
            else:
                self._reconcile_functional_hb_pool(2, self._oxygen_hb, hb_o2, methb, old_o2_solubility)
                self._oxygen_hb = hb_o2
        # Fluid kinetics move Hb slightly every step; rebuild buffering for measurable changes.
        if abs(hb - old_hb) > 1e-6 * old_hb or abs(hct - old_hct) > 1e-6 * old_hct:
            if self.fluids is None:
                previous_reference = self._reference_buffer_base
                self._set_blood_composition(hb, hct)
                shift = self._reference_buffer_base - previous_reference
                tb = transport.base
                tb[0] += shift
                tb[1] += shift
                tb[2] += shift
            else:
                self._set_blood_composition(hb, hct)
        old_pco2_scale = self._alveolar_pco2_scale
        if temp_changed:
            self._temp_c = temp_c
            pco2_scale = self._temperature_pco2_scale(temp_c)
            self._pco2_temp_scale_now = pco2_scale
            self._temperature_p50_now = self._temperature_p50(temp_c)
            self._o2_solubility_now = new_solubility
        else:
            pco2_scale = self._pco2_temp_scale_now
        self._alveolar_pco2_scale = pco2_scale
        self.shunt_fraction = clamp(shunt_fraction, 0.0, 0.95)
        self._set_low_vq(unconscious, airway_pressure, vq_mismatch, pao2_alv=state.p_alveolar_o2)
        # Above the critical delivery, extraction rises to hold consumption at
        # demand. Below it, consumption and aerobic CO2 production fall together.
        base_production = self.vco2 * metabolic_factor / 1000.0
        lung_demand = self.LUNG_TISSUE_FRACTION * base_production
        systemic_production = base_production - lung_demand
        demand = systemic_production / self.rq
        target_fn2 = clamp01(1.0 - fio2) if fin2 is None else clamp01(fin2)
        n2o_stpd_l_min = n2o_uptake_l_min * self._btps_to_stpd
        if sub_dt == self._alpha_sub_dt:
            alpha_drive, alpha_remi_slope, alpha_fent, alpha_wake, alpha_comp = self._alpha_cache
        else:
            alpha_drive = -math.expm1(-sub_dt / self.CO2_CONTROLLER_TAU_S)
            alpha_remi_slope = -math.expm1(-sub_dt / self.REMI_SLOPE_TAU_S)
            alpha_fent = -math.expm1(-sub_dt / self.FENTANYL_RESP_TAU_S)
            alpha_wake = -math.expm1(-sub_dt / self.WAKEFULNESS_TAU_S)
            alpha_comp = -math.expm1(-sub_dt / 120.0)
            self._alpha_sub_dt = sub_dt
            self._alpha_cache = (alpha_drive, alpha_remi_slope, alpha_fent, alpha_wake, alpha_comp)
        # Competitive naloxone displacement shortens respiratory controller
        # recovery lag toward rapid clinical reversal (IM/IN naloxone reversing IV
        # fentanyl in van Lemmen 2025; IV naloxone reversing buprenorphine in Yassen 2007b).
        if nal_dr > 1.0:
            alpha_drive_rec = -math.expm1(-sub_dt / max(12.0, self.CO2_CONTROLLER_TAU_S / nal_dr))
            alpha_remi_rec = -math.expm1(-sub_dt / max(10.0, self.REMI_SLOPE_TAU_S / nal_dr))
            alpha_fent_rec = -math.expm1(-sub_dt / max(8.0, self.FENTANYL_RESP_TAU_S / nal_dr))
        else:
            alpha_drive_rec = alpha_drive
            alpha_remi_rec = alpha_remi_slope
            alpha_fent_rec = alpha_fent
        ext_exchange_vol = transport.volumes[2] * -math.expm1(
            -max(0.0, cardiac_output) * sub_dt / (60.0 * transport.volumes[2])
        )

        for substep_idx in range(count):
            sub_lung_vol = (
                start_frc + (lung_volume_l - start_frc) * (substep_idx + 1) / count
                if count > 1 and lung_volume_l is not None and airway_patency >= 0.10
                else lung_volume_l
            )
            step_old_pco2_scale = old_pco2_scale if substep_idx == 0 else pco2_scale

            # Base deficit lowers the defended PCO2 by 1.2 mmHg per mmol/L;
            # metabolic alkalosis raises it by 0.70 mmHg per mmol/L via reduced VT
            # (chronic metabolic alkalosis in Javaheri 1982). Base excess, unlike bicarbonate, is stable during
            # acute respiratory shifts.
            be_delta = state.base_excess - self._reference_base_excess
            if be_delta < 0.0:
                compensated_pco2 = max(10.0, self.paco2_setpoint + 1.2 * be_delta)
            else:
                compensated_pco2 = min(self.paco2_setpoint + 15.0, self.paco2_setpoint + 0.70 * be_delta)
            target_compensation = self.paco2_setpoint / compensated_pco2
            self._metabolic_compensation += (target_compensation - self._metabolic_compensation) * alpha_comp
            use_ecmo_upper = ecmo_active and extracorporeal.is_arterial_support
            use_regional_upper = not use_ecmo_upper and self.has_regional_arterial_pools
            sensed_paco2 = (
                extracorporeal.state.upper_body_paco2_37
                if use_ecmo_upper
                else (
                    self.upper_arterial_gases[2]
                    if use_regional_upper
                    else (
                        self._blood_pressures[1]
                        if state.pa_co2 == self._last_published_pa_co2
                        else state.pa_co2
                    )
                )
            )
            eff_sensed_paco2 = max(10.0, sensed_paco2 - ket_co2_shift - dex_co2_shift)
            co2_excess = max(0.0, eff_sensed_paco2 * self._metabolic_compensation - self.paco2_setpoint)
            opioid_reference = 1.0 + gain * co2_excess
            target_fraction = long_opioid_keep - remi_shift / opioid_reference
            # Lag the fractional opioid controller rather than total CO2 drive so
            # drug-free CO2 swings do not produce a 150 s rebound overshoot while
            # clamped-CO2 remifentanil kinetics follow Olofsen 2010; fentanyl
            # already equilibrates through its slower ke0 (0.147/min) and uses
            # a shorter respiratory lag.
            if sub_dt > 0.0:
                a_drv = alpha_drive_rec if target_fraction > self._opioid_drive_fraction else alpha_drive
                a_rem = alpha_remi_rec if ce_remi_pos < self._remi_eff else alpha_remi_slope
                a_fnt = alpha_fent_rec if ce_fent_pos < self._fent_eff else alpha_fent
                a_fsh = alpha_fent_rec if fent_shift_target < self._fent_shift else alpha_fent
                self._opioid_drive_fraction += a_drv * (target_fraction - self._opioid_drive_fraction)
                self._remi_eff += a_rem * (ce_remi_pos - self._remi_eff)
                self._fent_eff += a_fnt * (ce_fent_pos - self._fent_eff)
                self._fent_shift += a_fsh * (fent_shift_target - self._fent_shift)
                self._apneic_unconscious += alpha_wake * (unconscious - self._apneic_unconscious)
                self._nociceptive_drive += alpha_noc * (noc_target - self._nociceptive_drive)
                if noc_target == 0.0 and self._nociceptive_drive < 1e-4:
                    self._nociceptive_drive = 0.0
                self._ventilatory_drive = opioid_reference * self._opioid_drive_fraction
            noc_drive = self._nociceptive_drive
            eff_opioid = self._remi_eff + self.FENTANYL_RESP_POTENCY * self._fent_eff
            fent_shift = self._fent_shift
            sevo_rate = self._sevo_rate_factor(mac_sevo, mac_n2o, eff_opioid)
            self._resting_age_s += sub_dt
            if self._resting_pco2 is None or self._resting_age_s >= self.RESTING_PCO2_INTERVAL_S:
                # The RR curve includes the infusion's CO2 rise. Extra rate feedback
                # starts above the resting PCO2 predicted for the long opioid alone.
                self._rate_pco2_reference = self.paco2_setpoint
                curr_awake_metabolism = max(0.25, TEMP_METABOLIC_COEFFICIENT ** (37.0 - self._temp_c))
                common_state = (
                    round(self._metabolic_compensation, 4), round(self._central_drive_fraction, 4),
                    self.vco2, self.rr_0, self.vt_0, self.vd_deadspace,
                    self.paco2_setpoint, self.hcvr_slope_baseline, round(curr_awake_metabolism, 4),
                    round(self._temp_c, 2),
                )
                if long_opioid_keep < 1.0:
                    rate_key = (
                        *common_state, round(baseline_gain, 4),
                        round(long_opioid_keep, 4), round(long_opioid_rate, 4),
                    )
                    if self._rate_pco2_cache is not None and self._rate_pco2_cache[0] == rate_key:
                        self._rate_pco2_reference = self._rate_pco2_cache[1]
                    else:
                        self._rate_pco2_reference = self._solve_resting_pco2(
                            1.0, 1.0, 0.0, baseline_gain,
                            long_opioid_shift, curr_awake_metabolism, long_opioid_keep, long_opioid_rate,
                        )
                        self._rate_pco2_cache = (rate_key, self._rate_pco2_reference)
                met_for_resting = min(curr_awake_metabolism, metabolic_factor)
                sevo_rate_eq = self._sevo_rate_factor(mac_sevo, mac_n2o, raw_opioid)
                co2_shift_eq = ket_co2_shift + dex_co2_shift
                resting_key = (
                    *common_state, round(self._rate_pco2_reference, 3),
                    round(prop_keep, 4), round(sevo_keep, 4), round(unconscious, 4),
                    round(gain, 4), round(opioid_shift_eq, 4), round(met_for_resting, 4),
                    round(long_opioid_keep, 4), round(long_opioid_rate, 4), round(sevo_rate_eq, 4),
                    round(raw_opioid, 4), round(remi_c50_ratio, 4),
                    round(dex_hcvr_keep, 4), round(dex_rate, 4), round(co2_shift_eq, 4),
                )
                if self._resting_pco2_cache is not None and self._resting_pco2_cache[0] == resting_key:
                    self._resting_pco2 = self._resting_pco2_cache[1]
                else:
                    self._resting_pco2 = self._solve_resting_pco2(
                        prop_keep, sevo_keep, unconscious, gain,
                        opioid_shift_eq, met_for_resting,
                        long_opioid_keep, long_opioid_rate, sevo_rate=sevo_rate_eq,
                        eff_opioid=raw_opioid, raw_opioid=raw_opioid, remi_c50_ratio=remi_c50_ratio,
                        dex_hcvr_keep=dex_hcvr_keep, dex_rate=dex_rate, co2_shift=co2_shift_eq,
                    )
                    self._resting_pco2_cache = (resting_key, self._resting_pco2)
                self._resting_age_s = 0.0
            pao2_for_hvr = (
                extracorporeal.state.upper_body_pao2
                if use_ecmo_upper
                else (self.upper_arterial_gases[1] if use_regional_upper else None)
            )
            hypoxic_drive = opioid_reference * self._step_hypoxic_control(
                sub_dt, ce_prop, mac_sevo, mac_n2o,
                ce_remi=raw_opioid, long_opioid_keep=long_opioid_hvr,
                pao2_override=pao2_for_hvr, ce_dex=dex_pos,
            )
            # Preserve higher neural recruitment during shallow/moderate partial
            # block (>50% central strength) so weakened muscles load realistic TTdi
            # and trigger PSV, while deep paralysis (<=12.5%) silences transmission.
            nmba_exp = 1.0 - 0.30 * clamp01((nmba_factor - 0.50) / 0.35)
            nmba_transmission = (nmba_factor ** nmba_exp) * clamp01((nmba_factor - 0.125) / 0.035)
            neural_rr, neural_vt, drive_central = self._unassisted(
                eff_sensed_paco2, prop_keep, sevo_keep, nmba_transmission,
                unconscious, opioid_reference,
                controller=self._ventilatory_drive - fent_shift,
                resting_pco2=self._resting_pco2,
                hypoxic_drive=hypoxic_drive,
                opioid_controller_fraction=long_opioid_keep, opioid_rate_fraction=long_opioid_rate,
                sevo_rate=sevo_rate,
                eff_opioid=eff_opioid, raw_opioid=raw_opioid, remi_c50_ratio=remi_c50_ratio,
                apneic_unconscious=self._apneic_unconscious,
                nociceptive_drive=noc_drive,
                apply_apnea_cutoff=False,
                dex_hcvr_keep=dex_hcvr_keep,
                dex_rate=dex_rate,
            )
            effort_rr = neural_rr
            effort_vt = (
                neural_vt * (nmba_factor / max(1e-6, nmba_transmission)) * fatigue_keep
                if nmba_transmission > 0.0
                else 0.0
            )
            if neural_rr < RR_APNEA_THRESHOLD or neural_vt < VT_MIN:
                neural_rr = neural_vt = 0.0
            if effort_rr < RR_APNEA_THRESHOLD or effort_vt < VT_MIN:
                effort_rr = effort_vt = 0.0
            state.effort_rr, state.effort_vt = effort_rr, effort_vt
            state.neural_rr, state.neural_vt = neural_rr, neural_vt
            current_rr = effort_rr
            # Immediate inspiratory duty-cycle prolongation (Ti/Ttot) and partial
            # reflex load compensation defend tidal volume under mild-to-moderate
            # upper-airway obstruction, while severe collapse still abolishes
            # alveolar ventilation (Hoshino 2009 Table 1; Im Hof 1986).
            patency_vt_keep = 1.0 - (1.0 - airway_patency) ** 1.65
            current_vt = effort_vt * patency_vt_keep * resistive_keep
            if current_vt < VT_MIN:
                current_rr = current_vt = 0.0

            state.apnea = current_rr <= 0.0

            vt_eff_spont = max(0.0, current_vt / 1000.0 - vd) * ventilation_efficiency
            # Assisted breaths augment or replace spontaneous ones, so each breath
            # gets the larger of the two volumes at the higher of the two rates.
            ref_rr_spont = max(0.0, current_rr)
            effective_rate = max(ref_rr_mech, ref_rr_spont)

            if measured_breaths:
                # Measured ventilation already includes the patient's breaths, so a
                # separate neural rate would count extra gas.
                total_va_l_min = (
                    max(0.0, mech_va_l_min) * mech_bronch_eff
                    if mech_va_l_min is not None
                    else ref_rr_mech * alveolar_vt_mech
                )
            else:
                mech_va_avail = (
                    max(0.0, mech_va_l_min) * mech_bronch_eff
                    if mech_va_l_min is not None
                    else effective_rate * alveolar_vt_mech
                )
                total_va_l_min = (
                    max(mech_va_avail, effective_rate * vt_eff_spont)
                    if mech_rr > 0
                    else effective_rate * vt_eff_spont
                )
            if airway_patency <= 0.0:
                total_va_l_min = 0.0
            # Acute COPD bronchospasm, pulmonary embolism, and hyperoxic HPV release
            # during bronchospasm (Ballester 1989; Rodríguez-Roisin 1989) add alveolar dead space.
            copd_alv_ds = clamp01(
                self.copd_alveolar_deadspace + 0.22 * self.patient.copd_severity * (1.0 - bronch_eff)
            )
            # Positive-pressure ventilation alveolar dead space persists across low-flow states
            # rather than tapering off; falling pulmonary perfusion expands West Zone 1
            # under IPPV (Askrog 1966; canine hemorrhagic shock MIGET: Robinson 1983).
            ppv_alv_ds = clamp(ppv_alveolar_deadspace, 0.0, 0.50)
            emb_alv_ds = clamp(embolic_alveolar_deadspace, 0.0, 0.85)
            hyperoxia_vq = clamp01((state.p_alveolar_o2 - 140.0) / 480.0) if vq_mismatch > 0.0 else 0.0
            bronch_hyperoxic_ds = 0.065 * vq_mismatch * hyperoxia_vq
            chronic_alv_ds = 1.0 - (1.0 - copd_alv_ds) * (1.0 - ppv_alv_ds)
            total_alv_ds = (
                1.0 - (1.0 - chronic_alv_ds) * (1.0 - emb_alv_ds) * (1.0 - bronch_hyperoxic_ds)
            )
            state.va = total_va_l_min * (1.0 - total_alv_ds)

            low_flow_ppv_deficit = clamp01((0.70 - perfusion_ratio) / 0.50)
            ppv_zone1_weight = clamp01(ppv_alv_ds / 0.08)
            zone1_frac = clamp01(
                0.015 * max(0.0, airway_pressure - 12.0) * (1.0 + 1.5 * clamp01(1.0 - perfusion_ratio))
                + (0.14 + 0.008 * max(0.0, airway_pressure)) * low_flow_ppv_deficit * ppv_zone1_weight
            )
            self.alveolar_deadspace_fraction = clamp(1.0 - (1.0 - total_alv_ds) * (1.0 - zone1_frac), 0.0, 0.95)
            applied_bronch_eff = mech_bronch_eff if (measured_breaths or mech_rr > 0) else bronch_eff
            vq_va_residual = min(1.0, (1.0 - 0.6 * vq_mismatch) / max(0.1, applied_bronch_eff))
            self._last_va_ratio = vq_va_residual * (1.0 - zone1_frac)
            effective_va = state.va * self._last_va_ratio
            # EtCO2 samples diluted alveolar CO2. The PaCO2-EtCO2 gap widens
            # with dead space, V/Q mismatch, obstruction, and low cardiac output
            # (Russell 1990; Luján 2008; Kim 2019).
            if measured_breaths:
                vt_for_gradient_l = mech_vt_l
            elif mech_rr > 0:
                vt_for_gradient_l = max(mech_vt_l, current_vt / 1000.0)
            else:
                vt_for_gradient_l = current_vt / 1000.0
            vt_l = max(0.05, vt_for_gradient_l)
            anatomic_vd_vt = min(0.95, vd / vt_l)
            vd_vt = min(0.95, anatomic_vd_vt + (1.0 - anatomic_vd_vt) * chronic_alv_ds)
            # Baseline 4 mmHg gradient already covers healthy young adult PPV dead space (~0.10);
            # age-related PPV dead-space widening (Fletcher and Jonson 1984) and COPD add above that baseline.
            vd_vt_ref = 0.30 + 0.70 * min(0.10, ppv_alv_ds)
            vd_vt_excess = max(0.0, vd_vt - vd_vt_ref + perfusion_excess)
            # Term pregnancy narrows the baseline (a-ET)PCO2 gradient as higher CO
            # and steeper Phase III bring PETCO2 close to PaCO2 (Bhavani-Shankar 1992).
            preg_late = clamp01((self.patient.gestational_age_weeks - 13.0) / 24.0)
            base_grad = 4.0 - 2.5 * preg_late
            etco2_gradient = min(
                20.0, base_grad + 15.0 * vd_vt_excess + 8.0 * vq_mismatch + 6.0 * (1.0 - ventilation_efficiency)
            )
            # Mitochondrial respiration continues down to a PO2 near 1 mmHg.
            lung_supply = clamp01(state.p_alveolar_o2)
            lung_production = lung_demand * lung_supply
            delivery = max(0.0, cardiac_output) * transport.oxygen[1]
            # Ferric MetHb locks remaining ferrous hemes in the high-affinity R-state,
            # impairing capillary O2 unloading. By contrast, low-2,3-DPG P50 left-shift
            # lowers PvO2 without changing critical DO2 or O2ER (canine Schumacker 1987; Valeri and Collins 1971),
            # so CRITICAL_EXTRACTION is not reduced by dpg_fraction.
            eff_crit_ext = (
                self.CRITICAL_EXTRACTION * (1.0 - 0.55 * methb)
                if methb > 0.0
                else self.CRITICAL_EXTRACTION
            )
            supply = min(1.0, eff_crit_ext * delivery / demand)
            if self._va_regional_pools is not None:
                # Under peripheral VA-ECMO differential hypoxemia (and transiently while the
                # aortic gradient washes out after support stops or switches), upper-body
                # hypoxia (~28% of systemic VO2; Stevens 2017) limits upper-body capillary
                # extraction and produces anaerobic lactate despite hyperoxic lower-body blood.
                upper_pool, lower_pool, _ = self._va_regional_pools
                upper_cap = _O2_PER_HB * upper_pool[3]
                upper_sao2 = clamp01(upper_pool[0] / upper_cap) * 100.0 if upper_cap > 1e-6 else 0.0
                upper_ext = eff_crit_ext * clamp01((upper_sao2 - 20.0) / 55.0)
                upper_supply = min(1.0, upper_ext * max(0.0, cardiac_output) * upper_pool[0] / demand)
                lower_supply = min(1.0, eff_crit_ext * max(0.0, cardiac_output) * lower_pool[0] / demand)
                supply = min(supply, 0.28 * upper_supply + 0.72 * lower_supply)
            self.oxygen_supply_fraction = supply
            self.oxygen_deficit_l += (demand * (1.0 - supply)
                                      + lung_demand / self.rq * (1.0 - lung_supply)) * sub_dt / 60.0
            metabolic_production = systemic_production * supply
            exog_co2_gate = (
                clamp01(cardiac_output / max(0.5, 0.3 * self.baseline_co_l_min))
                if cardiac_output > 1e-6
                else 0.0
            )
            production = metabolic_production + max(0.0, exogenous_co2_ml_min) / 1000.0 * exog_co2_gate
            consumption = metabolic_production / self.rq
            pulm_co_arg = None if pulmonary_flow is None else pulm_co
            vv_pulm_co2 = 0.0
            vv_pulm_o2 = 0.0
            art_co2_delta = 0.0
            art_o2_delta = 0.0
            low_vq_venous_o2: float | None = None
            ecmo_res = None
            if ecmo_active and sub_dt > 0.0:
                ecmo_st = extracorporeal.state
                ecmo_no_flow = ecmo_flow_ref <= 1e-6
                if ecmo_no_flow:
                    ecmo_st.recirculation_fraction = 0.0
                    ecmo_st.effective_blood_flow_l_min = 0.0
                    ecmo_st.o2_transfer_ml_min = 0.0
                    ecmo_st.co2_removal_ml_min = 0.0
                    if extracorporeal.is_cpb and self._parked_circuit_vol_l > 1e-6:
                        if extracorporeal._last_pass is not None:
                            extracorporeal.clear_last_pass()
                            fluids_obj = self.fluids
                            alb_p = (
                                fluids_obj._parked_alb_g / fluids_obj._parked_plasma_l
                                if fluids_obj is not None and fluids_obj._parked_plasma_l > 1e-9
                                else (fluids_obj.plasma_albumin_g_l if fluids_obj is not None else 42.0)
                            )
                            parked_bg = self.parked_circuit_blood_gases(
                                albumin_g_l=alb_p,
                                phosphate_mmol_l=fluids_obj.arterial_phosphate if fluids_obj is not None else 1.15,
                                dpg_fraction=float(fluids_obj._parked_dpg) if fluids_obj is not None else 1.0,
                            )
                            if parked_bg is not None:
                                ecmo_st.pre_oxy_po2 = parked_bg[2]
                                ecmo_st.pre_oxy_so2 = parked_bg[3]
                                ecmo_st.post_oxy_po2 = parked_bg[2]
                                ecmo_st.post_oxy_so2 = parked_bg[3]
                    else:
                        ecmo_st.pre_oxy_po2 = float(self._blood_po2[2])
                        ecmo_st.pre_oxy_so2 = float(self._blood_saturations[2] * (1.0 - methb) * 100.0)
                        ecmo_st.post_oxy_po2 = ecmo_st.pre_oxy_po2
                        ecmo_st.post_oxy_so2 = ecmo_st.pre_oxy_so2
                        extracorporeal.clear_last_pass()
                else:
                    ecmo_res = extracorporeal.step_gas_exchange(
                        pulm_co,
                        transport.co2[2],
                        transport.oxygen[2],
                        transport.base[2],
                        transport.hb[2],
                        temp_c,
                        self._chemistry_for_pool(2),
                        pco2_v_guess=self._blood_pressures[2],
                        ph_v_guess=self._blood_ph[2],
                        po2_v_guess=self._blood_po2[2],
                        dpg_fraction=self.fluids.rbc_23dpg_fraction if self.fluids is not None else 1.0,
                        methb_fraction=methb,
                        blood_flow_override_l_min=extracorporeal_flow_l_min,
                    )
                    if ecmo_res is not None and ecmo_flow_ref < 0.05:
                        # Blend outlet telemetry and cached pass smoothly across ultra-low flow to avoid a cliff at 1e-6 L/min.
                        q_blend = clamp01(ecmo_flow_ref / 0.05)
                        ecmo_st.post_oxy_po2 = ecmo_st.pre_oxy_po2 + q_blend * (ecmo_res.post_po2 - ecmo_st.pre_oxy_po2)
                        ecmo_st.post_oxy_so2 = ecmo_st.pre_oxy_so2 + q_blend * (ecmo_res.post_so2 - ecmo_st.pre_oxy_so2)
                        extracorporeal.blend_last_pass_for_low_flow(
                            q_blend,
                            ecmo_res.pre_pco2_37,
                            ecmo_res.pre_ph_37,
                            ecmo_st.pre_oxy_po2,
                            ecmo_st.pre_oxy_so2,
                        )
                if ecmo_res is not None and sub_dt > 0.0:
                    ecmo_o2_step = ecmo_res.o2_transfer_l_min * sub_dt / 60.0
                    ecmo_co2_step = -ecmo_res.co2_removal_l_min * sub_dt / 60.0 / _CO2_L_PER_MMOL
                    if extracorporeal.is_vv:
                        vv_pulm_o2 = (1.0 - self.shunt_fraction) * ecmo_o2_step
                        vv_pulm_co2 = (1.0 - self.shunt_fraction) * ecmo_co2_step
                        art_o2_delta = self.shunt_fraction * ecmo_o2_step
                        art_co2_delta = self.shunt_fraction * ecmo_co2_step
                        if pulm_co > 1e-6:
                            low_vq_venous_o2 = max(
                                0.0, transport.oxygen[2] + ecmo_res.o2_transfer_l_min / pulm_co,
                            )
                    else:
                        art_o2_delta = ecmo_o2_step
                        art_co2_delta = ecmo_co2_step
            if sub_dt <= 0.0:
                if (
                    temp_changed
                    or standalone_hb_changed
                    or abs(hb0_o2 - prev_pulm_hb) > 1e-12
                    or abs(hb_art_o2 - prev_art_hb_o2) > 1e-12
                    or abs(hb_o2 - prev_oxy_hb) > 1e-12
                    or abs(art_methb - prev_art_methb) > 1e-12
                    or abs(methb - prev_methb) > 1e-12
                ):
                    self._resolve_blood_pool(0, self._pulm_hb)
                    self._resolve_blood_pool(1, self._arterial_hb_o2)
                    self._resolve_blood_pool(2, self._oxygen_hb)
                    self._publish_blood_gases()
                state.drive_central, state.muscle_factor = drive_central, muscle_factor
                state.rr, state.vt, state.mv = current_rr, current_vt, current_rr * current_vt / 1000.0
                alveolar_co2_in_vivo = self._blood_pressures[0] * pco2_scale
                state.p_alveolar_co2 = alveolar_co2_in_vivo
                base_alv_ds = clamp(
                    etco2_gradient / max(self.paco2_setpoint, alveolar_co2_in_vivo), 0.0, 0.70,
                )
                eff_alv_keep = (1.0 - base_alv_ds) * (1.0 - emb_alv_ds) * (1.0 - zone1_frac)
                pulm_flow_frac = pulm_co / max(0.5, self.baseline_co_l_min) if self.baseline_co_l_min > 0.0 else 1.0
                zero_flow_co2_frac = clamp01((0.35 - pulm_flow_frac) / 0.35) ** 2
                state.etco2 = max(0.0, alveolar_co2_in_vivo * eff_alv_keep * (1.0 - 0.85 * zero_flow_co2_frac))
                dilution = clamp01(1.0 - eff_alv_keep)
                state.eto2 = 100.0 * (
                    state.p_alveolar_o2 + dilution * (fio2 * self._atm_dry - state.p_alveolar_o2)
                ) / self._atm_dry
                continue
            carbon_plan, oxygen_plan, pulmonary = transport.prepare(
                sub_dt, cardiac_output, self.shunt_fraction, production, consumption, self.chemistry,
                self._blood_saturations[2],
                pulmonary_co=pulm_co_arg,
                art_co2_delta=art_co2_delta,
                art_o2_delta=art_o2_delta,
            )
            if pulm_co > 0.0 and cardiac_output > 0.0:
                self._pulm_hb = transport.hb[0] * (1.0 - self._pulm_methb_fraction)
            if cardiac_output > 0.0:
                self._arterial_hb = transport.hb[1]
                self._arterial_hb_o2 = transport.hb[1] * (1.0 - art_methb)
            self._oxygen_hb = transport.hb[2] * (1.0 - methb)
            hb_o2 = self._oxygen_hb
            gas_capacity = self.gas_volume_l * self._gas_capacity_per_l
            gas_stpd_l = self.gas_volume_l * self._btps_to_stpd
            old_co2_in_vivo = self._blood_pressures[0] * step_old_pco2_scale
            lung_co2 = gas_capacity * old_co2_in_vivo
            lung_o2 = gas_capacity * state.p_alveolar_o2
            lung_n2 = gas_stpd_l * self.alveolar_fn2
            terms = (
                exchange
                if count == 1 and exchange is not None
                else self.passive_exchange_terms(
                    sub_lung_vol, airway_patency, n2o_uptake_l_min, sub_dt, apneic_flow_limit_l_min,
                )
            )
            exhaled_vc = terms.exhaled_vc_btps_l
            self._apneic_gas_deficit_l = terms.deficit_before_refill_l
            if exhaled_vc != 0.0:
                gas_o2 = fio2 * self._atm_dry if exhaled_vc > 0.0 else state.p_alveolar_o2
                gas_n2 = target_fn2 if exhaled_vc > 0.0 else self.alveolar_fn2
                delta_o2 = exhaled_vc * self._gas_capacity_per_l * gas_o2
                lung_o2 += delta_o2
                lung_n2 += exhaled_vc * self._btps_to_stpd * gas_n2
                transport.oxygen_from_air_l += delta_o2
                if exhaled_vc < 0.0:
                    lost_co2 = -exhaled_vc * self._gas_capacity_per_l * old_co2_in_vivo
                    lung_co2 -= lost_co2
                    transport.exhaled_l += lost_co2
            if terms.volume_change_l != 0.0:
                self.frc += terms.volume_change_l
            old_o2 = state.p_alveolar_o2
            prev_fn2 = self.alveolar_fn2
            vol_before_absorb = self._gas_volume_at(self.frc, terms.deficit_before_refill_l)
            apneic_inflow = terms.apneic_inflow_stpd_l_min
            refill_l_min = terms.refill_stpd_l_min
            n2o_inflow = terms.agent_inflow_stpd_l_min
            washout_l = terms.washout_stpd_l
            refill_stpd_l = refill_l_min * sub_dt / 60.0
            # Refill re-expands the lung before exchange, so inflowing gas mixes into the restored volume.
            self._apneic_gas_deficit_l = terms.deficit_after_refill_l
            gas_capacity = self.gas_volume_l * self._gas_capacity_per_l
            gas_stpd_l = self.gas_volume_l * self._btps_to_stpd
            gas_pressure = (lung_o2 + lung_co2) / gas_capacity
            avail_lung_o2 = max(
                0.0,
                lung_o2 + transport.volumes[0] * transport.oxygen[0]
                + pulmonary * (transport.oxygen[2] - transport.oxygen[0])
                + vv_pulm_o2,
            )
            want_lung_o2 = lung_production / self.rq * sub_dt / 60.0
            lung_tissue_o2 = min(want_lung_o2, 0.9 * avail_lung_o2)
            if lung_tissue_o2 < want_lung_o2:
                self.oxygen_deficit_l += want_lung_o2 - lung_tissue_o2
            lung_tissue_co2 = lung_tissue_o2 * self.rq
            actual_lung_prod_rate = lung_tissue_co2 * 60.0 / sub_dt if sub_dt > 0.0 else lung_production
            transport.produced_l += lung_tissue_co2
            transport.consumed_o2_l += lung_tissue_o2
            carbon = (lung_co2 + lung_tissue_co2 + transport.volumes[0] * _CO2_L_PER_MMOL * transport.co2[0]
                      + pulmonary * _CO2_L_PER_MMOL * (transport.co2[2] - transport.co2[0])
                      + vv_pulm_co2 * _CO2_L_PER_MMOL)
            oxygen = (lung_o2 - lung_tissue_o2 + transport.volumes[0] * transport.oxygen[0]
                      + pulmonary * (transport.oxygen[2] - transport.oxygen[0])
                      + vv_pulm_o2)
            inflow = apneic_inflow + refill_l_min + n2o_inflow
            if washout_l <= 0.0:
                n2o_washout_o2_l = 0.0
                n2o_co2_loss_l = 0.0
            else:
                n2o_washout_o2_l = min(
                    max(0.0, 0.85 * lung_o2),
                    washout_l * clamp01(old_o2 / self._atm_dry),
                )
                n2o_co2_loss_l = min(
                    max(0.0, 0.85 * lung_co2),
                    washout_l * clamp01(old_co2_in_vivo / self._atm_dry),
                )
            lung_n2, self.alveolar_fn2, n2o_washout_n2_l = self._step_nitrogen_store(
                lung_n2,
                self.alveolar_fn2,
                target_fn2,
                effective_va,
                inflow,
                washout_l,
                gas_stpd_l,
                sub_dt,
            )
            inflow_o2_l = inflow * fio2 * sub_dt / 60.0 - n2o_washout_o2_l
            ventilation = effective_va * self._gas_capacity_per_l * sub_dt / 60.0
            inspired_o2_l = ventilation * fio2 * self._atm_dry + inflow_o2_l
            explicit_washout_o2 = min(ventilation * old_o2 / 2.0, max(0.0, oxygen + inspired_o2_l))
            pulm_half_arg = (
                None
                if pulmonary_flow is None
                else min(max(0.0, cardiac_output), pulm_co) * sub_dt / 120.0
            )
            pulm_hb_o2 = self._pulm_hb
            capillary_co2, capillary_o2 = self._equilibrate_lung(
                carbon - ventilation * old_co2_in_vivo / 2.0 - n2o_co2_loss_l,
                max(0.0, oxygen + inspired_o2_l - explicit_washout_o2),
                pulm_hb_o2, gas_capacity + ventilation / 2.0, self.aa_grad_base,
                carbon_plan, oxygen_plan, max(0.0, cardiac_output) * sub_dt / 120.0,
                co2_gas_capacity=(gas_capacity + ventilation / 2.0) * pco2_scale,
                pulmonary_flow=pulm_half_arg,
                art_o2_delta=art_o2_delta,
                low_vq_venous_o2=low_vq_venous_o2,
            )
            new_co2_in_vivo = state.p_alveolar_co2 * pco2_scale
            transport.exhaled_l += ventilation * (old_co2_in_vivo + new_co2_in_vivo) / 2.0 + n2o_co2_loss_l
            transport.oxygen_from_air_l += (
                inspired_o2_l - explicit_washout_o2 - ventilation * state.p_alveolar_o2 / 2.0
            )
            uptake_o2, delivered_co2 = transport.finish(
                capillary_co2, capillary_o2, carbon_plan, oxygen_plan, sub_dt, cardiac_output,
                self.shunt_fraction, production,
                pulmonary_co=pulm_co_arg,
                vv_pulm_co2_delta=vv_pulm_co2,
                vv_pulm_o2_delta=vv_pulm_o2,
                art_co2_delta=art_co2_delta,
                art_o2_delta=art_o2_delta,
            )
            if cardiac_output > 0.0:
                self._resolve_blood_pool(1, self._arterial_hb_o2)
            else:
                # Arterial blood stays isolated during zero-flow arrest; only update
                # its in-vivo O2 dissociation if temperature shifted anaerobically.
                art_dpg = self.fluids.arterial_rbc_23dpg_fraction if self.fluids is not None else 1.0
                art_p50 = self._acid_base_p50(
                    self._blood_ph[1], self._blood_pressures[1],
                    methb_fraction=self._arterial_methb_fraction,
                    dpg_fraction=art_dpg,
                )
                if abs(art_p50 - self._blood_p50[1]) > 1e-12 or new_solubility != old_o2_solubility:
                    art_po2, art_sat = _blood_po2_and_sat_from_content(
                        transport.oxygen[1], self._arterial_hb_o2, art_p50, self._blood_po2[1],
                        solubility=self._o2_solubility_now,
                    )
                    self._blood_p50[1] = art_p50
                    self._blood_p50_env[1] = (self._temp_c, art_dpg, self._arterial_methb_fraction)
                    self._blood_po2[1] = art_po2
                    self._blood_saturations[1] = art_sat
            # Venous blood renewed by cardiac output this step exchanges with extracellular fluid.
            self._exchange_extracellular(hb_o2, ext_exchange_vol)
            self._resolve_blood_pool(2, hb_o2)
            self._publish_blood_gases()
            if ecmo_active and sub_dt > 0.0:
                self._update_extracorporeal_regional_gases(
                    extracorporeal, ecmo_res, pulm_co, temp_c,
                    dt_s=sub_dt, resolve=(substep_idx == count - 1),
                )
            elif self._va_regional_pools is not None and sub_dt > 0.0:
                self._step_residual_regional_gases(
                    pulm_co, temp_c, dt_s=sub_dt, resolve=(substep_idx == count - 1),
                )
            if sub_dt > 0.0:
                # Preserve signed pulmonary gas flux so VV-ECMO reverse O2 efflux drives
                # outward washout rather than phantom inward apneic suction.
                self._pulmonary_o2_uptake = uptake_o2 * 60.0 / sub_dt + actual_lung_prod_rate / self.rq
                self._pulmonary_co2_delivery = delivered_co2 * 60.0 / sub_dt + actual_lung_prod_rate
            state.drive_central, state.muscle_factor = drive_central, muscle_factor
            state.rr, state.vt, state.mv = current_rr, current_vt, current_rr * current_vt / 1000.0
            deficit_delta: float | None = None
            if sub_dt > 0.0:
                loss = gas_pressure - state.p_alveolar_o2 - new_co2_in_vivo
                vent_o2_net_in = (
                    ventilation * fio2 * self._atm_dry
                    - explicit_washout_o2
                    - ventilation * state.p_alveolar_o2 / 2.0
                )
                vent_co2_out = ventilation * (old_co2_in_vivo + new_co2_in_vivo) / 2.0
                agent_fraction = clamp01(1.0 - (old_o2 + old_co2_in_vivo) / self._atm_dry - prev_fn2)
                washout_agent_l = washout_l * agent_fraction
                raw_deficit_delta = (
                    refill_stpd_l
                    + gas_capacity * loss
                    + vent_o2_net_in
                    - vent_co2_out
                    + n2o_stpd_l_min * sub_dt / 60.0
                    + n2o_washout_n2_l
                    + washout_agent_l
                    - inflow * (1.0 - fio2) * sub_dt / 60.0
                )
                # Bulk ventilation covers transient net-absorption lag up to any active
                # circuit supply headroom; unmet absorption shrinks alveolar gas volume
                # continuously without a VA threshold jump.
                if raw_deficit_delta > 0.0 and effective_va > 0.0:
                    cover_rate = effective_va * self._btps_to_stpd
                    if terms.remaining_flow_limit is not None:
                        cover_rate = min(cover_rate, max(0.0, terms.remaining_flow_limit - inflow))
                    raw_deficit_delta = max(0.0, raw_deficit_delta - cover_rate * sub_dt / 60.0)
                if raw_deficit_delta != 0.0 or self._apneic_gas_deficit_l > 0.0:
                    deficit_delta = raw_deficit_delta
            if deficit_delta is not None:
                # Absorbed gas not replaced from the airway shrinks the lung; partial pressures rise with the same amounts.
                volume = self.gas_volume_l
                self._apneic_gas_deficit_l = max(0.0, self._apneic_gas_deficit_l + deficit_delta)
                mech_shrink_btps = max(0.0, vol_before_absorb - self.gas_volume_l)
                if mech_shrink_btps > 0.0:
                    self._pending_mech_absorption_btps_l += mech_shrink_btps
                if self.gas_volume_l > 0.0 and self.gas_volume_l != volume:
                    scale = volume / self.gas_volume_l
                    state.p_alveolar_o2 *= scale
                    state.p_alveolar_co2 *= scale
                    self._blood_pressures[0] = state.p_alveolar_co2
                    self._blood_p50_env[0] = None
                    self.alveolar_fn2 = clamp01(self.alveolar_fn2 * scale)
            # Publish temperature-corrected in-vivo alveolar CO2 and EtCO2 using a proportional
            # alveolar dead-space fraction so low-PACO2 CPB/ECMO preserves EtCO2 and EtO2 gradients.
            alveolar_co2_in_vivo = state.p_alveolar_co2 * pco2_scale
            state.p_alveolar_co2 = alveolar_co2_in_vivo
            base_alv_ds = clamp(
                etco2_gradient / max(self.paco2_setpoint, alveolar_co2_in_vivo), 0.0, 0.70,
            )
            eff_alv_keep = (1.0 - base_alv_ds) * (1.0 - emb_alv_ds) * (1.0 - zone1_frac)
            pulm_flow_frac = pulm_co / max(0.5, self.baseline_co_l_min) if self.baseline_co_l_min > 0.0 else 1.0
            zero_flow_co2_frac = clamp01((0.35 - pulm_flow_frac) / 0.35) ** 2
            state.etco2 = max(0.0, alveolar_co2_in_vivo * eff_alv_keep * (1.0 - 0.85 * zero_flow_co2_frac))
            dilution = clamp01(1.0 - eff_alv_keep)
            state.eto2 = 100.0 * (state.p_alveolar_o2
                                 + dilution * (fio2 * self._atm_dry - state.p_alveolar_o2)) / self._atm_dry
        return state

    @property
    def has_regional_arterial_pools(self) -> bool:
        """Whether distinct upper/lower/coronary arterial gas pools are currently tracked."""
        return self._va_regional_pools is not None and self._regional_upper is not None

    @property
    def upper_arterial_gases(self) -> tuple[float, float, float, float]:
        """Upper-body (right-radial/cerebral) arterial (SaO2 %, PaO2, PaCO2_37, pH_37)."""
        if self._regional_upper is not None:
            return self._regional_upper
        r = self.state
        return (float(r.sao2), float(r.p_arterial_o2), float(r.pa_co2_37), float(r.ph_37))

    @property
    def lower_arterial_gases(self) -> tuple[float, float, float, float]:
        """Lower-body (femoral/renal) arterial (SaO2 %, PaO2, PaCO2_37, pH_37)."""
        if self._regional_lower is not None:
            return self._regional_lower
        r = self.state
        return (float(r.sao2), float(r.p_arterial_o2), float(r.pa_co2_37), float(r.ph_37))

    @property
    def coronary_arterial_gases(self) -> tuple[float, float, float, float]:
        """Coronary arterial (SaO2 %, PaO2, PaCO2_37, pH_37)."""
        if self._regional_cor is not None:
            return self._regional_cor
        r = self.state
        return (float(r.sao2), float(r.p_arterial_o2), float(r.pa_co2_37), float(r.ph_37))

    def regional_arterial_composition(self, region: str) -> tuple[float, float, float] | None:
        """Return (hb_g_dl, methb_fraction, dpg_fraction) for 'upper', 'lower', or 'coronary' pool."""
        if self._va_regional_pools is None:
            return None
        idx = 0 if region == "upper" else (1 if region == "lower" else 2)
        pool = self._va_regional_pools[idx]
        methb = clamp(pool[4], 0.0, 0.85)
        hb_total = pool[3] / max(1e-6, 1.0 - methb)
        return (float(hb_total), float(methb), float(pool[5]))

    def _clear_va_regional_pools(self) -> None:
        self._va_regional_pools = None
        self._va_regional_sys_ref = None
        self._regional_upper = None
        self._regional_lower = None
        self._regional_cor = None

    def _regional_pools_converged(self) -> bool:
        """Return whether all residual regional arterial pools have washed out to systemic arterial blood."""
        if self._va_regional_pools is None:
            return True
        transport = self.gas_transport
        sys_o2 = transport.oxygen[1]
        sys_co2 = transport.co2[1]
        sys_base = transport.base[1]
        sys_hb_o2 = self._arterial_hb_o2
        sys_methb = self._arterial_methb_fraction
        sys_dpg = self.fluids.arterial_rbc_23dpg_fraction if self.fluids is not None else 1.0
        pbuf = self._plasma_buffers
        sys_alb = (
            self.fluids.arterial_plasma_albumin_g_l
            if self.fluids is not None
            else (pbuf.albumin_g_l if pbuf is not None else 0.0)
        )
        sys_pi = (
            self.fluids.arterial_phosphate
            if self.fluids is not None
            else (pbuf.phosphate_mmol_l if pbuf is not None else 0.0)
        )
        for pool in self._va_regional_pools:
            if (
                abs(pool[0] - sys_o2) > 5e-4
                or abs(pool[1] - sys_co2) > 0.05
                or abs(pool[2] - sys_base) > 0.05
                or abs(pool[3] - sys_hb_o2) > 0.02
                or abs(pool[4] - sys_methb) > 1e-4
                or abs(pool[5] - sys_dpg) > 1e-3
                or abs(pool[6] - sys_alb) > 0.1
                or abs(pool[7] - sys_pi) > 0.01
            ):
                return False
        return True

    def _advect_va_regional_pools(
        self,
        ecmo_res,
        q_pump_eff: float,
        pulm_co: float,
        fracs: tuple[float, float, float],
        dt_s: float,
        *,
        unified_systemic: bool = False,
    ) -> None:
        """Advect regional arterial pools toward the active aortic blood streams at rate Q_tot / V_art."""
        transport = self.gas_transport
        shunt = self.shunt_fraction
        pbuf = self._plasma_buffers
        central_alb = (
            float(self.fluids.plasma_albumin_g_l)
            if self.fluids is not None
            else (pbuf.albumin_g_l if pbuf is not None else 0.0)
        )
        central_pi = (
            float(self.fluids.concentration("phosphate"))
            if self.fluids is not None
            else (pbuf.phosphate_mmol_l if pbuf is not None else 0.0)
        )
        art_alb = (
            float(self.fluids.arterial_plasma_albumin_g_l)
            if self.fluids is not None
            else central_alb
        )
        art_pi = (
            float(self.fluids.arterial_phosphate)
            if self.fluids is not None
            else central_pi
        )
        pulm_alb = self._pulm_alb if self._pulm_alb is not None else central_alb
        pulm_pi = self._pulm_pi if self._pulm_pi is not None else central_pi

        stream_methb = self._methb_fraction
        stream_dpg = self.fluids.rbc_23dpg_fraction if self.fluids is not None else 1.0
        art_methb = self._arterial_methb_fraction
        art_dpg = self.fluids.arterial_rbc_23dpg_fraction if self.fluids is not None else 1.0

        sys_now = (
            transport.oxygen[1],
            transport.co2[1],
            transport.base[1],
            self._arterial_hb_o2,
            art_methb,
            art_dpg,
            art_alb,
            art_pi,
        )
        if self._va_regional_pools is None:
            seed = list(sys_now)
            self._va_regional_pools = (list(seed), list(seed), list(seed))
            self._va_regional_sys_ref = sys_now

        q_tot = max(0.0, q_pump_eff) + max(0.0, pulm_co)
        if unified_systemic:
            if dt_s > 0.0 and q_tot > 1e-6:
                v_art = max(0.05, transport.volumes[1])
                decay = math.exp(-q_tot * dt_s / (60.0 * v_art))
                sys_ref = self._va_regional_sys_ref if self._va_regional_sys_ref is not None else sys_now
                for pool in self._va_regional_pools:
                    pool[0] = max(0.0, sys_now[0] + (pool[0] - sys_ref[0]) * decay)
                    pool[1] = max(0.0, sys_now[1] + (pool[1] - sys_ref[1]) * decay)
                    pool[2] = sys_now[2] + (pool[2] - sys_ref[2]) * decay
                    pool[3] = max(0.0, sys_now[3] + (pool[3] - sys_ref[3]) * decay)
                    pool[4] = clamp(sys_now[4] + (pool[4] - sys_ref[4]) * decay, 0.0, 0.85)
                    pool[5] = max(0.0, sys_now[5] + (pool[5] - sys_ref[5]) * decay)
                    pool[6] = max(0.0, sys_now[6] + (pool[6] - sys_ref[6]) * decay)
                    pool[7] = max(0.0, sys_now[7] + (pool[7] - sys_ref[7]) * decay)
                self._va_regional_sys_ref = sys_now
            return

        lv_o2 = (1.0 - shunt) * transport.oxygen[0] + shunt * transport.oxygen[2]
        lv_co2 = (1.0 - shunt) * transport.co2[0] + shunt * transport.co2[2]
        lv_base = (1.0 - shunt) * transport.base[0] + shunt * transport.base[2]
        ecmo_o2 = ecmo_res.o2_out_l_l if ecmo_res is not None else lv_o2
        ecmo_co2 = ecmo_res.co2_out_mmol_l if ecmo_res is not None else lv_co2
        ecmo_base = transport.base[2] if ecmo_res is not None else lv_base
        lv_hb_o2 = (1.0 - shunt) * self._pulm_hb + shunt * self._oxygen_hb
        ecmo_hb_o2 = self._oxygen_hb
        lv_methb = (1.0 - shunt) * self._pulm_methb_fraction + shunt * stream_methb
        ecmo_methb = stream_methb
        lv_dpg = (1.0 - shunt) * self._pulm_dpg_fraction + shunt * stream_dpg
        ecmo_dpg = stream_dpg
        lv_alb = (1.0 - shunt) * pulm_alb + shunt * central_alb
        ecmo_alb = central_alb
        lv_pi = (1.0 - shunt) * pulm_pi + shunt * central_pi
        ecmo_pi = central_pi

        if dt_s > 0.0 and q_tot > 1e-6:
            v_art = max(0.05, transport.volumes[1])
            alpha = -math.expm1(-q_tot * dt_s / (60.0 * v_art))
            for pool, frac_ecmo in zip(self._va_regional_pools, fracs, strict=True):
                tgt_o2 = frac_ecmo * ecmo_o2 + (1.0 - frac_ecmo) * lv_o2
                tgt_co2 = frac_ecmo * ecmo_co2 + (1.0 - frac_ecmo) * lv_co2
                tgt_base = frac_ecmo * ecmo_base + (1.0 - frac_ecmo) * lv_base
                tgt_hb_o2 = frac_ecmo * ecmo_hb_o2 + (1.0 - frac_ecmo) * lv_hb_o2
                tgt_methb = frac_ecmo * ecmo_methb + (1.0 - frac_ecmo) * lv_methb
                tgt_dpg = frac_ecmo * ecmo_dpg + (1.0 - frac_ecmo) * lv_dpg
                tgt_alb = frac_ecmo * ecmo_alb + (1.0 - frac_ecmo) * lv_alb
                tgt_pi = frac_ecmo * ecmo_pi + (1.0 - frac_ecmo) * lv_pi
                pool[0] += (tgt_o2 - pool[0]) * alpha
                pool[1] += (tgt_co2 - pool[1]) * alpha
                pool[2] += (tgt_base - pool[2]) * alpha
                pool[3] += (tgt_hb_o2 - pool[3]) * alpha
                pool[4] += (tgt_methb - pool[4]) * alpha
                pool[5] += (tgt_dpg - pool[5]) * alpha
                pool[6] += (tgt_alb - pool[6]) * alpha
                pool[7] += (tgt_pi - pool[7]) * alpha
        self._va_regional_sys_ref = sys_now

    def _resolve_va_regional_pools(self, temp_c: float) -> None:
        if self._va_regional_pools is None:
            self._regional_upper = self._regional_lower = self._regional_cor = None
            return

        def _resolve_pool(pool: list[float]) -> tuple[float, float, float, float]:
            o2_c, co2_c, base_c, mix_hb_o2, mix_methb, mix_dpg, mix_alb, mix_pi = pool
            pool_hb = mix_hb_o2 / max(1e-6, 1.0 - mix_methb)
            chem = self._chemistry_for_composition(pool_hb, mix_alb, mix_pi)
            pco2_37, ph_37, po2, sat, _, _ = _blood_resolve_contents(
                chem, co2_c, o2_c, base_c, mix_hb_o2, temp_c,
                self._blood_pressures[1], self._blood_ph[1], self._blood_po2[1],
                temp_p50=self._temperature_p50_now, pco2_scale=self._pco2_temp_scale_now,
                solubility=self._o2_solubility_now,
                dpg_fraction=mix_dpg, methb_fraction=mix_methb,
            )
            return float(sat * (1.0 - mix_methb) * 100.0), float(po2), float(pco2_37), float(ph_37)

        upper_pool, lower_pool, cor_pool = self._va_regional_pools
        self._regional_upper = _resolve_pool(upper_pool)
        self._regional_lower = _resolve_pool(lower_pool)
        self._regional_cor = _resolve_pool(cor_pool)

    def _step_residual_regional_gases(
        self,
        pulm_co: float,
        temp_c: float,
        *,
        dt_s: float = 0.0,
        resolve: bool = True,
    ) -> None:
        """Wash out residual peripheral VA-ECMO regional arterial pools via native LV ejection."""
        if self._va_regional_pools is None:
            return
        self._advect_va_regional_pools(
            None, 0.0, pulm_co, (0.0, 0.0, 0.0), dt_s, unified_systemic=True,
        )
        if dt_s > 0.0 and self._regional_pools_converged():
            self._clear_va_regional_pools()
            return
        if resolve:
            self._resolve_va_regional_pools(temp_c)

    def _update_extracorporeal_regional_gases(
        self,
        extracorporeal,
        ecmo_res,
        pulm_co: float,
        temp_c: float,
        *,
        dt_s: float = 0.0,
        resolve: bool = True,
    ) -> None:
        """Compute upper-body, coronary, and lower-body arterial gases (VA ECMO watershed)."""
        from anasim.extracorporeal.system import watershed_ecmo_fractions

        st = extracorporeal.state
        r = self.state
        is_peripheral_va = extracorporeal.is_arterial_support and st.cannulation.value != "central"
        if not is_peripheral_va:
            if self._va_regional_pools is None:
                st.upper_body_sao2 = st.lower_body_sao2 = st.coronary_sao2 = r.sao2
                st.upper_body_pao2 = st.lower_body_pao2 = st.coronary_pao2 = r.p_arterial_o2
                st.upper_body_paco2_37 = st.lower_body_paco2_37 = st.coronary_paco2_37 = r.pa_co2_37
                st.upper_body_ph_37 = st.lower_body_ph_37 = st.coronary_ph_37 = r.ph_37
                return
            # Preserve prior peripheral-VA watershed pools through mode/cannulation transitions
            # and advect them toward the unified ascending-aortic stream via actual blood flow.
            q_pump_eff = (
                st.blood_flow_l_min
                if (extracorporeal.is_arterial_support and ecmo_res is not None)
                else 0.0
            )
            self._advect_va_regional_pools(
                None, q_pump_eff, pulm_co, (0.0, 0.0, 0.0), dt_s, unified_systemic=True,
            )
            if dt_s > 0.0 and self._regional_pools_converged():
                self._clear_va_regional_pools()
                st.upper_body_sao2 = st.lower_body_sao2 = st.coronary_sao2 = r.sao2
                st.upper_body_pao2 = st.lower_body_pao2 = st.coronary_pao2 = r.p_arterial_o2
                st.upper_body_paco2_37 = st.lower_body_paco2_37 = st.coronary_paco2_37 = r.pa_co2_37
                st.upper_body_ph_37 = st.lower_body_ph_37 = st.coronary_ph_37 = r.ph_37
                return
            if not resolve:
                return
            self._resolve_va_regional_pools(temp_c)
            assert self._regional_upper is not None and self._regional_lower is not None and self._regional_cor is not None
            st.upper_body_sao2, st.upper_body_pao2, st.upper_body_paco2_37, st.upper_body_ph_37 = self._regional_upper
            st.lower_body_sao2, st.lower_body_pao2, st.lower_body_paco2_37, st.lower_body_ph_37 = self._regional_lower
            st.coronary_sao2, st.coronary_pao2, st.coronary_paco2_37, st.coronary_ph_37 = self._regional_cor
            return

        q_pump_eff = st.blood_flow_l_min if ecmo_res is not None else 0.0
        f_upper, f_coronary, f_lower = watershed_ecmo_fractions(
            q_pump_eff, pulm_co, st.cannulation,
        )
        # Advect peripheral VA-ECMO regional arterial pools through the arterial blood
        # volume at total aortic transit rate Q_tot / V_art (matching central VA-ECMO
        # arterial lag) so low pump flows cannot teleport post-oxygenator gases instantly.
        self._advect_va_regional_pools(ecmo_res, q_pump_eff, pulm_co, (f_upper, f_lower, f_coronary), dt_s)
        if not resolve:
            return
        self._resolve_va_regional_pools(temp_c)
        assert self._regional_upper is not None and self._regional_lower is not None and self._regional_cor is not None
        st.upper_body_sao2, st.upper_body_pao2, st.upper_body_paco2_37, st.upper_body_ph_37 = self._regional_upper
        st.lower_body_sao2, st.lower_body_pao2, st.lower_body_paco2_37, st.lower_body_ph_37 = self._regional_lower
        st.coronary_sao2, st.coronary_pao2, st.coronary_paco2_37, st.coronary_ph_37 = self._regional_cor

    def _step_hypoxic_control(
        self,
        dt: float,
        ce_prop: float,
        mac_sevo: float,
        mac_n2o: float = 0.0,
        *,
        ce_remi: float = 0.0,
        long_opioid_keep: float = 1.0,
        pao2_override: float | None = None,
        ce_dex: float = 0.0,
    ) -> float:
        """Hypoxic drive calibrated to Nieuwenhuijs 2000, Sarton 1996, Knill and Gelb 1978,
        Yacoub 1976, Knill and Clement 1982, Dahan and Ward 1994, Weil 1975, Bailey 1990,
        and Dahan 1998.

        Timing and the surgical propofol cutoff are simulator approximations.
        """
        if dt == 0.0:
            return self._hypoxic_drive
        pressure = self.state.p_arterial_o2 if pao2_override is None else pao2_override
        if (
            pressure >= 85.0
            and self._hypoxic_drive == 0.0
            and self._hypoxic_exposure_s == 0.0
            and self._hypoxic_decline == 0.0
        ):
            return 0.0
        # Carotid bodies sense PO2, not Hb content or temperature-dependent SaO2.
        deficit = max(0.0, 98.0 - 100.0 * self._saturation_at_p50(pressure, 26.8))
        deficit *= clamp01((85.0 - pressure) / 25.0)
        # Combined with baseline depression, halves HVR at Ce_prop 0.6 and abolishes it
        # under surgical sevoflurane or propofol (extending halothane data in Knill and Gelb 1978).
        prop_sedation_keep = 1.0 / (1.0 + max(0.0, ce_prop) / 1.1)
        prop_keep = prop_sedation_keep * clamp01((4.2 - ce_prop) / 1.7)
        sevo_keep = clamp01((0.95 - mac_sevo) / 0.45) / (1.0 + max(0.0, mac_sevo) / 0.23)
        # Nitrous oxide depresses HVR far less potently than halogenated agents at low
        # sub-anesthetic doses (Dahan and Ward 1994 at 20% N2O; Knill and Clement 1982
        # at 0.1 MAC) but depresses HVR substantially at 30-50%+ N2O (Yacoub 1976).
        n2o_pos = max(0.0, mac_n2o)
        n2o_keep = 1.0 / (1.0 + (n2o_pos / 0.42) ** 1.8) if n2o_pos > 0.0 else 1.0
        # Opioids depress HVR steeply (Weil 1975; sex-dependent for morphine in Dahan 1998;
        # midazolam-fentanyl hypoxemia/apnea in Bailey 1990).
        remi_hvr_keep = (
            1.0 / (1.0 + (max(0.0, ce_remi) / 0.65) ** 2.0)
            * clamp01((4.5 - ce_remi) / 2.0)
        )
        long_hvr_keep = clamp01(long_opioid_keep) ** 1.8
        opioid_hvr_keep = remi_hvr_keep * long_hvr_keep
        # Lodenius 2016: dexmedetomidine 0.66 ng/mL depresses isocapnic HVR by 41%
        # (matching propofol 1.26 mcg/mL at -47%).
        dex_hvr_keep = 1.0 - hill_function(ce_dex, 0.90, 1.2) if ce_dex > 0.0 else 1.0
        if pressure < 60.0:
            previous = self._hypoxic_exposure_s
            new_exposure = previous + dt
            self._hypoxic_exposure_s = min(new_exposure, self.HYPOXIC_DECLINE_DELAY_S)
            decline_dt = max(0.0, new_exposure - max(previous, self.HYPOXIC_DECLINE_DELAY_S))
            target = 0.35 + 0.55 * (1.0 - prop_sedation_keep)
            self._hypoxic_decline += (target - self._hypoxic_decline) * (
                -math.expm1(-decline_dt / self.HYPOXIC_DECLINE_TAU_S)
            )
        else:
            # Easton 1988: hyperoxia accelerates HVD recovery (~4x faster on 100% O2 vs room air);
            # smooth exposure-timer decay prevents brief PaO2 >= 60 mmHg blips from erasing HVD
            # while still clearing between 5-min normoxic intervals in pulsed hypoxia (Nieuwenhuijs 2000).
            recovery_tau = self.HYPOXIC_RECOVERY_TAU_S / (1.0 + 3.0 * clamp01((pressure - 120.0) / 180.0))
            self._hypoxic_exposure_s *= math.exp(-dt / 30.0)
            self._hypoxic_decline *= math.exp(-dt / recovery_tau)
        target = (
            self.hypoxic_gain * deficit * prop_keep * sevo_keep * n2o_keep * opioid_hvr_keep * dex_hvr_keep
            * (1.0 - self._hypoxic_decline)
        )
        self._hypoxic_drive += (target - self._hypoxic_drive) * -math.expm1(-dt / self.HYPOXIC_TAU_S)
        return self._hypoxic_drive

    @staticmethod
    def _sevo_rate_factor(mac_sevo: float, mac_n2o: float, eff_opioid: float) -> float:
        """Volatile tachypnea and opioid timing antagonism (Doi and Ikeda 1987; Ferguson and Drummond 2006)."""
        n2o_rate = 1.0 + 0.25 * clamp01(mac_n2o)
        if mac_sevo <= 0.0:
            return n2o_rate
        sevo_tach = 0.50 * hill_function(mac_sevo, 0.7, 2.0)
        if eff_opioid > 0.0:
            sevo_tach *= 1.0 - 0.70 * hill_function(eff_opioid, 0.65, 1.4)
            sevo_op_keep = 1.0 - 0.25 * hill_function(eff_opioid, 0.90, 1.3)
            sevo_op_mult = 1.0 - clamp01(mac_sevo / 0.8) * (1.0 - sevo_op_keep)
        else:
            sevo_op_mult = 1.0
        return (1.0 + sevo_tach) * clamp01((2.0 - mac_sevo) / 0.4) * sevo_op_mult * n2o_rate

    @classmethod
    def _fentanyl_shift_target(cls, ce_fent: float, remi_c50_ratio: float) -> float:
        """Saturating mu-opioid respiratory shift (Yassen 2007a, Gelberg 2012, Naguib 2005)."""
        if not math.isfinite(ce_fent) or ce_fent <= 0.0:
            return cls.FENTANYL_SHIFT_MAX if ce_fent == math.inf else 0.0
        safe_ratio = clamp_finite(remi_c50_ratio, 0.2, 1e6, 1.0)
        c50 = cls.FENTANYL_SHIFT_C50 * safe_ratio
        return cls.FENTANYL_SHIFT_MAX * hill_function(ce_fent, c50, 1.0)

    @staticmethod
    def _anesthetic_opioid_c50_factor(ce_prop: float, mac_sevo: float = 0.0) -> float:
        """Anesthetic leftward shift of opioid respiratory C50 (Olofsen 2010; Dahan 2001).

        Reduces identically to Olofsen 2010's propofol curve when mac_sevo == 0,
        and extends Dahan 2001's sub-anesthetic sevoflurane + alfentanil potentiation
        of resting hypercapnic depression across opioids while leaving hypoxic drive additive.
        """
        prop_pos = saturate_nonneg(ce_prop, 1e6)
        sevo_pos = saturate_nonneg(mac_sevo, 1e6)
        prop_red = 0.32 * prop_pos / (1.0 + prop_pos) if prop_pos > 0.0 else 0.0
        sevo_red = 0.25 * sevo_pos / (0.15 + sevo_pos) if sevo_pos > 0.0 else 0.0
        total_red = prop_red + sevo_red - (prop_red * sevo_red) / 0.32
        return 1.0 - total_red

    def initialize_drug_effects(
        self, ce_prop: float, ce_remi: float, ce_fentanyl: float = 0.0,
        unconscious: float | None = None, *, mac_sevo: float = 0.0,
    ) -> None:
        """Seed the signed ventilatory controller for a maintenance history."""
        ce_prop_pos = saturate_nonneg(ce_prop, 1e6)
        ce_remi_pos = saturate_nonneg(ce_remi, 1e6)
        ce_fent_pos = saturate_nonneg(ce_fentanyl, 1e6)
        remi_c50 = self.c50_remi * self._anesthetic_opioid_c50_factor(ce_prop_pos, mac_sevo)
        self._opioid_drive_fraction = 1.0 - 0.5 * ce_remi_pos / remi_c50
        self._remi_eff = ce_remi_pos
        self._fent_eff = ce_fent_pos
        self._fent_shift = self._fentanyl_shift_target(ce_fent_pos, remi_c50 / self.c50_remi)
        if unconscious is not None:
            self._apneic_unconscious = clamp01(unconscious)
        self._nociceptive_drive = 0.0
        self._ventilatory_drive = self._opioid_drive_fraction

    def _solve_resting_pco2(
        self, prop_keep: float, sevo_keep: float,
        unconscious: float, gain: float, opioid_shift: float, metabolic_factor: float,
        opioid_controller_fraction: float = 1.0, opioid_rate_fraction: float = 1.0,
        sevo_rate: float = 1.0,
        *,
        eff_opioid: float = 0.0,
        raw_opioid: float = 0.0,
        remi_c50_ratio: float = 1.0,
        dex_hcvr_keep: float = 1.0,
        dex_rate: float = 1.0,
        co2_shift: float = 0.0,
    ) -> float:
        """Sensed alveolar PCO2 at which unassisted breathing removes the CO2 produced.

        Sensed PCO2 includes metabolic compensation, as in _unassisted. The
        opioid controller is taken at equilibrium. Without drugs this is the set point.
        """
        produced = self.co2_constant * self.vco2 * metabolic_factor / self._pco2_temp_scale_now
        comp = self._metabolic_compensation
        inv_comp = 1.0 / comp
        setpoint = self.paco2_setpoint
        dead_space = self.vd_deadspace
        alv_keep = 1.0 - self.copd_alveolar_deadspace

        # Hoist loop-invariant terms shared across all evaluations of _unassisted().
        if eff_opioid > 0.0:
            raw_slope = self.OPIOID_SLOPE_FLOOR + (1.0 - self.OPIOID_SLOPE_FLOOR) / (
                1.0 + (eff_opioid / (self.OPIOID_SLOPE_C50 * remi_c50_ratio)) ** self.OPIOID_SLOPE_GAMMA
            )
            opioid_slope_keep = 1.0 - sevo_keep * (1.0 - raw_slope)
        else:
            opioid_slope_keep = 1.0
        co2_exponent = self.CO2_RESPONSE_EXPONENT * self.hcvr_slope_baseline / 2.2
        if sevo_keep < 1.0:
            co2_exponent *= 0.25 + 0.75 * sevo_keep
        if opioid_controller_fraction < self.OPIOID_OVERDOSE_THRESHOLD:
            co2_exponent *= 1.0 - 0.65 * (
                self.OPIOID_OVERDOSE_THRESHOLD - opioid_controller_fraction
            ) / self.OPIOID_OVERDOSE_THRESHOLD
        has_opioid = eff_opioid > 0.0 or raw_opioid > 0.0
        fast_rr_dip_gain = 0.14 * hill_function(raw_opioid, 2.2, 1.8) if has_opioid else 0.0
        prop_rate_keep = 0.6 + 0.4 * clamp01(prop_keep / 0.22)
        rate_tail_mult = opioid_rate_fraction * prop_rate_keep * sevo_rate * dex_rate
        if opioid_controller_fraction < self.OPIOID_OVERDOSE_THRESHOLD:
            rate_tail_mult *= 1.0 - 0.85 * clamp01(
                (self.OPIOID_OVERDOSE_THRESHOLD - opioid_controller_fraction) / 0.075
            )
        if comp > 1.0:
            rate_tail_mult *= math.sqrt(comp)
        rate_tail_mult *= clamp01((prop_keep * sevo_keep - 1e-4) / 0.005)
        curr_temp_vent_scale = self._hypothermic_vent_scale(self._temp_c)
        rel_hypo_scale = clamp(curr_temp_vent_scale, 0.45, 1.35)
        cold_medulla_keep = 1.0 - 0.35 * clamp01((31.0 - self._temp_c) / 6.0)
        vent_scale = rel_hypo_scale * cold_medulla_keep
        rr_base_scale = self.rr_0 * vent_scale
        va_base = self.va_baseline * vent_scale
        central_keep = math.sqrt(self._central_drive_fraction) if self._central_drive_fraction != 1.0 else 1.0
        drive_scale = prop_keep * sevo_keep * comp
        max_drive = self.MAX_ALVEOLAR_DRIVE
        rr_max = self.RR_MAX
        rate_ref_gap = self._rate_pco2_reference + self.RATE_CO2_GAP
        rate_co2_slope = (
            (0.06 + 0.04 * unconscious)
            * (0.20 + 0.80 * sevo_keep * prop_keep)
            * (0.50 + 0.50 * opioid_slope_keep)
        )
        rate_add_scale = min(1.0, 12.0 / max(1.0, self.rr_0))
        one_minus_ocf = 1.0 - opioid_controller_fraction
        inv_setpoint = 1.0 / setpoint

        def removed(sensed: float) -> float:
            reference = 1.0 + gain * (sensed - setpoint)
            raw_ctrl = reference * opioid_controller_fraction - opioid_shift
            rate_controller = raw_ctrl + reference * one_minus_ocf
            if rate_controller < 0.0:
                rate_controller = 0.0
            controller = raw_ctrl if raw_ctrl > 0.0 else 0.0
            if controller == 0.0:
                return 0.0
            base_co2_response = 1.0 if sensed <= setpoint else (sensed * inv_setpoint) ** co2_exponent
            co2_response = 1.0 + (base_co2_response - 1.0) * opioid_slope_keep * dex_hcvr_keep
            drive = controller / reference * co2_response * drive_scale
            if drive > max_drive:
                drive = max_drive
            hypercapnic_share = clamp01((sensed - setpoint - 0.5) / 4.5)
            if hypercapnic_share > 0.0 and has_opioid:
                rc = rate_controller if rate_controller < 1.0 else 1.0
                rate_exp = 1.0 - 0.65 * hypercapnic_share * (1.0 - clamp01((0.40 - rc) / 0.20))
                rate_base = (rc ** rate_exp) if rc > 0.0 else 0.0
                rate_fraction = rate_base * (1.0 - hypercapnic_share * fast_rr_dip_gain)
            else:
                rate_fraction = rate_controller if rate_controller < 1.0 else 1.0
            if rate_controller > 1.0:
                excess_a = 0.6 * max(0.0, rate_controller / reference * co2_response - 1.0)
                excess_b = rate_co2_slope * max(0.0, sensed - rate_ref_gap)
                rate_fraction += (excess_a if excess_a < excess_b else excess_b) * rate_add_scale
            rate_fraction *= rate_tail_mult
            rr = rr_base_scale * rate_fraction
            if rr > rr_max:
                rr = rr_max
            if rr <= 0.0:
                return 0.0
            vt = (dead_space + va_base * drive / rr) * 1000.0
            if central_keep != 1.0:
                rr *= central_keep
                vt *= central_keep
            if rr < RR_APNEA_THRESHOLD or vt < VT_MIN:
                return 0.0
            return rr * max(0.0, vt * 0.001 - dead_space) * alv_keep * (sensed * inv_comp + co2_shift)

        low, high = setpoint, self.RESTING_PCO2_MAX
        f_low = removed(low) - produced
        if f_low >= 0.0:
            return low
        f_high = removed(high) - produced
        if f_high < 0.0:
            return high
        # Bracketed Illinois secant with bisection fallback (bisect across the apnea jump).
        side = 0
        for _ in range(36):
            if high - low <= 1e-5:
                break
            use_secant = (f_low > -produced) and (f_high > f_low)
            if use_secant:
                cand = (low * f_high - high * f_low) / (f_high - f_low)
                margin = 0.02 * (high - low)
                middle = cand if (low + margin < cand < high - margin) else 0.5 * (low + high)
            else:
                middle = 0.5 * (low + high)
            f_mid = removed(middle) - produced
            if abs(f_mid) <= 1e-9 * max(1.0, produced):
                return middle
            if f_mid < 0.0:
                low, f_low = middle, f_mid
                if side == -1:
                    f_high *= 0.5
                side = -1
            else:
                high, f_high = middle, f_mid
                if side == 1:
                    f_low *= 0.5
                side = 1
        return 0.5 * (low + high)

    @staticmethod
    def _hypothermic_vent_scale(temp_c: float) -> float:
        """Resting ventilatory scaling below 35 °C matching hypothermic metabolism."""
        return clamp(TEMP_METABOLIC_COEFFICIENT ** max(0.0, 35.0 - temp_c), 0.45, 1.0)

    def _unassisted(
        self, pco2: float, prop_keep: float, sevo_keep: float, muscle_factor: float,
        unconscious: float, opioid_reference: float, controller: float | None = None,
        resting_pco2: float | None = None, hypoxic_drive: float = 0.0,
        opioid_controller_fraction: float = 1.0, opioid_rate_fraction: float = 1.0,
        sevo_rate: float = 1.0,
        *,
        eff_opioid: float = 0.0,
        raw_opioid: float = 0.0,
        remi_c50_ratio: float = 1.0,
        apneic_unconscious: float | None = None,
        nociceptive_drive: float = 0.0,
        apply_apnea_cutoff: bool = True,
        dex_hcvr_keep: float = 1.0,
        dex_rate: float = 1.0,
    ) -> tuple[float, float, float]:
        """Convert normalized alveolar demand to a rate and tidal volume.

        Fast opioids flatten the hypercapnic slope and act predominantly on VT
        when awake (Babenco 2000; Gelberg 2012) while slowing volatile tachypnea
        to raise VT under sevoflurane (Ferguson and Drummond 2006). Morphine and
        hydromorphone use separate Olofsen 2026 controller and rate curves.
        """
        pco2 *= self._metabolic_compensation
        controller = self._ventilatory_drive if controller is None else controller
        noc = clamp01(nociceptive_drive)
        noc_ctrl = 0.42 * noc * opioid_reference if noc > 0.0 else 0.0
        # The controller sets alveolar demand. The rate controller adds back the
        # morphine and hydromorphone share, which their own rate curve applies,
        # so it is not counted twice; remifentanil's rate effect is unchanged.
        rate_controller = max(
            0.0, controller + opioid_reference * (1.0 - opioid_controller_fraction) + hypoxic_drive + noc_ctrl,
        )
        controller = max(0.0, controller + hypoxic_drive + noc_ctrl)
        # Transfer the opioid controller as a fraction of its drug-free response
        # at the same CO2, then apply Bouillon's nonlinear alveolar response
        # flattened by fast-opioid hypercapnic slope depression (Babenco 2000).
        if eff_opioid > 0.0:
            raw_slope = self.OPIOID_SLOPE_FLOOR + (1.0 - self.OPIOID_SLOPE_FLOOR) / (
                1.0 + (eff_opioid / (self.OPIOID_SLOPE_C50 * remi_c50_ratio)) ** self.OPIOID_SLOPE_GAMMA
            )
            opioid_slope_keep = 1.0 - sevo_keep * (1.0 - raw_slope)
        else:
            opioid_slope_keep = 1.0
        co2_exponent = self.CO2_RESPONSE_EXPONENT * self.hcvr_slope_baseline / 2.2
        if sevo_keep < 1.0:
            co2_exponent *= 0.25 + 0.75 * sevo_keep
        if opioid_controller_fraction < self.OPIOID_OVERDOSE_THRESHOLD:
            co2_exponent *= 1.0 - 0.65 * (
                self.OPIOID_OVERDOSE_THRESHOLD - opioid_controller_fraction
            ) / self.OPIOID_OVERDOSE_THRESHOLD
        pco2_ratio = min(pco2 / self.paco2_setpoint, 100.0) if pco2 > self.paco2_setpoint else 1.0
        base_co2_response = 1.0 if pco2 <= self.paco2_setpoint else pco2_ratio ** co2_exponent
        co2_response = 1.0 + (base_co2_response - 1.0) * opioid_slope_keep * dex_hcvr_keep
        response_fraction = controller / opioid_reference * co2_response
        noc_drive_mult = 1.0 + 0.30 * noc if noc > 0.0 else 1.0
        drive = min(self.MAX_ALVEOLAR_DRIVE,
                    response_fraction * prop_keep * sevo_keep * self._metabolic_compensation * noc_drive_mult)
        hypercapnic_share = clamp01((pco2 - self.paco2_setpoint - 0.5) / 4.5)
        if hypercapnic_share > 0.0 and (eff_opioid > 0.0 or raw_opioid > 0.0):
            rc = min(1.0, rate_controller)
            rate_exp = 1.0 - 0.65 * hypercapnic_share * (1.0 - clamp01((0.40 - rc) / 0.20))
            rate_base = (rc ** rate_exp) if rc > 0.0 else 0.0
            fast_rr_dip = 1.0 - 0.14 * hypercapnic_share * hill_function(raw_opioid, 2.2, 1.8)
            rate_fraction = rate_base * fast_rr_dip
        else:
            rate_fraction = min(1.0, rate_controller)
        if rate_controller > 1.0:
            # Scale hypercapnic/hypoxic rate expansion to a 12 /min reference so
            # tachypneic baselines recruit tidal volume (Hey 1966) instead of
            # multiplying into dead-space panting.
            rate_add = min(
                0.6 * max(0.0, rate_controller / opioid_reference * co2_response - 1.0),
                (0.06 + 0.04 * unconscious)
                * (0.20 + 0.80 * sevo_keep * prop_keep)
                * max(0.0, pco2 - self._rate_pco2_reference - self.RATE_CO2_GAP)
                * (0.50 + 0.50 * opioid_slope_keep)
                + 0.3 * hypoxic_drive,
            )
            rate_fraction += rate_add * min(1.0, 12.0 / max(1.0, self.rr_0))
        rate_fraction *= opioid_rate_fraction * (0.6 + 0.4 * clamp01(prop_keep / 0.22)) * sevo_rate * dex_rate
        if noc > 0.0:
            rate_fraction *= 1.0 + 0.30 * noc
        if opioid_controller_fraction < self.OPIOID_OVERDOSE_THRESHOLD:
            overdose_rate_scale = 1.0 - 0.85 * clamp01(
                (self.OPIOID_OVERDOSE_THRESHOLD - opioid_controller_fraction) / 0.075
            )
            rate_fraction *= overdose_rate_scale
        if self._metabolic_compensation > 1.0:
            rate_fraction *= math.sqrt(self._metabolic_compensation)
        if controller == 0.0:
            rate_fraction = 0.0
        else:
            rate_fraction *= clamp01((prop_keep * sevo_keep - 1e-4) / 0.005)
        curr_temp_vent_scale = self._hypothermic_vent_scale(self._temp_c)
        rel_hypo_scale = clamp(curr_temp_vent_scale, 0.45, 1.35)
        cold_medulla_keep = 1.0 - 0.35 * clamp01((31.0 - self._temp_c) / 6.0)
        rr = min(self.RR_MAX, self.rr_0 * rel_hypo_scale * cold_medulla_keep * rate_fraction)
        va_base = self.va_baseline * rel_hypo_scale * cold_medulla_keep
        # Add dead space after allocating the alveolar demand to breaths.
        # Applying drug depression to total VT would subtract dead space twice.
        vt = (self.vd_deadspace + va_base * drive / rr) * 1000.0 if rr > 0.0 else 0.0
        vt *= muscle_factor
        if self._central_drive_fraction != 1.0:
            central_keep = math.sqrt(self._central_drive_fraction)
            rr *= central_keep
            vt *= central_keep
            drive *= self._central_drive_fraction

        # Unconscious breathing stops APNEIC_GAP below the resting PaCO2, which
        # drugs raise (Hickey 1971); above 50 mmHg the apneic setpoint softens
        # so bolus induction peaks match Claeys 1988 without trapping deep apnea.
        resting = self.paco2_setpoint if resting_pco2 is None else max(self.paco2_setpoint, resting_pco2)
        if resting > self.APNEIC_RESTING_KNEE:
            capped = self.APNEIC_RESTING_KNEE + self.APNEIC_RESTING_SPAN * math.tanh(
                (resting - self.APNEIC_RESTING_KNEE) / self.APNEIC_RESTING_SPAN
            )
            overdose_lift = clamp01((self.OPIOID_OVERDOSE_THRESHOLD - opioid_controller_fraction) / 0.04)
            resting = capped + (resting - capped) * overdose_lift
        below_resting = resting - pco2
        # Active carotid-body hypoxic drive and acute nociception lower the unconscious
        # apneic threshold (Eger 1972; Sarton 1997; Borgbjerg 1996).
        eff_below_resting = max(0.0, below_resting - 9.0 * hypoxic_drive - 5.0 * noc)
        wake_loss = unconscious if apneic_unconscious is None else apneic_unconscious
        if eff_below_resting > 0.0:
            kept = math.sqrt(1.0 - wake_loss * clamp01(eff_below_resting / self.APNEIC_GAP))
            rr *= kept
            if kept <= 0.0:
                vt = 0.0
            else:
                # Apply the apneic taper to alveolar tidal volume only so dead
                # space is not subtracted twice above the apneic threshold.
                vd_base = min(vt, self.vd_deadspace * 1000.0 * muscle_factor)
                vt = vd_base + (vt - vd_base) * kept
        below = self.paco2_setpoint - pco2
        if below > 0.0:
            awake_kept = 1.0 / (1.0 + self.AWAKE_HYPOCAPNIC_GAIN * self.hcvr_slope_baseline * below / va_base)
            vt *= unconscious + (1.0 - unconscious) * awake_kept
        if apply_apnea_cutoff and (rr < RR_APNEA_THRESHOLD or vt < VT_MIN):
            rr = vt = 0.0
        return rr, vt, drive

    @staticmethod
    def _temperature_pco2_scale(temp_c: float) -> float:
        """Anaerobic Rosenthal/Bradley PCO2 ratio PCO2(temp_c) / PCO2(37 °C)."""
        return _blood_temperature_pco2_scale(temp_c)

    @staticmethod
    def _temperature_p50(temp_c: float) -> float:
        """Dash 2016 Eq. 9d; pH, PCO2, and 2,3-DPG held at reference values."""
        return _blood_temperature_p50(temp_c)

    def _acid_base_p50(
        self,
        ph_37: float,
        pco2_37: float,
        *,
        at_37: bool = False,
        methb_fraction: float | None = None,
        dpg_fraction: float | None = None,
    ) -> float:
        """Dash 2016 Eqs. 9-10 at in-vivo temperature (or 37 °C for ABG warming), shifted leftward by MetHb and 2,3-DPG depletion."""
        dpg = (
            (self.fluids.rbc_23dpg_fraction if self.fluids is not None else 1.0)
            if dpg_fraction is None
            else dpg_fraction
        )
        m = self._methb_fraction if methb_fraction is None else clamp(methb_fraction, 0.0, 0.70)
        return _blood_acid_base_p50(
            ph_37,
            pco2_37,
            self._temp_c,
            temp_p50=self._temperature_p50_now,
            pco2_scale=self._pco2_temp_scale_now,
            at_37=at_37,
            dpg_fraction=dpg,
            methb_fraction=m,
        )

    @staticmethod
    def _saturation_at_p50(pao2: float, p50: float) -> float:
        """Dash 2016 Eqs. 6 and 11, including low-saturation cooperativity."""
        return _blood_saturation_at_p50(pao2, p50)

    @staticmethod
    def _saturation_gradient(pao2: float, p50: float) -> tuple[float, float]:
        """S and dS/dPO2 share the pressure-dependent Hill exponent."""
        return _blood_saturation_gradient(pao2, p50)
