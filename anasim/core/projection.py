from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from anasim.machine.ventilator import (
    MIN_DELIVERABLE_PRESSURE_CMH2O,
    MIN_DELIVERABLE_RR,
    MIN_DELIVERABLE_TV_ML,
)
from anasim.monitors.arterial import ArterialPressureSample
from anasim.monitors.ecg import st_analyzable_scale
from anasim.monitors.spo2 import pulse_ox_methemoglobin_spo2
from anasim.patient.pd import hypnotic_equivalent, opioid_equivalent
from anasim.patient.pd.anesthesia import (
    ETOMIDATE_LOSS_OF_RESPONSE,
    EXTUBATION_INTENSITY,
    KETAMINE_MAC_EQUIVALENT,
    LARYNGOSCOPY_INTENSITY,
    PROPOFOL_BIS_C50_REF_40,
    PROPOFOL_LOC_TRANSFER,
    PROPOFOL_LOSS_OF_RESPONSE,
    _nonneg_drug_value,
    hypothermia_narcosis_fraction,
    opioid_controller_fraction,
    opioid_rate_fraction,
)
from anasim.patient.pd.nmba import (
    TOF_FADE_EXPONENT,
    magnesium_muscle_strength,
    succinylcholine_phase2_tof_fraction,
    succinylcholine_twitch_fraction,
)
from anasim.physiology.airway_crisis import ESOPHAGEAL_RETURN_FRACTION
from anasim.physiology.malignant_hyperthermia import dantrolene_twitch_fraction
from anasim.physiology.methemoglobin import methylene_blue_propofol_ec50_scale
from anasim.physiology.resuscitation import (
    COMPRESSION_DUTY,
    compression_mean_pressure,
    compression_pressures,
    compression_quality_factors,
    compression_waveform_pressure,
)
from anasim.physiology.toxicity import (
    FLUMAZENIL_KB_NG_ML,
    FLUMAZENIL_REMIMAZOLAM_KB_NG_ML,
    NALOXONE_KB_NG_ML,
)

from .constants import CMH2O_TO_MMHG
from .enums import PULSELESS_RHYTHMS, RhythmType
from .state import AirwayStatus, AirwayType, SimulationState
from .utils import bounded_saturation_pool, clamp, clamp01, clamp_finite, hill_function

_COMP_MEAN_FRAC = 2.0 * COMPRESSION_DUTY / math.pi

if TYPE_CHECKING:
    from anasim.patient.volatile_pk import VolatilePK, _IntegrationResult
    from anasim.physiology.hemo_types import HemoState
    from anasim.physiology.respiration import PassiveExchangeTerms, RespState

    from .engine import SimulationEngine


@dataclass(slots=True)
class StepGasCache:
    tracheal_fio2: float
    n2o_uptake_l_min: float
    lung_volume_l: float
    tracheal_fin2: float
    sevo_uptake_l_min: float = 0.0
    apneic_limit_l_min: float | None = None
    reservoir_volume_l: float | None = None
    bellows_fraction: float | None = None
    exchange: PassiveExchangeTerms | None = None
    va: float = 0.0
    co: float = 0.0
    sevo_result: _IntegrationResult | None = None
    n2o_result: _IntegrationResult | None = None
    dt: float = 0.0
    total_inflow_l_min: float | None = None
    o2_flush_l_min: float = 0.0


@dataclass(slots=True, repr=False, eq=False)
class PhysiologyStepState:
    hemo_state: HemoState
    resp_state: RespState
    pit_estimate: float
    rr_display: float
    vt_display_ml: float
    mv_display_l_min: float
    paw_display: float
    flow_display: float
    volume_display: float
    paw_peak: float
    paw_plat: float
    paw_mean: float
    peep: float
    compliance_dyn: float
    opioid_thermo_effect: float | None = None
    cpb_mean_flow_l_min: float | None = None
    arterial_ph_37: float | None = None
    arterial_ica: float | None = None
    upper_ica: float | None = None


@dataclass(slots=True, repr=False, eq=False)
class _RespStepContext:
    """Step-invariant respiratory inputs hoisted across substeps in step_physiology."""

    hct: float
    hb: float
    mix_bv_ml: float
    circ: float
    ecmo_active: bool
    pulm_flow: float | None
    esophageal: bool
    sealed: bool
    airway: AirwayStatus
    upper_eff: float
    ce_roc_eff: float
    neuromuscular_strength: float
    nal_dr: float
    remi_resp: float
    fent_resp: float
    morph_resp: float
    hydro_resp: float
    morph_rr: float
    hydro_rr: float
    has_morph_hydro: bool
    has_dex: bool
    ce_dex: float
    central_drive_fraction: float
    ketamine_cp: float
    ketamine_ce: float
    metabolic_factor: float
    temp_c: float
    embolic_alveolar_deadspace: float
    exogenous_co2_ml_min: float
    methb_fraction: float
    arterial_methb_fraction: float
    mac_sevo: float
    mac_n2o: float
    ce_prop_resp: float
    morph_hydro_hvr: float
    morph_hydro_ctrl: float
    morph_hydro_rate: float
    resp_unconscious: float
    ga_unconscious: float
    adenosine_noc_add: float


def build_resp_step_context(
    engine: SimulationEngine,
    cardiac_output: float,
    *,
    pulmonary_flow_override: float | None = None,
) -> _RespStepContext:
    """Precompute step-invariant respiratory inputs once across multi-substep physiology ticks."""
    state = engine.state
    hemo = engine.hemo
    hct = hemo.get_hematocrit()
    hb = hemo.hb_conc
    ecmo = engine.extracorporeal
    ecmo_active = ecmo.is_active
    pulm_flow = (
        (pulmonary_flow_override if pulmonary_flow_override is not None else hemo.state.pulmonary_flow)
        if ecmo_active
        else None
    )
    mix_bv_ml = hemo.blood_volume
    circ = hemo.circulation_fraction(cardiac_output)
    esophageal = is_esophageal_intubation(engine)
    sealed = circuit_connected(engine) and not esophageal
    airway = engine.airway_status
    airway_tuning = engine.airway_tuning
    upper_eff = max(
        airway_tuning.vent_efficiency_min,
        1.0 - airway_tuning.vent_efficiency_upper_weight * (1.0 - clamp01(airway.patency)),
    )
    morphine_pk = engine._pk_morphine
    m6g_excess = morphine_pk.m6g_excess_ce
    ce_roc_eff, sux_strength, phase2_central = _central_nmba_components(engine)
    neuromuscular_strength = (
        sux_strength
        * phase2_central
        * magnesium_muscle_strength(hemo.effective_magnesium)
        * engine.malignant_hyperthermia.respiratory_excursion_fraction
        * engine.neuraxial.respiratory_muscle_strength
    )
    exp = hypnotic_exposure(engine)
    prop_resp = engine._pk_propofol.state.ce_resp / exp.mb_div
    midaz_eff = exp.midaz_ce if state.midazolam_ce == exp.midaz_raw else effective_midazolam_ce(engine, state.midazolam_ce)
    remim_eff = exp.remim_ce if state.remimazolam_ce == exp.remim_raw else effective_remimazolam_ce(engine, state.remimazolam_ce)
    ce_prop_resp = (
        max(0.0, prop_resp)
        if state.etomidate_ce <= 0.0 and midaz_eff <= 0.0 and remim_eff <= 0.0
        else hypnotic_equivalent(
            prop_resp, state.etomidate_ce, midaz_eff, engine.midazolam_c50, ventilation=True,
            mac_sevo=state.mac_sevo, ce_remimazolam=remim_eff, remimazolam_c50=engine.remimazolam_c50,
        )
    )
    nal_dr = naloxone_dose_ratio(engine)
    remi_resp = engine._pk_remi.state.ce_resp
    fent_resp = state.fentanyl_ce
    morph_resp = morphine_pk.state.ce_resp + m6g_excess
    hydro_state = engine._pk_hydromorphone.state
    hydro_resp = hydro_state.ce_resp
    morph_rr = morphine_pk.state.ce_rr + m6g_excess
    hydro_rr = hydro_state.ce_rr
    if nal_dr > 1.0:
        remi_resp /= nal_dr
        fent_resp /= nal_dr
        morph_resp /= nal_dr
        hydro_resp /= nal_dr
        morph_rr /= nal_dr
        hydro_rr /= nal_dr
    has_morph_hydro = morph_resp > 0.0 or hydro_resp > 0.0 or morph_rr > 0.0 or hydro_rr > 0.0
    if has_morph_hydro:
        opioid_c50_factor = engine.resp._anesthetic_opioid_c50_factor(ce_prop_resp, state.mac_sevo)
        morph_hydro_hvr = opioid_controller_fraction(morph_resp, hydro_resp)
        morph_hydro_ctrl = (
            morph_hydro_hvr
            if opioid_c50_factor == 1.0
            else opioid_controller_fraction(morph_resp, hydro_resp, c50_factor=opioid_c50_factor)
        )
        morph_hydro_rate = opioid_rate_fraction(
            morph_rr, hydro_rr,
            variability=engine.patient.variability.opioid_rate,
            c50_factor=opioid_c50_factor,
        )
    else:
        morph_hydro_hvr = 1.0
        morph_hydro_ctrl = 1.0
        morph_hydro_rate = 1.0
    ce_dex = engine._pk_dexmedetomidine.state.ce_response
    has_dex = ce_dex > 0.0
    resp_unconscious = loss_of_response(engine, dexmedetomidine=False) if has_dex else state.loc
    ga_unconscious = loss_of_response(engine, dex_sedation=False) if has_dex else state.loc
    adenosine_noc_add = (
        0.65
        * hill_function(state.adenosine_ce, 0.14, 1.5)
        * (1.0 - 0.85 * clamp01(resp_unconscious))
        * (1.0 - 0.40 * hill_function(ce_dex, 0.50, 1.5) if has_dex else 1.0)
        if state.adenosine_ce > 0.0
        else 0.0
    )
    emb_alv_ds = 1.0 - (
        (1.0 - engine.embolism.alveolar_deadspace)
        * (1.0 - engine.pneumoperitoneum.alveolar_deadspace)
        * (
            1.0
            - 0.015
            * hemo.trendelenburg_level
            * (1.0 + 0.8 * clamp01(engine.pneumoperitoneum.iap_mmhg / 15.0))
        )
        * (1.0 - 0.045 * hemo.sitting_level)
    )
    return _RespStepContext(
        hct=hct,
        hb=hb,
        mix_bv_ml=mix_bv_ml,
        circ=circ,
        ecmo_active=ecmo_active,
        pulm_flow=pulm_flow,
        esophageal=esophageal,
        sealed=sealed,
        airway=airway,
        upper_eff=upper_eff,
        ce_roc_eff=ce_roc_eff,
        neuromuscular_strength=neuromuscular_strength,
        nal_dr=nal_dr,
        remi_resp=remi_resp,
        fent_resp=fent_resp,
        morph_resp=morph_resp,
        hydro_resp=hydro_resp,
        morph_rr=morph_rr,
        hydro_rr=hydro_rr,
        has_morph_hydro=has_morph_hydro,
        has_dex=has_dex,
        ce_dex=ce_dex,
        central_drive_fraction=engine.cerebral.respiratory_drive * engine.toxicity.respiratory_drive,
        ketamine_cp=engine._pk_ketamine.state.c1 * circ,
        ketamine_ce=state.ketamine_ce,
        metabolic_factor=max(0.12, engine.thermal.metabolic_factor),
        temp_c=state.temp_c,
        embolic_alveolar_deadspace=emb_alv_ds,
        exogenous_co2_ml_min=engine.pneumoperitoneum.co2_absorption_for_bsa_ml_min(engine.patient.bsa),
        methb_fraction=engine.methemoglobin.methb_fraction,
        arterial_methb_fraction=engine.methemoglobin.arterial_methb_fraction,
        mac_sevo=state.mac_sevo,
        mac_n2o=state.mac_n2o,
        ce_prop_resp=ce_prop_resp,
        morph_hydro_hvr=morph_hydro_hvr,
        morph_hydro_ctrl=morph_hydro_ctrl,
        morph_hydro_rate=morph_hydro_rate,
        resp_unconscious=resp_unconscious,
        ga_unconscious=ga_unconscious,
        adenosine_noc_add=adenosine_noc_add,
    )


def is_esophageal_intubation(engine: SimulationEngine) -> bool:
    """Whether the ETT currently sits in the esophagus rather than the trachea."""
    return engine.state.airway_mode == AirwayType.ETT and engine.airway_crisis.esophageal_intubation


def is_infraglottic_airway(engine: SimulationEngine) -> bool:
    """Whether a cuffed tube bypasses the glottis and upper pharynx (tracheal ETT or eFONA)."""
    mode = engine.state.airway_mode
    return mode == AirwayType.FONA or (mode == AirwayType.ETT and not engine.airway_crisis.esophageal_intubation)


def effective_mask_seal(engine: SimulationEngine) -> float:
    """Effective facemask seal fraction, including calibrated two-handed hold improvement."""
    if engine.state.airway_mode != AirwayType.MASK:
        return 1.0
    seal = engine.mask_seal
    if seal <= 0.0:
        return 0.0
    if engine.airway_crisis.two_hand_mask:
        return clamp01(seal + 0.25 * (1.0 - seal))
    return seal


def circuit_connected(engine: SimulationEngine) -> bool:
    """Whether gas can cross the Y-piece between the patient and circuit."""
    mode = engine.state.airway_mode
    return mode != AirwayType.NONE and (mode != AirwayType.MASK or effective_mask_seal(engine) > 1e-9)


def capno_sampling_connected(engine: SimulationEngine) -> bool:
    """Whether the airway interface has enough seal for end-tidal gas sampling."""
    return circuit_connected(engine) and (
        engine.state.airway_mode != AirwayType.MASK or effective_mask_seal(engine) >= 0.05
    )


def ventilator_active(engine: SimulationEngine) -> bool:
    """Whether the ventilator is powered on and has active drive gas or electric power."""
    return engine.vent.is_on and engine.circuit.gas_supply.vent_drive_available


def ventilator_delivers_positive_pressure(engine: SimulationEngine) -> bool:
    """Whether the active ventilator mode can deliver mandatory or pressure-supported breaths."""
    if not ventilator_active(engine):
        return False
    settings = engine.vent.settings
    mode = settings.mode
    if mode == "CPAP":
        return False
    if mode in ("VCV", "PCV-VG"):
        return settings.rr >= MIN_DELIVERABLE_RR and settings.tv >= MIN_DELIVERABLE_TV_ML
    if mode == "PCV":
        return settings.rr >= MIN_DELIVERABLE_RR and settings.p_insp >= MIN_DELIVERABLE_PRESSURE_CMH2O
    spont_supported = settings.p_support >= MIN_DELIVERABLE_PRESSURE_CMH2O and not engine.resp.state.apnea
    if mode in ("SIMV-VC", "SIMV-VG"):
        return (settings.rr >= MIN_DELIVERABLE_RR and settings.tv >= MIN_DELIVERABLE_TV_ML) or spont_supported
    if mode == "SIMV-PC":
        return (settings.rr >= MIN_DELIVERABLE_RR and settings.p_insp >= MIN_DELIVERABLE_PRESSURE_CMH2O) or spont_supported
    if mode == "PSV":
        backup_needed = engine.resp.state.apnea or engine.vent._backup
        return (
            backup_needed
            and settings.rr >= MIN_DELIVERABLE_RR
            and settings.p_insp >= MIN_DELIVERABLE_PRESSURE_CMH2O
        ) or spont_supported
    return False


def assisted_positive_pressure(engine: SimulationEngine) -> bool:
    """Whether positive-pressure tidal or support breaths are active."""
    return ventilator_delivers_positive_pressure(engine) or (
        engine.apl_cmh2o >= MIN_DELIVERABLE_PRESSURE_CMH2O
        and (
            (
                engine.bag_mask_active
                and engine.bag_mask_rr >= MIN_DELIVERABLE_RR
                and engine.bag_mask_vt * 1000.0 >= MIN_DELIVERABLE_TV_ML
            )
            or engine.vent.manual_breath_active
        )
    )


def mask_seal_factor(engine: SimulationEngine) -> float:
    """Mask pressure and volume transmission factor; 1.0 when not using a facemask."""
    return effective_mask_seal(engine) if engine.state.airway_mode == AirwayType.MASK else 1.0


def mask_circuit_share(engine: SimulationEngine) -> float:
    """Fraction of inspired or exchanged gas carried by the breathing circuit."""
    mode = engine.state.airway_mode
    if mode == AirwayType.NONE or is_esophageal_intubation(engine):
        return 0.0
    if mode != AirwayType.MASK:
        return 1.0
    seal = effective_mask_seal(engine)
    if seal <= 0.0:
        return 0.0
    # Room air enters around a loose mask during unsupported inspiration or
    # whenever positive-pressure delivery falls short of spontaneous demand.
    spirometry = engine.vent.monitors
    assisted = assisted_positive_pressure(engine)
    keep = 1.0 - mask_leak(engine) if assisted else 1.0
    supported = spirometry.mv_supported * keep if spirometry.mv_supported > 0.0 else 0.0
    unsupported = max(0.0, spirometry.mv_exp - spirometry.mv_supported)
    spont_mv = engine.resp.state.mv if not engine.resp.state.apnea else 0.0
    if not engine.vent.has_measured_breath and supported + unsupported <= 0.0:
        vent_on = ventilator_active(engine)
        pressurized = (
            (
                (assisted or (vent_on and engine.vent.settings.peep > 0.0))
                and engine.circuit.bellows_fraction > 0.0
            )
            or engine._apl_pressure > 0.0
        )
        if pressurized and seal < 1.0 and spont_mv > 0.0 and assisted:
            if engine.bag_mask_active and not vent_on:
                est_sup = engine.bag_mask_rr * engine.bag_mask_vt
            elif vent_on and engine.vent.settings.rr > 0.0:
                est_sup = engine.vent.settings.rr * engine.vent.settings.tv / 1000.0
            else:
                est_sup = 0.0
            est_delivered = est_sup * keep
            unassisted_est = max(0.0, spont_mv - est_delivered)
            total_est = est_delivered + unassisted_est
            share = (est_delivered + seal * unassisted_est) / total_est if total_est > 0.0 else seal
        else:
            share = 1.0 if pressurized else seal
    else:
        unassisted = max(unsupported, spont_mv - supported) if seal < 1.0 else unsupported
        total_mv = supported + unassisted
        share = (supported + seal * unassisted) / total_mv if total_mv > 0.0 else seal
    if seal < 0.15:
        share *= clamp01(seal / 0.15)
    if seal < 1.0 and engine.circuit.bellows_fraction <= 0.05:
        avail_stpd = engine.circuit.total_inflow()
        if engine.state.va > 0.0:
            avail_btps = avail_stpd / engine.resp._btps_to_stpd
            demand_btps = max(engine.state.va, spont_mv)
            circ_in = min(seal * demand_btps, avail_btps)
            amb_in = (1.0 - seal) * demand_btps
            denom = circ_in + amb_in
            share = min(share, circ_in / denom if denom > 1e-9 else 0.0)
        else:
            resp = engine.resp
            apneic_stpd = max(0.0, resp._pulmonary_o2_uptake - resp._pulmonary_co2_delivery)
            if apneic_stpd > 1e-6:
                circ_in = min(seal * apneic_stpd, avail_stpd)
                amb_in = (1.0 - seal) * apneic_stpd
                denom = circ_in + amb_in
                share = min(share, circ_in / denom if denom > 1e-9 else 0.0)
            else:
                share = 0.0
    return share


def mask_leak(engine: SimulationEngine) -> float:
    """Fraction of an assisted breath lost around a mask/SGA or into the stomach.

    Leakage applies only to positive-pressure breaths on a facemask or SGA,
    from an imperfect seal or peak pressure above the seal threshold.
    """
    mode = engine.state.airway_mode
    if mode != AirwayType.MASK and mode != AirwayType.SGA:
        return 0.0
    if not assisted_positive_pressure(engine):
        return 0.0
    if mode == AirwayType.MASK:
        seal = effective_mask_seal(engine)
        if seal <= 0.0:
            return 1.0
        delivered_peak = engine.vent.monitors.paw_peak * seal
        seal_pressure = (
            engine.airway_tuning.two_hand_seal_pressure
            if engine.airway_crisis.two_hand_mask
            else engine.airway_tuning.mask_seal_pressure
        )
        threshold = seal_pressure * seal
        overpressure = (
            engine.airway_tuning.mask_overpressure_leak
            * max(0.0, delivered_peak - threshold)
            / max(delivered_peak, 1.0)
        )
        kept = seal * (1.0 - overpressure)
        return 1.0 - clamp01(kept)
    delivered_peak = engine.vent.monitors.paw_peak
    threshold = engine.airway_tuning.sga_seal_pressure
    overpressure = (
        engine.airway_tuning.mask_overpressure_leak
        * max(0.0, delivered_peak - threshold)
        / max(delivered_peak, 1.0)
    )
    return clamp01(overpressure)


def delivered_fraction(engine: SimulationEngine) -> float:
    """Fraction of measured circuit volume and pressure that returns from or reaches the patient."""
    if is_esophageal_intubation(engine):
        return ESOPHAGEAL_RETURN_FRACTION
    mode = engine.state.airway_mode
    if mode == AirwayType.SGA:
        spirometry = engine.vent.monitors
        if spirometry.mv_exp <= 0.0:
            return 1.0 - mask_leak(engine) if assisted_positive_pressure(engine) else 1.0
        supported = min(1.0, spirometry.mv_supported / spirometry.mv_exp)
        return supported * (1.0 - mask_leak(engine)) + (1.0 - supported)
    if mode != AirwayType.MASK:
        return 1.0
    seal = effective_mask_seal(engine)
    spirometry = engine.vent.monitors
    if spirometry.mv_exp <= 0.0:
        return 1.0 - mask_leak(engine) if assisted_positive_pressure(engine) else seal
    # Supported breaths leak under pressure; unsupported breaths split at the seal.
    supported = min(1.0, spirometry.mv_supported / spirometry.mv_exp)
    return supported * (1.0 - mask_leak(engine)) + (1.0 - supported) * seal


def _circuit_delivery_limits(engine: SimulationEngine, rr: float) -> tuple[float, float, float]:
    """Return (leak_fraction, max_deliverable_mv_l_min, seal_fraction) for circuit breaths."""
    cache = engine._step_gas
    reservoir_vol = (
        cache.reservoir_volume_l
        if cache is not None and cache.reservoir_volume_l is not None
        else engine.circuit.reservoir_volume
    )
    inflow = (
        cache.total_inflow_l_min
        if cache is not None and cache.total_inflow_l_min is not None
        else engine.circuit.total_inflow()
    )
    max_deliverable_mv = (reservoir_vol * rr + inflow) / engine.resp._btps_to_stpd
    seal_fraction = effective_mask_seal(engine) if engine.state.airway_mode == AirwayType.MASK else 1.0
    return mask_leak(engine), max_deliverable_mv, seal_fraction


def _circuit_ventilation_state(
    engine: SimulationEngine,
) -> tuple[bool, float, float, float, float, float] | None:
    """Shared circuit-breath delivery preamble; None when the patient is apneic with no mandatory source."""
    vent = engine.vent
    resp = engine.resp.state
    if (
        vent.mandatory_period_s is None
        and resp.apnea
        and not vent.inspiring
        and not vent.breath_inspiring
        and not (vent._measured is not None and vent._measured.kind == "MANUAL")
    ):
        return None
    rr = vent.monitors.rr_total
    assisted = assisted_positive_pressure(engine)
    leak_gap = 1.0 - effective_mask_seal(engine) if engine.state.airway_mode == AirwayType.MASK else 0.0
    if rr <= 0.0:
        return assisted, rr, leak_gap, 0.0, 0.0, 1.0 - leak_gap
    leak, max_deliverable_mv, seal_fraction = _circuit_delivery_limits(engine, rr)
    return assisted, rr, leak_gap, leak, max_deliverable_mv, seal_fraction


def _circuit_lung_mv(
    engine: SimulationEngine,
    assisted: bool,
    leak_gap: float,
    leak: float,
    max_deliverable_mv: float,
    seal_fraction: float,
) -> float:
    """Minute ventilation (L/min) reaching the lungs from measured circuit breaths."""
    spirometry = engine.vent.monitors
    unsupported_mv = max(0.0, spirometry.mv_exp - spirometry.mv_supported)
    supported_mv = spirometry.mv_supported
    if assisted:
        supported_mv = min(supported_mv, max_deliverable_mv)
    rem_mv = max(0.0, max_deliverable_mv - supported_mv)
    if seal_fraction > 0.0 and unsupported_mv > 0.0:
        room_mv = min(unsupported_mv, engine.vent.room_entrained_mv)
        circuit_unsupp = max(0.0, unsupported_mv - room_mv)
        if circuit_unsupp > rem_mv:
            unsupported_mv = rem_mv + room_mv
    mv_lung = supported_mv * (1.0 - leak) + unsupported_mv
    resp = engine.resp.state
    # During assisted PPV with a loose mask, patient effort can entrain room air
    # around the gap smoothly in proportion to (1 - mask_seal).
    if assisted and leak_gap > 0.0 and resp.rr > 0.0 and resp.mv > mv_lung:
        mv_lung += leak_gap * (resp.mv - mv_lung)
    return mv_lung


def _circuit_ventilation_and_va(
    engine: SimulationEngine, dead_space_l: float, upper_eff: float,
) -> tuple[float, float, float]:
    """Return (RR, mean VT L, alveolar ventilation L/min) from recent measured circuit breaths."""
    info = _circuit_ventilation_state(engine)
    if info is None:
        return 0.0, 0.0, 0.0
    assisted, rr, leak_gap, leak, max_deliverable_mv, seal_fraction = info
    resp = engine.resp.state
    if rr <= 0.0:
        if leak_gap > 0.0 and resp.rr > 0.0:
            spont_va = resp.rr * max(0.0, resp.vt / 1000.0 - dead_space_l)
            return resp.rr, leak_gap * resp.mv / resp.rr, leak_gap * spont_va
        return 0.0, 0.0, 0.0
    mv_lung = _circuit_lung_mv(engine, assisted, leak_gap, leak, max_deliverable_mv, seal_fraction)
    va = engine.vent.alveolar_ventilation(
        dead_space_l,
        upper_eff=upper_eff,
        leak_fraction=leak,
        deliverable_mv_l_min=max_deliverable_mv,
        assisted=assisted,
        seal_fraction=seal_fraction,
    )
    if assisted and leak_gap > 0.0 and resp.rr > 0.0:
        spont_va = resp.rr * max(0.0, resp.vt / 1000.0 - dead_space_l)
        if spont_va > va:
            va += leak_gap * (spont_va - va)
    return rr, mv_lung / rr, va


def circuit_ventilation(engine: SimulationEngine) -> tuple[float, float]:
    """Return (RR, mean VT L) of all recent measured breaths that reach the lungs."""
    info = _circuit_ventilation_state(engine)
    if info is None:
        return 0.0, 0.0
    assisted, rr, leak_gap, leak, max_deliverable_mv, seal_fraction = info
    if rr <= 0.0:
        resp = engine.resp.state
        return (resp.rr, leak_gap * resp.mv / resp.rr) if leak_gap > 0.0 and resp.rr > 0.0 else (0.0, 0.0)
    mv_lung = _circuit_lung_mv(engine, assisted, leak_gap, leak, max_deliverable_mv, seal_fraction)
    return rr, mv_lung / rr


def measured_ventilation(
    engine: SimulationEngine,
    connected: bool,
    spontaneous_rr: float,
    spontaneous_vt_l: float,
    *,
    kept: float | None = None,
) -> tuple[float, float, float]:
    """Return (RR, exhaled VT mL, MV L/min) as the workstation measures them.

    Assisted VT comes from the last completed breath; MV uses recent exhaled
    breaths. Both exclude mask leak. The respiratory model applies the
    bronchospasm efficiency loss to alveolar ventilation only.
    """
    if connected:
        if not circuit_connected(engine):
            return 0.0, 0.0, 0.0
        spirometry = engine.vent.monitors
        frac = delivered_fraction(engine) if kept is None else kept
        # Before the first completed breath, the respiratory model supplies
        # the baseline rate; an esophageal tube never senses spontaneous lung efforts.
        fallback_rr = 0.0 if is_esophageal_intubation(engine) else spontaneous_rr
        rr = spirometry.rr_total if engine.vent.has_measured_breath else fallback_rr
        return rr, spirometry.tv_exp * frac, spirometry.mv_exp * frac
    # Impedance counts muscle effort even when obstruction prevents airflow.
    return engine.resp.state.effort_rr, spontaneous_vt_l * 1000.0, spontaneous_rr * spontaneous_vt_l


def naloxone_dose_ratio(engine: SimulationEngine) -> float:
    """Competitive mu-opioid antagonist dose ratio (1 + Ce_naloxone / Kb)."""
    nal_ce = engine.state.naloxone_ce
    return 1.0 + nal_ce / NALOXONE_KB_NG_ML if nal_ce > 0.0 else 1.0


@dataclass(slots=True)
class HypnoticExposure:
    """Shared hypnotic effect-site exposure snapshot for one PK/state point."""

    key: tuple[float, ...]
    prop_ce: float
    prop_resp: float
    eto_ce: float
    midaz_raw: float
    remim_raw: float
    midaz_ce: float
    remim_ce: float
    remim_bis_ce: float
    remim_no_tol_ce: float
    mb_div: float
    prop_div: float
    no_adj: bool
    mac_sevo: float
    response_overridden: bool
    bis_inputs: tuple[float, float, float, float, float]
    cardio_propofol_ce: float
    cardio_hypnotic_ce: float | None = None
    loc_hypnotic_ce: float | None = None
    noxious_hypnotic_ce: float | None = None
    airway_reflex_ce: float | None = None
    extubation_ce: float | None = None
    state_key: tuple[float, ...] = ()
    thermal_ce: float | None = None
    metabolic_ce: float | None = None


@dataclass(slots=True, frozen=True)
class RegionalArterialBlood:
    """Arterial blood gas and composition sample for upper, lower, or coronary beds."""

    sao2_pct: float
    pao2_invivo: float
    paco2_37: float
    ph_37: float
    hb_g_dl: float
    methb_fraction: float
    is_cardioplegia: bool = False


def _build_hypnotic_exposure(
    engine: SimulationEngine,
    *,
    key: tuple[float, ...],
    prop_ce: float,
    prop_resp: float,
    eto_ce: float,
    midaz_raw: float,
    remim_raw: float,
    remim_bis_raw: float,
    remim_tol: float,
    remim_bis_tol: float,
    flum_ce: float,
    mb_ce: float,
    hyp_ce: float,
    hyp_resp_ce: float,
    sevo_val: float,
    midaz_ce: float | None = None,
    remim_ce: float | None = None,
    remim_bis_ce: float | None = None,
    expected_bis: float | None = None,
    expected_iv: float | None = None,
) -> HypnoticExposure:
    if midaz_ce is None:
        if midaz_raw <= 0.0:
            midaz_ce = 0.0
        elif flum_ce > 0.0:
            midaz_ce = midaz_raw / (1.0 + flum_ce / FLUMAZENIL_KB_NG_ML)
        else:
            midaz_ce = midaz_raw
    flum_remim_dr = (1.0 + flum_ce / FLUMAZENIL_REMIMAZOLAM_KB_NG_ML) if flum_ce > 0.0 else 1.0
    if remim_raw <= 0.0:
        remim_no_tol_ce = 0.0
        if remim_ce is None:
            remim_ce = 0.0
    else:
        remim_no_tol_ce = remim_raw / flum_remim_dr if flum_remim_dr > 1.0 else remim_raw
        if remim_ce is None:
            denom = remim_tol * flum_remim_dr
            remim_ce = remim_raw / denom if denom > 1.0 else remim_raw
    if remim_bis_ce is None:
        if remim_bis_raw <= 0.0:
            remim_bis_ce = 0.0
        else:
            denom_bis = remim_bis_tol * flum_remim_dr
            remim_bis_ce = remim_bis_raw / denom_bis if denom_bis > 1.0 else remim_bis_raw
    if mb_ce > 0.0:
        mb_scale = methylene_blue_propofol_ec50_scale(mb_ce)
        mb_div = mb_scale if mb_scale > 0.5 else 0.5
    else:
        mb_div = 1.0
    prop_div = mb_div * engine.patient.pregnancy.propofol_c50_factor
    no_adj = eto_ce <= 0.0 and midaz_ce <= 0.0 and remim_ce <= 0.0

    if expected_bis is None:
        expected_bis = _expected_bis_hypnotic_ce(engine, prop_ce, eto_ce, midaz_ce, remim_bis_ce)
        bis_overridden = abs(hyp_ce - expected_bis) > 1e-9
    else:
        bis_overridden = abs(hyp_ce - expected_bis) > 1e-9

    if bis_overridden:
        bis_inputs = (_nonneg_drug_value(hyp_ce), 0.0, 0.0, 0.0, 0.0)
        cardio_prop = hyp_ce if hyp_ce > 0.0 else 0.0
        cardio_hyp: float | None = float(hyp_ce)
    else:
        bis_inputs = (
            (prop_ce / mb_div) if prop_ce > 0.0 else 0.0,
            0.0,
            eto_ce if eto_ce > 0.0 else 0.0,
            midaz_ce if midaz_ce > 0.0 else 0.0,
            remim_bis_ce if remim_bis_ce > 0.0 else 0.0,
        )
        cardio_prop = (prop_ce / prop_div) if prop_ce > 0.0 else 0.0
        cardio_hyp = cardio_prop if no_adj else None

    if expected_iv is None:
        if no_adj:
            expected_iv = prop_resp if prop_resp > 0.0 else 0.0
        else:
            expected_iv = float(hypnotic_equivalent(
                prop_resp, eto_ce, midaz_ce, engine.midazolam_c50,
                engine.response.noxious_age_factor, noxious=True,
                ce_remimazolam=remim_ce, remimazolam_c50=engine.remimazolam_c50,
            ))
    response_overridden = abs(hyp_resp_ce - expected_iv) > 1e-9

    return HypnoticExposure(
        key=key,
        prop_ce=prop_ce,
        prop_resp=prop_resp,
        eto_ce=eto_ce,
        midaz_raw=midaz_raw,
        remim_raw=remim_raw,
        midaz_ce=midaz_ce,
        remim_ce=remim_ce,
        remim_bis_ce=remim_bis_ce,
        remim_no_tol_ce=remim_no_tol_ce,
        mb_div=mb_div,
        prop_div=prop_div,
        no_adj=no_adj,
        mac_sevo=sevo_val,
        response_overridden=response_overridden,
        bis_inputs=bis_inputs,
        cardio_propofol_ce=cardio_prop,
        cardio_hypnotic_ce=cardio_hyp,
    )


def hypnotic_exposure(engine: SimulationEngine, mac_sevo: float | None = None) -> HypnoticExposure:
    """Return cached shared hypnotic exposures for the current PK/state snapshot."""
    state = engine.state
    sevo_val = state.mac_sevo if mac_sevo is None else mac_sevo
    prop_state = engine._pk_propofol.state
    prop_ce = prop_state.ce
    prop_resp = prop_state.ce_response
    eto_ce = engine._pk_etomidate.state.ce
    midaz_raw = engine._pk_midazolam.state.ce
    pk_remim = engine._pk_remimazolam
    remim_st = pk_remim.state
    remim_raw = remim_st.ce
    remim_bis_raw = remim_st.ce_bis
    remim_tol = (
        pk_remim.moaas_tolerance_factor
        if (remim_raw > 0.0 or state.remimazolam_ce > 0.0)
        else 1.0
    )
    remim_bis_tol = pk_remim.bis_tolerance_factor if remim_bis_raw > 0.0 else 1.0
    flum_ce = state.flumazenil_ce
    mb_ce = state.methylene_blue_ce
    hyp_ce = state.hypnotic_ce
    hyp_resp_ce = state.hypnotic_response_ce
    key = (
        prop_ce, prop_resp, eto_ce, midaz_raw, remim_raw, remim_bis_raw,
        remim_tol, remim_bis_tol, flum_ce, mb_ce, hyp_ce, hyp_resp_ce, sevo_val,
    )
    cached = engine._hypnotic_exposure
    if cached is not None and cached.key == key:
        return cached
    exp = _build_hypnotic_exposure(
        engine,
        key=key,
        prop_ce=prop_ce,
        prop_resp=prop_resp,
        eto_ce=eto_ce,
        midaz_raw=midaz_raw,
        remim_raw=remim_raw,
        remim_bis_raw=remim_bis_raw,
        remim_tol=remim_tol,
        remim_bis_tol=remim_bis_tol,
        flum_ce=flum_ce,
        mb_ce=mb_ce,
        hyp_ce=hyp_ce,
        hyp_resp_ce=hyp_resp_ce,
        sevo_val=sevo_val,
    )
    if mac_sevo is None or mac_sevo == state.mac_sevo:
        engine._hypnotic_exposure = exp
    return exp


def _loc_hypnotic_ce(engine: SimulationEngine, exp: HypnoticExposure) -> float:
    if exp.loc_hypnotic_ce is not None:
        return exp.loc_hypnotic_ce
    prop_loc = PROPOFOL_LOC_TRANSFER * exp.prop_resp / exp.prop_div
    if exp.no_adj:
        val = prop_loc if prop_loc > 0.0 else 0.0
    else:
        val = float(hypnotic_equivalent(
            prop_loc, exp.eto_ce, exp.midaz_ce, engine.midazolam_c50,
            engine.response.age_factor,
            mac_sevo=exp.mac_sevo,
            ce_remimazolam=exp.remim_ce,
            remimazolam_c50=engine.remimazolam_c50,
        ))
    exp.loc_hypnotic_ce = val
    return val


def _noxious_hypnotic_ce(engine: SimulationEngine, exp: HypnoticExposure) -> float:
    if exp.noxious_hypnotic_ce is not None:
        return exp.noxious_hypnotic_ce
    state = engine.state
    if (exp.mac_sevo <= 0.0 or (exp.midaz_ce <= 0.0 and exp.remim_ce <= 0.0)) and exp.prop_div >= 1.0 - 1e-9:
        val = float(state.hypnotic_response_ce)
    elif exp.response_overridden:
        raw = float(state.hypnotic_response_ce)
        val = raw if math.isfinite(raw) and raw > 0.0 else (1e9 if raw > 0.0 else 0.0)
    else:
        prop_eff = (exp.prop_resp / exp.prop_div) if exp.prop_resp > 0.0 else 0.0
        if exp.no_adj:
            val = float(prop_eff)
        else:
            val = float(hypnotic_equivalent(
                prop_eff, exp.eto_ce, exp.midaz_ce, engine.midazolam_c50,
                engine.response.noxious_age_factor,
                mac_sevo=exp.mac_sevo, noxious=True,
                ce_remimazolam=exp.remim_ce, remimazolam_c50=engine.remimazolam_c50,
            ))
    exp.noxious_hypnotic_ce = val
    return val


def _airway_reflex_hypnotic_ce(engine: SimulationEngine, exp: HypnoticExposure) -> float:
    if exp.airway_reflex_ce is not None:
        return exp.airway_reflex_ce
    if exp.response_overridden:
        raw = float(engine.state.hypnotic_response_ce)
        val = raw if math.isfinite(raw) and raw > 0.0 else (1e9 if raw > 0.0 else 0.0)
    else:
        prop_eff = (exp.prop_resp / exp.prop_div) if exp.prop_resp > 0.0 else 0.0
        if exp.no_adj:
            val = float(prop_eff)
        else:
            val = float(hypnotic_equivalent(
                prop_eff, exp.eto_ce, exp.midaz_ce, engine.midazolam_c50,
                engine.response.noxious_age_factor,
                mac_sevo=exp.mac_sevo, noxious=False, airway_reflex=True,
                ce_remimazolam=exp.remim_ce, remimazolam_c50=engine.remimazolam_c50,
            ))
    exp.airway_reflex_ce = val
    return val


def _thermal_and_metabolic_hypnotic_ce(engine: SimulationEngine) -> tuple[float, float]:
    exp = hypnotic_exposure(engine)
    state = engine.state
    s_key = (
        state.propofol_ce, state.etomidate_ce, state.midazolam_ce,
        state.remimazolam_ce, state.ketamine_ce,
    )
    if exp.thermal_ce is not None and exp.metabolic_ce is not None and exp.state_key == s_key:
        return exp.thermal_ce, exp.metabolic_ce
    prop_scale = PROPOFOL_BIS_C50_REF_40 / max(1e-6, engine.bis.c50_typical)
    propofol = max(0.0, state.propofol_ce) * prop_scale / exp.mb_div
    etomidate = (
        max(0.0, state.etomidate_ce)
        * PROPOFOL_LOSS_OF_RESPONSE
        / ETOMIDATE_LOSS_OF_RESPONSE
    )
    midaz = exp.midaz_ce if state.midazolam_ce == exp.midaz_raw else effective_midazolam_ce(engine, state.midazolam_ce)
    remim = exp.remim_ce if state.remimazolam_ce == exp.remim_raw else effective_remimazolam_ce(engine, state.remimazolam_ce)
    e_midaz = 1.80 * hill_function(midaz, 150.0, 1.0) if midaz > 0.0 else 0.0
    e_remim_therm = 2.40 * hill_function(remim, 0.35, 1.0) if remim > 0.0 else 0.0
    bdz_thermal = bounded_saturation_pool(2.55, e_midaz, e_remim_therm)
    e_remim_met = (
        remim * (PROPOFOL_LOSS_OF_RESPONSE / max(0.10, engine.remimazolam_c50))
        if remim > 0.0
        else 0.0
    )
    ketamine = 0.25 * engine.thermal.tuning.depth_propofol_scale * max(0.0, state.ketamine_ce) / KETAMINE_MAC_EQUIVALENT
    base = propofol + etomidate + ketamine
    therm = base + bdz_thermal
    met = base + e_midaz + e_remim_met
    exp.state_key = s_key
    exp.thermal_ce = therm
    exp.metabolic_ce = met
    return therm, met


def effective_midazolam_ce(engine: SimulationEngine, raw_midaz_ce: float | None = None) -> float:
    """Midazolam effect-site concentration after competitive flumazenil antagonism."""
    if raw_midaz_ce is None:
        return hypnotic_exposure(engine).midaz_ce
    if raw_midaz_ce <= 0.0:
        return 0.0
    cached = engine._hypnotic_exposure
    if cached is not None and raw_midaz_ce == cached.midaz_raw and engine.state.flumazenil_ce == cached.key[8]:
        return cached.midaz_ce
    flum_ce = engine.state.flumazenil_ce
    return raw_midaz_ce / (1.0 + flum_ce / FLUMAZENIL_KB_NG_ML) if flum_ce > 0.0 else raw_midaz_ce


def effective_remimazolam_ce(
    engine: SimulationEngine,
    raw_remim_ce: float | None = None,
    *,
    include_tolerance: bool = True,
) -> float:
    """Remimazolam MOAA/S effect-site concentration after flumazenil antagonism and CNS7054 acute tolerance."""
    if raw_remim_ce is None:
        exp = hypnotic_exposure(engine)
        return exp.remim_ce if include_tolerance else exp.remim_no_tol_ce
    if raw_remim_ce <= 0.0:
        return 0.0
    pk_remim = engine._pk_remimazolam
    cached = engine._hypnotic_exposure
    if (
        cached is not None
        and raw_remim_ce == cached.remim_raw
        and engine.state.flumazenil_ce == cached.key[8]
        and (not include_tolerance or pk_remim.moaas_tolerance_factor == cached.key[6])
    ):
        return cached.remim_ce if include_tolerance else cached.remim_no_tol_ce
    denom = pk_remim.moaas_tolerance_factor if include_tolerance else 1.0
    flum_ce = engine.state.flumazenil_ce
    if flum_ce > 0.0:
        denom *= 1.0 + flum_ce / FLUMAZENIL_REMIMAZOLAM_KB_NG_ML
    return raw_remim_ce / denom if denom > 1.0 else raw_remim_ce


def pulse_ox_target_spo2(engine: SimulationEngine) -> float:
    """Target SpO2 (%) seen by a two-wavelength pulse oximeter, including VA ECMO and MetHb optical bias."""
    regional = has_regional_arterial_blood(engine)
    methb_mod = engine.methemoglobin
    if regional:
        upper = regional_arterial_blood(engine, "upper")
        raw_sao2 = upper.sao2_pct
        art_methb = upper.methb_fraction
    else:
        raw_sao2 = engine.state.sao2
        art_methb = methb_mod.arterial_methb_fraction
    dip = methb_mod.mb_optical_dip
    if art_methb <= 0.0 and dip <= 0.0:
        return raw_sao2
    if regional:
        func_sao2 = clamp(raw_sao2 / max(0.05, 1.0 - art_methb), 0.0, 100.0)
    elif abs(raw_sao2 - engine.resp.state.sao2) <= 1e-6:
        func_sao2 = engine.resp.functional_sao2_pct
    else:
        func_sao2 = clamp(raw_sao2 / max(0.05, 1.0 - art_methb), 0.0, 100.0)
    return pulse_ox_methemoglobin_spo2(func_sao2, art_methb, mb_optical_dip=dip)


def loss_of_response(
    engine: SimulationEngine, *, ketamine: bool = True, dexmedetomidine: bool = True,
    dex_sedation: bool = True, include_non_drug: bool = True,
) -> float:
    """Probability of no response to shaking or shouting at the current effect sites.

    Airway tone excludes ketamine, which preserves it; respiratory apneic-threshold
    gating excludes dexmedetomidine, which preserves spontaneous drive; GA hypnosis
    and Stage II gates pass ``dex_sedation=False`` so rousable alpha-2 sedation is
    not conflated with unrousable general anesthesia while keeping propofol/sevo
    LOC sparing intact when primary hypnotics are present.
    """
    state = engine.state
    exp = hypnotic_exposure(engine)
    hypnotic = _loc_hypnotic_ce(engine, exp)
    dex_resp = engine._pk_dexmedetomidine.state.ce_response if dexmedetomidine else 0.0
    drug_response = engine.response.loss_of_response(
        hypnotic,
        state.opioid_ce,
        mac_sevo=exp.mac_sevo,
        mac_n2o=state.mac_n2o,
        ce_ketamine=state.ketamine_ce if ketamine else 0.0,
        ce_dex=dex_resp,
        include_dex_sedation=dex_sedation,
    )
    return _combine_coma_tolerance(engine, drug_response) if include_non_drug else clamp01(drug_response)


def _combine_coma_tolerance(engine: SimulationEngine, drug_tolerance: float) -> float:
    """Combine drug responsiveness or stimulus tolerance with non-drug coma (hypothermia, cerebral, toxicity, neuraxial)."""
    cold_narcosis = hypothermia_narcosis_fraction(engine.state.temp_c)
    return clamp01(
        1.0
        - (1.0 - clamp01(drug_tolerance))
        * (1.0 - engine.cerebral.unresponsiveness)
        * (1.0 - engine.toxicity.unresponsiveness)
        * (1.0 - engine.neuraxial.unconsciousness)
        * (1.0 - cold_narcosis)
    )


def noxious_hypnotic_ce(engine: SimulationEngine) -> float:
    """Noxious-endpoint propofol-equivalent Ce including volatile-benzodiazepine synergy and MB potentiation."""
    return _noxious_hypnotic_ce(engine, hypnotic_exposure(engine))


def stimulus_tolerance(
    engine: SimulationEngine, intensity: float = LARYNGOSCOPY_INTENSITY, *, include_non_drug: bool = True,
) -> float:
    """Probability of no response to a noxious stimulus of the given Bouillon 2004a intensity; laryngoscopy by default."""
    state = engine.state
    drug_tol = engine.response.tolerance(
        noxious_hypnotic_ce(engine),
        state.opioid_ce,
        mac_sevo=state.mac_sevo,
        mac_n2o=state.mac_n2o,
        ce_ketamine=state.ketamine_ce,
        ce_lidocaine=state.lidocaine_ce,
        intensity=intensity,
        ce_dex=engine._pk_dexmedetomidine.state.ce_response,
    )
    return _combine_coma_tolerance(engine, drug_tol) if include_non_drug else clamp01(drug_tol)


def airway_reflex_hypnotic_ce(engine: SimulationEngine) -> float:
    """Upper-airway/laryngeal reflex propofol-equivalent Ce (caps etomidate and remimazolam reflex suppression)."""
    return _airway_reflex_hypnotic_ce(engine, hypnotic_exposure(engine))


def airway_reflex_tolerance(
    engine: SimulationEngine, intensity: float = LARYNGOSCOPY_INTENSITY, *, include_non_drug: bool = True,
) -> float:
    """Probability of suppressed upper-airway/glottic reflexes during instrumentation.

    Excludes ketamine (which preserves pharyngeal/laryngeal reflexes) and caps
    etomidate (Erhan 2003; Uzun 2007) and remimazolam airway-reflex suppression
    well below propofol.
    """
    state = engine.state
    drug_tol = engine.response.tolerance(
        airway_reflex_hypnotic_ce(engine),
        state.opioid_ce,
        mac_sevo=state.mac_sevo,
        mac_n2o=state.mac_n2o,
        ce_ketamine=0.0,
        ce_lidocaine=state.lidocaine_ce,
        intensity=intensity,
    )
    return _combine_coma_tolerance(engine, drug_tol) if include_non_drug else clamp01(drug_tol)


def extubation_tolerance(engine: SimulationEngine) -> float:
    """Airway-reflex tolerance for smooth extubation (Inomata 1999; Lee 2009a).

    Uses the shallower of the fast clinical-response site and the steady BIS
    site (unscaled by BIS age/ceiling) with upper-airway reflex potency so
    neither an early propofol bolus spike nor solo etomidate, remimazolam, or ketamine masks
    reactive Stage II airway reflexes.
    """
    state = engine.state
    exp = hypnotic_exposure(engine)
    eff_hyp = exp.extubation_ce
    if eff_hyp is None:
        prop_steady = (exp.prop_ce / exp.prop_div) if exp.prop_ce > 0.0 else 0.0
        if exp.no_adj:
            steady_hyp = float(prop_steady)
        else:
            steady_hyp = float(hypnotic_equivalent(
                prop_steady,
                exp.eto_ce,
                exp.midaz_ce,
                engine.midazolam_c50,
                engine.response.noxious_age_factor,
                mac_sevo=exp.mac_sevo,
                airway_reflex=True,
                ce_remimazolam=exp.remim_ce,
                remimazolam_c50=engine.remimazolam_c50,
            ))
        eff_hyp = min(_airway_reflex_hypnotic_ce(engine, exp), steady_hyp)
        exp.extubation_ce = eff_hyp
    drug_tol = engine.response.tolerance(
        eff_hyp,
        state.opioid_ce,
        mac_sevo=exp.mac_sevo,
        mac_n2o=state.mac_n2o,
        ce_ketamine=0.0,
        ce_lidocaine=state.lidocaine_ce,
        intensity=EXTUBATION_INTENSITY,
    )
    return _combine_coma_tolerance(engine, drug_tol)


def nociceptive_respiratory_drive(
    engine: SimulationEngine,
    dt: float = 0.0,
    *,
    time_offset: float = 0.0,
) -> float:
    """Normalized drug- and neuraxial-attenuated somatic nociceptive ventilatory drive (0-1).

    Acute surgical stimulation adds tonic ventilatory drive and shifts the CO2
    response leftward under spontaneous breathing (Eger 1972; Borgbjerg 1996;
    Sarton 1997), attenuated by opioids, deep volatiles, ketamine, lidocaine, and
    neuraxial sensory block. Restricted to non-cranial somatic disturbances so
    transient airway instrumentation or extubation pulses do not hyperventilate
    the post-extubation airway or override deep-TIVA apnea.
    """
    if not engine.disturbance_active:
        return 0.0
    spec = engine.disturbances.spec
    if spec is None or spec.airway_stimulus_s > 0.0 or spec.cranial_reflex:
        return 0.0
    viability = clamp01(engine.cerebral.brainstem_viability)
    if viability <= 0.0:
        return 0.0
    t_rel = max(0.0, engine.state.time + max(0.0, time_offset) - engine.disturbance_start_time)
    stim = (
        engine.disturbances.compute_average(t_rel, t_rel + dt)
        if dt > 0.0
        else engine.disturbances.compute_dist(t_rel)
    )
    raw = clamp01(max(stim.bis / 8.0, stim.svr / 1.2, stim.hr / 14.0))
    if raw <= 0.0:
        return 0.0
    pressure_frac, _ = cardiovascular_response_fractions(engine, spec.sympathetic_intensity)
    nx_keep = 1.0 - engine.neuraxial.surgical_analgesia(engine.patient.surgical_site)
    return clamp01(raw * pressure_frac * nx_keep * viability)


def _expected_bis_hypnotic_ce(
    engine: SimulationEngine, prop_ce: float, eto_ce: float, midaz_ce: float, remim_ce: float = 0.0,
) -> float:
    """Expected BIS-site propofol-equivalent Ce matching sync_pk_state for override detection."""
    if eto_ce <= 0.0 and midaz_ce <= 0.0 and remim_ce <= 0.0:
        return prop_ce if prop_ce > 0.0 else 0.0
    return float(engine.bis._effective_hypnotic_ce(prop_ce, 0.0, eto_ce, midaz_ce, ce_remimazolam=remim_ce))


def bis_hypnotic_inputs(engine: SimulationEngine) -> tuple[float, float, float, float, float]:
    """Return (ce_prop, ce_adjunct, ce_etomidate, ce_midazolam, ce_remimazolam) for BISModel delay queues.

    Propofol uses Eleveld's age-dependent BIS delay while etomidate, midazolam,
    and remimazolam use the age-independent monitor processing delay (Pilge 2006),
    with propofol-benzodiazepine synergy evaluated after each drug exits its own queue.
    Preserves direct test overrides of state.hypnotic_ce.
    """
    return hypnotic_exposure(engine).bis_inputs


def bis_effective_hypnotic_ce(engine: SimulationEngine, mac_sevo: float | None = None) -> float:
    """Instantaneous BIS-site propofol-equivalent Ce matching BISModel.step and initialize."""
    prop_bis, adj_bis, eto_bis, midaz_bis, remim_bis = bis_hypnotic_inputs(engine)
    sevo_val = engine.state.mac_sevo if mac_sevo is None else mac_sevo
    return float(engine.bis._effective_hypnotic_ce(
        prop_bis, adj_bis, eto_bis, midaz_bis, mac_sevo=sevo_val,
        ce_dex=engine.state.dexmedetomidine_ce, ce_opioid=engine.state.opioid_ce,
        dex_relax=engine.bis._dex_relax, ce_remimazolam=remim_bis,
    ))


def depth_monitor_inputs(
    engine: SimulationEngine, mac_sevo: float,
) -> tuple[tuple[float, float, float, float, float], float, float]:
    """Compute (bis_hypnotic_inputs, loss_of_response, stimulus_tolerance) in one shared state pass."""
    state = engine.state
    exp = hypnotic_exposure(engine, mac_sevo=mac_sevo)
    resp_model = engine.response
    opioid_ce = state.opioid_ce
    mac_n2o = state.mac_n2o
    ket_ce = state.ketamine_ce
    dex_resp = engine._pk_dexmedetomidine.state.ce_response

    drug_loc = resp_model.loss_of_response(
        _loc_hypnotic_ce(engine, exp), opioid_ce, mac_sevo=mac_sevo, mac_n2o=mac_n2o,
        ce_ketamine=ket_ce, ce_dex=dex_resp, include_dex_sedation=True,
    )
    drug_tol = resp_model.tolerance(
        _noxious_hypnotic_ce(engine, exp), opioid_ce, mac_sevo=mac_sevo, mac_n2o=mac_n2o,
        ce_ketamine=ket_ce, ce_lidocaine=state.lidocaine_ce,
        intensity=LARYNGOSCOPY_INTENSITY, ce_dex=dex_resp,
    )

    coma_keep = (
        (1.0 - engine.cerebral.unresponsiveness)
        * (1.0 - engine.toxicity.unresponsiveness)
        * (1.0 - engine.neuraxial.unconsciousness)
        * (1.0 - hypothermia_narcosis_fraction(state.temp_c))
    )
    loc_val = clamp01(1.0 - (1.0 - clamp01(drug_loc)) * coma_keep)
    tol_val = clamp01(1.0 - (1.0 - clamp01(drug_tol)) * coma_keep)
    return exp.bis_inputs, loc_val, tol_val


def thermal_hypnotic_ce(engine: SimulationEngine) -> float:
    """Propofol-equivalent Ce (mcg/mL) for thermoregulation and redistribution.

    Normalizes propofol Ce by age- and pregnancy-adjusted BIS Ce50 anchored at
    age 40 (mirroring VolatilePK.mac_age without IIV) so older and pregnant TIVA
    patients maintain full metabolic and thermoregulatory anesthetic depth.
    Kurz 1995b: 300 ng/mL plasma midazolam lowers the shivering threshold by
    0.6 °C (35.9 to 35.3 °C), far less than general anesthetics.
    Ikeda 2001: ketamine preserves peripheral vasoconstriction and limits 1st-h
    core redistribution drop (~0.5 °C vs 1.4 °C with propofol).
    """
    return _thermal_and_metabolic_hypnotic_ce(engine)[0]


def metabolic_hypnotic_ce(engine: SimulationEngine) -> float:
    """Propofol-equivalent Ce (mcg/mL) for resting VO2/VCO2 metabolic suppression.

    Matches `thermal_hypnotic_ce` for all agents except remimazolam, which
    spares peripheral thermoregulatory vasoconstriction (Lee 2022b; Choi 2025)
    while suppressing resting VO2 and VCO2 similarly to propofol at surgical
    anesthetic depth (Yarimizu 2026: VO2 -17.4% vs -17.6%, P=0.47; VCO2 -31.2%
    vs -26.1%, P=0.59).
    """
    return _thermal_and_metabolic_hypnotic_ce(engine)[1]


def thermal_mac(engine: SimulationEngine) -> float:
    """Thermoregulatory MAC equivalent (N2O impairs thermoregulation half as much as sevoflurane)."""
    state = engine.state
    return max(0.0, state.mac_sevo) + 0.5 * max(0.0, state.mac_n2o)


def _effective_phase2_fade(engine: SimulationEngine) -> float:
    """Phase II succinylcholine TOF fraction, including neostigmine antagonism once Phase I clears (Donati and Bevan 1985)."""
    exposure = engine._pk_succinylcholine.phase2_exposure
    if exposure <= 32.0:
        return 1.0
    neo_occ = engine.tof_pd._neostigmine_occupancy()
    if neo_occ > 0.0:
        # Donati and Bevan 1985: neostigmine antagonizes established Phase II block once
        # circulating Phase I succinylcholine has washed out; high circulating sux still prolongs block.
        sux_washout = clamp01((0.15 - max(0.0, engine.state.succinylcholine_ce)) / 0.12)
        if sux_washout > 0.0:
            exposure = exposure / (1.0 + 2.2 * neo_occ * sux_washout)
    return succinylcholine_phase2_tof_fraction(exposure) if exposure > 32.0 else 1.0


def is_cpb_isolated(engine: SimulationEngine, flow_override: float | None = None) -> bool:
    """Whether CPB is clamped off with zero pump flow and zero venous drainage."""
    ecmo = engine.extracorporeal
    if not ecmo.is_cpb:
        return False
    flow = ecmo.state.blood_flow_l_min if flow_override is None else flow_override
    return (
        ecmo.state.venous_clamp_open <= 1e-9
        and flow <= 1e-6
        and ecmo.state.venous_drainage_l_min <= 1e-6
    )


def cpb_open_drainage_state(
    engine: SimulationEngine,
    art_flow_l_min: float,
    ven_drain_l_min: float | None,
) -> tuple[bool, float]:
    """Return (cpb_open_drainage, cpb_reservoir_ml) smoothly across flow and clamp transitions."""
    ecmo = engine.extracorporeal
    if not ecmo.is_cpb:
        return False, 0.0
    ven_drain = max(0.0, float(ven_drain_l_min or 0.0))
    art_flow = max(0.0, float(art_flow_l_min))
    comm = clamp01(max(ecmo.state.venous_clamp_open, art_flow / 0.25, ven_drain / 0.25))
    open_drainage = comm > 0.0
    # Exclude unmixed reservoir-side pending additions already omitted from extracorporeal_volume_ml
    # so zero-flow reservoir additions cannot create phantom circulating patient blood volume.
    pending_added_ml = sum(
        vol for vol, _, _, _, src in engine._pending_cpb_reservoir_fluids if src != "tubing_prime"
    )
    effective_res_ml = max(0.0, float(ecmo.state.reservoir_volume_ml) - pending_added_ml)
    reservoir_ml = effective_res_ml * comm if open_drainage else 0.0
    return open_drainage, reservoir_ml


def blood_viscosity_ratio(engine: SimulationEngine) -> float:
    """Relative blood viscosity from hematocrit and core temperature."""
    return math.exp(2.2 * (engine.hemo.get_hematocrit() - 0.41)) * (
        1.0 + 0.025 * max(0.0, 37.0 - engine.state.temp_c)
    )


def has_regional_arterial_blood(engine: SimulationEngine) -> bool:
    """Whether upper/lower/coronary arterial blood differs from systemic lung blood."""
    return bool(engine.extracorporeal.is_arterial_support or engine.resp.has_regional_arterial_pools)


def effective_upper_sao2(engine: SimulationEngine) -> float:
    """Upper-body SaO2 when regional arterial pools are active, otherwise systemic SaO2."""
    state = engine.state
    return float(state.upper_sao2 if has_regional_arterial_blood(engine) else state.sao2)


def regional_arterial_blood(
    engine: SimulationEngine,
    bed: str = "upper",
    *,
    include_cardioplegia: bool = False,
) -> RegionalArterialBlood:
    """Return gases and composition for 'upper', 'lower', or 'coronary' arterial blood."""
    ecmo = engine.extracorporeal
    art_hb = float(engine.resp._arterial_hb)
    art_methb = float(engine.methemoglobin.arterial_methb_fraction)
    if (
        include_cardioplegia
        and bed == "coronary"
        and ecmo.is_cpb
        and ecmo.state.aortic_cross_clamp
        and ecmo.state.cardioplegia_active_infusion
        and not ecmo.cardioplegia.infusion_stalled
    ):
        rec = ecmo.cardioplegia.recipe(ecmo.cardioplegia.protocol, ecmo.cardioplegia.phase)
        st = ecmo.state
        return RegionalArterialBlood(
            sao2_pct=float(st.post_oxy_so2),
            pao2_invivo=float(st.post_oxy_po2),
            paco2_37=float(st.coronary_paco2_37),
            ph_37=float(st.coronary_ph_37),
            hb_g_dl=float(engine.hemo.hb_conc) * (1.0 - rec.crystalloid_fraction),
            methb_fraction=float(engine.methemoglobin.methb_fraction),
            is_cardioplegia=True,
        )
    sao2, pao2, paco2_37, ph_37 = regional_arterial_gases(engine, bed)
    has_pools = engine.resp.has_regional_arterial_pools
    if has_pools and bed in ("upper", "lower", "coronary"):
        reg_comp = engine.resp.regional_arterial_composition(bed)
        if reg_comp is not None:
            art_hb, art_methb = float(reg_comp[0]), float(reg_comp[1])
    return RegionalArterialBlood(
        sao2_pct=sao2,
        pao2_invivo=pao2,
        paco2_37=paco2_37,
        ph_37=ph_37,
        hb_g_dl=art_hb,
        methb_fraction=art_methb,
        is_cardioplegia=False,
    )


def arterial_ph_and_ica(engine: SimulationEngine, bed: str = "upper") -> tuple[float, float]:
    """Return (arterial pH at 37 C, arterial ionized calcium mmol/L) for the requested bed."""
    ph = float(regional_arterial_gases(engine, bed)[3])
    return ph, engine.hemo.fluids.arterial_ionized_calcium(ph)


def regional_arterial_gases(
    engine: SimulationEngine, bed: str = "upper",
) -> tuple[float, float, float, float]:
    """Return (sao2_pct, pao2_invivo, paco2_37, ph_37) for 'upper', 'lower', or 'coronary' bed."""
    ecmo = engine.extracorporeal
    if ecmo.is_arterial_support:
        st = ecmo.state
        if bed == "coronary":
            return (
                float(st.coronary_sao2),
                float(st.coronary_pao2),
                float(st.coronary_paco2_37),
                float(st.coronary_ph_37),
            )
        if bed == "lower":
            return (
                float(st.lower_body_sao2),
                float(st.lower_body_pao2),
                float(st.lower_body_paco2_37),
                float(st.lower_body_ph_37),
            )
        return (
            float(st.upper_body_sao2),
            float(st.upper_body_pao2),
            float(st.upper_body_paco2_37),
            float(st.upper_body_ph_37),
        )
    if engine.resp.has_regional_arterial_pools:
        if bed == "coronary":
            return engine.resp.coronary_arterial_gases
        if bed == "lower":
            return engine.resp.lower_arterial_gases
        return engine.resp.upper_arterial_gases
    r = engine.resp.state
    return (float(r.sao2), float(r.p_arterial_o2), float(r.pa_co2_37), float(r.ph_37))


def effective_myocardial_temp_c(engine: SimulationEngine) -> float:
    """Active myocardial temperature (°C), preserving cold cardioplegia rewarming after CPB stop."""
    ecmo = engine.extracorporeal
    core_t = float(engine.state.temp_c)
    cpg = ecmo.cardioplegia
    if ecmo.is_cpb:
        myo_t = float(ecmo.state.myocardial_temp_c)
        if (
            ecmo.state.aortic_cross_clamp
            or ecmo.state.cardioplegia_arrest
            or cpg.dose_count > 0
            or abs(myo_t - core_t) > 0.05
        ):
            return myo_t
        return core_t
    if cpg.myocardial_temp_tracked and abs(cpg.myocardial_temp_c - core_t) > 0.05:
        return float(cpg.myocardial_temp_c)
    return core_t


def arterial_perfusion_thresholds(engine: SimulationEngine) -> tuple[float, float]:
    """Minimum arterial mechanical flow (L/min) and MAP (mmHg), tapering smoothly under hypothermia."""
    hypo_w = clamp01((28.0 - engine.state.temp_c) / 6.0)
    min_flow = max(1.0, 0.25 * engine.hemo.normal_base_co_l_min) * (1.0 - 0.40 * hypo_w)
    min_map = 25.0 - 5.0 * hypo_w
    return min_flow, min_map


def is_arterial_mechanical_perfusing(engine: SimulationEngine, hemo_state=None) -> bool:
    """Whether VA-ECMO or CPB arterial flow delivers adequate systemic perfusion."""
    ecmo = engine.extracorporeal
    if not ecmo.is_arterial_support:
        return False
    hemo_st = engine.hemo.state if hemo_state is None else hemo_state
    flow = max(0.0, float(hemo_st.pump_flow))
    min_flow, min_map = arterial_perfusion_thresholds(engine)
    return flow >= min_flow and max(hemo_st.perfusion_map, hemo_st.map) >= min_map


def has_active_cardiac_crisis(engine: SimulationEngine) -> bool:
    """Whether an active physiological crisis is currently stressing cardiac rhythm."""
    hemo = engine.hemo
    return (
        engine.toxicity.cardiac_stress > 0.05
        or engine.toxicity.conduction_block > 0.05
        or engine.malignant_hyperthermia.severity > 0.05
        or engine.sepsis.severity > 0.10
        or engine.anaphylaxis.severity > 0.10
        or engine.pneumothorax.pleural_pressure_mmhg > 5.0
        or engine.tamponade.pericardial_pressure_mmhg > 8.0
        or engine.embolism.pe_obstruction > 0.10
        or engine.embolism.vae_air_ml > 5.0
        or engine.coagulation.reaction_severity > 0.10
        or engine.neuraxial.sensory_level >= 22.0
        or hemo.hyperkalemia_arrhythmia > 0.10
        or hemo.hyperkalemia_block > 0.10
        or hemo.magnesium_block > 0.10
    )


def _skeletal_muscle_volatile_mac(v_pk: VolatilePK, default_mac: float, temp_c: float) -> float:
    """Skeletal-muscle volatile MAC, accounting for VA-ECMO regional blood (13% upper / 87% lower)."""
    st = v_pk.state
    if abs(st.p_art_upper - st.p_art_lower) <= 1e-9:
        return default_mac
    p_art_mus = 0.13 * st.p_art_upper + 0.87 * st.p_art_lower
    return (p_art_mus * 100.0) / v_pk.mac_at_temp(temp_c)


def skeletal_muscle_sevo_mac(engine: SimulationEngine, *, include_brain_max: bool = False) -> float:
    """Skeletal-muscle sevoflurane exposure (age/temp MAC), accounting for VA-ECMO regional blood."""
    mac_mus = _skeletal_muscle_volatile_mac(engine.pk_sevo, engine.state.mac_sevo, engine.state.temp_c)
    return max(engine.state.mac_sevo, mac_mus) if include_brain_max else mac_mus


def skeletal_muscle_compartment_sevo_mac(engine: SimulationEngine) -> float:
    """Tissue skeletal-muscle sevoflurane compartment MAC (p_mus), tracking wash-in/wash-out lag for MH."""
    p_mus = max(0.0, float(engine.pk_sevo.state.p_mus))
    return (p_mus * 100.0) / engine.pk_sevo.mac_at_temp(engine.state.temp_c)


def skeletal_muscle_n2o_mac(engine: SimulationEngine) -> float:
    """Skeletal-muscle N2O exposure (age/temp MAC), accounting for VA-ECMO regional blood."""
    return _skeletal_muscle_volatile_mac(engine.pk_n2o, engine.state.mac_n2o, engine.state.temp_c)


def nmba_twitch_fraction(engine: SimulationEngine) -> float:
    """Remaining peripheral T1 twitch fraction from neuromuscular blockers alone."""
    s = engine.state
    ce_t1 = engine.tof_pd.ce_t1
    mus_sevo = engine.tof_pd.nmj_mac_sevo
    mus_n2o = engine.tof_pd.nmj_mac_n2o
    roc_t1 = (
        1.0 - engine.tof_pd.twitch_block(ce_t1, mus_sevo, mus_n2o, sux_ce=s.succinylcholine_ce)
        if (ce_t1 > 1e-9 or engine.tof_pd.neostigmine_ce > 1e-9)
        else 1.0
    )
    sux_t1 = (
        succinylcholine_twitch_fraction(s.succinylcholine_ce, roc_ce=ce_t1)
        if s.succinylcholine_ce > 0.0
        else 1.0
    )
    phase2_fade = _effective_phase2_fade(engine)
    phase2_t1 = phase2_fade ** (1.0 / TOF_FADE_EXPONENT) if phase2_fade < 1.0 else 1.0
    return roc_t1 * sux_t1 * phase2_t1


def succinylcholine_central_ce(engine: SimulationEngine) -> float:
    """Central/laryngeal succinylcholine effect-site concentration, falling back to peripheral Ce."""
    sux_state = engine._pk_succinylcholine.state
    return (
        sux_state.ce_central
        if (sux_state.ce_central > 0.0 or sux_state.c1 > 0.0)
        else sux_state.ce
    )


def _central_nmba_components(engine: SimulationEngine) -> tuple[float, float, float]:
    """Return (effective central rocuronium Ce, succinylcholine central strength, phase-II central strength)."""
    state = engine.state
    ce_central = engine.tof_pd.ce_central
    ce_roc_eff = (
        ce_central / engine.tof_pd.potentiation_factor(
            state.mac_sevo, state.mac_n2o, twitch=True, peripheral=False,
        )
        if ce_central > 0.0
        else 0.0
    )
    sux_ce = succinylcholine_central_ce(engine)
    sux_strength = (
        succinylcholine_twitch_fraction(
            sux_ce, central=True, roc_ce=ce_central, roc_ec50=engine.resp.c50_nmba,
        )
        if sux_ce > 0.0
        else 1.0
    )
    phase2_fade = _effective_phase2_fade(engine)
    phase2_central = phase2_fade ** 0.35 if phase2_fade < 1.0 else 1.0
    return ce_roc_eff, sux_strength, phase2_central


def central_muscle_strength(engine: SimulationEngine, *, include_magnesium: bool = True) -> float:
    """Remaining central respiratory/airway strength after neuromuscular blockers and hypermagnesemia."""
    state = engine.state
    ce_roc_eff, sux_strength, phase2_central = _central_nmba_components(engine)
    roc_strength = (
        clamp01(1.0 - engine.resp.central_nmba_block(ce_roc_eff, state.mac_sevo, state.mac_n2o))
        if ce_roc_eff > 0.0
        else 1.0
    )
    mg_strength = magnesium_muscle_strength(engine.hemo.effective_magnesium) if include_magnesium else 1.0
    return roc_strength * sux_strength * phase2_central * mg_strength


def cardiovascular_hypnotic_ce(engine: SimulationEngine) -> float:
    """Propofol-equivalent Ce (mcg/mL) at the steady BIS site without EEG ceilings or BIS age scaling."""
    exp = hypnotic_exposure(engine)
    if exp.cardio_hypnotic_ce is not None:
        return exp.cardio_hypnotic_ce
    val = float(hypnotic_equivalent(
        exp.cardio_propofol_ce, exp.eto_ce, exp.midaz_ce, engine.midazolam_c50,
        ce_remimazolam=exp.remim_ce, remimazolam_c50=engine.remimazolam_c50,
    ))
    exp.cardio_hypnotic_ce = val
    return val


def cardiovascular_propofol_ce(engine: SimulationEngine) -> float:
    """Propofol Ce (mcg/mL) at the steady BIS site for cardiovascular stimulus attenuation.

    Excludes etomidate and midazolam, which neither blunt sympathetic pressor
    responses alone nor potentiate opioid or volatile MAC-BAR suppression
    (Samuelson 1981; Stockham 1988; No 2015; Jiang 2023; Hao 2025), and extends
    that benzodiazepine exclusion to remimazolam (Takaki 2024 measured equivalent
    post-intubation MAP under sevoflurane + remifentanil; Wei 2023 measured
    remimazolam intubation blunting with dexmedetomidine/sufentanil).
    Preserves direct test overrides of state.hypnotic_ce.
    """
    return hypnotic_exposure(engine).cardio_propofol_ce


def stimulus_response_fractions(engine: SimulationEngine, intensity: float) -> tuple[float, float, float]:
    """Pressure, HR, and cortical BIS-arousal stimulus fractions after drugs.

    The fractions are calibrated at steady propofol and sevoflurane exposures, so
    propofol enters at its BIS effect site (excluding etomidate, midazolam, and remimazolam) and
    sevoflurane enters at its slower cardiovascular effect site (``hemo.ce_sevo``).
    Early after induction, the faster clinical-response propofol site and
    alveolar/VRG sevoflurane rise well ahead of cardiovascular equilibration and
    would otherwise block the intubation response.
    """
    state = engine.state
    nal_dr = naloxone_dose_ratio(engine)
    inv_dr = 1.0 / nal_dr if nal_dr > 1.0 else 1.0
    opioid_eq = opioid_equivalent(
        engine._pk_remi.state.ce * inv_dr,
        0.0,
        state.morphine_ce * inv_dr,
        state.hydromorphone_ce * inv_dr,
    )
    fent_ce = state.fentanyl_ce * inv_dr
    return engine.response.stimulus_response_fractions(
        cardiovascular_propofol_ce(engine),
        opioid_eq,
        mac_sevo=engine.hemo.ce_sevo, mac_n2o=state.mac_n2o,
        ce_ketamine=state.ketamine_ce, ce_lidocaine=state.lidocaine_ce,
        intensity=intensity, ce_fentanyl=fent_ce,
        magnesium_mmol_l=engine.hemo.effective_magnesium,
        ce_dex=engine._pk_dexmedetomidine.state.ce_cv,
    )


def cardiovascular_response_fractions(engine: SimulationEngine, intensity: float) -> tuple[float, float]:
    """Pressure and HR stimulus fractions, separate from movement and EEG arousal."""
    p, h, _ = stimulus_response_fractions(engine, intensity)
    return p, h


def sync_pk_state(
    engine: SimulationEngine,
    *,
    active_indices: list[int] | None = None,
    live_step: bool = False,
) -> None:
    """Synchronize PK concentrations from subsystem states to public state."""
    state = engine.state
    synced = engine._pk_synced
    sync_indexed = engine._pk_sync_indexed
    if active_indices is None:
        to_sync: object = range(len(sync_indexed))
    elif not active_indices and not synced:
        to_sync = ()
    elif not synced:
        to_sync = active_indices
    elif not active_indices:
        to_sync = tuple(synced)
    elif all(idx in active_indices for idx in synced):
        to_sync = active_indices
    else:
        to_sync = (*active_indices, *(idx for idx in tuple(synced) if idx not in active_indices))
    for idx in to_sync:  # type: ignore[attr-defined]
        _, model, ce_field, cp_field = sync_indexed[idx]
        pk_state = model.state
        ce_val = pk_state.ce
        cp_val = pk_state.c1
        if ce_val or cp_val:
            if ce_field is not None:
                setattr(state, ce_field, float(ce_val))
            if cp_field is not None:
                setattr(state, cp_field, float(cp_val))
            if idx not in synced:
                synced.add(idx)
        elif idx in synced:
            if ce_field is not None and getattr(state, ce_field):
                setattr(state, ce_field, 0.0)
            if cp_field is not None and getattr(state, cp_field):
                setattr(state, cp_field, 0.0)
            synced.discard(idx)
    tof_pd = engine.tof_pd
    tof_pd.neostigmine_ce = engine._pk_neostigmine.state.ce_nmj
    state.roc_ce = tof_pd.ce
    roc_pk = engine._pk_roc
    roc_c1 = roc_pk.state.c1
    state.roc_cp = (
        roc_c1 + tof_pd.bound_rocuronium(roc_pk.v1)
        if tof_pd.complex.state.c1 > 0.0
        else roc_c1
    )
    coag_state = engine.coagulation.state
    state.heparin_u_ml = coag_state.heparin_u_ml
    state.protamine_ug_ml = coag_state.protamine_ug_ml
    state.protamine_reaction = coag_state.protamine_reaction_active
    if not live_step:
        state.act_s = coag_state.act_s
        state.fibrinogen_g_l = coag_state.fibrinogen_g_l
        state.platelets_10e9_l = coag_state.platelets_10e9_l
        state.inr = coag_state.inr
        state.insulin_mu_l = engine.glucose.state.insulin_mu_l
    morphine_pk = engine._pk_morphine
    m6g_excess = morphine_pk.m6g_excess_ce
    if m6g_excess > 0.0:
        state.morphine_ce = morphine_pk.state.ce + m6g_excess
    elif state.morphine_ce != morphine_pk.state.ce:
        state.morphine_ce = morphine_pk.state.ce
    nal_dr = naloxone_dose_ratio(engine)
    inv_dr = 1.0 / nal_dr if nal_dr > 1.0 else 1.0
    remi_state = engine._pk_remi.state
    state.opioid_ce = opioid_equivalent(
        remi_state.ce * inv_dr,
        state.fentanyl_ce * inv_dr,
        state.morphine_ce * inv_dr,
        state.hydromorphone_ce * inv_dr,
    )
    state.opioid_cp = opioid_equivalent(
        remi_state.c1 * inv_dr,
        state.fentanyl_cp * inv_dr,
        state.morphine_cp * inv_dr,
        state.hydromorphone_cp * inv_dr,
    )
    if not (
        live_step
        and state.roc_ce <= 1e-9
        and tof_pd.ce_t1 <= 1e-9
        and tof_pd.neostigmine_ce <= 1e-9
        and state.succinylcholine_ce <= 0.0
        and state.dantrolene_ce <= 0.0
        and engine._pk_succinylcholine.phase2_exposure <= 32.0
        and engine.hemo.effective_magnesium == tof_pd.effective_magnesium_mmol_l
        and state.nicardipine_ce == tof_pd.nicardipine_ce
        and state.tof == 100.0
        and state.twitch == 100.0
    ):
        sync_neuromuscular_state(engine)
    prop_state = engine._pk_propofol.state
    prop_ce = prop_state.ce
    prop_resp = prop_state.ce_response
    eto_ce = engine._pk_etomidate.state.ce
    midaz_raw = engine._pk_midazolam.state.ce
    pk_remim = engine._pk_remimazolam
    remim_st = pk_remim.state
    remim_raw = remim_st.ce
    remim_bis_raw = remim_st.ce_bis
    flum_ce = state.flumazenil_ce
    mb_ce = state.methylene_blue_ce
    remim_tol = (
        pk_remim.moaas_tolerance_factor
        if (remim_raw > 0.0 or state.remimazolam_ce > 0.0)
        else 1.0
    )
    remim_bis_tol = pk_remim.bis_tolerance_factor if remim_bis_raw > 0.0 else 1.0
    if midaz_raw <= 0.0:
        midaz_ce = 0.0
    elif flum_ce > 0.0:
        midaz_ce = midaz_raw / (1.0 + flum_ce / FLUMAZENIL_KB_NG_ML)
    else:
        midaz_ce = midaz_raw
    flum_remim_dr = (1.0 + flum_ce / FLUMAZENIL_REMIMAZOLAM_KB_NG_ML) if flum_ce > 0.0 else 1.0
    if remim_raw <= 0.0:
        remim_ce = 0.0
    else:
        denom = remim_tol * flum_remim_dr
        remim_ce = remim_raw / denom if denom > 1.0 else remim_raw
    if remim_bis_raw <= 0.0:
        remim_bis = 0.0
    else:
        denom_bis = remim_bis_tol * flum_remim_dr
        remim_bis = remim_bis_raw / denom_bis if denom_bis > 1.0 else remim_bis_raw
    if eto_ce <= 0.0 and midaz_ce <= 0.0 and remim_ce <= 0.0 and remim_bis <= 0.0:
        state.hypnotic_ce = prop_ce if prop_ce > 0.0 else 0.0
        state.hypnotic_response_ce = prop_resp if prop_resp > 0.0 else 0.0
    else:
        state.hypnotic_ce = _expected_bis_hypnotic_ce(engine, prop_ce, eto_ce, midaz_ce, remim_bis)
        state.hypnotic_response_ce = hypnotic_equivalent(
            prop_resp, eto_ce, midaz_ce, engine.midazolam_c50, engine.response.noxious_age_factor,
            noxious=True, ce_remimazolam=remim_ce, remimazolam_c50=engine.remimazolam_c50,
        )
    exp_key = (
        prop_ce, prop_resp, eto_ce, midaz_raw, remim_raw, remim_bis_raw,
        remim_tol, remim_bis_tol, flum_ce, mb_ce,
        state.hypnotic_ce, state.hypnotic_response_ce, state.mac_sevo,
    )
    cached_exp = engine._hypnotic_exposure
    if cached_exp is None or cached_exp.key != exp_key:
        engine._hypnotic_exposure = _build_hypnotic_exposure(
            engine,
            key=exp_key,
            prop_ce=prop_ce,
            prop_resp=prop_resp,
            eto_ce=eto_ce,
            midaz_raw=midaz_raw,
            remim_raw=remim_raw,
            remim_bis_raw=remim_bis_raw,
            remim_tol=remim_tol,
            remim_bis_tol=remim_bis_tol,
            flum_ce=flum_ce,
            mb_ce=mb_ce,
            hyp_ce=state.hypnotic_ce,
            hyp_resp_ce=state.hypnotic_response_ce,
            sevo_val=state.mac_sevo,
            midaz_ce=midaz_ce,
            remim_ce=remim_ce,
            remim_bis_ce=remim_bis,
            expected_bis=state.hypnotic_ce,
            expected_iv=state.hypnotic_response_ce,
        )


def sync_neuromuscular_state(engine: SimulationEngine) -> None:
    """Project TOF % and T1 height %; T1 also includes non-fading phase I succinylcholine, dantrolene, and Mg2+ depression."""
    s = engine.state
    tof_pd = engine.tof_pd
    eff_mg = engine.hemo.effective_magnesium
    tof_pd.effective_magnesium_mmol_l = eff_mg
    tof_pd.nicardipine_ce = s.nicardipine_ce
    tof_pd.arterial_ph = engine.resp.state.ph
    phase2_fade = _effective_phase2_fade(engine)
    muscle_sevo = tof_pd.nmj_mac_sevo
    muscle_n2o = tof_pd.nmj_mac_n2o
    neo_ce = tof_pd.neostigmine_ce
    roc_tof = (
        tof_pd.compute_tof_from_ce(
            s.roc_ce, muscle_sevo, muscle_n2o, sux_ce=s.succinylcholine_ce,
        )
        if (s.roc_ce > 1e-9 or neo_ce > 1e-9)
        else 100.0
    )
    s.tof = roc_tof * phase2_fade
    ce_t1 = tof_pd.ce_t1
    roc_t1 = (
        1.0 - tof_pd.twitch_block(
            ce_t1, muscle_sevo, muscle_n2o, sux_ce=s.succinylcholine_ce,
        )
        if (ce_t1 > 1e-9 or neo_ce > 1e-9)
        else 1.0
    )
    sux_t1 = (
        succinylcholine_twitch_fraction(s.succinylcholine_ce, roc_ce=ce_t1)
        if s.succinylcholine_ce > 0.0
        else 1.0
    )
    phase2_t1 = phase2_fade ** (1.0 / TOF_FADE_EXPONENT) if phase2_fade < 1.0 else 1.0
    dant_t1 = dantrolene_twitch_fraction(s.dantrolene_ce) if s.dantrolene_ce > 0.0 else 1.0
    mg_t1 = magnesium_muscle_strength(eff_mg)
    s.twitch = 100.0 * roc_t1 * sux_t1 * phase2_t1 * dant_t1 * mg_t1


def sync_gas_supply(engine: SimulationEngine) -> None:
    """Copy medical gas supply gauge pressures, cylinder reserves, and drive gas into SimulationState."""
    state = engine.state
    gs = engine.circuit.gas_supply
    o2 = gs.o2
    air = gs.air
    n2o = gs.n2o
    state.o2_pipeline_psig = o2.effective_pipeline_psig
    state.air_pipeline_psig = air.effective_pipeline_psig
    state.n2o_pipeline_psig = n2o.effective_pipeline_psig
    state.o2_cylinder_psig = o2.cylinder_pressure_psig
    state.air_cylinder_psig = air.cylinder_pressure_psig
    state.n2o_cylinder_psig = n2o.cylinder_pressure_psig
    state.o2_cylinder_l = o2.cylinder_volume_l
    state.vent_drive_gas_l_min = gs.last_drive_gas_l_min


def sync_inspired_gas(engine: SimulationEngine) -> tuple[float, float]:
    """Project inspired gas at the circuit analyzer and return tracheal (Fi sevo, Fi N2O) as fractions."""
    state = engine.state
    sync_gas_supply(engine)
    fio2, fi_sevo, fi_n2o, _ = inspired_gas_mixture(engine)
    if is_esophageal_intubation(engine):
        # The machine's inspiratory-limb gas analyzer samples circuit gas even when
        # the ETT is in the esophagus, while the lungs still receive room air (0.21).
        comp = engine.circuit.composition
        state.fio2 = comp.fio2
        state.fi_sevo = comp.fi_agent * 100.0
        state.fi_n2o = comp.fin2o * 100.0
    else:
        state.fio2 = fio2
        state.fi_sevo = fi_sevo * 100.0
        state.fi_n2o = fi_n2o * 100.0
    return fi_sevo, fi_n2o


def sync_inhaled_agents(engine: SimulationEngine) -> None:
    """Project end-tidal and brain MAC values for sevoflurane and nitrous oxide."""
    state = engine.state
    sevo, n2o = engine.pk_sevo.state, engine.pk_n2o.state
    if (
        sevo.mac == 0.0
        and n2o.mac == 0.0
        and sevo.p_alv == 0.0
        and sevo.p_ds == 0.0
        and n2o.p_alv == 0.0
        and n2o.p_ds == 0.0
    ):
        sevo.p_et = 0.0
        n2o.p_et = 0.0
        state.mac_sevo = state.mac_n2o = state.mac = 0.0
        state.et_sevo = state.et_n2o = state.et_mac = 0.0
        return
    state.mac_sevo = sevo.mac
    state.mac_n2o = n2o.mac
    state.mac = sevo.mac + n2o.mac
    alv_ds = clamp(engine.resp.alveolar_deadspace_fraction, 0.0, 0.95)
    et_sevo_frac = clamp01((1.0 - alv_ds) * sevo.p_alv + alv_ds * sevo.p_ds)
    et_n2o_frac = clamp01((1.0 - alv_ds) * n2o.p_alv + alv_ds * n2o.p_ds)
    sevo.p_et = et_sevo_frac
    n2o.p_et = et_n2o_frac
    if capno_sampling_connected(engine) and not is_esophageal_intubation(engine):
        et_scale = (
            clamp01((effective_mask_seal(engine) - 0.05) / 0.10)
            if state.airway_mode == AirwayType.MASK
            else 1.0
        )
        state.et_sevo = et_sevo_frac * 100.0 * et_scale
        state.et_n2o = et_n2o_frac * 100.0 * et_scale
        state.et_mac = (
            state.et_sevo / engine.pk_sevo.mac_age_monitor
            + state.et_n2o / engine.pk_n2o.mac_age_monitor
        )
    else:
        state.et_sevo = state.et_n2o = state.et_mac = 0.0


def displayed_rr(engine: SimulationEngine) -> float:
    """Monitor RR (breaths/min): capnography when valid, else thoracic impedance."""
    s = engine.state
    if s.etco2_signal_valid:
        return float(s.rr)
    if assisted_positive_pressure(engine) and not is_esophageal_intubation(engine):
        return float(s.rr)
    return float(engine.resp.state.effort_rr)


def arterial_static_pressure(hemo_state: HemoState) -> float:
    """Non-pulsatile arterial pressure floor (mmHg), continuous across low mechanical pump flow."""
    if hemo_state.pump_flow > 0.0:
        p_perf = clamp(hemo_state.pump_flow * hemo_state.svr, 0.0, 300.0)
        vp = max(0.0, float(hemo_state.venous_pressure))
        p_lumen = clamp(
            vp + (p_perf * p_perf) / (p_perf + vp) if (p_perf + vp) > 0.0 else 0.0,
            vp,
            300.0,
        )
        return float(max(p_lumen, hemo_state.nonpulsatile_map))
    return float(hemo_state.venous_pressure)


def arterial_transducer_offset_mmhg(engine: SimulationEngine) -> float:
    """Hydrostatic pressure subtracted by arterial transducer zeroing (mmHg)."""
    if engine.config.arterial_transducer_level == "brain":
        return float(engine.hemo.head_hydrostatic_offset_mmhg)
    return 0.0


def apply_arterial_transducer_offset(
    state: SimulationState,
    art_reading: ArterialPressureSample,
    transducer_offset_mmhg: float,
) -> None:
    """Project arterial catheter readings into state with optional hydrostatic transducer offset."""
    state.arterial_transducer_offset_mmhg = (
        float(transducer_offset_mmhg)
        if math.isfinite(transducer_offset_mmhg)
        else 0.0
    )
    if transducer_offset_mmhg != 0.0 and math.isfinite(transducer_offset_mmhg):
        state.art_pressure = max(0.0, float(art_reading.pressure) - transducer_offset_mmhg)
        state.art_sbp = (
            max(0.0, float(art_reading.systolic) - transducer_offset_mmhg)
            if math.isfinite(art_reading.systolic)
            else float(art_reading.systolic)
        )
        state.art_dbp = (
            max(0.0, float(art_reading.diastolic) - transducer_offset_mmhg)
            if math.isfinite(art_reading.diastolic)
            else float(art_reading.diastolic)
        )
        state.art_map = max(0.0, float(art_reading.mean) - transducer_offset_mmhg)
    else:
        state.art_pressure = float(art_reading.pressure)
        state.art_sbp = float(art_reading.systolic)
        state.art_dbp = float(art_reading.diastolic)
        state.art_map = float(art_reading.mean)


def project_arterial(
    state: SimulationState,
    arterial_sample: ArterialPressureSample,
    art_reading: ArterialPressureSample,
    *,
    transducer_offset_mmhg: float = 0.0,
) -> None:
    """Copy the ideal pulse landmarks and the catheter reading into the public snapshot."""
    state.sbp = float(arterial_sample.systolic)
    state.dbp = float(arterial_sample.diastolic)
    if not state.chest_compressions and state.sbp == state.dbp and (state.pump_flow > 0.0 or state.co <= 0.0):
        # Non-pulsatile mechanical pump flow or zero-flow arrest: preserve monotonic
        # hemodynamic MAP while the catheter channel tracks Windkessel runoff.
        state.sbp = state.dbp = state.map
    else:
        state.sbp = max(state.sbp, state.map)
        state.dbp = min(state.dbp, state.map)
    apply_arterial_transducer_offset(state, art_reading, transducer_offset_mmhg)


def cached_st_analyzable_scale(
    engine: SimulationEngine,
    hemo_state: HemoState,
    sodium_block: float | None = None,
) -> float:
    """Return st_analyzable_scale for the current conduction/rhythm state."""
    hemo = engine.hemo
    sb = engine.toxicity.conduction_block if sodium_block is None else sodium_block
    return st_analyzable_scale(
        hemo_state.rhythm_type,
        hemo.coronary.energy_failure,
        sb,
        hemo.hyperkalemia_block,
        hemo.magnesium_block,
        paced_wide_qrs=hemo_state.paced_capture and hemo_state.paced_mode != "aai",
        adenosine_av_block=hemo.adenosine_av_block,
        hr=hemo_state.hr,
    )


def project_coronary_state(engine: SimulationEngine, hemo_state: HemoState) -> None:
    """Copy coronary ischemia, supply-demand ratio, and ST depression into public state."""
    state = engine.state
    coronary = engine.hemo.coronary
    state.myocardial_ischemia = float(coronary.ischemia)
    state.coronary_supply_demand_ratio = float(coronary.supply_demand_ratio)
    state.st_depression_mv = coronary.st_depression_mv * cached_st_analyzable_scale(
        engine, hemo_state, sodium_block=engine.hemo.sodium_block,
    )


def project_arterial_chemistry(engine: SimulationEngine, *, upper_ica: float | None = None) -> None:
    """Copy arterial electrolytes, chemistry, glucose, MetHb, insulin, and lactate into public state."""
    state = engine.state
    fluids = engine.hemo.fluids
    state.lactate = float(engine.lactate.arterial_concentration)
    state.sodium = float(fluids.arterial_sodium)
    state.potassium = float(fluids.arterial_potassium)
    state.chloride = float(fluids.arterial_chloride)
    if upper_ica is not None:
        state.ionized_calcium = float(upper_ica)
    else:
        _, state.ionized_calcium = arterial_ph_and_ica(engine, "upper")
    state.magnesium = float(fluids.arterial_magnesium)
    state.glucose = float(engine.glucose.arterial_glucose_mg_dl)
    state.albumin_g_l = float(fluids.arterial_plasma_albumin_g_l)
    state.phosphate = float(fluids.arterial_phosphate)
    state.methb_pct = float(100.0 * engine.methemoglobin.arterial_methb_fraction)
    state.insulin_mu_l = float(engine.glucose.state.insulin_mu_l)


def project_neuraxial(engine: SimulationEngine) -> None:
    """Copy active neuraxial block levels and epidural catheter state into public state."""
    state = engine.state
    nx = engine.neuraxial
    state.neuraxial_sensory_level = float(nx.sensory_level)
    state.neuraxial_sensory_label = str(nx.sensory_label)
    state.neuraxial_bromage = int(nx.bromage_score)
    state.epidural_catheter = bool(nx.epidural_catheter)
    state.epidural_infusion_ml_hr = float(nx.epidural_infusion_ml_hr)


def project_one_lung(engine: SimulationEngine) -> None:
    """Copy ETT depth and one-lung isolation telemetry into public state."""
    state = engine.state
    ol = engine.one_lung
    state.ett_depth_cm = float(ol.ett_depth_cm)
    state.ett_tip_to_carina_cm = float(ol.ett_tip_to_carina_cm)
    state.lung_isolation_mode = ol.lung_isolation_mode
    state.isolated_lung = ol.isolated_lung
    state.nondep_cpap_cmh2o = float(ol.delivered_nondep_cpap_cmh2o)
    state.olv_shunt_fraction = float(ol.olv_shunt_fraction)


def project_tamponade(engine: SimulationEngine) -> None:
    """Copy pericardial effusion and tamponade hemodynamic telemetry into public state."""
    state = engine.state
    tamp = engine.tamponade
    state.pericardial_volume_ml = float(tamp.effusion_ml)
    state.pericardial_pressure_mmhg = float(tamp.pericardial_pressure_mmhg)
    state.pulsus_paradoxus_mmhg = float(tamp.pulsus_paradoxus_mmhg)


def sync_thermal_metabolism(engine: SimulationEngine) -> None:
    """Refresh thermal depth and combined metabolic multiplier from current drugs and crises."""
    therm_ce, met_ce = _thermal_and_metabolic_hypnotic_ce(engine)
    engine.thermal.update_depth(
        engine.state.temp_c,
        therm_ce,
        thermal_mac(engine),
        ce_dex=engine._pk_dexmedetomidine.state.ce_response,
        met_prop_ce=met_ce,
    )
    engine.thermal.metabolic_factor *= engine.toxicity.metabolic_factor
    engine.thermal.metabolic_factor += (
        engine.malignant_hyperthermia.excess_metabolism
        + 0.25 * engine.sepsis.severity
        + engine.opioid_toxicity.metabolic_factor_add
    )


def project_extracorporeal(engine: SimulationEngine) -> None:
    """Copy extracorporeal circuit summary telemetry into public SimulationState."""
    state = engine.state
    ecmo = engine.extracorporeal
    st = ecmo.state
    if ecmo.is_active:
        is_cpb = ecmo.is_cpb
        state.ecmo_mode = st.mode.value
        state.ecmo_flow = st.blood_flow_l_min
        state.ecmo_sweep = st.sweep_gas_l_min
        state.ecmo_recirculation = st.recirculation_fraction
        state.ecmo_o2_transfer = st.o2_transfer_ml_min
        state.ecmo_co2_removal = st.co2_removal_ml_min
        state.cpb_reservoir_ml = st.reservoir_volume_ml if is_cpb else 0.0
        state.cpb_cross_clamp = st.aortic_cross_clamp
        state.cpb_cardioplegia_protection = st.cardioplegia_protection if is_cpb else 0.0
        state.cpb_cs_pressure = st.coronary_sinus_pressure_mmhg if is_cpb else 0.0
    elif state.ecmo_mode != "none":
        state.ecmo_mode = "none"
        state.ecmo_flow = 0.0
        state.ecmo_sweep = 0.0
        state.ecmo_recirculation = 0.0
        state.ecmo_o2_transfer = 0.0
        state.ecmo_co2_removal = 0.0
        state.cpb_reservoir_ml = 0.0
        state.cpb_cross_clamp = False
        state.cpb_cardioplegia_protection = 0.0
        state.cpb_cs_pressure = 0.0
    state.cpb_myocardial_temp_c = effective_myocardial_temp_c(engine)
    state.post_cpb_vasoplegia = st.post_cpb_vasoplegia
    if ecmo.is_active and ecmo.is_arterial_support:
        state.upper_sao2 = st.upper_body_sao2
        state.lower_sao2 = st.lower_body_sao2
    elif engine.resp.has_regional_arterial_pools:
        state.upper_sao2 = engine.resp.upper_arterial_gases[0]
        state.lower_sao2 = engine.resp.lower_arterial_gases[0]
    else:
        state.upper_sao2 = state.sao2
        state.lower_sao2 = state.sao2


def project_hemodynamics(engine: SimulationEngine, hemo_state: HemoState) -> None:
    """Copy hemodynamic model state into the public snapshot."""
    state = engine.state
    hemo = engine.hemo
    total_colloid = hemo.total_colloid_in_ml
    blood_in_ml = hemo.total_blood_in_ml
    urine_out_ml = hemo.total_urine_out_ml
    blood_out_ml = hemo.total_blood_out_ml
    fluid_in_ml = hemo.total_crystalloid_in_ml + total_colloid
    state.map = hemo_state.map
    state.hr = hemo_state.hr
    state.sv = hemo_state.sv
    state.svr = hemo_state.svr
    state.co = hemo_state.co
    state.position = hemo.position
    state.intrinsic_co = hemo_state.intrinsic_co
    state.pulmonary_flow = hemo_state.pulmonary_flow
    state.pump_flow = hemo_state.pump_flow
    state.rhythm_type = hemo_state.rhythm_type
    state.chest_compressions = hemo_state.compressions
    state.cpr_rate = hemo.cpr_rate
    state.cpr_depth_cm = hemo.cpr_depth_cm
    state.cpr_recoil = hemo.cpr_recoil
    state.pacing_mode = engine.pacemaker.mode
    state.pacing_capture = hemo_state.paced_capture
    state.blood_volume = hemo.blood_volume
    hct_now = hemo.get_hematocrit()
    hemo_hb = hemo.hb_conc
    art_hb = engine.resp._arterial_hb
    # At normal perfusion, intravascular blood is well mixed so state.hb_g_dl matches
    # hemo.hb_conc without a one-step operator-splitting lag against state.blood_volume;
    # as flow falls toward zero-flow arrest, smoothly reveal the stagnant arterial pool.
    art_weight = clamp01(1.0 - max(0.0, hemo_state.co) / 0.5)
    if art_weight > 0.0 and abs(art_hb - hemo_hb) > 1e-6:
        disp_hb = hemo_hb + art_weight * (art_hb - hemo_hb)
        mchc = hemo_hb / hct_now if hct_now > 1e-6 else hemo.config.donor_mchc_g_dl
        state.hb_g_dl = disp_hb
        state.hct = clamp(disp_hb / max(1.0, mchc), 0.0, 0.85)
    else:
        state.hb_g_dl = hemo_hb
        state.hct = hct_now
    state.colloid_in_ml = total_colloid
    state.fluid_in_ml = fluid_in_ml
    state.blood_in_ml = blood_in_ml
    state.urine_out_ml = urine_out_ml
    state.blood_out_ml = blood_out_ml
    state.net_fluid_ml = fluid_in_ml + blood_in_ml - urine_out_ml - blood_out_ml
    state.lap = hemo_state.lap
    state.cvp = hemo_state.venous_pressure
    project_coronary_state(engine, hemo_state)
    state.lung_water = hemo.lung_water_ml_kg


def _project_respiratory_observables(engine: SimulationEngine, snapshot: PhysiologyStepState) -> None:
    """Copy respiratory fields shared by startup sync and runtime projection."""
    state = engine.state
    resp_state = snapshot.resp_state
    esophageal = is_esophageal_intubation(engine)
    sealed = circuit_connected(engine) and not esophageal
    state.rr = snapshot.rr_display
    state.vt = snapshot.vt_display_ml
    state.mv = snapshot.mv_display_l_min
    state.va = resp_state.va
    state.pa_co2 = resp_state.pa_co2
    state.ph = resp_state.ph
    state.hco3 = resp_state.hco3
    state.base_excess = resp_state.base_excess
    project_arterial_chemistry(engine, upper_ica=snapshot.upper_ica)
    state.alveolar_co2 = resp_state.p_alveolar_co2
    state.pao2 = resp_state.p_arterial_o2
    state.sao2 = resp_state.sao2
    state.spo2 = pulse_ox_target_spo2(engine)
    if esophageal:
        crisis = engine.airway_crisis
        state.etco2 = (
            crisis.esophageal_co2_mmhg
            if crisis.esophageal_breaths_delivered > 0
            else 0.0
        )
        state.et_o2 = 0.0
    else:
        if not sealed or not capno_sampling_connected(engine):
            et_scale = 0.0
        elif state.airway_mode == AirwayType.MASK:
            et_scale = clamp01((effective_mask_seal(engine) - 0.05) / 0.10)
        else:
            et_scale = 1.0
        state.etco2 = resp_state.etco2 * et_scale
        state.et_o2 = resp_state.eto2 * et_scale
        crisis = engine.airway_crisis
    state.esophageal_intubation = crisis.esophageal_intubation
    state.laryngoscopy_attempts = crisis.laryngoscopy_attempts
    state.laryngoscopy_view = crisis.last_view
    state.difficult_airway = crisis.difficult_profile
    state.oral_airway = crisis.oral_airway
    state.two_hand_mask = crisis.two_hand_mask
    state.pneumothorax_pressure = engine.pneumothorax.pleural_pressure_mmhg
    state.pneumoperitoneum_iap = engine.pneumoperitoneum.iap_mmhg
    state.pe_obstruction = engine.embolism.pe_obstruction
    state.vae_air_ml = engine.embolism.vae_air_ml
    project_one_lung(engine)
    project_tamponade(engine)
    project_neuraxial(engine)
    state.pit = snapshot.pit_estimate
    state.paw = snapshot.paw_display
    state.flow = snapshot.flow_display
    state.volume = snapshot.volume_display
    state.paw_peak = snapshot.paw_peak
    state.paw_plat = snapshot.paw_plat
    state.paw_mean = snapshot.paw_mean
    state.peep = snapshot.peep
    state.compliance_dyn = snapshot.compliance_dyn
    state.apnea = resp_state.apnea


DEADSPACE_APNEIC_STPD_L = 0.030


def inspired_gas_mixture(engine: SimulationEngine) -> tuple[float, float, float, float]:
    """Return airway-opening (fio2, fi_agent, fin2o, fin2) summing to 1."""
    if circuit_connected(engine):
        share = mask_circuit_share(engine)
        if share > 0.0:
            comp = engine.circuit.composition
            o2 = share * comp.fio2 + (1.0 - share) * 0.21
            sevo = share * comp.fi_agent
            n2o = share * comp.fin2o
            n2 = max(0.0, 1.0 - o2 - sevo - n2o)
            return (o2, sevo, n2o, n2)
    return (0.21, 0.0, 0.0, 0.79)


def advance_tracheal_gas(
    engine: SimulationEngine,
    dt: float,
    *,
    inflow_stpd_l_min: float | None = None,
    effective_va: float | None = None,
    circuit_share: float | None = None,
    avail_flow: float | None = None,
    vent_on: bool | None = None,
    target: tuple[float, float, float, float] | None = None,
) -> tuple[float, float, float, float]:
    """Advance conserved dead-space gas and return step-average (O2, sevo, N2O, N2)."""
    old = engine._tracheal_gas
    if dt <= 0.0:
        return old
    tgt = inspired_gas_mixture(engine) if target is None else target
    if old == tgt:
        return old
    patency = clamp01(engine.airway_status.patency)
    if patency <= 0.0:
        return old
    va = (
        engine.resp.exchange_va(engine.state.va, engine.airway_status.vq_mismatch)
        if effective_va is None
        else effective_va
    )
    esophageal = is_esophageal_intubation(engine)
    sealed = circuit_connected(engine) and not esophageal
    assisted_mv_l_min = 0.0
    if sealed:
        v_on = ventilator_active(engine) if vent_on is None else vent_on
        if v_on or assisted_positive_pressure(engine):
            assisted_rr, assisted_vt_l = circuit_ventilation(engine)
            assisted_mv_l_min = max(0.0, assisted_rr * assisted_vt_l)
    # Convective bulk STPD flow (passive apneic inflow plus alveolar/assisted ventilation)
    # flushes the conserved dead-space buffer continuously without threshold jumps.
    if avail_flow is None:
        share = (mask_circuit_share(engine) if sealed else 0.0) if circuit_share is None else circuit_share
        if sealed:
            avail_flow = (
                engine.circuit.deliverable_flow(dt)
                if share >= 1.0 - 1e-9
                else engine.circuit.deliverable_flow(dt) + (1.0 - share) * 10.0
            )
        else:
            avail_flow = math.inf
    if avail_flow <= 1e-9:
        return old
    resp = engine.resp
    if inflow_stpd_l_min is None:
        terms = resp.passive_exchange_terms(
            engine.aeration.frc, patency, 0.0, dt, avail_flow if math.isfinite(avail_flow) else None,
        )
        frc_inflow_l_s = max(0.0, terms.exhaled_vc_btps_l) * resp.btps_to_stpd / dt
        passive_l_s = terms.passive_stpd_l_min / 60.0 + frc_inflow_l_s
    else:
        passive_l_s = max(0.0, inflow_stpd_l_min) / 60.0
    vent_flush_l_s = max(max(0.0, va), assisted_mv_l_min) * resp.btps_to_stpd / 60.0
    inflow_l_s = min(avail_flow / 60.0, passive_l_s + vent_flush_l_s)
    u = (inflow_l_s / DEADSPACE_APNEIC_STPD_L) * dt
    if u > 1e-9:
        decay = math.exp(-u)
        avg_w = -math.expm1(-u) / u
        avg = (
            tgt[0] + (old[0] - tgt[0]) * avg_w,
            tgt[1] + (old[1] - tgt[1]) * avg_w,
            tgt[2] + (old[2] - tgt[2]) * avg_w,
            tgt[3] + (old[3] - tgt[3]) * avg_w,
        )
        engine._tracheal_gas = (
            tgt[0] + (old[0] - tgt[0]) * decay,
            tgt[1] + (old[1] - tgt[1]) * decay,
            tgt[2] + (old[2] - tgt[2]) * decay,
            tgt[3] + (old[3] - tgt[3]) * decay,
        )
        return avg
    return old


def record_resp_fluid_sync(
    engine: SimulationEngine,
    hb: float,
    hct: float,
    bv_ml: float,
    circ: float,
    pulm_flow: float | None,
) -> None:
    """Record fluid-balance state after a respiratory fluid sync to detect unchanged follow-ups."""
    fluids = engine.hemo.fluids
    transport = engine.resp.gas_transport
    engine._resp_fluid_sync_snap = (
        hb,
        hct,
        bv_ml,
        circ,
        pulm_flow,
        fluids.base_meq,
        fluids.plasma_l,
        fluids.interstitial_l,
        fluids.plasma_albumin_g,
        fluids.interstitial_albumin_g,
        fluids.cell_buffer_mmol,
        fluids.amounts["phosphate"],
        fluids.bicarbonate_excreted_mmol,
        fluids.metabolized_organic_carbon_mmol,
        transport.blood_volume,
        transport.base_meq,
    )


def _resp_fluid_sync_unchanged(
    engine: SimulationEngine,
    hb: float,
    hct: float,
    bv_ml: float,
    circ: float,
    pulm_flow: float | None,
) -> bool:
    snap = engine._resp_fluid_sync_snap
    if snap is None:
        return False
    fluids = engine.hemo.fluids
    if not fluids._blood_sync.is_empty():
        return False
    resp = engine.resp
    transport = resp.gas_transport
    return (
        snap[0] == hb
        and snap[1] == hct
        and snap[2] == bv_ml
        and snap[3] == circ
        and snap[4] == pulm_flow
        and snap[5] == fluids.base_meq
        and snap[6] == fluids.plasma_l
        and snap[7] == fluids.interstitial_l
        and snap[8] == fluids.plasma_albumin_g
        and snap[9] == fluids.interstitial_albumin_g
        and snap[10] == fluids.cell_buffer_mmol
        and snap[11] == fluids.amounts["phosphate"]
        and snap[12] == fluids.bicarbonate_excreted_mmol
        and snap[13] == fluids.metabolized_organic_carbon_mmol
        and snap[14] == transport.blood_volume
        and snap[15] == transport.base_meq
        and resp._urine_carbon_applied == fluids.bicarbonate_excreted_mmol
        and resp._organic_carbon_applied == fluids.metabolized_organic_carbon_mmol
        and resp._pulm_alb == resp._synced_fluid_alb
        and resp._pulm_pi == resp._synced_fluid_pi
    )


def step_respiration(
    engine: SimulationEngine,
    dt: float,
    cardiac_output: float,
    *,
    extracorporeal_flow_l_min: float | None = None,
    nociceptive_drive: float | None = None,
    sync_fluids: bool = True,
    pulmonary_flow_override: float | None = None,
    step_ctx: _RespStepContext | None = None,
) -> RespState:
    """Advance the respiratory model; dt 0 evaluates the current state without advancing it."""
    state = engine.state
    hemo = engine.hemo
    ecmo = engine.extracorporeal
    if step_ctx is not None:
        hct = step_ctx.hct
        hb = step_ctx.hb
        ecmo_active = step_ctx.ecmo_active
        pulm_flow = step_ctx.pulm_flow
        mix_bv_ml = step_ctx.mix_bv_ml
        circ = step_ctx.circ
        sealed = step_ctx.sealed
        airway = step_ctx.airway
        upper_eff = step_ctx.upper_eff
    else:
        hct = hemo.get_hematocrit()
        hb = hemo.hb_conc
        ecmo_active = ecmo.is_active
        pulm_flow = (
            (pulmonary_flow_override if pulmonary_flow_override is not None else hemo.state.pulmonary_flow)
            if ecmo_active
            else None
        )
        mix_bv_ml = hemo.blood_volume
        circ = hemo.circulation_fraction(cardiac_output)
        esophageal = is_esophageal_intubation(engine)
        sealed = circuit_connected(engine) and not esophageal
        airway = engine.airway_status
        airway_tuning = engine.airway_tuning
        upper_eff = max(
            airway_tuning.vent_efficiency_min,
            1.0 - airway_tuning.vent_efficiency_upper_weight * (1.0 - clamp01(airway.patency)),
        )
    if sync_fluids:
        if _resp_fluid_sync_unchanged(engine, hb, hct, mix_bv_ml, circ, pulm_flow):
            engine.resp._fluid_synced_for_step = True
        else:
            engine.resp.update_fluid_balance(
                hb,
                hct,
                mix_bv_ml,
                circulation=circ,
                pulmonary_flow=pulm_flow,
            )
            record_resp_fluid_sync(engine, hb, hct, mix_bv_ml, circ, pulm_flow)
    vd_peep = engine.resp.vd_deadspace + 0.0025 * max(0.0, engine.resp_mech.peep - 12.0)
    # Gas exchange uses recent exhaled breaths, so it lags at least one breath.
    if sealed:
        assisted_rr, assisted_vt_l, mech_va_l_min = _circuit_ventilation_and_va(engine, vd_peep, upper_eff)
    else:
        assisted_rr, assisted_vt_l, mech_va_l_min = 0.0, 0.0, None
    cache = engine._step_gas if dt > 0.0 else None
    if dt > 0.0:
        engine._step_gas = None
    share = mask_circuit_share(engine)
    if cache is not None:
        tracheal_fio2 = cache.tracheal_fio2
        inspired_fn2 = cache.tracheal_fin2
    else:
        avg_gas = advance_tracheal_gas(engine, dt, circuit_share=share)
        tracheal_fio2, inspired_fn2 = avg_gas[0], avg_gas[3]
    if cache is not None and cache.apneic_limit_l_min is not None:
        apneic_limit: float | None = cache.apneic_limit_l_min
    elif sealed:
        apneic_limit = (
            engine.circuit.deliverable_flow_l_min
            if share >= 1.0 - 1e-9
            else engine.circuit.deliverable_flow_l_min + (1.0 - share) * 10.0
        )
    else:
        apneic_limit = None
    if sealed and share > 0.0 and dt > 0.0 and engine.circuit.last_uptake_scale < 1.0 - 1e-6:
        eff_uptake_scale = 1.0 - share * (1.0 - engine.circuit.last_uptake_scale)
        assisted_rr *= eff_uptake_scale
        if mech_va_l_min is not None:
            mech_va_l_min *= eff_uptake_scale
    if cache is not None and share > 0.0:
        agent_uptake = cache.n2o_uptake_l_min + cache.sevo_uptake_l_min
    elif dt > 0.0 and share <= 0.0:
        agent_uptake = (
            engine.pk_n2o.last_blood_uptake_l_min
            + engine.pk_sevo.last_blood_uptake_l_min
        )
    else:
        shunt_now = engine.aeration.shunt_fraction
        agent_uptake = (
            engine.pk_n2o.alveolar_uptake_l_min(
                cardiac_output, shunt_now, temp_c=state.temp_c, pulmonary_flow_l=pulm_flow,
            )
            + engine.pk_sevo.alveolar_uptake_l_min(
                cardiac_output, shunt_now, temp_c=state.temp_c, pulmonary_flow_l=pulm_flow,
            )
        )
    lung_volume_l = cache.lung_volume_l if cache is not None else engine.aeration.frc
    spirometry = engine.vent.monitors
    bellows_ready = engine.circuit.bellows_fraction > 0.05
    supported_share = (
        (
            min(1.0, spirometry.mv_supported / spirometry.mv_exp)
            if spirometry.mv_exp > 0.0
            else (1.0 if (bellows_ready and assisted_positive_pressure(engine)) else 0.0)
        )
        if sealed
        else 0.0
    )
    cached_exchange = (
        cache.exchange
        if (
            cache is not None
            and cache.exchange is not None
            and share > 0.0
            and dt == cache.dt
            and apneic_limit == cache.apneic_limit_l_min
        )
        else None
    )
    if step_ctx is not None:
        ce_roc_eff = step_ctx.ce_roc_eff
        nm_strength = step_ctx.neuromuscular_strength
        nal_dr = step_ctx.nal_dr
        remi_resp = step_ctx.remi_resp
        fent_resp = step_ctx.fent_resp
        has_dex = step_ctx.has_dex
        ce_dex = step_ctx.ce_dex
        central_drive = step_ctx.central_drive_fraction
        ket_cp = step_ctx.ketamine_cp
        ket_ce = step_ctx.ketamine_ce
        met_factor = step_ctx.metabolic_factor
        temp_c = step_ctx.temp_c
        emb_alv_ds = step_ctx.embolic_alveolar_deadspace
        exog_co2 = step_ctx.exogenous_co2_ml_min
        methb = step_ctx.methb_fraction
        art_methb = step_ctx.arterial_methb_fraction
        if state.mac_sevo == step_ctx.mac_sevo and state.mac_n2o == step_ctx.mac_n2o:
            ce_prop_resp = step_ctx.ce_prop_resp
            morph_hydro_hvr = step_ctx.morph_hydro_hvr
            morph_hydro_ctrl = step_ctx.morph_hydro_ctrl
            morph_hydro_rate = step_ctx.morph_hydro_rate
            resp_unconscious = step_ctx.resp_unconscious
            ga_unconscious = step_ctx.ga_unconscious
            adenosine_noc_add = step_ctx.adenosine_noc_add
        else:
            exp = hypnotic_exposure(engine)
            prop_resp = engine._pk_propofol.state.ce_resp / exp.mb_div
            midaz_eff = exp.midaz_ce if state.midazolam_ce == exp.midaz_raw else effective_midazolam_ce(engine, state.midazolam_ce)
            remim_eff = exp.remim_ce if state.remimazolam_ce == exp.remim_raw else effective_remimazolam_ce(engine, state.remimazolam_ce)
            ce_prop_resp = (
                max(0.0, prop_resp)
                if state.etomidate_ce <= 0.0 and midaz_eff <= 0.0 and remim_eff <= 0.0
                else hypnotic_equivalent(
                    prop_resp, state.etomidate_ce, midaz_eff, engine.midazolam_c50, ventilation=True,
                    mac_sevo=state.mac_sevo, ce_remimazolam=remim_eff, remimazolam_c50=engine.remimazolam_c50,
                )
            )
            if step_ctx.has_morph_hydro:
                opioid_c50_factor = engine.resp._anesthetic_opioid_c50_factor(ce_prop_resp, state.mac_sevo)
                morph_hydro_hvr = opioid_controller_fraction(step_ctx.morph_resp, step_ctx.hydro_resp)
                morph_hydro_ctrl = (
                    morph_hydro_hvr
                    if opioid_c50_factor == 1.0
                    else opioid_controller_fraction(step_ctx.morph_resp, step_ctx.hydro_resp, c50_factor=opioid_c50_factor)
                )
                morph_hydro_rate = opioid_rate_fraction(
                    step_ctx.morph_rr, step_ctx.hydro_rr,
                    variability=engine.patient.variability.opioid_rate,
                    c50_factor=opioid_c50_factor,
                )
            else:
                morph_hydro_hvr = 1.0
                morph_hydro_ctrl = 1.0
                morph_hydro_rate = 1.0
            resp_unconscious = loss_of_response(engine, dexmedetomidine=False) if has_dex else state.loc
            ga_unconscious = loss_of_response(engine, dex_sedation=False) if has_dex else state.loc
            adenosine_noc_add = (
                0.65
                * hill_function(state.adenosine_ce, 0.14, 1.5)
                * (1.0 - 0.85 * clamp01(resp_unconscious))
                * (1.0 - 0.40 * hill_function(ce_dex, 0.50, 1.5) if has_dex else 1.0)
                if state.adenosine_ce > 0.0
                else 0.0
            )
    else:
        morphine_pk = engine._pk_morphine
        m6g_excess = morphine_pk.m6g_excess_ce
        ce_roc_eff, sux_strength, phase2_central = _central_nmba_components(engine)
        nm_strength = (
            sux_strength
            * phase2_central
            * magnesium_muscle_strength(hemo.effective_magnesium)
            * engine.malignant_hyperthermia.respiratory_excursion_fraction
            * engine.neuraxial.respiratory_muscle_strength
        )
        exp = hypnotic_exposure(engine)
        prop_resp = engine._pk_propofol.state.ce_resp / exp.mb_div
        midaz_eff = exp.midaz_ce if state.midazolam_ce == exp.midaz_raw else effective_midazolam_ce(engine, state.midazolam_ce)
        remim_eff = exp.remim_ce if state.remimazolam_ce == exp.remim_raw else effective_remimazolam_ce(engine, state.remimazolam_ce)
        ce_prop_resp = (
            max(0.0, prop_resp)
            if state.etomidate_ce <= 0.0 and midaz_eff <= 0.0 and remim_eff <= 0.0
            else hypnotic_equivalent(
                prop_resp, state.etomidate_ce, midaz_eff, engine.midazolam_c50, ventilation=True,
                mac_sevo=state.mac_sevo, ce_remimazolam=remim_eff, remimazolam_c50=engine.remimazolam_c50,
            )
        )
        nal_dr = naloxone_dose_ratio(engine)
        remi_resp = engine._pk_remi.state.ce_resp
        fent_resp = state.fentanyl_ce
        morph_resp = morphine_pk.state.ce_resp + m6g_excess
        hydro_state = engine._pk_hydromorphone.state
        hydro_resp = hydro_state.ce_resp
        morph_rr = morphine_pk.state.ce_rr + m6g_excess
        hydro_rr = hydro_state.ce_rr
        if nal_dr > 1.0:
            remi_resp /= nal_dr
            fent_resp /= nal_dr
            morph_resp /= nal_dr
            hydro_resp /= nal_dr
            morph_rr /= nal_dr
            hydro_rr /= nal_dr
        if morph_resp > 0.0 or hydro_resp > 0.0 or morph_rr > 0.0 or hydro_rr > 0.0:
            opioid_c50_factor = engine.resp._anesthetic_opioid_c50_factor(ce_prop_resp, state.mac_sevo)
            morph_hydro_hvr = opioid_controller_fraction(morph_resp, hydro_resp)
            morph_hydro_ctrl = (
                morph_hydro_hvr
                if opioid_c50_factor == 1.0
                else opioid_controller_fraction(morph_resp, hydro_resp, c50_factor=opioid_c50_factor)
            )
            morph_hydro_rate = opioid_rate_fraction(
                morph_rr, hydro_rr,
                variability=engine.patient.variability.opioid_rate,
                c50_factor=opioid_c50_factor,
            )
        else:
            morph_hydro_hvr = 1.0
            morph_hydro_ctrl = 1.0
            morph_hydro_rate = 1.0
        ce_dex = engine._pk_dexmedetomidine.state.ce_response
        has_dex = ce_dex > 0.0
        resp_unconscious = loss_of_response(engine, dexmedetomidine=False) if has_dex else state.loc
        ga_unconscious = loss_of_response(engine, dex_sedation=False) if has_dex else state.loc
        central_drive = engine.cerebral.respiratory_drive * engine.toxicity.respiratory_drive
        ket_cp = engine._pk_ketamine.state.c1 * circ
        ket_ce = state.ketamine_ce
        met_factor = max(0.12, engine.thermal.metabolic_factor)
        temp_c = state.temp_c
        emb_alv_ds = 1.0 - (
            (1.0 - engine.embolism.alveolar_deadspace)
            * (1.0 - engine.pneumoperitoneum.alveolar_deadspace)
            * (
                1.0
                - 0.015
                * hemo.trendelenburg_level
                * (1.0 + 0.8 * clamp01(engine.pneumoperitoneum.iap_mmhg / 15.0))
            )
            * (1.0 - 0.045 * hemo.sitting_level)
        )
        exog_co2 = engine.pneumoperitoneum.co2_absorption_for_bsa_ml_min(engine.patient.bsa)
        methb = engine.methemoglobin.methb_fraction
        art_methb = engine.methemoglobin.arterial_methb_fraction
        adenosine_noc_add = (
            0.65
            * hill_function(state.adenosine_ce, 0.14, 1.5)
            * (1.0 - 0.85 * clamp01(resp_unconscious))
            * (1.0 - 0.40 * hill_function(ce_dex, 0.50, 1.5) if has_dex else 1.0)
            if state.adenosine_ce > 0.0
            else 0.0
        )
    base_noc = nociceptive_respiratory_drive(engine, dt) if nociceptive_drive is None else nociceptive_drive
    resp_state = engine.resp.step(
        dt,
        ce_prop=ce_prop_resp,
        ce_remi=remi_resp,
        ce_fentanyl=fent_resp,
        opioid_controller_fraction=morph_hydro_ctrl,
        opioid_hvr_fraction=morph_hydro_hvr,
        opioid_rate_fraction=morph_hydro_rate,
        mech_vent_mv=assisted_rr * assisted_vt_l,
        fio2=tracheal_fio2,
        ce_roc=ce_roc_eff,
        neuromuscular_strength=nm_strength,
        muscle_fatigue=engine.resp_mech.effort.muscle.fatigue,
        mac_sevo=state.mac_sevo,
        mech_rr=assisted_rr,
        mech_vt_l=assisted_vt_l,
        measured_breaths=sealed and (
            engine.vent.has_measured_breath
            or engine.circuit.bellows_fraction <= 0.05
        ),
        airway_patency=airway.patency,
        ventilation_efficiency=airway.ventilation_efficiency,
        vq_mismatch=airway.vq_mismatch,
        hb_g_dl=hb,
        hematocrit=hct,
        blood_volume_ml=mix_bv_ml,
        cardiac_output=cardiac_output,
        metabolic_factor=met_factor,
        unconscious=resp_unconscious,
        lung_volume_l=lung_volume_l,
        shunt_fraction=engine.aeration.shunt_fraction,
        temp_c=temp_c,
        # Calibrated +1.8 cmH2O end-expiratory distension at ZEEP (tapering off by PEEP 5),
        # reflecting intrinsic ventilator PEEP (~2.5 cmH2O in Weingarten 2010).
        airway_pressure=(
            engine.resp_mech.peep
            + 1.8 * supported_share * clamp01((5.0 - engine.resp_mech.peep) / 5.0)
        ),
        # Brainstem drive persists until cerebral failure is nearly complete or CO2 narcosis is extreme.
        central_drive_fraction=central_drive,
        ketamine_cp=ket_cp,
        ketamine_ce=ket_ce,
        ce_dex=ce_dex,
        mac_n2o=state.mac_n2o,
        n2o_uptake_l_min=agent_uptake,
        fin2=inspired_fn2,
        apneic_flow_limit_l_min=apneic_limit,
        mech_supported_fraction=supported_share,
        mech_va_l_min=mech_va_l_min,
        exchange=cached_exchange,
        pulmonary_flow=pulm_flow,
        extracorporeal=ecmo if ecmo_active else None,
        embolic_alveolar_deadspace=emb_alv_ds,
        ppv_alveolar_deadspace=engine.resp.ppv_alveolar_deadspace * clamp01(ga_unconscious) * supported_share,
        exogenous_co2_ml_min=exog_co2,
        methb_fraction=methb,
        arterial_methb_fraction=art_methb,
        extracorporeal_flow_l_min=extracorporeal_flow_l_min,
        naloxone_dr=nal_dr,
        nociceptive_drive=min(1.0, base_noc + adenosine_noc_add),
        closure_shunt=engine.aeration.closure_absorption_shunt,
        airway_opening_pressure_add=engine.aeration.airway_opening_pressure_add,
    )
    if dt > 0.0:
        gas_vol = engine.resp.gas_volume_l
        if gas_vol > 0.0:
            changed = False
            for model in (engine.pk_sevo, engine.pk_n2o):
                if model.frc != gas_vol:
                    m_st = model.state
                    if m_st.p_alv != 0.0 or m_st.p_ds != 0.0:
                        scale = model.frc / gas_vol
                        m_st.p_alv = clamp01(m_st.p_alv * scale)
                        m_st.p_ds = clamp01(m_st.p_ds * scale)
                        changed = True
                    model.frc = gas_vol
            if changed:
                sync_inhaled_agents(engine)
    return resp_state


def build_snapshot_from_models(
    engine: SimulationEngine, hemo_state: HemoState, resp_state: RespState, *, pit_estimate: float,
) -> PhysiologyStepState:
    """Build the respiratory projection shared by initialization and runtime."""
    sealed = circuit_connected(engine)
    assisted = sealed and (ventilator_active(engine) or assisted_positive_pressure(engine))
    kept = delivered_fraction(engine) if sealed else 0.0
    rr_display, vt_display_ml, mv_display_l_min = measured_ventilation(
        engine, sealed, resp_state.rr, resp_state.vt / 1000.0, kept=kept if sealed else None,
    )
    vent = engine.vent
    spirometry = vent.monitors
    seal_scale = mask_seal_factor(engine)
    paw_now = vent.paw * seal_scale if sealed else 0.0
    return PhysiologyStepState(
        hemo_state=hemo_state,
        resp_state=resp_state,
        pit_estimate=pit_estimate,
        rr_display=rr_display,
        vt_display_ml=vt_display_ml,
        mv_display_l_min=mv_display_l_min,
        paw_display=paw_now,
        flow_display=vent.flow * kept,
        volume_display=vent.volume * kept,
        paw_peak=max(spirometry.paw_peak * seal_scale, paw_now) if sealed else 0.0,
        paw_plat=spirometry.paw_plat * seal_scale if assisted else math.nan,
        paw_mean=max(spirometry.paw_mean, engine._apl_pressure) * seal_scale if sealed else 0.0,
        peep=(spirometry.peep if assisted else engine._apl_pressure) * seal_scale if sealed else 0.0,
        compliance_dyn=(
            spirometry.compliance_dyn * (kept / seal_scale)
            if assisted and kept > 1e-6 and seal_scale > 1e-6
            else math.nan
        ),
    )


def project_runtime_physiology(engine: SimulationEngine, snapshot: PhysiologyStepState) -> None:
    """Project a runtime physiology step back into the public SimulationState."""
    state = engine.state
    project_hemodynamics(engine, snapshot.hemo_state)
    _project_respiratory_observables(engine, snapshot)
    project_extracorporeal(engine)
    state.oxygen_delivery_ratio = float(engine.hemo.compute_do2_ratio(
        max(0.0, state.sao2) / 100.0, max(0.0, state.pao2), state.co
    ))


def _pit_paw_baseline(engine: SimulationEngine) -> float:
    hemo_cfg = engine.hemo.config
    # Alveolar-to-pleural pressure transmission follows Ecw / (EL + Ecw) (Jardin 1985a):
    # stiff lungs transmit less alveolar pressure to the thorax, stiff chest walls transmit more.
    aeration = engine.aeration
    cw_stiff = max(0.5, aeration.effective_chest_wall_stiffness)
    lung_comp_ratio = clamp(
        engine.resp_mech.compliance
        * cw_stiff
        / max(1e-6, aeration.reference_compliance * aeration.baseline_chest_wall_stiffness),
        0.15,
        1.35,
    )
    el_ecw_ratio = clamp(cw_stiff * lung_comp_ratio, 0.15, 2.5)
    trans_scale = clamp(el_ecw_ratio / (0.63 + 0.37 * el_ecw_ratio), 0.30, 1.35)
    return (
        hemo_cfg.pit_0
        + CMH2O_TO_MMHG * hemo_cfg.paw_transmission * trans_scale * engine.current_mean_paw
        + engine.pneumothorax.mediastinal_pit_mmhg
        + engine.pneumoperitoneum.pit_add_mmhg
    )


def compute_pit_estimate(engine: SimulationEngine, dt: float, *, smoothed: bool = False) -> float:
    """Estimate intrathoracic pressure (mmHg) from alveolar pressure and inspiratory effort."""
    hemo_cfg = engine.hemo.config
    raw_effort = (
        engine.current_mean_effort
        if smoothed or dt <= 0.0
        else engine.vent.capped_muscle_pressure_area / dt
    )
    effort_pressure = min(raw_effort, hemo_cfg.effort_pressure_max)
    return _pit_paw_baseline(engine) - CMH2O_TO_MMHG * hemo_cfg.effort_transmission * effort_pressure


def compute_pit_estimates(engine: SimulationEngine, dt: float) -> tuple[float, float]:
    """Return (instantaneous, smoothed) intrathoracic pressure estimates (mmHg)."""
    hemo_cfg = engine.hemo.config
    paw_base = _pit_paw_baseline(engine)
    eff_gain = CMH2O_TO_MMHG * hemo_cfg.effort_transmission
    effort_smooth = min(engine.current_mean_effort, hemo_cfg.effort_pressure_max)
    effort_inst = effort_smooth if dt <= 0.0 else min(engine.vent.capped_muscle_pressure_area / dt, hemo_cfg.effort_pressure_max)
    return paw_base - eff_gain * effort_inst, paw_base - eff_gain * effort_smooth


def physical_compression_pressures(
    engine: SimulationEngine,
    hemo_state: HemoState,
) -> tuple[float, float, float, bool] | None:
    """Return (cpr_sbp, cpr_dbp, cvp_pulse_span, art_active) when physical compressions are active.

    During ECPR or beating-heart compressions where hemodynamic cpr_weight has tapered
    to 0, thoracic compressions still transmit pulsatile pressure waves to CVP (and to
    unclamped VA-ECMO arterial traces unless the aorta is cross-clamped).
    """
    if not hemo_state.compressions:
        return None
    _, pulse_mult, rap_leaning_add = compression_quality_factors(
        engine.hemo.cpr_rate, engine.hemo.cpr_depth_cm, engine.hemo.cpr_recoil,
    )
    p_map = clamp_finite(hemo_state.map, 0.0, 300.0, 0.0)
    vp = clamp_finite(hemo_state.venous_pressure, 0.0, 300.0, 0.0)
    pump_w = clamp_finite(hemo_state.pump_flow, 0.0, 0.5, 0.0) / 0.5
    cvp_floor = 26.0 * pulse_mult * pump_w
    if engine.extracorporeal.state.aortic_cross_clamp:
        return p_map, p_map, cvp_floor, False
    unclamped_pump = pump_w > 0.0
    mech_sbp = p_map
    mech_dbp = p_map
    if unclamped_pump:
        art_span = pump_w * max(10.0, 22.0 * pulse_mult * max(0.35, clamp01(engine.hemo.cpr_filling_factor)))
        mech_dbp = clamp(max(vp, p_map - _COMP_MEAN_FRAC * art_span), 0.0, p_map)
        mech_sbp = clamp(mech_dbp + art_span, mech_dbp, 300.0)
    cpr_w = clamp01(hemo_state.cpr_weight)
    if cpr_w > 0.0:
        cpr_sbp = float(hemo_state.cpr_sbp)
        cpr_dbp = float(hemo_state.cpr_dbp)
        if cpr_sbp <= 0.0 and cpr_dbp <= 0.0:
            cpr_sbp, cpr_dbp = compression_pressures(
                hemo_state.cpr_perfusion_map,
                hemo_state.venous_pressure,
                filling_factor=engine.hemo.cpr_filling_factor,
                pulse_scale=pulse_mult,
                leaning_rap=rap_leaning_add,
            )
        if unclamped_pump:
            env_sbp = max(cpr_sbp, mech_sbp)
            env_dbp = clamp(min(cpr_dbp, mech_dbp), min(vp, env_sbp), env_sbp)
        else:
            env_sbp = cpr_sbp
            env_dbp = cpr_dbp
        cpr_sbp = max(0.0, mech_sbp + cpr_w * (env_sbp - mech_sbp))
        cpr_dbp = clamp(mech_dbp + cpr_w * (env_dbp - mech_dbp), min(vp, cpr_sbp), cpr_sbp)
        return cpr_sbp, cpr_dbp, max(max(0.0, cpr_sbp - cpr_dbp), cvp_floor), True
    return mech_sbp, mech_dbp, max(max(0.0, mech_sbp - mech_dbp), cvp_floor), True


def beating_heart_cpr_map(hemo_state: HemoState, fallback_map: float | None = None) -> float:
    """Effective native-beat MAP during beating-heart CPR (including arterial pump flow)."""
    if hemo_state.pump_flow > 0.0:
        return clamp(
            max(
                (hemo_state.intrinsic_co + hemo_state.pump_flow) * hemo_state.svr,
                hemo_state.nonpulsatile_map,
            ),
            0.0,
            300.0,
        )
    return hemo_state.intrinsic_map if fallback_map is None else fallback_map


def combine_beating_heart_compression_sample(
    intrinsic_art: ArterialPressureSample,
    comp_p: float,
    compression_sbp: float,
    compression_dbp: float,
    compression_mean: float,
    cpr_weight: float,
    venous_pressure: float,
) -> ArterialPressureSample:
    """Combine native arterial beat and thoracic compression pressure smoothly across cpr_weight."""
    cpr_w = clamp01(cpr_weight)
    vp = clamp_finite(venous_pressure, 0.0, 300.0, 0.0)
    i_sbp = compression_sbp if not math.isfinite(intrinsic_art.systolic) else intrinsic_art.systolic
    i_dbp = compression_dbp if not math.isfinite(intrinsic_art.diastolic) else intrinsic_art.diastolic
    add_p = max(vp, intrinsic_art.pressure + (comp_p - compression_mean))
    env_p = max(intrinsic_art.pressure, comp_p)
    pressure = add_p + cpr_w * (env_p - add_p)
    art_sbp = max(i_sbp, compression_sbp)
    add_dbp = min(i_dbp, compression_dbp)
    env_dbp = max(i_dbp, compression_dbp)
    art_mean = intrinsic_art.mean + cpr_w * max(0.0, compression_mean - intrinsic_art.mean)
    art_dbp = min(art_mean, add_dbp + cpr_w * (env_dbp - add_dbp))
    return ArterialPressureSample(float(pressure), float(art_sbp), float(art_dbp), float(art_mean))


def reference_arterial_pressures(
    engine: SimulationEngine,
    hemo_state: HemoState,
    *,
    include_tamponade: bool = False,
) -> tuple[float, float]:
    """Return reference (SBP, DBP) mmHg including CPR envelope or pulseless stasis."""
    if (
        not hemo_state.compressions
        and hemo_state.pump_flow <= 0.0
        and hemo_state.rhythm_type is RhythmType.SINUS
        and hemo_state.co > 0.0
        and hemo_state.hr > 0.0
        and not (include_tamponade and engine.tamponade.is_present)
    ):
        return engine.arterial_waveform.reference_pressures(
            hemo_state.map,
            hemo_state.sv,
            hemo_state.hr,
            pulse_pressure_factor=hemo_state.pulse_pressure_factor,
            static_pressure=float(hemo_state.venous_pressure),
        )
    arterial_static = arterial_static_pressure(hemo_state)
    comp_press = physical_compression_pressures(engine, hemo_state)
    if comp_press is not None and comp_press[3]:
        cpr_sbp, cpr_dbp, _, _ = comp_press
        if (
            hemo_state.intrinsic_co > 0.0
            and hemo_state.sv > 0.0
            and hemo_state.hr > 0.0
            and hemo_state.rhythm_type not in PULSELESS_RHYTHMS
        ):
            beat_map = beating_heart_cpr_map(hemo_state)
            i_sbp, i_dbp = engine.arterial_waveform.reference_pressures(
                beat_map,
                hemo_state.sv,
                hemo_state.hr,
                pulse_pressure_factor=hemo_state.pulse_pressure_factor,
                static_pressure=arterial_static,
            )
            cpr_w = clamp01(hemo_state.cpr_weight)
            add_dbp = min(i_dbp, cpr_dbp)
            env_dbp = max(i_dbp, cpr_dbp)
            return max(i_sbp, cpr_sbp), add_dbp + cpr_w * (env_dbp - add_dbp)
        return cpr_sbp, cpr_dbp
    if hemo_state.pump_flow > 0.0 and (
        hemo_state.rhythm_type in PULSELESS_RHYTHMS or hemo_state.sv <= 0.0 or hemo_state.hr <= 0.0
    ):
        p_stat = arterial_static
        return p_stat, p_stat
    if hemo_state.rhythm_type in PULSELESS_RHYTHMS or hemo_state.co <= 0.0 or hemo_state.hr <= 0.0:
        p_stat = float(hemo_state.venous_pressure)
        return p_stat, p_stat
    ref_map = hemo_state.map
    ref_sv = hemo_state.sv
    if include_tamponade and engine.tamponade.is_present and ref_sv > 0.0 and hemo_state.intrinsic_co > 0.0:
        tamp = engine.tamponade
        if tamp.arterial_stroke_scale != 1.0 or tamp.arterial_sbp_delta_mmhg != 0.0:
            ref_map = max(arterial_static, ref_map + 0.65 * tamp.arterial_sbp_delta_mmhg)
            ref_sv = max(1.0, ref_sv * tamp.arterial_stroke_scale)
    return engine.arterial_waveform.reference_pressures(
        ref_map,
        ref_sv,
        hemo_state.hr,
        pulse_pressure_factor=hemo_state.pulse_pressure_factor,
        static_pressure=arterial_static,
    )


def build_seeded_arterial_sample(
    engine: SimulationEngine,
    hemo_state: HemoState,
    cardiac_sample,
    *,
    map_mmhg: float | None = None,
    sv_ml: float | None = None,
):
    """Build a seeded ArterialPressureSample honoring beating-heart + CPR envelopment."""

    comp_press = physical_compression_pressures(engine, hemo_state)
    if comp_press is not None and comp_press[3]:
        engine.compression_clock.set_rate(engine.hemo.cpr_rate)
        cpr_sbp, cpr_dbp, _, _ = comp_press
        comp_sample = engine.compression_clock.sample(hemo_state.rhythm_type)
        if (
            hemo_state.intrinsic_co > 0.0
            and hemo_state.sv > 0.0
            and hemo_state.hr > 0.0
            and hemo_state.rhythm_type not in PULSELESS_RHYTHMS
        ):
            beat_map = beating_heart_cpr_map(hemo_state, map_mmhg)
            intrinsic_art = engine.arterial_waveform.seed(
                cardiac_sample,
                beat_map,
                hemo_state.sv if sv_ml is None else sv_ml,
                static_pressure=arterial_static_pressure(hemo_state),
                pulse_pressure_factor=hemo_state.pulse_pressure_factor,
            )
            comp_p = compression_waveform_pressure(comp_sample.phase, cpr_sbp, cpr_dbp)
            comp_mean = compression_mean_pressure(cpr_sbp, cpr_dbp)
            return combine_beating_heart_compression_sample(
                intrinsic_art,
                comp_p,
                cpr_sbp,
                cpr_dbp,
                comp_mean,
                hemo_state.cpr_weight,
                hemo_state.venous_pressure,
            )
        return engine.arterial_waveform.step_compressions(comp_sample, cpr_sbp, cpr_dbp)
    if not hemo_state.compressions:
        engine.compression_clock.stop()
    static_p = arterial_static_pressure(hemo_state)
    seed_map = hemo_state.map if map_mmhg is None else map_mmhg
    seed_sv = hemo_state.sv if sv_ml is None else sv_ml
    if engine.tamponade.is_present and not hemo_state.compressions and seed_sv > 0.0 and hemo_state.intrinsic_co > 0.0:
        tamp = engine.tamponade
        if tamp.arterial_stroke_scale != 1.0 or tamp.arterial_sbp_delta_mmhg != 0.0:
            seed_map = max(static_p, seed_map + 0.65 * tamp.arterial_sbp_delta_mmhg)
            seed_sv = max(1.0, seed_sv * tamp.arterial_stroke_scale)
    return engine.arterial_waveform.seed(
        cardiac_sample,
        seed_map,
        seed_sv,
        static_pressure=static_p,
        pulse_pressure_factor=hemo_state.pulse_pressure_factor,
    )


def seed_arterial_monitors(
    engine: SimulationEngine,
    hemo_state: HemoState,
    *,
    hr: float | None = None,
    map_mmhg: float | None = None,
    sv_ml: float | None = None,
):
    """Seed cardiac cycle, arterial waveform, and arterial line monitor, projecting into state."""
    cardiac_sample = engine.cardiac_cycle.seed(
        hemo_state.hr if hr is None else hr,
        hemo_state.rhythm_type,
        paced_capture=hemo_state.paced_capture,
    )
    arterial_sample = build_seeded_arterial_sample(
        engine, hemo_state, cardiac_sample, map_mmhg=map_mmhg, sv_ml=sv_ml,
    )
    engine.state.arterial_transducer_level = engine.config.arterial_transducer_level
    project_arterial(
        engine.state,
        arterial_sample,
        engine.art_line.seed(arterial_sample),
        transducer_offset_mmhg=arterial_transducer_offset_mmhg(engine),
    )
    return cardiac_sample


def step_coronary_from_state(
    engine: SimulationEngine, dt: float, hemo_state: HemoState, sao2: float,
    *, lap_tm: float | None = None, invalidate_cache: bool = True,
) -> None:
    """Advance or sync coronary balance from arterial, CPR, and atrial pressures."""
    hemo = engine.hemo
    ecmo = engine.extracorporeal
    # Use deterministic reference arterial pressures rather than monitor-rendered
    # waveform landmarks so physiology is invariant to update_monitors and monitor RNG.
    ref_sbp, ref_dbp = reference_arterial_pressures(engine, hemo_state)
    coronary_sbp = ref_sbp
    coronary_dbp = ref_dbp
    nonpulsatile_weight = 0.0
    aortic_cross_clamp = False
    cardioplegia_arrest = False
    coronary_sao2 = sao2
    if ecmo.is_arterial_support and (
        hemo_state.pump_flow > 0.0 or ecmo.state.aortic_cross_clamp or ecmo.state.cardioplegia_arrest
    ):
        coronary_sao2 = ecmo.state.coronary_sao2
        aortic_cross_clamp = ecmo.state.aortic_cross_clamp
        cardioplegia_arrest = ecmo.state.cardioplegia_arrest
        if not aortic_cross_clamp and hemo_state.pump_flow > 0.0:
            cpr_ramp = clamp01(hemo_state.cpr_weight) if not cardioplegia_arrest else 0.0
            np_denom = 0.75 - 0.50 * cpr_ramp
            nonpulsatile_weight = clamp01(hemo_state.pump_flow / np_denom)
    elif engine.resp.has_regional_arterial_pools:
        coronary_sao2 = float(engine.resp.coronary_arterial_gases[0])
    cpr_driving = hemo_state.cpr_weight > 0.0 and not aortic_cross_clamp and not cardioplegia_arrest
    np_sbp = max(ref_sbp, hemo_state.map)
    np_dbp = max(ref_dbp, hemo_state.map, hemo_state.nonpulsatile_map) if hemo_state.sv <= 0.0 else ref_dbp
    pulseless_native = hemo_state.rhythm_type in PULSELESS_RHYTHMS or hemo_state.co <= 0.0
    base_sbp = hemo_state.venous_pressure if pulseless_native else ref_sbp
    base_dbp = hemo_state.venous_pressure if pulseless_native else ref_dbp
    if cpr_driving:
        if hemo_state.cpr_perfusion_map <= 0.0:
            hemo_state = hemo.evaluate_state(include_stim=False)
        if hemo_state.cpr_sbp > 0.0 or hemo_state.cpr_dbp > 0.0:
            cpr_sbp, cpr_dbp = float(hemo_state.cpr_sbp), float(hemo_state.cpr_dbp)
        else:
            _, pulse_mult, rap_leaning_add = compression_quality_factors(
                hemo.cpr_rate, hemo.cpr_depth_cm, hemo.cpr_recoil,
            )
            cpr_sbp, cpr_dbp = compression_pressures(
                hemo_state.cpr_perfusion_map, hemo_state.venous_pressure,
                filling_factor=hemo.cpr_filling_factor,
                pulse_scale=pulse_mult,
                leaning_rap=rap_leaning_add,
            )
        cpr_sbp_eff = max(ref_sbp, cpr_sbp) if hemo_state.intrinsic_co > 0.0 else cpr_sbp
        cpr_dbp_eff = max(ref_dbp, cpr_dbp) if hemo_state.intrinsic_co > 0.0 else cpr_dbp
        if nonpulsatile_weight > 0.0:
            cpr_w = clamp01(hemo_state.cpr_weight)
            non_cpr_sbp = base_sbp + nonpulsatile_weight * (np_sbp - base_sbp)
            non_cpr_dbp = base_dbp + nonpulsatile_weight * (np_dbp - base_dbp)
            coronary_sbp = cpr_w * cpr_sbp_eff + (1.0 - cpr_w) * non_cpr_sbp
            coronary_dbp = cpr_w * cpr_dbp_eff + (1.0 - cpr_w) * non_cpr_dbp
        else:
            coronary_sbp = cpr_sbp_eff
            coronary_dbp = cpr_dbp_eff
    elif nonpulsatile_weight > 0.0:
        coronary_sbp = base_sbp + nonpulsatile_weight * (np_sbp - base_sbp)
        coronary_dbp = base_dbp + nonpulsatile_weight * (np_dbp - base_dbp)
    elif pulseless_native:
        coronary_sbp = coronary_dbp = hemo_state.venous_pressure
    int_gate = (
        0.0
        if hemo_state.rhythm_type in PULSELESS_RHYTHMS
        else clamp01(hemo_state.intrinsic_co / 0.10)
    )
    if int_gate <= 0.0:
        intrinsic_sbp = 0.0
    elif cpr_driving:
        beat_map = beating_heart_cpr_map(hemo_state)
        beat_static = (
            max(hemo_state.nonpulsatile_map, hemo_state.venous_pressure)
            if hemo_state.pump_flow > 0.0
            else hemo_state.venous_pressure
        )
        raw_int_sbp, _ = engine.arterial_waveform.reference_pressures(
            beat_map,
            hemo_state.sv,
            hemo_state.hr,
            pulse_pressure_factor=hemo_state.pulse_pressure_factor,
            static_pressure=beat_static,
        )
        intrinsic_sbp = raw_int_sbp * int_gate
    else:
        intrinsic_sbp = ref_sbp * int_gate
    cpg_infusing = bool(
        ecmo.is_cpb
        and ecmo.state.cardioplegia_active_infusion
        and not ecmo.cardioplegia.infusion_stalled
    )
    coronary_po2: float | None
    if not ecmo.is_arterial_support and not engine.resp.has_regional_arterial_pools:
        coronary_hb = float(engine.resp._arterial_hb)
        coronary_po2 = float(engine.resp.state.p_arterial_o2)
    else:
        coronary_blood = regional_arterial_blood(engine, "coronary", include_cardioplegia=True)
        coronary_hb = coronary_blood.hb_g_dl
        if coronary_blood.is_cardioplegia:
            coronary_sao2 = coronary_blood.sao2_pct
            coronary_po2 = coronary_blood.pao2_invivo
        elif ecmo.is_arterial_support and hemo_state.pump_flow > 0.0:
            coronary_po2 = coronary_blood.pao2_invivo
        elif engine.resp.has_regional_arterial_pools:
            coronary_po2 = coronary_blood.pao2_invivo
        else:
            coronary_po2 = float(engine.resp.state.p_arterial_o2)
    coronary = hemo.coronary
    before = (
        coronary.ischemia,
        coronary.ischemic_stunning,
        coronary.shock_stunning,
        coronary.injury,
        coronary.energy_failure,
    )
    coronary_temp = (
        effective_myocardial_temp_c(engine)
        if (ecmo.is_cpb or ecmo.cardioplegia.myocardial_temp_tracked)
        else float(engine.state.temp_c)
    )
    cpg_prot = ecmo.state.cardioplegia_protection if ecmo.is_cpb else 1.0
    # Use transmural LV back-pressure so positive pleural and abdominal pressures
    # do not double-count against CO*SVR DBP; coronary.py separately enforces
    # intracavitary venous_pressure as the coronary-sinus outflow floor.
    coronary_lap = hemo._effective_lap_tm() if lap_tm is None else float(lap_tm)
    coronary.step(
        dt, hemo_state.hr, coronary_sbp, coronary_dbp, coronary_lap, coronary_hb,
        coronary_sao2, hemo.myocardial_hypoxia,
        fibrillating=hemo_state.rhythm_type == RhythmType.VFIB, compressions=cpr_driving,
        venous_pressure=hemo_state.venous_pressure,
        intrinsic_sbp=intrinsic_sbp,
        nonpulsatile_perfusion=nonpulsatile_weight > 0.0,
        nonpulsatile_weight=nonpulsatile_weight,
        cpr_weight=hemo_state.cpr_weight if cpr_driving else 0.0,
        aortic_cross_clamp=aortic_cross_clamp,
        cardioplegia_arrest=cardioplegia_arrest,
        cardioplegia_protection=cpg_prot,
        cardioplegia_infusing=cpg_infusing,
        temp_c=coronary_temp,
        po2=coronary_po2,
        epicardial_dilation=hemo.epicardial_coronary_dilation,
        microvascular_dilation=hemo.microvascular_coronary_dilation,
        adenosine_hyperemia=hemo.adenosine_coronary_hyperemia,
        lv_pressure_add_mmhg=hemo.as_peak_gradient_mmhg,
    )
    after = (
        coronary.ischemia,
        coronary.ischemic_stunning,
        coronary.shock_stunning,
        coronary.injury,
        coronary.energy_failure,
    )
    if (
        after != before
        and (
            abs(after[0] - before[0]) > 1e-6
            or abs(after[1] - before[1]) > 1e-6
            or abs(after[2] - before[2]) > 1e-6
            or abs(after[3] - before[3]) > 1e-6
            or abs(after[4] - before[4]) > 1e-6
        )
    ):
        if invalidate_cache:
            hemo.invalidate_state_cache()
        else:
            hemo._cached_state = None


def sync_monitor_baselines(engine: SimulationEngine) -> None:
    """Derive monitor baselines from the current physiologic snapshot."""
    from . import monitors as monitor_core
    from . import runtime as runtime_core

    state = engine.state
    loc_val = loss_of_response(engine)
    tol_val = stimulus_tolerance(engine)
    engine._tol_current = tol_val
    cortical = engine.cerebral.cortical_function
    drug_bis = engine.bis.compute_bis(
        bis_effective_hypnotic_ce(engine),
        state.mac_sevo,
        state.ketamine_ce,
        state.opioid_ce,
        temp_c=state.temp_c,
    )
    nx_scale = 1.0 - 0.55 * engine.neuraxial.unconsciousness
    stim_bis = runtime_core.stimulus_effects(engine, 0.0).bis
    arousal = stim_bis * engine.bis._hypothermia_eeg_keep(state.temp_c) if stim_bis > 0.0 else stim_bis
    bis_val = clamp((drug_bis + arousal) * cortical * nx_scale, 0.0, 100.0)
    hemo_state = engine.hemo.state
    cardiac_sample = seed_arterial_monitors(
        engine, hemo_state, hr=state.hr, map_mmhg=state.map, sv_ml=state.sv,
    )
    engine.ecg.invalidate_cached_window()
    engine.airway_sensor.seed(state.paw, state.flow, state.volume)
    state.bis = float(bis_val)
    state.loc = float(loc_val)
    state.tol = float(tol_val)
    capno_ok = capno_sampling_connected(engine)
    state.capno_co2 = float(engine.capno.co2) if capno_ok else 0.0
    state.ecg_voltage = state.pleth_voltage = 0.0
    state.display_hr = float(cardiac_sample.display_hr)
    state.display_bis = float(bis_val)
    state.display_cvp = float(state.cvp)
    if capno_ok:
        engine.etco2_readout.seed(
            state.etco2,
            et_gases=(state.et_o2, state.et_sevo, state.et_n2o, state.et_mac),
        )
    else:
        engine.etco2_readout.seed(0.0, et_gases=(0.0, 0.0, 0.0, 0.0))
        state.etco2 = 0.0
    state.etco2_signal_valid = engine.etco2_readout.valid
    if not engine.etco2_readout.gas_valid or not capno_ok:
        state.et_o2 = state.et_sevo = state.et_n2o = state.et_mac = 0.0
    state.display_etco2 = float(state.etco2) if capno_ok else 0.0
    eff_compressions = bool(hemo_state.compressions)
    spo2_perf = monitor_core.spo2_perfusion_for_state(engine, hemo_state, state.sbp - state.dbp)
    spo2_usable = cardiac_sample.organized and spo2_perf >= 0.08 and not eff_compressions
    engine.spo2_mon.signal_valid = spo2_usable
    state.spo2_signal_valid = spo2_usable
    spo2_src = pulse_ox_target_spo2(engine)
    engine.spo2_mon.reset_delay(float(spo2_src))
    if state.spo2_signal_valid:
        state.spo2 = float(spo2_src)
        state.display_spo2 = float(spo2_src)
        engine.spo2_mon.display_saturation = float(spo2_src)
        engine.spo2_mon.seed_pulses(
            cardiac_sample.display_hr,
            spo2_perf,
            stroke_fraction=cardiac_sample.stroke_fraction,
            elapsed_s=cardiac_sample.elapsed_s,
        )
        monitor_core._project_pulse_oximetry(state, engine.spo2_mon)
    else:
        engine.spo2_mon.display_saturation = None
        engine.spo2_mon.clear_pulses()
        state.spo2 = state.display_spo2 = 0.0
        state.pulse_rate = state.perfusion_index = 0.0
    prop_bis, adjunct_bis, eto_bis, midaz_bis, remim_bis = bis_hypnotic_inputs(engine)
    engine.bis.initialize(
        drug_bis,
        cortical_function=cortical * nx_scale,
        ce_prop=prop_bis,
        ce_adjunct=adjunct_bis,
        ce_etomidate=eto_bis,
        ce_midazolam=midaz_bis,
        ce_remimazolam=remim_bis,
        mac_sevo=state.mac_sevo,
        ce_ketamine=state.ketamine_ce,
        ce_opioid=state.opioid_ce,
        temp_c=state.temp_c,
        ce_dex=state.dexmedetomidine_ce,
        dex_relax=engine.bis._dex_relax,
        disturbance_bis=stim_bis,
    )
    engine.smooth_bis = state.bis
    engine._bis_noise = 0.0


def sync_state_from_models(engine: SimulationEngine) -> None:
    """Derive the public SimulationState from current subsystem state."""
    state = engine.state
    state.temp_c = float(state.temp_c)
    mix = inspired_gas_mixture(engine)
    sync_inspired_gas(engine)
    engine._tracheal_gas = mix
    sync_inhaled_agents(engine)
    sync_pk_state(engine)
    state.shivering = float(engine.thermal.shiver_level)
    sync_thermal_metabolism(engine)
    hemo_state = engine.hemo.state
    state.loc = float(loss_of_response(engine))
    resp_state = step_respiration(engine, 0.0, hemo_state.co)
    # Sync inhaled end-tidal gases after step_respiration updates alveolar deadspace.
    sync_inhaled_agents(engine)
    project_runtime_physiology(engine, build_snapshot_from_models(
        engine, hemo_state, resp_state, pit_estimate=compute_pit_estimate(engine, 0.0),
    ))
    sync_monitor_baselines(engine)
    step_coronary_from_state(engine, 0.0, hemo_state, resp_state.sao2)
    project_coronary_state(engine, hemo_state)
