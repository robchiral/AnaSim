from __future__ import annotations

import math
from typing import TYPE_CHECKING

from anasim.core.action_log import ACTION_EVENT_START, ACTION_EVENT_STOP
from anasim.core.constants import (
    ARREST_CO_L_MIN,
    ARREST_CONFIRM_S,
    ARREST_HR_BPM,
    ARREST_MAP_MMHG,
    ARREST_PULSE_PRESSURE_MMHG,
    BLOOD_VOLUME_MIN,
    CPB_REPERFUSION_FLOW_L_MIN,
    O2_FLUSH_FLOW_L_MIN,
    PULSELESS_VT_MAP_MMHG,
    VT_MIN,
)
from anasim.core.enums import PULSELESS_RHYTHMS, RhythmType
from anasim.core.utils import (
    advance_arterial_lag,
    clamp,
    clamp01,
    commit_arterial_step,
    hill_function,
)
from anasim.extracorporeal.oxygenator import recirculation_fraction
from anasim.extracorporeal.system import watershed_ecmo_fractions
from anasim.machine.ventilator import (
    BAG_TI_MAX_S,
    MIN_DELIVERABLE_PRESSURE_CMH2O,
    MIN_DELIVERABLE_RR,
    MIN_DELIVERABLE_TV_ML,
    VOLUME_TARGETED,
)
from anasim.monitors.arterial import MIN_PULSE_PRESSURE_MMHG
from anasim.patient.pd.anesthesia import (
    EXTUBATION_INTENSITY,
    _nonneg_drug_value,
    opioid_equivalent,
)
from anasim.patient.pd.nmba import (
    magnesium_muscle_strength,
    succinylcholine_laryngeal_spasm_factor,
    succinylcholine_twitch_fraction,
)
from anasim.patient.pk_models import _EpiduralAbsorptionPK
from anasim.physiology.airway_crisis import ESOPHAGEAL_RETURN_FRACTION
from anasim.physiology.blood_chemistry import plasma_bicarbonate, standard_base_excess
from anasim.physiology.disturbances import DisturbanceEffects, Disturbances
from anasim.physiology.hemo_volume import MAX_HEMATOCRIT
from anasim.physiology.methemoglobin import (
    methylene_blue_ntg_sgc_keep,
    methylene_blue_vasoplegia_svr_factor,
)
from anasim.physiology.thermal import (
    dex_shivering_shift_c,
    dex_vasoconstriction_shift_c,
)
from anasim.physiology.toxicity import SILENT_BLOCK

from .monitors import (
    _finish_monitor_alarms,
    _project_pulse_oximetry,
    _step_bis_display,
    _step_nmb_monitor,
    average_cvp,
    compute_capno_light,
    spo2_perfusion_and_delay_for_state,
    step_monitors,
    update_nibp,
    waveform_substeps,
)
from .projection import (
    DEADSPACE_APNEIC_STPD_L,
    PhysiologyStepState,
    StepGasCache,
    _effective_phase2_fade,
    advance_tracheal_gas,
    airway_reflex_hypnotic_ce,
    airway_reflex_tolerance,
    arterial_perfusion_thresholds,
    arterial_ph_and_ica,
    arterial_static_pressure,
    arterial_transducer_offset_mmhg,
    assisted_positive_pressure,
    blood_viscosity_ratio,
    build_snapshot_from_models,
    cardiovascular_response_fractions,
    central_muscle_strength,
    circuit_connected,
    compute_pit_estimates,
    cpb_open_drainage_state,
    delivered_fraction,
    depth_monitor_inputs,
    effective_mask_seal,
    effective_midazolam_ce,
    effective_myocardial_temp_c,
    effective_remimazolam_ce,
    extubation_tolerance,
    has_active_cardiac_crisis,
    is_arterial_mechanical_perfusing,
    is_cpb_isolated,
    is_esophageal_intubation,
    is_infraglottic_airway,
    loss_of_response,
    mask_circuit_share,
    mask_leak,
    mask_seal_factor,
    naloxone_dose_ratio,
    nociceptive_respiratory_drive,
    physical_compression_pressures,
    project_hemodynamics,
    project_runtime_physiology,
    pulse_ox_target_spo2,
    record_resp_fluid_sync,
    reference_arterial_pressures,
    regional_arterial_gases,
    skeletal_muscle_compartment_sevo_mac,
    skeletal_muscle_n2o_mac,
    skeletal_muscle_sevo_mac,
    step_coronary_from_state,
    step_respiration,
    stimulus_response_fractions,
    stimulus_tolerance,
    succinylcholine_central_ce,
    sync_inhaled_agents,
    sync_inspired_gas,
    sync_neuromuscular_state,
    sync_pk_state,
    thermal_hypnotic_ce,
    thermal_mac,
    ventilator_active,
    ventilator_delivers_positive_pressure,
)
from .state import AirwayStatus, AirwayType

if TYPE_CHECKING:
    from anasim.physiology.hemodynamics import HemoState

    from .engine import SimulationEngine

# Mean airway pressure is smoothed before it sets intrathoracic pressure, while
# spontaneous inspiratory effort is breath-averaged across step sizes.
MEAN_PAW_TAU_S = 0.25
MEAN_EFFORT_TAU_S = 1.5
# Typical one-handed bag squeeze pressure that can vent surplus FGF through the
# APL valve; APL settings above 20 cmH2O (or FGF exceeding squeeze rate) trap
# gas and raise baseline PEEP.
BAG_VENT_PRESSURE_CMH2O = 20.0
_ZERO_DISTURBANCE = DisturbanceEffects()


class _CoronarySubstepHook:
    """Reusable substep callback for HemodynamicModel.step to avoid per-step closure allocation."""

    __slots__ = ("engine", "sao2")

    def __init__(self, engine: SimulationEngine) -> None:
        self.engine = engine
        self.sao2 = 0.0

    def __call__(self, sub_dt: float, sub_state, sub_lap_tm: float) -> None:
        step_coronary_from_state(
            self.engine, sub_dt, sub_state, self.sao2,
            lap_tm=sub_lap_tm, invalidate_cache=False,
        )


def _sync_pk_circulation(engine: SimulationEngine, circ: float) -> None:
    if circ != engine._last_pk_circulation or circ != engine._pk_propofol.circulation:
        for model in engine._pk_all_models:
            model.circulation = circ
        engine._last_pk_circulation = circ
    hemo = engine.hemo
    engine._pk_adenosine.av_block_pause = (
        hemo.adenosine_av_block >= hemo.config.adenosine_pause_threshold
        and hemo.rhythm_type not in PULSELESS_RHYTHMS
        and hemo.rhythm_type is not RhythmType.VTACH
        and not engine.state.cardiac_arrest
        and not hemo._electrically_silent
        and not hemo._cardioplegia_arrest
    )


def _step_monitors_light(
    engine: SimulationEngine,
    dt: float,
    hemo_state,
    resp_state,
    disturbances: DisturbanceEffects,
) -> None:
    """Fast scalar monitor update for update_monitors=False stepping without 100 Hz waveforms."""
    engine._monitors_were_light = True
    state = engine.state
    state.respiratory_fatigue = float(engine.resp_mech.effort.muscle.fatigue)
    mac_sevo = engine.pk_sevo.state.mac
    (prop_bis, adjunct_bis, eto_bis, midaz_bis, remim_bis), loc_val, tol_val = depth_monitor_inputs(engine, mac_sevo)
    bis_val = engine.bis.step(
        dt,
        prop_bis,
        mac_sevo=mac_sevo,
        cortical_function=engine.cerebral.cortical_function * (1.0 - 0.55 * engine.neuraxial.unconsciousness),
        ce_ketamine=state.ketamine_ce,
        ce_opioid=state.opioid_ce,
        temp_c=state.temp_c,
        disturbance_bis=disturbances.bis,
        ce_adjunct=adjunct_bis,
        ce_etomidate=eto_bis,
        ce_midazolam=midaz_bis,
        ce_remimazolam=remim_bis,
        ce_dex=state.dexmedetomidine_ce,
    )
    _step_bis_display(engine, dt, bis_val)
    state.loc = loc_val
    engine._tol_current = tol_val
    state.tol = tol_val
    defib = engine.defibrillator
    cardiac_sample = engine.cardiac_cycle.current
    beats_in_step = 0
    beat_events: list[tuple[float, float, float]] = []
    if dt > 0.0:
        conduction_failure = engine.hemo.coronary.energy_failure
        if defib.waiting_for_r:
            substeps = waveform_substeps(dt)
            sub_dt = dt / substeps
            start_time = state.time
            for index in range(substeps):
                base_off = index * sub_dt
                cardiac_sample = engine.cardiac_cycle.step(
                    sub_dt, hemo_state.hr, hemo_state.rhythm_type, conduction_failure,
                    paced_capture=hemo_state.paced_capture,
                )
                beats_in_step += engine.cardiac_cycle._last_beats_started
                beat_events.extend(
                    (base_off + off, rr_s, sf) for off, rr_s, sf in engine.cardiac_cycle._last_beat_events
                )
                prev_rhythm = hemo_state.rhythm_type
                if engine.step_defibrillator(start_time + (index + 1) * sub_dt, cardiac_sample):
                    hemo_state = engine.hemo.state
                    project_hemodynamics(engine, hemo_state)
                    if hemo_state.rhythm_type != prev_rhythm:
                        cardiac_sample = engine.cardiac_cycle.seed(
                            hemo_state.hr, hemo_state.rhythm_type, paced_capture=hemo_state.paced_capture,
                        )
                    rem_dt = dt - (index + 1) * sub_dt
                    if rem_dt > 1e-9:
                        rem_base = (index + 1) * sub_dt
                        cardiac_sample = engine.cardiac_cycle.step(
                            rem_dt, hemo_state.hr, hemo_state.rhythm_type, engine.hemo.coronary.energy_failure,
                            paced_capture=hemo_state.paced_capture,
                        )
                        beats_in_step += engine.cardiac_cycle._last_beats_started
                        beat_events.extend(
                            (rem_base + off, rr_s, sf) for off, rr_s, sf in engine.cardiac_cycle._last_beat_events
                        )
                    break
                if not defib.waiting_for_r:
                    rem_dt = dt - (index + 1) * sub_dt
                    if rem_dt > 1e-9:
                        rem_base = (index + 1) * sub_dt
                        cardiac_sample = engine.cardiac_cycle.step(
                            rem_dt, hemo_state.hr, hemo_state.rhythm_type, conduction_failure,
                            paced_capture=hemo_state.paced_capture,
                        )
                        beats_in_step += engine.cardiac_cycle._last_beats_started
                        beat_events.extend(
                            (rem_base + off, rr_s, sf) for off, rr_s, sf in engine.cardiac_cycle._last_beat_events
                        )
                    break
        else:
            cardiac_sample = engine.cardiac_cycle.step(
                dt, hemo_state.hr, hemo_state.rhythm_type, conduction_failure,
                paced_capture=hemo_state.paced_capture,
            )
            beats_in_step = engine.cardiac_cycle._last_beats_started
            beat_events = list(engine.cardiac_cycle._last_beat_events)
    state.display_hr = float(max(0.0, cardiac_sample.display_hr))
    sbp, dbp = reference_arterial_pressures(engine, hemo_state, include_tamponade=True)
    map_val = float(hemo_state.map)
    comp_press = physical_compression_pressures(engine, hemo_state)
    physical_cpr = comp_press is not None and comp_press[3]
    tamp = engine.tamponade
    if tamp.is_present and not hemo_state.compressions and not physical_cpr and hemo_state.sv > 0.0 and hemo_state.intrinsic_co > 0.0:
        if tamp.arterial_sbp_delta_mmhg != 0.0:
            art_stat = arterial_static_pressure(hemo_state)
            map_val = max(art_stat, map_val + 0.65 * tamp.arterial_sbp_delta_mmhg)
    sbp_val = float(sbp)
    dbp_val = float(dbp)
    if (
        comp_press is None
        and (hemo_state.rhythm_type in PULSELESS_RHYTHMS or hemo_state.sv <= 0.0 or hemo_state.hr <= 0.0)
    ):
        sbp_val = dbp_val = map_val
    else:
        if sbp_val < map_val:
            sbp_val = map_val
        if dbp_val > map_val:
            dbp_val = map_val
    state.sbp = sbp_val
    state.dbp = dbp_val
    art_zero = arterial_transducer_offset_mmhg(engine)
    state.arterial_transducer_level = engine.config.arterial_transducer_level
    state.arterial_transducer_offset_mmhg = float(art_zero)
    state.art_map = max(0.0, map_val - art_zero)
    state.art_pressure = max(0.0, map_val - art_zero)
    pp_light = sbp_val - dbp_val
    art_pulsatile = (
        math.isfinite(pp_light)
        and pp_light >= MIN_PULSE_PRESSURE_MMHG
        and (
            (hemo_state.rhythm_type not in PULSELESS_RHYTHMS and hemo_state.sv > 0.0 and hemo_state.hr > 0.0)
            or (comp_press is not None and comp_press[3])
        )
    )
    state.art_sbp = max(0.0, sbp_val - art_zero) if art_pulsatile else math.nan
    state.art_dbp = max(0.0, dbp_val - art_zero) if art_pulsatile else math.nan
    venous_mean = float(hemo_state.venous_pressure) if math.isfinite(hemo_state.venous_pressure) else 0.0
    average_cvp(state, venous_mean, dt)
    connected = circuit_connected(engine)
    kept = delivered_fraction(engine) if connected else 0.0
    compute_capno_light(
        engine, resp_state, dt,
        cpr_oscillating=bool(hemo_state.compressions),
        port_share=kept,
    )
    spo2_perf, spo2_delay_scale = spo2_perfusion_and_delay_for_state(engine, hemo_state, pp_light)
    engine.ecg.invalidate_cached_window()
    if dt > 0.0 and engine.ecg._shock_artifact_s > 0.0:
        engine.ecg._shock_artifact_s = max(0.0, engine.ecg._shock_artifact_s - dt)
    spo2_src = pulse_ox_target_spo2(engine)
    spo2_mon = engine.spo2_mon
    cpr_artifact = bool(hemo_state.compressions)
    if dt > 0.0:
        disp_spo2 = spo2_mon.step_light(
            dt,
            cardiac_sample.organized,
            beats_in_step,
            cardiac_sample.elapsed_s,
            cardiac_sample.rr_interval_s,
            cardiac_sample.stroke_fraction,
            float(spo2_src),
            spo2_perf,
            spo2_delay_scale,
            cpr_artifact=cpr_artifact,
            beat_events=beat_events,
        )
    else:
        disp_spo2 = float(spo2_mon.display_saturation if spo2_mon.display_saturation is not None else spo2_src)
    engine._light_airway_baseline = (float(state.paw), float(state.flow), float(state.volume))
    state.spo2_signal_valid = bool(spo2_mon.signal_valid)
    if state.spo2_signal_valid:
        state.spo2 = state.display_spo2 = float(disp_spo2)
    else:
        state.spo2 = state.display_spo2 = 0.0
    _project_pulse_oximetry(state, spo2_mon)
    update_nibp(engine, dt, engine.hemo.state)
    _step_nmb_monitor(engine, dt)
    _finish_monitor_alarms(
        engine, dt, sealed=connected, loc_val=loc_val, mac_sevo=mac_sevo,
    )


def _commit_pk_interaction_pools(engine: SimulationEngine, circulation: float) -> None:
    """Commit unstepped PK drug-drug interaction pool deltas under the given circulation."""
    prop_c1 = engine._pk_propofol.state.c1
    midaz_c1 = engine._pk_midazolam.state.c1
    remi_c1 = engine._pk_remi.state.c1
    neo_c1 = engine._pk_neostigmine.state.c1
    neo_ce_nmj = engine._pk_neostigmine.state.ce_nmj
    sux_c1 = engine._pk_succinylcholine.state.c1
    if prop_c1 or engine._inter_prop_cp or engine._last_inter_prop_cp:
        engine._inter_prop_cp = max(
            0.0, commit_arterial_step(engine._inter_prop_cp, engine._last_inter_prop_cp, prop_c1, circulation),
        )
    if midaz_c1 or engine._inter_midaz_cp or engine._last_inter_midaz_cp:
        engine._inter_midaz_cp = max(
            0.0, commit_arterial_step(engine._inter_midaz_cp, engine._last_inter_midaz_cp, midaz_c1, circulation),
        )
    if remi_c1 or engine._inter_remi_c1 or engine._last_inter_remi_c1:
        engine._inter_remi_c1 = max(
            0.0, commit_arterial_step(engine._inter_remi_c1, engine._last_inter_remi_c1, remi_c1, circulation),
        )
    if neo_c1 or engine._inter_neo_c1 or engine._last_inter_neo_c1:
        engine._inter_neo_c1 = max(
            0.0, commit_arterial_step(engine._inter_neo_c1, engine._last_inter_neo_c1, neo_c1, circulation),
        )
    if neo_ce_nmj or engine._inter_neo_ce_nmj or engine._last_inter_neo_ce_nmj:
        engine._inter_neo_ce_nmj = max(
            0.0, commit_arterial_step(engine._inter_neo_ce_nmj, engine._last_inter_neo_ce_nmj, neo_ce_nmj, circulation),
        )
    if sux_c1 or engine._inter_sux_c1 or engine._last_inter_sux_c1:
        engine._inter_sux_c1 = max(
            0.0, commit_arterial_step(engine._inter_sux_c1, engine._last_inter_sux_c1, sux_c1, circulation),
        )
    engine._last_inter_prop_cp = prop_c1
    engine._last_inter_midaz_cp = midaz_c1
    engine._last_inter_remi_c1 = remi_c1
    engine._last_inter_neo_c1 = neo_c1
    engine._last_inter_neo_ce_nmj = neo_ce_nmj
    engine._last_inter_sux_c1 = sux_c1


def sync_all_circulation(
    engine: SimulationEngine,
    circulation: float | None = None,
    *,
    defer_coag_volumes: bool = False,
    only_if_changed: bool = False,
) -> float:
    """Synchronize instantaneous circulation across fluids, labs, coagulation, and PK models."""
    hemo = engine.hemo
    circ = hemo.circulation_fraction() if circulation is None else clamp01(circulation)
    prior_pk_circ = engine._pk_propofol.circulation
    fluids = hemo.fluids
    glu = engine.glucose
    lac = engine.lactate
    methb = engine.methemoglobin
    coag = engine.coagulation
    fc0 = engine.resp._fluid_composition[0]
    hb_tol = 1e-4 * max(1.0, abs(fc0))
    if (
        only_if_changed
        and not defer_coag_volumes
        and circ == 1.0
        and prior_pk_circ == 1.0
        and getattr(engine, "_last_synced_circulation", None) == 1.0
        and engine._last_pk_circulation == 1.0
        and fluids._circulation == 1.0
        and fluids._arterial_synced
        and fluids._blood_sync.is_empty()
        and abs(hemo.blood_volume / 1000.0 - engine.resp.gas_transport.blood_volume) <= 1e-6
        and abs(hemo.hb_conc - fc0) <= hb_tol
        and glu._circulation == 1.0
        and lac._circulation == 1.0
        and methb._circulation == 1.0
        and coag._circulation == 1.0
    ):
        _commit_pk_interaction_pools(engine, 1.0)
        return circ
    _commit_pk_interaction_pools(engine, prior_pk_circ)
    resp = engine.resp
    if (
        not fluids._blood_sync.is_empty()
        or abs(hemo.blood_volume / 1000.0 - resp.gas_transport.blood_volume) > 1e-6
        or abs(hemo.hb_conc - fc0) > hb_tol
    ):
        pulm_flow = hemo.state.pulmonary_flow if engine.extracorporeal.is_active else None
        hb_now = hemo.hb_conc
        hct_now = hemo.get_hematocrit()
        bv_now = hemo.blood_volume
        resp.sync_fluid_balance_now(
            hb_now,
            hct_now,
            bv_now,
            circulation=prior_pk_circ,
            pulmonary_flow=pulm_flow,
        )
        record_resp_fluid_sync(engine, hb_now, hct_now, bv_now, prior_pk_circ, pulm_flow)
    fluids.sync_circulation(circ, ph=resp.state.ph_37)
    glu.sync_circulation(
        circ,
        fluids,
        exo_insulin_cp=engine._pk_insulin.state.c1,
    )
    lac.sync_circulation(
        circ,
        volume_l=fluids.lactate_volume_l,
        lost_plasma_l=fluids.consume_lactate_loss_l(),
        infused_lactate_mmol=fluids.infused_l_lactate_mmol,
    )
    methb.sync_circulation(circ)
    coag.sync_circulation(
        circ,
        heparin_pk=engine._pk_heparin,
        protamine_pk=engine._pk_protamine,
        plasma_volume_ml=hemo.coag_plasma_volume_ml,
        blood_volume_ml=hemo.coag_blood_volume_ml,
        capillary_leak_ml=hemo.capillary_protein_leak_ml,
        commit_volumes=not defer_coag_volumes,
        txa_plasma_mg_l=engine._pk_txa.state.c1,
        hematocrit=hemo.arterial_hematocrit,
        baseline_hct=hemo.baseline_hct,
    )
    _sync_pk_circulation(engine, circ)
    engine._last_synced_circulation = circ
    return circ


def _prepare_extracorporeal_step(engine: SimulationEngine, dt: float) -> tuple[float | None, bool]:
    """Apply closed-circuit drainage limits or advance the CPB reservoir step.

    Returns (cpb_mean_pump_flow_or_None, drainage_limit_applied).
    """
    ecmo = engine.extracorporeal
    hemo = engine.hemo
    if ecmo.is_active and not ecmo.is_cpb:
        ecmo.apply_closed_circuit_drainage_limit(
            hemo._calc_stressed_volume(),
            hemo.patient_blood_volume,
            BLOOD_VOLUME_MIN,
            vr_max_l_min=hemo.closed_circuit_vr_max_l_min(),
        )
        return None, True
    if ecmo.is_cpb:
        stressed_ml, eff_mcfp, drain_cond_scale, back_p = hemo.cpb_venous_drainage_inputs()
        min_pat_bv = max(BLOOD_VOLUME_MIN, hemo.unstressed_volume * 0.80)
        _, mean_cpb_pump = ecmo.compute_cpb_reservoir_step(
            dt,
            stressed_ml,
            eff_mcfp,
            hemo.patient_blood_volume,
            min_pat_bv,
            venous_compliance_ml_mmhg=hemo.cv,
            drain_conductance_scale=drain_cond_scale,
            outflow_backpressure_mmhg=back_p,
        )
        pending_res_ml = engine._pending_cpb_reservoir_volume_ml()
        hemo.extracorporeal_volume_ml = max(0.0, ecmo.total_circuit_mixing_volume_ml - pending_res_ml)
        return mean_cpb_pump, False
    return None, False


def step_simulation(engine: SimulationEngine, dt: float, *, update_monitors: bool = True) -> None:
    if not math.isfinite(dt):
        raise ValueError("dt must be finite")
    if dt <= 0.0:
        return
    flush_rem = engine._o2_flush_remaining_s
    if 1e-9 < flush_rem < dt - 1e-9:
        base_time = engine.state.time
        step_simulation(engine, flush_rem, update_monitors=update_monitors)
        engine.state.time = round(base_time + flush_rem, 9)
        step_simulation(engine, dt - flush_rem, update_monitors=update_monitors)
        engine.state.time = base_time
        return
    max_sub_dt: float | None = None
    if dt > 0.25 and (
        (engine._pk_succinylcholine.state.c1 > 0.05 and engine.hemo.circulation_fraction() > 0.0)
        or engine._pk_adenosine.has_mass()
        or engine._o2_flush_remaining_s > 0.0
        or engine._manual_breath_requested
        or engine.vent.manual_breath_active
        or (engine.resp.state.apnea and engine.state.sao2 < 75.0)
        or (engine.resp._apneic_gas_deficit_l > 1e-3 and engine.airway_status.patency > 0.0)
        or (engine.circuit.reservoir_volume < 0.05 and circuit_connected(engine))
        or ((engine.vent.is_on or engine.bag_mask_active) and engine.resp.state.va < 0.1 and engine.airway_status.patency > 0.0)
        or (
            engine.toxicity.last_severity > 0.05
            or engine._pk_bupivacaine.state.c1 > 0.5
            or engine._pk_ropivacaine.state.c1 > 0.5
            or engine._pk_lidocaine.state.c1 > 3.0
        )
        or (
            abs(
                (
                    engine.pk_sevo._recorded_fi_agent
                    if engine.pk_sevo._recorded_fi_agent is not None
                    else engine.circuit.composition.fi_agent
                )
                - engine.pk_sevo.state.p_alv
            )
            > 0.015
            or abs(engine.circuit.composition.fin2o - engine.pk_n2o.state.p_alv) > 0.05
        )
        or (engine.active_hemorrhage and engine.hemorrhage_rate_ml_min > 500.0)
    ):
        max_sub_dt = 0.25
    elif (
        dt > 0.5
        and circuit_connected(engine)
        and engine.circuit.fgf_o2 + engine.circuit.fgf_air + engine.circuit.fgf_n2o < 0.1
    ):
        max_sub_dt = 0.5
    if max_sub_dt is not None:
        n_sub = max(2, math.ceil(dt / max_sub_dt))
        sub_dt = dt / n_sub
        base_time = engine.state.time
        for idx in range(n_sub):
            engine.state.time = round(base_time + idx * sub_dt, 9)
            _step_simulation_once(engine, sub_dt, update_monitors=update_monitors)
        engine.state.time = base_time
        return
    _step_simulation_once(engine, dt, update_monitors=update_monitors)


def _step_simulation_once(engine: SimulationEngine, dt: float, *, update_monitors: bool = True) -> None:
    if dt <= 0.0:
        return
    state = engine.state
    # Apply extracorporeal reservoir/drainage flow throttling and pending prime/reservoir mixing
    # before computing pre-step circulation or PK covariates so CPB/ECMO flow and volume changes
    # take effect on the same step across all subsystems.
    ecmo = engine.extracorporeal
    hemo = engine.hemo
    cpb_flow_override, drainage_limit_applied = _prepare_extracorporeal_step(engine, dt)
    if ecmo.is_arterial_support:
        ecmo_art_flow_pre = cpb_flow_override if cpb_flow_override is not None else ecmo.state.blood_flow_l_min
        ecmo_ven_drain_pre = ecmo.state.venous_drainage_l_min if ecmo.is_cpb else ecmo_art_flow_pre
        cpb_open_pre, cpb_res_pre = cpb_open_drainage_state(
            engine, ecmo_art_flow_pre, ecmo_ven_drain_pre,
        )
        if (
            abs(ecmo_art_flow_pre - hemo._ecmo_arterial_flow_l_min) > 1e-9
            or abs(ecmo_ven_drain_pre - hemo._ecmo_venous_drain_l_min) > 1e-9
            or cpb_open_pre != hemo._cpb_open_drainage
            or abs(cpb_res_pre - hemo._cpb_reservoir_ml) > 1e-9
        ):
            hemo._ecmo_arterial_flow_l_min = ecmo_art_flow_pre
            hemo._ecmo_venous_drain_l_min = ecmo_ven_drain_pre
            hemo._cpb_open_drainage = cpb_open_pre
            hemo._cpb_reservoir_ml = cpb_res_pre
            hemo.invalidate_state_cache()
        if engine._pending_cpb_reperfusion is not None and ecmo.is_cpb and not ecmo.state.aortic_cross_clamp:
            if (ecmo_art_flow_pre + max(0.0, hemo.state.intrinsic_co)) > CPB_REPERFUSION_FLOW_L_MIN and ecmo.cardioplegia.protection < 0.25:
                engine._trigger_pending_cpb_reperfusion()
    if ecmo.is_active and engine._pending_cpb_reservoir_fluids and dt > 0.0:
        if ecmo.is_cpb:
            q_mix_art = cpb_flow_override if cpb_flow_override is not None else ecmo.state.blood_flow_l_min
            q_mix = 0.0 if is_cpb_isolated(engine, q_mix_art) else max(0.0, q_mix_art)
        else:
            q_mix = max(0.0, ecmo.state.blood_flow_l_min)
        if q_mix > 0.0:
            mix_circ = hemo.circulation_fraction(hemo.state.co)
            sync_all_circulation(engine, mix_circ)
            engine._mix_pending_cpb_reservoir_fluids(q_mix * 1000.0 * dt / 60.0)
    update_shivering(engine, dt)
    # hemo.state includes a rhythm change or extracorporeal flow update made before stepping.
    hemo_pre = hemo.state
    cardiac_output = hemo_pre.co
    pre_circ = hemo.circulation_fraction(cardiac_output)
    nx = engine.neuraxial
    if (
        nx.active
        or nx.epidural_infusion_ml_hr > 0.0
        or nx.sensory_level > 0.0
        or nx.motor_level > 0.0
        or nx.unconsciousness > 0.0
        or nx.absorbed_epi_ng_ml > 0.0
    ):
        was_high_spinal = engine.event_active("high_spinal")
        nx.step(
            dt,
            circulation=pre_circ,
            trendelenburg_level=hemo.trendelenburg_level,
            reverse_trend_level=hemo.reverse_trend_level,
            sitting_level=hemo.sitting_level,
        )
        if not was_high_spinal and engine.event_active("high_spinal"):
            engine.actions.record(state.time, ACTION_EVENT_START, label="high_spinal")
    if nx.epidural_catheter and nx.epidural_infusion_ml_hr > 0.0:
        epi_pk = engine.pk.get(nx.epidural_infusion_drug)
        if isinstance(epi_pk, _EpiduralAbsorptionPK):
            engine._activate_pk_key(nx.epidural_infusion_drug)
            epi_dose_mg = nx.epidural_infusion_ml_hr * nx.epidural_infusion_conc_pct * 10.0 * (dt / 3600.0)
            epi_pk.add_epidural_dose(epi_dose_mg, with_epinephrine=False)
    if engine.magnesium_infusion_g_hr > 0.0:
        mg_g = engine.magnesium_infusion_g_hr * (dt / 3600.0)
        engine.magnesium_infused_g += mg_g
        hemo.fluids.give_magnesium_sulfate(mg_g * 4.05729, circulation=pre_circ, bolus_push_s=0.0)
    engine.thermal.update_depth(
        state.temp_c, thermal_hypnotic_ce(engine), thermal_mac(engine),
        ce_dex=engine._pk_dexmedetomidine.state.ce_response,
    )
    if (
        engine._has_active_stimulus()
        or (engine.pacemaker.is_on and engine.pacemaker.route == "transcutaneous")
    ):
        engine._tol_current = stimulus_tolerance(engine)

    disturbance_complete = _disturbance_completes_during_step(engine, dt)
    sync_all_circulation(engine, pre_circ, only_if_changed=True)
    maint_ml = (engine.maintenance_fluid_rate_ml_min / 60.0) * dt if engine.maintenance_fluid_rate_ml_min > 0.0 else 0.0
    defer_maint = 0.0 < maint_ml < 1.0
    bv_before_dist = hemo.blood_volume
    tde_before_dist = hemo.tde_sv
    anaph_before = hemo.anaphylaxis_severity
    sepsis_before = hemo.sepsis_severity
    has_non_maint_dist = bool(
        engine.active_hemorrhage or engine.pending_infusions or engine.lipid_infusion_ml_min > 0.0
    )
    disturbances = step_disturbances(engine, dt, apply_maintenance=not defer_maint)
    pre_hemo_state = (
        hemo_pre
        if (
            not has_non_maint_dist
            and hemo.anaphylaxis_severity == anaph_before
            and hemo.sepsis_severity == sepsis_before
            and hemo.tde_sv == tde_before_dist
            and hemo.blood_volume == bv_before_dist
        )
        else None
    )
    update_pk_covariates(engine, cardiac_output, dt=dt)

    step_tci(engine, dt)
    if (
        engine.airway_crisis.trauma_obstruction > 0.0
        or engine.airway_crisis.anaphylaxis_edema > 0.0
        or engine.anaphylaxis.severity >= 0.50
    ):
        anaph_b2_dr = _beta2_dose_ratio(engine) if engine.anaphylaxis.severity >= 0.50 else 1.0
        anaph_epi_ce = state.epi_ce + engine.neuraxial.absorbed_epi_ng_ml
        engine.airway_crisis.step(
            dt,
            circulation=pre_circ,
            anaphylaxis_severity=engine.anaphylaxis.severity,
            epi_ce_ng_ml=anaph_epi_ce,
            beta2_dose_ratio=anaph_b2_dr,
        )
    update_airway_complications(engine, dt)
    fi_sevo, fi_n2o = step_machine(
        engine, dt, co_now=cardiac_output, cpb_flow_override=cpb_flow_override,
    )
    toxicity = engine.toxicity
    lidocaine = engine._pk_lidocaine
    bupivacaine = engine._pk_bupivacaine
    ropivacaine = engine._pk_ropivacaine
    tox_has_input = (
        lidocaine.state.c1 > 0.0
        or lidocaine.state.ce_neuro > 0.0
        or lidocaine.state.ce_cv > 0.0
        or bupivacaine.state.c1 > 0.0
        or bupivacaine.state.ce_neuro > 0.0
        or bupivacaine.state.ce_cv > 0.0
        or ropivacaine.state.c1 > 0.0
        or ropivacaine.state.ce_neuro > 0.0
        or ropivacaine.state.ce_cv > 0.0
        or toxicity.lipid_ml > 0.0
        or toxicity.lipid_effect > 0.0
        or toxicity.active
        or toxicity.seizure_activity > 0.0
        or toxicity.prodromal_cns > 0.0
        or toxicity.unresponsiveness > 0.0
        or toxicity.cardiac_stress > 0.0
        or toxicity.conduction_block > 0.0
        or toxicity.contractility_loss > 0.0
        or toxicity.vaso_lactate_mmol_kg_min > 0.0
        or toxicity._bupi_channel_ce > 0.0
        or toxicity._ropi_channel_ce > 0.0
        or toxicity.sympathetic_drive > 0.0
        or toxicity.neural_depression > 0.0
        or toxicity.epi_last_harm > 0.0
        or toxicity.vaso_last_harm > 0.0
        or engine.lipid_infusion_ml_min > 0.0
        or engine.infusion_rates.get("lidocaine", 0.0) > 0.0
        or lidocaine.has_mass()
        or bupivacaine.has_mass()
        or ropivacaine.has_mass()
    )
    if ecmo.is_arterial_support or engine.resp.has_regional_arterial_pools:
        art_ph_pre = regional_arterial_gases(engine, "coronary")[3]
        _, _, upper_paco2_37, upper_ph_37 = regional_arterial_gases(engine, "upper")
    else:
        resp_st = engine.resp.state
        art_ph_pre = upper_ph_37 = resp_st.ph_37
        upper_paco2_37 = resp_st.pa_co2_37
    if tox_has_input:
        toxicity.step_lipid(dt, lidocaine.circulation)
        lidocaine.effect_input_fraction = toxicity.effect_input_fraction
        bupivacaine.effect_input_fraction = toxicity.effect_input_fraction_for(
            "bupivacaine", ph=art_ph_pre, concentration_ug_ml=bupivacaine.state.c1,
        )
        ropivacaine.effect_input_fraction = toxicity.effect_input_fraction_for(
            "ropivacaine", ph=art_ph_pre, concentration_ug_ml=ropivacaine.state.c1,
        )
        # In vitro 2% Intralipid serum extraction regression (French 2011 for amiodarone
        # and fentanyl, extrapolated by logP/Vd to propofol, midazolam, nicardipine,
        # dexmedetomidine, and remimazolam in AnaSim).
        if toxicity.lipid_effect > 0.0:
            engine._pk_amiodarone.effect_input_fraction = toxicity.effect_input_fraction_for_lipophilic("amiodarone")
            engine._pk_fentanyl.effect_input_fraction = toxicity.effect_input_fraction_for_lipophilic("fentanyl")
            engine._pk_midazolam.effect_input_fraction = toxicity.effect_input_fraction_for_lipophilic("midazolam")
            engine._pk_nicardipine.effect_input_fraction = toxicity.effect_input_fraction_for_lipophilic("nicardipine")
            engine._pk_dexmedetomidine.effect_input_fraction = toxicity.effect_input_fraction_for_lipophilic("dexmedetomidine")
            engine._pk_propofol.effect_input_fraction *= toxicity.effect_input_fraction_for_lipophilic("propofol")
            engine._pk_remimazolam.effect_input_fraction *= toxicity.effect_input_fraction_for_lipophilic("remimazolam")
        else:
            engine._pk_amiodarone.effect_input_fraction = 1.0
            engine._pk_fentanyl.effect_input_fraction = 1.0
            engine._pk_midazolam.effect_input_fraction = 1.0
            engine._pk_nicardipine.effect_input_fraction = 1.0
            engine._pk_dexmedetomidine.effect_input_fraction = 1.0
    else:
        lidocaine.effect_input_fraction = 1.0
        bupivacaine.effect_input_fraction = 1.0
        ropivacaine.effect_input_fraction = 1.0
        engine._pk_amiodarone.effect_input_fraction = 1.0
        engine._pk_fentanyl.effect_input_fraction = 1.0
        engine._pk_midazolam.effect_input_fraction = 1.0
        engine._pk_nicardipine.effect_input_fraction = 1.0
        engine._pk_dexmedetomidine.effect_input_fraction = 1.0
    step_pk(
        engine, dt, fi_sevo, fi_n2o, cardiac_output,
        cpb_flow_override=cpb_flow_override, upper_ph_37=upper_ph_37,
        refresh_coag_outputs=False,
    )
    circ = engine.hemo.circulation_fraction(cardiac_output)
    if circ > 0.0 and engine._pk_succinylcholine.state.c1 > 0.01:
        engine._last_succinylcholine_time = state.time
    art_ph_37 = art_ph_pre
    target_tox_ph = art_ph_37 * circ + min(art_ph_37, engine.resp.state.venous_ph_37) * (1.0 - circ)
    if engine._tox_ph is None:
        engine._tox_ph = art_ph_37
    elif circ > 0.0 and dt > 0.0:
        engine._tox_ph += (target_tox_ph - engine._tox_ph) * -math.expm1(-dt * circ / 8.0)
    if tox_has_input:
        tox_ph = engine._tox_ph
        midaz_eff = effective_midazolam_ce(engine)
        remim_eff = effective_remimazolam_ce(engine)
        tox_sao2 = (
            regional_arterial_gases(engine, "coronary")[0]
            if (ecmo.is_arterial_support or engine.resp.has_regional_arterial_pools)
            else state.sao2
        )
        toxicity.step(
            dt, neural_ce=lidocaine.state.ce_neuro, cardiac_ce=lidocaine.state.ce_cv,
            ph=tox_ph,
            propofol_ce=state.propofol_ce, midazolam_ce=midaz_eff,
            remimazolam_ce=remim_eff,
            mac_sevo=state.mac_sevo, motor_strength=state.twitch / 100.0,
            cortical_function=engine.cerebral.cortical_function,
            mac_n2o=state.mac_n2o,
            etomidate_ce=state.etomidate_ce,
            sodium=engine.hemo.fluids.arterial_sodium,
            bupivacaine_neuro_ce=bupivacaine.state.ce_neuro,
            bupivacaine_cv_ce=bupivacaine.state.ce_cv,
            ropivacaine_neuro_ce=ropivacaine.state.ce_neuro,
            ropivacaine_cv_ce=ropivacaine.state.ce_cv,
            hr=180.0 if engine.hemo.rhythm_type == RhythmType.VFIB else hemo_pre.hr,
            epi_ce=state.epi_ce,
            vaso_ce=state.vaso_ce,
            flumazenil_ce=state.flumazenil_ce,
            txa_cp=engine.coagulation.state.txa_plasma_mg_l,
            circulation=circ,
            brainstem_viability=engine.cerebral.brainstem_viability,
            albumin_g_l=engine.hemo.effective_protein_albumin_g_l,
            aag_scale=clamp(
                min(1.0, engine.hemo.effective_protein_albumin_g_l / 42.0)
                * (0.55 + 0.45 * clamp01(engine.patient.hepatic_function)),
                0.25,
                1.5,
            ),
            potassium_meq_l=engine.hemo.effective_potassium,
            sao2_pct=tox_sao2,
        )
    if (
        not engine._last_propofol_cv_violation
        and engine.event_active("last_crisis")
        and (toxicity.conduction_block >= 0.15 or toxicity.contractility_loss >= 0.15)
    ):
        prop_rate_s = engine.infusion_rates.get("propofol", 0.0)
        prop_tci = engine.tci.get("propofol")
        if prop_rate_s > 1e-9 or (prop_tci is not None and prop_tci.target > 1e-9):
            from anasim.core.action_log import ACTION_INFUSION_RATE, ACTION_TCI_TARGET

            post_prop = engine.actions.since_event(
                "last_crisis", ACTION_INFUSION_RATE, ACTION_TCI_TARGET, labels=("propofol",),
            )
            if any(r.amount > 1e-9 for r in post_prop):
                engine._note_last_propofol_exposure(
                    rate_mcg_kg_min=(
                        prop_rate_s * 60000.0 / max(1.0, float(engine.patient.weight))
                        if prop_rate_s > 1e-9
                        else None
                    ),
                    target_ug_ml=(
                        prop_tci.target
                        if prop_tci is not None and prop_tci.target > 1e-9
                        else None
                    ),
                )
    if engine._last_crisis_pending:
        engine._last_crisis_elapsed_s += dt * circ
        la_cleared = (
            lidocaine.state.c1 < 3.0
            and bupivacaine.state.c1 < 0.8
            and ropivacaine.state.c1 < 1.2
        )
        if (
            toxicity.active
            or engine._last_crisis_elapsed_s > 60.0
            or (la_cleared and engine._last_crisis_elapsed_s > 15.0)
        ):
            engine._last_crisis_pending = False
    remi_ce = engine._pk_remi.state.ce
    brainstem_viability = engine.cerebral.brainstem_viability
    ot = engine.opioid_toxicity
    if (
        state.fentanyl_ce > 0.0
        or remi_ce > 0.0
        or state.morphine_ce > 0.0
        or state.hydromorphone_ce > 0.0
        or state.naloxone_ce > 0.0
        or ot._adapted_fast_opioid > 1e-6
        or ot._prior_opioid_occ > 1e-6
        or ot.central_rigidity > 1e-6
        or ot.withdrawal_surge > 1e-6
    ):
        opioid_raw = opioid_equivalent(
            remi_ce, state.fentanyl_ce, state.morphine_ce, state.hydromorphone_ce,
        )
        opioid_paco2 = (
            upper_paco2_37 * (state.pa_co2 / max(1e-6, engine.resp.state.pa_co2_37))
            if (ecmo.is_arterial_support or engine.resp.has_regional_arterial_pools)
            else state.pa_co2
        )
        ot.step(
            dt,
            fentanyl_ce=state.fentanyl_ce,
            remi_ce=remi_ce,
            opioid_ce_raw=opioid_raw,
            naloxone_ce=state.naloxone_ce,
            muscle_strength=central_muscle_strength(engine),
            propofol_ce=state.propofol_ce,
            midazolam_ce=effective_midazolam_ce(engine),
            remimazolam_ce=effective_remimazolam_ce(engine),
            mac_sevo=state.mac_sevo,
            surgical_stress=1.0 if engine.disturbance_active else 0.0,
            paco2=opioid_paco2,
            circulation=circ,
            cortical_function=engine.cerebral.cortical_function,
            brainstem_viability=brainstem_viability,
        )
    elif (
        ot.central_rigidity != 0.0
        or ot.rigidity != 0.0
        or ot.glottic_obstruction != 0.0
        or ot.chest_wall_stiffness_add != 0.0
        or ot.withdrawal_surge != 0.0
        or ot.heart_rate_increase != 0.0
        or ot.svr_increase != 0.0
    ):
        ot.central_rigidity = ot.rigidity = 0.0
        ot.glottic_obstruction = ot.chest_wall_stiffness_add = 0.0
        ot.withdrawal_surge = ot.heart_rate_increase = ot.svr_increase = 0.0
    methb = engine.methemoglobin
    if (
        methb.methb_fraction > 0.0
        or methb._arterial_methb > 0.0
        or methb.oxidizer_load > 0.0
        or methb._rebound_load > 0.0
        or methb._mb_optical_load_mg_kg > 0.0
        or methb._arterial_mb_optical_load > 0.0
        or methb._pending_mb_optical_load_mg_kg > 0.0
        or methb.mb_optical_dip > 0.0
        or methb.cumulative_mb_mg > methb._max_mb_mg
    ):
        methb.step(
            dt,
            methylene_blue_ce=state.methylene_blue_ce,
            circulation=circ,
        )
    else:
        if circ != methb._circulation:
            methb.sync_circulation(circ)
        methb._last_central_methb = 0.0
    engine.thermal.metabolic_factor *= toxicity.metabolic_factor
    mh = engine.malignant_hyperthermia
    if mh._susceptible or mh._active or mh.severity > 0.0 or mh._anoxic_reserve < 1.0:
        sux_muscle_cp = max(state.succinylcholine_ce, engine._inter_sux_c1)
        mh_sevo_mac = skeletal_muscle_sevo_mac(engine, include_brain_max=True)
        mh.step(
            dt,
            sevo_mac=mh_sevo_mac,
            succinylcholine_cp=sux_muscle_cp,
            dantrolene_ce=state.dantrolene_ce,
            oxygen_supply=engine.resp.oxygen_supply_fraction,
            muscle_sevo_mac=skeletal_muscle_compartment_sevo_mac(engine),
        )
    sepsis_sev = engine.sepsis.severity
    aerobic_heat_gate = clamp01(engine.resp.oxygen_supply_fraction)
    engine.thermal.metabolic_factor += (
        mh.excess_metabolism + 0.25 * sepsis_sev + engine.opioid_toxicity.metabolic_factor_add
    )
    engine.thermal.extra_heat_w = engine.hemo.fluids.lean_mass_kg * (
        mh.extra_heat_w_per_kg + 0.35 * sepsis_sev * aerobic_heat_gate
    )
    ptx = engine.pneumothorax
    if ptx.active or ptx.decompressed or ptx.air_volume_l > 1e-5 or ptx.n2o_volume_l > 1e-5:
        ptx_connected = circuit_connected(engine) and not is_esophageal_intubation(engine)
        vent_on = ventilator_active(engine)
        vent_delivers_ppv = ventilator_delivers_positive_pressure(engine)
        vent_ppv = vent_delivers_ppv or (vent_on and engine.vent.settings.peep > 1.0)
        apl_cpap = not vent_on and (engine._apl_pressure > 1.0 or engine.resp_mech.peep > 1.0)
        ptx_ppv = ptx_connected and (vent_ppv or assisted_positive_pressure(engine) or apl_cpap)
        spont_breathing = (
            not engine.resp.state.apnea
            and engine.resp.state.vt > VT_MIN
        )
        if not ptx_connected:
            ptx_mean_paw = 0.0
            ptx_peak_paw = 0.0
        elif vent_on:
            if not vent_delivers_ppv:
                ptx_mean_paw = max(engine.resp_mech.peep, engine.vent.monitors.paw_mean_recent if engine.vent.has_measured_breath else engine.current_mean_paw)
                ptx_peak_paw = max(engine.resp_mech.peep, engine.vent.paw)
            else:
                ptx_mean_paw = (
                    engine.vent.monitors.paw_mean_recent
                    if engine.vent.has_measured_breath
                    else engine.current_mean_paw
                )
                ptx_peak_paw = (
                    max(engine.vent.monitors.paw_peak, engine.resp_mech.peep, engine.vent.paw)
                    if engine.vent.has_measured_breath and engine.vent.monitors.paw_peak > 0.0
                    else max(engine.resp_mech.peep, engine.vent.paw, engine.vent.settings.peep + engine.vent.settings.p_insp)
                )
        else:
            ptx_mean_paw = (
                engine.vent.monitors.paw_mean_recent
                if engine.vent.has_measured_breath and (engine.bag_mask_active or engine.vent.manual_breath_active)
                else max(engine._apl_pressure, engine.resp_mech.peep, engine.current_mean_paw)
            )
            ptx_peak_paw = max(
                engine._apl_pressure,
                engine.resp_mech.peep,
                engine.vent.paw,
                engine.vent.monitors.paw_peak if (engine.bag_mask_active or engine.vent.manual_breath_active) else 0.0,
            )
        ptx_seal = mask_seal_factor(engine) if state.airway_mode == AirwayType.MASK else 1.0
        ptx_patency = clamp01(engine.airway_status.patency)
        ptx_peep = (engine.resp_mech.peep * ptx_seal) if ptx_connected else 0.0
        # Behind partial or complete airway obstruction, proximal Y-piece spikes are dropped
        # across the obstruction; alveolar pressure governs bronchopleural gas entry.
        if ptx_connected and ptx_patency < 1.0:
            alv_mean = max(0.0, engine.current_mean_paw)
            alv_inst = engine.resp_mech.peep + max(0.0, engine.resp_mech.elastic_pressure)
            if engine.vent.has_measured_breath and math.isfinite(engine.vent.monitors.paw_plat):
                alv_plat = engine.vent.monitors.paw_plat
            elif engine.vent.has_measured_breath:
                tv_l = max(0.0, engine.vent.monitors.tv_exp / 1000.0)
                alv_plat = max(
                    alv_inst,
                    engine.resp_mech.peep
                    + max(0.0, engine.vent.monitors.auto_peep)
                    + tv_l / max(0.005, engine.resp_mech.compliance),
                )
            else:
                alv_plat = max(engine.resp_mech.peep, alv_inst)
            obs_weight = clamp01((1.0 - ptx_patency) / 0.15)
            ptx_mean_paw += obs_weight * (min(ptx_mean_paw, alv_mean) - ptx_mean_paw)
            ptx_peak_paw += obs_weight * (min(ptx_peak_paw, max(alv_mean, alv_plat)) - ptx_peak_paw)
        ptx_mean_paw *= ptx_seal
        ptx_peak_paw *= ptx_seal
        ol = engine.one_lung
        ptx_p_alv_n2o = engine.pk_n2o.state.p_alv
        if ol.active_nonvent_lung == "right" and ol.isolation_strength > 0.0:
            iso = clamp01(ol.isolation_strength)
            nondep_cpap = max(0.0, float(ol.delivered_nondep_cpap_cmh2o))
            ptx_mean_paw = (1.0 - iso) * ptx_mean_paw + iso * nondep_cpap
            ptx_peak_paw = (1.0 - iso) * ptx_peak_paw + iso * nondep_cpap
            ptx_peep = (1.0 - iso) * ptx_peep + iso * nondep_cpap
            ptx_p_alv_n2o = (1.0 - iso) * ptx_p_alv_n2o + iso * ol._sides["right"].fn2o
            if iso >= 1.0 - 1e-6:
                spont_breathing = False
            ptx_ppv = (
                (ptx_ppv and ptx_seal > 0.0 and ptx_patency > 0.0 and (1.0 - iso) > 0.0)
                or nondep_cpap > 1.0
            ) and (ptx_peak_paw > 1.0 or ptx_mean_paw > 1.0 or ptx_peep > 1.0)
        else:
            ptx_ppv = ptx_ppv and ptx_seal > 0.0 and ptx_patency > 0.0 and (
                ptx_peak_paw > 1.0 or ptx_mean_paw > 1.0 or ptx_peep > 1.0
            )
        ptx.step(
            dt,
            ppv_active=ptx_ppv,
            spontaneous_vent_active=spont_breathing,
            mean_paw_cmh2o=ptx_mean_paw,
            peep_cmh2o=ptx_peep,
            peak_paw_cmh2o=ptx_peak_paw,
            airway_patency=ptx_patency,
            p_alv_n2o=ptx_p_alv_n2o,
            p_art_n2o=(
                engine.pk_n2o.state.p_art_upper
                if (
                    ecmo.is_arterial_support
                    or abs(engine.pk_n2o.state.p_art_upper - engine.pk_n2o.state.p_art_lower) > 1e-9
                )
                else engine.pk_n2o.state.p_art
            ),
            circulation=circ,
        )
    pulm_circ = engine.hemo.circulation_fraction(hemo_pre.pulmonary_flow)
    engine.aeration.pulmonary_circulation = pulm_circ
    emb = engine.embolism
    if (
        emb.pe_active
        or emb.pe_obstruction > 0.0
        or emb.vae_active
        or emb.vae_air_ml > 0.0
        or emb._pending_vae_bolus_ml > 0.0
        or emb._vae_aspirate_cooldown_s > 0.0
        or emb._pending_thrombolysis_bleed > 0.0
        or emb._thrombolysis_bleed_level > 0.0
        or emb._pending_thrombolysis
        or emb.thrombolysis_active
    ):
        alv_o2_frac = clamp01(engine.resp.state.p_alveolar_o2 / 713.0)
        emb.step(
            dt,
            p_alv_n2o=engine.pk_n2o.state.p_alv,
            alveolar_o2_fraction=alv_o2_frac,
            position=engine.hemo.position,
            heparin_u_ml=state.heparin_u_ml,
            circulation=circ,
            pulmonary_circulation=pulm_circ,
            pulmonary_ventilation=clamp01(engine.state.va / 1.5),
            cvp_mmhg=hemo_pre.venous_pressure,
            peep_cmh2o=engine.resp_mech.peep,
            pneumoperitoneum_iap_mmhg=engine.pneumoperitoneum.iap_mmhg,
        )
    else:
        pos = engine.hemo.position
        if pos != emb._last_position:
            emb._last_position = pos
            emb._durant_active = pos == "left_lateral"
        emb.vae_n2o_factor = 1.0
    pp = engine.pneumoperitoneum
    if (
        pp.active
        or pp.iap_mmhg != 0.0
        or pp._humoral_tone != 0.0
        or pp._catechol_tone != 0.0
        or pp._adaptation != 0.0
        or pp._co2_load_fraction != 0.0
        or pp._vagal_stretch != 0.0
    ):
        pp_symp, _ = cardiovascular_response_fractions(engine, 1.25)
        pneumo_site = (
            "upper_abdominal"
            if engine.patient.surgical_site == "upper_abdominal"
            else "lower_abdominal"
        )
        pp_symp *= 1.0 - engine.neuraxial.surgical_analgesia(pneumo_site)
        pp.step(dt, circulation=circ, brainstem_viability=brainstem_viability, sympathetic_keep=pp_symp)
    ol = engine.one_lung
    ett_intratracheal = state.airway_mode == AirwayType.ETT and not is_esophageal_intubation(engine)
    if ol._ett_in_trachea != ett_intratracheal:
        ol.set_ett_in_trachea(ett_intratracheal, reset_depth=False)
    if ett_intratracheal or ol.is_active or ol.has_residual_state:
        was_mainstem = ol.is_endobronchial
        ol_conn = circuit_connected(engine) and not is_esophageal_intubation(engine)
        ol_peep = engine.resp_mech.peep if ol_conn else 0.0
        ol_auto_peep = engine.vent.monitors.auto_peep if ol_conn else 0.0
        ol_mac_sevo = engine.pk_sevo.state.p_art * 100.0 / engine.pk_sevo.mac_age
        ipsi_ptx = engine.pneumothorax.collapse_fraction if ol.active_nonvent_lung == "right" else 0.0
        ol_pvo2 = (
            engine.resp.pulmonary_artery_po2(
                ecmo._last_pass.o2_transfer_l_min, hemo_pre.pulmonary_flow,
            )
            if (ecmo.is_vv and ecmo._last_pass is not None)
            else float(engine.resp._blood_po2[2])
        )
        ol.step(
            dt,
            iap_mmhg=pp.iap_mmhg,
            trendelenburg_level=hemo.trendelenburg_level,
            reverse_trend_level=hemo.reverse_trend_level,
            position=hemo.position,
            p_alv_o2_mmhg=engine.resp.state.p_alveolar_o2,
            pvo2_mmhg=ol_pvo2,
            alv_fn2=engine.resp.alveolar_fn2,
            alv_fn2o=engine.pk_n2o.state.p_alv,
            hpv_keep_factor=hemo.hpv_keep_factor,
            non_volatile_hpv_keep=hemo.non_volatile_hpv_keep_factor,
            mac_sevo=ol_mac_sevo,
            ph=engine.resp.state.ph,
            temp_c=state.temp_c,
            co_ratio=hemo_pre.pulmonary_flow / max(0.1, hemo.base_co_l_min),
            peep_cmh2o=ol_peep,
            auto_peep_cmh2o=ol_auto_peep,
            pulmonary_circulation=pulm_circ,
            o2_supply_available=engine.circuit.gas_supply.o2.available,
            o2_delivery_scale=engine.circuit.gas_supply.o2.delivery_scale,
            ipsilateral_ptx_collapse=ipsi_ptx,
        )
        now_mainstem = ol.is_endobronchial
        if not was_mainstem and now_mainstem:
            engine.actions.record(state.time, ACTION_EVENT_START, label="right_mainstem", amount=ol.ett_depth_cm)
        elif was_mainstem and not now_mainstem:
            engine.actions.record(state.time, ACTION_EVENT_STOP, label="right_mainstem", amount=ol.ett_depth_cm)
    engine._apply_aeration_crisis_state()
    engine.aeration.position_frc_scale = engine.hemo.position_frc_scale
    engine.aeration.prone_vq_homogenization = engine.hemo.prone_level
    state.opioid_rigidity = float(engine.opioid_toxicity.rigidity)
    state.muscle_rigidity = mh.rigidity or engine.opioid_toxicity.rigidity >= 0.30
    state.seizure_activity = toxicity.seizure_activity
    state.convulsions = toxicity.convulsion_intensity > 0.2
    physiology = step_physiology(
        engine, dt, disturbances, collect_samples=update_monitors,
        cpb_flow_override=cpb_flow_override,
        drainage_limit_applied=drainage_limit_applied,
        pre_hemo_state=pre_hemo_state,
        deferred_maint_ml=maint_ml if defer_maint else 0.0,
    )
    temp_before = state.temp_c
    step_temperature(
        engine,
        dt,
        opioid_effect=physiology.opioid_thermo_effect,
        cpb_mean_flow_l_min=physiology.cpb_mean_flow_l_min,
    )
    post_circ = engine.hemo.circulation_fraction(physiology.hemo_state.co)
    if abs(state.temp_c - temp_before) > 1e-12:
        engine.resp.sync_temperature(state.temp_c, circulation=post_circ)
        if ecmo.is_arterial_support:
            resp_m = engine.resp
            if (
                resp_m._va_regional_pools is not None
                and resp_m._regional_upper is not None
                and resp_m._regional_lower is not None
                and resp_m._regional_cor is not None
            ):
                ecmo_st = ecmo.state
                ecmo_st.upper_body_sao2, ecmo_st.upper_body_pao2, ecmo_st.upper_body_paco2_37, ecmo_st.upper_body_ph_37 = resp_m._regional_upper
                ecmo_st.lower_body_sao2, ecmo_st.lower_body_pao2, ecmo_st.lower_body_paco2_37, ecmo_st.lower_body_ph_37 = resp_m._regional_lower
                ecmo_st.coronary_sao2, ecmo_st.coronary_pao2, ecmo_st.coronary_paco2_37, ecmo_st.coronary_ph_37 = resp_m._regional_cor
            else:
                resp_m._update_extracorporeal_regional_gases(
                    ecmo, ecmo._last_pass, physiology.hemo_state.pulmonary_flow, state.temp_c,
                )
        physiology.resp_state = engine.resp.state
    regional = engine.resp.has_regional_arterial_pools
    if (
        not (ecmo.is_arterial_support or regional)
        and physiology.arterial_ica is not None
        and physiology.arterial_ph_37 is not None
        and float(physiology.resp_state.ph_37) == physiology.arterial_ph_37
    ):
        coag_ph_post = physiology.arterial_ph_37
        coag_ica_post = physiology.arterial_ica
    else:
        coag_ph_post, coag_ica_post = arterial_ph_and_ica(engine, "upper")
    physiology.upper_ica = coag_ica_post
    coag_st = engine.coagulation.refresh_post_physiology(
        dt,
        temp_c=state.temp_c,
        ph=coag_ph_post,
        hematocrit=engine.hemo.arterial_hematocrit,
        baseline_hct=engine.hemo.baseline_hct,
        ionized_calcium_mmol_l=coag_ica_post,
        plasma_volume_ml=engine.hemo.coag_plasma_volume_ml,
        blood_volume_ml=engine.hemo.coag_blood_volume_ml,
        capillary_leak_ml=engine.hemo.capillary_protein_leak_ml,
        circulation=post_circ,
    )
    state.act_s = float(coag_st.act_s)
    state.fibrinogen_g_l = float(coag_st.fibrinogen_g_l)
    state.platelets_10e9_l = float(coag_st.platelets_10e9_l)
    state.inr = float(coag_st.inr)
    project_runtime_physiology(engine, physiology)
    hemo_state = physiology.hemo_state
    if hemo_state.cpr_weight > 0.0 and hemo_state.co > 0.0:
        non_cpr_co = hemo_state.intrinsic_co + hemo_state.pump_flow
        cpr_share = clamp01((hemo_state.co - non_cpr_co) / hemo_state.co)
        cpr_driving_map = hemo_state.venous_pressure + hemo_state.cpr_perfusion_map
        cerebral_map = (1.0 - cpr_share) * hemo_state.perfusion_map + cpr_share * cpr_driving_map
        if cpr_share > 0.0:
            base_co_ref = engine.hemo.base_co_l_min
            # Closed-chest CPR delivers ~20-34% of normal CBF (canine CPR data in Michael 1984;
            # simulator cap 0.34 stays below the ~35% electrical-failure threshold in Astrup 1981),
            # while concurrent native or VA-ECMO flow adds CBF in proportion to its share of
            # normal CO (porcine low-flow VA-ECMO 5-10 mL/kg/min -> ~24% carotid flow
            # in Bělohlávek 2012).
            cpr_co_part = max(0.0, hemo_state.co - non_cpr_co)
            cpr_cbf_cap = clamp(1.35 * (cpr_co_part / max(0.1, base_co_ref)), 0.0, 0.34)
            non_cpr_cbf_cap = min(2.0, 1.5 * (non_cpr_co / max(0.1, base_co_ref)))
            combined_cap = min(2.0, cpr_cbf_cap + non_cpr_cbf_cap)
            cpr_limit_weight = clamp01(cpr_share / 0.25)
            flow_ceiling: float | None = 2.0 - cpr_limit_weight * (2.0 - combined_cap)
        else:
            flow_ceiling = None
    else:
        cerebral_map = hemo_state.perfusion_map
        flow_ceiling = None
    if ecmo.is_arterial_support:
        cerebral_sao2 = ecmo.state.upper_body_sao2
        cerebral_paco2 = ecmo.state.upper_body_paco2_37
        cerebral_ph = ecmo.state.upper_body_ph_37
    elif regional:
        cerebral_sao2, _, cerebral_paco2, cerebral_ph = engine.resp.upper_arterial_gases
    else:
        cerebral_sao2 = state.sao2
        cerebral_paco2 = physiology.resp_state.pa_co2_37
        cerebral_ph = physiology.resp_state.ph_37
    cerebral_hb = float(engine.resp._arterial_hb)
    dex_cmro2_depth = (
        0.90 * hill_function(state.dexmedetomidine_ce, 0.65, 1.3)
        if state.dexmedetomidine_ce > 0.0
        else 0.0
    )
    engine.cerebral.step(
        dt,
        cerebral_map,
        cerebral_hb,
        cerebral_sao2,
        cerebral_paco2,
        cerebral_ph,
        venous_pressure=hemo_state.venous_pressure,
        flow_ceiling=flow_ceiling,
        temp_c=state.temp_c,
        anesthetic_depth=max(clamp01(engine.thermal.depth_index), dex_cmro2_depth),
        metabolic_stress=clamp01(state.seizure_activity),
        volatile_luxury=clamp01(state.mac_sevo + 0.5 * state.mac_n2o),
        glucose_mg_dl=engine.glucose.arterial_glucose_mg_dl,
        vasodilator_icp_add=engine.hemo.vasodilator_icp_add,
        trendelenburg_level=engine.hemo.trendelenburg_level,
        reverse_trend_level=engine.hemo.reverse_trend_level,
        prone_level=engine.hemo.prone_level,
        sitting_level=engine.hemo.sitting_level,
        head_hydrostatic_offset_mmhg=engine.hemo.head_hydrostatic_offset_mmhg,
    )
    if update_monitors:
        step_monitors(
            engine, dt, physiology.hemo_state, physiology.resp_state, disturbances,
            ionized_calcium=(
                state.ionized_calcium
                if not (ecmo.is_arterial_support or regional)
                else None
            ),
        )
    else:
        _step_monitors_light(engine, dt, physiology.hemo_state, physiology.resp_state, disturbances)
    check_cardiac_arrest(engine, dt)
    engine._overlap_check_accum_s += dt
    if engine._overlap_check_accum_s >= 1.0 - 1e-9:
        engine._overlap_check_accum_s = 0.0
        _check_runtime_compatibility_transitions(engine, state.time + dt)
    if disturbance_complete and engine.disturbance_active:
        engine.stop_disturbance()
    if engine.intubation_start_time is not None and engine.intubation_stimulus.is_complete(
        state.time + dt - engine.intubation_start_time,
    ):
        engine.intubation_start_time = None
    if engine._airway_stimuli:
        next_t = state.time + dt
        for key in [
            k for k, (dist, started, _) in engine._airway_stimuli.items()
            if dist.is_complete(next_t - started)
        ]:
            del engine._airway_stimuli[key]


def _check_runtime_compatibility_transitions(engine: SimulationEngine, now: float) -> None:
    """Queue newly entered symmetric drug-crisis or infusion-threshold advisories at <= 1 Hz."""
    from anasim.core.clinical_actions import (
        COMPATIBILITY_RULES,
        ActionFeedback,
        has_monitored_overlap_inputs,
    )

    active_prev = engine._active_overlap_warnings
    if not active_prev and not has_monitored_overlap_inputs(engine):
        return
    active_now: set[str] = set()
    for rule in COMPATIBILITY_RULES:
        if rule.code in active_prev:
            cleared = (
                rule.clear_predicate(engine)
                if rule.clear_predicate is not None
                else not rule.predicate(engine)
            )
            if not cleared:
                active_now.add(rule.code)
        elif rule.predicate(engine):
            active_now.add(rule.code)
            engine._pending_auto_feedback.append((
                now,
                ActionFeedback(
                    rule.code,
                    rule.message,
                    blocked=rule.blocked,
                    score_safety=rule.score_on_transition,
                ),
            ))
    engine._active_overlap_warnings = active_now


def _manual_breath_delta_p(lung, vt_l: float, ti_s: float) -> float:
    """Peak airway pressure swing (cmH2O above PEEP) for a half-sine manual squeeze."""
    if vt_l <= 0.0 or ti_s <= 1e-6:
        return 0.0
    c = max(0.005, lung.compliance)
    r = max(0.0, lung.resistance)
    k2 = max(0.0, lung.tube_k2_insp)
    w = math.pi / ti_s
    elastance = 1.0 / c
    tau = max(1e-3, lung.viscoelastic_tau)
    rate = 1.0 / tau
    gain = lung.viscoelastic_ratio * elastance * 0.5 * w / (rate * rate + w * w)
    theta = math.pi - math.atan(r * c * w)
    peak = 0.0
    for t in (0.5 * ti_s, theta / w, 0.85 * ti_s, ti_s):
        wt = w * t
        flow = 0.5 * w * math.sin(wt)
        vol = 0.5 * (1.0 - math.cos(wt))
        p2 = gain * (rate * math.sin(wt) - w * math.cos(wt) + w * math.exp(-rate * t))
        paw = (r + k2 * vt_l * flow) * flow + elastance * vol + p2
        if paw > peak:
            peak = paw
    return vt_l * peak


def _advance_apl_pressure(
    pressure: float,
    dt: float,
    inflow_l_min: float,
    c_sys: float,
    target_ceiling: float,
    *,
    peep_vent: float | None = None,
    vent_max_l_min: float = 0.0,
    leak_conductance_l_min_cmh2o: float = 0.0,
    leak_ref_pressure: float = 0.0,
) -> float:
    """Advance bag/APL baseline pressure over dt with optional squeeze venting and mask leak."""
    if leak_conductance_l_min_cmh2o > 1e-9:
        k_leak = leak_conductance_l_min_cmh2o
        a = (k_leak / 60.0) / c_sys
        p_inf_below = (inflow_l_min + k_leak * leak_ref_pressure) / k_leak
        if peep_vent is None or vent_max_l_min <= 0.0:
            return clamp(p_inf_below + (pressure - p_inf_below) * math.exp(-a * dt), 0.0, target_ceiling)
        p_inf_above = p_inf_below - vent_max_l_min / k_leak
        rem = dt
        p = pressure
        if p < peep_vent - 1e-12:
            if p_inf_below <= peep_vent + 1e-12:
                return clamp(p_inf_below + (p - p_inf_below) * math.exp(-a * rem), 0.0, target_ceiling)
            ratio = (p_inf_below - peep_vent) / (p_inf_below - p)
            t_hit = -math.log(max(1e-12, ratio)) / a
            if rem <= t_hit:
                return clamp(p_inf_below + (p - p_inf_below) * math.exp(-a * rem), 0.0, target_ceiling)
            p = peep_vent
            rem -= t_hit
        if rem > 0.0 and p > peep_vent + 1e-12:
            if p_inf_above >= peep_vent - 1e-12:
                return clamp(p_inf_above + (p - p_inf_above) * math.exp(-a * rem), 0.0, target_ceiling)
            ratio = (peep_vent - p_inf_above) / (p - p_inf_above)
            t_hit = -math.log(max(1e-12, ratio)) / a
            if rem <= t_hit:
                return clamp(p_inf_above + (p - p_inf_above) * math.exp(-a * rem), 0.0, target_ceiling)
            p = peep_vent
            rem -= t_hit
        if rem > 0.0:
            if p_inf_above > peep_vent:
                p = p_inf_above + (p - p_inf_above) * math.exp(-a * rem)
            elif p_inf_below < peep_vent:
                p = p_inf_below + (p - p_inf_below) * math.exp(-a * rem)
        return clamp(p, 0.0, target_ceiling)
    r_in = (inflow_l_min / 60.0) / c_sys
    if peep_vent is None or vent_max_l_min <= 0.0:
        return clamp(pressure + r_in * dt, 0.0, target_ceiling)
    r_vent = (vent_max_l_min / 60.0) / c_sys
    rem = dt
    p = pressure
    if p < peep_vent - 1e-12:
        if r_in <= 0.0:
            return clamp(p + r_in * rem, 0.0, target_ceiling)
        t_hit = (peep_vent - p) / r_in
        if rem <= t_hit:
            return clamp(p + r_in * rem, 0.0, target_ceiling)
        p = peep_vent
        rem -= t_hit
    if p > peep_vent + 1e-12:
        r_net = r_in - r_vent
        if r_net >= 0.0:
            return clamp(p + r_net * rem, 0.0, target_ceiling)
        t_hit = (peep_vent - p) / r_net
        if rem <= t_hit:
            return clamp(p + r_net * rem, 0.0, target_ceiling)
        p = peep_vent
        rem -= t_hit
    if r_in > r_vent:
        p += (r_in - r_vent) * rem
    elif r_in < 0.0:
        p += r_in * rem
    return clamp(p, 0.0, target_ceiling)


def _step_vent_from_gas_cache(
    engine: SimulationEngine,
    dt: float,
    mech,
    source: str | None,
    *,
    collect_samples: bool,
    record_flow_deltas: bool,
    single_breath: bool,
    volume_delivery: float,
    effort_cap: float,
    mask_leak_gap: float,
    cpr_active: bool,
    use_cached_inflow: bool = True,
) -> None:
    """Advance ventilator mechanics using the cached bellows/reservoir/fresh-flow snapshot."""
    cache = engine._step_gas
    bellows_frac = (
        cache.bellows_fraction
        if cache is not None and cache.bellows_fraction is not None
        else engine.circuit.bellows_fraction
    )
    reservoir_vol = (
        cache.reservoir_volume_l
        if cache is not None and cache.reservoir_volume_l is not None
        else engine.circuit.reservoir_volume
    )
    inflow_stpd = (
        cache.total_inflow_l_min
        if use_cached_inflow and cache is not None and cache.total_inflow_l_min is not None
        else engine.circuit.total_inflow()
    )
    o2_flush_stpd = (
        cache.o2_flush_l_min
        if cache is not None
        else engine.circuit.delivered_o2_flush_flow()
    )
    btps_to_stpd = engine.resp._btps_to_stpd
    engine.vent.step(
        dt,
        mech,
        source,
        bag=(engine.bag_mask_rr, engine.bag_mask_vt),
        collect_samples=collect_samples,
        bag_p_max=engine.apl_cmh2o,
        spontaneous_peep=engine._apl_pressure,
        bellows_fraction=bellows_frac,
        reservoir_volume=reservoir_vol / btps_to_stpd,
        volume_delivery=volume_delivery,
        effort_cap=effort_cap,
        fresh_flow_l_s=inflow_stpd / btps_to_stpd / 60.0,
        mask_leak_gap=mask_leak_gap,
        trigger_manual_breath=single_breath,
        o2_flush_l_s=o2_flush_stpd / btps_to_stpd / 60.0,
        cpr_active=cpr_active,
        cpr_rate=engine.hemo.cpr_rate if cpr_active else 110.0,
        cpr_depth_cm=engine.hemo.cpr_depth_cm if cpr_active else 5.5,
        cpr_recoil=engine.hemo.cpr_recoil if cpr_active else 1.0,
        record_flow_deltas=record_flow_deltas,
    )


def step_mechanics(
    engine: SimulationEngine,
    dt: float,
    connected: bool,
    vent_active: bool,
    bag_mask_active: bool,
    *,
    collect_samples: bool = True,
    record_flow_deltas: bool = True,
    apl_ref_pressure: float | None = None,
) -> None:
    """Advance breathing through the workstation: ventilator, bag, or the patient's own effort."""
    resp = engine.resp.state
    lung = engine.resp_mech
    aeration = engine.aeration
    seal_scale = mask_seal_factor(engine)
    esophageal = is_esophageal_intubation(engine)
    aeration.pressure_transmission = seal_scale if connected else 0.0
    aeration.unconscious = (
        loss_of_response(engine, dexmedetomidine=False)
        if engine._pk_dexmedetomidine.state.ce_response > 0.0
        else engine.state.loc
    )
    spirometry = engine.vent.monitors
    bellows_ready = engine.circuit.bellows_fraction > 0.05
    if connected and not esophageal:
        aeration.ppv_stent_share = (
            min(1.0, spirometry.mv_supported / spirometry.mv_exp)
            if spirometry.mv_exp > 0.0
            else (1.0 if (bellows_ready and assisted_positive_pressure(engine)) else 0.0)
        )
    else:
        aeration.ppv_stent_share = 0.0
    aeration.bronchospasm = lung.bronchospasm
    aeration.lung_water = engine.hemo.lung_water_ml_kg
    aeration.hpv_keep_factor = engine.hemo.hpv_keep_factor
    aeration.vasodilator_hpv_inhib = engine.hemo.vasodilator_hpv_inhib
    # Closed-airway O2 absorption collapse shrinks alveolar gas volume and drives absorption shunt.
    aeration.collapse_deficit = clamp01(
        engine.resp._apneic_gas_deficit_l / max(0.5, aeration.reference_volume)
    )
    # Alveolar nitrogen and argon slow absorption collapse.
    aeration.inert_fraction = clamp01(engine.resp.alveolar_fn2)
    absorbed_btps = engine.resp.consume_mechanical_absorption_l()
    bellows_empty = engine.circuit.bellows_fraction <= 0.05
    if absorbed_btps > 0.0 and (not assisted_positive_pressure(engine) or bellows_empty):
        engine.vent.absorb_lung_gas(absorbed_btps, lung)
    lung.effort.unconscious = engine.state.loc
    lung.effort.bucking = engine._ett_bucking
    lung.effort.muscle.muscle_strength = (
        central_muscle_strength(engine)
        * engine.malignant_hyperthermia.respiratory_excursion_fraction
        * engine.neuraxial.respiratory_muscle_strength
    )
    lung.effort.muscle.oxygen_fraction = engine.resp.oxygen_supply_fraction
    patency_w = clamp01((engine.airway_status.patency - 0.25) / 0.50)
    aeration.spontaneous_breathing = patency_w if (not resp.apnea and resp.vt > VT_MIN) else 0.0
    aeration.glottic_intact = not is_infraglottic_airway(engine)
    # The patient's unassisted neural demand sets inspiratory effort; muscle strength
    # and fatigue cap mechanical pressure inside PatientEffort._begin().
    lung.effort.set_drive(resp.neural_rr, resp.neural_vt / 1000.0)
    cpr_mech_active = bool(engine.hemo.state.compressions)
    if esophageal:
        # Ventilator/bag cycles into the esophagus/stomach; patient lungs receive no circuit pressure.
        lung._ventilator_managed = False
        lung._mandatory_ventilating = False
        aeration.pressure_transmission = 0.0
        aeration.glottic_intact = True
        lung.update_aeration(dt, 0.0, 0.0, cpr_active=cpr_mech_active)
        lung.effort.start(lung, 0.0)
        rem_effort = dt
        while rem_effort > 1e-12:
            step_e = min(rem_effort, max(1e-3, lung.effort.time_to_break()))
            lung.effort.advance(step_e, lung, 0.0)
            rem_effort -= step_e
        if lung.volume != 0.0:
            lung.volume *= math.exp(-dt / 1.5)
            if abs(lung.volume) < 1e-4:
                lung.volume = 0.0
        source_e: str | None = (
            "vent" if vent_active else ("bag" if bag_mask_active else ("spontaneous" if connected else None))
        )
        single_e = (
            engine._manual_breath_requested
            and source_e == "spontaneous"
            and not engine.vent.is_on
            and engine.apl_cmh2o > 0.0
        )
        engine._manual_breath_requested = False
        if (
            source_e in ("spontaneous", "bag")
            and not engine.vent.is_on
            and engine.apl_cmh2o > 0.0
            and engine.circuit.reservoir_volume > 0.05
        ):
            target_apl = min(engine.apl_cmh2o, 10.0) * clamp01(engine.circuit.total_inflow() / 0.5)
            engine._apl_pressure += (target_apl - engine._apl_pressure) * -math.expm1(-dt / 2.0)
        else:
            engine._apl_pressure *= math.exp(-dt / 1.5)
            if engine._apl_pressure < 0.05:
                engine._apl_pressure = 0.0
        esoph_mech = engine.airway_crisis.esophageal_mech
        esoph_mech.effort.set_drive(0.0, 0.0)
        _step_vent_from_gas_cache(
            engine,
            dt,
            esoph_mech,
            source_e,
            collect_samples=collect_samples,
            record_flow_deltas=record_flow_deltas,
            single_breath=single_e,
            volume_delivery=1.0,
            effort_cap=0.0,
            mask_leak_gap=0.0,
            cpr_active=False,
            use_cached_inflow=False,
        )
        engine.airway_crisis.sync_esophageal_breaths(engine.vent.breath_count)
        return
    source: str | None
    if vent_active:
        source = "vent"
    elif bag_mask_active:
        source = "bag"
    else:
        source = "spontaneous" if connected else None
    single_breath = (
        engine._manual_breath_requested
        and source == "spontaneous"
        and not engine.vent.is_on
        and engine.apl_cmh2o > 0.0
    )
    engine._manual_breath_requested = False
    if (
        engine.state.airway_mode == AirwayType.MASK
        and (source == "bag" or source == "vent" or single_breath)
    ):
        engine._had_mask_ventilation = True
    bag_full = engine.circuit.reservoir_volume >= engine.circuit.reservoir_capacity - 1e-6
    if source in ("spontaneous", "bag") and not engine.vent.is_on and engine.apl_cmh2o > 0.0:
        if engine.state.airway_mode == AirwayType.MASK:
            seal_p = (
                engine.airway_tuning.two_hand_seal_pressure
                if engine.airway_crisis.two_hand_mask
                else engine.airway_tuning.mask_seal_pressure
            )
            apl_ceiling = min(engine.apl_cmh2o, seal_p)
        elif engine.state.airway_mode == AirwayType.SGA:
            apl_ceiling = min(engine.apl_cmh2o, engine.airway_tuning.sga_seal_pressure)
        else:
            apl_ceiling = engine.apl_cmh2o
        half_cap = 0.5 * max(1e-6, engine.circuit.reservoir_capacity)
        bag_tautness = (
            1.0
            if bag_full
            else clamp01((engine.circuit.reservoir_volume - half_cap) / half_cap)
        )
        if bag_tautness > 0.0:
            target_ceiling = apl_ceiling * bag_tautness
            target_frc = (
                engine._step_gas.lung_volume_l
                if engine._step_gas is not None
                else aeration.frc
            )
            frc_inflow_l_min = (
                max(0.0, target_frc - engine.resp.frc)
                * engine.resp._exchangeable_frc_fraction
                * clamp01(engine.airway_status.patency)
                * mask_circuit_share(engine)
                * engine.resp._btps_to_stpd
                * 60.0
                / dt
            )
            inflow_l_min = (
                max(0.0, engine.circuit.last_spill_flow) + frc_inflow_l_min
                if bag_full
                else (
                    engine.circuit.last_net_flow + frc_inflow_l_min
                    if engine.circuit.last_net_flow + frc_inflow_l_min > 0.0
                    else min(engine.circuit.last_net_flow, -0.5 * engine._apl_pressure)
                )
            )
            peep_vent: float | None = None
            vent_max_l_min = 0.0
            if source == "bag" and engine.bag_mask_rr > 0.0:
                period = 60.0 / engine.bag_mask_rr
                ti = min(BAG_TI_MAX_S, period / 3.0)
                delta_p = _manual_breath_delta_p(lung, engine.bag_mask_vt, ti)
                peep_vent = max(0.0, engine.apl_cmh2o - max(delta_p, BAG_VENT_PRESSURE_CMH2O))
                vent_max_l_min = max(engine.bag_mask_vt, 1.0) * engine.bag_mask_rr
            elif single_breath or engine.vent.manual_breath_active:
                delta_p = _manual_breath_delta_p(lung, engine.bag_mask_vt, BAG_TI_MAX_S)
                peep_vent = max(0.0, engine.apl_cmh2o - max(delta_p, BAG_VENT_PRESSURE_CMH2O))
                vent_max_l_min = max(engine.bag_mask_vt, 1.0) * 60.0 / BAG_TI_MAX_S
            leak_k = 0.0
            if engine.state.airway_mode == AirwayType.MASK:
                eff_seal_apl = effective_mask_seal(engine)
                if eff_seal_apl < 0.999:
                    exp_share_apl = 1.0
                    if source == "bag" and engine.bag_mask_rr > 0.0 and engine.apl_cmh2o > 0.0:
                        period_apl = 60.0 / engine.bag_mask_rr
                        exp_share_apl = max(0.0, 1.0 - min(BAG_TI_MAX_S, period_apl / 3.0) / period_apl)
                    leak_k = exp_share_apl * 0.45 * (1.0 - eff_seal_apl) * engine.resp._btps_to_stpd
            engine._apl_pressure = _advance_apl_pressure(
                engine._apl_pressure,
                dt,
                inflow_l_min,
                0.05 + max(0.01, lung.compliance),
                target_ceiling,
                peep_vent=peep_vent,
                vent_max_l_min=vent_max_l_min,
                leak_conductance_l_min_cmh2o=leak_k,
                leak_ref_pressure=engine._apl_pressure if apl_ref_pressure is None else apl_ref_pressure,
            )
        else:
            engine._apl_pressure = 0.0
    else:
        engine._apl_pressure *= math.exp(-dt / 0.4)
        if engine._apl_pressure < 1e-3:
            engine._apl_pressure = 0.0
    volume_delivery = (
        1.0 - mask_leak(engine)
        if (assisted_positive_pressure(engine) or single_breath)
        else mask_seal_factor(engine)
    )
    _step_vent_from_gas_cache(
        engine,
        dt,
        lung,
        source,
        collect_samples=collect_samples,
        record_flow_deltas=record_flow_deltas,
        single_breath=single_breath,
        volume_delivery=volume_delivery,
        effort_cap=engine.hemo.config.effort_pressure_max,
        mask_leak_gap=1.0 - seal_scale,
        cpr_active=cpr_mech_active,
    )


def _thermal_perfusion_weight(engine: SimulationEngine, *, respect_arrest: bool = False) -> float:
    """Continuous hypothalamic thermoregulation perfusion weight (0-1) across native and mechanical flow."""
    hemo_st = engine.hemo.state
    if hemo_st.rhythm_type in PULSELESS_RHYTHMS or (respect_arrest and engine.state.cardiac_arrest):
        native_w = 0.0
    else:
        hr_w = clamp01(hemo_st.hr / ARREST_HR_BPM)
        co_w = clamp01((hemo_st.intrinsic_co - 0.10) / 0.40)
        map_w_nat = clamp01((hemo_st.intrinsic_map - 10.0) / 15.0)
        pp_nat = _intrinsic_pulse_pressure(engine, hemo_st)
        pp_w = clamp01((pp_nat - 1.5) / 8.5)
        native_w = hr_w * co_w * map_w_nat * pp_w
    ecmo = engine.extracorporeal
    if not ecmo.is_arterial_support:
        return native_w
    flow = max(0.0, float(hemo_st.pump_flow))
    min_flow, min_map = arterial_perfusion_thresholds(engine)
    eff_map = max(hemo_st.perfusion_map, hemo_st.map)
    mech_w = clamp01(flow / min_flow) * clamp01((eff_map - 10.0) / max(1.0, min_map - 10.0))
    return max(native_w, mech_w)


def update_shivering(engine: SimulationEngine, dt: float) -> None:
    """Update shivering intensity based on temperature, perfusion, and anesthetic state."""
    state = engine.state
    remi_effect = hill_function(state.opioid_ce, engine.resp.c50_remi, engine.resp.gamma_remi)
    # Shivering muscle is as sensitive to block as the adductor pollicis.
    muscle_factor = state.twitch / 100.0
    circ = engine.hemo.circulation_fraction()
    perfusing_w = _thermal_perfusion_weight(engine, respect_arrest=True)
    brainstem_viability = engine.cerebral.brainstem_viability
    dex_shiver_shift = dex_shivering_shift_c(engine._pk_dexmedetomidine.state.ce_response)
    state.shivering = float(
        engine.thermal.step_shivering(
            dt, state.temp_c, state.bis, remi_effect, muscle_factor,
            unconscious=state.loc, perfusing=perfusing_w,
            neuraxial_shiver_shift_c=engine.neuraxial.shiver_threshold_shift_c,
            neuraxial_muscle_keep=engine.neuraxial.shiver_muscle_keep,
            circulation=circ,
            brainstem_viability=brainstem_viability,
            sepsis_severity=engine.sepsis.severity,
            dex_shiver_shift_c=dex_shiver_shift,
        )
    )


def step_temperature(
    engine: SimulationEngine,
    dt: float,
    *,
    opioid_effect: float | None = None,
    cpb_mean_flow_l_min: float | None = None,
) -> None:
    """Update core temperature from metabolic heat, environmental loss, fluids, and redistribution."""
    state = engine.state
    remi_effect = (
        hill_function(state.opioid_ce, engine.resp.c50_remi, engine.resp.gamma_remi)
        if opioid_effect is None
        else opioid_effect
    )
    ecmo = engine.extracorporeal
    hx_watts = (
        ecmo.compute_heat_exchanger_watts(
            state.temp_c,
            blood_flow_override_l_min=cpb_mean_flow_l_min if ecmo.is_cpb else None,
        )
        if ecmo.is_active
        else 0.0
    )
    # Smoothly blend into the 2-compartment extracorporeal thermal shell across 0-25 W
    # so low-flow heat exchange scales continuously with thermal power.
    ecmo_thermal_active = (
        clamp01(abs(hx_watts) / 25.0)
        if ecmo.is_active and ecmo.state.heater_cooler_on
        else 0.0
    )
    brainstem_viability = engine.cerebral.brainstem_viability
    dex_vc_shift = dex_vasoconstriction_shift_c(engine._pk_dexmedetomidine.state.ce_response)
    state.temp_c = float(engine.thermal.step_temperature(
        dt,
        state.temp_c,
        state.bair_hugger_target,
        state.surface_cooling,
        oxygen_supply_fraction=engine.resp.oxygen_supply_fraction,
        sepsis_severity=engine.sepsis.severity,
        perfusing=_thermal_perfusion_weight(engine),
        opioid_effect=remi_effect,
        extracorporeal_heat_w=hx_watts,
        extracorporeal_active=ecmo_thermal_active,
        neuraxial_redistribution_depth=engine.neuraxial.thermal_redistribution_depth,
        neuraxial_vc_shift_c=engine.neuraxial.vasoconst_threshold_shift_c,
        neuraxial_sweat_shift_c=engine.neuraxial.sweat_threshold_shift_c,
        neuraxial_vasoconst_block=engine.neuraxial.blocked_vasoconst_fraction,
        circulation=engine.hemo.circulation_fraction(),
        brainstem_viability=brainstem_viability,
        dex_vc_shift_c=dex_vc_shift,
    ))


def _eval_stimulus_contribution(
    engine: SimulationEngine,
    disturbance: Disturbances,
    started: float,
    dt: float,
    brainstem_viability: float,
    *,
    is_surgical: bool,
) -> tuple[float, float, float, float]:
    spec = disturbance.spec
    if spec is None:
        return 0.0, 0.0, 0.0, 0.0
    t_rel = max(0.0, engine.state.time - started)
    stimulus = disturbance.compute_average(t_rel, t_rel + dt)
    # Movement/EEG arousal and cardiovascular attenuation are separate endpoints.
    pressure, hr, bis_frac = stimulus_response_fractions(engine, spec.sympathetic_intensity)
    if spec.cranial_reflex:
        # Cranial nerve IX/X airway reflex requires intact brainstem.
        cns_pressure = brainstem_viability
        cns_hr = brainstem_viability
    else:
        # Somatic incision retains an attenuated spinal pressor reflex in brain-dead
        # donors (Wetzel 1985; Pennefather 1993).
        cns_pressure = 0.35 + 0.65 * brainstem_viability
        cns_hr = 0.25 + 0.75 * brainstem_viability
    nx_keep = (
        1.0 - engine.neuraxial.surgical_analgesia(engine.patient.surgical_site)
        if is_surgical and spec.airway_stimulus_s <= 0.0 and not spec.cranial_reflex
        else 1.0
    )
    # Cortical BIS arousal tracks subcortical nociceptive-sympathetic attenuation
    # rather than fast-site somatic movement tolerance (Guignard 2000: r^2 = 0.71
    # with MAP across remifentanil 0-16 ng/mL; Hao 2025; Ryu 2018), is blunted by
    # beta-adrenergic blockade (Menigaux 2002: esmolol cuts intubation dBIS ~80%),
    # and vanishes under deep cortical burst suppression (Prop Ce >> 5.5 mcg/mL).
    deep_hyp_eq = _nonneg_drug_value(engine.state.hypnotic_ce) + 3.0 * _nonneg_drug_value(engine.state.mac_sevo)
    deep_excess = max(0.0, deep_hyp_eq - 5.5)
    cortical_arousal_keep = (
        1.0 / (1.0 + (min(deep_excess, 1e3) / 2.0) ** 4)
        if deep_excess > 0.0
        else 1.0
    )
    beta_arousal_keep = 1.0 - 0.90 * clamp01(engine.hemo._beta_occupancy)
    bis = stimulus.bis * bis_frac * cortical_arousal_keep * beta_arousal_keep * nx_keep * brainstem_viability
    svr = (
        stimulus.svr * pressure * cns_pressure
        + spec.tonic_svr(t_rel + 0.5 * dt, 1000.0 * engine.hemo.tpr) * cns_pressure
    ) * nx_keep
    sv = stimulus.sv * pressure * cns_pressure * nx_keep
    heart_rate = (
        stimulus.hr * hr * cns_hr
        + spec.tonic_hr(t_rel + 0.5 * dt, engine.hemo.base_hr) * cns_hr
    ) * nx_keep
    return bis, svr, sv, heart_rate


def stimulus_effects(engine: SimulationEngine, dt: float) -> DisturbanceEffects:
    """Drug-attenuated effects of surgical and airway-procedure stimulation over one step."""
    if not engine._has_active_stimulus():
        return _ZERO_DISTURBANCE
    brainstem_viability = engine.cerebral.brainstem_viability
    bis = svr = sv = heart_rate = 0.0
    if engine.disturbance_active:
        bis, svr, sv, heart_rate = _eval_stimulus_contribution(
            engine,
            engine.disturbances,
            engine.disturbance_start_time,
            dt,
            brainstem_viability,
            is_surgical=True,
        )
    air_bis = air_svr = air_sv = air_hr = 0.0
    airway_pulses: list[tuple[Disturbances, float]] = []
    if engine.intubation_start_time is not None:
        airway_pulses.append((engine.intubation_stimulus, engine.intubation_start_time))
    for disturbance, started, _ in engine._airway_stimuli.values():
        airway_pulses.append((disturbance, started))
    for disturbance, started in airway_pulses:
        b, r, v, h = _eval_stimulus_contribution(
            engine,
            disturbance,
            started,
            dt,
            brainstem_viability,
            is_surgical=False,
        )
        air_bis = max(air_bis, b)
        air_svr = max(air_svr, r)
        air_sv = max(air_sv, v)
        air_hr = max(air_hr, h)
    if engine._ett_bucking > 1e-4:
        # Emergence / Stage II tracheal tube bucking sympathetic surge (Lee 2011; Lee 2009a).
        buck = engine._ett_bucking
        p_b, h_b = cardiovascular_response_fractions(engine, EXTUBATION_INTENSITY)
        air_svr = max(air_svr, 0.16 * buck * p_b * brainstem_viability)
        air_sv = max(air_sv, 4.0 * buck * p_b * brainstem_viability)
        air_hr = max(air_hr, 16.0 * buck * h_b * brainstem_viability)
    return DisturbanceEffects(
        bis=bis + air_bis,
        svr=svr + air_svr,
        sv=sv + air_sv,
        hr=heart_rate + air_hr,
    )


def step_disturbances(
    engine: SimulationEngine, dt: float, *, apply_maintenance: bool = True,
) -> DisturbanceEffects:
    """Calculate disturbances and update event-driven volume state."""
    effects = stimulus_effects(engine, dt)
    hemo = engine.hemo
    if engine.active_hemorrhage:
        rate_sec = (
            engine.hemorrhage_rate_ml_min
            * clamp01(hemo.state.co / 0.10)
            * engine.coagulation.state.bleeding_multiplier
            / 60.0
        )
        bled_ml = rate_sec * dt
        before_out = hemo.total_blood_out_ml
        hemo.add_volume(-bled_ml)
        actual_bled = max(0.0, hemo.total_blood_out_ml - before_out)
        if actual_bled > 0.0:
            engine.coagulation.record_blood_loss(
                actual_bled,
                hemo.active_blood_volume_ml + actual_bled,
                hematocrit=hemo.get_hematocrit(),
                isovolemic=False,
            )

    warmed = engine.state.fluid_warmer
    core_temp = engine.state.temp_c
    fluid_temp = 37.0 if warmed else 21.0

    lipid_limit_ml = 12.0 * max(1.0, engine.toxicity.weight)
    if engine.pending_infusions:
        # Drain infusions sequentially per IV channel (blood, lipid, bolus dextrose,
        # bicarbonate, fluid) so repeated clicks on the same line queue while rescue
        # pushes do not wait behind large crystalloid bags.
        channel_dt: dict[str, float] = {}
        remaining = []
        for infusion in engine.pending_infusions:
            is_blood = infusion.hematocrit > 0.0 or infusion.label == "blood"
            is_plasma_product = infusion.label in ("ffp", "platelets", "cryoprecipitate")
            if is_blood or is_plasma_product:
                channel = "blood"
            elif infusion.label == "lipid":
                channel = "lipid"
            elif infusion.label in ("d10w", "d50w"):
                channel = "dextrose"
            elif infusion.label == "bicarbonate":
                channel = "bicarbonate"
            else:
                channel = "fluid"
            rem_dt = channel_dt.get(channel, dt)
            lipid_capped = False
            if rem_dt > 0.0 and infusion.rate_ml_min > 0.0:
                rate_sec = infusion.rate_ml_min / 60.0
                planned = min(infusion.remaining_ml, rate_sec * rem_dt)
                if 0.0 < infusion.remaining_ml - planned <= 1e-9:
                    planned = infusion.remaining_ml
                if infusion.label == "lipid":
                    rem_lipid = max(0.0, lipid_limit_ml - engine.toxicity.total_lipid_ml)
                    amount_this_step = min(planned, rem_lipid)
                    lipid_capped = rem_lipid <= planned + 1e-9
                else:
                    amount_this_step = planned
                channel_dt[channel] = max(0.0, rem_dt - amount_this_step / rate_sec)
                infusion.remaining_ml = 0.0 if lipid_capped else max(0.0, infusion.remaining_ml - amount_this_step)
                if amount_this_step > 0:
                    if infusion.label == "lipid":
                        engine.toxicity.add_lipid(amount_this_step)
                    pv_pre = hemo.coag_plasma_volume_ml
                    bv_pre = hemo.coag_blood_volume_ml
                    rbc_pre = hemo.active_red_cell_volume_ml
                    hemo.add_volume(
                        amount_this_step,
                        hematocrit=infusion.hematocrit,
                        retention_fraction=infusion.retention_fraction,
                        label=infusion.label,
                    )
                    if infusion.hematocrit > 0.0:
                        added_rbc = max(0.0, hemo.active_red_cell_volume_ml - rbc_pre)
                        if added_rbc > 0.0:
                            engine.methemoglobin.dilute_red_cells(
                                rbc_pre, added_rbc, circulation=hemo.circulation_fraction(),
                            )
                    if is_plasma_product:
                        pv_post = hemo.coag_plasma_volume_ml
                        engine.coagulation.record_transfusion(
                            infusion.label,
                            amount_this_step,
                            pv_pre,
                            retained_ml=max(0.0, pv_post - pv_pre),
                            blood_volume_ml=bv_pre,
                            circulation=hemo.circulation_fraction(),
                        )
                    is_refrigerated = is_blood or infusion.label == "ffp"
                    # Platelets and cryoprecipitate are never passed through an inline 37 °C fluid warmer.
                    is_warmable = warmed and infusion.label not in ("platelets", "cryoprecipitate")
                    infusate_temp = 37.0 if is_warmable else (6.0 if is_refrigerated else 21.0)
                    engine.thermal.add_fluid_heat_j(
                        amount_this_step, infusate_temp, core_temp, is_blood=is_blood,
                    )
            if infusion.label == "lipid" and engine.toxicity.total_lipid_ml >= lipid_limit_ml - 1e-6:
                continue
            if infusion.remaining_ml > 1e-9:
                remaining.append(infusion)
        engine.pending_infusions[:] = remaining

    if engine.lipid_infusion_ml_min > 0.0:
        rem_ml = max(0.0, lipid_limit_ml - engine.toxicity.total_lipid_ml)
        amount = min(engine.lipid_infusion_ml_min * dt / 60.0, rem_ml)
        if amount > 0.0:
            hemo.add_volume(amount, retention_fraction=0.25, label="lipid")
            engine.toxicity.add_lipid(amount)
            engine.thermal.add_fluid_heat_j(amount, fluid_temp, core_temp)
        if engine.toxicity.total_lipid_ml >= lipid_limit_ml - 1e-6:
            from anasim.core.action_log import ACTION_LIPID_INFUSION
            from anasim.core.clinical_actions import ActionFeedback

            engine.lipid_infusion_ml_min = 0.0
            engine.actions.record(engine.state.time + dt, ACTION_LIPID_INFUSION, amount=0.0)
            engine._pending_auto_feedback.append(
                (
                    engine.state.time + dt,
                    ActionFeedback(
                        "lipid_max_dose",
                        f"20% lipid emulsion infusion stopped at the ASRA upper limit ({lipid_limit_ml:.0f} mL; 12 mL/kg).",
                        blocked=True,
                    ),
                )
            )

    if apply_maintenance and engine.maintenance_fluid_rate_ml_min > 0:
        rate_sec = engine.maintenance_fluid_rate_ml_min / 60.0
        maint_ml = rate_sec * dt
        hemo.add_volume(maint_ml, hematocrit=0.0, label="crystalloid")
        engine.thermal.add_fluid_heat_j(maint_ml, fluid_temp, core_temp)

    anaph = engine.anaphylaxis
    sepsis = engine.sepsis
    if anaph.active or anaph.severity > 0.0 or sepsis.active or sepsis.severity > 0.0:
        circ_event = hemo.circulation_fraction()
        anaph_dt = dt
        if not anaph.active and anaph.severity > 0.0 and engine.state.epi_ce > 0.0:
            epi_clear_boost = 1.0 + 0.35 * hill_function(engine.state.epi_ce / _beta2_dose_ratio(engine), 2.2, 1.5)
            anaph_dt = dt * epi_clear_boost
        hemo.anaphylaxis_severity = anaph.step(anaph_dt, circulation=circ_event)
        hemo.sepsis_severity = sepsis.step(dt, circulation=circ_event)
    else:
        hemo.anaphylaxis_severity = 0.0
        hemo.sepsis_severity = 0.0

    return effects


def _disturbance_completes_during_step(engine: SimulationEngine, dt: float) -> bool:
    if not engine.disturbance_active:
        return False
    t_rel = max(0.0, engine.state.time - engine.disturbance_start_time)
    return engine.disturbances.is_complete(t_rel + dt)


def _tci_time_eps(sim_time: float) -> float:
    return 1e-9 * max(1.0, abs(sim_time))


def _flush_tci_to_time(engine: SimulationEngine, key: str, controller, sim_time: float) -> float:
    sampling_time = controller.sampling_time
    eps = _tci_time_eps(sim_time)
    acc = engine._tci_accumulators.get(key, 0.0)
    if acc + eps < sampling_time and sim_time + eps < controller.next_update_time:
        return acc
    steps = int((acc + eps) / sampling_time)
    if steps > 0:
        for i in range(steps):
            remaining = acc - (i + 1) * sampling_time
            sample_time = sim_time if abs(remaining) <= eps else sim_time - remaining
            engine.infusion_rates[key] = controller.step(sim_time=sample_time)
        acc = max(0.0, acc - steps * sampling_time)
    if sim_time + eps >= controller.next_update_time:
        engine.infusion_rates[key] = controller.step(sim_time=sim_time)
        acc = 0.0
    return acc


def step_tci(engine: SimulationEngine, dt: float) -> None:
    """Advance TCI controllers on their own sampling clock."""
    sim_time = engine.state.time
    eps = _tci_time_eps(sim_time + dt)
    for key, controller in engine.tci.items():
        acc = _flush_tci_to_time(engine, key, controller, sim_time)
        if controller.next_update_time >= sim_time + dt - eps:
            engine._tci_accumulators[key] = acc + dt
        else:
            # Defer mid-step pulse transitions until step_pk advances PK to next_update_time.
            engine._tci_accumulators[key] = acc


def _extracorporeal_volatile_kwargs(
    engine: SimulationEngine, *, is_sevo: bool, cpb_flow_override: float | None = None,
) -> dict:
    """Optional oxygenator volatile-transfer kwargs; empty when extracorporeal support is off."""
    ecmo = engine.extracorporeal
    if not ecmo.is_active:
        return {}
    st = ecmo.state
    if ecmo.is_vv:
        recirc = recirculation_fraction(
            st.blood_flow_l_min, max(0.0, engine.hemo.state.pulmonary_flow), st.cannulation,
        )
        q_eff = st.blood_flow_l_min * (1.0 - recirc)
    elif ecmo.is_cpb:
        q_eff = cpb_flow_override if cpb_flow_override is not None else engine.hemo.state.pump_flow
    else:
        q_eff = st.blood_flow_l_min
    ecmo_upper: float | None = None
    if ecmo.is_arterial_support:
        ecmo_upper, _, _ = watershed_ecmo_fractions(
            q_eff, max(0.0, engine.hemo.state.pulmonary_flow), st.cannulation,
        )
    return {
        "pulmonary_flow_l": engine.hemo.state.pulmonary_flow,
        "ecmo_blood_flow_l": q_eff,
        "ecmo_sweep_l": st.sweep_gas_l_min,
        "ecmo_fi_agent": (st.sweep_sevo_percent / 100.0) if (is_sevo and engine.config.sevoflurane_enabled) else 0.0,
        "ecmo_conductance_l_min": ecmo.volatile_conductance_l_min,
        "ecmo_is_arterial": ecmo.is_arterial_support,
        "ecmo_upper_share": ecmo_upper,
    }


def _supported_minute_ventilation(engine: SimulationEngine) -> float:
    """Return active positive-pressure minute ventilation (L/min BTPS) for circuit leak accounting."""
    if engine.vent.has_measured_breath:
        return engine.vent.monitors.mv_supported
    vent_on = ventilator_active(engine)
    if vent_on and engine.vent.settings.mode in VOLUME_TARGETED:
        return engine.vent.settings.rr * engine.vent.settings.tv / 1000.0
    if engine.bag_mask_active and not vent_on and engine.apl_cmh2o > 0.0:
        return engine.bag_mask_rr * engine.bag_mask_vt
    return 0.0


def compute_ventilator_drive_demand(
    engine: SimulationEngine,
    *,
    vent_on: bool | None = None,
    connected_circuit: bool | None = None,
    fgf_l_min: float | None = None,
) -> float:
    """Return pneumatic ventilator drive-gas demand (L/min) for the current mode and spirometry."""
    if engine.circuit.gas_supply.drive_gas_mode == "electric":
        return 0.0
    active = ventilator_active(engine) if vent_on is None else vent_on
    if not active:
        return 0.0
    connected = circuit_connected(engine) if connected_circuit is None else connected_circuit
    s_vent = engine.vent.settings
    pip_now = (
        0.0
        if not connected
        else (
            engine.vent.monitors.paw_peak
            if engine.vent.has_measured_breath and engine.vent.monitors.paw_peak > 0.0
            else (s_vent.peep + s_vent.p_insp)
        )
    )
    mandatory_target_active = (
        (s_vent.mode in VOLUME_TARGETED and s_vent.tv >= MIN_DELIVERABLE_TV_ML)
        or (s_vent.mode in ("PCV", "SIMV-PC") and s_vent.p_insp >= MIN_DELIVERABLE_PRESSURE_CMH2O)
    )
    mand_rr_eff = s_vent.rr if (mandatory_target_active and s_vent.rr >= MIN_DELIVERABLE_RR) else 0.0
    psv_backup_rr = (
        s_vent.rr
        if (
            s_vent.mode == "PSV"
            and engine.vent._backup
            and s_vent.rr >= MIN_DELIVERABLE_RR
            and s_vent.p_insp >= MIN_DELIVERABLE_PRESSURE_CMH2O
        )
        else 0.0
    )
    if not connected:
        drive_rr = psv_backup_rr if s_vent.mode == "PSV" else mand_rr_eff
        mv_supported_arg: float | None = None
    elif engine.vent.has_measured_breath:
        mv_sup = engine.vent.monitors.mv_supported
        rr_sup = engine.vent.monitors.rr_supported
        if s_vent.mode == "PSV":
            drive_rr = max(rr_sup if mv_sup > 0.0 else 0.0, psv_backup_rr)
        elif s_vent.mode.startswith("SIMV"):
            drive_rr = max(mand_rr_eff, rr_sup) if mv_sup > 0.0 else mand_rr_eff
        elif not mandatory_target_active:
            drive_rr = 0.0
        else:
            drive_rr = max(mand_rr_eff, rr_sup)
        mv_supported_arg = (
            mv_sup
            if (
                mandatory_target_active
                or (s_vent.mode == "PSV" and (mv_sup > 0.0 or psv_backup_rr <= 0.0))
                or s_vent.p_support >= MIN_DELIVERABLE_PRESSURE_CMH2O
            )
            else (None if psv_backup_rr > 0.0 else 0.0)
        )
    else:
        drive_rr = psv_backup_rr if s_vent.mode == "PSV" else mand_rr_eff
        mv_supported_arg = None
    if (s_vent.mode in ("PCV", "SIMV-PC") or psv_backup_rr > 0.0) and mv_supported_arg is None:
        drive_vt_l = min(
            1.5,
            max(0.0, s_vent.p_insp) * (0.05 if not connected else engine.resp_mech.compliance),
        )
    else:
        drive_vt_l = s_vent.tv / 1000.0 if mandatory_target_active else 0.0
    fgf_eff = engine.circuit.fgf_total() if fgf_l_min is None else fgf_l_min
    return engine.circuit.gas_supply.ventilator_drive_gas_demand_l_min(
        vent_is_on=True,
        mode=s_vent.mode,
        rr=drive_rr,
        vt_l=drive_vt_l,
        ie_ratio=s_vent.ie_ratio,
        t_insp=s_vent.t_insp,
        pip_cmh2o=pip_now,
        fgf_l_min=fgf_eff,
        mv_supported_l_min=mv_supported_arg,
    )


def evaluate_and_apply_pacemaker(
    engine: SimulationEngine, dt: float | None, *, base_excess: float | None = None,
):
    """Evaluate pacemaker capture against current rhythm and myocardial state, and apply to hemo."""
    hemo = engine.hemo
    ecmo = engine.extracorporeal
    pacemaker = engine.pacemaker
    if base_excess is None:
        if ecmo.is_arterial_support or engine.resp.has_regional_arterial_pools:
            _, _, cor_pco2, cor_ph = regional_arterial_gases(engine, "coronary")
            be_val = standard_base_excess(cor_ph, plasma_bicarbonate(cor_ph, cor_pco2))
        else:
            be_val = engine.resp.state.base_excess
    else:
        be_val = base_excess
    pace_temp_c = effective_myocardial_temp_c(engine)
    unpaced_sv = hemo.unpaced_rhythm_sv_factor()
    if pacemaker.mode == "off":
        rhythm_now = hemo.rhythm_type
        ischemia_now = hemo.coronary.ischemia
        hypoxia_now = hemo.myocardial_hypoxia
        efail_now = hemo.coronary.energy_failure
        hyperk_now = hemo.hyperkalemia_block
        na_now = engine.toxicity.conduction_block
        mg_now = hemo.magnesium_block
        off_key = (
            rhythm_now, ischemia_now, hypoxia_now, efail_now,
            hyperk_now, na_now, mg_now, round(pace_temp_c, 2), round(be_val, 2), unpaced_sv,
        )
        if (
            dt is not None
            and pacemaker._smoothed_discomfort == 0.0
            and not pacemaker._sv_transition_active
            and not hemo._pacing_captured
            and hemo._pacing_mode == "off"
            and hemo._pacing_sv_mult == 1.0
            and not hemo._pacing_sv_unified
            and pacemaker._last_intrinsic_rhythm is rhythm_now
            and getattr(pacemaker, "_last_off_threshold_key", None) == off_key
        ):
            return pacemaker.status
        status = pacemaker.evaluate(
            intrinsic_rhythm=rhythm_now,
            intrinsic_hr=0.0,
            ischemia=ischemia_now,
            hypoxia=hypoxia_now,
            energy_failure=efail_now,
            hyperkalemia_block=hyperk_now,
            sodium_block=na_now,
            magnesium_block=mg_now,
            temp_c=pace_temp_c,
            base_excess=be_val,
            unpaced_sv_mult=unpaced_sv,
            dt=dt,
        )
        pacemaker._last_off_threshold_key = off_key
        unified = pacemaker._sv_transition_active
        if (
            hemo._pacing_captured
            or hemo._pacing_mode != "off"
            or hemo._pacing_sv_mult != 1.0
            or hemo._pacing_sv_unified
            or unified
        ):
            hemo.set_pacing_capture(
                captured=status.captured,
                mode=status.mode,
                rate_bpm=status.paced_hr,
                sv_multiplier=status.sv_multiplier if unified else 1.0,
                unified=unified,
            )
        return status
    pacemaker._last_off_threshold_key = None
    cardioplegia_now = ecmo.is_arterial_support and ecmo.state.cardioplegia_arrest
    status = pacemaker.evaluate(
        intrinsic_rhythm=hemo.rhythm_type,
        intrinsic_hr=hemo.intrinsic_rhythm_hr(),
        lap=hemo._last_lap_tm,
        ischemia=hemo.coronary.ischemia,
        hypoxia=hemo.myocardial_hypoxia,
        energy_failure=hemo.coronary.energy_failure,
        hyperkalemia_block=hemo.hyperkalemia_block,
        sodium_block=engine.toxicity.conduction_block,
        magnesium_block=hemo.magnesium_block,
        adenosine_av_block=hemo.adenosine_av_block,
        temp_c=pace_temp_c,
        base_excess=be_val,
        cardioplegia_arrest=cardioplegia_now,
        stimulus_tolerance=engine._tol_current,
        unpaced_sv_mult=unpaced_sv,
        stiff_lv_atrial_kick=hemo._aortic_stenosis,
        dt=dt,
    )
    unified = status.captured or pacemaker._sv_transition_active
    hemo.set_pacing_capture(
        captured=status.captured,
        mode=status.mode,
        rate_bpm=status.paced_hr,
        sv_multiplier=status.sv_multiplier if unified else 1.0,
        unified=unified,
    )
    return status


def step_machine(
    engine: SimulationEngine,
    dt: float,
    co_now: float | None = None,
    *,
    cpb_flow_override: float | None = None,
) -> tuple[float, float]:
    """Update machine state and return inspired volatile fractions."""
    circuit = engine.circuit
    resp = engine.resp
    btps_to_stpd = resp.btps_to_stpd
    if engine._o2_flush_remaining_s > 1e-9 and dt > 0.0:
        flush_dt = min(dt, engine._o2_flush_remaining_s)
        circuit.o2_flush_flow = O2_FLUSH_FLOW_L_MIN * (flush_dt / dt)
        engine._o2_flush_remaining_s = max(0.0, engine._o2_flush_remaining_s - dt)
        if engine._o2_flush_remaining_s <= 1e-9:
            engine._o2_flush_remaining_s = 0.0
    else:
        engine._o2_flush_remaining_s = 0.0
        circuit.o2_flush_flow = 0.0
    fgf_now = circuit.fgf_total()
    if engine.config.sevoflurane_enabled:
        circuit.vaporizer_on = bool(engine.vaporizer.state.is_on)
        circuit.vaporizer_setting = engine.vaporizer.state.setting if circuit.vaporizer_on else 0.0
    else:
        circuit.vaporizer_on = False
        circuit.vaporizer_setting = 0.0

    if co_now is None:
        co_now = engine.hemo.state.co
    shunt_now = engine.aeration.shunt_fraction
    temp_now = engine.state.temp_c
    ecmo_active = engine.extracorporeal.is_active
    pulm_q = engine.hemo.state.pulmonary_flow if ecmo_active else None
    pk_n2o = engine.pk_n2o
    pk_sevo = engine.pk_sevo
    n2o_uptake = (
        0.0
        if (pk_n2o._is_empty() and "alveolar_uptake_l_min" not in pk_n2o.__dict__)
        else pk_n2o.alveolar_uptake_l_min(co_now, shunt_now, temp_c=temp_now, pulmonary_flow_l=pulm_q)
    )
    sevo_uptake = (
        0.0
        if (pk_sevo._is_empty() and "alveolar_uptake_l_min" not in pk_sevo.__dict__)
        else pk_sevo.alveolar_uptake_l_min(co_now, shunt_now, temp_c=temp_now, pulmonary_flow_l=pulm_q)
    )
    agent_uptake = n2o_uptake + sevo_uptake
    target_lung_vol = engine.aeration.frc
    circuit_share = mask_circuit_share(engine)
    apneic_limit: float | None = None
    leak_l_min = 0.0
    vent_on = ventilator_active(engine)
    if vent_on and (
        engine.state.airway_mode == AirwayType.NONE
        or (engine.state.airway_mode == AirwayType.MASK and engine.mask_seal <= 0.0)
    ):
        # An open Y-piece with the ventilator running vents driving breaths to room air,
        # draining the ascending bellows unless FGF matches or exceeds minute leak.
        s_vent = engine.vent.settings
        if s_vent.mode in VOLUME_TARGETED:
            vol_mv = (
                max(0.0, s_vent.rr * s_vent.tv / 1000.0)
                if (s_vent.rr >= MIN_DELIVERABLE_RR and s_vent.tv >= MIN_DELIVERABLE_TV_ML)
                else 0.0
            )
            open_mv = vol_mv + 0.45 * max(0.0, s_vent.peep)
        elif s_vent.mode == "CPAP":
            open_mv = 0.45 * max(0.0, s_vent.peep)
        elif s_vent.mode == "PSV":
            backup_active = (
                engine.vent._backup
                and s_vent.rr >= MIN_DELIVERABLE_RR
                and s_vent.p_insp >= MIN_DELIVERABLE_PRESSURE_CMH2O
            )
            pinsp_mv = (
                max(0.0, s_vent.rr * 0.5 * max(0.25, s_vent.p_insp / 15.0))
                if backup_active
                else 0.0
            )
            open_mv = pinsp_mv + 0.45 * max(0.0, s_vent.peep)
        else:
            pinsp_mv = (
                max(0.0, s_vent.rr * 0.5 * max(0.25, s_vent.p_insp / 15.0))
                if (s_vent.rr >= MIN_DELIVERABLE_RR and s_vent.p_insp >= MIN_DELIVERABLE_PRESSURE_CMH2O)
                else 0.0
            )
            open_mv = pinsp_mv + 0.45 * max(0.0, s_vent.peep)
        leak_l_min = open_mv * btps_to_stpd
    elif not vent_on and (
        engine.state.airway_mode == AirwayType.NONE
        or (engine.state.airway_mode == AirwayType.MASK and engine.mask_seal <= 0.0)
    ):
        open_bag_mv = (
            max(0.0, engine.bag_mask_rr * engine.bag_mask_vt)
            if (
                engine.bag_mask_active
                and engine.bag_mask_rr >= MIN_DELIVERABLE_RR
                and engine.bag_mask_vt * 1000.0 >= MIN_DELIVERABLE_TV_ML
                and engine.apl_cmh2o >= MIN_DELIVERABLE_PRESSURE_CMH2O
            )
            else 0.0
        )
        open_apl_mv = 0.45 * max(0.0, engine._apl_pressure)
        leak_l_min = (open_bag_mv + open_apl_mv) * btps_to_stpd
    elif is_esophageal_intubation(engine) and assisted_positive_pressure(engine):
        esoph_mv = _supported_minute_ventilation(engine)
        leak_l_min = max(0.0, esoph_mv) * (1.0 - ESOPHAGEAL_RETURN_FRACTION) * btps_to_stpd
    elif engine.state.airway_mode == AirwayType.SGA and assisted_positive_pressure(engine):
        sga_mv = _supported_minute_ventilation(engine)
        leak_l_min = max(0.0, sga_mv) * mask_leak(engine) * btps_to_stpd
    elif engine.state.airway_mode == AirwayType.MASK and circuit_connected(engine):
        eff_seal = effective_mask_seal(engine)
        if assisted_positive_pressure(engine):
            supported_mv = _supported_minute_ventilation(engine)
            leak_l_min = max(0.0, supported_mv) * mask_leak(engine) * btps_to_stpd
        if eff_seal < 0.999:
            cpap_cmh2o = (
                engine.vent.settings.peep
                if vent_on
                else engine._apl_pressure
            )
            if cpap_cmh2o > 0.0:
                exp_share = 1.0
                if vent_on:
                    period = engine.vent.mandatory_period_s
                    if period is not None and math.isfinite(period) and period > 0.0:
                        s_v = engine.vent.settings
                        if s_v.mode.startswith("SIMV"):
                            t_insp = min(s_v.t_insp, 0.8 * period)
                        else:
                            t_insp = period * s_v.ie_ratio / (1.0 + s_v.ie_ratio)
                        exp_share = max(0.0, 1.0 - t_insp / period)
                elif engine.bag_mask_active and engine.bag_mask_rr > 0.0 and engine.apl_cmh2o > 0.0:
                    period = 60.0 / engine.bag_mask_rr
                    exp_share = max(0.0, 1.0 - min(BAG_TI_MAX_S, period / 3.0) / period)
                leak_l_min += exp_share * 0.45 * cpap_cmh2o * (1.0 - eff_seal) * btps_to_stpd
    rebreathed_share = 1.0
    exchange = None
    va = 0.0
    sevo_result = None
    n2o_result = None
    if circuit_share <= 0.0:
        airway = engine.airway_status
        patency = clamp01(airway.patency)
        raw_va = max(0.0, engine.state.va) * (clamp01(patency / 0.05) if patency < 0.05 else 1.0)
        va = resp.exchange_va(raw_va, airway.vq_mismatch)
        tracheal_fio2, fi_sevo, fi_n2o, tracheal_fin2 = advance_tracheal_gas(
            engine, dt, effective_va=va, circuit_share=0.0,
            avail_flow=math.inf, vent_on=vent_on, target=(0.21, 0.0, 0.0, 0.79),
        )
        uptake_o2 = uptake_sevo = uptake_n2o = uptake_n2 = 0.0
    else:
        airway = engine.airway_status
        patency = clamp01(airway.patency)
        raw_va = max(0.0, engine.state.va) * (clamp01(patency / 0.05) if patency < 0.05 else 1.0)
        va = resp.exchange_va(raw_va, airway.vq_mismatch)
        va_circuit = va * circuit_share
        inflow_pre = circuit.total_inflow(fgf=fgf_now)
        fresh_btps = inflow_pre / btps_to_stpd
        rebreathed_share = (
            clamp01(1.0 - fresh_btps / max(0.1, va_circuit))
            if va_circuit > 0.0
            else 0.0
        )
        composition = circuit.composition
        deliv = circuit.deliverable_flow(dt, inflow=inflow_pre)
        apneic_limit = deliv if circuit_share >= 1.0 - 1e-9 else deliv + (1.0 - circuit_share) * 10.0
        terms = resp.passive_exchange_terms(
            target_lung_vol, patency, agent_uptake, dt, apneic_limit,
        )
        exchange = terms
        frc_inflow_stpd = max(0.0, terms.exhaled_vc_btps_l) * btps_to_stpd * 60.0 / dt if dt > 0.0 else 0.0
        inflow_stpd = terms.passive_stpd_l_min + frc_inflow_stpd
        old_tracheal = engine._tracheal_gas
        if circuit_share >= 1.0 - 1e-9:
            tgt_o2 = composition.fio2
            tgt_sevo = composition.fi_agent
            tgt_n2o = composition.fin2o
        else:
            tgt_o2 = circuit_share * composition.fio2 + (1.0 - circuit_share) * 0.21
            tgt_sevo = circuit_share * composition.fi_agent
            tgt_n2o = circuit_share * composition.fin2o
        tgt_gas = (tgt_o2, tgt_sevo, tgt_n2o, max(0.0, 1.0 - tgt_o2 - tgt_sevo - tgt_n2o))
        tracheal_fio2, tracheal_fi_sevo, tracheal_fin2o, tracheal_fin2 = advance_tracheal_gas(
            engine, dt, inflow_stpd_l_min=inflow_stpd, effective_va=va,
            circuit_share=circuit_share, avail_flow=apneic_limit, vent_on=vent_on, target=tgt_gas,
        )
        fi_sevo = tracheal_fi_sevo
        fi_n2o = tracheal_fin2o
        if circuit_share >= 1.0 - 1e-9:
            circuit_fio2, circuit_fi_sevo, circuit_fin2o, circuit_fin2 = (
                tracheal_fio2, tracheal_fi_sevo, tracheal_fin2o, tracheal_fin2
            )
        else:
            circuit_fio2 = composition.fio2
            circuit_fi_sevo = composition.fi_agent
            circuit_fin2o = composition.fin2o
            circuit_fin2 = composition.fin2
        alv_ds = resp.alveolar_deadspace_fraction
        if ecmo_active:
            sevo_ecmo_kw = _extracorporeal_volatile_kwargs(
                engine, is_sevo=True, cpb_flow_override=cpb_flow_override,
            )
            n2o_ecmo_kw = _extracorporeal_volatile_kwargs(
                engine, is_sevo=False, cpb_flow_override=cpb_flow_override,
            )
            sevo_btps, sevo_result = engine.pk_sevo.preview_exchange(
                dt, fi_sevo, va, co_now, temp_c=temp_now, lung_volume_l=terms.gas_vol_l,
                exhaled_volume_change_l=terms.exhaled_vc_btps_l,
                shunt_fraction=shunt_now, companion_uptake_l_min=terms.companion_btps_l_min,
                passive_inflow_l_min=terms.passive_o2_btps_l_min,
                circuit_share=circuit_share, circuit_fi_agent=circuit_fi_sevo,
                alveolar_deadspace=alv_ds,
                **sevo_ecmo_kw,
            )
            n2o_btps, n2o_result = engine.pk_n2o.preview_exchange(
                dt, fi_n2o, va, co_now, temp_c=temp_now, lung_volume_l=terms.gas_vol_l,
                exhaled_volume_change_l=terms.exhaled_vc_btps_l,
                shunt_fraction=shunt_now, companion_uptake_l_min=terms.companion_btps_l_min,
                passive_inflow_l_min=terms.passive_o2_btps_l_min,
                circuit_share=circuit_share, circuit_fi_agent=circuit_fin2o,
                alveolar_deadspace=alv_ds,
                **n2o_ecmo_kw,
            )
        else:
            pk_sevo = engine.pk_sevo
            if (
                fi_sevo <= 0.0
                and circuit_fi_sevo <= 0.0
                and pk_sevo._is_empty()
                and "preview_exchange" not in pk_sevo.__dict__
            ):
                sevo_btps, sevo_result = 0.0, None
            else:
                sevo_btps, sevo_result = pk_sevo.preview_exchange(
                    dt, fi_sevo, va, co_now, temp_c=temp_now, lung_volume_l=terms.gas_vol_l,
                    exhaled_volume_change_l=terms.exhaled_vc_btps_l,
                    shunt_fraction=shunt_now, companion_uptake_l_min=terms.companion_btps_l_min,
                    passive_inflow_l_min=terms.passive_o2_btps_l_min,
                    circuit_share=circuit_share, circuit_fi_agent=circuit_fi_sevo,
                    alveolar_deadspace=alv_ds,
                )
            pk_n2o = engine.pk_n2o
            if (
                fi_n2o <= 0.0
                and circuit_fin2o <= 0.0
                and pk_n2o._is_empty()
                and "preview_exchange" not in pk_n2o.__dict__
            ):
                n2o_btps, n2o_result = 0.0, None
            else:
                n2o_btps, n2o_result = pk_n2o.preview_exchange(
                    dt, fi_n2o, va, co_now, temp_c=temp_now, lung_volume_l=terms.gas_vol_l,
                    exhaled_volume_change_l=terms.exhaled_vc_btps_l,
                    shunt_fraction=shunt_now, companion_uptake_l_min=terms.companion_btps_l_min,
                    passive_inflow_l_min=terms.passive_o2_btps_l_min,
                    circuit_share=circuit_share, circuit_fi_agent=circuit_fin2o,
                    alveolar_deadspace=alv_ds,
                )
        uptake_sevo = sevo_btps * btps_to_stpd
        uptake_n2o = n2o_btps * btps_to_stpd
        ecmo_flow_ref = (
            cpb_flow_override
            if (ecmo_active and engine.extracorporeal.is_cpb and cpb_flow_override is not None)
            else (engine.extracorporeal.state.blood_flow_l_min if ecmo_active else 0.0)
        )
        if circuit_share >= 1.0 - 1e-9:
            raw_o2, uptake_n2 = resp.o2_and_n2_exchange_l_min(
                circuit_fio2, circuit_fin2, raw_va, airway.patency, airway.vq_mismatch, dt,
                n2o_uptake_l_min=agent_uptake, apneic_flow_limit_l_min=apneic_limit,
                lung_volume_l=target_lung_vol, cardiac_output=co_now, shunt_fraction=shunt_now,
                exchange=terms, effective_va_l_min=va,
                ecmo_flow=ecmo_flow_ref, alveolar_vent_l_min=va,
            )
            uptake_o2 = circuit_share * raw_o2
        else:
            mixing = va * dt / (120.0 * terms.gas_vol_l) if terms.gas_vol_l > 0.0 else 0.0
            alveolar_n2 = resp.alveolar_fn2
            frc_stpd_l_min = terms.exhaled_vc_btps_l * btps_to_stpd * 60.0 / dt if dt > 0.0 else 0.0
            frc_n2 = circuit_fin2 if frc_stpd_l_min >= 0.0 else alveolar_n2
            washout_stpd = terms.washout_stpd_l * 60.0 / dt if dt > 0.0 else 0.0
            tidal_scale = va_circuit * btps_to_stpd / (1.0 + mixing)
            uptake_n2_partial = tidal_scale * (circuit_fin2 - alveolar_n2) + circuit_share * (
                frc_stpd_l_min * frc_n2 + terms.passive_stpd_l_min * circuit_fin2 - washout_stpd * alveolar_n2
            )
            if circuit_share > 0.90:
                blend = clamp01((circuit_share - 0.90) / 0.10)
                raw_o2, raw_n2 = resp.o2_and_n2_exchange_l_min(
                    circuit_fio2, circuit_fin2, raw_va, airway.patency, airway.vq_mismatch, dt,
                    n2o_uptake_l_min=agent_uptake, apneic_flow_limit_l_min=apneic_limit,
                    lung_volume_l=target_lung_vol, cardiac_output=co_now, shunt_fraction=shunt_now,
                    exchange=terms, effective_va_l_min=va,
                    ecmo_flow=ecmo_flow_ref, alveolar_vent_l_min=va,
                )
                uptake_n2 = (1.0 - blend) * uptake_n2_partial + blend * (circuit_share * raw_n2)
                uptake_o2 = circuit_share * raw_o2
            else:
                uptake_n2 = uptake_n2_partial
                uptake_o2 = circuit_share * resp.oxygen_exchange_l_min(
                    circuit_fio2, raw_va,
                    airway.patency, airway.vq_mismatch, dt,
                    n2o_uptake_l_min=agent_uptake,
                    apneic_flow_limit_l_min=apneic_limit,
                    lung_volume_l=target_lung_vol,
                    cardiac_output=co_now, shunt_fraction=shunt_now,
                    exchange=terms, effective_va_l_min=va,
                    ecmo_flow=ecmo_flow_ref, alveolar_vent_l_min=va,
                )
        # Gas stored in or flushed from the conserved dead-space buffer stays in
        # exact mass balance with the sealed breathing circuit across apneic and tidal flows.
        new_tracheal = engine._tracheal_gas
        if circuit_share >= 1.0 - 1e-9 and dt > 0.0 and new_tracheal != old_tracheal:
            ds_rate = DEADSPACE_APNEIC_STPD_L * 60.0 / dt
            uptake_o2 += ds_rate * (new_tracheal[0] - old_tracheal[0])
            uptake_sevo += ds_rate * (new_tracheal[1] - old_tracheal[1])
            uptake_n2o += ds_rate * (new_tracheal[2] - old_tracheal[2])
            uptake_n2 += ds_rate * (new_tracheal[3] - old_tracheal[3])
    pre_reservoir = circuit.reservoir_volume
    pre_bellows = circuit.bellows_fraction
    drive_demand = compute_ventilator_drive_demand(engine, vent_on=vent_on, fgf_l_min=fgf_now)
    aux_o2_demand = engine.one_lung.nondep_cpap_o2_flow_l_min
    circuit.step(
        dt,
        uptake_o2,
        uptake_sevo,
        uptake_n2o,
        uptake_n2,
        leak_l_min=leak_l_min,
        rebreathed_share=rebreathed_share,
        drive_gas_l_min=drive_demand,
        aux_o2_flow_l_min=aux_o2_demand,
        vaporizer=engine.vaporizer if engine.config.sevoflurane_enabled else None,
    )
    circuit.vaporizer_on = bool(engine.config.sevoflurane_enabled and engine.vaporizer.state.is_on)
    if not circuit.vaporizer_on:
        circuit.vaporizer_setting = 0.0
    sync_inspired_gas(engine)
    engine._step_gas = StepGasCache(
        tracheal_fio2=tracheal_fio2,
        n2o_uptake_l_min=n2o_uptake,
        lung_volume_l=target_lung_vol,
        tracheal_fin2=tracheal_fin2,
        sevo_uptake_l_min=sevo_uptake,
        apneic_limit_l_min=apneic_limit,
        reservoir_volume_l=pre_reservoir,
        bellows_fraction=pre_bellows,
        exchange=exchange,
        va=va,
        co=co_now,
        sevo_result=sevo_result,
        n2o_result=n2o_result,
        dt=dt,
        total_inflow_l_min=circuit.total_inflow(),
        o2_flush_l_min=circuit.last_o2_flush_flow,
    )
    return fi_sevo, fi_n2o


def step_pk(
    engine: SimulationEngine,
    dt: float,
    fi_sevo: float,
    fi_n2o: float,
    co_curr: float,
    *,
    cpb_flow_override: float | None = None,
    upper_ph_37: float | None = None,
    refresh_coag_outputs: bool = True,
) -> None:
    """Update pharmacokinetic models and synchronize their public state."""
    state = engine.state
    aeration = engine.aeration
    airway = engine.airway_status
    resp = engine.resp
    patency = clamp01(airway.patency)
    va = resp.exchange_va(state.va, airway.vq_mismatch) if patency > 0.0 else 0.0
    cache = engine._step_gas
    share_pk = mask_circuit_share(engine) if circuit_connected(engine) else 0.0
    if cache is not None and cache.exchange is not None:
        terms = cache.exchange
    else:
        if cache is not None:
            agent_uptake = cache.n2o_uptake_l_min + cache.sevo_uptake_l_min
        else:
            pulm_q = engine.hemo.state.pulmonary_flow if engine.extracorporeal.is_active else None
            agent_uptake = (
                engine.pk_n2o.alveolar_uptake_l_min(
                    co_curr, aeration.shunt_fraction, temp_c=state.temp_c, pulmonary_flow_l=pulm_q,
                )
                + engine.pk_sevo.alveolar_uptake_l_min(
                    co_curr, aeration.shunt_fraction, temp_c=state.temp_c, pulmonary_flow_l=pulm_q,
                )
            )
        target_lung_vol = cache.lung_volume_l if cache is not None else aeration.frc
        if share_pk > 0.0:
            base_cap = max(0.0, engine.circuit.deliverable_flow_l_min)
            fallback_flow_cap: float | None = (
                base_cap if share_pk >= 1.0 - 1e-9 else base_cap + (1.0 - share_pk) * 10.0
            )
        else:
            fallback_flow_cap = None
        terms = resp.passive_exchange_terms(
            target_lung_vol,
            patency,
            agent_uptake,
            dt,
            cache.apneic_limit_l_min if cache is not None else None,
            fallback_flow_cap=fallback_flow_cap,
        )
    uptake_scale = 1.0 - share_pk * (1.0 - engine.circuit.last_uptake_scale)
    va_sevo = va * uptake_scale if fi_sevo > engine.pk_sevo.state.p_alv else va
    va_n2o = va * uptake_scale if fi_n2o > engine.pk_n2o.state.p_alv else va
    ecmo_active = engine.extracorporeal.is_active
    alv_ds = resp.alveolar_deadspace_fraction
    pk_sevo = engine.pk_sevo
    pk_n2o = engine.pk_n2o
    if (
        cache is not None
        and cache.sevo_result is not None
        and va_sevo == cache.va
        and co_curr == cache.co
    ):
        pk_sevo.commit_integration(cache.sevo_result, dt, temp_c=state.temp_c)
    elif fi_sevo <= 0.0 and not ecmo_active and pk_sevo._is_empty() and "step" not in pk_sevo.__dict__:
        pk_sevo._zero_step(terms.gas_vol_l)
    else:
        sevo_kw = (
            _extracorporeal_volatile_kwargs(engine, is_sevo=True, cpb_flow_override=cpb_flow_override)
            if ecmo_active
            else {}
        )
        pk_sevo.step(
            dt, fi_sevo, va_sevo, co_curr, temp_c=state.temp_c,
            lung_volume_l=terms.gas_vol_l, shunt_fraction=aeration.shunt_fraction,
            companion_uptake_l_min=terms.companion_btps_l_min,
            passive_inflow_l_min=terms.passive_o2_btps_l_min,
            exhaled_volume_change_l=terms.exhaled_vc_btps_l,
            alveolar_deadspace=alv_ds,
            **sevo_kw,
        )
    if (
        cache is not None
        and cache.n2o_result is not None
        and va_n2o == cache.va
        and co_curr == cache.co
    ):
        pk_n2o.commit_integration(cache.n2o_result, dt, temp_c=state.temp_c)
    elif fi_n2o <= 0.0 and not ecmo_active and pk_n2o._is_empty() and "step" not in pk_n2o.__dict__:
        pk_n2o._zero_step(terms.gas_vol_l)
    else:
        n2o_kw = (
            _extracorporeal_volatile_kwargs(engine, is_sevo=False, cpb_flow_override=cpb_flow_override)
            if ecmo_active
            else {}
        )
        pk_n2o.step(
            dt, fi_n2o, va_n2o, co_curr, temp_c=state.temp_c,
            lung_volume_l=terms.gas_vol_l, shunt_fraction=aeration.shunt_fraction,
            companion_uptake_l_min=terms.companion_btps_l_min,
            passive_inflow_l_min=terms.passive_o2_btps_l_min,
            exhaled_volume_change_l=terms.exhaled_vc_btps_l,
            alveolar_deadspace=alv_ds,
            **n2o_kw,
        )
    if ecmo_active:
        engine.extracorporeal.state.exhaust_sevo_percent = float(pk_sevo.last_exhaust_fraction * 100.0)
    sync_inhaled_agents(engine)

    rates = engine.infusion_rates
    sim_time = state.time
    time_eps = _tci_time_eps(sim_time + dt)
    mus_sevo_mac = skeletal_muscle_sevo_mac(engine)
    mus_n2o_mac = skeletal_muscle_n2o_mac(engine)
    tof_pd = engine.tof_pd
    if mus_sevo_mac > 0.0 or mus_n2o_mac > 0.0 or tof_pd.nmj_mac_sevo > 0.0 or tof_pd.nmj_mac_n2o > 0.0:
        tof_pd.step_volatile_equilibration(
            dt,
            mus_sevo_mac,
            mus_n2o_mac,
            circulation=engine.hemo.circulation_fraction(co_curr),
        )
    mac_sevo = tof_pd.nmj_mac_sevo
    mac_n2o = tof_pd.nmj_mac_n2o
    segmented_keys = (
        {
            key
            for key, ctrl in engine.tci.items()
            if dt > 0.0 and ctrl.next_update_time < sim_time + dt - time_eps
        }
        if engine.tci
        else ()
    )

    ecmo = engine.extracorporeal
    is_cpb = ecmo.is_cpb
    seq_flow = 0.0
    if ecmo_active:
        if is_cpb:
            seq_flow = (
                cpb_flow_override
                if cpb_flow_override is not None
                else ecmo.state.blood_flow_l_min
            )
        elif ecmo.is_vv:
            recirc = recirculation_fraction(
                ecmo.state.blood_flow_l_min, engine.hemo.state.pulmonary_flow, ecmo.state.cannulation,
            )
            seq_flow = ecmo.state.blood_flow_l_min * (1.0 - recirc)
        else:
            seq_flow = ecmo.state.blood_flow_l_min
        if seq_flow > 1e-6 and dt > 0.0:
            ecmo.sequestration.step(
                0.5 * dt,
                seq_flow,
                engine.pk,
                membrane_area_m2=ecmo.state.membrane_area_m2,
                active=True,
            )
    txa_rate = rates.get("txa", 0.0)
    txa_auto_stopped = False
    if txa_rate > 0.0:
        txa_limit_mg = max(2000.0, min(4000.0, 50.0 * max(1.0, engine.patient.weight)))
        txa_rem_mg = max(0.0, txa_limit_mg - engine.txa_total_mg)
        if txa_rate * dt >= txa_rem_mg - 1e-6:
            txa_rate = txa_rem_mg / dt if dt > 0.0 else 0.0
            txa_auto_stopped = True
    max_c1_by_key = engine._pk_max_c1
    active_sync: list[int] | None = None if ecmo_active else []
    if not segmented_keys or "roc" not in segmented_keys:
        roc_rate = rates["roc"]
        roc_eff_rate, roc_held = _cap_rate_for_c1_limit(
            engine._pk_roc, dt, roc_rate, max_c1_by_key.get("roc"),
        )
        _step_roc_drug(engine, dt, roc_eff_rate, mac_sevo, mac_n2o)
        if roc_rate > 0.0 and (roc_held or float(engine._pk_roc.state.c1) >= max_c1_by_key["roc"] - 1e-9):
            _auto_hold_drug_ceiling(engine, "roc", sim_time + dt)
    step_by_key = engine._pk_step_by_key
    active_step = engine._active_pk_step
    active_all = engine._active_pk_all
    if segmented_keys:
        for key in segmented_keys:
            if key in step_by_key:
                active_step.add(key)
    for key in tuple(active_step):
        model, is_simple, has_infusion, sync_idx, all_idx = step_by_key[key]
        if segmented_keys and key in segmented_keys:
            if active_sync is not None and sync_idx >= 0:
                active_sync.append(sync_idx)
            continue
        rate = txa_rate if key == "txa" else (rates[key] if has_infusion else 0.0)
        key_max_c1 = max_c1_by_key.get(key) if rate > 0.0 else None
        was_tci = key in engine.tci
        if is_simple:
            s = model.state
            if rate or s.c1 or s.ce or s.c2 or s.c3 or model.basal_input_rate:
                delivered_rate, held = _step_pk_with_c1_limit(model, dt, rate, key_max_c1)
                if was_tci and delivered_rate > 0.0 and dt > 0.0:
                    engine._record_tci_delivery(
                        key, sim_time, sim_time + dt, delivered_rate * dt, engine.tci[key].target,
                    )
                if held:
                    _auto_hold_drug_ceiling(engine, key, sim_time + dt)
                    rate = 0.0
                if active_sync is not None and sync_idx >= 0:
                    active_sync.append(sync_idx)
                if not rate and not model.basal_input_rate and not (s.c1 or s.ce or s.c2 or s.c3):
                    active_step.discard(key)
                    active_all.discard(all_idx)
            else:
                active_step.discard(key)
                active_all.discard(all_idx)
        elif rate or model.basal_input_rate or model.has_mass():
            delivered_rate, held = _step_pk_with_c1_limit(model, dt, rate, key_max_c1)
            if was_tci and delivered_rate > 0.0 and dt > 0.0:
                engine._record_tci_delivery(
                    key, sim_time, sim_time + dt, delivered_rate * dt, engine.tci[key].target,
                )
            if held:
                _auto_hold_drug_ceiling(engine, key, sim_time + dt)
                rate = 0.0
            if active_sync is not None and sync_idx >= 0:
                active_sync.append(sync_idx)
            if not rate and not model.basal_input_rate and not model.has_mass():
                active_step.discard(key)
                if not model._has_active_hemo_state():
                    active_all.discard(all_idx)
        else:
            active_step.discard(key)
            if not model._has_active_hemo_state():
                active_all.discard(all_idx)
    if txa_rate > 0.0:
        engine.txa_infused_mg += txa_rate * dt
    if txa_auto_stopped:
        from anasim.core.action_log import ACTION_INFUSION_RATE
        from anasim.core.clinical_actions import ActionFeedback

        engine.infusion_rates["txa"] = 0.0
        engine.actions.record(state.time + dt, ACTION_INFUSION_RATE, label="txa", amount=0.0)
        txa_limit_mg = max(2000.0, min(4000.0, 50.0 * max(1.0, engine.patient.weight)))
        engine._pending_auto_feedback.append(
            (
                state.time + dt,
                ActionFeedback(
                    "txa_max_dose",
                    f"Tranexamic acid infusion stopped at the cumulative ceiling ({txa_limit_mg:.0f} mg; <=50 mg/kg, max 4 g).",
                    blocked=True,
                ),
            )
        )
    alb_pk = engine.pk_albuterol
    if alb_pk.has_mass():
        alb_pk.circulation = engine.hemo.circulation_fraction(co_curr)
        alb_pk.pulmonary_circulation = engine.hemo.circulation_fraction(engine.hemo.state.pulmonary_flow)
        state.albuterol_ce = float(alb_pk.step(dt))
    elif state.albuterol_ce != 0.0:
        state.albuterol_ce = 0.0
    heparin_pk = engine._pk_heparin
    protamine_pk = engine._pk_protamine
    was_prot_rxn = engine.event_active("protamine_reaction")
    cpb_flow_for_coag = (
        cpb_flow_override
        if (is_cpb and cpb_flow_override is not None)
        else (ecmo.state.blood_flow_l_min if is_cpb else 0.0)
    )
    if refresh_coag_outputs:
        if upper_ph_37 is None:
            coag_ph, coag_ica = arterial_ph_and_ica(engine, "upper")
        else:
            coag_ph = upper_ph_37
            coag_ica = engine.hemo.fluids.arterial_ionized_calcium(coag_ph)
    else:
        coag_ph = 7.4 if upper_ph_37 is None else upper_ph_37
        coag_ica = 1.2
    hep_rate_req = rates["heparin"]
    prot_rate_req = rates["protamine"]
    hep_eff_rate, hep_held = _cap_rate_for_c1_limit(
        heparin_pk, dt, hep_rate_req, max_c1_by_key.get("heparin"),
    )
    prot_eff_rate, prot_held = _cap_rate_for_c1_limit(
        protamine_pk, dt, prot_rate_req, max_c1_by_key.get("protamine"),
    )
    engine.coagulation.step(
        dt,
        heparin_pk,
        protamine_pk,
        heparin_rate_u_s=hep_eff_rate,
        protamine_rate_mg_s=prot_eff_rate,
        temp_c=state.temp_c,
        ph=coag_ph,
        hematocrit=engine.hemo.arterial_hematocrit,
        baseline_hct=engine.hemo.baseline_hct,
        circulation=engine.hemo.circulation_fraction(co_curr),
        ionized_calcium_mmol_l=coag_ica,
        plasma_volume_ml=engine.hemo.coag_plasma_volume_ml,
        blood_volume_ml=engine.hemo.coag_blood_volume_ml,
        cpb_active=is_cpb,
        cpb_flow_fraction=clamp01(cpb_flow_for_coag / 0.5) if is_cpb else 0.0,
        capillary_leak_ml=engine.hemo.capillary_protein_leak_ml,
        thrombolysis_level=engine.embolism.thrombolysis_level,
        txa_plasma_mg_l=engine._pk_txa.state.c1,
        refresh_outputs=refresh_coag_outputs,
    )
    if hep_rate_req > 0.0 and (hep_held or float(heparin_pk.state.c1) >= max_c1_by_key["heparin"] - 1e-9):
        _auto_hold_drug_ceiling(engine, "heparin", sim_time + dt)
    if prot_rate_req > 0.0 and (prot_held or float(protamine_pk.state.c1) >= max_c1_by_key["protamine"] - 1e-9):
        _auto_hold_drug_ceiling(engine, "protamine", sim_time + dt)
    if not was_prot_rxn and engine.event_active("protamine_reaction"):
        engine.actions.record(state.time, ACTION_EVENT_START, label="protamine_reaction")
    if engine.config.tci_enabled:
        for key, model in engine.pump_pk.items():
            if segmented_keys and key in segmented_keys:
                continue
            if key in engine._pump_needs_reset:
                continue
            rate = rates.get(key, 0.0) if key in engine.tci else 0.0
            if rate or model.basal_input_rate or model.has_mass():
                model.step(dt, rate)
    for key in segmented_keys:
        ctrl = engine.tci[key]
        t_cur = sim_time
        t_end = sim_time + dt
        key_max_c1 = max_c1_by_key.get(key)
        while t_cur < t_end - time_eps:
            t_next = min(t_end, max(t_cur, ctrl.next_update_time))
            if t_next > t_cur + 1e-12:
                seg_dt = t_next - t_cur
                rate = rates.get(key, 0.0)
                delivered_rate, held = _step_pk_with_c1_limit(engine.pk[key], seg_dt, rate, key_max_c1)
                if delivered_rate > 0.0:
                    engine._record_tci_delivery(key, t_cur, t_next, delivered_rate * seg_dt, ctrl.target)
                if key in engine.pump_pk:
                    engine.pump_pk[key].step(seg_dt, delivered_rate)
                engine._tci_accumulators[key] = engine._tci_accumulators.get(key, 0.0) + seg_dt
                t_cur = t_next
                if held:
                    _auto_hold_drug_ceiling(engine, key, t_next)
                    rem_after_hold = t_end - t_cur
                    if rem_after_hold > 1e-12:
                        engine.pk[key].step(rem_after_hold, 0.0)
                    break
            if t_cur < t_end - time_eps:
                engine._tci_accumulators[key] = _flush_tci_to_time(engine, key, ctrl, t_cur)
                if ctrl.next_update_time <= t_cur + time_eps:
                    rem_dt = t_end - t_cur
                    rate = rates.get(key, 0.0)
                    delivered_rate, held = _step_pk_with_c1_limit(engine.pk[key], rem_dt, rate, key_max_c1)
                    if delivered_rate > 0.0:
                        engine._record_tci_delivery(key, t_cur, t_end, delivered_rate * rem_dt, ctrl.target)
                    if key in engine.pump_pk:
                        engine.pump_pk[key].step(rem_dt, delivered_rate)
                    engine._tci_accumulators[key] = engine._tci_accumulators.get(key, 0.0) + rem_dt
                    if held:
                        _auto_hold_drug_ceiling(engine, key, t_end)
                    break
    if ecmo_active:
        ecmo.sequestration.step(
            0.5 * dt if (seq_flow > 1e-6 and dt > 0.0) else dt,
            seq_flow,
            engine.pk,
            membrane_area_m2=ecmo.state.membrane_area_m2,
            active=seq_flow > 1e-6,
        )
    sync_pk_state(engine, active_indices=active_sync, live_step=True)


def _c1_limit_step(
    model,
    seg_dt: float,
    rate: float,
    max_c1: float | None,
    *,
    commit: bool,
) -> tuple[float, bool]:
    """Compute (and optionally commit) an infusion step capped at max_c1.

    Returns (effective_rate, ceiling_hit) while preserving all already-delivered
    drug and avoiding repeated stepping of auxiliary subclass state (metabolite,
    epidural depot, histamine, phase-II exposure, or transit pools).
    """
    if rate <= 0.0 or max_c1 is None or seg_dt <= 0.0:
        if commit:
            model.step(seg_dt, rate)
        return rate, False
    if getattr(model, "_pending_hemo", None) is not None:
        model._flush_hemodynamics()
    c1_before = float(model.state.c1)
    if c1_before >= max_c1 - 1e-9:
        if commit:
            model.step(seg_dt, 0.0)
        return 0.0, True
    v1 = max(1e-6, float(model.v1))
    if c1_before + rate * seg_dt / v1 < max_c1 - 1e-9:
        if commit:
            model.step(seg_dt, rate)
            return rate, float(model.state.c1) >= max_c1 - 1e-9
        return rate, False
    # Ceiling crossing is rare (at most once before auto-hold); probe on detached copies
    # so auxiliary subclass states are stepped exactly once on the live model.
    import copy

    probe_full = copy.deepcopy(model)
    probe_full.step(seg_dt, rate)
    c1_full = float(probe_full.state.c1)
    if c1_full <= max_c1 + 1e-9:
        if commit:
            model.step(seg_dt, rate)
        return rate, c1_full >= max_c1 - 1e-9
    probe_zero = copy.deepcopy(model)
    probe_zero.step(seg_dt, 0.0)
    c1_zero = float(probe_zero.state.c1)
    if c1_zero >= max_c1 - 1e-9:
        if commit:
            model.step(seg_dt, 0.0)
        return 0.0, True
    alpha = clamp01((max_c1 - c1_zero) / max(1e-12, c1_full - c1_zero))
    eff_rate = rate * alpha
    if commit:
        model.step(seg_dt, eff_rate)
    return eff_rate, True


def _cap_rate_for_c1_limit(
    model,
    seg_dt: float,
    rate: float,
    max_c1: float | None,
) -> tuple[float, bool]:
    """Cap an infusion rate over seg_dt without mutating model state."""
    return _c1_limit_step(model, seg_dt, rate, max_c1, commit=False)


def _step_pk_with_c1_limit(
    model,
    seg_dt: float,
    rate: float,
    max_c1: float | None,
) -> tuple[float, bool]:
    """Step a PK model while enforcing max_c1 on ongoing infusion delivery."""
    return _c1_limit_step(model, seg_dt, rate, max_c1, commit=True)


def _auto_hold_drug_ceiling(engine: SimulationEngine, key: str, hold_time: float) -> None:
    """Stop an infusion or TCI that reached its validated plasma concentration ceiling."""
    from anasim.core.action_log import ACTION_INFUSION_RATE, ACTION_TCI_TARGET
    from anasim.core.clinical_actions import ActionFeedback
    from anasim.core.drug_registry import DRUGS_BY_KEY

    spec = DRUGS_BY_KEY[key]
    was_tci = key in engine.tci
    if was_tci:
        engine.tci.pop(key, None)
        engine._tci_accumulators.pop(key, None)
        if key in engine.pump_pk:
            engine._pump_needs_reset.add(key)
        engine.infusion_rates[key] = 0.0
        engine.actions.record(hold_time, ACTION_TCI_TARGET, label=key, amount=0.0)
    else:
        engine.infusion_rates[key] = 0.0
        engine.actions.record(hold_time, ACTION_INFUSION_RATE, label=key, amount=0.0)
    engine._pending_auto_feedback.append((
        hold_time,
        ActionFeedback(
            "drug_model_ceiling",
            f"{spec.generic_name} held: plasma concentration reached the simulator's validated range.",
            blocked=True,
        ),
    ))


def _step_roc_drug(
    engine: SimulationEngine, seg_dt: float, rate: float, mac_sevo: float, mac_n2o: float,
) -> None:
    roc = engine._pk_roc
    tof = engine.tof_pd
    has_sug = tof.sugammadex.state.c1 > 0.0 or tof.complex.state.c1 > 0.0
    if has_sug:
        engine._activate_pk_index(engine._sug_all_idx)
        engine._activate_pk_index(engine._cplx_all_idx)
    if not (
        rate
        or roc.has_mass()
        or tof.ce
        or tof.ce_t1
        or tof.ce_central
        or tof._rebound_drive
        or has_sug
        or tof.sugammadex.state.c2
        or tof.complex.state.c2
    ):
        return
    neo_ce = engine._pk_neostigmine.state.ce_nmj
    tof.nicardipine_ce = engine._pk_nicardipine.state.ce
    if seg_dt > 0.05 and (tof.sugammadex.state.c1 > 1e-3 or tof.complex.state.c1 > 1e-3):
        substeps = max(1, math.ceil(seg_dt / 0.05))
        h = seg_dt / substeps
        for _ in range(substeps):
            roc.step(h, rate)
            tof.step_recovery(h, roc, mac_sevo=mac_sevo, mac_n2o=mac_n2o, neostigmine_ce=neo_ce)
        return
    roc.step(seg_dt, rate)
    tof.step_recovery(seg_dt, roc, mac_sevo=mac_sevo, mac_n2o=mac_n2o, neostigmine_ce=neo_ce)


def update_pk_covariates(engine: SimulationEngine, co_curr: float, *, dt: float = 0.0) -> None:
    """Update drug-interaction, plasma-binding, hemodynamic, and thermal PK covariates.

    Propofol slows norepinephrine and midazolam disposition; midazolam slows
    propofol clearance; remifentanil slows remimazolam CNS7054 clearance;
    neostigmine slows succinylcholine hydrolysis and washout.
    Hemodynamic and physiological covariates are blood volume, cardiac output,
    renal perfusion, arterial plasma albumin, and core temperature.
    """
    propofol = engine._pk_propofol
    # Below 30% of resting output, as in arrest and CPR, flow limits drug transport.
    circulation = engine.hemo.circulation_fraction(co_curr)
    # Drug-drug PK interactions follow arterial-lagged concentrations so zero-flow arrest
    # neither resets existing interactions nor leaps discontinuously at infinitesimal flow.
    midazolam = engine._pk_midazolam
    remimazolam = engine._pk_remimazolam
    neostigmine = engine._pk_neostigmine
    succinylcholine = engine._pk_succinylcholine
    prop_c1 = propofol.state.c1
    midaz_c1 = midazolam.state.c1
    remi_c1 = engine._pk_remi.state.c1
    neo_c1 = neostigmine.state.c1
    neo_ce_nmj = neostigmine.state.ce_nmj
    sux_c1 = succinylcholine.state.c1
    if dt > 0.0:
        if prop_c1 or engine._inter_prop_cp or engine._last_inter_prop_cp:
            engine._inter_prop_cp = max(
                0.0, advance_arterial_lag(engine._inter_prop_cp, engine._last_inter_prop_cp, prop_c1, dt, circulation, 8.0),
            )
        if midaz_c1 or engine._inter_midaz_cp or engine._last_inter_midaz_cp:
            engine._inter_midaz_cp = max(
                0.0, advance_arterial_lag(engine._inter_midaz_cp, engine._last_inter_midaz_cp, midaz_c1, dt, circulation, 8.0),
            )
        if remi_c1 or engine._inter_remi_c1 or engine._last_inter_remi_c1:
            engine._inter_remi_c1 = max(
                0.0, advance_arterial_lag(engine._inter_remi_c1, engine._last_inter_remi_c1, remi_c1, dt, circulation, 8.0),
            )
        if neo_c1 or engine._inter_neo_c1 or engine._last_inter_neo_c1:
            engine._inter_neo_c1 = max(
                0.0, advance_arterial_lag(engine._inter_neo_c1, engine._last_inter_neo_c1, neo_c1, dt, circulation, 8.0),
            )
        if neo_ce_nmj or engine._inter_neo_ce_nmj or engine._last_inter_neo_ce_nmj:
            engine._inter_neo_ce_nmj = max(
                0.0,
                advance_arterial_lag(engine._inter_neo_ce_nmj, engine._last_inter_neo_ce_nmj, neo_ce_nmj, dt, circulation, 8.0),
            )
        if sux_c1 or engine._inter_sux_c1 or engine._last_inter_sux_c1:
            engine._inter_sux_c1 = max(
                0.0, advance_arterial_lag(engine._inter_sux_c1, engine._last_inter_sux_c1, sux_c1, dt, circulation, 8.0),
            )
    else:
        _commit_pk_interaction_pools(engine, circulation)
    if dt > 0.0:
        engine._last_inter_prop_cp = prop_c1
        engine._last_inter_midaz_cp = midaz_c1
        engine._last_inter_remi_c1 = remi_c1
        engine._last_inter_neo_c1 = neo_c1
        engine._last_inter_neo_ce_nmj = neo_ce_nmj
        engine._last_inter_sux_c1 = sux_c1
    if circulation > 0.0:
        prop_inter = engine._inter_prop_cp
        if prop_inter != engine._applied_inter_prop_cp:
            engine._pk_nore.update_propofol(prop_inter)
            engine._applied_inter_prop_cp = prop_inter
        if engine._midaz_all_idx in engine._active_pk_all and prop_inter != engine._applied_midaz_prop_cp:
            midazolam.update_propofol(prop_inter)
            engine._applied_midaz_prop_cp = prop_inter
        midaz_inter = engine._inter_midaz_cp
        if midaz_inter != engine._applied_inter_midaz_cp:
            propofol.update_midazolam(midaz_inter)
            engine._applied_inter_midaz_cp = midaz_inter
        remi_inter = engine._inter_remi_c1
        if engine._remim_all_idx in engine._active_pk_all and remi_inter != engine._applied_remim_remi_c1:
            remimazolam.update_remifentanil(remi_inter)
            engine._applied_remim_remi_c1 = remi_inter
        neo_c1_inter = engine._inter_neo_c1
        neo_ce_inter = engine._inter_neo_ce_nmj
        if neo_c1_inter != engine._applied_inter_neo_c1 or neo_ce_inter != engine._applied_inter_neo_ce_nmj:
            succinylcholine.update_neostigmine(neo_c1_inter, neo_ce_inter)
            engine._applied_inter_neo_c1 = neo_c1_inter
            engine._applied_inter_neo_ce_nmj = neo_ce_inter
    tof = engine.tof_pd
    base_bv = engine.hemo.blood_volume_0
    blood_lost = engine.hemo.total_blood_out_ml - engine._pk_blood_out_ml
    if blood_lost > 0.0:
        pre_loss_ref = (
            engine._pk_last_active_bv_ml
            if engine._pk_last_active_bv_ml > 0.0
            else (engine.hemo.active_blood_volume_ml + blood_lost)
        )
        pre_loss_bv = max(500.0, pre_loss_ref)
        engine.toxicity.lipid_ml *= max(0.0, 1.0 - blood_lost / pre_loss_bv)
        lost_l = blood_lost / 1000.0
        base_bv_l = base_bv / 1000.0
        n_pk_dict = len(engine.pk)
        all_entries_loss = engine._pk_all_entries
        for idx in engine._active_pk_all:
            if idx >= n_pk_dict:
                continue
            model = all_entries_loss[idx][0]
            if (
                model.state.c1 > 0.0
                or getattr(model, "_m6g_actual", 0.0) > 0.0
                or getattr(model, "_m6g_normal", 0.0) > 0.0
                or getattr(model, "_cns7054_c1", 0.0) > 0.0
                or (model is engine._pk_adenosine and model.has_mass())
            ):
                model.remove_blood(lost_l, base_bv_l)
        tof.sugammadex.remove_blood(lost_l, base_bv_l)
        tof.complex.remove_blood(lost_l, base_bv_l)
        engine.pk_albuterol.remove_blood(lost_l, base_bv_l)
        engine.glucose.remove_endo_insulin_blood(lost_l, base_bv_l)
        engine._pk_blood_out_ml = engine.hemo.total_blood_out_ml
    engine._pk_last_active_bv_ml = engine.hemo.active_blood_volume_ml
    # Heart failure's low output slows flow-dependent clearance. Pregnancy's
    # added output mostly perfuses the uterus and kidneys, so it is the reference.
    base_co = engine.hemo.normal_base_co_l_min
    if base_bv <= 0.0 or base_co <= 0.0:
        return
    _sync_pk_circulation(engine, circulation)
    # Exclude total GA vasodilatory plasma refill from PK V1 scaling and
    # albumin-dilution unbound fraction (decoupled from hemodynamic stressed/unstressed
    # venous partition): population PK models (Eleveld, Kleijn) already absorb routine
    # GA refill, while CPB prime, crystalloid loading, hemorrhage, and baseline
    # hypoalbuminemia still scale normally.
    vr_refill_ml = max(0.0, engine.hemo._vasodil_active_refill_ml)
    eff_bv = max(1.0, engine.hemo.blood_volume - vr_refill_ml)
    v_ratio = clamp(eff_bv / base_bv, 0.1, 2.5)
    co_ratio = clamp(co_curr / base_co, 0.1, 2.0)
    renal_perf = engine.hemo.renal_perfusion
    temp_c = engine.state.temp_c

    # Unbound propofol and remimazolam (~92% HSA-bound; Inoue 2026)
    # fractions rise inversely with plasma albumin dilution (CPB PK in Hiraoka 2004,
    # extended via circulation-lagged arterial albumin).
    alb_eff = max(12.0, engine.hemo.effective_protein_albumin_g_l)
    propofol.effect_input_fraction = clamp(40.0 / alb_eff, 1.0, 2.0)
    remimazolam.effect_input_fraction = clamp(40.0 / alb_eff, 1.0, 2.8)

    last_scale = engine._pk_hemo_scale_cache
    # Changes below 0.1% leave concentrations unchanged at display precision.
    if last_scale is not None:
        lv, lc, lr, lt = last_scale
        if (
            abs(v_ratio - lv) <= max(1e-3, 1e-3 * max(abs(v_ratio), abs(lv)))
            and abs(co_ratio - lc) <= max(1e-3, 1e-3 * max(abs(co_ratio), abs(lc)))
            and abs(renal_perf - lr) <= max(1e-3, 1e-3 * max(abs(renal_perf), abs(lr)))
            and abs(temp_c - lt) <= max(1e-3, 1e-3 * max(abs(temp_c), abs(lt)))
        ):
            return

    bv_l = base_bv / 1000.0
    clamped_t = clamp(temp_c, 18.0, 38.5)
    temp_met = 2.0 ** ((clamped_t - 37.0) / 10.0) if clamped_t != 37.0 else 1.0
    temp_dist = 1.6 ** ((clamped_t - 37.0) / 10.0) if clamped_t != 37.0 else 1.0
    tof._temp_c = temp_c
    pending = (v_ratio, co_ratio, renal_perf, bv_l, temp_c, temp_met, temp_dist)
    engine._pk_hemo_gen += 1
    engine._pk_hemo_pending = pending
    hemo_gen = engine._pk_hemo_gen
    applied_gen = engine._pk_hemo_applied_gen
    all_entries = engine._pk_all_entries
    active_all = engine._active_pk_all
    active_step = engine._active_pk_step
    key_by_idx = engine._pk_key_by_all_idx
    sug_s = tof.sugammadex.state
    if sug_s.c1 or sug_s.c2 or sug_s.c3 or sug_s.ce:
        active_all.add(len(all_entries) - 2)
    cplx_s = tof.complex.state
    if cplx_s.c1 or cplx_s.c2 or cplx_s.c3 or cplx_s.ce:
        active_all.add(len(all_entries) - 1)
    rates = engine.infusion_rates
    non_step_inf = engine._pk_non_step_infusion_idxs
    for idx in tuple(active_all):
        model, is_simple = all_entries[idx]
        if is_simple:
            s = model.state
            has_state = bool(model.basal_input_rate or s.c1 or s.ce or s.c2 or s.c3)
        else:
            has_state = bool(model.basal_input_rate or model._has_active_hemo_state())
        if not has_state:
            key = key_by_idx[idx]
            if key is not None and (
                (idx in non_step_inf and rates[key] > 0.0)
                or (key in active_step and rates.get(key, 0.0) > 0.0)
            ):
                model._pending_hemo = pending
                applied_gen[idx] = hemo_gen
            else:
                active_all.discard(idx)
                if key is not None:
                    active_step.discard(key)
            continue
        model.update_hemodynamics(
            v_ratio, co_ratio, renal_perf,
            blood_volume_l=bv_l, temp_c=temp_c, temp_met=temp_met, temp_dist=temp_dist,
        )
        applied_gen[idx] = hemo_gen
    engine.pk_albuterol.update_blood_volume(v_ratio)
    engine.glucose.update_endo_insulin_volume(v_ratio, bv_l)
    engine._pk_hemo_scale_cache = (v_ratio, co_ratio, renal_perf, temp_c)


def _beta2_dose_ratio(engine: SimulationEngine) -> float:
    cfg = engine.hemo.config
    labetalol_ce = engine.state.labetalol_ce
    esmolol_ce = engine.state.esmolol_ce
    dr = 1.35 if engine.patient.chronic_beta_blocker else 1.0
    if labetalol_ce > 0.0:
        dr += labetalol_ce / cfg.labetalol_kb_beta
    if esmolol_ce > 0.0:
        dr += cfg.esmolol_beta2_selectivity * esmolol_ce / cfg.esmolol_kb
    return dr


def update_airway_complications(engine: SimulationEngine, dt: float) -> None:
    """Update airway obstruction/bronchospasm/laryngospasm state."""
    state = engine.state
    airway_tuning = engine.airway_tuning
    if is_infraglottic_airway(engine):
        engine.laryngospasm_severity = 0.0
        upper_obstruction = clamp01(engine.airway_obstruction_manual)
    else:
        # Airway instrumentation or light extubation can provoke laryngospasm; an aborted
        # awake attempt stops at oropharyngeal gagging before the glottis.
        active_airway_specs = []
        if (
            engine.disturbance_active
            and engine.disturbances.spec is not None
            and engine.disturbances.stimulates_airway(state.time - engine.disturbance_start_time)
        ):
            active_airway_specs.append(engine.disturbances.spec)
        if (
            engine.intubation_start_time is not None
            and engine._intubation_can_spasm
            and state.loc >= 0.08
            and engine.intubation_stimulus.spec is not None
            and engine.intubation_stimulus.stimulates_airway(state.time - engine.intubation_start_time)
        ):
            active_airway_specs.append(engine.intubation_stimulus.spec)
        for dist, started, can_spasm in engine._airway_stimuli.values():
            if (
                can_spasm
                and state.loc >= 0.08
                and dist.spec is not None
                and dist.stimulates_airway(state.time - started)
            ):
                active_airway_specs.append(dist.spec)
        extub_stim = state.time < engine._extubation_stimulus_until
        stim_active = engine.auto_laryngospasm_enabled and (bool(active_airway_specs) or extub_stim)

        sux_central = succinylcholine_central_ce(engine)
        phase2_tof = _effective_phase2_fade(engine)
        depolarizing_strength = (
            (
                succinylcholine_twitch_fraction(
                    sux_central,
                    central=True,
                    roc_ce=engine.tof_pd.ce_central,
                    roc_ec50=engine.resp.c50_nmba,
                )
                if sux_central > 0.0
                else 1.0
            )
            * (phase2_tof ** 0.35 if phase2_tof < 1.0 else 1.0)
        )
        muscle_factor = central_muscle_strength(engine)
        sux_laryng = (
            succinylcholine_laryngeal_spasm_factor(
                sux_central, roc_ce=engine.tof_pd.ce_central, roc_ec50=engine.resp.c50_nmba,
            )
            if sux_central > 0.0
            else 1.0
        )
        laryng_cap = clamp01(min(muscle_factor, sux_laryng))

        splint_pressure = 0.0
        if state.airway_mode in (AirwayType.MASK, AirwayType.SGA):
            vent = engine.vent
            if ventilator_active(engine):
                splint_pressure = vent.settings.peep
                if vent.settings.mode != "CPAP":
                    splint_pressure = max(splint_pressure, vent.monitors.paw_mean_recent)
            elif engine.bag_mask_active:
                splint_pressure = max(engine._apl_pressure, vent.monitors.paw_mean_recent)
            elif vent.manual_breath_active:
                splint_pressure = max(engine._apl_pressure, vent.monitors.paw_mean_recent, vent.paw)
            else:
                splint_pressure = engine._apl_pressure
            seal_eff = effective_mask_seal(engine) if state.airway_mode == AirwayType.MASK else 1.0
            splint_pressure *= seal_eff * clamp01(engine.circuit.bellows_fraction / 0.05)

        drive_gate = (
            0.0
            if state.cardiac_arrest
            else clamp01((engine.cerebral.respiratory_drive - 0.05) / 0.15)
            * clamp01(engine.cerebral.brainstem_viability)
            * clamp01(engine.hemo.circulation_fraction() / 0.25)
        )
        extub_tol: float | None = None
        laryng_target = 0.0
        if stim_active and drive_gate > 0.0:
            light_factor = 0.0
            for spec in active_airway_specs:
                tol_i = airway_reflex_tolerance(engine, spec.airway_reflex_intensity)
                light_factor = max(light_factor, spec.airway_reflex_scale * clamp01(1.0 - tol_i))
            if extub_stim:
                extub_tol = extubation_tolerance(engine)
                light_factor = max(light_factor, clamp01(1.0 - extub_tol))
            laryng_target = clamp01(light_factor * laryng_cap * drive_gate * engine.cerebral.respiratory_drive)

        # Smoothly shorten spasm persistence as laryngeal neuromuscular tone weakens,
        # and relax active spasm rapidly toward target (0 when unstimulated) whenever
        # neuromuscular blockade reduces laryng_cap below current severity.
        target = min(laryng_target, laryng_cap)
        if target > engine.laryngospasm_severity:
            tau = airway_tuning.laryngospasm_tau_on
            if tau > 0.0:
                engine.laryngospasm_severity += (target - engine.laryngospasm_severity) * -math.expm1(-dt / tau)
        elif target < engine.laryngospasm_severity:
            loc_gate = clamp01((loss_of_response(engine, dex_sedation=False) - 0.15) / 0.15)
            splint_gate = clamp01((11.5 - splint_pressure) / 3.0)
            if drive_gate > 0.0 and loc_gate > 0.0 and splint_gate > 0.0:
                if extub_tol is None:
                    extub_tol = extubation_tolerance(engine)
                # Active laryngospasm maintenance is broken by deepening anesthesia at the fast
                # clinical-response site (e.g. 0.5-0.8 mg/kg IV propofol rescue; pediatric series
                # in Afshan 2002, case report in Nawfal and Baraka 2002) while preserving Stage II sensitivity.
                rescue_tol = engine.response.tolerance(
                    airway_reflex_hypnotic_ce(engine),
                    state.opioid_ce,
                    mac_sevo=state.mac_sevo,
                    mac_n2o=state.mac_n2o,
                    ce_ketamine=0.0,
                    ce_lidocaine=state.lidocaine_ce,
                    intensity=0.32,
                )
                tol_gate = clamp01((0.72 - max(extub_tol, rescue_tol)) / 0.15)
                stage_ii_weight = drive_gate * loc_gate * splint_gate * tol_gate
            else:
                stage_ii_weight = 0.0
            sustain_weight = stage_ii_weight * clamp01((laryng_cap - 0.15) / 0.55)
            tau_off = airway_tuning.laryngospasm_tau_off + (40.0 - airway_tuning.laryngospasm_tau_off) * sustain_weight
            if engine.laryngospasm_severity > laryng_cap and laryng_cap < 0.98:
                tau_cap = 4.0 + 4.0 * clamp01((laryng_cap - 0.15) / 0.45)
                tau_eff = min(tau_cap, tau_off)
            else:
                tau_eff = tau_off
            if tau_eff > 0.0:
                engine.laryngospasm_severity += (target - engine.laryngospasm_severity) * -math.expm1(-dt / tau_eff)
        engine.laryngospasm_severity = clamp01(engine.laryngospasm_severity)

        # SGA bypasses pharyngeal soft-tissue collapse; mask CPAP, OPA, and two-handed
        # jaw thrust relieve it to varying degrees (Joffe 2010).
        if state.airway_mode == AirwayType.SGA:
            collapse = 0.0
            pathology = engine.airway_crisis.sga_pathology_obstruction()
        else:
            relief = clamp01(splint_pressure / airway_tuning.collapse_relief_pressure)
            if relief < 1.0:
                unconscious = loss_of_response(engine, ketamine=False)
                dex_resp = engine._pk_dexmedetomidine.state.ce_response
                if dex_resp > 0.0:
                    # Lodenius 2019: pharyngeal Pcrit during dexmedetomidine (0.6-1.6 ng/mL)
                    # matches light-to-moderate propofol despite preserved arousability.
                    dex_airway_sed = 0.70 * hill_function(dex_resp, 1.0, 1.4)
                    if dex_airway_sed > unconscious:
                        unconscious = dex_airway_sed
                nondepol_tone = engine.tof_pd.pharyngeal_tone_fraction(
                    engine.tof_pd.nmj_mac_sevo, engine.tof_pd.nmj_mac_n2o, sux_ce=sux_central,
                )
                depol_tone = 0.46 + 0.54 * depolarizing_strength
                tone = min(nondepol_tone, depol_tone)
                # Passive pharyngeal collapse stays below complete airtight glottic occlusion
                # (matching non-depolarizing reserve 0.40 / 0.46 ~= 0.87) so apneic O2 insufflation persists.
                sedated_collapse = min(0.87, airway_tuning.unsupported_collapse_max * unconscious / tone)
                # Calibrated awake collapse during severe neuromuscular weakness (TOF < 35%
                # or depolarizing weakness); milder residual block (TOF 0.5-0.8) raises
                # pharyngeal collapsibility without spontaneous collapse at rest (Herbstreit 2009).
                roc_tof = (
                    engine.tof_pd.compute_tof_from_ce(
                        engine.tof_pd.ce, engine.tof_pd.nmj_mac_sevo, engine.tof_pd.nmj_mac_n2o,
                    ) / 100.0
                    if engine.tof_pd.ce > 1e-9
                    else 1.0
                )
                tof_frac = roc_tof * phase2_tof
                mg_strength = magnesium_muscle_strength(engine.hemo.effective_magnesium)
                severe_weakness = clamp01((0.35 - min(tof_frac, depolarizing_strength, mg_strength)) / 0.35)
                awake_nmba_collapse = 0.65 * severe_weakness
                if state.airway_mode == AirwayType.MASK:
                    adjunct_mult = engine.airway_crisis.mask_collapse_multiplier()
                elif state.airway_mode == AirwayType.NONE and engine.airway_crisis.oral_airway:
                    adjunct_mult = 0.40
                else:
                    adjunct_mult = 1.0
                pos_mult = (
                    airway_tuning.lateral_collapse_multiplier
                    if engine.hemo.position in ("left_lateral", "right_lateral")
                    else (0.60 if engine.hemo.position in ("prone", "sitting") else 1.0)
                )
                collapse = (
                    max(sedated_collapse * adjunct_mult, awake_nmba_collapse * adjunct_mult)
                    * pos_mult
                    * (1.0 - relief)
                )
            else:
                collapse = 0.0
            if state.airway_mode == AirwayType.MASK:
                pathology = engine.airway_crisis.mask_pathology_obstruction()
            elif state.airway_mode == AirwayType.NONE and engine.airway_crisis.oral_airway:
                raw_path = clamp01(max(
                    engine.airway_crisis.base_pathology_obstruction,
                    engine.airway_crisis.trauma_obstruction,
                    engine.airway_crisis.anaphylaxis_edema,
                ))
                opa_relief = 0.25 * (0.25 if engine.airway_crisis.difficult_profile == "severe_cico" else 1.0)
                pathology = clamp01(raw_path * (1.0 - opa_relief))
            else:
                pathology = clamp01(max(
                    engine.airway_crisis.base_pathology_obstruction,
                    engine.airway_crisis.trauma_obstruction,
                    engine.airway_crisis.anaphylaxis_edema,
                ))
        upper_obstruction = clamp01(
            max(
                engine.airway_obstruction_manual,
                engine.laryngospasm_severity,
                collapse,
                pathology,
                engine.opioid_toxicity.glottic_obstruction,
            )
        )

    # Awake / Stage II emergence ETT bucking and coughing (Lee 2011; Minogue 2004; Lee 2009a):
    # only activates during lightening/emergence after anesthesia while tracheally intubated,
    # blunted by remifentanil, IV lidocaine, deeper anesthesia, or neuromuscular blockade.
    is_tracheal_ett = state.airway_mode == AirwayType.ETT and not is_esophageal_intubation(engine)
    if not is_tracheal_ett:
        engine._ett_bucking = 0.0
        engine._ett_was_anesthetized = False
    else:
        if state.loc >= 0.70:
            engine._ett_was_anesthetized = True
        buck_target = 0.0
        if engine._ett_was_anesthetized and not state.cardiac_arrest and not engine.resp.state.apnea:
            buck_drive = (
                clamp01(engine.cerebral.brainstem_viability)
                * clamp01(engine.hemo.circulation_fraction() / 0.25)
                * clamp01((engine.resp.state.neural_rr - 1.0) / 4.0)
                * clamp01((central_muscle_strength(engine) - 0.40) / 0.35)
            )
            if buck_drive > 0.0:
                ett_tol = extubation_tolerance(engine)
                # Require genuine Stage II lightening/emergence depth rather than steady
                # Stage III opioid-free maintenance (e.g. propofol 100-125 mcg/kg/min at
                # BIS ~45-55 and LoR > 0.60, where ett_tol dips below 0.55 without opioids).
                emergence_gate = max(
                    clamp01((state.bis - 62.0) / 10.0),
                    clamp01((0.50 - state.loc) / 0.25),
                )
                if ett_tol < 0.55 and emergence_gate > 0.0:
                    lido_cough_keep = (
                        1.0 - 0.65 * hill_function(state.lidocaine_ce, 1.8, 2.0)
                        if state.lidocaine_ce > 0.0
                        else 1.0
                    )
                    # Güler 2005: 0.5 mcg/kg dexmedetomidine 5 min before end of surgery
                    # cuts emergence coughing from 63% to 30% (0% severe) without delaying extubation.
                    dex_cough_keep = (
                        1.0 - 0.55 * hill_function(state.dexmedetomidine_ce, 0.35, 1.5)
                        if state.dexmedetomidine_ce > 0.0
                        else 1.0
                    )
                    buck_target = clamp01(
                        ((0.55 - ett_tol) / 0.35) * emergence_gate * buck_drive * lido_cough_keep * dex_cough_keep
                    )
        if buck_target != engine._ett_bucking and dt > 0.0:
            buck_tau = 12.0 if buck_target > engine._ett_bucking else 8.0
            engine._ett_bucking = clamp01(
                engine._ett_bucking + (buck_target - engine._ett_bucking) * -math.expm1(-dt / buck_tau)
            )
            if buck_target == 0.0 and engine._ett_bucking < 1e-4:
                engine._ett_bucking = 0.0

    # Unopposed neostigmine M3 bronchospasm when antimuscarinic coverage is inadequate
    # (Pratt 1988; Hazizaj and Hatija 2006), amplified in COPD / reactive airways.
    neo_m3_bronch = 0.0
    if state.neostigmine_ce > 0.0:
        unopposed_m3 = 1.0 - clamp01(engine.hemo._vagal_block)
        if unopposed_m3 > 0.0:
            neo_m3_bronch = (
                (0.14 + 0.36 * engine.patient.copd_severity)
                * hill_function(state.neostigmine_ce, 35.0, 1.5)
                * unopposed_m3
            )
    # Adenosine triggers acute mast-cell bronchospasm in COPD / reactive airways
    # (Cushley 1983), sparing normal lungs (Burki 2005). When extracorporeal venous
    # drainage diverts blood away from the pulmonary artery, scale by the pulmonary
    # flow share (intact-circulation AV pauses still reflect first-pass lung delivery).
    adeno_pulm_share = 1.0
    if engine.hemo._ecmo_venous_drain_l_min > 0.0:
        adeno_pulm_q = max(0.0, engine.hemo.state.pulmonary_flow)
        adeno_pulm_share = clamp01(
            adeno_pulm_q / max(0.5, adeno_pulm_q + engine.hemo._ecmo_venous_drain_l_min)
        )
    adeno_bronch_target = (
        (0.28 + 0.52 * engine.patient.copd_severity)
        * hill_function(state.adenosine_ce * adeno_pulm_share, 0.12, 1.5)
        if engine.patient.copd_severity > 0.0 and state.adenosine_ce > 0.0 and adeno_pulm_share > 0.0
        else 0.0
    )
    if adeno_bronch_target != engine._adenosine_bronch and dt > 0.0:
        adeno_tau = 12.0 if adeno_bronch_target > engine._adenosine_bronch else 210.0
        engine._adenosine_bronch = clamp01(
            engine._adenosine_bronch + (adeno_bronch_target - engine._adenosine_bronch) * -math.expm1(-dt / adeno_tau)
        )
        if adeno_bronch_target == 0.0 and engine._adenosine_bronch < 1e-4:
            engine._adenosine_bronch = 0.0
    bronch = (
        1.0
        - (1.0 - engine.bronchospasm_manual)
        * (1.0 - engine.anaphylaxis.severity)
        * (1.0 - neo_m3_bronch)
        * (1.0 - engine._adenosine_bronch)
    )
    if bronch > 0.0:
        # Epinephrine and inhaled albuterol relieve bronchospasm via beta-2 receptors
        # (antagonized by beta-2 blockade; Dhand 1996); alveolar sevoflurane (Goff 2000),
        # ketamine, and severe-bronchospasm IV MgSO4 (Silverman 2002) add bronchodilation.
        beta2_dr = _beta2_dose_ratio(engine)
        hypo_epi = engine.glucose.state.hypoglycemic_epi_ng_ml * engine.hemo.circulation_fraction()
        epi_total = state.epi_ce + hypo_epi + engine.neuraxial.absorbed_epi_ng_ml
        epi_dil = (
            airway_tuning.epi_bronchodilation_max
            * hill_function(epi_total, airway_tuning.epi_bronchodilation_c50 * beta2_dr, 1.0)
            if epi_total > 0.0
            else 0.0
        )
        albuterol_dil = (
            0.62 * hill_function(state.albuterol_ce, 2.2 * beta2_dr, 1.4)
            if state.albuterol_ce > 0.0
            else 0.0
        )
        sevo_alv_mac = engine.pk_sevo.state.p_alv * 100.0 / max(0.2, engine.pk_sevo.mac_age)
        sevo_dil = 0.56 * hill_function(sevo_alv_mac, 0.85, 1.4) if sevo_alv_mac > 0.0 else 0.0
        ket_dil = 0.32 * hill_function(state.ketamine_ce, 1.0, 1.5) if state.ketamine_ce > 0.0 else 0.0
        eff_mg = engine.hemo.effective_magnesium
        mg_dil = (
            0.28 * clamp01((bronch - 0.45) / 0.35) * hill_function(eff_mg - 1.1, 0.65, 1.8)
            if bronch > 0.45 and eff_mg > 1.1
            else 0.0
        )
        beta2_bronch_cap = max(airway_tuning.epi_bronchodilation_max, 0.62)
        if epi_dil > 0.0 and albuterol_dil > 0.0:
            beta2_dil = epi_dil + albuterol_dil - (epi_dil * albuterol_dil) / beta2_bronch_cap
        else:
            beta2_dil = epi_dil + albuterol_dil
        bronchodilation = (
            1.0
            - (1.0 - beta2_dil)
            * (1.0 - sevo_dil)
            * (1.0 - ket_dil)
            * (1.0 - mg_dil)
        )
        bronch = clamp01(bronch * (1.0 - bronchodilation))

    # Pelosi 1999 Table 4: moderate PEEP reopens compressed small airways in obesity,
    # relieving ~55% of Pelosi 1998's ZEEP obesity resistance excess above BMI 32.
    # ETT and SGA bypass nasal/pharyngeal resistance; SGA also avoids narrow-tube and
    # tracheal reflex bronchomotor resistance (Berry 1999 Table 2; Guttmann 1993).
    obesity_r_relief = (
        0.55 * 0.23 * max(0.0, engine.patient.bmi - 32.0) * engine.aeration.small_airway_open
    )
    engine._sync_airway_dead_space()
    if state.airway_mode == AirwayType.ETT:
        device_lin_offset = -0.95
        glottic_exp_r = 0.0
    elif state.airway_mode == AirwayType.SGA:
        device_lin_offset = -4.5
        glottic_exp_r = 4.0
    else:
        device_lin_offset = 0.0
        glottic_exp_r = 0.0
    base_r = max(1.0, engine._base_airway_resistance - obesity_r_relief + device_lin_offset) + (
        airway_tuning.fona_resistance_add if state.airway_mode == AirwayType.FONA else 0.0
    )
    k2_i, k2_e = engine.patient.device_rohrer_k2(state.airway_mode.value)
    r_olv, k2_i, k2_e = engine.one_lung.rohrer_overrides(k2_i, k2_e)
    base_r += r_olv
    engine.resp_mech.tube_k2_insp = k2_i
    engine.resp_mech.tube_k2_exp = k2_e
    engine.resp_mech.glottic_exp_resistance = glottic_exp_r
    # Resistance diverges as the airway closes. The finite denominator keeps
    # the exact mechanics solver conditioned at complete occlusion.
    r_upper = (
        airway_tuning.upper_resistance_gain * upper_obstruction / max(1e-6, 1.0 - upper_obstruction)
        if upper_obstruction > 0.0
        else 0.0
    )
    if is_infraglottic_airway(engine) or state.airway_mode == AirwayType.SGA:
        r_collapse = 0.0
    else:
        fixed_obstruction = clamp01(
            max(
                engine.airway_obstruction_manual,
                engine.laryngospasm_severity,
                pathology,
                engine.opioid_toxicity.glottic_obstruction,
            )
        )
        if upper_obstruction > fixed_obstruction:
            r_fixed = (
                airway_tuning.upper_resistance_gain * fixed_obstruction / max(1e-6, 1.0 - fixed_obstruction)
                if fixed_obstruction > 0.0
                else 0.0
            )
            r_collapse = max(0.0, r_upper - r_fixed)
        else:
            r_collapse = 0.0
    r_bronch = (
        airway_tuning.bronch_resistance_gain * bronch * (
            1.0 + max(0.15 * (bronch ** 4), 0.85 * (engine.anaphylaxis.severity ** 1.5) * bronch * bronch)
        )
        if bronch > 0.0
        else 0.0
    )
    r_buck = 12.0 * engine._ett_bucking if engine._ett_bucking > 1e-4 else 0.0
    r_pneumo = engine.pneumoperitoneum.airway_resistance_add_for_peep(
        engine.resp_mech.peep, bmi=engine.patient.bmi,
    )
    r_trend = engine.hemo.trend_resistance_add_for_peep(
        engine.resp_mech.peep, bmi=engine.patient.bmi,
    )
    engine.resp_mech.reference_resistance = base_r + r_pneumo + r_trend
    engine.resp_mech.resistance = base_r + r_pneumo + r_trend + r_upper + r_bronch + r_buck
    engine.resp_mech.collapse_resistance = r_collapse
    engine.resp_mech.bronchospasm = bronch
    engine.resp_mech.bronch_resistance = r_bronch

    patency = clamp(1.0 - upper_obstruction, 0.0, 1.0)
    vent_eff = clamp(
        1.0
        - airway_tuning.vent_efficiency_bronch_weight * bronch
        - airway_tuning.vent_efficiency_upper_weight * upper_obstruction,
        airway_tuning.vent_efficiency_min,
        1.0,
    )
    # Dependent small-airway closure (reversible with PEEP/recruitment; Verscheure 2016)
    # and late pregnancy (reduced FRC / closing capacity; Bhavani-Shankar 1992) add mild
    # physiological Phase III slope without mimicking severe obstructive shark-finning.
    closure_capno = 0.18 * (1.0 - engine.aeration.small_airway_open)
    preg_late = clamp01((engine.patient.gestational_age_weeks - 13.0) / 24.0)
    capno_obs = clamp01(
        airway_tuning.capno_obstruction_upper_weight * upper_obstruction
        + airway_tuning.capno_obstruction_bronch_weight * engine.resp_mech.expiratory_obstruction
        + closure_capno
        + 0.15 * preg_late
    )
    vq_mis = clamp01(
        airway_tuning.vq_mismatch_bronch_weight * bronch
        + airway_tuning.vq_mismatch_upper_weight * upper_obstruction
    )
    cur_aw = engine.airway_status
    if (
        cur_aw.patency != patency
        or cur_aw.ventilation_efficiency != vent_eff
        or cur_aw.capno_obstruction != capno_obs
        or cur_aw.vq_mismatch != vq_mis
    ):
        engine.airway_status = AirwayStatus(
            patency=patency,
            ventilation_efficiency=vent_eff,
            capno_obstruction=capno_obs,
            vq_mismatch=vq_mis,
        )

    state.airway_obstruction = upper_obstruction
    state.bronchospasm = bronch
    state.laryngospasm = engine.laryngospasm_severity


def _drain_pending(
    pending: float,
    new_val: float,
    flush: float,
    new_keep: float,
    eps: float,
    *,
    non_negative: bool = True,
) -> tuple[float, float]:
    """Exponentially flush a pending cardioplegia pool plus newly deferred input."""
    delta = pending * flush + new_val * (1.0 - new_keep)
    rem = pending * (1.0 - flush) + new_val * new_keep
    if non_negative and rem < 0.0:
        rem = 0.0
    if abs(rem) < eps:
        delta += rem
        rem = 0.0
    return delta, rem


def _flush_pending_cpg(
    engine: SimulationEngine,
    dt: float,
    cpg_circ: float,
    new_k: float = 0.0,
    new_mg: float = 0.0,
    new_lido: float = 0.0,
    new_heat_j: float = 0.0,
) -> None:
    """Drain deferred cardioplegia K+, Mg2+, lidocaine, and heat into circulation."""
    if cpg_circ > 0.0 and dt > 0.0:
        hemo = engine.hemo
        k_dt = dt * cpg_circ / 10.0
        flush = -math.expm1(-k_dt)
        new_keep = (flush / k_dt) if k_dt > 1e-12 else (1.0 - 0.5 * k_dt)
        if engine._pending_cpg_k_meq > 0.0 or new_k > 0.0:
            dk, engine._pending_cpg_k_meq = _drain_pending(
                engine._pending_cpg_k_meq, new_k, flush, new_keep, 1e-6,
            )
            if dk > 0.0:
                hemo.fluids.add_kcl(dk)
        if engine._pending_cpg_mg_mmol > 0.0 or new_mg > 0.0:
            dmg, engine._pending_cpg_mg_mmol = _drain_pending(
                engine._pending_cpg_mg_mmol, new_mg, flush, new_keep, 1e-6,
            )
            if dmg > 0.0:
                hemo.fluids.give_magnesium_sulfate(dmg, circulation=cpg_circ, bolus_push_s=0.0)
        if engine._pending_cpg_lido_mg > 0.0 or new_lido > 0.0:
            dl, engine._pending_cpg_lido_mg = _drain_pending(
                engine._pending_cpg_lido_mg, new_lido, flush, new_keep, 1e-6,
            )
            if dl > 0.0:
                _apply_late_lidocaine_c1_increment(engine, dl, dt, cpg_circ)
        if engine._pending_cpg_heat_j != 0.0 or new_heat_j != 0.0:
            dh, engine._pending_cpg_heat_j = _drain_pending(
                engine._pending_cpg_heat_j, new_heat_j, flush, new_keep, 1.0, non_negative=False,
            )
            if dh != 0.0:
                engine.thermal._pending_ec_heat_j += dh
    elif new_k > 0.0 or new_mg > 0.0 or new_lido > 0.0 or new_heat_j != 0.0:
        engine._pending_cpg_k_meq += new_k
        engine._pending_cpg_mg_mmol += new_mg
        engine._pending_cpg_lido_mg += new_lido
        engine._pending_cpg_heat_j += new_heat_j


def step_hemodynamics_from_engine(
    engine: SimulationEngine,
    dt: float,
    *,
    pit: float,
    dist_hr: float,
    dist_sv: float,
    dist_svr: float,
    pace_discomfort: float,
    mac_sevo: float,
    mac_n2o: float,
    hypo_epi_cv: float,
    total_peep: float,
    ecmo_art_flow: float,
    ecmo_ven_drain: float | None,
    hemo_paco2: float,
    hemo_pao2: float,
    hemo_sao2: float,
    hemo_ph: float,
    hemo_ph_37: float,
    vc_threshold_c: float,
    nal_dr: float,
    hemo_remi_cp: float,
    hemo_slow_opioid: float,
    shivering: float,
    osmotic_diuresis_ml_min: float = 0.0,
    brainstem_viability: float | None = None,
    pit_series: list[float] | None = None,
    on_substep: _CoronarySubstepHook | None = None,
    from_pk: bool = False,
) -> HemoState:
    """Invoke ``engine.hemo.step`` with the full drug, crisis, extracorporeal, and reflex inputs."""
    hemo = engine.hemo
    ecmo = engine.extracorporeal
    ecmo_art = ecmo.is_arterial_support
    neuraxial = engine.neuraxial
    cpb_open_drainage, cpb_reservoir_ml = cpb_open_drainage_state(
        engine, ecmo_art_flow, ecmo_ven_drain,
    )
    hemo.post_shock_asystole = engine.arrhythmias.post_shock_asystole
    amiodarone_state = engine._pk_amiodarone.state
    ketamine_state = engine._pk_ketamine.state
    dex_state = engine._pk_dexmedetomidine.state
    if engine.pneumoperitoneum.iap_mmhg > 1e-6:
        pneumo_mcfp_add, pneumo_rvr_factor = engine.pneumoperitoneum.venous_return_effects(
            hemo._last_mcfp, hemo._last_rap,
        )
    else:
        pneumo_mcfp_add = 0.0
        pneumo_rvr_factor = 1.0
    if from_pk:
        pk = engine.pk
        raw_get = dict.__getitem__
        prop_cp, nore_ce = engine._pk_propofol.state.c1, engine._pk_nore.state.ce
        epi_ce, phenyl_ce, vaso_ce = raw_get(pk, "epi").state.ce, raw_get(pk, "phenyl").state.ce, raw_get(pk, "vaso").state.ce
        dobu_ce, mil_ce, esmolol_ce = raw_get(pk, "dobu").state.ce, raw_get(pk, "milri").state.ce, raw_get(pk, "esmolol").state.ce
        ntg_ce, nicardipine_ce = raw_get(pk, "nitroglycerin").state.ce, raw_get(pk, "nicardipine").state.ce
        clevidipine_ce = engine._pk_clevidipine.state.ce
        adeno_ce = engine._pk_adenosine.state.ce
        labetalol_ce, glyco_ce, atropine_ce = raw_get(pk, "labetalol").state.ce, raw_get(pk, "glyco").state.ce, engine._pk_atropine.state.ce
        ephedrine_ce, neostigmine_ce = raw_get(pk, "ephedrine").state.ce, engine._pk_neostigmine.state.ce
        amiodarone_ce, midazolam_ce = amiodarone_state.ce, engine._pk_midazolam.state.ce
        remimazolam_ce = engine._pk_remimazolam.state.ce
        etomidate_ce, mb_ce = engine._pk_etomidate.state.ce, raw_get(pk, "methylene_blue").state.ce
    else:
        state = engine.state
        prop_cp, nore_ce = state.propofol_cp, state.nore_ce
        epi_ce, phenyl_ce, vaso_ce = state.epi_ce, state.phenyl_ce, state.vaso_ce
        dobu_ce, mil_ce, esmolol_ce = state.dobu_ce, state.mil_ce, state.esmolol_ce
        ntg_ce, nicardipine_ce = state.nitroglycerin_ce, state.nicardipine_ce
        clevidipine_ce = state.clevidipine_ce
        adeno_ce = state.adenosine_ce
        labetalol_ce, glyco_ce, atropine_ce = state.labetalol_ce, state.glyco_ce, state.atropine_ce
        ephedrine_ce, neostigmine_ce = state.ephedrine_ce, state.neostigmine_ce
        amiodarone_ce, midazolam_ce = state.amiodarone_ce, state.midazolam_ce
        remimazolam_ce = state.remimazolam_ce
        etomidate_ce, mb_ce = state.etomidate_ce, state.methylene_blue_ce
    furo_pk = engine._pk_furosemide
    furo_veno_ce = furo_pk.state.ce_cv
    furo_er = furo_pk.urinary_excretion_rate_mcg_min
    return hemo.step(
        dt,
        prop_cp * engine._pk_propofol.effect_input_fraction,
        hemo_remi_cp,
        nore_ce,
        pit=pit,
        paco2=hemo_paco2,
        pao2=hemo_pao2,
        dist_hr=dist_hr,
        dist_sv=dist_sv,
        dist_svr=dist_svr,
        crisis_hr=(
            engine.malignant_hyperthermia.heart_rate_increase
            + engine.toxicity.heart_rate_increase
            + engine.opioid_toxicity.heart_rate_increase
            + 18.0 * pace_discomfort
        ),
        crisis_svr=(
            engine.toxicity.svr_increase
            + engine.opioid_toxicity.svr_increase
            + 2.5 * pace_discomfort
        ),
        mac_sevo=mac_sevo,
        ce_epi=epi_ce + hypo_epi_cv + neuraxial.absorbed_epi_ng_ml,
        ce_phenyl=phenyl_ce,
        ce_vaso=vaso_ce,
        ce_dobu=dobu_ce,
        ce_mil=mil_ce,
        ce_ntg=ntg_ce,
        ce_nicardipine=nicardipine_ce,
        ce_clevidipine=clevidipine_ce,
        ce_furosemide_veno=furo_veno_ce,
        furosemide_er_mcg_min=furo_er,
        ce_adenosine=adeno_ce,
        ce_esmolol=esmolol_ce,
        ce_labetalol=labetalol_ce,
        ce_glyco=glyco_ce,
        ce_atropine=atropine_ce + 0.088 * engine._pk_atropine.state.ce_hr,
        ce_ephedrine=ephedrine_ce,
        ce_neostigmine=neostigmine_ce,
        ce_amiodarone=amiodarone_ce,
        ce_amiodarone_vasc=amiodarone_state.ce_cv,
        ce_amiodarone_hr=amiodarone_state.ce_hr,
        sodium_block=engine.toxicity.conduction_block,
        toxic_contractility_loss=engine.toxicity.contractility_loss,
        cns_depression=engine.toxicity.neural_depression,
        ce_ketamine=ketamine_state.ce_cv,
        ce_ketamine_hr=ketamine_state.ce_hr,
        ce_dex_cv=dex_state.ce_cv,
        ce_dex_vasc=dex_state.ce_vasc,
        ce_dex_hr=dex_state.ce_hr,
        temp_c=engine.state.temp_c,
        myocardial_temp_c=effective_myocardial_temp_c(engine),
        peep_cmH2O=total_peep,
        sao2=hemo_sao2,
        remifentanil_cp=hemo_remi_cp,
        ce_slow_opioid=hemo_slow_opioid,
        morphine_histamine=engine._pk_morphine.histamine_level,
        ce_albuterol_sys=engine.pk_albuterol.systemic_ce,
        ph=hemo_ph,
        ph_37=hemo_ph_37,
        ce_midazolam=effective_midazolam_ce(engine, midazolam_ce),
        ce_remimazolam=effective_remimazolam_ce(engine, remimazolam_ce, include_tolerance=False),
        ce_etomidate=etomidate_ce,
        mac_n2o=mac_n2o,
        shivering=shivering,
        ecmo_arterial_flow_l_min=ecmo_art_flow,
        ecmo_venous_drain_l_min=ecmo_ven_drain,
        lv_vent_l_min=ecmo.state.lv_vent_l_min if ecmo_art else 0.0,
        aortic_cross_clamp=ecmo.state.aortic_cross_clamp if ecmo_art else False,
        cardioplegia_arrest=ecmo.state.cardioplegia_arrest if ecmo_art else False,
        cpb_open_drainage=cpb_open_drainage,
        cpb_reservoir_ml=cpb_reservoir_ml,
        protamine_svr_factor=engine.coagulation.state.protamine_svr_factor,
        protamine_venous_pool_frac=engine.coagulation.state.protamine_venous_pool_frac,
        protamine_pvr_factor=engine.coagulation.state.protamine_pvr_factor,
        embolic_pvr_factor=engine.embolism.pvr_factor,
        olv_pvr_factor=engine.one_lung.pvr_factor,
        tamponade_p_peri_mmhg=engine.tamponade.pericardial_pressure_mmhg,
        tamponade_diastolic_keep=engine.tamponade.diastolic_filling_keep,
        tamponade_symp_tone=engine.tamponade.sympathetic_tone,
        pneumo_svr_factor=engine.pneumoperitoneum.svr_factor,
        pneumo_pvr_factor=engine.pneumoperitoneum.pvr_factor,
        pneumo_rvr_factor=pneumo_rvr_factor,
        pneumo_mcfp_add=pneumo_mcfp_add,
        pneumo_icp_add=engine.pneumoperitoneum.intracavitary_pressure_add_mmhg,
        pneumo_renal_factor=engine.pneumoperitoneum.renal_perfusion_factor,
        pneumo_vagal_hr_delta=engine.pneumoperitoneum.vagal_hr_delta_bpm,
        extra_vasoplegia_svr_factor=ecmo.vasoplegia_svr_factor,
        methylene_blue_svr_factor=(
            methylene_blue_vasoplegia_svr_factor(
                mb_ce,
                vasoplegia_severity=clamp01(
                    max(engine.sepsis.severity, engine.anaphylaxis.severity, ecmo.state.post_cpb_vasoplegia),
                ),
            )
            if mb_ce > 0.0
            else 1.0
        ),
        ntg_sgc_keep=methylene_blue_ntg_sgc_keep(mb_ce) if mb_ce > 0.0 else 1.0,
        neuraxial_svr_factor=neuraxial.svr_factor,
        neuraxial_venous_pool_frac=neuraxial.venous_pool_fraction,
        neuraxial_symp_vasc_block=neuraxial.symp_vasc_block,
        neuraxial_cardioaccel_block=neuraxial.cardioaccelerator_block,
        neuraxial_vasomotor_frac=neuraxial.effective_vasomotor_fraction,
        osmotic_diuresis_ml_min=osmotic_diuresis_ml_min,
        vasoconstriction_threshold_c=vc_threshold_c,
        toxic_lung_water_ml_min=engine.toxicity.vaso_lung_water_ml_min,
        pit_series=pit_series,
        brainstem_viability=(
            engine.cerebral.brainstem_viability
            if brainstem_viability is None
            else brainstem_viability
        ),
        naloxone_dr=nal_dr,
        on_substep=on_substep,
    )


def step_physiology(
    engine: SimulationEngine,
    dt: float,
    disturbances: DisturbanceEffects,
    *,
    collect_samples: bool = True,
    record_flow_deltas: bool = True,
    cpb_flow_override: float | None = None,
    drainage_limit_applied: bool = False,
    pre_hemo_state: HemoState | None = None,
    deferred_maint_ml: float = 0.0,
) -> PhysiologyStepState:
    """Advance physiology models and return a projected runtime snapshot."""
    state = engine.state
    connected = circuit_connected(engine)
    vent_active = connected and engine.vent.is_on and engine.circuit.gas_supply.vent_drive_available
    bag_mask_active = engine.bag_mask_active and connected and not vent_active
    vent = engine.vent
    spirometry = vent.monitors
    hemo = engine.hemo
    ecmo = engine.extracorporeal
    mean_cpb_pump = 0.0
    if cpb_flow_override is not None:
        mean_cpb_pump = cpb_flow_override
    elif ecmo.is_active and (ecmo.is_cpb or not drainage_limit_applied):
        prep_pump, _ = _prepare_extracorporeal_step(engine, dt)
        if prep_pump is not None:
            mean_cpb_pump = prep_pump
            ecmo.sequestration.step(
                dt,
                mean_cpb_pump,
                engine.pk,
                membrane_area_m2=ecmo.state.membrane_area_m2,
                active=mean_cpb_pump > 1e-6,
            )
            sync_pk_state(engine)
    cpb_flow_override = mean_cpb_pump if ecmo.is_cpb else None
    if ecmo.is_arterial_support:
        ecmo_art_flow_pre = mean_cpb_pump if ecmo.is_cpb else ecmo.state.blood_flow_l_min
        if abs(ecmo_art_flow_pre - hemo._ecmo_arterial_flow_l_min) > 1e-9:
            hemo._ecmo_arterial_flow_l_min = ecmo_art_flow_pre
            hemo.invalidate_state_cache()
            pre_hemo_state = None
    hemo_pre = pre_hemo_state if pre_hemo_state is not None else hemo.state
    co_now = hemo_pre.co
    pre_pulm_flow = hemo_pre.pulmonary_flow if ecmo.is_active else None
    dual_coupled = (
        dt > 0.1
        and (vent_active or bag_mask_active)
        and vent.mandatory_period_s is not None
        and (engine.resp.state.neural_rr > 0.0 or engine.resp_mech.effort.rr > 0.0)
    )
    esophageal = is_esophageal_intubation(engine)
    hemo_pits: list[float] | None = None
    pre_apl_pressure = engine._apl_pressure
    if dual_coupled or dt > 0.5:
        n_sub = max(2, math.ceil(dt / 0.1)) if dual_coupled else math.ceil(dt / 0.5)
        sub_dt = dt / n_sub
        step_gas_cache = engine._step_gas
        pre_bellows = step_gas_cache.bellows_fraction if step_gas_cache is not None else None
        pre_res = step_gas_cache.reservoir_volume_l if step_gas_cache is not None else None
        post_bellows = engine.circuit.bellows_fraction
        post_res = engine.circuit.reservoir_volume
        start_lung_vol = engine.resp.frc
        end_lung_vol = step_gas_cache.lung_volume_l if step_gas_cache is not None else engine.aeration.frc
        all_samples = []
        all_flow_deltas = []
        paw_area = effort_area = muscle_area = 0.0
        sub_pits: list[float] = []
        alpha_paw_sub = 1.0 - math.exp(-sub_dt / MEAN_PAW_TAU_S)
        alpha_eff_sub = -math.expm1(-sub_dt / MEAN_EFFORT_TAU_S)
        effort_max = engine.hemo.config.effort_pressure_max
        for sub_idx in range(n_sub):
            if step_gas_cache is not None:
                frac_mid = (sub_idx + 0.5) / n_sub
                frac_end = (sub_idx + 1) / n_sub
                if pre_bellows is not None:
                    step_gas_cache.bellows_fraction = pre_bellows + (post_bellows - pre_bellows) * frac_mid
                if pre_res is not None:
                    step_gas_cache.reservoir_volume_l = pre_res + (post_res - pre_res) * frac_mid
                step_gas_cache.lung_volume_l = start_lung_vol + (end_lung_vol - start_lung_vol) * frac_end
            engine._step_gas = step_gas_cache
            step_mechanics(
                engine, sub_dt, connected, vent_active, bag_mask_active,
                collect_samples=collect_samples,
                record_flow_deltas=record_flow_deltas,
                apl_ref_pressure=pre_apl_pressure,
            )
            if collect_samples:
                all_samples.extend(vent.samples)
            else:
                all_flow_deltas.extend(vent.flow_deltas)
            paw_area += vent.alveolar_pressure_area
            effort_area += vent.capped_muscle_pressure_area
            muscle_area += vent.muscle_pressure_area
            sub_mean_paw = 0.0 if esophageal else (vent.alveolar_pressure_area / sub_dt)
            engine.current_mean_paw = (1.0 - alpha_paw_sub) * engine.current_mean_paw + alpha_paw_sub * sub_mean_paw
            sub_effort = min(vent.capped_muscle_pressure_area / sub_dt, effort_max)
            engine.current_mean_effort += alpha_eff_sub * (sub_effort - engine.current_mean_effort)
            _, sub_hemo_pit = compute_pit_estimates(engine, sub_dt)
            sub_pits.append(sub_hemo_pit)
            resp_state = step_respiration(
                engine, sub_dt, co_now,
                extracorporeal_flow_l_min=cpb_flow_override,
                nociceptive_drive=nociceptive_respiratory_drive(
                    engine, sub_dt, time_offset=sub_idx * sub_dt,
                ),
                sync_fluids=(sub_idx == 0),
                pulmonary_flow_override=pre_pulm_flow,
            )
        engine._step_gas = None
        if collect_samples:
            vent.samples = all_samples
        else:
            vent.flow_deltas = all_flow_deltas
        vent.alveolar_pressure_area = paw_area
        vent.capped_muscle_pressure_area = effort_area
        vent.muscle_pressure_area = muscle_area
        if not dual_coupled:
            hemo_pits = sub_pits
        elif dt > 0.5:
            n_bins = math.ceil(dt / 0.5)
            hemo_pits = [
                sum(sub_pits[(i * n_sub) // n_bins : ((i + 1) * n_sub) // n_bins])
                / max(1, ((i + 1) * n_sub) // n_bins - (i * n_sub) // n_bins)
                for i in range(n_bins)
            ]
        pit_estimate, hemo_pit = compute_pit_estimates(engine, dt)
    else:
        step_mechanics(
            engine, dt, connected, vent_active, bag_mask_active,
            collect_samples=collect_samples,
            record_flow_deltas=record_flow_deltas,
            apl_ref_pressure=pre_apl_pressure,
        )
        alpha_paw = 1.0 - math.exp(-dt / MEAN_PAW_TAU_S)
        mean_paw = 0.0 if esophageal else (vent.alveolar_pressure_area / dt)
        engine.current_mean_paw = (1 - alpha_paw) * engine.current_mean_paw + alpha_paw * mean_paw
        alpha_effort = -math.expm1(-dt / MEAN_EFFORT_TAU_S)
        step_effort = min(vent.capped_muscle_pressure_area / dt, engine.hemo.config.effort_pressure_max)
        engine.current_mean_effort += alpha_effort * (step_effort - engine.current_mean_effort)
        pit_estimate, hemo_pit = compute_pit_estimates(engine, dt)

    applied_peep = engine.resp_mech.peep if (connected and not esophageal) else 0.0
    intrinsic_peep = (
        0.0
        if esophageal
        else (
            spirometry.auto_peep
            if connected
            else (
                max(0.0, engine.resp_mech.elastic_pressure)
                if not vent.inspiring and engine.resp_mech.effort.pmus() == (0.0, 0.0)
                else 0.0
            )
        )
    )
    total_peep_effect = applied_peep + intrinsic_peep
    # Systemic volatile cardiovascular and metabolic effects follow arterial MAC
    # (critical on CPB/VA ECMO with oxygenator delivery and in high pulmonary shunt).
    mac_sevo = engine.pk_sevo.state.p_art * 100.0 / engine.pk_sevo.mac_age
    mac_n2o = engine.pk_n2o.state.p_art * 100.0 / engine.pk_n2o.mac_age
    if not (dual_coupled or dt > 0.5):
        resp_state = step_respiration(
            engine, dt, co_now,
            extracorporeal_flow_l_min=cpb_flow_override,
            pulmonary_flow_override=pre_pulm_flow,
        )
    if deferred_maint_ml > 0.0:
        hemo.add_volume(deferred_maint_ml, hematocrit=0.0, label="crystalloid")
        engine.thermal.add_fluid_heat_j(
            deferred_maint_ml,
            37.0 if state.fluid_warmer else 21.0,
            state.temp_c,
        )
    beta2_dr = _beta2_dose_ratio(engine)
    dist_spec = engine.disturbances.spec if engine.disturbance_active else None
    base_surg_stim = (
        1.0
        if dist_spec is not None and not dist_spec.finite
        else (0.5 if dist_spec is not None else 0.0)
    )
    if base_surg_stim > 0.0:
        # Neuraxial block (Lattermann 2002) and high-dose opioids (>2.5 ng/mL remi-equiv; Schricker 2001)
        # blunt surgical EGP, while routine GA preserves surgical stress resistance (Schricker 2004).
        is_somatic_surg = dist_spec is not None and dist_spec.airway_stimulus_s <= 0.0 and not dist_spec.cranial_reflex
        nx_stress_keep = (
            0.15 + 0.85 * (1.0 - engine.neuraxial.surgical_analgesia(engine.patient.surgical_site))
            if is_somatic_surg
            else 1.0
        )
        op_ce_safe = _nonneg_drug_value(state.opioid_ce)
        op_stress_keep = (
            1.0 - 0.55 * hill_function(op_ce_safe - 2.5, 4.0, 1.5)
            if op_ce_safe > 2.5
            else 1.0
        )
        surg_stim = base_surg_stim * nx_stress_keep * op_stress_keep
    else:
        surg_stim = 0.0
    hem_shock = max(
        clamp01((hemo._volume_deficit_fraction - 0.12) / 0.28),
        clamp01((60.0 - hemo_pre.perfusion_map) / 28.0) * (1.0 - 0.35 * clamp01(engine.thermal.depth_index)),
    )
    hypox_sao2 = (
        min(resp_state.sao2, ecmo.state.upper_body_sao2)
        if ecmo.is_arterial_support
        else (min(resp_state.sao2, engine.resp.upper_arterial_gases[0]) if engine.resp.has_regional_arterial_pools else resp_state.sao2)
    )
    hypox_shock = clamp01((82.0 - hypox_sao2) / 32.0)
    shock_stress = clamp01(max(hem_shock, hypox_shock))
    brainstem_viability = engine.cerebral.brainstem_viability
    glucose_circ = hemo.circulation_fraction(co_now)
    ecmo_active = ecmo.is_active
    ecmo_cpb = ecmo.is_cpb
    ecmo_art = ecmo.is_arterial_support
    neuraxial = engine.neuraxial
    can_make_urine = not (hemo.config.vol_clearance is not None and hemo.config.vol_clearance <= 0.0)
    min_bv_urine = max(
        BLOOD_VOLUME_MIN + max(0.0, hemo.extracorporeal_volume_ml),
        hemo.active_red_cell_volume_ml / MAX_HEMATOCRIT,
    )
    glu_urine_gate = 0.0 if not can_make_urine else clamp01((hemo.blood_volume - min_bv_urine) / 50.0)
    glucose_state = engine.glucose.step(
        dt,
        fluids=hemo.fluids,
        exo_insulin_cp=engine._pk_insulin.state.c1,
        exo_epinephrine_ng_ml=state.epi_ce + neuraxial.absorbed_epi_ng_ml,
        albuterol_ng_ml=engine.pk_albuterol.systemic_ce,
        beta2_dose_ratio=beta2_dr,
        mac_sevo=mac_sevo,
        anesthetic_depth=clamp01(engine.thermal.depth_index),
        surgical_stimulation=surg_stim,
        sepsis_severity=hemo.sepsis_severity,
        cpb_active=ecmo_cpb,
        cpb_flow_fraction=clamp01(mean_cpb_pump / 0.5) if ecmo_cpb else 0.0,
        temp_c=state.temp_c,
        co_ratio=clamp(co_now / max(0.1, hemo.base_co_l_min), 0.1, 2.0),
        renal_perfusion=hemo.renal_perfusion,
        oxygen_supply=engine.resp.oxygen_supply_fraction,
        circulation=glucose_circ,
        shock_stress=shock_stress,
        brainstem_viability=brainstem_viability,
        urine_output_gate=glu_urine_gate,
    )
    hypo_epi = glucose_state.hypoglycemic_epi_ng_ml * glucose_circ
    hypo_epi_cv = hypo_epi * (1.0 - 0.65 * clamp01(engine.thermal.depth_index))
    step_lactate(engine, dt)

    if ecmo_cpb:
        blood_visc_ratio = blood_viscosity_ratio(engine)
        cpb_isolated = is_cpb_isolated(engine, mean_cpb_pump)
        cpg_ctrl = ecmo.cardioplegia
        if cpg_ctrl.active_infusion and cpg_ctrl.remaining_ml > 1e-6:
            cpg_rec = cpg_ctrl.recipe(cpg_ctrl.protocol, cpg_ctrl.phase)
            cpg_blood_frac = 1.0 - cpg_rec.crystalloid_fraction
        else:
            cpg_blood_frac = 0.0
        blood_supply_avail, cpg_max_delivered = ecmo.cardioplegia_delivery_limits(
            cpg_blood_frac,
            mean_pump_flow_l_min=mean_cpb_pump,
            isolated=cpb_isolated,
            dt_s=dt,
        )
        coronary_perf = clamp01(
            (mean_cpb_pump + max(0.0, hemo_pre.intrinsic_co)) / 0.5,
        )
        cpg_o2_avail = clamp01((ecmo.state.post_oxy_so2 - 40.0) / 45.0)
        cpg_out = ecmo.step_cardioplegia(
            dt,
            core_temp_c=state.temp_c,
            coronary_flow_reserve=hemo.coronary._reserve,
            viscosity_ratio=blood_visc_ratio,
            max_delivered_ml=cpg_max_delivered,
            blood_supply_available=blood_supply_avail,
            coronary_perfusion=coronary_perf,
            oxygen_availability=cpg_o2_avail,
        )
        if (
            engine._pending_cpb_reperfusion is not None
            and not ecmo.state.aortic_cross_clamp
            and (mean_cpb_pump + max(0.0, hemo_pre.intrinsic_co)) > CPB_REPERFUSION_FLOW_L_MIN
            and ecmo.cardioplegia.protection < 0.25
        ):
            engine._trigger_pending_cpb_reperfusion()
        cpg_circ = hemo.circulation_fraction(co_now)
        return_frac = clamp01(ecmo.state.venous_clamp_open)
        patient_frac = 1.0 - return_frac
        circ_frac = patient_frac + return_frac * cpg_circ
        defer_frac = return_frac * (1.0 - cpg_circ)
        if cpg_out.delivered_total_ml > 0.0:
            blood_drawn_ml = max(0.0, cpg_out.delivered_total_ml - cpg_out.net_crystalloid_ml)
            patient_drawn_ml = blood_drawn_ml * patient_frac
            if patient_drawn_ml > 0.0 and engine._pending_cpb_reservoir_fluids:
                sync_all_circulation(engine, cpg_circ)
                engine._mix_pending_cpb_reservoir_fluids(patient_drawn_ml)
            added_cpg = 0.0
            deferred_cpg = 0.0
            if cpg_out.net_crystalloid_ml > 0.0:
                cpg_label = f"cardioplegia_{ecmo.cardioplegia.protocol}"
                mix_cryst = cpg_out.net_crystalloid_ml * circ_frac
                deferred_cpg = cpg_out.net_crystalloid_ml * defer_frac
                if mix_cryst > 0.0:
                    before_bv = hemo.blood_volume
                    before_pv = hemo.fluids.plasma_l * 1000.0
                    hemo.add_volume(
                        mix_cryst,
                        hematocrit=0.0,
                        retention_fraction=1.0,
                        label=cpg_label,
                        suppress_tde=True,
                    )
                    added_cpg = max(0.0, hemo.blood_volume - before_bv)
                    if added_cpg > 0.0:
                        cpg_ph = ecmo.state.upper_body_ph_37
                        engine.coagulation.record_hemodilution(
                            before_pv,
                            hemo.fluids.plasma_l * 1000.0,
                            before_bv,
                            hemo.blood_volume,
                            temp_c=state.temp_c,
                            ph=cpg_ph,
                            ionized_calcium_mmol_l=hemo.fluids.arterial_ionized_calcium(cpg_ph),
                            circulation=cpg_circ,
                        )
                        coag_st = engine.coagulation.state
                        state.fibrinogen_g_l = float(coag_st.fibrinogen_g_l)
                        state.platelets_10e9_l = float(coag_st.platelets_10e9_l)
                        state.inr = float(coag_st.inr)
                        state.act_s = float(coag_st.act_s)
                if deferred_cpg > 0.0:
                    res_before_def = ecmo.state.reservoir_volume_ml + return_frac * (blood_drawn_ml + added_cpg) - blood_drawn_ml
                    headroom = max(0.0, ecmo.config.cpb_reservoir_max_ml - res_before_def)
                    if return_frac > 1e-9:
                        deferred_cpg = min(deferred_cpg, headroom / return_frac)
                    if deferred_cpg > 1e-9:
                        pending_list = engine._pending_cpb_reservoir_fluids
                        if pending_list and pending_list[-1][1:] == (cpg_label, 0.0, None, "reservoir_added"):
                            prev_vol, k_lbl, k_hct, k_temp, k_src = pending_list[-1]
                            pending_list[-1] = (prev_vol + deferred_cpg, k_lbl, k_hct, k_temp, k_src)
                        else:
                            pending_list.append(
                                (deferred_cpg, cpg_label, 0.0, None, "reservoir_added"),
                            )
            delta_res_ml = return_frac * (blood_drawn_ml + added_cpg + deferred_cpg) - blood_drawn_ml
            ecmo.state.reservoir_volume_ml = clamp(
                ecmo.state.reservoir_volume_ml + delta_res_ml,
                0.0,
                ecmo.config.cpb_reservoir_max_ml,
            )
            ecmo.state.reservoir_low_alarm = ecmo.state.reservoir_volume_ml < ecmo.config.cpb_reservoir_low_ml
            hemo.extracorporeal_volume_ml = max(
                0.0, ecmo.total_circuit_mixing_volume_ml - engine._pending_cpb_reservoir_volume_ml(),
            )
        new_pend_k = 0.0
        if cpg_out.net_k_meq > 0.0:
            if circ_frac > 0.0:
                hemo.fluids.add_kcl(cpg_out.net_k_meq * circ_frac)
            new_pend_k = cpg_out.net_k_meq * defer_frac
        new_pend_mg = 0.0
        if cpg_out.net_mg_mmol > 0.0:
            if circ_frac > 0.0:
                hemo.fluids.give_magnesium_sulfate(
                    cpg_out.net_mg_mmol * circ_frac,
                    circulation=cpg_circ,
                    bolus_push_s=0.0,
                )
            new_pend_mg = cpg_out.net_mg_mmol * defer_frac
        new_pend_lido = 0.0
        if cpg_out.net_lidocaine_mg > 0.0:
            if circ_frac > 0.0:
                _apply_late_lidocaine_c1_increment(
                    engine, cpg_out.net_lidocaine_mg * circ_frac, dt, cpg_circ,
                )
            new_pend_lido = cpg_out.net_lidocaine_mg * defer_frac
        new_pend_heat_j = 0.0
        if cpg_out.delivered_total_ml > 0.0:
            if patient_frac > 0.0:
                engine.thermal.add_fluid_heat_j(
                    cpg_out.delivered_total_ml * patient_frac,
                    cpg_out.infusate_temp_c,
                    state.temp_c,
                    is_blood=False,
                    extracorporeal=False,
                )
            if return_frac * cpg_circ > 0.0:
                engine.thermal.add_fluid_heat_j(
                    cpg_out.delivered_total_ml * return_frac * cpg_circ,
                    cpg_out.infusate_temp_c,
                    state.temp_c,
                    is_blood=False,
                    extracorporeal=True,
                )
            if defer_frac > 0.0:
                new_pend_heat_j = (
                    cpg_out.delivered_total_ml * defer_frac * 4.186 * (cpg_out.infusate_temp_c - state.temp_c)
                )
        _flush_pending_cpg(
            engine, dt, cpg_circ,
            new_k=new_pend_k, new_mg=new_pend_mg, new_lido=new_pend_lido, new_heat_j=new_pend_heat_j,
        )
        if cpg_out.hot_shot_energy_boost > 0.0:
            hemo.coronary.energy_reserve = clamp01(hemo.coronary.energy_reserve + cpg_out.hot_shot_energy_boost)
    elif (
        engine._pending_cpg_k_meq > 0.0
        or engine._pending_cpg_mg_mmol > 0.0
        or engine._pending_cpg_lido_mg > 0.0
        or engine._pending_cpg_heat_j != 0.0
    ) and dt > 0.0:
        # Drain residual cardioplegia K+/Mg2+/lidocaine/heat smoothly into circulation after weaning off CPB.
        _flush_pending_cpg(engine, dt, hemo.circulation_fraction(co_now))

    if not ecmo_cpb and ecmo.cardioplegia.myocardial_temp_tracked:
        coronary_perf = clamp01(max(0.0, hemo_pre.co) / 0.5)
        ecmo.cardioplegia.step_myocardial_temperature(
            dt, core_temp_c=state.temp_c, coronary_perfusion=coronary_perf,
        )
        ecmo.state.myocardial_temp_c = ecmo.cardioplegia.myocardial_temp_c

    # Without flow, arterial pressure equals venous pressure, so coronary flow stops.
    # For dt > 0, coronary balance advances inside hemo.step() on each hemodynamic substep
    # so asymmetric ischemia/reperfusion kinetics stay dt-invariant across respiratory swings.
    if dt <= 0.0:
        step_coronary_from_state(engine, dt, hemo_pre, resp_state.sao2)
    if ecmo_cpb or ecmo.state.post_cpb_vasoplegia > 0.0:
        ecmo.step_vasoplegia(
            dt,
            circulation=hemo.circulation_fraction(hemo_pre.co),
        )
    ecmo_art_flow = (
        mean_cpb_pump
        if ecmo_cpb
        else (ecmo.state.blood_flow_l_min if ecmo_art else 0.0)
    )
    ecmo_ven_drain = (
        ecmo.state.venous_drainage_l_min
        if ecmo_cpb
        else (ecmo_art_flow if ecmo.is_va else None)
    )
    regional_pools = engine.resp.has_regional_arterial_pools
    if ecmo_art:
        hemo_paco2 = ecmo.state.upper_body_paco2_37
        hemo_pao2 = ecmo.state.upper_body_pao2
        hemo_sao2 = ecmo.state.coronary_sao2
        cor_paco2_37 = ecmo.state.coronary_paco2_37
        hemo_ph_37 = ecmo.state.coronary_ph_37
    elif regional_pools:
        _, hemo_pao2, hemo_paco2, _ = engine.resp.upper_arterial_gases
        hemo_sao2, _, cor_paco2_37, hemo_ph_37 = engine.resp.coronary_arterial_gases
    else:
        hemo_paco2 = resp_state.pa_co2_37
        hemo_pao2 = resp_state.p_arterial_o2
        hemo_sao2 = resp_state.sao2
        cor_paco2_37 = resp_state.pa_co2_37
        hemo_ph_37 = resp_state.ph_37
    hemo_ph = hemo_ph_37 + (resp_state.ph - resp_state.ph_37)
    # Plasma remifentanil and propofol (scaled by unbound fraction during CPB hemodilution)
    # reach hemodynamic effect sites inside the model; slower opioids enter at their own effect sites.
    remi_thermo_eff = hill_function(state.opioid_ce, engine.resp.c50_remi, engine.resp.gamma_remi)
    dex_vc_shift = dex_vasoconstriction_shift_c(engine._pk_dexmedetomidine.state.ce_response)
    vc_threshold_c = engine.thermal.vasoconstriction_threshold(
        remi_thermo_eff,
        neuraxial.vasoconst_threshold_shift_c,
        sepsis_severity=engine.sepsis.severity,
        dex_vc_shift_c=dex_vc_shift,
    )
    nal_dr = naloxone_dose_ratio(engine)
    inv_dr = 1.0 / nal_dr if nal_dr > 1.0 else 1.0
    hemo_remi_cp = state.remi_cp * inv_dr
    hemo_slow_opioid = opioid_equivalent(
        0.0,
        state.fentanyl_ce * inv_dr,
        state.morphine_ce * inv_dr,
        state.hydromorphone_ce * inv_dr,
    )
    if ecmo_art or regional_pools:
        pace_be = standard_base_excess(hemo_ph_37, plasma_bicarbonate(hemo_ph_37, cor_paco2_37))
    else:
        pace_be = resp_state.base_excess
    pace_status = evaluate_and_apply_pacemaker(engine, dt, base_excess=pace_be)
    pre_adeno_av = hemo.adenosine_av_block
    coronary_hook: _CoronarySubstepHook | None
    if dt > 0.0:
        hook = engine._coronary_substep_hook
        hook.sao2 = resp_state.sao2
        coronary_hook = hook
    else:
        coronary_hook = None
    tamp = engine.tamponade
    if tamp.is_present or tamp._pending_aspiration_ml > 1e-6:
        tamp_ppv = connected and not esophageal and (
            assisted_positive_pressure(engine)
            or (vent_active and applied_peep > 1.0)
            or (not vent_active and engine._apl_pressure > 1.0)
        )
        tamp_spont = not resp_state.apnea and (
            engine.resp_mech.effort.amplitude > 0.5 or engine.current_mean_effort > 0.25
        )
        tamp_mcfp_ratio = hemo._calc_stressed_volume() / max(1.0, hemo.cv * hemo.mcfp_0)
        tamp_art_support = clamp01(ecmo_art_flow / max(0.5, 0.75 * hemo.base_co_l_min)) if ecmo_art_flow > 0.0 else 0.0
        tamp.step(
            dt,
            pit_inst=pit_estimate,
            pit_smooth=hemo_pit,
            pit_0=hemo.config.pit_0,
            ppv_active=tamp_ppv,
            spont_effort_active=tamp_spont,
            mcfp_ratio=tamp_mcfp_ratio,
            inotropic_support=hemo._non_phenyl_sv_factor,
            paco2_mmhg=hemo_paco2,
            circulation=hemo.circulation_fraction(co_now),
            arterial_support_frac=tamp_art_support,
            aortic_cross_clamp=bool(ecmo.is_cpb and ecmo.state.aortic_cross_clamp),
        )
        completed_drain_ml = tamp.consume_completed_drainage()
        if completed_drain_ml >= 1.0:
            from anasim.core.action_log import ACTION_PERICARDIOCENTESIS

            engine.actions.record(
                state.time + dt,
                ACTION_PERICARDIOCENTESIS,
                label="drainage_completed",
                amount=completed_drain_ml,
            )
    hemo_state = step_hemodynamics_from_engine(
        engine,
        dt,
        pit=hemo_pit,
        dist_hr=disturbances.hr,
        dist_sv=disturbances.sv,
        dist_svr=disturbances.svr,
        pace_discomfort=pace_status.discomfort_stress,
        mac_sevo=mac_sevo,
        mac_n2o=mac_n2o,
        hypo_epi_cv=hypo_epi_cv,
        total_peep=total_peep_effect,
        ecmo_art_flow=ecmo_art_flow,
        ecmo_ven_drain=ecmo_ven_drain,
        hemo_paco2=hemo_paco2,
        hemo_pao2=hemo_pao2,
        hemo_sao2=hemo_sao2,
        hemo_ph=hemo_ph,
        hemo_ph_37=hemo_ph_37,
        vc_threshold_c=vc_threshold_c,
        nal_dr=nal_dr,
        hemo_remi_cp=hemo_remi_cp,
        hemo_slow_opioid=hemo_slow_opioid,
        shivering=state.shivering,
        osmotic_diuresis_ml_min=glucose_state.osmotic_diuresis_ml_min,
        brainstem_viability=brainstem_viability,
        pit_series=hemo_pits,
        on_substep=coronary_hook,
    )
    if tamp.is_present:
        ref_sbp, _ = reference_arterial_pressures(engine, hemo_state)
        pulsatile_ejection = (
            hemo_state.sv > 1.0
            and hemo_state.intrinsic_co > 0.2
            and hemo_state.rhythm_type not in PULSELESS_RHYTHMS
            and not hemo_state.compressions
        )
        tamp.update_hemodynamic_feedback(
            cvp_mmhg=hemo_state.venous_pressure,
            rap_tm_mmhg=hemo._last_rap_tm,
            co_loss_frac=clamp01(1.0 - hemo_state.co / max(0.1, hemo.base_co_l_min)),
            sbp_mmhg=ref_sbp,
            baseline_lap_mmhg=hemo.resting_lap_mmhg,
            pulsatile_ejection=pulsatile_ejection,
            native_flow_share=clamp01(hemo_state.intrinsic_co / max(1e-6, hemo_state.co)),
        )
    fluid_circulation = hemo.circulation_fraction(hemo_state.co)
    if ecmo_art:
        renal_ph_37 = ecmo.state.lower_body_ph_37
        renal_paco2_37 = ecmo.state.lower_body_paco2_37
    elif regional_pools:
        _, _, renal_paco2_37, renal_ph_37 = engine.resp.lower_arterial_gases
    else:
        renal_ph_37 = resp_state.ph_37
        renal_paco2_37 = resp_state.pa_co2_37
    alb_sys = engine.pk_albuterol.systemic_ce
    albuterol_k_equiv = 0.85 * hill_function(alb_sys, 15.0 * beta2_dr, 2.2) if alb_sys > 0.0 else 0.0
    osmotic_plasma_ml = hemo.fluids.step(
        dt, ph=resp_state.ph_37, paco2=resp_state.pa_co2_37, resting_paco2=engine.resp.paco2_setpoint,
        renal_function=engine.patient.renal_function,
        renal_clearance_factor=engine.patient.renal_clearance_factor,
        renal_perfusion=hemo.renal_perfusion,
        hepatic_function=engine.patient.hepatic_function, oxygen_supply=engine.resp.oxygen_supply_fraction,
        epinephrine=(state.epi_ce + hypo_epi + neuraxial.absorbed_epi_ng_ml) / beta2_dr,
        albuterol_k_equiv=albuterol_k_equiv,
        succinylcholine_ce=state.succinylcholine_ce,
        mh_severity=engine.malignant_hyperthermia.severity * engine.malignant_hyperthermia.anoxic_reserve,
        circulation=fluid_circulation,
        lactate_acid_meq_l=engine.lactate.total_organic_lactate_meq_l,
        temp_c=state.temp_c,
        insulin_k_uptake=glucose_state.insulin_k_uptake,
        renal_ph=renal_ph_37,
        renal_paco2=renal_paco2_37,
        enforce_urine_gate=True,
    )
    pre_ca_sv = hemo._ca_sv_factor
    pre_ca_tpr = hemo._ca_tpr_factor
    pre_hk_blk = hemo.hyperkalemia_block
    pre_mg_blk = hemo.magnesium_block
    pre_mg_svr = hemo._mg_svr_factor
    pre_mg_sv = hemo._mg_sv_factor
    pre_eff_k = hemo.effective_potassium
    pre_bv = hemo.blood_volume
    pre_acid = hemo.acidosis_factor
    pre_acid_vd = hemo._acidosis_vasodilation
    pre_alk_vd = hemo._alkalosis_vasodilation
    pre_pace_be = pace_be
    if osmotic_plasma_ml != 0.0:
        hemo.apply_osmotic_plasma_shift(osmotic_plasma_ml)
        hemo.sync_blood_viscosity(state.temp_c)
    if dt > 0.0:
        hb_post = hemo.hb_conc
        hct_post = hemo.get_hematocrit()
        bv_post = hemo.blood_volume
        pulm_post = hemo_state.pulmonary_flow if ecmo_active else None
        engine.resp.sync_fluid_balance_now(
            hb_post,
            hct_post,
            bv_post,
            circulation=fluid_circulation,
            pulmonary_flow=pulm_post,
        )
        record_resp_fluid_sync(engine, hb_post, hct_post, bv_post, fluid_circulation, pulm_post)
        resp_state = engine.resp.state
        if ecmo_art:
            resp_m = engine.resp
            if not (
                ecmo.state.cannulation.value != "central"
                and resp_m._va_regional_pools is not None
                and resp_m._regional_upper is not None
                and abs(state.temp_c - resp_m._temp_c) <= 1e-12
            ):
                resp_m._update_extracorporeal_regional_gases(
                    ecmo, ecmo._last_pass, hemo_state.pulmonary_flow, state.temp_c,
                )
            hemo_ph_37 = ecmo.state.coronary_ph_37
            cor_paco2_37 = ecmo.state.coronary_paco2_37
            pace_be = standard_base_excess(hemo_ph_37, plasma_bicarbonate(hemo_ph_37, cor_paco2_37))
        elif regional_pools:
            _, _, cor_paco2_37, hemo_ph_37 = engine.resp.coronary_arterial_gases
            pace_be = standard_base_excess(hemo_ph_37, plasma_bicarbonate(hemo_ph_37, cor_paco2_37))
        else:
            hemo_ph_37 = resp_state.ph_37
            pace_be = resp_state.base_excess
        hemo.acidosis_factor = 1.0 - 0.7 * clamp01((7.2 - hemo_ph_37) / 0.4)
        hemo._acidosis_vasodilation = 1.0 - 0.25 * clamp01((7.10 - hemo_ph_37) / 0.30)
        hemo._alkalosis_vasodilation = 1.0 - 0.25 * clamp01((hemo_ph_37 - 7.50) / 0.20)
    hemo.sync_electrolyte_effects(hemo_ph_37, invalidate_cache=False)
    coronary_ica = (
        hemo._last_elec_key[0]
        if hemo._last_elec_key is not None
        else hemo.fluids.arterial_ionized_calcium(hemo_ph_37)
    )
    hemo_changed = (
        abs(hemo._ca_sv_factor - pre_ca_sv) > 1e-4
        or abs(hemo._ca_tpr_factor - pre_ca_tpr) > 1e-4
        or abs(hemo.hyperkalemia_block - pre_hk_blk) > 1e-4
        or abs(hemo.magnesium_block - pre_mg_blk) > 1e-4
        or abs(hemo._mg_svr_factor - pre_mg_svr) > 1e-4
        or abs(hemo._mg_sv_factor - pre_mg_sv) > 1e-4
        or abs(hemo.blood_volume - pre_bv) > 1e-2
        or abs(hemo.acidosis_factor - pre_acid) > 1e-4
        or abs(hemo._acidosis_vasodilation - pre_acid_vd) > 1e-4
        or abs(hemo._alkalosis_vasodilation - pre_alk_vd) > 1e-4
    )
    pace_active = engine.pacemaker.mode != "off" or engine.pacemaker._sv_transition_active
    pace_be_delta = abs(pace_be - pre_pace_be)
    eff_k_changed = abs(hemo.effective_potassium - pre_eff_k) > 1e-6
    adeno_av_changed = abs(hemo.adenosine_av_block - pre_adeno_av) > 1e-6
    hemo_state_updated = False
    if (
        hemo_changed
        or (pace_active and (pace_be_delta > 1e-6 or eff_k_changed or adeno_av_changed))
        or pace_be_delta > 0.05
    ):
        pace_status = evaluate_and_apply_pacemaker(engine, 0.0, base_excess=pace_be)
        if hemo_changed or pace_active:
            hemo.invalidate_state_cache()
            hemo_state = hemo.state
            hemo_state_updated = True
    if (
        hemo.effective_magnesium != engine.tof_pd.effective_magnesium_mmol_l
        or state.nicardipine_ce != engine.tof_pd.nicardipine_ce
        or (not engine._nmb_idle_clean and abs(resp_state.ph - engine.tof_pd.arterial_ph) > 1e-4)
    ):
        sync_neuromuscular_state(engine)
    hypoxia, energy_failure, silent = myocardial_substrate(engine)
    cardioplegia_silent = ecmo_art and ecmo.state.cardioplegia_arrest
    cross_clamped = ecmo_art and ecmo.state.aortic_cross_clamp
    perfusing = is_systemic_perfusing(engine, hemo_state) and not cross_clamped and not cardioplegia_silent
    coronary_perf_frac = (
        0.0
        if (cross_clamped or cardioplegia_silent)
        else clamp01(hemo_state.co / max(0.3, 0.25 * hemo.normal_base_co_l_min))
    )
    last_non_lido_block = engine.toxicity.non_lidocaine_conduction_block
    arrhythmia_temp_c = effective_myocardial_temp_c(engine)
    rhythm = engine.arrhythmias.step(
        dt, hemo.rhythm_type, ischemia=hemo.coronary.ischemia, hypoxia=hypoxia,
        energy_failure=energy_failure, electrically_silent=silent or cardioplegia_silent,
        perfusing=perfusing,
        lidocaine=engine._pk_lidocaine.state.ce_cv, amiodarone=state.amiodarone_ce,
        hyperkalemia=hemo.hyperkalemia_arrhythmia,
        hypothermia=clamp01((29.5 - arrhythmia_temp_c) / 3.5),
        energy_reserve=hemo.coronary.energy_reserve,
        compressions=hemo_state.cpr_weight > 0.0,
        hr=hemo.intrinsic_rhythm_hr(),
        beta_block=hemo._beta_occupancy,
        toxic_stress=engine.toxicity.cardiac_stress,
        last_block=last_non_lido_block,
        coronary_perfusion=coronary_perf_frac,
        magnesium_mmol_l=hemo.effective_magnesium,
        potassium_mmol_l=hemo.fluids.arterial_potassium,
        ionized_calcium_mmol_l=coronary_ica,
        adenosine_av_block=hemo.adenosine_av_block,
    )
    rhythm_changed = False
    if rhythm != hemo.rhythm_type:
        was_perfusing = is_perfusing(engine, hemo_state)
        if (
            rhythm in (RhythmType.VTACH, RhythmType.VFIB, RhythmType.ASYSTOLE)
            and not engine.extracorporeal.state.cardioplegia_arrest
        ):
            if has_active_cardiac_crisis(engine):
                engine._crisis_induced_arrhythmia = True
        else:
            engine._crisis_induced_arrhythmia = False
        hemo.rhythm_type = rhythm
        engine._sync_pacemaker()
        hemo_state = hemo.state
        adeno_pause_only = (
            rhythm not in PULSELESS_RHYTHMS
            and hemo.adenosine_av_block >= hemo.config.adenosine_pause_threshold
        )
        if (
            not is_systemic_perfusing(engine, hemo_state)
            and (was_perfusing or rhythm in PULSELESS_RHYTHMS)
            and not adeno_pause_only
        ):
            engine._record_circulation_lost(float(state.time) + dt)
        rhythm_changed = True
    if (
        pace_status.async_competition
        and hemo.rhythm_type not in (RhythmType.VFIB, RhythmType.ASYSTOLE)
        and engine.pacemaker.step_competition_vf(dt, engine.arrhythmias.rng)
    ):
        hemo.rhythm_type = RhythmType.VFIB
        hemo.set_pacing_capture(captured=False)
        engine._sync_pacemaker()
        hemo_state = hemo.state
        if not is_systemic_perfusing(engine, hemo_state):
            engine._record_circulation_lost(float(state.time) + dt)
        rhythm_changed = True
    post_circ = hemo.circulation_fraction(hemo_state.co)
    if rhythm_changed or abs(post_circ - glucose_circ) > 1e-6:
        sync_all_circulation(engine, post_circ, defer_coag_volumes=True)

    if (
        ecmo_art
        and (dt <= 0.0 or hemo_state_updated or rhythm_changed or abs(post_circ - glucose_circ) > 1e-6)
    ):
        engine.resp._update_extracorporeal_regional_gases(
            ecmo, ecmo._last_pass, hemo_state.pulmonary_flow, state.temp_c,
        )

    snapshot = build_snapshot_from_models(
        engine, hemo_state, resp_state, pit_estimate=pit_estimate,
    )
    snapshot.opioid_thermo_effect = remi_thermo_eff
    snapshot.cpb_mean_flow_l_min = cpb_flow_override
    if not (ecmo_art or regional_pools):
        snapshot.arterial_ph_37 = float(hemo_ph_37)
        snapshot.arterial_ica = coronary_ica
    return snapshot


def _apply_late_lidocaine_c1_increment(
    engine: SimulationEngine, dl_mg: float, dt: float, circ: float,
) -> None:
    """Inject post-step_pk cardioplegia lidocaine into C1 and advance its effect sites over the step."""
    if dl_mg <= 0.0:
        return
    engine._activate_pk_key("lidocaine")
    lido_pk = engine._pk_lidocaine
    dc1 = dl_mg / max(1.0, lido_pk.v1)
    lido_pk.state.c1 += dc1
    if circ > 0.0 and dt > 0.0:
        eff_in = lido_pk.effect_input_fraction
        for site_name, rate_per_min in lido_pk.effect_sites:
            k_dt = (rate_per_min / 60.0) * circ * dt
            gain = (1.0 - (-math.expm1(-k_dt)) / k_dt) if k_dt > 1e-9 else (0.5 * k_dt)
            cur_val = float(getattr(lido_pk.state, site_name))
            setattr(lido_pk.state, site_name, cur_val + dc1 * eff_in * gain)
    engine.state.lidocaine_ce = float(lido_pk.state.ce)


def myocardial_substrate(
    engine: SimulationEngine, *, include_cardioplegia: bool = True,
) -> tuple[float, float, bool]:
    """Myocardial hypoxia, energy failure, and electrical silence, including local anesthetics, K+, Mg2+, and cardioplegia."""
    coronary, toxicity, hemo = engine.hemo.coronary, engine.toxicity, engine.hemo
    cardioplegia_silent = (
        include_cardioplegia
        and engine.extracorporeal.is_arterial_support
        and engine.extracorporeal.state.cardioplegia_arrest
    )
    return (
        max(hemo.myocardial_hypoxia, toxicity.cardiac_stress),
        coronary.energy_failure,
        coronary.electrically_silent
        or toxicity.electrically_silent
        or hemo.hyperkalemia_block >= SILENT_BLOCK
        or hemo.magnesium_block >= SILENT_BLOCK
        or cardioplegia_silent,
    )


def _intrinsic_pulse_pressure(engine: SimulationEngine, hemo_state) -> float:
    return engine.arterial_waveform.reference_pulse_pressure(
        hemo_state.intrinsic_map,
        hemo_state.sv,
        hemo_state.hr,
        pulse_pressure_factor=hemo_state.pulse_pressure_factor,
        static_pressure=hemo_state.venous_pressure,
    )


def _is_pulseless(
    engine: SimulationEngine,
    hemo_state,
    *,
    hr: float | None = None,
    intrinsic_co: float | None = None,
    pulse_pressure: float | None = None,
) -> bool:
    """Whether the heart's own beats fail to generate effective systemic perfusion."""
    rhythm = hemo_state.rhythm_type
    eff_hr = hemo_state.hr if hr is None else hr
    eff_co = hemo_state.intrinsic_co if intrinsic_co is None else intrinsic_co
    if rhythm in PULSELESS_RHYTHMS or eff_hr < ARREST_HR_BPM:
        return True
    imap = hemo_state.intrinsic_map
    if imap < ARREST_MAP_MMHG and hemo_state.svr < 10.0:
        return True
    pp = _intrinsic_pulse_pressure(engine, hemo_state) if pulse_pressure is None else pulse_pressure
    no_pulse = pp < ARREST_PULSE_PRESSURE_MMHG
    # Human arrest aortic pressure data (Paradis 1992): pulseless pseudo-EMD presents with
    # absent/minimal pulse pressure and low aortic pressure; simulator cutoffs treat CO <= 0.30 L/min
    # (or <= 0.50 L/min with MAP < 10 mmHg and PP < 2.5 mmHg) as pulseless.
    if no_pulse and (eff_co <= ARREST_CO_L_MIN or (imap < 10.0 and pp < 2.5 and eff_co <= 0.50)):
        return True
    if eff_co > ARREST_CO_L_MIN and rhythm != RhythmType.VTACH:
        return False
    return rhythm == RhythmType.VTACH and (
        pp <= MIN_PULSE_PRESSURE_MMHG or (no_pulse and imap < PULSELESS_VT_MAP_MMHG)
    )


def is_perfusing(engine: SimulationEngine, hemo_state=None) -> bool:
    """Whether the heart's own beats produce effective systemic perfusion."""
    state = engine.hemo.state if hemo_state is None else hemo_state
    return not _is_pulseless(engine, state)


def is_systemic_perfusing(engine: SimulationEngine, hemo_state=None) -> bool:
    """Whether native beats OR arterial mechanical support (VA ECMO / CPB) perfuse the body."""
    state = engine.hemo.state if hemo_state is None else hemo_state
    if is_arterial_mechanical_perfusing(engine, state):
        return True
    return not _is_pulseless(engine, state)


def step_lactate(engine: SimulationEngine, dt: float) -> None:
    """Advance lactate from this step's O2 balance and update extracellular buffer base."""
    if dt <= 0.0:
        return
    resp = engine.resp
    hemo = engine.hemo
    hemo_state = hemo.state
    fluids = hemo.fluids
    engine.lactate.update_fluid_volume(fluids.lactate_volume_l, fluids.consume_lactate_loss_l())
    beta2_dr = _beta2_dose_ratio(engine)
    # Microcirculatory maldistribution during severe vasoplegic hypotension
    # (perfusion MAP < 40 mmHg) generates anaerobic lactate even when global DO2 > VO2.
    perf_map = max(0.0, hemo_state.perfusion_map)
    microcirc_deficit_frac = clamp01((40.0 - perf_map) / 25.0) ** 1.5
    extra_deficit_frac = max(0.0, 0.65 * microcirc_deficit_frac - (1.0 - resp.oxygen_supply_fraction))
    vo2_l_min = resp.vco2 * engine.thermal.metabolic_factor / resp.rq / 1000.0
    effective_deficit_l = resp.oxygen_deficit_l + extra_deficit_frac * vo2_l_min * (dt / 60.0)
    effective_supply = min(resp.oxygen_supply_fraction, 1.0 - 0.65 * microcirc_deficit_frac)
    circulation = hemo.circulation_fraction(hemo_state.co)
    hypo_epi = engine.glucose.state.hypoglycemic_epi_ng_ml * circulation
    alb_sys = engine.pk_albuterol.systemic_ce
    albuterol_lactate_equiv = 0.85 * hill_function(alb_sys, 15.0 * beta2_dr, 2.2) if alb_sys > 0.0 else 0.0
    base_removed = engine.lactate.step(
        dt, effective_deficit_l, effective_supply,
        epinephrine_ng_ml=(
            (engine.state.epi_ce + hypo_epi + engine.neuraxial.absorbed_epi_ng_ml) / beta2_dr
            + albuterol_lactate_equiv
        ),
        sepsis_severity=hemo.sepsis_severity,
        infused_lactate_mmol=fluids.infused_l_lactate_mmol,
        convulsion_intensity=engine.toxicity.convulsion_intensity,
        mh_severity=engine.malignant_hyperthermia.severity * engine.malignant_hyperthermia.anoxic_reserve,
        circulation=circulation,
        temp_c=engine.state.temp_c,
        extra_rate_mmol_kg_min=engine.toxicity.vaso_lactate_mmol_kg_min,
    )
    resp.oxygen_deficit_l = 0.0
    pulm_flow = hemo_state.pulmonary_flow if engine.extracorporeal.is_active else None
    no_pulm_flow = engine.extracorporeal.is_active and hemo_state.pulmonary_flow <= 0.0
    venous_only_circ = circulation <= 0.0
    if base_removed != 0.0:
        ven_only_w = (
            1.0
            if venous_only_circ
            else (clamp01((1.0 - resp.oxygen_supply_fraction) / 0.05) if base_removed > 0.0 else 0.0)
        )
        resp.remove_buffer_base(
            base_removed,
            venous_only=ven_only_w,
            exclude_pulmonary=no_pulm_flow,
            circulation=circulation,
            pulmonary_flow=pulm_flow,
        )
    if engine.lactate.last_cleared_infused_mmol > 0.0:
        resp.add_organic_carbon(
            0.85 * engine.lactate.last_cleared_infused_mmol,
            venous_only=venous_only_circ,
            exclude_pulmonary=no_pulm_flow,
            circulation=circulation,
            pulmonary_flow=pulm_flow,
        )


def check_cardiac_arrest(engine: SimulationEngine, dt: float) -> None:
    """Flag arrest after 15 s without effective pulses (suppressed when VA ECMO/CPB maintains perfusion)."""
    state = engine.state
    hemo_state = engine.hemo.state
    if is_arterial_mechanical_perfusing(engine, hemo_state):
        if state.cardiac_arrest or engine._circulation_lost_logged:
            engine._record_circulation_restored(float(state.time) + dt)
        engine._pulseless_s = 0.0
        state.cardiac_arrest = False
        state.arrest_reason = ""
        return
    rhythm = hemo_state.rhythm_type
    # Use deterministic intrinsic reference pulse pressure rather than monitor
    # waveform landmarks so arrest detection is identical across update_monitors modes.
    # Respect direct state overrides in unit tests that mutate engine.state without stepping hemo.
    state_overridden = (
        abs(state.intrinsic_co - hemo_state.intrinsic_co) > 1e-6
        or abs(state.hr - hemo_state.hr) > 1e-6
    )
    if state_overridden and not state.chest_compressions:
        eff_hr = state.hr
        eff_co = state.intrinsic_co
        pulse_pressure: float | None = max(0.0, state.sbp - state.dbp)
    else:
        eff_hr = state.hr if state_overridden else hemo_state.hr
        eff_co = state.intrinsic_co if state_overridden else hemo_state.intrinsic_co
        pulse_pressure = None
    pulseless = _is_pulseless(
        engine,
        hemo_state,
        hr=eff_hr,
        intrinsic_co=eff_co,
        pulse_pressure=pulse_pressure,
    )
    if state.cardiac_arrest and not pulseless:
        # Small recovery hysteresis prevents arrest flag flapping right at boundary CO/PP.
        if (
            eff_hr < ARREST_HR_BPM + 5.0
            or (hemo_state.intrinsic_map < ARREST_MAP_MMHG + 5.0 and hemo_state.svr < 10.0)
        ):
            pulseless = True
        elif eff_co <= ARREST_CO_L_MIN + 0.15 or (hemo_state.intrinsic_map < 12.0 and eff_co <= 0.55):
            pp = _intrinsic_pulse_pressure(engine, hemo_state) if pulse_pressure is None else pulse_pressure
            if pp < ARREST_PULSE_PRESSURE_MMHG + 2.0:
                pulseless = True
    engine._pulseless_s = engine._pulseless_s + dt if pulseless else 0.0
    if not pulseless:
        if state.cardiac_arrest or engine._circulation_lost_logged:
            engine._record_circulation_restored(float(state.time) + dt)
        state.cardiac_arrest = False
        state.arrest_reason = ""
        return
    if engine._pulseless_s + 1e-9 < ARREST_CONFIRM_S:
        return

    if rhythm in PULSELESS_RHYTHMS:
        reason = rhythm.value
    elif rhythm == RhythmType.VTACH and eff_hr >= 100.0:
        reason = "Pulseless ventricular tachycardia"
    elif eff_hr < ARREST_HR_BPM:
        reason = f"Extreme bradycardia (HR < {ARREST_HR_BPM:g} bpm)"
    else:
        reason = "Pulseless electrical activity (negligible forward flow)"
    changed = not state.cardiac_arrest or state.arrest_reason != reason
    if not state.cardiac_arrest:
        engine._record_circulation_lost(float(state.time) + dt)
    state.cardiac_arrest = True
    state.arrest_reason = reason
    if changed:
        import logging

        logging.getLogger(__name__).warning(
            "Cardiac arrest: %s (MAP=%.1f mmHg, HR=%.1f bpm)", reason, state.map, state.hr,
        )
