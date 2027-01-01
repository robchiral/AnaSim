from __future__ import annotations

import math
from typing import TYPE_CHECKING

from anasim.core.constants import ARREST_PULSE_PRESSURE_MMHG
from anasim.core.enums import PULSELESS_RHYTHMS, RhythmType
from anasim.machine.ventilator import (
    MIN_DELIVERABLE_PRESSURE_CMH2O,
    MIN_DELIVERABLE_RR,
    MIN_DELIVERABLE_TV_ML,
    VOLUME_TARGETED,
)
from anasim.monitors.alarms import extreme_low_limit
from anasim.monitors.arterial import MIN_PULSE_PRESSURE_MMHG, ArterialPressureSample
from anasim.monitors.capno import step_capno_batch
from anasim.monitors.cardiac_cycle import CardiacCycleSample
from anasim.monitors.cvp import cvp_pressure, cvp_pressure_raw
from anasim.monitors.ecg import JUNCTIONAL_FAILURE, atrial_standstill_factor
from anasim.monitors.nibp import NIBPReading
from anasim.patient.pd.nmba import (
    TOF_FADE_EXPONENT,
    magnesium_muscle_strength,
    succinylcholine_twitch_fraction,
)
from anasim.physiology.airway_crisis import ESOPHAGEAL_RETURN_FRACTION
from anasim.physiology.disturbances import DisturbanceEffects
from anasim.physiology.malignant_hyperthermia import dantrolene_twitch_fraction
from anasim.physiology.resuscitation import (
    compression_mean_pressure,
    compression_waveform_pressure,
)

from .projection import (
    _effective_phase2_fade,
    arterial_ph_and_ica,
    arterial_static_pressure,
    arterial_transducer_offset_mmhg,
    beating_heart_cpr_map,
    build_seeded_arterial_sample,
    cached_st_analyzable_scale,
    central_muscle_strength,
    circuit_connected,
    combine_beating_heart_compression_sample,
    delivered_fraction,
    depth_monitor_inputs,
    displayed_rr,
    effective_mask_seal,
    is_arterial_mechanical_perfusing,
    is_esophageal_intubation,
    loss_of_response,
    mask_leak,
    mask_seal_factor,
    nmba_twitch_fraction,
    physical_compression_pressures,
    project_arterial,
    project_hemodynamics,
    pulse_ox_target_spo2,
    ventilator_active,
)
from .state import AirwayType, WaveformSample
from .utils import clamp, clamp01, clamp_finite

if TYPE_CHECKING:
    from .engine import SimulationEngine
    from .state import SimulationState

WAVEFORM_MAX_INTERVAL_S = 0.01
BIS_NOISE_SD = 0.2
BIS_DISPLAY_TAU_S = 2.0
CVP_AVERAGING_S = 6.0
# Thoracic impedance detects no breathing below this rate (breaths/min).
APNEA_IMPEDANCE_RR = 1.0
_ATRIAL_RHYTHMS = (RhythmType.SINUS, RhythmType.SINUS_BRADY)
_TWO_PI = 2.0 * math.pi
_INV_2PI = 1.0 / (2.0 * math.pi)
_INV_4PI = 1.0 / (4.0 * math.pi)
_INF = math.inf
_COS_DECAY_CACHE: dict[float, tuple[float, float, float, float, float]] = {}


def display_int(value: float) -> float:
    """Round to the whole-number value shown on the patient monitor."""
    if 0.0 <= value < 1e14:
        return float((int(value * 10.0 + 0.5 + 1e-12) + 5) // 10)
    if not math.isfinite(value):
        return value
    return float(math.floor(display_tenths(value) + 0.5))


def display_tenths(value: float) -> float:
    """Round to one decimal place (half away from zero), matching JS toFixed(1)."""
    if 0.0 <= value < 1e14:
        return int(value * 10.0 + 0.5 + 1e-12) / 10.0
    if not math.isfinite(value):
        return value
    scaled = value * 10.0
    rounded = math.floor(scaled + 0.5 + 1e-12) if scaled >= 0.0 else math.ceil(scaled - 0.5 - 1e-12)
    return rounded / 10.0


def waveform_substeps(dt: float) -> int:
    """Waveform samples in a step of dt; beat-synchronous monitors advance once per sample."""
    if not math.isfinite(dt) or dt <= 0.0:
        return 1
    capped_dt = min(float(dt), 600.0)
    return max(1, math.ceil(capped_dt / WAVEFORM_MAX_INTERVAL_S - 1e-12))


def is_nibp_pulsatile(engine: SimulationEngine) -> bool:
    """Return whether current hemodynamics are pulsatile enough for a valid NIBP reading."""
    state = engine.state
    hemo_state = engine.hemo.state
    pp = state.sbp - state.dbp
    return (
        hemo_state.rhythm_type not in PULSELESS_RHYTHMS
        and not hemo_state.compressions
        and hemo_state.sv > 0.0
        and hemo_state.hr > 0.0
        and hemo_state.intrinsic_co > 0.0
        and math.isfinite(pp)
        and pp >= ARREST_PULSE_PRESSURE_MMHG
        and state.map > 30.0
    )


def seed_nibp_reading(engine: SimulationEngine) -> None:
    """Seed NIBP with an initial reading when pulsatile and start cycling immediately."""
    state = engine.state
    map_val = state.map
    sbp_val = state.sbp
    dbp_val = state.dbp
    ts = state.time
    pulsatile = is_nibp_pulsatile(engine)
    state.nibp_cuff_pressure = 0.0
    if pulsatile:
        engine.nibp.latest_reading = NIBPReading(sbp_val, dbp_val, map_val, ts)
        engine.nibp.measurement_failed = False
        engine.nibp.failed_timestamp = None
        state.nibp_sys = float(sbp_val)
        state.nibp_dia = float(dbp_val)
        state.nibp_map = float(map_val)
        state.nibp_timestamp = float(ts)
        state.nibp_measurement_failed = False
    else:
        engine.nibp.latest_reading = NIBPReading(0.0, 0.0, 0.0, None)
        engine.nibp.measurement_failed = True
        engine.nibp.failed_timestamp = float(ts)
        state.nibp_sys = state.nibp_dia = state.nibp_map = 0.0
        state.nibp_timestamp = None
        state.nibp_measurement_failed = True
    engine._next_nibp_time = (
        state.time + engine.nibp.interval
        if engine.nibp.interval > 0.0
        else math.inf
    )
    engine.nibp.trigger()
    state.nibp_is_cycling = True


def update_nibp(engine: SimulationEngine, dt: float, hemo_state) -> None:
    state = engine.state
    if engine.nibp.interval > 0.0 and state.time >= engine._next_nibp_time and not engine.nibp.is_cycling:
        engine.nibp.trigger()
        engine._next_nibp_time = state.time + engine.nibp.interval

    prev_ts = state.nibp_timestamp
    was_cycling = engine.nibp.is_cycling
    cuff_p = engine.nibp.step(
        dt,
        state.time + dt,
        state.map,
        true_sys=state.sbp,
        true_dia=state.dbp,
        rhythm_type=hemo_state.rhythm_type,
        compressions=bool(hemo_state.compressions),
        paced_capture=bool(hemo_state.paced_capture),
    )

    state.nibp_is_cycling = engine.nibp.is_cycling
    state.nibp_measurement_failed = engine.nibp.measurement_failed
    state.nibp_cuff_pressure = float(cuff_p)
    # Bedside oscillometric monitors automatically schedule one prompt retry after
    # a failed measurement (without looping faster than 20 s) when auto-cycling is on.
    if was_cycling and not engine.nibp.is_cycling and engine.nibp.measurement_failed and engine.nibp.interval > 0.0:
        engine._next_nibp_time = min(engine._next_nibp_time, state.time + dt + 20.0)

    latest = engine.nibp.latest_reading
    if latest.timestamp is not None and latest.timestamp != prev_ts:
        state.nibp_sys = float(latest.systolic)
        state.nibp_dia = float(latest.diastolic)
        state.nibp_map = float(latest.map)
        state.nibp_timestamp = float(latest.timestamp)


def _capno_sampling_possible(engine: SimulationEngine, *, esophageal: bool | None = None) -> bool:
    if is_esophageal_intubation(engine) if esophageal is None else esophageal:
        return True
    state = engine.state
    return (
        state.airway_mode != AirwayType.NONE
        and (state.airway_mode != AirwayType.MASK or effective_mask_seal(engine) >= 0.05)
        and engine.airway_status.patency >= 0.05
    )


def _prepare_capno_inputs(
    engine: SimulationEngine,
    resp_state,
    dt: float,
    port_share: float | None,
) -> tuple[
    bool,
    tuple[float, float, float, float] | None,
    tuple[float, float, float, float | None] | None,
]:
    """Return (esophageal, et_gases, (end_tidal, obstruction, port_share, expected_period_s) or None if interrupted)."""
    state = engine.state
    readout = engine.etco2_readout
    esophageal = is_esophageal_intubation(engine)
    et_gases = None if esophageal else (state.et_o2, state.et_sevo, state.et_n2o, state.et_mac)
    if not _capno_sampling_possible(engine, esophageal=esophageal):
        engine.capno.reset()
        sealed_y = circuit_connected(engine)
        mask_off = state.airway_mode == AirwayType.MASK and effective_mask_seal(engine) < 0.05
        disconnected = (not sealed_y) or mask_off
        readout.interrupt(
            dt,
            disconnected=disconnected,
            idle_airway=disconnected and not (engine.vent.is_on or engine.bag_mask_active),
        )
        return esophageal, et_gases, None
    airway = engine.airway_status
    end_tidal = engine.airway_crisis.esophageal_co2_mmhg if esophageal else resp_state.etco2
    obstruction = 0.55 if esophageal else airway.capno_obstruction
    # Gas lost around a facemask never passes the sampling port, so a
    # large leak leaves dead-space gas at the port.
    eff_port_share = 1.0 if esophageal else (delivered_fraction(engine) if port_share is None else port_share)
    mandatory_period = engine.vent.mandatory_period_s
    expected_period_s: float | None = (
        mandatory_period
        if mandatory_period is not None
        else (60.0 / resp_state.rr if resp_state.rr > 0.0 else None)
    )
    return esophageal, et_gases, (end_tidal, obstruction, eff_port_share, expected_period_s)


def _commit_capno_readout(engine: SimulationEngine, esophageal: bool) -> None:
    state = engine.state
    readout = engine.etco2_readout
    state.display_etco2 = float(readout.value)
    state.etco2_signal_valid = readout.valid
    state.et_o2, state.et_sevo, state.et_n2o, state.et_mac = (
        readout.et_gases if (readout.gas_valid and not esophageal) else (0.0, 0.0, 0.0, 0.0)
    )


def _advance_capno_samples(
    engine: SimulationEngine,
    samples,
    *,
    dt: float,
    substeps: int,
    params: tuple[float, float, float, float | None],
    et_gases: tuple[float, float, float, float] | None,
    cpr_oscillating: bool,
    esophageal: bool,
    coalesce: bool,
    emit_waves: bool,
) -> list[float]:
    end_tidal, obstruction, eff_port_share, expected_period_s = params
    capno = engine.capno
    readout = engine.etco2_readout
    if len(samples) <= 1:
        if not samples:
            duration, vol_change = dt, 0.0
        else:
            duration, raw_change = samples[0][0], samples[0][1]
            vol_change = raw_change * eff_port_share
        if duration > 0.0 or emit_waves:
            value = capno.step(
                duration, vol_change, end_tidal,
                obstruction=obstruction, cpr_oscillating=cpr_oscillating,
            )
            readout.update(
                duration, capno.exhaling, value,
                inhaled_l=capno._inhaled, dead_space_l=capno.dead_space,
                breath_index=capno.breath_index, et_gases=et_gases,
                expected_period_s=expected_period_s,
                cpr_oscillating=cpr_oscillating, accept_decaying=esophageal,
                exhaled_l=capno._exhaled_alveolar,
            )
        return [capno.co2] * substeps if emit_waves else []
    return step_capno_batch(
        capno, readout, samples,
        dt=dt, substeps=substeps, port_share=eff_port_share,
        end_tidal=end_tidal, obstruction=obstruction, et_gases=et_gases,
        expected_period_s=expected_period_s,
        cpr_oscillating=cpr_oscillating, accept_decaying=esophageal,
        coalesce=coalesce, emit_waves=emit_waves,
    )


def compute_capno_value(
    engine: SimulationEngine,
    resp_state,
    dt: float,
    substeps: int = 1,
    *,
    cpr_oscillating: bool = False,
    port_share: float | None = None,
) -> list[float]:
    """Advance the capnograph with the gas that crossed the Y-piece; return CO2 at each waveform sample."""
    esophageal, et_gases, params = _prepare_capno_inputs(engine, resp_state, dt, port_share)
    if params is None:
        waves = [0.0] * substeps
    else:
        waves = _advance_capno_samples(
            engine, engine.vent.samples, dt=dt, substeps=substeps, params=params,
            et_gases=et_gases, cpr_oscillating=cpr_oscillating, esophageal=esophageal,
            coalesce=True, emit_waves=True,
        )
    _commit_capno_readout(engine, esophageal)
    return waves


def compute_capno_light(
    engine: SimulationEngine,
    resp_state,
    dt: float,
    *,
    cpr_oscillating: bool = False,
    port_share: float | None = None,
) -> float:
    """Advance live capnograph and EtCO2 readout from coarse ventilator volume intervals."""
    esophageal, et_gases, params = _prepare_capno_inputs(engine, resp_state, dt, port_share)
    if params is None:
        co2_val = 0.0
    else:
        _advance_capno_samples(
            engine, engine.vent.flow_deltas or ((dt, 0.0),), dt=dt, substeps=1, params=params,
            et_gases=et_gases, cpr_oscillating=cpr_oscillating, esophageal=esophageal,
            coalesce=False, emit_waves=False,
        )
        co2_val = float(engine.capno.co2)
    engine.state.capno_co2 = co2_val
    _commit_capno_readout(engine, esophageal)
    return co2_val


def _peripheral_perfusion(
    hemo_state, base_co: float, base_svr: float, temp_factor: float,
    *, cold_delay_factor: float | None = None,
) -> tuple[float, float]:
    """Return (pleth perfusion 0-1, SpO2 circulatory transit delay scale)."""
    co_ratio = clamp_finite(hemo_state.co / base_co, 0.0, 10.0, 0.0)
    svr_excess = clamp_finite(hemo_state.svr / base_svr - 1.0, 0.0, 1e4, 0.0)
    vaso_factor = 1.0 / (1.0 + svr_excess ** 1.4 * 1.4)
    map_val = clamp_finite(hemo_state.map, 0.0, 300.0, 0.0)
    map_factor = clamp01((map_val - 12.0) / 10.0) * (0.35 + 0.65 * clamp01((map_val - 20.0) / 40.0))
    perfusion = (1.0 if co_ratio > 1.0 else co_ratio) * vaso_factor * temp_factor * map_factor
    delay_temp = temp_factor if cold_delay_factor is None else cold_delay_factor
    co_delay = 0.15 if co_ratio < 0.15 else (1.5 if co_ratio > 1.5 else co_ratio)
    delay_scale = clamp(
        1.0 / max(0.08, co_delay * vaso_factor * delay_temp),
        0.75,
        12.0,
    )
    return perfusion, delay_scale


def _cold_delay_factor(temp_c: float) -> float:
    """Calibrated cold vasoconstriction delay on finger SpO2 transit (MacLeod 2005)."""
    cold_drop = clamp_finite(36.5 - temp_c, 0.0, 50.0, 0.0)
    return max(0.10, 1.0 / (1.0 + 0.85 * cold_drop ** 1.35))


def _has_deliverable_mandatory_backup(
    engine: SimulationEngine, *, vent_active: bool | None = None, sealed: bool | None = None,
) -> bool:
    """Whether the ventilator is delivering mandatory or PSV apnea-backup breaths above RR_min."""
    vent = engine.vent
    mode = vent.settings.mode
    if (
        not (ventilator_active(engine) if vent_active is None else vent_active)
        or not (circuit_connected(engine) if sealed is None else sealed)
        or is_esophageal_intubation(engine)
        or engine.airway_status.patency <= 0.0
        or mode == "CPAP"
        or vent.settings.rr < max(MIN_DELIVERABLE_RR, engine.alarms.thresholds["RR_min"])
    ):
        return False
    if mode == "PSV":
        return bool(vent._backup) and vent.settings.p_insp >= MIN_DELIVERABLE_PRESSURE_CMH2O
    if mode in ("PCV", "SIMV-PC"):
        return vent.settings.p_insp >= MIN_DELIVERABLE_PRESSURE_CMH2O
    return vent.settings.tv >= MIN_DELIVERABLE_TV_ML


def spo2_perfusion_and_delay_for_state(
    engine: SimulationEngine, hemo_state, pulse_pressure: float,
) -> tuple[float, float]:
    """Compute effective finger pulse-ox perfusion and circulatory transit delay scale."""
    base_co = engine.hemo.base_co_l_min
    base_svr = max(1.0, engine.hemo.base_tpr * 1000.0)
    temp_factor = clamp(1.0 - 0.14 * max(0.0, 36.0 - engine.state.temp_c), 0.12, 1.0)
    cold_delay_factor = _cold_delay_factor(engine.state.temp_c)
    perfusion, delay_scale = _peripheral_perfusion(
        hemo_state, base_co, base_svr, temp_factor, cold_delay_factor=cold_delay_factor,
    )
    co_gate = clamp01((hemo_state.intrinsic_co - 0.05) / 0.35)
    if hemo_state.compressions or co_gate <= 0.0:
        return 0.0, delay_scale
    pp_gate = clamp01((clamp_finite(pulse_pressure, 0.0, 1e4, 0.0) - MIN_PULSE_PRESSURE_MMHG) / 4.0)
    if pp_gate <= 0.0:
        return 0.0, delay_scale
    return perfusion * pp_gate * co_gate, delay_scale


def spo2_perfusion_for_state(
    engine: SimulationEngine, hemo_state, pulse_pressure: float,
) -> float:
    """Compute effective finger pulse-ox perfusion including pulse-pressure and CPR gates."""
    perf, _ = spo2_perfusion_and_delay_for_state(engine, hemo_state, pulse_pressure)
    return perf


def _project_pulse_oximetry(state, spo2_mon) -> None:
    """Copy pulse rate and perfusion index, blank without a valid oximeter signal."""
    valid = spo2_mon.signal_valid
    state.pulse_rate = float(spo2_mon.pulse_rate) if valid else 0.0
    state.perfusion_index = float(spo2_mon.perfusion_index) if valid and state.pulse_rate > 0.0 else 0.0


def _co2_apnea_monitored(engine: SimulationEngine, *, sealed: bool | None = None) -> bool:
    """Whether the capnograph is watching for breaths, which includes disconnection during ventilation."""
    if _capno_sampling_possible(engine):
        return True
    state = engine.state
    mask_off = state.airway_mode == AirwayType.MASK and effective_mask_seal(engine) < 0.05
    disconnected = not (circuit_connected(engine) if sealed is None else sealed) or mask_off
    return not disconnected or engine.vent.is_on or engine.bag_mask_active


def update_apnea_timer(engine: SimulationEngine, dt: float, *, sealed: bool | None = None) -> None:
    """Advance the time since the monitor's last detected breath, by capnography or thoracic impedance."""
    state = engine.state
    if _co2_apnea_monitored(engine, sealed=sealed):
        engine._impedance_apnea_s = 0.0
        state.apnea_s = float(engine.etco2_readout._age_s)
        return
    if engine.resp.state.effort_rr >= APNEA_IMPEDANCE_RR:
        engine._impedance_apnea_s = 0.0
    elif dt > 0.0:
        engine._impedance_apnea_s += dt
    state.apnea_s = float(engine._impedance_apnea_s)


def average_cvp(state: SimulationState, venous_mean: float, dt: float) -> None:
    """Average the CVP reading across breaths so ventilation does not swing the number."""
    if math.isfinite(state.display_cvp):
        venous_mean = state.display_cvp + (venous_mean - state.display_cvp) * -math.expm1(-dt / CVP_AVERAGING_S)
    state.display_cvp = venous_mean


def adenosine_pause_atrial_pacing(
    engine: SimulationEngine, rhythm: RhythmType,
) -> tuple[float | None, bool]:
    """Return (atrial_hr, aai_atrial_capture) during adenosine complete AV block."""
    hemo = engine.hemo
    if hemo.adenosine_av_block < hemo.config.adenosine_pause_threshold:
        return None, False
    intrinsic_atrial = hemo.atrial_rhythm_hr()
    pacemaker = engine.pacemaker
    aai_capture = (
        pacemaker.mode == "aai"
        and pacemaker.status.delivering_spikes
        and not pacemaker.status.captured
        and pacemaker.rate_bpm > 0.0
        and pacemaker.output_ma >= pacemaker.status.threshold_ma
        and rhythm in (RhythmType.SINUS, RhythmType.SINUS_BRADY)
        and pacemaker.rate_bpm >= intrinsic_atrial
    )
    return (pacemaker.rate_bpm if aai_capture else intrinsic_atrial), aai_capture


def _cardiac_step_params(
    engine: SimulationEngine,
    hemo_state,
    base_co: float,
    base_svr: float,
    temp_factor: float,
    cold_delay_factor: float,
    conduction_failure: float,
    atrial_standstill_keep: float,
):
    """Derive beat-synchronous cardiac monitor parameters from hemo_state."""
    pacemaker = engine.pacemaker
    tamp = engine.tamponade
    rhythm = hemo_state.rhythm_type
    hemo_hr = hemo_state.hr
    hemo_map = hemo_state.map
    hemo_sv = hemo_state.sv
    hemo_pp_factor = hemo_state.pulse_pressure_factor
    hemo_paced_capture = hemo_state.paced_capture
    physical_compressions = bool(hemo_state.compressions)
    comp_press = physical_compression_pressures(engine, hemo_state)
    if comp_press is not None:
        compression_sbp, compression_dbp, cvp_comp_span, art_compressions = comp_press
        compression_mean = compression_mean_pressure(compression_sbp, compression_dbp)
    else:
        compression_sbp = compression_dbp = compression_mean = cvp_comp_span = 0.0
        art_compressions = False
        engine.compression_clock.stop()
    perfusion, spo2_delay_scale = _peripheral_perfusion(
        hemo_state, base_co, base_svr, temp_factor, cold_delay_factor=cold_delay_factor,
    )
    paced_wide = hemo_paced_capture and pacemaker.status.wide_qrs
    pacing_spikes = pacemaker.spike_offsets_s() if hemo_paced_capture else ()
    check_unpaced_spike = (
        pacemaker.status.delivering_spikes
        and not pacemaker.status.captured
        and pacemaker.rate_bpm > 0.0
    )
    if not check_unpaced_spike:
        pacemaker._spike_elapsed_s = 0.0
    co_gate = clamp01((hemo_state.intrinsic_co - 0.05) / 0.35)
    perfusion_co = 0.0 if (physical_compressions or co_gate <= 0.0) else perfusion * co_gate
    arterial_static = arterial_static_pressure(hemo_state)
    if (
        tamp.is_present
        and not physical_compressions
        and hemo_sv > 0.0
        and hemo_state.intrinsic_co > 0.0
        and (tamp.arterial_stroke_scale != 1.0 or tamp.arterial_sbp_delta_mmhg != 0.0)
    ):
        hemo_map = max(arterial_static, hemo_map + 0.65 * tamp.arterial_sbp_delta_mmhg)
        hemo_sv = max(1.0, hemo_sv * tamp.arterial_stroke_scale)
    venous_mean = float(hemo_state.venous_pressure) if math.isfinite(hemo_state.venous_pressure) else 0.0
    cvp_mech_scale = co_gate if (hemo_state.sv > 0.0 and rhythm not in PULSELESS_RHYTHMS) else 0.0
    # Atrial contraction (the CVP a wave) needs sinus conduction or atrial pacing and
    # fades with hyperkalemic/hypermagnesemic atrial standstill (matching ECG P-wave loss).
    if (hemo_paced_capture and pacemaker.atrial_capture) or (
        rhythm in _ATRIAL_RHYTHMS and not paced_wide and conduction_failure < JUNCTIONAL_FAILURE
    ):
        atrial_cvp_scale = atrial_standstill_keep
        atrial_cvp = atrial_cvp_scale > 0.0
    else:
        atrial_cvp = False
        atrial_cvp_scale = 0.0
    adeno_av_block = engine.hemo.adenosine_av_block
    atrial_hr, aai_atrial_capture = adenosine_pause_atrial_pacing(engine, rhythm)
    if atrial_hr is None and paced_wide and not pacemaker.atrial_capture and rhythm in _ATRIAL_RHYTHMS:
        atrial_hr = engine.hemo.atrial_rhythm_hr()
    return (
        rhythm, hemo_hr, hemo_map, hemo_sv, hemo_pp_factor, hemo_paced_capture,
        physical_compressions, compression_sbp, compression_dbp, compression_mean,
        cvp_comp_span, art_compressions, spo2_delay_scale, paced_wide, pacing_spikes,
        check_unpaced_spike, perfusion_co, arterial_static, venous_mean,
        cvp_mech_scale, atrial_cvp, atrial_cvp_scale, adeno_av_block, atrial_hr,
        aai_atrial_capture,
    )


def _commit_cardiac_monitor_state(
    engine: SimulationEngine,
    dt: float,
    arterial_sample: ArterialPressureSample,
    art_zero: float,
    venous_mean: float,
    last_wave: tuple[float, float, float, float],
    spo2_val: float,
) -> None:
    state = engine.state
    spo2_mon = engine.spo2_mon
    state.spo2_signal_valid = spo2_mon.signal_valid
    state.ecg_voltage, state.pleth_voltage, _, _ = last_wave
    _project_pulse_oximetry(state, spo2_mon)
    state.arterial_transducer_level = engine.config.arterial_transducer_level
    project_arterial(state, arterial_sample, engine.art_line.reading, transducer_offset_mmhg=art_zero)
    average_cvp(state, venous_mean, dt)
    state.spo2 = float(spo2_val) if state.spo2_signal_valid else 0.0


def step_cardiac_monitors(
    engine: SimulationEngine,
    dt: float,
    hemo_state,
    sao2: float,
    *,
    phases_out: list[tuple[float, float]] | None = None,
    ionized_calcium: float | None = None,
) -> tuple[CardiacCycleSample, list[tuple[float, float, float, float]]]:
    """Advance beat-synchronous monitors; return the last beat sample and (ECG, pleth, ART, CVP) per waveform sample."""
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("cardiac monitor dt must be greater than zero")
    substeps = waveform_substeps(dt)
    substep_dt = dt / substeps
    waves: list[tuple[float, float, float, float]] = []
    base_co = engine.hemo.base_co_l_min
    base_svr = max(1.0, engine.hemo.base_tpr * 1000.0)
    temp_factor = clamp(1.0 - 0.14 * max(0.0, 36.0 - engine.state.temp_c), 0.12, 1.0)
    cold_delay_factor = _cold_delay_factor(engine.state.temp_c)
    st_depression = engine.hemo.coronary.st_depression_mv
    conduction_failure = engine.hemo.coronary.energy_failure
    cpr_rate = engine.hemo.cpr_rate

    cardiac_cycle = engine.cardiac_cycle
    art_waveform = engine.arterial_waveform
    art_line = engine.art_line
    ecg_mon = engine.ecg
    spo2_mon = engine.spo2_mon
    defib = engine.defibrillator
    pacemaker = engine.pacemaker
    sodium_block = engine.toxicity.conduction_block
    potassium = engine.hemo.effective_potassium
    hyperk_block = engine.hemo.hyperkalemia_block
    magnesium_block = engine.hemo.magnesium_block
    if ionized_calcium is None:
        _, ionized_calcium = arterial_ph_and_ica(engine, "coronary")
    start_time = engine.state.time
    central_line = engine.config.central_line_enabled
    atrial_standstill_keep = atrial_standstill_factor(hyperk_block, magnesium_block)
    tamp = engine.tamponade
    tamp_x_scale = tamp.cvp_x_descent_scale if tamp.is_present else 1.0
    tamp_y_scale = tamp.cvp_y_descent_scale if tamp.is_present else 1.0

    (
        rhythm, hemo_hr, hemo_map, hemo_sv, hemo_pp_factor, hemo_paced_capture,
        physical_compressions, compression_sbp, compression_dbp, compression_mean,
        cvp_comp_span, art_compressions, spo2_delay_scale, paced_wide, pacing_spikes,
        check_unpaced_spike, perfusion_co, arterial_static, venous_mean,
        cvp_mech_scale, atrial_cvp, atrial_cvp_scale, adeno_av_block, atrial_hr,
        aai_atrial_capture,
    ) = _cardiac_step_params(
        engine, hemo_state, base_co, base_svr, temp_factor, cold_delay_factor,
        conduction_failure, atrial_standstill_keep,
    )
    last_sbp = math.nan
    last_dbp = math.nan
    spo2_perfusion = 0.0
    waves_append = waves.append

    if (
        substeps >= 1
        and not defib.waiting_for_r
        and not physical_compressions
        and not check_unpaced_spike
    ):
        if not art_line._initialized:
            raise RuntimeError("arterial line must be seeded before stepping")
        safe_hr = clamp_finite(hemo_hr, 0.0, 400.0, 0.0)
        safe_cond = clamp_finite(conduction_failure, 0.0, 1.0, 0.0)
        safe_st = clamp_finite(st_depression, 0.0, 100.0, 0.0)
        paced_flag = bool(hemo_paced_capture)
        safe_map = clamp_finite(hemo_map, 0.0, 1e4, 0.0)
        safe_sv = clamp_finite(hemo_sv, 0.0, 1e4, 0.0)
        safe_pp_factor = clamp_finite(hemo_pp_factor, 0.0, 100.0, 1.0)
        safe_static = clamp_finite(arterial_static, 0.0, 1e4, 0.0)
        fallback_sat = spo2_mon.display_saturation if spo2_mon.display_saturation is not None else 0.0
        safe_sao2 = clamp_finite(sao2, 0.0, 100.0, fallback_sat)
        safe_delay = (
            1.0
            if math.isnan(spo2_delay_scale) or spo2_delay_scale <= 0.0
            else clamp_finite(spo2_delay_scale, 0.5, 1000.0, 1.0)
        )
        art_coeffs = art_line._coefficients(substep_dt)
        batch_ecg_noise: list[float] | None = (
            ecg_mon.rng.random(substeps).tolist()
            if (
                substeps > 1
                and rhythm is not RhythmType.VFIB
                and rhythm is not RhythmType.AFIB
                and ecg_mon._shock_artifact_s <= 0.0
            )
            else None
        )
        cc_step_int = cardiac_cycle._step_internal
        art_step_raw = art_waveform.step_raw
        line_adv_raw = art_line.advance_raw
        ecg_step_raw = ecg_mon.step_raw
        spo2_step_raw = spo2_mon.step_raw
        paced_wide_flag = bool(paced_wide)
        spikes_tuple = tuple(pacing_spikes) if pacing_spikes else ()
        ecg_invariants_dirty = ecg_mon.step_invariants_changed(
            rhythm, safe_cond, sodium_block, potassium, hyperk_block, magnesium_block,
            paced_wide_flag, spikes_tuple, ionized_calcium, adeno_av_block,
        )
        art_zero = arterial_transducer_offset_mmhg(engine)
        has_art_zero = art_zero != 0.0
        has_phases = phases_out is not None
        phases_append = phases_out.append if phases_out is not None else None
        has_perfusion = perfusion_co > 0.0
        spo2_transit_coeffs = spo2_mon.transit_coeffs(substep_dt, safe_delay)
        if central_line:
            cvp_mean = venous_mean if -_INF < venous_mean < _INF else 0.0
            if -_INF < cvp_mech_scale < _INF:
                cvp_mech = 0.0 if cvp_mech_scale <= 0.0 else (1.0 if cvp_mech_scale >= 1.0 else float(cvp_mech_scale))
            else:
                cvp_mech = 1.0 if cvp_mech_scale > 0.0 else 0.0
            cvp_mean_norm = cvp_mean * 0.125
            if cvp_mean_norm < 0.0:
                cvp_mean_norm = 0.0
            elif cvp_mean_norm > 1.0:
                cvp_mean_norm = 1.0
            cvp_scale = cvp_mech * (0.5 + 0.5 * cvp_mean_norm)
            if atrial_cvp_scale is not None and -_INF < atrial_cvp_scale < _INF:
                cvp_a_weight = (
                    0.0
                    if atrial_cvp_scale <= 0.0
                    else (1.0 if atrial_cvp_scale >= 1.0 else float(atrial_cvp_scale))
                )
            else:
                cvp_a_weight = 1.0 if atrial_cvp else 0.0
            cvp_x_scale = (
                1.0
                if not (-_INF < tamp_x_scale < _INF)
                else (0.0 if tamp_x_scale <= 0.0 else (2.0 if tamp_x_scale >= 2.0 else float(tamp_x_scale)))
            )
            cvp_y_scale = (
                1.0
                if not (-_INF < tamp_y_scale < _INF)
                else (0.0 if tamp_y_scale <= 0.0 else (2.0 if tamp_y_scale >= 2.0 else float(tamp_y_scale)))
            )
            cvp_active = cvp_mech > 0.0
        else:
            cvp_active = False
            cvp_mean = venous_mean
            cvp_scale = cvp_a_weight = cvp_x_scale = cvp_y_scale = 0.0
        beat_started = False
        art_p = art_sbp = art_dbp = art_mean = 0.0
        spo2_val = fallback_sat
        for index in range(substeps):
            beat_started = cc_step_int(substep_dt, safe_hr, rhythm, safe_cond, paced_flag)
            cc_org = cardiac_cycle._organized
            cc_rr = cardiac_cycle._rr_interval_s
            if cc_org:
                raw_el = cardiac_cycle._elapsed_s
                cc_elapsed = raw_el if 0.0 <= raw_el < cc_rr else ((raw_el / cc_rr) % 1.0) * cc_rr
                cc_stroke = cardiac_cycle._stroke_fraction
                cc_meas_hr = cardiac_cycle._measured_hr
            else:
                cc_elapsed = 0.0
                cc_stroke = 0.0
                cc_meas_hr = 0.0
            art_p, art_sbp, art_dbp, art_mean = art_step_raw(
                cc_org, beat_started, cc_elapsed, cc_rr, cardiac_cycle._mean_rr_s, cc_meas_hr, cc_stroke,
                safe_map, safe_sv, substep_dt, safe_static, safe_pp_factor,
            )
            filt_p = line_adv_raw(substep_dt, cc_org, beat_started, cc_rr, art_p, art_coeffs)
            if has_art_zero:
                art_wave_p = filt_p - art_zero
                if art_wave_p < 0.0:
                    art_wave_p = 0.0
            else:
                art_wave_p = filt_p
            cc_rhythm = cardiac_cycle._rhythm_type
            cc_prev_rr = cardiac_cycle._previous_rr_s
            ecg_voltage = ecg_step_raw(
                substep_dt, cc_org, beat_started, cc_elapsed, cc_rr, cc_rhythm,
                safe_st, safe_cond, sodium_block, potassium, hyperk_block, magnesium_block,
                paced_wide_flag, spikes_tuple,
                None if batch_ecg_noise is None else batch_ecg_noise[index],
                0.0,
                ionized_calcium,
                cc_prev_rr,
                adeno_av_block,
                ecg_invariants_dirty or cc_rhythm is not rhythm,
                atrial_hr,
            )
            if cc_org and cc_rhythm is rhythm:
                ecg_invariants_dirty = False
            if has_perfusion:
                if art_sbp != last_sbp or art_dbp != last_dbp:
                    last_sbp = art_sbp
                    last_dbp = art_dbp
                    spo2_perfusion = perfusion_co * clamp01((art_sbp - art_dbp - MIN_PULSE_PRESSURE_MMHG) / 4.0)
            else:
                spo2_perfusion = 0.0
            pleth, spo2_val = spo2_step_raw(
                substep_dt, cc_org, beat_started, cc_elapsed, cc_rr, cc_stroke,
                safe_sao2, spo2_perfusion, safe_delay, spo2_transit_coeffs,
            )
            if cvp_active and cc_org and 0.0 < cc_rr < _INF:
                cvp_val = cvp_pressure_raw(
                    cvp_mean,
                    cvp_scale,
                    cc_elapsed,
                    cc_rr,
                    cc_prev_rr if (cc_prev_rr is not None and 0.0 < cc_prev_rr < _INF) else cc_rr,
                    cvp_a_weight,
                    cvp_x_scale,
                    cvp_y_scale,
                )
            else:
                cvp_val = cvp_mean
            waves_append((ecg_voltage, pleth, art_wave_p, cvp_val))
            if has_phases:
                assert phases_append is not None
                phases_append((cc_elapsed / cc_rr, cc_rr) if (cc_org and cc_rr > 1e-6) else (-1.0, 0.0))
        cardiac_sample = cardiac_cycle._sample(beat_started=beat_started)
        arterial_sample = ArterialPressureSample(art_p, art_sbp, art_dbp, art_mean)
        _commit_cardiac_monitor_state(engine, dt, arterial_sample, art_zero, venous_mean, waves[-1], spo2_val)
        return cardiac_sample, waves

    art_zero = arterial_transducer_offset_mmhg(engine)
    cycle_step = cardiac_cycle.step
    art_step = art_waveform.step
    line_advance = art_line.advance
    ecg_step = ecg_mon.step
    spo2_step = spo2_mon.step
    for index in range(substeps):
        cardiac_sample = cycle_step(
            substep_dt,
            hemo_hr,
            rhythm,
            conduction_failure,
            paced_capture=hemo_paced_capture,
        )
        if defib.waiting_for_r and engine.step_defibrillator(start_time + (index + 1) * substep_dt, cardiac_sample):
            # A shock can change the rhythm partway through a step; physiology follows on the next step.
            hemo_state = engine.hemo.state
            project_hemodynamics(engine, hemo_state)
            (
                new_rhythm, hemo_hr, hemo_map, hemo_sv, hemo_pp_factor, hemo_paced_capture,
                physical_compressions, compression_sbp, compression_dbp, compression_mean,
                cvp_comp_span, art_compressions, spo2_delay_scale, paced_wide, pacing_spikes,
                check_unpaced_spike, perfusion_co, arterial_static, venous_mean,
                cvp_mech_scale, atrial_cvp, atrial_cvp_scale, adeno_av_block, atrial_hr,
                aai_atrial_capture,
            ) = _cardiac_step_params(
                engine, hemo_state, base_co, base_svr, temp_factor, cold_delay_factor,
                conduction_failure, atrial_standstill_keep,
            )
            last_sbp = math.nan
            if new_rhythm != rhythm:
                rhythm = new_rhythm
                cardiac_sample = cardiac_cycle.seed(
                    hemo_hr, rhythm, paced_capture=hemo_paced_capture,
                )
        # Compressions, when running, envelope any weaker intrinsic beat rather than adding onto MAP.
        comp_pulse = 0.0
        comp_sample = (
            engine.compression_clock.step(substep_dt, rhythm, rate=cpr_rate)
            if physical_compressions
            else None
        )
        if comp_sample is not None and cvp_comp_span > 0.0:
            comp_pulse = compression_waveform_pressure(comp_sample.phase, cvp_comp_span, 0.0)
        if art_compressions and comp_sample is not None:
            if (
                hemo_state.intrinsic_co > 0.0
                and hemo_sv > 0.0
                and hemo_hr > 0.0
                and rhythm not in PULSELESS_RHYTHMS
            ):
                beat_map = beating_heart_cpr_map(hemo_state)
                intrinsic_art = art_step(
                    cardiac_sample,
                    beat_map,
                    hemo_sv,
                    dt=substep_dt,
                    static_pressure=arterial_static,
                    pulse_pressure_factor=hemo_pp_factor,
                )
                comp_p = compression_waveform_pressure(comp_sample.phase, compression_sbp, compression_dbp)
                if hemo_state.cpr_weight > 0.0 and compression_mean > intrinsic_art.mean:
                    art_waveform.note_compression_baseline(compression_dbp)
                arterial_sample = combine_beating_heart_compression_sample(
                    intrinsic_art,
                    comp_p,
                    compression_sbp,
                    compression_dbp,
                    compression_mean,
                    hemo_state.cpr_weight,
                    hemo_state.venous_pressure,
                )
                native_dominant = (
                    (
                        hemo_state.cpr_weight <= 0.0
                        and (intrinsic_art.systolic - intrinsic_art.diastolic) >= MIN_PULSE_PRESSURE_MMHG
                    )
                    or (hemo_state.cpr_weight > 0.0 and intrinsic_art.mean >= compression_mean)
                )
                pulse_sample = cardiac_sample if native_dominant else comp_sample
            else:
                pulse_sample = comp_sample
                arterial_sample = art_waveform.step_compressions(
                    pulse_sample, compression_sbp, compression_dbp,
                )
        else:
            pulse_sample = cardiac_sample
            arterial_sample = art_step(
                cardiac_sample,
                hemo_map,
                hemo_sv,
                dt=substep_dt,
                static_pressure=arterial_static,
                pulse_pressure_factor=hemo_pp_factor,
            )
        line_advance(
            substep_dt,
            pulse_sample,
            arterial_sample,
        )
        unpaced_spike = pacemaker.step_unpaced_spike(substep_dt) if check_unpaced_spike else False
        ecg_voltage = ecg_step(substep_dt, cardiac_sample, st_depression,
                               conduction_failure=conduction_failure,
                               sodium_block=sodium_block,
                               potassium=potassium,
                               hyperkalemia_block=hyperk_block,
                               magnesium_block=magnesium_block,
                               ionized_calcium=ionized_calcium,
                               compression_phase=comp_sample.phase if comp_sample is not None else None,
                               paced_wide_qrs=paced_wide,
                               pacing_spikes=pacing_spikes,
                               unpaced_spike=unpaced_spike,
                               adenosine_av_block=adeno_av_block,
                               atrial_hr=atrial_hr,
                               atrial_paced_spike=bool(unpaced_spike and aai_atrial_capture))
        if perfusion_co > 0.0:
            s_sbp = arterial_sample.systolic
            s_dbp = arterial_sample.diastolic
            if s_sbp != last_sbp or s_dbp != last_dbp:
                last_sbp = s_sbp
                last_dbp = s_dbp
                pulse_pressure = s_sbp - s_dbp
                pp_gate = clamp01((clamp_finite(pulse_pressure, 0.0, 1e4, 0.0) - MIN_PULSE_PRESSURE_MMHG) / 4.0)
                spo2_perfusion = perfusion_co * pp_gate
        else:
            spo2_perfusion = 0.0
        pleth, spo2_val = spo2_step(
            substep_dt,
            pulse_sample,
            sao2,
            spo2_perfusion,
            cpr_artifact=physical_compressions,
            delay_scale=spo2_delay_scale,
        )
        if central_line:
            cvp_val = cvp_pressure(
                venous_mean,
                cardiac_sample.organized,
                cardiac_sample.elapsed_s,
                cardiac_sample.rr_interval_s,
                cardiac_sample.previous_rr_s,
                atrial=atrial_cvp,
                atrial_scale=atrial_cvp_scale,
                mechanical_scale=cvp_mech_scale,
                compression_pulse=comp_pulse,
                x_descent_scale=tamp_x_scale,
                y_descent_scale=tamp_y_scale,
            )
        else:
            cvp_val = venous_mean
        art_wave_p = (
            max(0.0, art_line._previous_pressure - art_zero)
            if art_zero != 0.0
            else art_line._previous_pressure
        )
        waves_append((ecg_voltage, pleth, art_wave_p, cvp_val))
        if phases_out is not None:
            phases_out.append(
                (cardiac_sample.elapsed_s / cardiac_sample.rr_interval_s, cardiac_sample.rr_interval_s)
                if (cardiac_sample.organized and cardiac_sample.rr_interval_s > 1e-6)
                else (-1.0, 0.0)
            )

    _commit_cardiac_monitor_state(engine, dt, arterial_sample, art_zero, venous_mean, waves[-1], spo2_val)
    return cardiac_sample, waves


def _step_nmb_monitor(engine: SimulationEngine, dt: float) -> None:
    """Advance the neuromuscular monitor, including Phase II block and skeletal-muscle volatile MAC."""
    state = engine.state
    nmb = engine.nmb
    if nmb.mode == "ptc":
        ce_t1 = engine.tof_pd.ce_t1
        sux_t1 = (
            succinylcholine_twitch_fraction(state.succinylcholine_ce, roc_ce=ce_t1)
            if state.succinylcholine_ce > 0.0
            else 1.0
        )
        phase2_fade = _effective_phase2_fade(engine)
        phase2_t1 = phase2_fade ** (1.0 / TOF_FADE_EXPONENT) if phase2_fade < 1.0 else 1.0
        dant_t1 = dantrolene_twitch_fraction(state.dantrolene_ce) if state.dantrolene_ce > 0.0 else 1.0
        mg_t1 = magnesium_muscle_strength(engine.hemo.effective_magnesium)
        muscle_sevo = engine.tof_pd.nmj_mac_sevo
        muscle_n2o = engine.tof_pd.nmj_mac_n2o
        deep_block_ratio = (
            ce_t1 / max(1e-6, engine.tof_pd._t1_ec50(muscle_sevo, muscle_n2o))
            if ce_t1 > 0.0
            else 0.0
        )
        ptc_scale = clamp01(sux_t1 * phase2_t1 * dant_t1 * mg_t1)
    else:
        deep_block_ratio = 0.0
        ptc_scale = 1.0
    nmb.step(
        state.time + dt, state.twitch / 100.0, state.tof / 100.0,
        deep_block_ratio=deep_block_ratio,
        ptc_scale=ptc_scale,
    )


def _step_bis_display(engine: SimulationEngine, dt: float, bis_val: float) -> None:
    """Advance smoothed BIS display and noise state consistently across monitor modes."""
    state = engine.state
    bis_display_source = clamp(bis_val, 0.0, 100.0)
    state.bis = float(bis_display_source)
    decay_bis = math.exp(-dt / BIS_DISPLAY_TAU_S) if dt > 0.0 else 1.0
    bis_signal = engine.smooth_bis - engine._bis_noise
    bis_signal = decay_bis * bis_signal + (1.0 - decay_bis) * state.bis
    if state.bis <= 0.05 and bis_signal <= 0.05:
        engine._bis_noise = 0.0
        bis_signal = 0.0
    else:
        engine._bis_noise = (
            decay_bis * engine._bis_noise
            + float(engine.rng.normal(0.0, BIS_NOISE_SD)) * math.sqrt(max(0.0, 1.0 - decay_bis * decay_bis))
        )
    engine.smooth_bis = float(bis_signal + engine._bis_noise)
    state.display_bis = float(clamp(engine.smooth_bis, 0.0, 100.0))


def _resync_monitors_from_light(engine: SimulationEngine, hemo_state) -> None:
    """Re-synchronize stateful waveform monitors after lightweight monitor-free stepping."""
    cardiac_sample = engine.cardiac_cycle.current
    arterial_sample = build_seeded_arterial_sample(engine, hemo_state, cardiac_sample)
    engine.state.arterial_transducer_level = engine.config.arterial_transducer_level
    project_arterial(
        engine.state,
        arterial_sample,
        engine.art_line.seed(
            arterial_sample,
            mid_beat=cardiac_sample.elapsed_s > 0.0,
            rr_interval_s=cardiac_sample.rr_interval_s,
        ),
        transducer_offset_mmhg=arterial_transducer_offset_mmhg(engine),
    )
    pp = arterial_sample.systolic - arterial_sample.diastolic
    spo2_perf = spo2_perfusion_for_state(engine, hemo_state, pp)
    spo2_usable = cardiac_sample.organized and spo2_perf >= 0.08 and not hemo_state.compressions
    if spo2_usable:
        if (
            engine.spo2_mon.signal_valid
            and len(engine.spo2_mon._pulse_times) < 2
            and cardiac_sample.display_hr > 0.0
        ):
            engine.spo2_mon.seed_pulses(
                cardiac_sample.display_hr,
                spo2_perf,
                stroke_fraction=cardiac_sample.stroke_fraction,
                elapsed_s=cardiac_sample.elapsed_s,
            )
    elif not cardiac_sample.organized or hemo_state.compressions:
        engine.spo2_mon.clear_pulses()
    airway_base = getattr(engine, "_light_airway_baseline", None)
    engine._light_airway_baseline = None
    if airway_base is not None:
        engine.airway_sensor.seed(*airway_base)
    elif engine.vent.samples:
        dur0, dv0, paw0, flow0, vol0 = engine.vent.samples[0]
        sealed_now = circuit_connected(engine)
        seal_s = mask_seal_factor(engine)
        kept_s = delivered_fraction(engine) if sealed_now else 0.0
        seed_flow = (60.0 * dv0 / dur0) * kept_s if dur0 > 0.0 else flow0 * kept_s
        engine.airway_sensor.seed(
            paw0 * seal_s if sealed_now else 0.0,
            seed_flow,
            vol0 * kept_s,
        )
    else:
        engine.airway_sensor.seed(engine.state.paw, engine.state.flow, engine.state.volume)
    engine._cos_prev_vol_l = 0.0
    engine._cos_quiet_s = 0.0
    engine._cos_co2_frac = 0.0
    engine.ecg.invalidate_cached_window()


def _finish_monitor_alarms(
    engine: SimulationEngine,
    dt: float,
    *,
    sealed: bool,
    loc_val: float,
    mac_sevo: float,
    vent_active: bool | None = None,
) -> None:
    """Update apnea timing and evaluate live threshold and instantaneous monitor alarms."""
    bypass_silence = _is_bypass_silence(engine)
    update_apnea_timer(engine, dt, sealed=sealed)
    if vent_active is None:
        vent_active = ventilator_active(engine)
    alarm_values = _compute_alarm_values(
        engine,
        sealed=sealed,
        loc_val=loc_val,
        mac_sevo=mac_sevo,
        bypass_silence=bypass_silence,
        update_bis_latch=True,
        vent_active=vent_active,
    )
    engine.state.alarms = engine.alarms.update(alarm_values, dt=dt)
    _apply_instant_alarms(engine, bypass_silence, vent_active=vent_active)


def step_monitors(
    engine: SimulationEngine,
    dt: float,
    hemo_state,
    resp_state,
    disturbances: DisturbanceEffects,
    *,
    ionized_calcium: float | None = None,
) -> None:
    """Update monitor models and learner-facing display values."""
    if getattr(engine, "_monitors_were_light", False):
        engine._monitors_were_light = False
        _resync_monitors_from_light(engine, hemo_state)
    state = engine.state
    mac_sevo = engine.pk_sevo.state.mac
    state.respiratory_fatigue = float(engine.resp_mech.effort.muscle.fatigue)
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
    substeps = waveform_substeps(dt)
    substep_dt = dt / substeps
    engine._tol_current = tol_val
    # On peripheral VA ECMO, standard pre-ductal (right-hand/forehead) pulse oximetry
    # monitors upper-body oxygenation so Harlequin desaturation is detected immediately.
    # Under methemoglobinemia, two-wavelength pulse oximetry pulls toward ~85% (canine data: Barker 1989).
    spo2_sao2 = pulse_ox_target_spo2(engine)
    sealed = circuit_connected(engine)
    seal_scale = mask_seal_factor(engine)
    kept = delivered_fraction(engine) if sealed else 0.0
    airway_patency = clamp01(engine.airway_status.patency)
    cos_allowed = (
        sealed
        and seal_scale > 1e-3
        and kept > 1e-3
        and airway_patency > 1e-3
        and not hemo_state.compressions
        and hemo_state.rhythm_type not in PULSELESS_RHYTHMS
        and not is_esophageal_intubation(engine)
    )
    pulsatile_pbf = (
        min(max(0.0, float(hemo_state.intrinsic_co)), max(0.0, float(hemo_state.pulmonary_flow)))
        if cos_allowed
        else 0.0
    )
    cos_phases: list[tuple[float, float]] | None = (
        []
        if (
            cos_allowed
            and (
                pulsatile_pbf > 0.05
                or getattr(engine, "_cos_prev_vol_l", 0.0) != 0.0
                or getattr(engine, "_cos_co2_frac", 0.0) != 0.0
            )
        )
        else None
    )
    cardiac_sample, cardiac_waves = step_cardiac_monitors(
        engine, dt, hemo_state, spo2_sao2, phases_out=cos_phases, ionized_calcium=ionized_calcium,
    )
    capno_waves = compute_capno_value(
        engine, resp_state, dt, substeps, cpr_oscillating=bool(hemo_state.compressions), port_share=kept,
    )

    update_nibp(engine, dt, engine.hemo.state)
    _step_nmb_monitor(engine, dt)

    airway_wave, airway_waves = engine.airway_sensor.step_batch(
        engine.vent.samples,
        sealed=sealed,
        seal_scale=seal_scale,
        kept=kept,
        substeps=substeps,
        substep_dt=substep_dt,
    )
    vent_active = ventilator_active(engine)
    if cos_phases is not None and len(cos_phases) == substeps and substep_dt > 1e-9:
        # Pulsatile pulmonary blood flow displaces intrathoracic alveolar gas to
        # superimpose strictly zero-mean cardiogenic volume/flow and pressure
        # oscillations during low-flow passive expiration and inspiratory holds
        # (Tusman 2009: ~2.14 L/min and ~0.9 cmH2O peak-to-peak).
        base_co_ref = max(2.0, float(engine.hemo.base_co_l_min))
        pbf_frac = clamp(pulsatile_pbf / base_co_ref, 0.0, 1.35) * seal_scale * airway_patency
        eff_peep = (engine.vent.monitors.peep if vent_active else engine._apl_pressure) * seal_scale
        allow_ihold = vent_active and engine.vent.settings.mode in ("VCV", "SIMV-VC")
        prev_v_cos = getattr(engine, "_cos_prev_vol_l", 0.0)
        quiet_s = getattr(engine, "_cos_quiet_s", 0.0)
        cos_co2_frac = getattr(engine, "_cos_co2_frac", 0.0)
        decays = _COS_DECAY_CACHE.get(substep_dt)
        if decays is None:
            decays = (
                60.0 / substep_dt,
                math.exp(-substep_dt / 0.025),
                math.exp(-substep_dt / 0.12),
                math.exp(-substep_dt / 0.11),
                math.exp(-substep_dt / 0.04),
            )
            if len(_COS_DECAY_CACHE) >= 32:
                _COS_DECAY_CACHE.clear()
            _COS_DECAY_CACHE[substep_dt] = decays
        inv_sub_dt_60, decay_track, decay_release, decay_co2_active, decay_co2_release = decays
        ihold_paw_thresh = eff_peep + 2.5
        eff_peep_lo = eff_peep - 0.09
        eff_peep_hi = eff_peep + 0.09
        has_pbf = pbf_frac > 0.0
        allow_ihold_pbf = allow_ihold and has_pbf
        inv_018 = 1.0 / 0.18
        inv_15 = 1.0 / 1.5
        inv_ihold_flow2 = -1.0 / (0.45 * 0.45)
        v_target_coeff = (1.16 / 60.0) * pbf_frac * kept
        dpaw_coeff = 0.48 * pbf_frac
        co2_coeff = 0.095 * pbf_frac * kept
        c_cos1 = -(0.78 * _INV_2PI)
        c_cos2 = -(0.28 * _INV_4PI)
        _exp = math.exp
        _sin = math.sin
        _cos = math.cos
        for idx in range(substeps):
            paw_i, flow_i, vol_i = airway_waves[idx]
            if -0.65 <= flow_i <= 0.02 and eff_peep_lo <= paw_i <= eff_peep_hi:
                quiet_s += substep_dt
            else:
                quiet_s = 0.0
            if has_pbf:
                if quiet_s > 0.12:
                    exp_gate = (quiet_s - 0.12) * inv_018
                    if exp_gate > 1.0:
                        exp_gate = 1.0
                else:
                    exp_gate = 0.0
                if allow_ihold_pbf and paw_i > ihold_paw_thresh and -12.3 < flow_i < 12.3:
                    ihold_p = (paw_i - ihold_paw_thresh) * inv_15
                    if ihold_p > 1.0:
                        ihold_p = 1.0
                    ihold_gate = ihold_p * _exp(flow_i * flow_i * inv_ihold_flow2)
                else:
                    ihold_gate = 0.0
            else:
                exp_gate = 0.0
                ihold_gate = 0.0
            if exp_gate > 0.0 or ihold_gate > 0.0:
                phi, rr_s = cos_phases[idx]
                if phi >= 0.0 and rr_s > 0.1:
                    ang = _TWO_PI * phi
                    sin_a = _sin(ang)
                    cos_a = _cos(ang)
                    w_phi = 0.78 * sin_a + 0.56 * sin_a * cos_a
                    if exp_gate > 0.0:
                        # Analytic zero-mean periodic integral of w_phi so volume oscillates
                        # symmetrically around vol_i (~±2.5 mL) with zero DC drift.
                        v_shape = c_cos1 * cos_a + c_cos2 * (2.0 * cos_a * cos_a - 1.0)
                        rr_eff = 0.35 if rr_s < 0.35 else (1.5 if rr_s > 1.5 else rr_s)
                        v_target = v_target_coeff * rr_eff * exp_gate * v_shape
                        v_next = v_target + (prev_v_cos - v_target) * decay_track
                    elif prev_v_cos != 0.0:
                        v_next = prev_v_cos * decay_release
                        if -1e-9 < v_next < 1e-9:
                            v_next = 0.0
                    else:
                        v_next = 0.0
                    dflow = (v_next - prev_v_cos) * inv_sub_dt_60
                    prev_v_cos = v_next
                    if exp_gate > 0.0:
                        paw_p = paw_i * inv_15
                        if paw_p <= 0.0:
                            paw_p = 0.0
                        elif paw_p >= 1.0:
                            paw_p = 1.0
                        paw_press_gate = paw_p * exp_gate + ihold_gate
                    else:
                        paw_press_gate = ihold_gate
                    dpaw = dpaw_coeff * paw_press_gate * w_phi
                    airway_waves[idx] = (paw_i + dpaw, flow_i + dflow, vol_i + v_next)
                    cap_i = capno_waves[idx]
                    if exp_gate > 0.0 and cap_i > 5.0:
                        w_half = 0.5 * (1.0 + w_phi)
                        if w_half <= 0.0:
                            w_half = 0.0
                        elif w_half >= 1.0:
                            w_half = 1.0
                        co2_target = co2_coeff * exp_gate * w_half
                        cos_co2_frac = co2_target + (cos_co2_frac - co2_target) * decay_co2_active
                    elif cos_co2_frac != 0.0:
                        cos_co2_frac *= decay_co2_release
                        if cos_co2_frac < 1e-6:
                            cos_co2_frac = 0.0
                    if cos_co2_frac > 0.0 and cap_i > 2.0:
                        capno_waves[idx] = cap_i * (1.0 - cos_co2_frac)
                    continue
            if prev_v_cos != 0.0:
                v_next = prev_v_cos * decay_release
                if -1e-9 < v_next < 1e-9:
                    v_next = 0.0
                dflow = (v_next - prev_v_cos) * inv_sub_dt_60
                prev_v_cos = v_next
                airway_waves[idx] = (paw_i, flow_i + dflow, vol_i + v_next)
            if cos_co2_frac != 0.0:
                cos_co2_frac *= decay_co2_release
                if cos_co2_frac < 1e-6:
                    cos_co2_frac = 0.0
                elif capno_waves[idx] > 2.0:
                    capno_waves[idx] *= 1.0 - cos_co2_frac
        engine._cos_prev_vol_l = prev_v_cos
        engine._cos_quiet_s = quiet_s
        engine._cos_co2_frac = cos_co2_frac
        airway_wave = airway_waves[-1]
    else:
        engine._cos_prev_vol_l = 0.0
        engine._cos_quiet_s = 0.0
        engine._cos_co2_frac = 0.0
    paw_w, flow_w, vol_w = airway_wave
    state.paw, state.flow, state.volume = paw_w, flow_w, vol_w
    _step_bis_display(engine, dt, bis_val)

    display_hr = max(0.0, cardiac_sample.display_hr)
    state.display_hr = display_hr
    state.capno_co2 = capno_waves[-1]
    state.loc = loc_val
    state.tol = engine._tol_current
    state.display_spo2 = state.spo2
    vent = engine.vent
    _finish_monitor_alarms(
        engine,
        dt,
        sealed=sealed,
        loc_val=loc_val,
        mac_sevo=mac_sevo,
        vent_active=vent_active,
    )
    start, breath = state.time, vent.breath_count
    ws_new = tuple.__new__
    out_append = engine.output_buffer.append
    if substeps == 1:
        ecg, pleth, art, cvp = cardiac_waves[0]
        paw, flow, volume = airway_waves[0]
        out_append(ws_new(
            WaveformSample,
            (start + dt, ecg, pleth, capno_waves[0], art, paw, flow, volume, breath, cvp),
        ))
    else:
        last_idx = substeps - 1
        for index in range(substeps):
            ecg, pleth, art, cvp = cardiac_waves[index]
            paw, flow, volume = airway_waves[index]
            out_append(ws_new(
                WaveformSample,
                (
                    start + dt if index == last_idx else start + (index + 1) * substep_dt,
                    ecg, pleth, capno_waves[index], art, paw, flow, volume, breath, cvp,
                ),
            ))


def _compute_alarm_values(
    engine: SimulationEngine,
    *,
    sealed: bool,
    loc_val: float,
    mac_sevo: float,
    bypass_silence: bool,
    update_bis_latch: bool = True,
    vent_active: bool | None = None,
) -> dict[str, float | None]:
    """Compute alarm-monitor inputs shared by live stepping and paused alarm refreshes."""
    state = engine.state
    vent = engine.vent
    if vent_active is None:
        vent_active = ventilator_active(engine)
    vte_percent = None
    # Volume-targeted breaths alarm when they deliver less than the set VT.
    if (
        vent.is_on
        and vent.settings.mode in VOLUME_TARGETED
        and vent.settings.tv >= MIN_DELIVERABLE_TV_ML
        and vent.settings.rr >= MIN_DELIVERABLE_RR
    ):
        if not sealed or not vent_active:
            vte_percent = 0.0
        else:
            scale = ESOPHAGEAL_RETURN_FRACTION if is_esophageal_intubation(engine) else (1.0 - mask_leak(engine))
            if vent.monitors.mandatory_exp_interrupted:
                insp_delivered = vent.monitors.tv_insp_mandatory * scale
                if (
                    math.isfinite(insp_delivered)
                    and 100.0 * display_int(insp_delivered) / vent.settings.tv < engine.alarms.thresholds["VTe_min"]
                ):
                    vte_percent = 100.0 * display_int(insp_delivered) / vent.settings.tv
                elif vent.monitors.auto_peep_mandatory < 2.5:
                    vte_percent = None
                else:
                    delivered = vent.monitors.tv_exp_mandatory * scale
                    vte_percent = None if not math.isfinite(delivered) else 100.0 * display_int(delivered) / vent.settings.tv
            else:
                delivered = vent.monitors.tv_exp_mandatory * scale
                vte_percent = None if not math.isfinite(delivered) else 100.0 * display_int(delivered) / vent.settings.tv
    if update_bis_latch:
        if not engine._bis_anesthetized and state.display_bis < 65.0:
            if (
                mac_sevo > 0.15
                or state.mac_n2o > 0.15
                or state.hypnotic_ce > 0.3
                or engine._pk_propofol.state.ce > 0.3
                or engine._pk_etomidate.state.ce > 0.05
                or engine._pk_midazolam.state.ce > 40.0
                or engine._pk_remimazolam.state.ce > 0.15
                or state.ketamine_ce > 0.3
                or loss_of_response(engine, dex_sedation=False) >= 0.20
            ):
                engine._bis_anesthetized = True
        elif not sealed and state.display_bis >= 80.0:
            engine._bis_anesthetized = False
    bis_int = display_int(state.display_bis)
    if bis_int <= engine.alarms.thresholds["BIS_max"]:
        bis_alarm: float | None = bis_int
    else:
        # Ketamine and benzodiazepines can hold paradoxical beta-EEG BIS plateaus above 60
        # despite deep clinical unconsciousness (LOC >= 0.85).
        beta_eeg_plateau = loc_val >= 0.85 and (
            state.ketamine_ce > 0.3
            or engine._pk_remimazolam.state.ce > 0.15
            or engine._pk_midazolam.state.ce > 40.0
        )
        maintaining = engine._bis_anesthetized and (
            engine.disturbance_active
            or engine.vaporizer.state.setting > 1e-6
            or (
                engine.config.sevoflurane_enabled
                and engine.extracorporeal.is_active
                and engine.extracorporeal.state.sweep_sevo_percent > 1e-6
                and engine.extracorporeal.state.blood_flow_l_min > 1e-6
                and engine.extracorporeal.state.sweep_gas_l_min > 1e-6
            )
            or engine.circuit.fgf_n2o > 1e-6
            or any(
                engine.infusion_rates.get(k, 0.0) > 1e-6 or (k in engine.tci and engine.tci[k].target > 1e-6)
                for k in ("propofol", "midazolam", "remimazolam", "ketamine")
            )
        )
        if beta_eeg_plateau:
            bis_alarm = None
        elif maintaining:
            bis_alarm = bis_int
        else:
            paralyzed = (
                state.tof < 90.0
                or nmba_twitch_fraction(engine) < 0.90
                or central_muscle_strength(engine, include_magnesium=False) < 0.85
            )
            if paralyzed:
                if engine._bis_anesthetized:
                    inducing_lag = False
                elif loss_of_response(engine, dex_sedation=False) >= 0.60:
                    inducing_lag = True
                else:
                    from .clinical_actions import _time_to_induction_hypnosis

                    t_loc = _time_to_induction_hypnosis(engine, max_horizon_s=45.0)
                    inducing_lag = (
                        t_loc is not None
                        and t_loc <= 45.0
                        and engine._paralyzed_awake_s < 30.0
                    )
                bis_alarm = None if inducing_lag else bis_int
            else:
                bis_alarm = None
    if engine.config.arterial_line_enabled:
        map_alarm: float | None = display_int(state.art_map)
    elif state.nibp_measurement_failed:
        if bypass_silence or (is_nibp_pulsatile(engine) and state.map >= engine.alarms.thresholds["MAP_min"]):
            map_alarm = None
        else:
            map_alarm = 0.0
    else:
        map_alarm = display_int(state.nibp_map)
    etco2_alarm = (
        display_int(state.display_etco2)
        if (sealed or vent.is_on or engine.bag_mask_active) and not engine.etco2_readout.awaiting_first_breath
        else None
    )
    ppeak_val = display_int(state.paw_peak)
    ppeak_limit = engine.alarms.thresholds["Ppeak_max"]
    flush_pressure_alarm = (
        sealed
        and vent.is_on
        and vent.flush_pressure_limited
        and ppeak_val >= min(ppeak_limit, display_int(vent.settings.p_max))
    )
    vent_pressure_alarm = (
        sealed
        and vent.is_on
        and vent.pressure_limited
        and ppeak_val >= min(ppeak_limit, display_int(vent.settings.p_max))
    )
    bag_pressure_alarm = (
        sealed
        and not vent.is_on
        and engine.bag_mask_active
        and vent.pressure_limited
        and ppeak_val >= ppeak_limit
    )
    ppeak_alarm = ppeak_limit + 1.0 if (vent_pressure_alarm or flush_pressure_alarm or bag_pressure_alarm) else ppeak_val
    if bypass_silence:
        st_alarm: float | None = None
    else:
        st_scale = cached_st_analyzable_scale(engine, engine.hemo.state)
        st_alarm = (
            None
            if st_scale <= 0.01
            else round(display_tenths(max(0.0, state.st_depression_mv) * 10.0) / 10.0, 4)
        )
    if bypass_silence:
        fio2_alarm: float | None = None
    else:
        fio2_pct = display_int(state.fio2 * 100.0)
        if not sealed and fio2_pct >= 18.0:
            fio2_alarm = None
        else:
            fio2_min = engine.alarms.thresholds["FiO2_min"]
            if update_bis_latch and fio2_pct >= fio2_min:
                engine._fio2_armed = True
            if not getattr(engine, "_fio2_armed", True) and 21.0 <= fio2_pct < fio2_min:
                circuit = engine.circuit
                inflow_total = circuit.fgf_total() + circuit.delivered_o2_flush_flow()
                inflow_o2 = (
                    circuit.delivered_o2_flow()
                    + 0.21 * circuit.delivered_air_flow()
                    + circuit.delivered_o2_flush_flow()
                )
                washing_in = inflow_total >= 0.5 and (100.0 * inflow_o2 / inflow_total) >= fio2_min
                fio2_alarm = None if washing_in else fio2_pct
            else:
                fio2_alarm = fio2_pct
    vals = getattr(engine, "_alarm_values", None)
    if vals is None:
        vals = {}
        engine._alarm_values = vals
    vals["BIS"] = bis_alarm
    vals["MAP"] = map_alarm
    vals["HR"] = None if bypass_silence else display_int(state.display_hr)
    vals["ST"] = st_alarm
    vals["EtCO2"] = None if bypass_silence else etco2_alarm
    vals["RR"] = None if bypass_silence else (
        display_int(displayed_rr(engine))
        if not _has_deliverable_mandatory_backup(engine, vent_active=vent_active, sealed=sealed)
        else None
    )
    vals["Temp"] = display_tenths(state.temp_c)
    vals["SpO2"] = None if bypass_silence else (display_int(state.display_spo2) if state.spo2_signal_valid else 0.0)
    vals["Ppeak"] = None if bypass_silence else ppeak_alarm
    # The ventilator measures only gas returning through the circuit.
    vals["MV"] = None if bypass_silence else ((display_tenths(state.mv) if sealed else 0.0) if vent.is_on else None)
    vals["VTe"] = None if bypass_silence else vte_percent
    vals["FiO2"] = fio2_alarm
    vals["Apnea"] = None if bypass_silence else display_int(state.apnea_s)
    return vals


def _is_bypass_silence(engine: SimulationEngine) -> bool:
    return (
        engine.extracorporeal.is_arterial_support
        and engine.extracorporeal.state.bypass_alarm_mode
        and is_arterial_mechanical_perfusing(engine)
    )


def _low_alarm(state: SimulationState, name: str) -> bool:
    return bool(state.alarms.get(name, {}).get("low"))


def _apply_instant_alarms(
    engine: SimulationEngine, bypass_silence: bool, *, vent_active: bool | None = None,
) -> None:
    state = engine.state
    alarms = state.alarms
    ec = engine.extracorporeal
    if ec.is_active:
        ec_state = ec.state
        if ec.is_cpb:
            if ec_state.reservoir_low_alarm:
                alarms["ReservoirLow"] = {"low": True, "high": False}
            if ec_state.coronary_sinus_high_alarm:
                alarms["CSPressure"] = {"low": False, "high": True}
        if ec_state.venous_suction_alarm:
            alarms["VenousSuction"] = {"low": True, "high": False}
        if ec_state.rewarming_gradient_alarm:
            alarms["RewarmGradient"] = {"low": False, "high": True}
    gas_supply = engine.circuit.gas_supply
    o2 = gas_supply.o2
    if not o2.available:
        alarms["O2Supply"] = {"low": True, "high": False}
    if o2.pipeline_low:
        alarms["O2Pipeline"] = {"low": True, "high": False}
    if o2.cylinder_low:
        alarms["O2Cylinder"] = {"low": True, "high": False}
    air = gas_supply.air
    if air.pipeline_low:
        alarms["AirPipeline"] = {"low": True, "high": False}
    if air.cylinder_low:
        alarms["AirCylinder"] = {"low": True, "high": False}
    n2o = gas_supply.n2o
    if n2o.pipeline_low:
        alarms["N2OPipeline"] = {"low": True, "high": False}
    if n2o.cylinder_low:
        alarms["N2OCylinder"] = {"low": True, "high": False}
    if engine.vent.is_on and not gas_supply.vent_drive_available:
        alarms["VentDrive"] = {"low": True, "high": False}
    # A failed cuff cycle has no pressure to grade, so its MAP alarm stays medium priority.
    arterial_line = engine.config.arterial_line_enabled
    if (
        _low_alarm(state, "MAP")
        and (arterial_line or not state.nibp_measurement_failed)
        and display_int(state.art_map if arterial_line else state.nibp_map)
        < extreme_low_limit("MAP", engine.alarms.thresholds["MAP_min"])
    ):
        alarms["MAPExtreme"] = {"low": True, "high": False}
    if not bypass_silence:
        rhythm = engine.hemo.state.rhythm_type
        if rhythm is RhythmType.ASYSTOLE:
            alarms["Asystole"] = {"low": False, "high": True}
        elif rhythm is RhythmType.VFIB:
            alarms["VFIB"] = {"low": False, "high": True}
        elif rhythm is RhythmType.VTACH:
            alarms["VTACH"] = {"low": False, "high": True}
        elif _low_alarm(state, "HR") and display_int(state.display_hr) < extreme_low_limit(
            "HR", engine.alarms.thresholds["HR_min"]
        ):
            alarms["HRExtreme"] = {"low": True, "high": False}
        # IEC 60601-1-8 / ISO 80601-2-61: severe valid-signal hypoxemia (< min(85%, SpO2_min))
        # escalates to high-priority SpO2Desat; moderate SpO2 low (85-89%) and probe loss stay medium.
        spo2_alarm = alarms.get("SpO2")
        if (
            isinstance(spo2_alarm, dict)
            and spo2_alarm.get("low")
            and state.spo2_signal_valid
            and display_int(state.display_spo2) < min(85.0, float(engine.alarms.thresholds.get("SpO2_min", 90.0)))
        ):
            alarms["SpO2Desat"] = {"low": True, "high": False}
        if (
            engine.vent._backup
            and engine.vent.settings.mode == "PSV"
            and (ventilator_active(engine) if vent_active is None else vent_active)
            and engine.vent.settings.rr >= MIN_DELIVERABLE_RR
            and engine.vent.settings.p_insp >= MIN_DELIVERABLE_PRESSURE_CMH2O
        ):
            alarms["ApneaBackup"] = {"low": True, "high": False}


def refresh_instant_alarms(engine: SimulationEngine) -> None:
    """Re-evaluate instantaneous equipment, gas-supply, rhythm, and zero-delay threshold alarms while paused."""
    if not getattr(engine, "_initialized", True):
        return
    state = engine.state
    bypass_silence = _is_bypass_silence(engine)
    sealed = circuit_connected(engine)
    vent_active = ventilator_active(engine)
    values = _compute_alarm_values(
        engine,
        sealed=sealed,
        loc_val=state.loc,
        mac_sevo=state.mac_sevo,
        bypass_silence=bypass_silence,
        update_bis_latch=False,
        vent_active=vent_active,
    )
    state.alarms = engine.alarms.update(values, dt=0.0)
    _apply_instant_alarms(engine, bypass_silence, vent_active=vent_active)


def build_trend_point(
    engine: SimulationEngine,
    time_s: float,
    *,
    nibp_override: tuple[float, float] | None = None,
    use_live_nibp: bool = False,
) -> dict:
    """Format one numeric trend sample shared by live web sessions and scenario pre-roll."""
    s = engine.state
    if engine.config.arterial_line_enabled:
        map_val = display_tenths(float(s.art_map)) if math.isfinite(s.art_map) else None
        map_time: float | None = round(float(time_s), 3) if math.isfinite(time_s) else None
    elif use_live_nibp:
        if s.nibp_timestamp is None or s.nibp_measurement_failed:
            map_val = None
            map_time = None
        else:
            map_val = display_tenths(float(s.nibp_map)) if math.isfinite(s.nibp_map) else None
            map_time = round(float(s.nibp_timestamp), 3) if math.isfinite(s.nibp_timestamp) else None
    elif nibp_override is not None:
        map_val = display_tenths(float(nibp_override[0])) if math.isfinite(nibp_override[0]) else None
        map_time = round(float(nibp_override[1]), 3) if math.isfinite(nibp_override[1]) else None
    else:
        map_val = None
        map_time = None
    exhaled = (s.etco2_signal_valid or engine.etco2_readout.gas_valid) and not s.esophageal_intubation
    return {
        "time": round(float(time_s), 3) if math.isfinite(time_s) else None,
        "hr": (
            None
            if engine.hemo.state.rhythm_type == RhythmType.VFIB
            else (display_tenths(float(s.display_hr)) if math.isfinite(s.display_hr) else None)
        ),
        "etco2": (
            display_tenths(float(s.display_etco2))
            if (s.etco2_signal_valid and math.isfinite(s.display_etco2))
            else None
        ),
        "bis": display_tenths(float(s.display_bis)) if math.isfinite(s.display_bis) else None,
        "map": map_val,
        "map_time": map_time,
        "spo2": (
            display_tenths(float(s.display_spo2))
            if (s.spo2_signal_valid and math.isfinite(s.display_spo2))
            else None
        ),
        "temp": display_tenths(float(s.temp_c)) if math.isfinite(s.temp_c) else None,
        "mac": round(float(s.et_mac), 2) if (exhaled and math.isfinite(s.et_mac)) else None,
        "net": display_int(float(s.net_fluid_ml)) if math.isfinite(s.net_fluid_ml) else None,
    }
