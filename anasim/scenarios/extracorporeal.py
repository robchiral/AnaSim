"""Extracorporeal support scenarios: VV ECMO, VA ECMO Harlequin, CPB weaning, and protamine reversal."""

import math

from anasim.core.action_log import (
    ACTION_ACT,
    ACTION_BLOOD_GAS,
    ACTION_DRUG_BOLUS,
    ACTION_EXTRACORPOREAL,
    ACTION_INFUSION_RATE,
)
from anasim.core.enums import RhythmType
from anasim.core.monitors import display_int
from anasim.core.projection import (
    is_arterial_mechanical_perfusing,
    ventilator_delivers_positive_pressure,
)
from anasim.extracorporeal import CannulationType
from anasim.machine.ventilator import (
    MIN_DELIVERABLE_PRESSURE_CMH2O,
    MIN_DELIVERABLE_RR,
    MIN_DELIVERABLE_TV_ML,
)

from .base import (
    CaseOutcome,
    Scenario,
    ScenarioStep,
    equilibrate_maintenance_fio2,
    format_unmet_float,
    format_unmet_int,
    full_cpb_bypass,
    infusion_running,
    join_messages,
    ordered_action_samples,
    preroll_scenario,
    require_all,
    require_ecmo_monitored_map,
    require_etco2_above,
    require_map_at_least,
    require_oxygenation,
    require_tracheal_ventilation,
    stability_outcome,
    tracheal_ventilation_confirmed,
)


def _latest_blood_gas(
    engine,
    *,
    since: float = -1.0,
    since_action_index: int | None = None,
    sites: tuple[str, ...] | None = None,
    ready_only: bool = False,
):
    """Return the most recent drawn blood gas matching optional start time/order and site filter."""
    paired = ordered_action_samples(engine, ACTION_BLOOD_GAS, engine.blood_gases)
    for idx, sample in reversed(paired):
        if since_action_index is not None:
            if idx >= 0:
                if idx <= since_action_index:
                    continue
            elif sample.drawn_at < since - 1e-6:
                continue
        elif sample.drawn_at < since - 1e-6:
            continue
        if sites is not None and sample.site not in sites:
            continue
        if ready_only and sample.ready_at > engine.state.time + 1e-6:
            continue
        return sample
    return None


def _ecmo_perfused_map(engine, threshold: float = 65.0) -> tuple[bool, str]:
    """Require MAP >= threshold while either native beats or arterial pump flow perfuses."""
    if (
        not engine.state.cardiac_arrest
        and not engine.hemo.compressions
        and is_arterial_mechanical_perfusing(engine)
    ):
        return require_ecmo_monitored_map(engine, threshold)
    return require_map_at_least(threshold)(engine)


# ---------------------------------------------------------------------------
# 1. VV ECMO for severe refractory ARDS
# ---------------------------------------------------------------------------


def _vv_lung_rest_max_vt_ml(engine) -> float:
    """Ultra-protective lung-rest tidal volume ceiling (~4.5 mL/kg PBW, rounded up to 10 mL)."""
    pbw = engine.patient.predicted_body_weight()
    return float(max(200, math.ceil(4.5 * pbw / 10.0) * 10))


def _prepare_vv_ecmo_ards(engine) -> None:
    """Severe ARDS hypoxemia and permissive hypercapnia despite FiO₂ 1.0 and PEEP 14 cmH₂O."""
    engine.config.arterial_line_enabled = True
    engine.set_fgf(6.0, 0.0, 0.0)
    engine.set_vent_power(True)
    pbw = engine.patient.predicted_body_weight()
    init_vt_l = round(max(0.26, min(0.50, 0.0055 * pbw)), 2)
    engine.set_vent_settings(mode="VCV", rr=14.0, vt=init_vt_l, peep=14.0, ie="1:2")
    # Seed baseline permissive hypercapnia (~57 mmHg) consistent with hours of low-Vt ARDS
    # ventilation prior to VV ECMO referral before applying refractory ARDS shunt.
    engine.resp.state.p_alveolar_co2 = max(engine.resp.state.p_alveolar_co2, 57.0)
    engine.resp.equilibrate_blood_gases(
        engine.hemo.state.co,
        engine.resp.vco2 * max(0.12, engine.thermal.metabolic_factor) / 1000.0,
    )
    engine.set_ards_shunt(0.62)
    preroll_scenario(engine, 120.0, dt=2.0, settle_s=15.0, sample_interval_s=5.0)


def _require_vv_started(engine) -> tuple[bool, str]:
    ec = engine.extracorporeal
    if not ec.is_vv:
        return False, "Start VV ECMO in the Circulation tab"
    msgs = []
    flow = ec.state.blood_flow_l_min
    sweep = ec.state.sweep_gas_l_min
    sweep_fio2 = ec.state.sweep_fio2
    if not math.isfinite(flow) or flow < 3.0:
        shown_flow = format_unmet_float(flow, low=3.0)
        msgs.append(f"Blood flow: {shown_flow}/3.0+ L/min")
    if not math.isfinite(sweep) or sweep < 2.0:
        shown_sweep = format_unmet_float(sweep, low=2.0)
        msgs.append(f"Sweep gas: {shown_sweep}/2.0+ L/min")
    if not math.isfinite(sweep_fio2) or sweep_fio2 < 0.995:
        shown_fio2 = format_unmet_int(sweep_fio2 * 100.0, low=100.0)
        msgs.append(f"Sweep FiO₂: {shown_fio2}%/100%")
    return not msgs, join_messages(msgs)


def _require_vv_active(engine) -> tuple[bool, str]:
    ec = engine.extracorporeal
    if not ec.is_vv:
        return False, "Maintain VV ECMO support"
    msgs = []
    flow = ec.state.blood_flow_l_min
    sweep = ec.state.sweep_gas_l_min
    if not math.isfinite(flow) or flow < 0.5:
        msgs.append("Maintain VV ECMO blood flow (≥ 0.5 L/min)")
    if not math.isfinite(sweep) or sweep < 0.5:
        msgs.append("Maintain VV ECMO sweep gas (≥ 0.5 L/min)")
    return not msgs, join_messages(msgs)


def _require_lung_rest(engine) -> tuple[bool, str]:
    """Require ultra-protective lung-rest ventilator settings once VV ECMO is established."""
    if not require_tracheal_ventilation(engine)[0] or not engine.vent.is_on:
        return False, "Maintain mechanical ventilation through a tracheal tube on lung-rest settings"
    settings = engine.vent.settings
    if settings.mode == "CPAP":
        return False, "Use a lung-rest positive-pressure ventilation mode (not CPAP)"
    msgs = []
    rr = settings.rr
    tv = settings.tv
    p_insp = settings.p_insp
    p_support = settings.p_support
    if settings.mode in ("VCV", "PCV", "PCV-VG", "SIMV-VC", "SIMV-PC", "SIMV-VG"):
        if not math.isfinite(rr) or rr < MIN_DELIVERABLE_RR:
            msgs.append("Set a positive ventilator respiratory rate (4-12/min)")
        elif rr > 12.0:
            msgs.append(f"Ventilator RR: {format_unmet_float(rr, high=12.0, strip=True)}/≤12/min (lung rest)")
    elif not math.isfinite(rr) or rr > 12.0:
        shown_rr = format_unmet_float(rr, high=12.0, strip=True)
        msgs.append(f"Ventilator RR: {shown_rr}/≤12/min (lung rest)")
    max_vt_ml = _vv_lung_rest_max_vt_ml(engine)
    if settings.mode in ("VCV", "PCV-VG", "SIMV-VC", "SIMV-VG"):
        if not math.isfinite(tv) or tv < MIN_DELIVERABLE_TV_ML:
            msgs.append(f"Set a positive tidal volume (≤{max_vt_ml:.0f} mL)")
        elif tv > max_vt_ml:
            msgs.append(f"Ventilator Vt: {format_unmet_int(tv, high=max_vt_ml)}/≤{max_vt_ml:.0f} mL (lung rest)")
    if settings.mode in ("PCV", "SIMV-PC") or (settings.mode == "PSV" and math.isfinite(rr) and rr >= MIN_DELIVERABLE_RR):
        if not math.isfinite(p_insp) or p_insp < MIN_DELIVERABLE_PRESSURE_CMH2O:
            msgs.append("Set a positive inspiratory pressure (≤15 cmH₂O)")
        elif p_insp > 15.0:
            msgs.append(f"Inspiratory pressure: {format_unmet_float(p_insp, high=15.0, strip=True)}/≤15 cmH₂O (lung rest)")
    if settings.mode in ("SIMV-VC", "SIMV-VG", "SIMV-PC", "PSV"):
        if settings.mode == "PSV" and (not math.isfinite(p_support) or p_support < MIN_DELIVERABLE_PRESSURE_CMH2O):
            msgs.append("Set positive pressure support (≤15 cmH₂O)")
        elif not math.isfinite(p_support) or p_support > 15.0:
            shown_ps = format_unmet_float(p_support, high=15.0, strip=True)
            msgs.append(f"Pressure support: {shown_ps}/≤15 cmH₂O (lung rest)")
    return not msgs, join_messages(msgs)


def _require_vv_abg_confirmed(engine) -> tuple[bool, str]:
    records = engine.actions.records
    case_start = engine.actions._case_start_index
    start_idx: int | None = None
    since = 0.0
    for idx in range(len(records) - 1, case_start - 1, -1):
        rec = records[idx]
        if rec.action == ACTION_EXTRACORPOREAL and rec.label == "start_vv_ecmo":
            start_idx = idx
            since = rec.time
            break
    if start_idx is None:
        return False, "Start VV ECMO and draw an ABG in Exam & labs to verify PaCO₂"
    latest = _latest_blood_gas(
        engine, since=since, since_action_index=start_idx,
        sites=("arterial", "right_radial", "femoral"), ready_only=True,
    )
    if latest is None:
        pending = _latest_blood_gas(
            engine, since=since, since_action_index=start_idx,
            sites=("arterial", "right_radial", "femoral"),
        )
        if pending is not None:
            return False, "Wait for the ABG result in Exam & labs"
        return False, "Draw an ABG in Exam & labs to verify PaCO₂"
    if not math.isfinite(latest.pa_co2) or latest.pa_co2 > 50.0:
        shown_co2 = format_unmet_int(latest.pa_co2, high=50.0)
        return False, f"Latest ABG PaCO₂: {shown_co2}/≤50 mmHg; increase sweep gas and recheck ABG"
    if not math.isfinite(engine.resp.state.pa_co2_37) or engine.resp.state.pa_co2_37 > 50.0:
        return False, "Recheck an ABG in Exam & labs after adjusting ventilation or sweep gas to confirm PaCO₂ ≤ 50 mmHg"
    return True, ""


def _vv_stable(engine) -> bool:
    state = engine.state
    return (
        _require_vv_active(engine)[0]
        and not state.cardiac_arrest
        and engine.spontaneous_circulation
        and state.sao2 >= 88.0
        and state.map >= 65.0
    )


def create_vv_ecmo_ards() -> Scenario:
    return Scenario(
        id="vv_ecmo_ards",
        name="VV ECMO for severe ARDS",
        setup_engine=_prepare_vv_ecmo_ards,
        briefing=(
            "Severe ARDS on lung-protective ventilation with 100% oxygen, low tidal volume, and PEEP 14 cmH₂O. "
            "Refractory hypoxemia and permissive hypercapnia persist despite maximal conventional ventilation."
        ),
        steps=[
            ScenarioStep(
                id="INITIATE_VV_ECMO",
                title="Initiate VV ECMO",
                instruction=(
                    "In <b>Circulation → Extracorporeal support</b>, start <b>VV ECMO</b>. "
                    "Target a circuit blood flow of at least <b>3.0 L/min</b> and sweep gas of at least <b>2.0 L/min</b> "
                    "at 100% sweep FiO₂.<br><br>"
                    "<i>Consider systemic heparinization at <b>50-100 U/kg</b> in Drugs "
                    "if there is no bleeding contraindication.</i>"
                ),
                check_requirements=_require_vv_started,
                target_tab="Circulation",
            ),
            ScenarioStep(
                id="STABILIZE_VV_ECMO",
                title="Transition to lung-rest ventilation and stabilize",
                instruction=lambda engine: (
                    "Titrate <b>blood flow</b> (watch inline <b>Pre-O₂ SvO₂</b> for recirculation) and <b>sweep gas</b> "
                    "to <b>SpO₂ ≥ 88%</b>, using low-dose <b>norepinephrine</b> if needed for <b>MAP ≥ 65 mmHg</b>.<br><br>"
                    "Switch the ventilator in <b>Machine</b> to <b>lung-rest settings</b>: <b>RR ≤ 12/min</b>, "
                    f"<b>Vt ≤ {_vv_lung_rest_max_vt_ml(engine):.0f} mL</b> (~4–4.5 mL/kg predicted body weight, or low driving pressure), "
                    "PEEP ~10 cmH₂O, and FiO₂ ≤ 50% as tolerated."
                ),
                check_requirements=require_all(
                    _require_vv_active,
                    _require_lung_rest,
                    require_oxygenation(88.0),
                    require_map_at_least(65.0),
                    require_tracheal_ventilation,
                ),
                target_tab="Circulation",
            ),
            ScenarioStep(
                id="CONFIRM_VV_ABG",
                title="Confirm CO₂ clearance by ABG",
                instruction=(
                    "Draw an <b>arterial blood gas</b> in <b>Exam & labs</b> and confirm <b>PaCO₂ ≤ 50 mmHg</b>; "
                    "adjust sweep gas gradually and recheck if elevated.<br><br>"
                    "<i>On lung-rest ventilation, EtCO₂ underestimates PaCO₂. Avoid dropping PaCO₂ by more than "
                    "50% rapidly, which increases intracranial hemorrhage risk.</i>"
                ),
                check_requirements=require_all(
                    _require_vv_active,
                    _require_vv_abg_confirmed,
                    require_oxygenation(88.0),
                    require_map_at_least(65.0),
                    require_tracheal_ventilation,
                ),
                target_tab="Labs",
            ),
        ],
        outcomes=(
            CaseOutcome(
                "vv_started",
                "VV ECMO initiated",
                lambda engine: _require_vv_started(engine)[0],
                "Initiate venovenous ECMO with adequate circuit flow and sweep gas for refractory ARDS hypoxemia.",
                milestone=True,
            ),
            CaseOutcome(
                "lung_rest",
                "Transitioned to ultra-protective lung-rest ventilation",
                lambda engine: _require_vv_active(engine)[0] and _require_lung_rest(engine)[0],
                "Reduce tidal volume/driving pressure and respiratory rate to ultra-protective lung-rest settings once on VV ECMO.",
                milestone=True,
            ),
            CaseOutcome(
                "oxygenation",
                "Systemic oxygenation restored (SpO₂ ≥ 88%)",
                lambda engine: engine.state.sao2 >= 88.0,
                "Titrate VV ECMO blood flow and sweep FiO₂ until arterial saturation reaches at least 88% (typically 85-88%).",
            ),
            CaseOutcome(
                "decarboxylation",
                "CO₂ clearance confirmed by ABG",
                lambda engine: (
                    bool(engine.actions.since_case(ACTION_EXTRACORPOREAL, labels=("start_vv_ecmo",)))
                    and _require_vv_abg_confirmed(engine)[0]
                    and engine.resp.state.pa_co2_37 <= 50.0
                ),
                "Verify PaCO₂ ≤ 50 mmHg on an arterial blood gas and titrate sweep gas gradually to avoid rapid PaCO₂ shifts.",
            ),
            CaseOutcome(
                "stability",
                "Oxygenation and circulation stable",
                _vv_stable,
                "Maintain hemodynamic and respiratory stability on VV ECMO.",
            ),
        ),
    )


# ---------------------------------------------------------------------------
# 2. Peripheral VA ECMO differential hypoxia (Harlequin / North-South syndrome)
# ---------------------------------------------------------------------------


def _prepare_va_ecmo_harlequin(engine) -> None:
    """Peripheral femoral VA ECMO with recovering LV and hypoxic lungs on low-FiO₂ ventilation."""
    engine.config.arterial_line_enabled = True
    engine.set_vent_power(True)
    pbw = engine.patient.predicted_body_weight()
    init_vt_l = round(max(0.26, min(0.50, 0.0055 * pbw)), 2)
    engine.set_vent_settings(mode="VCV", rr=10.0, vt=init_vt_l, peep=5.0, ie="1:2")
    equilibrate_maintenance_fio2(engine, target_fio2=0.24, min_air_l_min=3.5, air_vo2_factor=12.0)
    engine.set_ards_shunt(0.66)
    va_flow = round(max(1.8, min(3.8, 0.55 * engine.hemo.base_co_l_min)), 2)
    engine.start_va_ecmo(
        blood_flow_l_min=va_flow,
        sweep_gas_l_min=4.0,
        sweep_fio2=1.0,
        cannulation="peripheral_fem",
        prime_volume_ml=0.0,
    )
    preroll_scenario(engine, 120.0, dt=2.0, settle_s=15.0, sample_interval_s=5.0)


def _require_differential_abg(engine) -> tuple[bool, str]:
    upper = _latest_blood_gas(engine, since=0.0, sites=("right_radial", "arterial"))
    lower = _latest_blood_gas(engine, since=0.0, sites=("femoral",))
    msgs = []
    if upper is None:
        msgs.append("Draw a right-radial blood gas in Exam & labs")
    if lower is None:
        msgs.append("Draw a femoral blood gas in Exam & labs")
    if msgs:
        return False, join_messages(msgs)
    assert upper is not None and lower is not None
    if max(upper.ready_at, lower.ready_at) > engine.state.time + 1e-6:
        return False, "Wait for the right-radial and femoral blood gas results in Exam & labs"
    return True, ""


def _harlequin_escalated(engine) -> bool:
    """Whether Harlequin differential hypoxia has been bypassed via VV ECMO or central VA/CPB."""
    ec = engine.extracorporeal
    flow = ec.state.blood_flow_l_min
    sweep = ec.state.sweep_gas_l_min
    if not math.isfinite(flow) or flow < 2.0 or not math.isfinite(sweep) or sweep < 1.0:
        return False
    if ec.is_vv:
        return True
    return ec.is_arterial_support and (ec.is_cpb or ec.state.cannulation == CannulationType.CENTRAL)


def _require_upper_oxygenation(engine) -> tuple[bool, str]:
    msgs = []
    escalated = _harlequin_escalated(engine)
    fio2_ok = escalated or engine.circuit.composition.fio2 >= 0.80
    if not fio2_ok:
        msgs.append(f"FiO₂: {format_unmet_int(engine.circuit.composition.fio2 * 100.0, low=80)}%/80%+")
    spo2_ok, spo2_msg = require_oxygenation(92.0)(engine)
    if not spo2_ok:
        nonpulsatile_va = (
            not engine.state.cardiac_arrest
            and not engine.hemo.compressions
            and is_arterial_mechanical_perfusing(engine)
            and not engine.state.spo2_signal_valid
        )
        if nonpulsatile_va:
            # High retrograde VA flow can close the aortic valve and flatten the pleth;
            # confirm upper-body oxygenation via a resulted post-adjustment right-radial ABG.
            latest_rad = _latest_blood_gas(engine, since=0.0, sites=("right_radial", "arterial"))
            if latest_rad is not None and latest_rad.ready_at <= engine.state.time + 1e-6 and latest_rad.sao2 >= 92.0 and engine.state.upper_sao2 >= 92.0:
                spo2_ok = True
            elif latest_rad is not None and latest_rad.ready_at > engine.state.time + 1e-6:
                msgs.append("Wait for the confirmatory right-radial ABG in Exam & labs")
            else:
                msgs.append("Confirm upper-body oxygenation with a right-radial ABG in Exam & labs (nonpulsatile SpO₂)")
        else:
            msgs.append(spo2_msg)
    return not msgs, join_messages(msgs)


def _require_harlequin_ventilation(engine) -> tuple[bool, str]:
    if full_cpb_bypass(engine):
        return True, ""
    return require_tracheal_ventilation(engine)


def _va_harlequin_stable(engine) -> bool:
    state = engine.state
    perfused = engine.spontaneous_circulation or is_arterial_mechanical_perfusing(engine)
    return not state.cardiac_arrest and not engine.hemo.compressions and perfused and state.upper_sao2 >= 92.0 and state.map >= 65.0


def create_va_ecmo_harlequin() -> Scenario:
    return Scenario(
        id="va_ecmo_harlequin",
        name="VA ECMO differential hypoxia",
        setup_engine=_prepare_va_ecmo_harlequin,
        briefing=(
            "A patient on peripheral femoral VA ECMO has a recovering left ventricle with "
            "severe pulmonary edema/ARDS on low FiO₂ ventilation. Right-hand pulse oximetry is falling "
            "despite high ECMO oxygenator output."
        ),
        steps=[
            ScenarioStep(
                id="CONFIRM_HARLEQUIN",
                title="Confirm differential hypoxia",
                instruction=(
                    "On peripheral femoral VA ECMO, poorly oxygenated blood ejected by the native LV perfuses "
                    "the coronaries, brain, and right arm whenever the lungs fail. Open <b>Exam & labs</b> to "
                    "check <b>Pulse & skin</b> for differential cyanosis and draw paired <b>Right radial</b> "
                    "and <b>Femoral</b> blood gases to confirm the north-south oxygenation gradient."
                ),
                check_requirements=_require_differential_abg,
                target_tab="Labs",
            ),
            ScenarioStep(
                id="CORRECT_HARLEQUIN",
                title="Restore upper-body oxygenation",
                instruction=lambda engine: (
                    "In <b>Machine</b>, set <b>100% O₂</b>, raise <b>PEEP</b> to 10-14 cmH₂O, and increase tidal volume "
                    f"to ~{round(7.0 * engine.patient.predicted_body_weight() / 10.0) * 10:.0f} mL (6-8 mL/kg predicted body weight). "
                    "In <b>Circulation</b>, raise <b>VA ECMO blood flow</b> cautiously (toward <b>5.0 L/min</b>) "
                    "until right-hand <b>SpO₂ ≥ 92%</b>.<br><br>"
                    "<i>Higher femoral VA flow raises LV afterload and can close the aortic valve (check "
                    "<b>Heart & echo</b> in Exam & labs; if the pleth flattens, confirm with a <b>Right radial</b> ABG). "
                    "Refractory cases require V-AV ECMO, axillary/central cannulation, or conversion to VV ECMO.</i>"
                ),
                check_requirements=require_all(
                    _require_upper_oxygenation,
                    lambda engine: _ecmo_perfused_map(engine, 65.0),
                    _require_harlequin_ventilation,
                ),
                target_tab="Machine",
            ),
        ],
        outcomes=(
            CaseOutcome(
                "differential_abg",
                "Differential blood gases compared",
                lambda engine: _require_differential_abg(engine)[0],
                "Compare right-radial (upper-body) and femoral (lower-body) blood gases to diagnose Harlequin syndrome.",
                milestone=True,
            ),
            CaseOutcome(
                "lung_optimized",
                "Native lung oxygenation optimized",
                lambda engine: (
                    (
                        require_tracheal_ventilation(engine)[0]
                        and ventilator_delivers_positive_pressure(engine)
                        and (engine.circuit.composition.fio2 >= 0.80 or engine.state.upper_sao2 >= 94.0)
                    )
                    or (
                        (_harlequin_escalated(engine) or full_cpb_bypass(engine))
                        and engine.state.upper_sao2 >= 92.0
                        and _require_harlequin_ventilation(engine)[0]
                    )
                ),
                "Increase ventilator FiO₂ and PEEP so native LV ejection carries oxygenated blood to the arch.",
            ),
            CaseOutcome(
                "upper_sao2",
                "Upper-body oxygenation restored",
                lambda engine: engine.state.upper_sao2 >= 92.0,
                "Restore right-radial (cerebral and coronary) saturation to at least 92%.",
            ),
            CaseOutcome(
                "stability",
                "Oxygenation and circulation stable",
                _va_harlequin_stable,
                "Maintain systemic perfusion and upper-body oxygenation on VA ECMO.",
            ),
        ),
    )


# ---------------------------------------------------------------------------
# 3. Cardiopulmonary bypass rewarming and weaning
# ---------------------------------------------------------------------------


def _prepare_cpb_weaning(engine) -> None:
    """Mid-case mildly hypothermic CPB with aortic cross-clamp, cardioplegic arrest, and full heparinization."""
    engine.config.arterial_line_enabled = True
    engine.set_fgf(1.0, 1.0, 0.0)
    engine.give_drug_bolus("heparin", 300.0 * engine.patient.weight)
    extra_kg = max(0.0, engine.patient.weight - 70.0)
    cpb_flow = round(max(4.5, min(6.0, 4.5 + 0.015 * extra_kg)), 1)
    water_target = round(max(28.0, 31.5 - 0.03 * extra_kg), 1)
    preroll_s = min(360.0, 240.0 + 1.0 * extra_kg)
    engine.start_cpb(
        blood_flow_l_min=cpb_flow,
        sweep_gas_l_min=3.0,
        sweep_fio2=0.80,
        prime_volume_ml=1400.0,
        initial_reservoir_ml=800.0,
        heater_cooler_on=True,
        water_target_c=water_target,
        bypass_alarm_mode=True,
    )
    engine.give_cardioplegia("buckberg", route="antegrade", phase="induction")
    engine.set_vent_power(False)
    preroll_scenario(engine, preroll_s, dt=2.0, settle_s=10.0, sample_interval_s=5.0)


def _require_rewarm_unclamp(engine) -> tuple[bool, str]:
    st = engine.extracorporeal.state
    msgs = []
    if engine.extracorporeal.is_cpb:
        if not st.heater_cooler_on or not math.isfinite(st.water_target_c) or st.water_target_c < 36.5:
            msgs.append("Set CPB heater-cooler to 37 °C")
        if st.aortic_cross_clamp:
            msgs.append("Release the aortic cross-clamp")
        if st.cardioplegia_arrest:
            if st.cardioplegia_active_infusion or engine.extracorporeal.cardioplegia.manual_arrest_hold:
                msgs.append("Stop cardioplegia arrest")
            elif not st.aortic_cross_clamp:
                msgs.append("Wait for cardioplegia washout")
        elif not st.aortic_cross_clamp:
            rhythm = engine.hemo.rhythm_type
            if rhythm in (RhythmType.VFIB, RhythmType.VTACH):
                msgs.append("Defibrillate reperfusion VF/VT to restore organized rhythm")
            elif rhythm == RhythmType.ASYSTOLE and not engine.hemo.state.paced_capture:
                msgs.append("Restore organized rhythm (pace or treat asystole)")
    temp_c = engine.state.temp_c
    if not math.isfinite(temp_c) or temp_c < 36.0:
        shown_temp = format_unmet_float(temp_c, low=36.0)
        msgs.append(f"Core temperature: {shown_temp}/36.0+ °C")
    return not msgs, join_messages(msgs)


def _require_ventilate_and_fill(engine) -> tuple[bool, str]:
    msgs = []
    if not ventilator_delivers_positive_pressure(engine):
        msgs.append("Restart mechanical ventilation")
    fio2 = engine.circuit.composition.fio2
    if not math.isfinite(fio2) or fio2 < 0.70:
        msgs.append(f"FiO₂: {format_unmet_int(fio2 * 100.0, low=70)}%/70%+")
    if engine.extracorporeal.is_cpb:
        st = engine.extracorporeal.state
        if not math.isfinite(st.venous_clamp_open) or st.venous_clamp_open > 0.25:
            msgs.append("Clamp the CPB venous line (≤25% open) to fill the heart")
        if not math.isfinite(st.blood_flow_l_min) or st.blood_flow_l_min > 2.5:
            shown_flow = format_unmet_float(st.blood_flow_l_min, high=2.5)
            msgs.append(f"Reduce blood flow: {shown_flow}/≤2.5 L/min")
    raw_pp = engine.state.art_sbp - engine.state.art_dbp
    pulse_pressure = max(0.0, raw_pp) if math.isfinite(raw_pp) else math.nan
    if not math.isfinite(pulse_pressure) or pulse_pressure < 25.0:
        shown_pp = format_unmet_int(pulse_pressure, low=25.0)
        msgs.append(f"ART pulse pressure: {shown_pp}/25+ mmHg (fill the heart)")
    etco2_ok, etco2_msg = require_etco2_above(20.0)(engine)
    if not etco2_ok:
        msgs.append(etco2_msg)
    return not msgs, join_messages(msgs)


def _cpb_unclamped_before_stop(engine) -> bool:
    """Return whether the aortic cross-clamp was released before the latest CPB stop."""
    active_cpb = True
    clamped = True
    unclamped_cleanly = False
    for record in engine.actions.since_case(ACTION_EXTRACORPOREAL):
        if record.label == "start_cpb":
            if not active_cpb:
                clamped = False
            active_cpb = True
        elif record.label == "cross_clamp_off":
            clamped = False
        elif record.label in ("cross_clamp_on", "cardioplegia_on") or (
            record.label.startswith("cardioplegia_")
            and record.label not in ("cardioplegia_off", "cardioplegia_stop")
        ):
            clamped = True
        elif record.label == "stop":
            unclamped_cleanly = not clamped
            active_cpb = False
    return unclamped_cleanly


def _cpb_separated_cleanly(engine) -> bool:
    """Return whether CPB was stopped after unclamping with adequate recovered native ejection."""
    if engine.extracorporeal.is_active or not _cpb_unclamped_before_stop(engine):
        return False
    if not engine.spontaneous_circulation or engine.state.cardiac_arrest or engine.hemo.compressions:
        return False
    pp = engine.state.art_sbp - engine.state.art_dbp
    return (
        math.isfinite(pp)
        and pp >= 20.0
        and math.isfinite(engine.state.intrinsic_co)
        and engine.state.intrinsic_co >= 2.0
    )


def _require_separated(engine) -> tuple[bool, str]:
    msgs = []
    if engine.extracorporeal.is_active:
        msgs.append("Stop cardiopulmonary bypass")
    if engine.extracorporeal.state.bypass_alarm_mode:
        msgs.append("Turn off bypass alarm mode")
    if not engine.extracorporeal.is_active and not _cpb_separated_cleanly(engine):
        msgs.append("Release the cross-clamp and confirm native cardiac recovery before separating")
    return not msgs, join_messages(msgs)


def create_cpb_weaning() -> Scenario:
    return Scenario(
        id="cpb_weaning",
        name="CPB rewarming and weaning",
        setup_engine=_prepare_cpb_weaning,
        briefing=(
            "Cardiac repair is finishing on mildly hypothermic cardiopulmonary bypass (fully heparinized at 300 U/kg) "
            "with aortic cross-clamp and cardioplegic arrest. Rewarm the patient, release the cross-clamp, resume "
            "ventilation, refill the heart, and separate cleanly from bypass."
        ),
        steps=[
            ScenarioStep(
                id="REWARM_AND_UNCLAMP",
                title="Rewarm and release cross-clamp",
                instruction=(
                    "In <b>Circulation → Extracorporeal support</b>, set the heater-cooler to <b>37.0 °C</b> "
                    "and <b>release the aortic cross-clamp</b> until organized rhythm returns and core temperature "
                    "reaches <b>≥ 36.0 °C</b>.<br><br>"
                    "<i>Avoid exceeding 37 °C arterial outlet temperature. Check ABG (K⁺, Ca²⁺, Hb, pH), confirm "
                    "pacing/defibrillation readiness, and assess de-airing and ventricles on <b>Heart & echo</b> (Exam & labs).</i>"
                ),
                check_requirements=_require_rewarm_unclamp,
                target_tab="Circulation",
            ),
            ScenarioStep(
                id="VENTILATE_AND_FILL",
                title="Resume ventilation and fill the heart",
                instruction=(
                    "In <b>Machine</b>, set <b>100% O₂</b>, recruit the lungs, and <b>start the ventilator</b>.<br><br>"
                    "In <b>Circulation → Extracorporeal support</b>, step <b>Blood flow</b> down toward <b>2.0 L/min</b> "
                    "and restrict the <b>venous line (0-10% open)</b> while watching reservoir volume until "
                    "<b>pulse pressure ≥ 25 mmHg</b> and <b>EtCO₂ > 20 mmHg</b>."
                ),
                check_requirements=_require_ventilate_and_fill,
                target_tab="Machine",
            ),
            ScenarioStep(
                id="SEPARATE_FROM_CPB",
                title="Separate from bypass",
                instruction=(
                    "Turn off <b>bypass alarm mode</b> and select <b>Stop support</b> in <b>Circulation</b>. "
                    "Support <b>MAP ≥ 65 mmHg</b>, <b>SpO₂ ≥ 92%</b>, and <b>EtCO₂ > 25 mmHg</b> with norepinephrine "
                    "or inotropes (epinephrine, dobutamine, milrinone) guided by <b>Heart & echo</b> (Exam & labs).<br><br>"
                    "<i>Confirm cardiotomy pump suckers are off before giving protamine.</i>"
                ),
                check_requirements=require_all(
                    _require_separated,
                    require_map_at_least(65.0),
                    require_oxygenation(92.0),
                    require_etco2_above(25.0),
                    require_tracheal_ventilation,
                ),
                target_tab="Circulation",
            ),
        ],
        outcomes=(
            CaseOutcome(
                "rewarmed",
                "Patient rewarmed to normothermia",
                lambda engine: engine.state.temp_c >= 36.0,
                "Rewarm on CPB to at least 36.0 °C before separating from bypass.",
                milestone=True,
            ),
            CaseOutcome(
                "unclamped",
                "Aortic cross-clamp released",
                lambda engine: (
                    bool(engine.actions.since_case(ACTION_EXTRACORPOREAL, labels=("cross_clamp_off",)))
                    or (engine.extracorporeal.is_cpb and not engine.extracorporeal.state.aortic_cross_clamp)
                ),
                "Release the aortic cross-clamp and confirm organized cardiac rhythm before weaning.",
                milestone=True,
            ),
            CaseOutcome(
                "ventilated",
                "Mechanical ventilation resumed",
                tracheal_ventilation_confirmed,
                "Restart mechanical ventilation with oxygen before weaning off CPB.",
            ),
            CaseOutcome(
                "separated",
                "Separated cleanly from CPB",
                _cpb_separated_cleanly,
                "Release the aortic cross-clamp, refill the heart, and stop CPB once native ejection is adequate.",
            ),
            stability_outcome(
                "Maintain post-bypass arterial pressure, oxygenation, and ventilation.",
                min_sao2=92.0,
                when=lambda engine: _cpb_separated_cleanly(engine) and (
                    tracheal_ventilation_confirmed(engine) or not engine.resp.state.apnea
                ),
            ),
        ),
    )


# ---------------------------------------------------------------------------
# 4. Post-CPB protamine reversal and ACT normalization
# ---------------------------------------------------------------------------

# Estimated remaining heparin (~210 U/kg) after a 60-min post-300 U/kg bypass run.
_PROTAMINE_TARGET_MG_KG = 2.1


def _prepare_protamine_reversal(engine) -> None:
    """Recently separated from a 60-min CPB run with ~200 U/kg residual circulating heparin on ~50% air/O₂."""
    engine.config.arterial_line_enabled = True
    engine.set_fgf(1.0, 1.0, 0.0)
    engine.set_vent_power(True)
    circuit = engine.circuit
    circuit.equilibrate(max(0.0, engine.resp._pulmonary_o2_uptake), circuit.composition.fi_agent)
    engine.resp.equilibrate_oxygen(
        circuit.composition.fio2, 1.0, engine.vent.settings.peep, fin2=circuit.composition.fin2,
    )
    engine.give_drug_bolus("heparin", 300.0 * engine.patient.weight)
    # 58 min of nonlinear heparin clearance + 2 min preroll loads the peripheral heparin
    # compartment and leaves ~195-200 U/kg in plasma without stepping 7,000 idle lung substeps.
    heparin_pk = engine.pk["heparin"]
    for _ in range(232):
        heparin_pk.update_nonlinear_clearance()
        heparin_pk.step(15.0, 0.0)
    hep_u_ml = max(0.0, heparin_pk.state.c1 / 1000.0)
    engine.coagulation._arterial_hep_u_ml = hep_u_ml
    engine.coagulation._last_central_hep_u_ml = hep_u_ml
    preroll_scenario(engine, 120.0, dt=5.0, settle_s=10.0, sample_interval_s=10.0)


def _baseline_act_before_protamine(engine) -> bool:
    records = engine.actions.records
    case_start = engine.actions._case_start_index
    first_prot_idx: int | None = None
    first_prot_time = float("inf")
    for idx in range(case_start, len(records)):
        r = records[idx]
        if r.action in (ACTION_DRUG_BOLUS, ACTION_INFUSION_RATE) and r.label == "protamine" and r.amount > 0.0:
            first_prot_idx = idx
            first_prot_time = r.time
            break
    paired = ordered_action_samples(engine, ACTION_ACT, engine.acts)
    for act_idx, sample in paired:
        if first_prot_idx is not None:
            if act_idx >= 0 and act_idx >= first_prot_idx:
                continue
            if sample.ready_at > first_prot_time + 1e-6:
                continue
        if sample.ready_at <= engine.state.time + 1e-6:
            return True
    return False


def _require_initial_act(engine) -> tuple[bool, str]:
    if not engine.acts:
        return False, "Measure baseline ACT in Exam & labs"
    if any(sample.ready_at <= engine.state.time + 1e-6 for sample in engine.acts):
        return True, ""
    return False, "Wait for the baseline ACT result in Exam & labs"


def _reverse_heparin_instruction(engine) -> str:
    weight = engine.patient.weight
    est_mg = int(display_int(_PROTAMINE_TARGET_MG_KG * weight))
    return (
        "First confirm <b>cardiotomy pump suckers are OFF</b> to prevent circuit thrombosis.<br><br>"
        f"In <b>Drugs → Protamine</b>, give a slow <b>10-25 mg test dose</b>, then infuse roughly "
        f"<b>{est_mg} mg</b> total slowly (<b>15-25 mg/min</b> over 10-15 min) while keeping "
        "<b>MAP ≥ 65 mmHg</b>.<br><br>"
        "<i>Slow infusion avoids Type I vasodilation; watch for Type II anaphylactoid or Type III "
        "pulmonary hypertensive reactions during the test dose.</i>"
    )


def _require_protamine_delivered(engine) -> tuple[bool, str]:
    target_mg = _PROTAMINE_TARGET_MG_KG * engine.patient.weight
    given_mg = engine.coagulation.cumulative_protamine_mg
    if given_mg >= target_mg - 1.0 or (given_mg > 0.0 and _require_post_protamine_act(engine)[0]):
        return True, ""
    shown_target = int(display_int(target_mg))
    if given_mg > 0.0:
        shown_given = format_unmet_int(given_mg, low=shown_target)
        return False, f"Protamine delivered: {shown_given}/{shown_target} mg"
    return False, f"Start slow protamine infusion in Drugs (target ~{shown_target} mg)"


def _require_post_protamine_act(engine) -> tuple[bool, str]:
    if infusion_running(engine, "protamine"):
        return False, "Stop the protamine infusion in Drugs before confirming ACT"
    records = engine.actions.records
    case_start = engine.actions._case_start_index
    last_prot_idx: int | None = None
    last_prot_time: float | None = None
    infusion_active = False
    for idx in range(case_start, len(records)):
        r = records[idx]
        if r.action not in (ACTION_DRUG_BOLUS, ACTION_INFUSION_RATE) or r.label != "protamine":
            continue
        if r.action == ACTION_DRUG_BOLUS:
            if r.amount > 0.0:
                last_prot_idx = idx
                last_prot_time = r.time
        elif r.amount > 0.0:
            infusion_active = True
            last_prot_idx = idx
            last_prot_time = r.time
        elif infusion_active:
            infusion_active = False
            last_prot_idx = idx
            last_prot_time = r.time
    if last_prot_time is None or last_prot_idx is None:
        return False, "Administer protamine in Drugs before checking confirmatory ACT"
    paired = ordered_action_samples(engine, ACTION_ACT, engine.acts)
    post_acts = [
        sample
        for act_idx, sample in paired
        if (act_idx > last_prot_idx if act_idx >= 0 else sample.drawn_at >= last_prot_time - 1e-6)
    ]
    if not post_acts:
        return False, "Measure a confirmatory ACT in Exam & labs"
    ready_acts = [sample for sample in post_acts if sample.ready_at <= engine.state.time + 1e-6]
    if not ready_acts:
        return False, "Wait for the confirmatory ACT result in Exam & labs"
    latest = ready_acts[-1]
    if not math.isfinite(latest.act_s) or latest.act_s > 150.0:
        shown_act = format_unmet_int(latest.act_s, high=150.0)
        return (
            False,
            f"Latest measured ACT: {shown_act}/≤150 s; reassess protamine dosing and recheck ACT",
        )
    return True, ""


def create_protamine_reversal() -> Scenario:
    return Scenario(
        id="protamine_reversal",
        name="Post-CPB protamine reversal",
        setup_engine=_prepare_protamine_reversal,
        briefing=(
            "The patient has just separated cleanly from a 60-minute cardiopulmonary bypass run after "
            "300 U/kg heparin. Measure the baseline ACT in Exam & labs, reverse residual heparin slowly with protamine "
            "while avoiding rapid-bolus hypotension, and verify normalization with a repeat ACT."
        ),
        steps=[
            ScenarioStep(
                id="MEASURE_PRE_ACT",
                title="Measure post-CPB ACT",
                instruction=(
                    "Open <b>Exam & labs</b>, select <b>ACT</b>, and wait 60 seconds for the "
                    "result before dosing protamine."
                ),
                check_requirements=_require_initial_act,
                target_tab="Labs",
            ),
            ScenarioStep(
                id="REVERSE_HEPARIN",
                title="Reverse heparin with slow protamine",
                instruction=_reverse_heparin_instruction,
                check_requirements=require_all(
                    _require_protamine_delivered,
                    require_map_at_least(65.0),
                    require_tracheal_ventilation,
                ),
                target_tab="Medications",
            ),
            ScenarioStep(
                id="CONFIRM_REVERSAL_ACT",
                title="Confirm ACT normalization",
                instruction=(
                    "Stop the protamine infusion in <b>Drugs</b>, then draw a confirmatory <b>ACT</b> in "
                    "<b>Exam & labs</b> (3-5 min after completion in clinical practice) and confirm <b>ACT ≤ 150 s</b> "
                    "with <b>MAP ≥ 65 mmHg</b>.<br><br>"
                    "<i>If ACT stays high, distinguish residual heparin from transient protamine excess, "
                    "and watch for heparin rebound over the next 1-4 hours.</i>"
                ),
                check_requirements=require_all(
                    _require_post_protamine_act,
                    require_map_at_least(65.0),
                    require_oxygenation(92.0),
                    require_tracheal_ventilation,
                ),
                target_tab="Labs",
            ),
        ],
        outcomes=(
            CaseOutcome(
                "baseline_act",
                "Post-CPB ACT measured",
                _baseline_act_before_protamine,
                "Measure baseline ACT in Exam & labs before administering protamine.",
                milestone=True,
            ),
            CaseOutcome(
                "heparin_reversed",
                "Circulating heparin neutralized",
                lambda engine: engine.state.heparin_u_ml <= 0.25 and engine.state.act_s <= 150.0,
                "Titrate protamine (~1 mg per 100 U circulating heparin) without excessive overdose.",
            ),
            CaseOutcome(
                "confirmatory_act",
                "ACT normalization confirmed",
                lambda engine: _require_post_protamine_act(engine)[0],
                "Stop protamine and confirm a repeat ACT ≤ 150 s.",
            ),
            stability_outcome(
                "Maintain blood pressure and oxygenation during protamine reversal.",
                when=lambda engine: (
                    engine.coagulation.cumulative_protamine_mg > 0.0
                    or engine.state.heparin_u_ml <= 0.25
                ),
                min_sao2=92.0,
            ),
        ),
    )
