"""Tension pneumothorax, venous air embolism (VAE), and massive PE scenarios."""

import math

from anasim.core.action_log import (
    ACTION_CHEST_DECOMPRESS,
    ACTION_DRUG_BOLUS,
    ACTION_EMBOLISM_TREAT,
    ACTION_EVENT_START,
    ACTION_EXAM,
    ACTION_FGF,
    ACTION_FLUID,
    ACTION_INFUSION_RATE,
    ACTION_LUNG_ISOLATION,
    ACTION_PERICARDIOCENTESIS,
    ACTION_POSITION,
    ACTION_TCI_TARGET,
)
from anasim.core.projection import assisted_positive_pressure
from anasim.core.state import AirwayType

from .base import (
    CaseAction,
    CaseEvent,
    CaseOutcome,
    CrisisPhase,
    Scenario,
    ScenarioStep,
    action_taken_in_case,
    create_observe_step,
    drug_given_since_event,
    effective_sao2,
    equilibrate_maintenance_fio2,
    format_unmet_int,
    full_cpb_bypass,
    has_arterial_ecmo_support,
    is_circulating,
    monitor_value,
    patient_stable,
    preroll_scenario,
    require_ecmo_monitored_map,
    require_ecmo_upper_oxygenation,
    require_map_at_least,
    require_oxygen_flow,
    require_oxygenation,
)


def _setup_n2o_balanced(engine) -> None:
    """Seed ~1.0 total MAC (sevoflurane ~0.55 MAC + 50% N₂O/O₂) so N₂O pleural expansion is active."""
    from anasim.core import projection as projection_core

    engine.set_fgf(1.5, 0.0, 1.5)
    sevo_st = engine.pk_sevo.state
    scale = 0.62
    for attr in ("p_alv", "p_ds", "p_et", "p_art", "p_art_upper", "p_art_lower", "p_ven", "p_vrg", "p_brain", "p_mus", "p_fat", "p_pvf"):
        setattr(sevo_st, attr, getattr(sevo_st, attr) * scale)
    sevo_st.mac *= scale
    engine.set_vaporizer(1.1)
    comp = engine.circuit.composition
    comp.fi_agent = max(0.0, comp.fi_agent * scale)
    fi_agent = comp.fi_agent
    comp.fin2o = 0.50
    comp.fio2 = max(0.21, 0.50 - fi_agent)
    comp.fin2 = max(0.0, 1.0 - comp.fio2 - comp.fin2o - fi_agent)
    p_n2o = 0.46
    n2o_st = engine.pk_n2o.state
    n2o_st.p_alv = n2o_st.p_art = n2o_st.p_art_upper = n2o_st.p_art_lower = p_n2o
    n2o_st.p_ds = comp.fin2o
    n2o_st.p_et = p_n2o
    n2o_st.p_ven = n2o_st.p_vrg = n2o_st.p_brain = n2o_st.p_mus = n2o_st.p_fat = n2o_st.p_pvf = p_n2o
    n2o_st.mac = p_n2o * 100.0 / engine.pk_n2o.mac_at_temp(engine.state.temp_c)
    engine.resp.equilibrate_oxygen(
        comp.fio2,
        1.0,
        engine.vent.settings.peep,
        fin2=comp.fin2,
    )
    engine._tracheal_gas = projection_core.inspired_gas_mixture(engine)
    projection_core.sync_inspired_gas(engine)
    projection_core.sync_inhaled_agents(engine)
    projection_core.sync_state_from_models(engine)
    if engine.etco2_readout.gas_valid:
        engine.etco2_readout.et_gases = (
            engine.state.et_o2,
            engine.state.et_sevo,
            engine.state.et_n2o,
            engine.state.et_mac,
        )


def _setup_embolism_fio2(engine) -> None:
    """Equilibrate maintenance air/O2 at ~45% FiO2 so embolism hypoxemia is visible on SpO2."""
    equilibrate_maintenance_fio2(engine, target_fio2=0.45, min_air_l_min=1.2, air_vo2_factor=4.5)


def _check_embolism_stable(
    engine,
    *,
    event_name: str,
    resolved: bool,
    unresolved_msg: str,
    obstruction: float,
    max_obstruction: float,
    obstruction_msg: str,
    min_etco2: float,
) -> tuple[bool, str]:
    if not resolved:
        return False, unresolved_msg
    missing = []
    arterial_support = has_arterial_ecmo_support(engine)
    if not arterial_support and (not math.isfinite(obstruction) or obstruction >= max_obstruction):
        missing.append(obstruction_msg)
    if not full_cpb_bypass(engine):
        airway_ok, airway_msg = _ventilated_airway(engine)
        if not airway_ok:
            missing.append(airway_msg)
    map_ok, map_msg = _require_monitored_map_ecmo(engine, 65.0)
    if not map_ok:
        missing.append(map_msg)
    if arterial_support and not engine.state.spo2_signal_valid:
        abg_ok, abg_msg = require_ecmo_upper_oxygenation(engine, 92.0, event_name=event_name)
        if not abg_ok:
            missing.append(abg_msg)
    else:
        spo2_ok, spo2_msg = require_oxygenation(92.0)(engine)
        if not spo2_ok:
            missing.append(spo2_msg)
    if not arterial_support:
        if not engine.state.etco2_signal_valid:
            missing.append("Awaiting exhaled CO₂")
        else:
            etco2 = monitor_value(engine, "etco2")
            if not math.isfinite(etco2) or etco2 < min_etco2:
                missing.append(f"EtCO₂: {format_unmet_int(etco2, low=min_etco2)}/{min_etco2:.0f}+ mmHg")
    eff_sao2 = effective_sao2(engine)
    if not missing and not (
        is_circulating(engine, allow_va_ecmo=True)
        and math.isfinite(eff_sao2)
        and eff_sao2 >= 92.0
        and math.isfinite(engine.state.map)
        and engine.state.map >= 65.0
    ):
        missing.append("Reassess oxygenation and perfusion")
    return not missing, "; ".join(missing)


def _ventilated_airway(engine) -> tuple[bool, str]:
    s = engine.state
    if s.airway_mode not in (AirwayType.ETT, AirwayType.SGA, AirwayType.FONA) or s.esophageal_intubation:
        return False, "Maintain a patent airway (ETT, SGA, or eFONA)"
    if not assisted_positive_pressure(engine):
        return False, "Maintain ventilation"
    return True, ""


def _require_monitored_map_ecmo(engine, threshold: float = 65.0) -> tuple[bool, str]:
    if not has_arterial_ecmo_support(engine):
        return require_map_at_least(threshold)(engine)
    return require_ecmo_monitored_map(engine, threshold)


def _ptx_decompressed(engine) -> bool:
    return (
        action_taken_in_case(engine, ACTION_EVENT_START, "pneumothorax")
        and engine.pneumothorax.decompressed
        and bool(engine.actions.since_event("pneumothorax", ACTION_CHEST_DECOMPRESS))
    )


def _pressor_used(engine, event_name: str) -> bool:
    return drug_given_since_event(
        engine,
        event_name,
        bolus_labels=("nore", "epi", "phenyl", "ephedrine", "vaso"),
        infusion_labels=("nore", "epi", "phenyl", "vaso"),
    )


def create_tension_pneumothorax() -> Scenario:
    baseline_ppeak = 18.0
    baseline_map = 80.0
    phase = CrisisPhase()

    def prepare(engine) -> None:
        nonlocal baseline_ppeak, baseline_map
        phase.reset()
        _setup_n2o_balanced(engine)
        baseline_ppeak = float(engine.state.paw_peak)
        baseline_map = float(engine.state.map)

    def start_ptx(engine) -> None:
        phase.mark_started()
        engine.start_pneumothorax(severity=0.95, initial_volume_l=0.75)

    def ptx_apparent(engine) -> bool:
        return phase.started and (
            engine.pneumothorax.pleural_pressure_mmhg >= 6.5
            and (
                engine.state.paw_peak >= baseline_ppeak + 6.0
                or engine.state.map < baseline_map - 10.0
            )
        )

    def check_decompressed(engine) -> tuple[bool, str]:
        met = _ptx_decompressed(engine)
        return met, "" if met else "Perform Chest decompression (PTX) under Circulation → Crisis procedures"

    def check_ptx_stable(engine) -> tuple[bool, str]:
        if not _ptx_decompressed(engine):
            return False, "Decompress pneumothorax first"
        missing = []
        pp_val = engine.pneumothorax.pleural_pressure_mmhg
        if not math.isfinite(pp_val) or pp_val >= 2.5:
            missing.append("Allow pleural pressure and airway pressures to decompress")
        for check in (_ventilated_airway, require_map_at_least(65.0), require_oxygenation(94.0)):
            ok, msg = check(engine)
            if not ok:
                missing.append(msg)
        if not missing and not patient_stable(engine):
            missing.append("Reassess oxygenation and perfusion")
        return not missing, "; ".join(missing)

    return Scenario(
        id="tension_pneumothorax",
        name="Tension pneumothorax",
        briefing=(
            "General anesthesia is established on VCV (PEEP 5 cmH₂O) with sevoflurane and 50% N₂O/O₂ "
            "for orthopedic trauma surgery after right subclavian central line placement. "
            "Monitor airway pressures, oxygenation, and hemodynamics."
        ),
        setup_engine=prepare,
        events=(
            CaseEvent(
                id="ptx_onset",
                at=10.0,
                cue="",
                apply=start_ptx,
            ),
            CaseEvent(
                id="ptx_cue",
                at=10.0,
                when=ptx_apparent,
                cue=(
                    "Peak and plateau airway pressures are climbing sharply with a narrow Ppeak-Pplat gap, "
                    "and blood pressure is falling."
                ),
                apply=phase.mark_visible,
            ),
        ),
        steps=[
            create_observe_step(
                "pneumothorax",
                check=lambda e: (phase.visible or _ptx_decompressed(e), ""),
            ),
            ScenarioStep(
                id="STOP_N2O_100_O2",
                title="Stop N₂O and switch to 100% O₂",
                instruction=(
                    "Climbing peak and plateau pressures with hypotension suggest <b>tension pneumothorax</b> — "
                    "check <b>Chest</b> and <b>Heart & echo</b> in Exam & labs to rule out mainstem "
                    "intubation or bronchospasm. Turn <b>N₂O and air to 0 L/min</b> and set <b>O₂ ≥ 6 L/min</b> immediately.<br><br>"
                    "<i>N₂O expands pleural air rapidly. Lower PEEP and inspiratory pressures while preparing decompression.</i>"
                ),
                check_requirements=require_oxygen_flow(6.0),
                target_tab="Machine",
            ),
            ScenarioStep(
                id="DECOMPRESS_PTX",
                title="Decompress the chest immediately",
                instruction=(
                    "Open <b>Circulation → Crisis procedures</b> and perform <b>Chest decompression (PTX)</b>.<br><br>"
                    "<i>Decompress adults at the 4th-5th intercostal space (anterior-to-midaxillary line) or 2nd ICS "
                    "midclavicular line, then place a chest tube. Relieving pleural tension restores venous return rapidly.</i>"
                ),
                check_requirements=check_decompressed,
                target_tab="Circulation",
            ),
            ScenarioStep(
                id="STABILIZE_PTX",
                title="Confirm hemodynamic and airway recovery",
                instruction=(
                    "Confirm falling airway pressures as the pleural space vents, with recovery of "
                    "<b>MAP ≥ 65 mmHg</b> and <b>SpO₂ ≥ 94%</b>. Support blood pressure with fluids or a vasopressor if needed."
                ),
                check_requirements=check_ptx_stable,
            ),
        ],
        outcomes=(
            CaseOutcome(
                id="stopped_n2o",
                label="Discontinued N₂O and delivered 100% O₂",
                check=lambda e: (
                    action_taken_in_case(e, ACTION_EVENT_START, "pneumothorax")
                    and require_oxygen_flow(6.0)(e)[0]
                ),
                review="Stop N₂O immediately when pneumothorax is suspected because N₂O rapidly expands closed gas spaces.",
                milestone=True,
            ),
            CaseOutcome(
                id="decompressed",
                label="Decompressed tension pneumothorax",
                check=_ptx_decompressed,
                review="Perform immediate needle or tube thoracostomy decompression to relieve mediastinal shift and vena caval compression.",
                milestone=True,
            ),
            CaseOutcome(
                id="stabilized",
                label="Restored hemodynamics and oxygenation (MAP ≥ 65, SpO₂ ≥ 94%)",
                check=lambda e: (
                    _ptx_decompressed(e)
                    and e.pneumothorax.pleural_pressure_mmhg < 3.0
                    and _ventilated_airway(e)[0]
                    and patient_stable(e)
                ),
                review="Verify recovery of MAP, SpO₂, and airway pressures after decompression.",
            ),
        ),
    )


def _vae_aspirated(engine) -> bool:
    return bool(engine.actions.since_event("venous_air_embolism", ACTION_EMBOLISM_TREAT, labels=("vae_aspirate",)))


def _vae_stopped(engine) -> bool:
    return action_taken_in_case(engine, ACTION_EVENT_START, "venous_air_embolism") and not engine.embolism.vae_active


def create_venous_air_embolism() -> Scenario:
    phase = CrisisPhase()

    def prepare(engine) -> None:
        phase.reset()
        _setup_embolism_fio2(engine)

    def start_vae(engine) -> None:
        phase.mark_started()
        engine.start_venous_air_embolism(rate_ml_min=95.0, initial_bolus_ml=25.0)

    def vae_apparent(engine) -> bool:
        return phase.started and engine.embolism.vae_obstruction >= 0.30

    def check_source_stopped(engine) -> tuple[bool, str]:
        met = _vae_stopped(engine)
        return met, "" if met else "Use case action 'Alert surgeon: flood field & lower head'"

    def check_aspirate_support(engine) -> tuple[bool, str]:
        met = _vae_aspirated(engine)
        return met, "" if met else "Aspirate CVC air under Circulation → Crisis procedures"

    def check_vae_stable(engine) -> tuple[bool, str]:
        return _check_embolism_stable(
            engine,
            event_name="venous_air_embolism",
            resolved=_vae_stopped(engine),
            unresolved_msg="Stop surgical air entrainment first",
            obstruction=engine.embolism.vae_obstruction,
            max_obstruction=0.16,
            obstruction_msg="Continue 100% O₂ and circulatory support while intravascular air clears",
            min_etco2=26.0,
        )

    def _vae_o2_after_onset(engine) -> bool:
        return (
            action_taken_in_case(engine, ACTION_EVENT_START, "venous_air_embolism")
            and bool(engine.actions.since_event("venous_air_embolism", ACTION_FGF))
            and require_oxygen_flow(8.0)(engine)[0]
        )

    return Scenario(
        id="venous_air_embolism",
        name="Venous air embolism (VAE)",
        briefing=(
            "Posterior fossa craniotomy in the sitting position under sevoflurane with air/O₂ (FiO₂ ~45%, no N₂O). "
            "Precordial Doppler and a right-atrial multiorifice central venous catheter are in place."
        ),
        setup_engine=prepare,
        events=(
            CaseEvent(
                id="vae_onset",
                at=10.0,
                cue="",
                apply=start_vae,
            ),
            CaseEvent(
                id="vae_cue",
                at=10.0,
                when=vae_apparent,
                cue=(
                    "Precordial Doppler develops a loud turbulent 'washing-machine' roar. "
                    "EtCO₂ plunges abruptly while arterial blood pressure falls."
                ),
                apply=phase.mark_visible,
            ),
        ),
        actions=(
            CaseAction(
                id="flood_field_lower_head",
                label="Alert surgeon: flood field & lower head",
                completed_label="Surgeon flooded field & lowered head",
                available=lambda e: e.embolism.vae_active and (
                    phase.visible or vae_apparent(e) or _vae_aspirated(e) or _vae_o2_after_onset(e)
                ),
                apply=lambda e: e.stop_venous_air_embolism(),
            ),
        ),
        steps=[
            create_observe_step(
                "venous_air_embolism",
                check=lambda e: (phase.visible or _vae_stopped(e), ""),
            ),
            ScenarioStep(
                id="O2_100_VAE",
                title="Switch to 100% O₂",
                instruction=(
                    "Abrupt EtCO₂ drop, a turbulent precordial Doppler roar (<b>Exam & labs → Heart & echo</b>), "
                    "and hypotension in the sitting position indicate <b>venous air embolism (VAE)</b>. "
                    "Turn <b>air (and any N₂O) to 0 L/min</b> and set <b>O₂ ≥ 8 L/min</b> immediately.<br><br>"
                    "<i>100% O₂ speeds nitrogen washout from intravascular air bubbles; N₂O is avoided because it "
                    "rapidly expands air emboli. A 'mill-wheel' murmur is a late esophageal stethoscope finding.</i>"
                ),
                check_requirements=require_oxygen_flow(8.0),
                target_tab="Machine",
            ),
            ScenarioStep(
                id="STOP_ENTRAINMENT",
                title="Stop surgical air entrainment",
                instruction=(
                    "Select <b>Alert surgeon: flood field & lower head</b> so the surgeon floods the field with saline, "
                    "waxes open veins, and lowers the surgical site below heart level.<br><br>"
                    "<i>Brief bilateral jugular compression can help the surgeon locate open dural veins.</i>"
                ),
                check_requirements=check_source_stopped,
            ),
            ScenarioStep(
                id="ASPIRATE_CVC",
                title="Aspirate right-atrial CVC air",
                instruction=(
                    "Open <b>Circulation → Crisis procedures</b> and select <b>CVC air aspiration (VAE)</b> "
                    "to withdraw air from the right atrium.<br><br>"
                    "<i>Left-lateral (Durant) positioning is rarely practical while the head is pinned in a Mayfield frame; "
                    "prioritize field flooding, lowering the site, CVC aspiration, and vasopressor support.</i>"
                ),
                check_requirements=check_aspirate_support,
                target_tab="Circulation",
            ),
            ScenarioStep(
                id="STABILIZE_VAE",
                title="Support perfusion and confirm recovery",
                instruction=(
                    "Start <b>norepinephrine</b> or <b>epinephrine</b> to support RV coronary perfusion "
                    "while 100% O₂ clears residual air, restoring <b>MAP ≥ 65 mmHg</b>, <b>SpO₂ ≥ 92%</b>, and "
                    "<b>EtCO₂ ≥ 26 mmHg</b>."
                ),
                check_requirements=check_vae_stable,
                target_tab="Medications",
            ),
        ],
        outcomes=(
            CaseOutcome(
                id="o2_100",
                label="Delivered 100% O₂ (with air and N₂O off)",
                check=lambda e: (
                    action_taken_in_case(e, ACTION_EVENT_START, "venous_air_embolism")
                    and (phase.visible or vae_apparent(e) or _vae_o2_after_onset(e))
                    and require_oxygen_flow(8.0)(e)[0]
                ),
                review="Deliver 100% O₂ (with air and N₂O off) immediately to accelerate nitrogen washout and prevent bubble expansion.",
                milestone=True,
            ),
            CaseOutcome(
                id="stop_air_entry",
                label="Stopped surgical air entrainment",
                check=_vae_stopped,
                review="Alert the surgeon immediately to flood the field, wax bone edges, and lower the surgical site.",
                milestone=True,
            ),
            CaseOutcome(
                id="aspirate_cvc",
                label="Aspirated right-atrial air via CVC",
                check=_vae_aspirated,
                review="Aspirate air from the right-atrial CVC to relieve RV outflow tract air-lock.",
                milestone=True,
            ),
            CaseOutcome(
                id="pressor_or_durant",
                label="Supported RV perfusion with vasopressors (or Durant positioning)",
                check=lambda e: (
                    action_taken_in_case(e, ACTION_EVENT_START, "venous_air_embolism")
                    and (
                        _pressor_used(e, "venous_air_embolism")
                        or bool(
                            e.actions.since_event(
                                "venous_air_embolism", ACTION_POSITION, labels=("left_lateral",),
                            )
                        )
                        or (
                            _vae_stopped(e)
                            and (
                                has_arterial_ecmo_support(e)
                                or (math.isfinite(e.embolism.vae_obstruction) and e.embolism.vae_obstruction < 0.30)
                            )
                            and is_circulating(e, allow_va_ecmo=True)
                            and math.isfinite(e.state.map)
                            and e.state.map >= 65.0
                        )
                    )
                ),
                review="Support right-ventricular coronary perfusion with norepinephrine or epinephrine (Durant positioning can also be considered when not pinned).",
                milestone=True,
            ),
            CaseOutcome(
                id="stabilized",
                label="Stabilized circulation and oxygenation (MAP ≥ 65, SpO₂ ≥ 92%)",
                check=lambda e: (
                    _vae_stopped(e)
                    and (
                        has_arterial_ecmo_support(e)
                        or (math.isfinite(e.embolism.vae_obstruction) and e.embolism.vae_obstruction < 0.30)
                    )
                    and (full_cpb_bypass(e) or _ventilated_airway(e)[0])
                    and is_circulating(e, allow_va_ecmo=True)
                    and math.isfinite(e.state.map)
                    and e.state.map >= 65.0
                    and math.isfinite(effective_sao2(e))
                    and effective_sao2(e) >= 92.0
                ),
                review="Maintain perfusion and 100% O₂ ventilation until intravascular air clears and EtCO₂ and MAP recover.",
            ),
        ),
    )


def _pe_anticoagulated(engine) -> bool:
    return drug_given_since_event(
        engine,
        "pulmonary_embolism",
        bolus_labels=("heparin",),
        infusion_labels=("heparin",),
    )


def _pe_reperfused(engine) -> bool:
    if not action_taken_in_case(engine, ACTION_EVENT_START, "pulmonary_embolism"):
        return False
    return bool(
        engine.actions.since_event("pulmonary_embolism", ACTION_EMBOLISM_TREAT, labels=("thrombolysis",))
    ) or has_arterial_ecmo_support(engine)


def create_pulmonary_embolism() -> Scenario:
    phase = CrisisPhase()

    def prepare(engine) -> None:
        phase.reset()
        _setup_embolism_fio2(engine)

    def start_pe(engine) -> None:
        phase.mark_started()
        engine.start_pulmonary_embolism(obstruction=0.62)

    def pe_apparent(engine) -> bool:
        return phase.started and engine.embolism.pe_obstruction >= 0.45

    def check_rv_support(engine) -> tuple[bool, str]:
        va_ok = (
            action_taken_in_case(engine, ACTION_EVENT_START, "pulmonary_embolism")
            and has_arterial_ecmo_support(engine)
        )
        met = _pressor_used(engine, "pulmonary_embolism") or va_ok
        return met, "" if met else "Start norepinephrine (or vasopressin/epinephrine, or VA ECMO) for RV perfusion"

    def check_heparin_lysis(engine) -> tuple[bool, str]:
        missing = []
        if not _pe_anticoagulated(engine):
            missing.append("Give IV heparin (~80 U/kg)")
        if not _pe_reperfused(engine):
            missing.append("Initiate VA ECMO (preferred during open surgery) or rescue Thrombolysis (PE)")
        return not missing, "; ".join(missing)

    def check_pe_stable(engine) -> tuple[bool, str]:
        return _check_embolism_stable(
            engine,
            event_name="pulmonary_embolism",
            resolved=_pe_reperfused(engine),
            unresolved_msg="Initiate VA ECMO or rescue thrombolysis",
            obstruction=engine.embolism.pe_obstruction,
            max_obstruction=0.30,
            obstruction_msg="Continue support while pulmonary embolism obstruction resolves",
            min_etco2=24.0,
        )

    return Scenario(
        id="pulmonary_embolism",
        name="Massive pulmonary embolism (PE)",
        briefing=(
            "Total knee arthroplasty under general anesthesia (TIVA, FiO₂ ~45%). "
            "The thigh tourniquet is about to be deflated; monitor EtCO₂, SpO₂, and blood pressure."
        ),
        setup_engine=prepare,
        events=(
            CaseEvent(
                id="pe_onset",
                at=10.0,
                cue="",
                apply=start_pe,
            ),
            CaseEvent(
                id="pe_cue",
                at=10.0,
                when=pe_apparent,
                cue=(
                    "Moments after tourniquet release, EtCO₂ plunges with a flat capnogram plateau, "
                    "peak airway pressure stays normal, SpO₂ falls, and obstructive shock develops."
                ),
                apply=phase.mark_visible,
            ),
        ),
        steps=[
            create_observe_step(
                "pulmonary_embolism",
                check=lambda e: (phase.visible or _pe_reperfused(e), ""),
            ),
            ScenarioStep(
                id="FIO2_100_PE",
                title="Increase FiO₂ to 100%",
                instruction=(
                    "Abrupt EtCO₂ drop with normal airway pressure and shock after tourniquet release suggests "
                    "<b>massive pulmonary embolism</b>. Check <b>Chest</b> and <b>Heart & echo</b> in "
                    "Exam & labs, and set <b>100% O₂</b> (O₂ ≥ 6 L/min, air and N₂O 0 L/min).<br><br>"
                    "<i>Call for help and avoid high PEEP that worsens RV afterload.</i>"
                ),
                check_requirements=require_oxygen_flow(6.0),
                target_tab="Machine",
            ),
            ScenarioStep(
                id="SUPPORT_RV",
                title="Support RV perfusion with a vasopressor",
                instruction=(
                    "Start <b>norepinephrine</b> (5-12 mcg/min), <b>vasopressin</b>, or <b>epinephrine</b> "
                    "to defend RV coronary perfusion pressure.<br><br>"
                    "<i>Avoid aggressive fluid boluses that distend the RV; inhaled pulmonary vasodilators can reduce PVR.</i>"
                ),
                check_requirements=check_rv_support,
                target_tab="Medications",
            ),
            ScenarioStep(
                id="ANTICOAG_LYSIS",
                title="Anticoagulate and initiate rescue reperfusion",
                instruction=(
                    "After TEE confirmation, activate <b>PERT / cardiac surgery</b> and give <b>IV heparin ~80 U/kg</b> "
                    "(5,000-6,000 U for 70 kg) after consulting the surgeon.<br><br>"
                    "During open surgery, start <b>VA ECMO</b> (Circulation → Extracorporeal support) as a bridge to "
                    "embolectomy. Reserve <b>Thrombolysis (PE)</b> for imminent arrest or refractory shock when "
                    "ECMO or embolectomy is unavailable."
                ),
                check_requirements=check_heparin_lysis,
                target_tab="Circulation",
            ),
            ScenarioStep(
                id="STABILIZE_PE",
                title="Confirm reperfusion and stability",
                instruction=(
                    "Confirm improving pulmonary perfusion (<b>EtCO₂ ≥ 24 mmHg</b> if not on VA ECMO), "
                    "<b>MAP ≥ 65 mmHg</b>, and <b>SpO₂ ≥ 92%</b>."
                ),
                check_requirements=check_pe_stable,
            ),
        ],
        outcomes=(
            CaseOutcome(
                id="fio2_100",
                label="Delivered 100% O₂",
                check=lambda e: (
                    action_taken_in_case(e, ACTION_EVENT_START, "pulmonary_embolism")
                    and require_oxygen_flow(6.0)(e)[0]
                ),
                review="Deliver 100% O₂ immediately to improve arterial oxygenation and blunt hypoxic pulmonary vasoconstriction.",
                milestone=True,
            ),
            CaseOutcome(
                id="vasopressor",
                label="Supported RV perfusion with a vasopressor",
                check=lambda e: check_rv_support(e)[0],
                review="Use norepinephrine, vasopressin, or epinephrine (or VA ECMO) to defend systemic MAP and RV coronary perfusion.",
                milestone=True,
            ),
            CaseOutcome(
                id="anticoagulated",
                label="Administered IV unfractionated heparin",
                check=_pe_anticoagulated,
                review="Give unfractionated heparin (~80 U/kg after surgical consultation) promptly to prevent thrombus propagation.",
                milestone=True,
            ),
            CaseOutcome(
                id="reperfusion",
                label="Initiated definitive rescue (VA ECMO or rescue thrombolysis)",
                check=_pe_reperfused,
                review="Confirm massive PE with TEE, activate PERT/cardiac surgery for VA ECMO or embolectomy, and reserve systemic thrombolysis for imminent arrest when surgical bleeding risk is extreme.",
                milestone=True,
            ),
            CaseOutcome(
                id="stabilized",
                label="Restored circulation and gas exchange (MAP ≥ 65, SpO₂ ≥ 92%)",
                check=lambda e: (
                    _pe_reperfused(e)
                    and (
                        has_arterial_ecmo_support(e)
                        or (math.isfinite(e.embolism.pe_obstruction) and e.embolism.pe_obstruction < 0.35)
                    )
                    and (full_cpb_bypass(e) or _ventilated_airway(e)[0])
                    and is_circulating(e, allow_va_ecmo=True)
                    and math.isfinite(e.state.map)
                    and e.state.map >= 65.0
                    and math.isfinite(effective_sao2(e))
                    and effective_sao2(e) >= 92.0
                ),
                review="Monitor EtCO₂ recovery and MAP stabilization as RV obstruction resolves or VA ECMO restores perfusion.",
            ),
        ),
    )


def create_olv_hypoxemia() -> Scenario:
    def prepare(engine) -> None:
        engine.set_position("left_lateral")
        equilibrate_maintenance_fio2(engine, target_fio2=0.60, min_air_l_min=1.2, air_vo2_factor=4.0)
        engine.set_vaporizer(3.0)
        vt_olv = max(0.35, min(0.50, round(0.006 * engine.patient.predicted_body_weight(), 2)))
        engine.set_vent_settings(rr=14.0, vt=vt_olv, peep=2.0, ie="1:2", mode="VCV")
        engine.set_lung_isolation("dlt_left", isolated_lung="right", dlt_size_fr=engine.one_lung.default_dlt_size_fr)
        preroll_scenario(engine, 240.0, dt=2.0, settle_s=15.0)

    def _peep_optimized(engine) -> bool:
        peep = float(engine.vent.settings.peep)
        return 5.0 <= peep <= 10.0

    def _volatile_reduced_or_tiva(engine) -> bool:
        vap_setting = engine.vaporizer.state.setting if engine.vaporizer.state.is_on else 0.0
        vap_low = vap_setting <= 1.2
        prop_started = (
            engine.infusion_rates.get("propofol", 0.0) > 0.0
            or "propofol" in engine.tci
            or bool(
                engine.actions.since_case(
                    ACTION_DRUG_BOLUS, ACTION_INFUSION_RATE, ACTION_TCI_TARGET, labels=("propofol",),
                )
            )
        )
        return vap_low or (prop_started and vap_setting <= 1.6)

    def _cpap_applied(engine) -> bool:
        return engine.one_lung.is_intentional_olv and engine.one_lung.nondep_cpap_cmh2o >= 3.0

    def check_o2_100(engine) -> tuple[bool, str]:
        return require_oxygen_flow(6.0)(engine)

    def check_peep_and_hpv(engine) -> tuple[bool, str]:
        missing = []
        if not _peep_optimized(engine):
            missing.append("Set dependent PEEP to 5-10 cmH₂O (avoid PEEP ≥ 12 cmH₂O)")
        if not _volatile_reduced_or_tiva(engine):
            missing.append("Reduce sevoflurane (≤ 1.2%) or transition to propofol TIVA to restore HPV")
        return not missing, "; ".join(missing)

    def check_cpap(engine) -> tuple[bool, str]:
        if not engine.one_lung.is_intentional_olv:
            return True, ""
        met = _cpap_applied(engine)
        return met, "" if met else "Open Machine → Airway tools, reinflate non-dep lung, and apply 3-8 cmH₂O Non-dep CPAP"

    def check_olv_recovered(engine) -> tuple[bool, str]:
        missing = []
        airway_ok, airway_msg = _ventilated_airway(engine)
        if not airway_ok:
            missing.append(airway_msg)
        for check in (require_oxygenation(94.0), require_map_at_least(65.0)):
            ok, msg = check(engine)
            if not ok:
                missing.append(msg)
        if engine.state.pao2 < 95.0:
            missing.append(f"PaO₂: {engine.state.pao2:.0f}/95+ mmHg")
        return not missing, "; ".join(missing)

    return Scenario(
        id="olv_hypoxemia",
        name="One-lung ventilation (OLV) hypoxemia",
        briefing=(
            "Right thoracotomy in left lateral decubitus under high-MAC sevoflurane (~1.3 MAC) and remifentanil "
            "via a left-sided double-lumen tube (left lung dependent, FiO₂ 60%, PEEP 2 cmH₂O). "
            "Four minutes into one-lung ventilation, oxygenation is falling."
        ),
        setup_engine=prepare,
        events=(
            CaseEvent(
                id="olv_cue",
                at=2.0,
                cue=(
                    "During right-lung isolation on low dependent PEEP and high-MAC sevoflurane, "
                    "SpO₂ has dropped into the upper 80s and arterial PaO₂ is falling."
                ),
                apply=lambda _e: None,
            ),
        ),
        steps=[
            ScenarioStep(
                id="OLV_FIO2_100",
                title="Increase FiO₂ to 100%",
                instruction=(
                    "Confirm unilateral dependent breath sounds (<b>Exam & labs → Chest</b>) and switch "
                    "to <b>100% O₂</b> (O₂ ≥ 6 L/min, air and N₂O 0 L/min).<br><br>"
                    "<i>Because right-to-left shunt through the non-ventilated lung exceeds 30%, 100% O₂ gives "
                    "only partial relief unless shunt is reduced.</i>"
                ),
                check_requirements=check_o2_100,
                target_tab="Machine",
            ),
            ScenarioStep(
                id="OPTIMIZE_PEEP_AND_HPV",
                title="Optimize dependent PEEP and protect HPV",
                instruction=(
                    "Increase dependent <b>PEEP to 6-8 cmH₂O</b> (avoiding excessive PEEP ≥ 12-15 cmH₂O, which "
                    "diverts blood back to the collapsed right lung), and <b>reduce sevoflurane (≤ 1.0%)</b> while "
                    "transitioning to <b>propofol TIVA</b> to relieve volatile HPV inhibition."
                ),
                check_requirements=check_peep_and_hpv,
                target_tab="Machine",
            ),
            ScenarioStep(
                id="APPLY_NONDEP_CPAP",
                title="Reinflate and apply non-dependent O₂ CPAP",
                instruction=(
                    "Open <b>Machine → Airway tools</b>, select <b>Reinflate non-dep</b>, and set "
                    "<b>Non-dep CPAP to 5 cmH₂O</b> (3-8 cmH₂O avoids obstructing surgical exposure).<br><br>"
                    "<i>Apneic oxygenation across patent non-dependent alveoli markedly lowers shunt without depressing CO.</i>"
                ),
                check_requirements=check_cpap,
                target_tab="Machine",
            ),
            ScenarioStep(
                id="CONFIRM_OLV_OXYGENATION",
                title="Confirm OLV oxygenation and stability",
                instruction=(
                    "Verify sustained <b>SpO₂ ≥ 94%</b> (PaO₂ ≥ 95 mmHg, check ABG if desired) and "
                    "<b>MAP ≥ 65 mmHg</b> while preserving one-lung isolation."
                ),
                check_requirements=check_olv_recovered,
            ),
        ],
        outcomes=(
            CaseOutcome(
                id="fio2_100",
                label="Delivered 100% O₂",
                check=lambda e: require_oxygen_flow(6.0)(e)[0],
                review="Increase FiO₂ to 100% immediately when OLV hypoxemia develops.",
                milestone=True,
            ),
            CaseOutcome(
                id="peep_optimized",
                label="Titrated dependent PEEP to 5-10 cmH₂O",
                check=_peep_optimized,
                review="Moderate dependent PEEP (5-10 cmH₂O) recruits dependent atelectasis, whereas high PEEP (≥ 15 cmH₂O) diverts flow back to the collapsed lung.",
                milestone=True,
            ),
            CaseOutcome(
                id="hpv_protected",
                label="Reduced volatile HPV inhibition (lowered sevoflurane / switched to TIVA)",
                check=_volatile_reduced_or_tiva,
                review="High-MAC volatiles attenuate hypoxic pulmonary vasoconstriction; switching toward propofol TIVA lowers OLV shunt and raises PaO₂.",
                milestone=True,
            ),
            CaseOutcome(
                id="nondep_cpap",
                label="Applied non-dependent lung O₂ CPAP (or reinflated non-dependent lung)",
                check=lambda e: (
                    _cpap_applied(e)
                    or bool(e.actions.since_case(ACTION_LUNG_ISOLATION, labels=("nondep_cpap", "nondep_reinflate")))
                ),
                review="Apply 3-6 cmH₂O O₂ CPAP to the non-dependent lung after a brief reinflation breath to maximize apneic oxygenation.",
                milestone=True,
            ),
            CaseOutcome(
                id="stabilized",
                label="Restored oxygenation and perfusion (SpO₂ ≥ 94%, MAP ≥ 65)",
                check=lambda e: check_olv_recovered(e)[0] and patient_stable(e),
                review="Verify stable PaO₂, SpO₂, and hemodynamics after stepwise OLV hypoxemia rescue.",
            ),
        ),
    )


def create_cardiac_tamponade() -> Scenario:
    def prepare(engine) -> None:
        engine.start_tamponade(rate_ml_min=4.0, initial_volume_ml=225.0)
        preroll_scenario(engine, 45.0, dt=0.5, settle_s=10.0)

    def _tamponade_drained(engine) -> bool:
        return engine.tamponade.drained and bool(engine.actions.since_case(ACTION_PERICARDIOCENTESIS))

    def _echo_checked(engine) -> bool:
        return any(r.label.startswith("cardiac:") for r in engine.actions.since_case(ACTION_EXAM))

    def _hemo_supported(engine) -> bool:
        fluid_given = sum(r.amount for r in engine.actions.since_case(ACTION_FLUID)) >= 200.0
        drug_support = bool(
            engine.actions.since_case(
                ACTION_DRUG_BOLUS, ACTION_INFUSION_RATE,
                labels=("nore", "epi", "phenyl", "dobu", "ephedrine", "ketamine"),
            )
        )
        return fluid_given or drug_support or _tamponade_drained(engine)

    def check_echo_or_drained(engine) -> tuple[bool, str]:
        met = _echo_checked(engine) or _tamponade_drained(engine)
        return met, "" if met else "Perform bedside Heart & echo exam under Exam & labs"

    def check_support(engine) -> tuple[bool, str]:
        met = _hemo_supported(engine)
        return met, "" if met else "Give cautious IV crystalloid (250-500 mL), vasopressor/inotrope, or ketamine (0.5-1 mg/kg) while preserving spontaneous breathing"

    def check_drained(engine) -> tuple[bool, str]:
        met = _tamponade_drained(engine)
        return met, "" if met else "Perform Pericardiocentesis or Surgical pericardial window under Circulation → Crisis procedures"

    def check_tamponade_recovered(engine) -> tuple[bool, str]:
        if not _tamponade_drained(engine):
            return False, "Drain the pericardial effusion first"
        missing = []
        if engine.tamponade.pericardial_pressure_mmhg >= 4.0:
            missing.append("Allow pericardial pressure to decompress")
        if engine.state.cvp >= 12.0:
            missing.append(f"CVP: {engine.state.cvp:.0f}/<12 mmHg")
        for check in (require_map_at_least(65.0), require_oxygenation(94.0)):
            ok, msg = check(engine)
            if not ok:
                missing.append(msg)
        if not missing and not patient_stable(engine):
            missing.append("Reassess hemodynamics and oxygenation")
        return not missing, "; ".join(missing)

    return Scenario(
        id="cardiac_tamponade",
        name="Cardiac tamponade",
        briefing=(
            "Awake patient with acute postoperative cardiac tamponade brought emergently to the OR "
            "with arterial and central venous lines in place. The surgical team is prepped and draped "
            "for immediate pericardial drainage."
        ),
        setup_engine=prepare,
        events=(
            CaseEvent(
                id="tamponade_cue",
                at=2.0,
                cue=(
                    "The patient is tachycardic and hypotensive with a narrow pulse pressure, elevated CVP, "
                    "and marked inspiratory dips on the arterial waveform (pulsus paradoxus)."
                ),
                apply=lambda _e: None,
            ),
        ),
        steps=[
            ScenarioStep(
                id="ECHO_DIAGNOSE",
                title="Confirm tamponade on bedside echo",
                instruction=(
                    "Elevated CVP, narrow pulse pressure, and respiratory swings on the arterial trace indicate "
                    "<b>cardiac tamponade</b>. Open <b>Exam & labs</b> and perform <b>Heart & echo</b> (and "
                    "<b>Pulse & skin</b>) to confirm pericardial effusion with RA/RV diastolic collapse and pulsus paradoxus."
                ),
                check_requirements=check_echo_or_drained,
                target_tab="Labs",
            ),
            ScenarioStep(
                id="BRIDGE_SPONTANEOUS",
                title="Bridge perfusion and preserve spontaneous breathing",
                instruction=(
                    "Give a cautious <b>250-500 mL crystalloid</b> bolus and/or <b>norepinephrine / epinephrine</b> "
                    "(or <b>ketamine 0.5-1 mg/kg</b> for spontaneous-breathing sedation).<br><br>"
                    "<i>Avoid propofol boluses, vasodilators, and positive-pressure ventilation (especially PEEP) "
                    "before pericardial decompression, as loss of sympathetic tone and positive intrathoracic pressure "
                    "precipitate acute obstructive collapse.</i>"
                ),
                check_requirements=check_support,
                target_tab="Circulation",
            ),
            ScenarioStep(
                id="DRAIN_PERICARDIUM",
                title="Decompress the pericardium immediately",
                instruction=(
                    "Open <b>Circulation → Crisis procedures</b> and perform <b>Pericardiocentesis (tamponade)</b> "
                    "or <b>Surgical pericardial window</b>.<br><br>"
                    "<i>Because acute tamponade sits on the vertical limb of the pericardial pressure-volume curve, "
                    "removing the first 50-100 mL drops intrapericardial pressure and restores stroke volume immediately.</i>"
                ),
                check_requirements=check_drained,
                target_tab="Circulation",
            ),
            ScenarioStep(
                id="STABILIZE_POST_DRAIN",
                title="Confirm hemodynamic recovery after drainage",
                instruction=(
                    "Confirm falling <b>CVP (&lt; 12 mmHg)</b>, resolution of pulsus paradoxus, "
                    "<b>MAP ≥ 65 mmHg</b>, and <b>SpO₂ ≥ 94%</b>. Watch for transient rebound hypertension "
                    "as endogenous catecholamines wash out and wean any pressors."
                ),
                check_requirements=check_tamponade_recovered,
            ),
        ],
        outcomes=(
            CaseOutcome(
                id="echo_confirmed",
                label="Confirmed pericardial tamponade with bedside echocardiography",
                check=_echo_checked,
                review="Perform focused cardiac ultrasound to confirm pericardial effusion, RA/RV diastolic collapse, and IVC plethora.",
                milestone=True,
            ),
            CaseOutcome(
                id="hemodynamic_bridge",
                label="Supported circulation cautiously (fluid, pressor/inotrope, or ketamine)",
                check=_hemo_supported,
                review="Maintain preload, sympathetic tone, and spontaneous breathing while preparing immediate drainage; avoid vasodilators and early PPV/PEEP.",
                milestone=True,
            ),
            CaseOutcome(
                id="pericardial_drainage",
                label="Performed pericardiocentesis or surgical pericardial drainage",
                check=_tamponade_drained,
                review="Perform definitive pericardial decompression (pericardiocentesis or surgical window) immediately.",
                milestone=True,
            ),
            CaseOutcome(
                id="stabilized",
                label="Restored hemodynamics after drainage (CVP < 12, MAP ≥ 65, SpO₂ ≥ 94%)",
                check=lambda e: check_tamponade_recovered(e)[0] and patient_stable(e),
                review="Verify normalization of CVP, stroke volume, pulse pressure, and MAP after pericardial decompression.",
            ),
        ),
    )
