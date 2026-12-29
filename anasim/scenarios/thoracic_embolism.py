"""Tension pneumothorax, venous air embolism (VAE), massive PE, one-lung ventilation hypoxemia, and cardiac tamponade scenarios."""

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
)
from anasim.core.monitors import display_int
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
    effective_assisted_ventilation,
    effective_sao2,
    equilibrate_maintenance_fio2,
    equilibrate_routine_fio2,
    format_unmet_int,
    full_cpb_bypass,
    has_arterial_ecmo_support,
    infusion_delivered,
    is_circulating,
    monitor_value,
    patient_stable,
    preroll_scenario,
    require_map_at_least,
    require_oxygen_flow,
    require_oxygenation,
    require_perfused_map,
    require_perfused_oxygenation,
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
    map_ok, map_msg = require_perfused_map(engine, 65.0)
    if not map_ok:
        missing.append(map_msg)
    oxy_ok, oxy_msg = require_perfused_oxygenation(
        engine, 92.0, event_name=event_name, arterial_support=arterial_support,
    )
    if not oxy_ok:
        missing.append(oxy_msg)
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
    if not effective_assisted_ventilation(engine):
        return False, "Deliver effective ventilation (check airway patency and breath delivery)"
    return True, ""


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
        min_bolus_amounts={
            "nore": 1.0,
            "epi": 1.0,
            "phenyl": 20.0,
            "ephedrine": 2.5,
            "vaso": 0.2,
        },
        min_infusion_amounts={
            "nore": 0.5,
            "epi": 0.5,
            "phenyl": 15.0,
            "vaso": 0.005,
        },
        min_active_rates={
            "nore": 1.0,
            "epi": 1.0,
            "phenyl": 10.0,
            "vaso": 0.01,
        },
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
        if engine.hemo.position != "sitting":
            engine.set_position("sitting")
        equilibrate_routine_fio2(engine)

    def start_vae(engine) -> None:
        phase.mark_started()
        engine.start_venous_air_embolism(rate_ml_min=95.0, initial_bolus_ml=25.0)

    def flood_and_lower(engine) -> None:
        engine.stop_venous_air_embolism()
        if engine.hemo.position == "sitting":
            engine.set_position("supine")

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
                apply=flood_and_lower,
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
    if not action_taken_in_case(engine, ACTION_EVENT_START, "pulmonary_embolism"):
        return False
    min_heparin_u = max(1000.0, 25.0 * engine.patient.weight)
    if drug_given_since_event(
        engine,
        "pulmonary_embolism",
        bolus_labels=("heparin",),
        infusion_labels=("heparin",),
        min_total_amounts={"heparin": min_heparin_u},
    ):
        return True
    return engine.coagulation.state.act_s >= 180.0 or engine.state.heparin_u_ml >= 0.40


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
        equilibrate_routine_fio2(engine)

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
    recovery_since: float | None = None

    def prepare(engine) -> None:
        nonlocal recovery_since
        recovery_since = None
        engine.set_position("left_lateral")
        equilibrate_maintenance_fio2(engine, target_fio2=0.60, min_air_l_min=1.2, air_vo2_factor=4.0)
        engine.set_vaporizer(3.0)
        vt_olv = max(0.35, min(0.50, round(0.006 * engine.patient.predicted_body_weight(), 2)))
        engine.set_vent_settings(rr=14.0, vt=vt_olv, peep=2.0, ie="1:2", mode="VCV")
        engine.set_lung_isolation("dlt_left", isolated_lung="right", dlt_size_fr=engine.one_lung.default_dlt_size_fr)
        preroll_scenario(engine, 240.0, dt=2.0, settle_s=15.0)

    def _right_olv_active(engine) -> bool:
        ol = engine.one_lung
        return (
            ol.is_intentional_olv
            and ol.isolated_lung == "right"
            and ol.ventilated_lung == "left"
        )

    def _peep_optimized(engine) -> bool:
        peep = float(engine.vent.settings.peep)
        return 5.0 <= peep <= 10.0

    def _volatile_reduced_or_tiva(engine) -> bool:
        vap_setting = engine.vaporizer.state.setting if engine.vaporizer.state.is_on else 0.0
        if vap_setting <= 1.2:
            return True
        prop_tci = engine.tci.get("propofol")
        prop_active = (
            engine.infusion_rates.get("propofol", 0.0) > 0.0
            or (prop_tci is not None and prop_tci.target >= 1.5)
            or engine.state.propofol_ce >= 1.5
        )
        return prop_active and vap_setting <= 1.6

    def _cpap_delivered_in_range(engine) -> bool:
        return _right_olv_active(engine) and 3.0 <= engine.one_lung.delivered_nondep_cpap_cmh2o <= 8.0

    def _reinflated_right_lung(engine) -> bool:
        # Walk isolation history in order so only a successful O2 reinflation while the right lung
        # was actively isolated counts (reinflate records only when O2 supply succeeded).
        cur_right = True
        for rec in engine.actions.since_case(ACTION_LUNG_ISOLATION):
            if rec.label == "nondep_reinflate":
                if cur_right:
                    return True
            elif rec.label == "nondep_cpap":
                continue
            else:
                mode_part, _, iso_part = rec.label.partition(":")
                cur_right = mode_part != "none" and iso_part == "right"
        return False

    def check_o2_100(engine) -> tuple[bool, str]:
        return require_oxygen_flow(6.0)(engine)

    def check_peep_and_hpv(engine) -> tuple[bool, str]:
        missing = []
        if not _peep_optimized(engine):
            missing.append("Set dependent PEEP to 5-10 cmH₂O (avoid PEEP ≥ 12 cmH₂O)")
        if not _volatile_reduced_or_tiva(engine):
            missing.append("Reduce sevoflurane (≤ 1.2%, or ≤ 1.6% with ongoing propofol TIVA) to restore HPV")
        return not missing, "; ".join(missing)

    def check_cpap(engine) -> tuple[bool, str]:
        if not _right_olv_active(engine):
            return False, "Restore right-lung isolation (left-lung ventilation) before applying non-dependent CPAP"
        delivered = engine.one_lung.delivered_nondep_cpap_cmh2o
        requested = engine.one_lung.nondep_cpap_cmh2o
        if delivered > 8.0:
            return False, "Keep non-dependent CPAP within 3-8 cmH₂O to preserve surgical exposure"
        if requested >= 3.0 and delivered < 3.0:
            return False, "Restore O₂ supply so non-dependent CPAP delivers 3-8 cmH₂O"
        met = 3.0 <= delivered <= 8.0
        return met, "" if met else "Open Machine → Airway tools, reinflate non-dep lung, and apply 3-8 cmH₂O Non-dep CPAP"

    def _olv_recovery_instant(engine) -> tuple[bool, list[str]]:
        missing = []
        if not _right_olv_active(engine):
            missing.append("Maintain right-lung isolation (left-lung ventilation)")
        airway_ok, airway_msg = _ventilated_airway(engine)
        if not airway_ok:
            missing.append(airway_msg)
        if engine.one_lung.is_blocker_malpositioned:
            missing.append("Withdraw the migrated ETT to resolve bronchial blocker malposition")
        if engine.one_lung.surgical_exposure_impaired or engine.one_lung.delivered_nondep_cpap_cmh2o > 8.0:
            missing.append("Keep non-dependent CPAP ≤ 8 cmH₂O to preserve surgical exposure")
        for check in (require_oxygenation(94.0), require_map_at_least(65.0)):
            ok, msg = check(engine)
            if not ok:
                missing.append(msg)
        if engine.state.pao2 < 95.0:
            missing.append(f"PaO₂: {format_unmet_int(engine.state.pao2, low=95.0)}/95+ mmHg")
        return not missing, missing

    def check_olv_recovered(engine) -> tuple[bool, str]:
        nonlocal recovery_since
        ok, missing = _olv_recovery_instant(engine)
        now = engine.state.time
        if not ok or not patient_stable(engine):
            recovery_since = None
            if not missing:
                missing.append("Reassess oxygenation and perfusion")
            return False, "; ".join(missing)
        if recovery_since is None or now < recovery_since:
            recovery_since = now
        sustained = now - recovery_since
        if sustained < 10.0 - 1e-6:
            return False, f"Sustain OLV oxygenation and stability ({format_unmet_int(sustained, low=10.0)}/10 s)"
        return True, ""

    def _olv_cue_text(engine) -> str:
        spo2 = engine.state.display_spo2
        if math.isfinite(spo2):
            return (
                "During right-lung isolation on low dependent PEEP and high-MAC sevoflurane, "
                f"SpO₂ has dropped to {int(display_int(spo2))}% and arterial PaO₂ is falling."
            )
        return (
            "During right-lung isolation on low dependent PEEP and high-MAC sevoflurane, "
            "oxygenation is deteriorating and arterial PaO₂ is falling."
        )

    return Scenario(
        id="olv_hypoxemia",
        name="One-lung ventilation (OLV) hypoxemia",
        briefing=(
            "Right thoracotomy in left lateral decubitus under high-MAC sevoflurane (~1.3 MAC) and fentanyl "
            "via a left-sided double-lumen tube (left lung dependent, FiO₂ 60%, PEEP 2 cmH₂O). "
            "Four minutes into one-lung ventilation, oxygenation is falling."
        ),
        setup_engine=prepare,
        events=(
            CaseEvent(
                id="olv_cue",
                at=2.0,
                when=lambda e: _right_olv_active(e) and e.state.sao2 < 94.0,
                cue=_olv_cue_text,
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
                    "only partial relief unless shunt is reduced. Brief two-lung rescue is acceptable if hypoxemia becomes severe.</i>"
                ),
                check_requirements=check_o2_100,
                target_tab="Machine",
            ),
            ScenarioStep(
                id="OPTIMIZE_PEEP_AND_HPV",
                title="Optimize dependent PEEP and protect HPV",
                instruction=(
                    "Increase dependent <b>PEEP to 5-10 cmH₂O</b> (typically 6-8 cmH₂O; avoid excessive PEEP ≥ 12-15 cmH₂O, "
                    "which diverts blood back to the collapsed right lung), and <b>reduce sevoflurane to ≤ 1.2%</b> "
                    "(or <b>≤ 1.6% with ongoing propofol TIVA</b>) to relieve volatile HPV inhibition."
                ),
                check_requirements=check_peep_and_hpv,
                target_tab="Machine",
            ),
            ScenarioStep(
                id="APPLY_NONDEP_CPAP",
                title="Reinflate and apply non-dependent O₂ CPAP",
                instruction=(
                    "With right-lung isolation active, open <b>Machine → Airway tools</b>, select <b>Reinflate non-dep</b>, "
                    "and set <b>Non-dep CPAP to 3-8 cmH₂O</b> (e.g. 5 cmH₂O; higher CPAP obstructs surgical exposure).<br><br>"
                    "<i>Apneic oxygenation across patent non-dependent alveoli markedly lowers shunt without depressing CO.</i>"
                ),
                check_requirements=check_cpap,
                target_tab="Machine",
            ),
            ScenarioStep(
                id="CONFIRM_OLV_OXYGENATION",
                title="Confirm OLV oxygenation and stability",
                instruction=(
                    "Verify sustained (≥ 10 s) <b>SpO₂ ≥ 94%</b> (PaO₂ ≥ 95 mmHg, check ABG if desired) and "
                    "<b>MAP ≥ 65 mmHg</b> while maintaining right-lung isolation and left-lung ventilation."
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
                review="High-MAC volatiles attenuate hypoxic pulmonary vasoconstriction; lowering sevoflurane or switching to ongoing propofol TIVA lowers OLV shunt and raises PaO₂.",
                milestone=True,
            ),
            CaseOutcome(
                id="nondep_cpap",
                label="Delivered non-dependent lung O₂ CPAP (3-8 cmH₂O) or reinflated right lung",
                check=lambda e: _cpap_delivered_in_range(e) or _reinflated_right_lung(e),
                review="Apply 3-8 cmH₂O delivered O₂ CPAP to the isolated right lung after a brief O₂ reinflation breath to maximize apneic oxygenation.",
                milestone=True,
            ),
            CaseOutcome(
                id="stabilized",
                label="Sustained OLV oxygenation and perfusion (SpO₂ ≥ 94%, MAP ≥ 65)",
                check=lambda e: check_olv_recovered(e)[0],
                review="Verify sustained PaO₂, SpO₂, and hemodynamics under right-lung isolation after stepwise OLV hypoxemia rescue.",
            ),
        ),
    )


def create_cardiac_tamponade() -> Scenario:
    _DRAIN_LABELS = ("pericardiocentesis_drain", "surgical_window", "pericardiocentesis")
    _BRIDGE_FLUIDS = ("crystalloid", "plasmalyte", "saline", "colloid", "blood")
    _BRIDGE_DRUGS = ("nore", "epi", "phenyl", "dobu", "ephedrine", "ketamine")

    def prepare(engine) -> None:
        if engine.hemo.position != "supine":
            engine.set_position("supine")
        scale = engine.tamponade._scale
        init_vol = round(225.0 * scale, 1)
        rate_ml_min = round(4.0 * scale, 2)
        engine.start_tamponade(rate_ml_min=rate_ml_min, initial_volume_ml=init_vol)
        preroll_scenario(engine, 45.0, dt=0.5, settle_s=10.0)
        # Verify perfusing, awake tamponade with RA systolic and RV early diastolic collapse
        # across supported body sizes and phenotypes.
        for _ in range(3):
            tamp = engine.tamponade
            p_peri = tamp.pericardial_pressure_mmhg
            perfusing = (
                engine.spontaneous_circulation
                and not engine.state.cardiac_arrest
                and math.isfinite(engine.state.map)
                and engine.state.map >= 52.0
                and engine.state.loc < 0.5
            )
            echo_ready = tamp.ra_systolic_collapse and tamp.rv_diastolic_collapse
            if perfusing and echo_ready and 11.0 <= p_peri <= 17.5:
                break
            if not perfusing or p_peri > 17.5:
                if engine.state.cardiac_arrest or not engine.spontaneous_circulation:
                    engine._clear_crisis_induced_arrhythmia(force=True)
                target_p = max(10.5, min(13.5, p_peri - 2.5 if perfusing else 12.5))
                tamp.effusion_ml = min(tamp.effusion_ml, tamp.volume_for_pressure_mmhg(target_p))
            else:
                target_p = min(15.5, max(13.8, p_peri + 1.8))
                tamp.effusion_ml = max(tamp.effusion_ml, tamp.volume_for_pressure_mmhg(target_p))
            engine._sync_tamponade_state()
            preroll_scenario(engine, 10.0, dt=0.5, settle_s=5.0)

    def _first_drain_info(engine) -> tuple[int, float]:
        drains = engine.actions.since_case_indexed(ACTION_PERICARDIOCENTESIS, labels=_DRAIN_LABELS)
        return (drains[0][0], drains[0][1].time) if drains else (len(engine.actions), math.inf)

    def _tamponade_drained(engine) -> bool:
        return engine.tamponade.drained and bool(
            engine.actions.since_case(ACTION_PERICARDIOCENTESIS, labels=_DRAIN_LABELS)
        )

    def _echo_confirmed(engine) -> bool:
        drain_idx, _ = _first_drain_info(engine)
        return any(
            idx < drain_idx
            and r.label.startswith("cardiac:")
            and "pericardial effusion" in r.label.lower()
            for idx, r in engine.actions.since_case_indexed(ACTION_EXAM)
        )

    def _hemo_supported(engine) -> bool:
        drain_idx, drain_t = _first_drain_info(engine)
        now = engine.state.time
        cutoff = min(now, drain_t)
        fluids = [
            r for idx, r in engine.actions.since_case_indexed(ACTION_FLUID, labels=_BRIDGE_FLUIDS)
            if idx < drain_idx and r.time < cutoff - 1e-9
        ]
        ordered_ml = sum(r.amount for r in fluids if r.amount > 0.0)
        pending_ml = sum(
            inf.remaining_ml
            for inf in engine.pending_infusions
            if inf.label in _BRIDGE_FLUIDS and inf.ordered_at < cutoff - 1e-9
        )
        # Require fluid ordered before drainage with positive elapsed delivery time.
        fluid_delivered = ordered_ml >= 200.0 and (ordered_ml - pending_ml) > 1e-3

        bolus_given = any(
            r.amount > 0.0 and idx < drain_idx
            for idx, r in engine.actions.since_case_indexed(ACTION_DRUG_BOLUS, labels=_BRIDGE_DRUGS)
        )
        infusion_given = any(
            infusion_delivered(
                tuple(
                    r for idx, r in engine.actions.since_case_indexed(ACTION_INFUSION_RATE, labels=(drug,))
                    if idx < drain_idx
                ),
                cutoff,
                1e-6,
            )
            for drug in ("nore", "epi", "phenyl", "dobu", "ketamine")
        )
        return fluid_delivered or bolus_given or infusion_given

    def _bridge_exempt(engine) -> bool:
        return (
            _tamponade_drained(engine)
            and engine.tamponade.pericardial_pressure_mmhg < 4.0
            and math.isfinite(engine.state.map)
            and engine.state.map >= 65.0
        )

    def check_echo_or_drained(engine) -> tuple[bool, str]:
        met = _echo_confirmed(engine) or _tamponade_drained(engine)
        return met, "" if met else "Perform bedside Heart & echo exam under Exam & labs"

    def check_support(engine) -> tuple[bool, str]:
        met = _hemo_supported(engine) or _tamponade_drained(engine)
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
                when=lambda e: not e.tamponade.drained and e.tamponade.pericardial_pressure_mmhg >= 7.5,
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
                    "<b>Pulse & skin</b>) to confirm pericardial effusion with RA systolic and RV early diastolic collapse and pulsus paradoxus."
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
                check=_echo_confirmed,
                review="Perform focused cardiac ultrasound before drainage to confirm pericardial effusion, RA systolic and RV early diastolic collapse, and IVC plethora.",
                milestone=True,
            ),
            CaseOutcome(
                id="hemodynamic_bridge",
                label="Supported circulation cautiously (fluid, pressor/inotrope, or ketamine)",
                check=_hemo_supported,
                exempt_when=_bridge_exempt,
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
