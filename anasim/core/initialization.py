from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from anasim.patient.patient import Patient
from anasim.patient.pd import BISModel, ClinicalResponseModel
from anasim.patient.pd.anesthesia import (
    FENTANYL_REMI_POTENCY,
    PROPOFOL_BIS_C50_REF_40,
    SEVO_BIS_AGE_REF,
    hypothermia_narcosis_fraction,
)

from . import monitors as monitor_core
from . import projection as projection_core
from . import runtime as runtime_core
from .constants import CMH2O_TO_MMHG
from .drug_api import _tci_max_rate
from .drug_registry import get_drug_spec
from .numerics import expm, minimize_bounded
from .state import AirwayType
from .tci import TCIController, _discretize
from .utils import clamp, clamp01

if TYPE_CHECKING:
    from .engine import SimulationEngine


STARTUP_BIS_BAND_SCALE = 8.0
STARTUP_TOL_WEIGHT = 4.0


@dataclass(frozen=True, slots=True)
class StartupProfile:
    bis_target: float
    tol_target: float
    primary_hypnotic: str
    history_minutes: float = 30.0
    settle_seconds: float = 60.0
    settle_dt_seconds: float = 1.0
    primary_bounds: tuple[float, float] = (0.0, 1.0)
    remi_bounds: tuple[float, float] = (0.0, 1.0)
    opioid_drug: str = "remi"
    opioid_infusion: bool = True
    fgf_o2_l_min: float = 1.0
    fgf_air_l_min: float = 1.0


@dataclass(frozen=True, slots=True)
class StartupTargets:
    prop_ce: float = 0.0
    remi_ce: float = 0.0
    fentanyl_ce: float = 0.0
    mac: float = 0.0


TIVA_PROFILE = StartupProfile(
    bis_target=50.0,
    tol_target=0.9,
    primary_hypnotic="propofol",
    primary_bounds=(0.5, 1.5),  # Multiples of the age-adjusted BIS Ce50
    remi_bounds=(1.0, 4.0),
)

BALANCED_PROFILE = StartupProfile(
    bis_target=42.5,
    tol_target=0.9,
    primary_hypnotic="volatile",
    primary_bounds=(0.8, 1.2),
    remi_bounds=(0.0, 2.2),
    opioid_drug="fentanyl",
    opioid_infusion=False,
    fgf_o2_l_min=1.0,
    fgf_air_l_min=1.0,
)


def initialize_engine_state(engine: SimulationEngine) -> None:
    """Initialize the configured awake or maintenance state."""
    engine.pending_infusions.clear()
    if engine.config.mode == "steady_state":
        _initialize_steady_state(engine)
    else:
        _initialize_awake(engine)
    engine.coagulation.set_baseline_volumes(
        engine.hemo.coag_plasma_volume_ml,
        engine.hemo.coag_blood_volume_ml,
    )
    preg_frac = clamp01((engine.patient.gestational_age_weeks - 16.0) / 24.0) if engine.patient.gestational_age_weeks > 16.0 else 0.0
    cirr_sev = clamp01((1.0 - engine.patient.hepatic_function) / 0.5) if engine.patient.hepatic_function < 1.0 else 0.0
    if preg_frac > 0.0 or cirr_sev > 0.0:
        # Abbassi-Ghanavati 2009: pregnancy fibrinogen rises from 3.2 to 4.9 g/L at term.
        # O'Leary 2019 / Adam 2020 / Bedreli 2017: cirrhosis reduces baseline fibrinogen
        # (~3.2 -> 1.9 g/L) and platelets (~250 -> 100 x10^9/L) with INR ~1.62 and rebalanced
        # whole-blood ROTEM (EXTEM CT ~73 s, INTEM CT ~205 s, normal resting bleeding multiplier).
        base_fib = max(1.0, 3.2 + 1.7 * preg_frac - 1.3 * cirr_sev)
        base_plt = 250.0 - 150.0 * cirr_sev if cirr_sev > 0.0 else None
        engine.coagulation.configure_baseline(
            fibrinogen_g_l=base_fib,
            platelets_10e9_l=base_plt,
            cirrhosis_severity=cirr_sev,
        )


def _initialize_awake(engine: SimulationEngine) -> None:
    engine.state.time = 0.0
    engine.state.airway_mode = AirwayType.NONE
    engine.one_lung.set_ett_in_trachea(False, reset_depth=True)
    engine._sync_airway_dead_space()
    engine.resp.state.apnea = False
    engine.set_vent_power(False)
    pbw = engine.patient.predicted_body_weight()
    standby_vt_l = clamp(round(7.0 * pbw / 25.0) * 25.0, 250.0, 800.0) / 1000.0
    s_vent = engine.vent.settings
    engine.set_vent_settings(s_vent.rr, standby_vt_l, s_vent.peep, s_vent.ie, s_vent.mode)
    engine.set_vaporizer(0.0)
    base_temp = engine.patient.baseline_temp
    engine.thermal.update_depth(base_temp, 0.0, 0.0)
    engine.thermal.settle_at_depth()
    awake_bis = engine.bis.compute_bis(0.0, temp_c=base_temp)
    awake_unconscious = hypothermia_narcosis_fraction(base_temp)
    engine.thermal.shiver_level = engine.thermal.target_shivering(
        base_temp, awake_bis, 0.0, 1.0, unconscious=awake_unconscious, perfusing=True,
    )
    engine.thermal.update_depth(base_temp, 0.0, 0.0)
    engine.state.temp_c = base_temp
    runtime_core.update_pk_covariates(engine, engine.hemo.base_co_l_min)
    engine.pk_nore.equilibrate_endogenous()
    awake_pit = engine.hemo.config.pit_0 + engine.hemo.trend_pit_add_mmhg
    pos_active = (
        engine.hemo.trendelenburg_level > 0.0
        or engine.hemo.reverse_trend_level > 0.0
        or engine.hemo.prone_level > 0.0
        or engine.hemo.sitting_level > 0.0
    )
    if pos_active:
        engine.aeration.chest_wall_stiffness = engine.hemo.position_chest_wall_stiffness_scale()
        engine.aeration.chest_wall_elastance_add = engine._combined_chest_wall_elastance_add()
        engine.aeration.lung_elastance_add = engine._trend_lung_elastance_add()
        engine.aeration.closing_pressure_add = engine._combined_closing_pressure_add()
        engine.aeration.airway_opening_pressure_add = engine._trend_airway_opening_pressure_add()
        engine.aeration.position_frc_scale = engine.hemo.position_frc_scale
        engine.aeration.prone_vq_homogenization = engine.hemo.prone_level
        engine._sync_resp_mech_after_aeration_jump()
        engine._sync_lung_frc_from_aeration()
    engine.hemo.initialize_steady_state(
        0.0, 0.0, engine.pk_nore.state.ce,
        pit=awake_pit,
        shivering=engine.thermal.shiver_level,
        temp_c=base_temp,
        vasoconstriction_threshold_c=engine.thermal.vasoconstriction_threshold(),
    )
    if awake_unconscious > 0.0:
        engine.state.loc = float(projection_core.loss_of_response(engine))
    if awake_unconscious > 0.0 or pos_active:
        runtime_core.update_airway_complications(engine, 0.0)
    met_factor = max(0.12, engine.thermal.metabolic_factor)
    if base_temp != 37.0 or engine.thermal.shiver_level > 0.0:
        engine.resp.equilibrate_blood_gases(
            engine.hemo.state.co,
            engine.resp.vco2 * met_factor / 1000.0,
        )
    if engine.thermal.shiver_level > 0.0 or awake_unconscious > 0.0:
        # Equilibrate chemoreflex ventilation to shivering CO2 load or hypothermic
        # narcosis airway collapse so awake starts do not jump on step 1.
        co = engine.hemo.state.co
        hb = engine.hemo.hb_conc
        hct = engine.hemo.get_hematocrit()
        bv = engine.hemo.blood_volume
        patency = engine.airway_status.patency
        vent_eff = engine.airway_status.ventilation_efficiency
        vq_mis = engine.airway_status.vq_mismatch
        for _ in range(180):
            engine.resp.step(
                2.0, 0.0, 0.0, fio2=0.21, cardiac_output=co,
                metabolic_factor=met_factor, temp_c=base_temp,
                hb_g_dl=hb, hematocrit=hct, blood_volume_ml=bv,
                unconscious=awake_unconscious,
                airway_patency=patency,
                ventilation_efficiency=vent_eff,
                vq_mismatch=vq_mis,
                airway_opening_pressure_add=engine.aeration.airway_opening_pressure_add,
            )
        engine.resp.gas_transport.reset_counters()
        engine.resp.oxygen_deficit_l = 0.0
    else:
        # Project baseline arterial oxygenation (e.g. COPD/shunt) before checking HPV.
        projection_core.step_respiration(engine, 0.0, engine.hemo.state.co)
    if (
        engine.thermal.shiver_level > 0.0
        or awake_unconscious > 0.0
        or engine.resp.state.p_arterial_o2 < engine.hemo.config.pvr_o2_threshold
        or abs(engine.resp.state.ph_37 - engine.patient.pregnancy.ph) > 0.005
    ):
        # Re-solve hemodynamic equilibrium against equilibrated PaCO2, PaO2 (HPV),
        # and pH-linked ionized calcium so awake starts stay smooth on step 1.
        engine.hemo.initialize_steady_state(
            0.0, 0.0, engine.pk_nore.state.ce,
            pit=awake_pit,
            shivering=engine.thermal.shiver_level,
            paco2=engine.resp.state.pa_co2_37,
            pao2=engine.resp.state.p_arterial_o2,
            ph=engine.resp.state.ph_37,
            temp_c=base_temp,
            vasoconstriction_threshold_c=engine.thermal.vasoconstriction_threshold(),
        )
    hs_awake = engine.hemo.state
    rs_awake = engine.resp.state
    engine.cerebral.seed_steady_state(
        hs_awake.perfusion_map,
        engine.hemo.hb_conc,
        rs_awake.sao2,
        rs_awake.pa_co2_37,
        rs_awake.ph_37,
        venous_pressure=hs_awake.venous_pressure,
        temp_c=base_temp,
        anesthetic_depth=clamp01(engine.thermal.depth_index),
        glucose_mg_dl=engine.glucose.arterial_glucose_mg_dl,
        trendelenburg_level=engine.hemo.trendelenburg_level,
        reverse_trend_level=engine.hemo.reverse_trend_level,
        prone_level=engine.hemo.prone_level,
        sitting_level=engine.hemo.sitting_level,
        head_hydrostatic_offset_mmhg=engine.hemo.head_hydrostatic_offset_mmhg,
    )
    engine.one_lung.seed_ventilated_gases(
        rs_awake.p_alveolar_o2,
        engine.resp.alveolar_fn2,
        engine.pk_n2o.state.p_alv,
    )
    runtime_core.update_pk_covariates(engine, hs_awake.co)


def _initialize_steady_state(engine: SimulationEngine) -> None:
    p = engine.patient
    nominal_patient = Patient(age=p.age, weight=p.weight, height=p.height, sex=p.sex)
    profile = _select_profile(engine)
    targets = _solve_startup_targets(engine, profile, nominal_patient=nominal_patient)

    engine.state.airway_mode = AirwayType.ETT
    engine.one_lung.set_ett_in_trachea(True, reset_depth=True)
    engine._sync_airway_dead_space()
    runtime_core.update_airway_complications(engine, 0.0)
    engine.resp.state.apnea = True
    _configure_controlled_ventilation(engine, targets)
    nominal_pk, seeded_tci = _seed_steady_state_subsystems(
        engine, profile, targets, nominal_patient=nominal_patient,
    )
    projection_core.sync_state_from_models(engine)
    spec = engine.disturbances.spec
    if engine.disturbance_active and spec is not None and not spec.finite:
        # Sustained stimulation configured for a maintenance start, such as
        # ongoing surgery, is already established.
        engine.disturbance_start_time = engine.state.time - spec.established_s
    if engine.config.tci_enabled:
        _attach_startup_controllers(engine, targets, seeded_tci=seeded_tci)
    _run_hidden_settle(engine, profile, targets, nominal_pk=nominal_pk, nominal_patient=nominal_patient)
    runtime_core.update_pk_covariates(engine, engine.state.co)
    if engine.infusion_rates["nore"] <= 0.0:
        engine.pk_nore.equilibrate_endogenous()
    projection_core.sync_pk_state(engine)
    engine.one_lung.seed_ventilated_gases(
        engine.resp.state.p_alveolar_o2,
        engine.resp.alveolar_fn2,
        engine.pk_n2o.state.p_alv,
    )
    engine.state.time = 0.0
    engine._next_nibp_time = 0.0
    if engine.config.tci_enabled:
        for key in engine.tci:
            engine._recompute_tci(key, 0.0)


def _select_profile(engine: SimulationEngine) -> StartupProfile:
    if engine.config.maint_type == "balanced":
        return BALANCED_PROFILE
    return TIVA_PROFILE


@lru_cache(maxsize=64)
def _solve_startup_targets_cached(
    age: float,
    weight: float,
    height: float,
    sex: str,
    baseline_temp: float,
    profile: StartupProfile,
) -> StartupTargets:
    nominal_patient = Patient(age=age, weight=weight, height=height, sex=sex)
    # Volatile startup solves age-adjusted MAC at reference age rather than
    # chasing raw BIS in older adults (Purdon 2015; Ni 2019; Kreuzer 2020).
    bis_patient = (
        Patient(age=SEVO_BIS_AGE_REF, weight=weight, height=height, sex=sex)
        if profile.primary_hypnotic == "volatile"
        else nominal_patient
    )
    bis_model = BISModel(bis_patient)
    response_model = ClinicalResponseModel(age)
    bis_temp = baseline_temp if profile.primary_hypnotic != "volatile" else 37.0

    def objective(x):
        primary_load = x[0]
        opioid_ce = x[1]
        if profile.primary_hypnotic == "volatile":
            prop_ce = 0.0
            mac = primary_load
        else:
            prop_ce = primary_load * bis_model.c50
            mac = 0.0

        opioid_remi_eq = (
            opioid_ce * FENTANYL_REMI_POTENCY if profile.opioid_drug == "fentanyl" else opioid_ce
        )
        bis_val = bis_model.compute_bis(prop_ce, mac_sevo=mac, temp_c=bis_temp)
        tol_val = response_model.tolerance(prop_ce, opioid_remi_eq, mac_sevo=mac)
        tol_deficit = max(0.0, profile.tol_target - tol_val)
        return (
            ((bis_val - profile.bis_target) ** 2) / (STARTUP_BIS_BAND_SCALE ** 2)
            + STARTUP_TOL_WEIGHT * (tol_deficit ** 2)
        )

    x0 = (sum(profile.primary_bounds) / 2.0, sum(profile.remi_bounds) / 2.0)
    sol_x = minimize_bounded(
        objective,
        x0,
        bounds=(profile.primary_bounds, profile.remi_bounds),
        ftol=1e-14,
        gtol=1e-12,
    )
    primary_load, opioid_ce = map(float, sol_x)
    opioid_kwargs = (
        {"fentanyl_ce": opioid_ce} if profile.opioid_drug == "fentanyl" else {"remi_ce": opioid_ce}
    )
    if profile.primary_hypnotic == "volatile":
        return StartupTargets(mac=primary_load, **opioid_kwargs)
    return StartupTargets(prop_ce=primary_load * bis_model.c50, **opioid_kwargs)


def _solve_startup_targets(
    engine: SimulationEngine, profile: StartupProfile, *, nominal_patient: Patient | None = None,
) -> StartupTargets:
    p = engine.patient if nominal_patient is None else nominal_patient
    return _solve_startup_targets_cached(
        p.age, p.weight, p.height, p.sex, engine.patient.baseline_temp, profile,
    )


def _thermal_propofol_ce(engine: SimulationEngine, prop_ce: float) -> float:
    """Return age- and pregnancy-normalized propofol Ce matching thermal_hypnotic_ce."""
    return max(0.0, prop_ce) * (PROPOFOL_BIS_C50_REF_40 / max(1e-6, engine.bis.c50_typical))


def _configure_controlled_ventilation(engine: SimulationEngine, targets: StartupTargets) -> None:
    resp = engine.resp
    # COPD keeps a lower rate to leave time for exhalation, tapering smoothly from 0 to 0.25.
    rate_limit = 30.0 - 12.0 * clamp01(engine.patient.copd_severity / 0.25)
    baseline_rr = clamp(resp.rr_0, 1.0, rate_limit)
    _depth_index, metabolic_factor = engine.thermal.depth_and_metabolism(
        engine.patient.baseline_temp, _thermal_propofol_ce(engine, targets.prop_ce), targets.mac,
    )
    target_paco2 = resp.paco2_setpoint * resp._pco2_temp_scale_now
    base_va = (
        resp.co2_constant * resp.vco2 * metabolic_factor
        / max(10.0, target_paco2)
        / ((1.0 - resp.copd_alveolar_deadspace) * (1.0 - resp.ppv_alveolar_deadspace))
    )
    # Body mass raises CO2 production without enlarging the lungs, so VT stops
    # at 8 mL/kg predicted body weight (tapering to 6 mL/kg PBW in severe obesity
    # to avoid excessive peak pressures) and the rate rises instead.
    vt_per_kg_pbw = 0.008 - 0.002 * clamp01((engine.patient.bmi - 35.0) / 15.0)
    max_vt = min(0.8, vt_per_kg_pbw * engine.patient.predicted_body_weight())
    vent_vt = clamp(resp.vd_deadspace + base_va / baseline_rr, 0.25, max_vt)
    unclamped_vt = vent_vt
    for _ in range(8):
        seq_ds = resp.sequential_alveolar_deadspace(max(0.0, vent_vt - resp.vd_deadspace))
        target_va = base_va / max(0.2, 1.0 - seq_ds)
        unclamped_vt = resp.vd_deadspace + target_va / baseline_rr
        vent_vt = clamp(unclamped_vt, 0.25, max_vt)
    if unclamped_vt > max_vt:
        seq_ds = resp.sequential_alveolar_deadspace(max(0.0, vent_vt - resp.vd_deadspace))
        target_va = base_va / max(0.2, 1.0 - seq_ds)
        vent_rr = min(rate_limit, max(baseline_rr, target_va / max(0.05, vent_vt - resp.vd_deadspace)))
    else:
        vent_rr = baseline_rr
    engine.set_vent_settings(rr=vent_rr, vt=vent_vt, peep=5.0, ie="1:2", mode="VCV")
    engine.set_vent_power(True)


def _seed_steady_state_subsystems(
    engine: SimulationEngine,
    profile: StartupProfile,
    targets: StartupTargets,
    *,
    nominal_patient: Patient | None = None,
) -> tuple[dict[str, Any], dict[str, TCIController]]:
    engine.set_vaporizer(0.0)
    engine.set_fgf(profile.fgf_o2_l_min, profile.fgf_air_l_min, 0.0)
    engine.infusion_rates["propofol"] = 0.0
    engine.infusion_rates["remi"] = 0.0
    engine.infusion_rates["fentanyl"] = 0.0
    engine.infusion_rates["nore"] = 0.0

    p = engine.patient
    engine.state.temp_c = p.baseline_temp
    runtime_core.update_pk_covariates(engine, engine.hemo.base_co_l_min)
    if nominal_patient is None:
        nominal_patient = Patient(age=p.age, weight=p.weight, height=p.height, sex=p.sex)
    nominal_pk: dict[str, Any] = {}
    seeded_tci: dict[str, TCIController] = {}
    for key, target_ce, keep_infusion in (
        ("propofol", targets.prop_ce, True),
        ("remi", targets.remi_ce, profile.opioid_infusion),
        ("fentanyl", targets.fentanyl_ce, profile.opioid_infusion),
    ):
        if target_ce <= 0.0:
            continue
        if engine.config.tci_enabled and keep_infusion:
            rate, reusable_ctrl = _seed_tci_history(
                engine, key, target_ce, profile.history_minutes,
            )
            engine.infusion_rates[key] = rate
            if reusable_ctrl is not None:
                seeded_tci[key] = reusable_ctrl
        else:
            nom_model = get_drug_spec(key).pk_model(nominal_patient, engine.config)
            ref_history = _infusion_history(nom_model, profile.history_minutes)
            rate_per_min = target_ce / float(ref_history[-1])
            nom_model.set_state_vector(ref_history * rate_per_min)
            engine.pk[key].set_state_vector(_infusion_history(engine.pk[key], profile.history_minutes) * rate_per_min)
            engine.infusion_rates[key] = _maintenance_rate(nom_model, target_ce) if keep_infusion else 0.0
            if keep_infusion and not engine.config.tci_enabled:
                nominal_pk[key] = nom_model
    initial_mac_sevo = (
        targets.mac * engine.pk_sevo.mac_at_temp(engine.patient.baseline_temp) / engine.pk_sevo.mac_age
        if profile.primary_hypnotic == "volatile"
        else 0.0
    )
    engine.resp.initialize_drug_effects(
        engine.pk["propofol"].state.ce_resp,
        engine.pk["remi"].state.ce_resp,
        engine.pk["fentanyl"].state.ce,
        unconscious=1.0,
        mac_sevo=initial_mac_sevo,
    )
    remi_ce_init = engine.pk["remi"].state.ce
    fent_ce_init = engine.pk["fentanyl"].state.ce
    engine.opioid_toxicity.seed_steady_state(
        fentanyl_ce=fent_ce_init,
        remi_ce=remi_ce_init,
        opioid_ce_raw=remi_ce_init + fent_ce_init * FENTANYL_REMI_POTENCY,
    )
    prop_cp = engine.pk["propofol"].state.c1
    remi_cp = engine.pk["remi"].state.c1
    slow_opioid_ce = engine.pk["fentanyl"].state.ce * FENTANYL_REMI_POTENCY
    engine.pk_nore.update_propofol(prop_cp)
    engine.pk_nore.equilibrate_endogenous()
    peep_init = engine.vent.settings.peep
    if (
        engine.hemo.trendelenburg_level > 0.0
        or engine.hemo.reverse_trend_level > 0.0
        or engine.hemo.prone_level > 0.0
        or engine.hemo.sitting_level > 0.0
    ):
        engine.aeration.chest_wall_stiffness = engine.hemo.position_chest_wall_stiffness_scale()
        engine.aeration.chest_wall_elastance_add = engine._combined_chest_wall_elastance_add(peep=peep_init)
        engine.aeration.lung_elastance_add = engine._trend_lung_elastance_add(peep=peep_init)
        engine.aeration.closing_pressure_add = engine._combined_closing_pressure_add()
        engine.aeration.airway_opening_pressure_add = engine._trend_airway_opening_pressure_add()
        engine.aeration.position_frc_scale = engine.hemo.position_frc_scale
        engine.aeration.prone_vq_homogenization = engine.hemo.prone_level
        engine._sync_resp_mech_after_aeration_jump()
        engine._sync_lung_frc_from_aeration()
    pit_init = (
        engine.hemo.config.pit_0
        + CMH2O_TO_MMHG * engine.hemo.config.paw_transmission * (peep_init + 3.0)
        + engine.hemo.trend_pit_add_mmhg
    )
    engine.hemo.initialize_steady_state(
        prop_cp,
        remi_cp,
        engine.pk_nore.state.ce,
        mac_sevo=initial_mac_sevo,
        remifentanil_cp=remi_cp,
        ce_slow_opioid=slow_opioid_ce,
        pit=pit_init,
        peep_cmH2O=peep_init,
        temp_c=engine.patient.baseline_temp,
        shivering=engine.thermal.shiver_level,
    )
    fi_agent = 0.0
    if profile.primary_hypnotic == "volatile":
        fi_agent = _seed_volatile_history(engine, targets, profile.history_minutes)
        # Start at the untreated anesthetic steady state so the hidden settle
        # handles only circuit and monitor transients.
        mac_sevo_art = engine.pk_sevo.state.p_art * 100.0 / engine.pk_sevo.mac_age
        if abs(mac_sevo_art - initial_mac_sevo) > 1e-9:
            engine.hemo.initialize_steady_state(
                prop_cp,
                remi_cp,
                engine.pk_nore.state.ce,
                mac_sevo=mac_sevo_art,
                remifentanil_cp=remi_cp,
                ce_slow_opioid=slow_opioid_ce,
                pit=pit_init,
                peep_cmH2O=peep_init,
                temp_c=engine.patient.baseline_temp,
                shivering=engine.thermal.shiver_level,
            )
            fi_agent = _seed_volatile_history(engine, targets, profile.history_minutes)
        engine.tof_pd.seed_volatile_equilibration(
            engine.pk_sevo.state.mac, engine.pk_n2o.state.mac,
        )
    o2_uptake = _oxygen_uptake_l_min(engine, targets)
    engine.circuit.equilibrate(o2_uptake, fi_agent)
    engine.resp.equilibrate_oxygen(
        engine.circuit.composition.fio2,
        1.0,
        engine.vent.settings.peep,
        fin2=engine.circuit.composition.fin2,
        shunt_fraction=engine.aeration.shunt_fraction,
        airway_opening_pressure_add=engine.aeration.airway_opening_pressure_add,
    )
    # Tissue CO2 belongs to the same maintenance history as the seeded drugs.
    engine.resp.equilibrate_blood_gases(
        engine.hemo.state.co,
        o2_uptake * engine.resp.rq,
    )
    return nominal_pk, seeded_tci


def _infusion_history(pk_model, duration_min: float) -> np.ndarray:
    """Return the compartment concentrations after duration_min of infusion at one unit per minute."""
    A, B = pk_model.get_ss_matrices()
    return ((np.eye(A.shape[0]) - expm(A * duration_min)) @ np.linalg.solve(-A, B))[:, 0]


def _maintenance_rate(pk_model, target_ce: float) -> float:
    """Return the infusion rate (model units/s) that holds C1 == target_ce."""
    vec = pk_model.state_vector()
    rate_per_min = pk_model.elimination_clearance * target_ce
    for idx, (v, cl) in enumerate(((pk_model.v2, pk_model.cl2), (pk_model.v3, pk_model.cl3)), start=1):
        if v > 0.0 and cl > 0.0:
            rate_per_min += cl * max(0.0, target_ce - float(vec[idx]))
    return rate_per_min / 60.0


def _seed_tci_history(
    engine: SimulationEngine, key: str, target_ce: float, duration_min: float,
) -> tuple[float, TCIController | None]:
    """Simulate duration_min of effect-site TCI at target_ce; return (rate, reusable_controller)."""
    spec = get_drug_spec(key)
    max_rate = _tci_max_rate(spec).internal_rate(engine.patient.weight)
    pk_model = engine.pk[key]
    pump = engine.pump_pk.get(key, pk_model)
    engine_sampling = max(engine.config.dt, 0.1)
    engine_control = max(10.0, engine_sampling)
    reuse_ctrl = (
        abs(max(1, math.ceil(engine_control / engine_sampling - 1e-9)) * engine_sampling - 10.0) <= 1e-9
    )
    ctrl = TCIController(
        pump,
        target_compartment="effect_site",
        max_rate=max_rate,
        sampling_time=engine_sampling if reuse_ctrl else 10.0,
        control_time=10.0,
    )
    ctrl.set_target(target_ce)
    A_pump, B_pump = pump.get_ss_matrices()
    Ad_pump, Bd_pump = _discretize(A_pump / 60.0, B_pump, 10.0)
    Bd_pump_col = Bd_pump[:, 0]
    x_pump = pump.state_vector()
    if pump is not pk_model:
        A_pk, B_pk = pk_model.get_ss_matrices()
        Ad_pk, Bd_pk = _discretize(A_pk / 60.0, B_pk, 10.0)
        Bd_pk_col = Bd_pk[:, 0]
        x_pk = pk_model.state_vector()
    steps = max(1, round(duration_min * 60.0 / 10.0))
    rate = 0.0
    for _ in range(steps):
        ctrl.x = x_pump[:, None]
        rate = ctrl._control_rate()
        x_pump = Ad_pump @ x_pump + Bd_pump_col * rate
        if pump is not pk_model:
            x_pk = Ad_pk @ x_pk + Bd_pk_col * rate
    pump.set_state_vector(x_pump)
    if pump is not pk_model:
        pk_model.set_state_vector(x_pk)
    if reuse_ctrl:
        ctrl._time = 0.0
        ctrl._next_update = 0.0
        ctrl.infusion_rate = rate
        ctrl.sync_state_estimate(pump)
        return rate, ctrl
    return rate, None


def _oxygen_uptake_l_min(engine: SimulationEngine, targets: StartupTargets) -> float:
    _, metabolic_factor = engine.thermal.depth_and_metabolism(
        engine.patient.baseline_temp, _thermal_propofol_ce(engine, targets.prop_ce), targets.mac,
    )
    return engine.resp.vco2 * metabolic_factor / engine.resp.rq / 1000.0


def _seed_volatile_history(engine: SimulationEngine, targets: StartupTargets, duration_min: float) -> float:
    """Seed tissue partial pressures after an anesthetic maintenance history.

    Sets the vaporizer to the dial that holds alveolar partial pressure constant
    at the seeded uptake, and returns the inspired fraction.
    """
    target_mac = targets.mac
    pk = engine.pk_sevo
    state = pk.state
    corrected_mac = pk.mac_at_temp(engine.patient.baseline_temp)
    p_art = corrected_mac * target_mac / 100.0
    q_co = max(engine.hemo.state.co, 0.1)
    shunt = clamp(engine.aeration.shunt_fraction, 0.0, 0.9)
    f_vrg, f_mus, f_fat = pk.flow_fractions(q_co)
    temp_c = float(engine.patient.baseline_temp)
    lambda_bg_now = pk.lambda_b_g_at_temp(temp_c)
    fat_tb_scale = math.sqrt(pk.lambda_b_g / lambda_bg_now) if lambda_bg_now > 0.0 else 1.0
    q_vrg = q_co * f_vrg
    if pk._hepatic_clearance_int > 0.0 and q_vrg > 0.0:
        q_hep = 0.36 * q_vrg
        temp_met = 2.0 ** ((clamp(temp_c, 18.0, 42.0) - 37.0) / 10.0) if temp_c != 37.0 else 1.0
        cl_int = pk._hepatic_clearance_int * temp_met
        cl_hep = (q_hep * cl_int) / (q_hep + cl_int)
        k_met = cl_hep / (pk.v_vrg * pk.lambda_t_b_vrg)
    else:
        k_met = 0.0
    fat_tb_now = pk.lambda_t_b_fat * fat_tb_scale
    k_vrg = (q_vrg / pk.v_vrg) / pk.lambda_t_b_vrg
    k_vrg_pvf = (pk.d_pvf / (pk.v_vrg * pk.lambda_t_b_vrg)) if (pk.d_pvf > 0.0 and pk.v_pvf > 0.0) else 0.0
    k_pvf = (pk.d_pvf / (pk.v_pvf * fat_tb_now)) if (pk.d_pvf > 0.0 and pk.v_pvf > 0.0) else 0.0
    k_vrg_tot = k_vrg + k_met + k_vrg_pvf
    if k_pvf > 0.0 and k_vrg_tot > 0.0:
        pvf_inf = p_art * (k_vrg / max(1e-12, k_vrg + k_met))
        k_pvf_eff = k_pvf * (k_vrg + k_met) / k_vrg_tot
        state.p_pvf = pvf_inf * -math.expm1(-k_pvf_eff * duration_min)
        vrg_target = (k_vrg * p_art + k_vrg_pvf * state.p_pvf) / k_vrg_tot
        state.p_vrg = vrg_target * -math.expm1(-k_vrg_tot * duration_min)
    else:
        vrg_eq = (k_vrg / k_vrg_tot) if k_vrg_tot > 0.0 else 1.0
        state.p_pvf = 0.0
        state.p_vrg = p_art * vrg_eq * -math.expm1(-k_vrg_tot * duration_min)
    state.p_mus = p_art * -math.expm1(-(q_co * f_mus / pk.v_mus / pk.lambda_t_b_mus) * duration_min)
    state.p_fat = p_art * -math.expm1(-(q_co * f_fat / pk.v_fat / fat_tb_now) * duration_min)
    state.p_brain = p_art * -math.expm1(-pk.brain_equilibration_rate_min(q_co) * duration_min)
    state.p_ven = f_vrg * state.p_vrg + f_mus * state.p_mus + f_fat * state.p_fat
    state.p_alv = clamp01((p_art - shunt * state.p_ven) / max(0.1, 1.0 - shunt))
    state.p_art = (1.0 - shunt) * state.p_alv + shunt * state.p_ven
    state.p_art_upper = state.p_art
    state.p_art_lower = state.p_art
    state.mac = state.p_brain * 100.0 / corrected_mac

    # Lung balance VA (Fi - FA) = (1 - s) Q λ (FA - Fv), then STPD circle balance
    # vapor_flow - uptake = (FGF + vapor_flow - total_uptake) * Fi.
    settings = engine.vent.settings
    vt_alv_l = max(0.0, settings.tv / 1000.0 - engine.resp.vd_deadspace)
    seq_ds = engine.resp.sequential_alveolar_deadspace(vt_alv_l)
    va = (
        settings.rr
        * vt_alv_l
        * (1.0 - engine.resp.copd_alveolar_deadspace)
        * (1.0 - engine.resp.ppv_alveolar_deadspace)
        * (1.0 - seq_ds)
        * engine.airway_status.ventilation_efficiency
    )
    pk._temp_c = float(engine.patient.baseline_temp)
    uptake_btps = q_co * (1.0 - shunt) * pk.lambda_b_g_at_temp(engine.patient.baseline_temp) * (state.p_alv - state.p_ven)
    fi_agent = clamp01(state.p_alv + uptake_btps / max(va, 0.1))
    alv_ds = clamp(
        1.0 - (1.0 - engine.resp.copd_alveolar_deadspace) * (1.0 - engine.resp.ppv_alveolar_deadspace),
        0.0,
        0.95,
    )
    state.p_ds = fi_agent
    state.p_et = clamp01((1.0 - alv_ds) * state.p_alv + alv_ds * state.p_ds)
    uptake_stpd = uptake_btps * engine.resp._btps_to_stpd
    fgf = max(engine.circuit.fgf_total(), 0.1)
    o2_up = _oxygen_uptake_l_min(engine, targets)
    vapor_flow = max(0.0, (fgf - o2_up) * fi_agent / max(1e-6, 1.0 - fi_agent) + uptake_stpd)
    dial_pct = 100.0 * vapor_flow / (fgf + vapor_flow)
    engine.set_vaporizer(dial_pct)
    return fi_agent


class _SilentSettleRng:
    """Suppress stochastic arrhythmia triggers during hidden steady-state equilibration."""

    def exponential(self) -> float:
        return math.inf

    def random(self) -> float:
        return 1.0


def _run_hidden_settle(
    engine: SimulationEngine,
    profile: StartupProfile,
    targets: StartupTargets,
    *,
    nominal_pk: dict[str, Any] | None = None,
    nominal_patient: Patient | None = None,
) -> None:
    """Run a short settle for circuit and physiology transients without visible side effects."""
    saved_hemo_config = engine.hemo.config
    saved_maintenance_rate = engine.maintenance_fluid_rate_ml_min
    saved_time = engine.state.time
    saved_vaporizer_level = engine.vaporizer.state.level
    saved_arr_rng = engine.arrhythmias.rng
    engine.arrhythmias.rng = cast(Any, _SilentSettleRng())
    engine.hemo.config = replace(saved_hemo_config, vol_clearance=0.0)
    engine.maintenance_fluid_rate_ml_min = 0.0

    nom_pk = nominal_pk or {}
    if nominal_patient is None:
        p = engine.patient
        nominal_patient = Patient(age=p.age, weight=p.weight, height=p.height, sex=p.sex)
    nominal_bv_l = nominal_patient.estimate_blood_volume() / 1000.0
    # Capnograph and EtCO2 readout latch within ~2-3 breaths (~15 s), so only
    # collect 100 Hz airway samples during the final settle window (at profile.settle_dt_seconds).
    # Earlier quiet settle seconds can use 2 s outer steps to cut per-step overhead.
    total_s = max(profile.settle_dt_seconds, profile.settle_seconds)
    capno_window_s = min(total_s, 15.0)
    pre_s = max(0.0, total_s - capno_window_s)
    step_plan: list[tuple[float, bool]] = []
    coarse_dt = max(profile.settle_dt_seconds, 2.0)
    rem = pre_s
    while rem > 1e-9:
        dt_step = min(coarse_dt, rem)
        step_plan.append((dt_step, False))
        rem -= dt_step
    capno_steps = max(1, round(capno_window_s / profile.settle_dt_seconds))
    capno_dt = capno_window_s / capno_steps
    for _ in range(capno_steps):
        step_plan.append((capno_dt, True))
    for step_dt, collect_capno in step_plan:
        runtime_core.update_shivering(engine, step_dt)
        thermal = engine.thermal
        thermal.depth_index, thermal.metabolic_factor = thermal.depth_and_metabolism(
            engine.patient.baseline_temp,
            projection_core.thermal_hypnotic_ce(engine),
            projection_core.thermal_mac(engine),
            shiver_level=thermal.shiver_level,
            ce_dex=engine._pk_dexmedetomidine.state.ce_response,
        )
        runtime_core.update_pk_covariates(engine, engine.state.co)
        if nom_pk:
            # Keep nominal manual-infusion reference free of patient disease covariates
            # while still matching normal anesthetized cardiac-output suppression.
            co_ratio = clamp(max(0.0, engine.state.co) / max(0.1, engine.hemo.base_co_l_min), 0.75, 1.0)
            for nom_model in nom_pk.values():
                nom_model.update_hemodynamics(
                    1.0, co_ratio, 1.0,
                    blood_volume_l=nominal_bv_l,
                )
        if engine.config.tci_enabled:
            runtime_core.step_tci(engine, step_dt)
        else:
            for key, target_ce in (("propofol", targets.prop_ce), ("remi", targets.remi_ce)):
                if target_ce > 0.0:
                    ref_model = nom_pk.get(key, engine.pk[key])
                    rate = _maintenance_rate(ref_model, target_ce)
                    engine.infusion_rates[key] = rate
                    if ref_model is not engine.pk[key]:
                        ref_model.step(step_dt, rate)
        fi_sevo, fi_n2o = runtime_core.step_machine(engine, step_dt)
        runtime_core.update_airway_complications(engine, 0.0)
        runtime_core.step_pk(engine, step_dt, fi_sevo, fi_n2o, engine.state.co)
        engine._tol_current = projection_core.stimulus_tolerance(engine)
        spec = engine.disturbances.spec
        stimulus = (
            runtime_core._ZERO_DISTURBANCE
            if spec is None or spec.finite
            else runtime_core.stimulus_effects(engine, step_dt)
        )
        physiology = runtime_core.step_physiology(
            engine, step_dt, stimulus,
            collect_samples=collect_capno,
            record_flow_deltas=collect_capno,
        )
        projection_core.project_runtime_physiology(engine, physiology)
        hemo_state = physiology.hemo_state
        engine.cerebral.step(
            step_dt,
            hemo_state.perfusion_map,
            engine.state.hb_g_dl,
            engine.state.sao2,
            physiology.resp_state.pa_co2_37,
            physiology.resp_state.ph_37,
            venous_pressure=hemo_state.venous_pressure,
            temp_c=engine.state.temp_c,
            anesthetic_depth=clamp01(engine.thermal.depth_index),
            volatile_luxury=clamp01(engine.state.mac_sevo + 0.5 * engine.state.mac_n2o),
            glucose_mg_dl=engine.glucose.arterial_glucose_mg_dl,
            trendelenburg_level=engine.hemo.trendelenburg_level,
            reverse_trend_level=engine.hemo.reverse_trend_level,
            prone_level=engine.hemo.prone_level,
            sitting_level=engine.hemo.sitting_level,
            head_hydrostatic_offset_mmhg=engine.hemo.head_hydrostatic_offset_mmhg,
        )
        if collect_capno:
            engine.state.capno_co2 = float(
                monitor_core.compute_capno_value(engine, physiology.resp_state, step_dt)[-1]
            )
        engine.state.time += step_dt

    engine.arrhythmias.rng = saved_arr_rng
    engine.arrhythmias.reset()
    engine.hemo.config = saved_hemo_config
    engine.maintenance_fluid_rate_ml_min = saved_maintenance_rate
    engine.vaporizer.state.level = saved_vaporizer_level
    engine.resp.gas_transport.reset_counters()
    engine.resp.oxygen_deficit_l = 0.0
    engine.state.temp_c = engine.patient.baseline_temp
    # Redistribution belongs to the maintenance history, not the visible start.
    engine.thermal.settle_at_depth()
    engine.state.shivering = float(engine.thermal.shiver_level)
    engine.hemo._shiver_level = float(engine.thermal.shiver_level)
    # Clear hidden-settle drift from acute organ/edema/hypoglycemic-epi/lactate accumulators.
    engine.hemo.reset_settle_accumulators(
        engine.pk_nore.state.ce, engine.state.temp_c, engine.sepsis.severity,
    )
    engine.glucose.reset_to_baseline(
        engine.hemo.fluids,
        anesthetic_depth=clamp01(engine.thermal.depth_index),
        temp_c=engine.state.temp_c,
    )
    lac_base = engine.lactate.base_removed_mmol
    if lac_base != 0.0:
        engine.resp.remove_buffer_base(-lac_base, venous_only=False)
    engine.lactate.reset(delivered_mmol=engine.hemo.fluids.infused_l_lactate_mmol)
    engine.coagulation.reset()
    engine.state.glucose = float(engine.glucose.arterial_glucose_mg_dl)
    engine.state.lactate = float(engine.lactate.arterial_concentration)
    engine.state.ph = float(engine.resp.state.ph)
    engine.state.hco3 = float(engine.resp.state.hco3)
    engine.state.base_excess = float(engine.resp.state.base_excess)
    engine.cerebral.reset_injury_state()
    engine._pulseless_s = 0.0
    engine._circulation_lost_logged = False
    engine._tci_delivered_total.clear()
    engine._tci_last_delivery_time.clear()
    engine._tci_delivery_spans.clear()
    engine._pending_auto_feedback.clear()
    engine.pk_sevo.cumulative_metabolized_l = 0.0
    engine.hemo.total_osmotic_plasma_shift_ml = 0.0
    engine.vent.breath_count = 0
    engine.state.time = saved_time
    # Refresh hemodynamic caches, pulmonary pressures, cerebral baseline, BIS, and
    # arterial monitors after clearing acute hidden-settle accumulators.
    for _ in range(2):
        engine.hemo.invalidate_state_cache()
        engine._sync_pulmonary_pressures(settle_pulmonary_transit=False)
        hs_post = engine.hemo.state
        engine.hemo._last_intrinsic_co = hs_post.intrinsic_co
        engine.hemo._prev_map = hs_post.perfusion_map
        engine.hemo._prev_co = hs_post.co
        engine.hemo.renal_perfusion = engine.hemo._compute_renal_perfusion(
            hs_post.map, hs_post.co, engine.sepsis.severity,
        )
    hs_post = engine.hemo.state
    projection_core.project_hemodynamics(engine, hs_post)
    engine.cerebral.seed_steady_state(
        hs_post.perfusion_map,
        engine.state.hb_g_dl,
        engine.state.sao2,
        engine.resp.state.pa_co2_37,
        engine.resp.state.ph_37,
        venous_pressure=hs_post.venous_pressure,
        temp_c=engine.state.temp_c,
        anesthetic_depth=clamp01(engine.thermal.depth_index),
        volatile_luxury=clamp01(engine.state.mac_sevo + 0.5 * engine.state.mac_n2o),
        glucose_mg_dl=engine.glucose.arterial_glucose_mg_dl,
        trendelenburg_level=engine.hemo.trendelenburg_level,
        reverse_trend_level=engine.hemo.reverse_trend_level,
        prone_level=engine.hemo.prone_level,
        sitting_level=engine.hemo.sitting_level,
        head_hydrostatic_offset_mmhg=engine.hemo.head_hydrostatic_offset_mmhg,
    )
    prop_bis, adj_bis, eto_bis, midaz_bis, remim_bis = projection_core.bis_hypnotic_inputs(engine)
    drug_bis = engine.bis.compute_bis(
        engine.bis._effective_hypnotic_ce(
            prop_bis, adj_bis, eto_bis, midaz_bis, mac_sevo=engine.state.mac_sevo,
            ce_dex=engine.state.dexmedetomidine_ce, ce_opioid=engine.state.opioid_ce,
            ce_remimazolam=remim_bis,
        ),
        engine.state.mac_sevo,
        engine.state.ketamine_ce,
        engine.state.opioid_ce,
        temp_c=engine.state.temp_c,
    )
    nx_scale = 1.0 - 0.55 * engine.neuraxial.unconsciousness
    eff_cortical = engine.cerebral.cortical_function * nx_scale
    engine.bis.initialize(
        drug_bis,
        cortical_function=eff_cortical,
        ce_prop=prop_bis,
        ce_adjunct=adj_bis,
        ce_etomidate=eto_bis,
        ce_midazolam=midaz_bis,
        ce_remimazolam=remim_bis,
        mac_sevo=engine.state.mac_sevo,
        ce_ketamine=engine.state.ketamine_ce,
        ce_opioid=engine.state.opioid_ce,
        temp_c=engine.state.temp_c,
        ce_dex=engine.state.dexmedetomidine_ce,
    )
    bis_stim = runtime_core.stimulus_effects(engine, 0.0).bis if engine.disturbance_active else 0.0
    bis_val = float(clamp((drug_bis + bis_stim) * eff_cortical, 0.0, 100.0))
    engine.state.bis = bis_val
    engine.smooth_bis = bis_val
    engine._bis_noise = 0.0
    engine.state.display_bis = bis_val
    engine.state.loc = float(projection_core.loss_of_response(engine))
    projection_core.seed_arterial_monitors(
        engine, hs_post, hr=engine.state.hr, map_mmhg=engine.state.map, sv_ml=engine.state.sv,
    )


def _attach_startup_controllers(
    engine: SimulationEngine,
    targets: StartupTargets,
    *,
    seeded_tci: dict[str, TCIController] | None = None,
) -> None:
    """Attach TCI controllers before the hidden settle so they hold the seeded targets through equilibration."""
    projection_core.sync_pk_state(engine)
    for key, target_ce in (("propofol", targets.prop_ce), ("remi", targets.remi_ce)):
        if target_ce > 0.0:
            if seeded_tci is not None and key in seeded_tci:
                engine.tci[key] = seeded_tci[key]
                engine._tci_accumulators.pop(key, None)
            engine.enable_tci(key, target_ce, mode="effect_site")
