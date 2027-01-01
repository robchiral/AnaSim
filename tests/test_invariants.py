"""Cross-module physical, numerical, monitor, and clinical interaction invariants.

These tests target failure classes that single-module unit tests miss:
domain-corner steady-state drift, zero-flow arterial isolation, conservation
laws, composite step-size divergence, RhythmType display invariants, pairwise
pathology x crisis x drug interactions, monitor-bypass parity, and long-duration
multi-system stability.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import pytest

from anasim.core.engine import SimulationEngine
from anasim.core.enums import PULSELESS_RHYTHMS, RhythmType
from anasim.core.state import SimulationConfig
from anasim.patient.patient import Patient
from anasim.physiology.embolism import PulmonaryEmbolismModel
from anasim.physiology.methemoglobin import MethemoglobinModel
from anasim.physiology.neuraxial import NeuraxialModel
from anasim.physiology.pneumothorax import PneumothoraxModel

pytestmark = pytest.mark.invariant


DOMAIN_CORNERS: list[tuple[str, dict[str, Any]]] = [
    ("young_lean_f", dict(age=18.0, weight=50.0, height=165.0, sex="female")),
    ("elderly_small_f", dict(age=85.0, weight=50.0, height=155.0, sex="female")),
    ("morbid_obese_m", dict(age=45.0, weight=195.0, height=182.0, sex="male")),
    ("hypothermic_30c", dict(age=40.0, weight=70.0, height=170.0, sex="male", baseline_temp=30.0)),
    ("febrile_39c", dict(age=40.0, weight=70.0, height=170.0, sex="male", baseline_temp=39.5)),
    ("cirrhosis", dict(age=55.0, weight=70.0, height=170.0, sex="male", hepatic_function=0.5)),
    ("esrd", dict(age=60.0, weight=70.0, height=170.0, sex="male", renal_function=0.05)),
    ("hfref_cad", dict(age=68.0, weight=78.0, height=172.0, sex="male", heart_failure="hfref", coronary_flow_reserve=1.6)),
    ("hfpef_copd", dict(age=72.0, weight=85.0, height=168.0, sex="female", heart_failure="hfpef", copd_severity=1.0)),
    ("t2d_hyperglycemic", dict(age=62.0, weight=92.0, height=172.0, sex="male", type2_diabetes=True, baseline_glucose=210.0)),
    ("term_pregnancy", dict(age=30.0, weight=65.0, height=165.0, sex="female", gestational_age_weeks=39.0, position="left_lateral")),
]

CORE_FINITE_FIELDS = (
    "map", "sbp", "dbp", "hr", "co", "svr", "spo2", "pao2", "pa_co2",
    "ph", "hco3", "base_excess", "lactate", "potassium", "ionized_calcium",
    "glucose", "insulin_mu_l",
    "temp_c", "bis", "tof", "mv", "vt", "rr",
)


def _assert_finite_state(engine: SimulationEngine) -> None:
    s = engine.state
    for name in CORE_FINITE_FIELDS:
        val = getattr(s, name)
        assert math.isfinite(val), f"{name} is not finite: {val}"
    assert s.sbp >= s.map - 1e-6 and s.map >= s.dbp - 1e-6 and s.dbp >= -1e-6
    assert 0.0 <= s.spo2 <= 100.0
    assert 0.0 <= s.bis <= 100.0
    assert 0.0 <= s.tof <= 100.0


@pytest.mark.parametrize("mode", ["awake", "steady_state"])
@pytest.mark.parametrize("label,overrides", DOMAIN_CORNERS, ids=[c[0] for c in DOMAIN_CORNERS])
def test_domain_corner_resting_stability(mode: str, label: str, overrides: dict[str, Any], engine_factory, advance_time):
    """Starting at any Patient domain corner remains finite, non-arresting, and drift-free over 5 min."""
    cfg = SimulationConfig(mode=mode, dt=1.0, rng_seed=1, maintenance_fluid_ml_hr=0.0)
    engine = engine_factory(config=cfg, start=True, **overrides)
    s0 = copy.deepcopy(engine.state)
    advance_time(engine, 300.0, dt=5.0, monitors=False)
    _assert_finite_state(engine)
    s = engine.state
    assert not s.cardiac_arrest, f"{label} ({mode}) arrested at rest"
    assert s.co > 1.0, f"{label} ({mode}) collapsed CO={s.co}"
    assert 7.20 <= s.ph <= 7.56, f"{label} ({mode}) pH={s.ph}"
    assert 22.0 <= s.pa_co2 <= 60.0, f"{label} ({mode}) PaCO2={s.pa_co2}"
    assert abs(s.map - s0.map) < 6.0, f"{label} ({mode}) MAP drifted {s0.map:.2f} -> {s.map:.2f}"
    assert abs(s.hr - s0.hr) < 5.0, f"{label} ({mode}) HR drifted {s0.hr:.2f} -> {s.hr:.2f}"
    assert abs(s.co - s0.co) < 0.5, f"{label} ({mode}) CO drifted {s0.co:.2f} -> {s.co:.2f}"
    assert abs(s.spo2 - s0.spo2) < 3.0, f"{label} ({mode}) SpO2 drifted {s0.spo2:.2f} -> {s.spo2:.2f}"
    assert abs(s.pa_co2 - s0.pa_co2) < 3.5, f"{label} ({mode}) PaCO2 drifted {s0.pa_co2:.2f} -> {s.pa_co2:.2f}"
    assert abs(s.ph - s0.ph) < 0.04, f"{label} ({mode}) pH drifted {s0.ph:.4f} -> {s.ph:.4f}"
    assert abs(s.temp_c - s0.temp_c) < 0.25, f"{label} ({mode}) temp drifted {s0.temp_c:.2f} -> {s.temp_c:.2f}"
    assert abs(s.glucose - s0.glucose) < 3.0, f"{label} ({mode}) glucose drifted {s0.glucose:.2f} -> {s.glucose:.2f}"
    assert abs(s.potassium - s0.potassium) < 0.25, f"{label} ({mode}) K+ drifted {s0.potassium:.3f} -> {s.potassium:.3f}"
    # Normoxic rest must not invent lactic acidosis (guards hypothermic resting-pool drift too).
    assert abs(s.lactate - s0.lactate) < 0.20, f"{label} ({mode}) lactate drifted {s0.lactate} -> {s.lactate}"


def test_zero_flow_arterial_isolation_across_all_iv_inputs(engine_factory, advance_time):
    """During zero-flow VFIB without compressions, IV fluids, blood products, electrolytes,
    coagulants, volatile vaporizer changes, and non-esterase drugs cannot alter arterial
    blood gases, labs, volatile p_art, or effect sites until circulation resumes."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=0.5, rng_seed=1, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    eng.coagulation.state.fibrinogen_g_l = 0.85
    eng.coagulation.state.factor_activity_pct = 35.0
    eng.coagulation.state.platelets_10e9_l = 85.0
    eng.coagulation.sync_hemostasis(temp_c=37.0, ph=7.4, ionized_calcium_mmol_l=1.2)
    eng.trigger_methemoglobinemia("benzocaine", severity=0.8)
    eng.give_spinal(drug="bupivacaine", dose_mg=12.5)
    advance_time(eng, 20.0, dt=0.5, monitors=False)
    eng.set_rhythm("VFIB")
    advance_time(eng, 15.0, dt=0.5, monitors=False)

    abg0 = eng.draw_blood_gas()
    poc0 = eng.measure_glucose()
    panel0 = eng.measure_coag_panel()
    hct0 = eng.state.hct
    ins0 = eng.state.insulin_mu_l
    prop0, roc0 = eng.state.propofol_ce, eng.state.roc_ce
    act0 = eng.state.act_s
    mg0 = eng.state.magnesium
    alb0 = eng.state.albumin_g_l
    phos0 = eng.state.phosphate
    mb_dip0 = eng.methemoglobin.mb_optical_dip
    p_art_sevo0 = eng.pk_sevo.state.p_art
    spinal_depot0 = eng.neuraxial._spinal_depot

    eng.set_vaporizer(8.0)
    eng.set_fgf(10.0, 0.0, 0.0)
    eng.give_saline(1500.0)
    eng.give_fluid(1000.0)
    eng.give_d50w(50.0)
    eng.give_sodium_bicarbonate(50.0)
    eng.give_blood(700.0)
    eng.give_ffp(1000.0)
    eng.give_platelets(500.0)
    eng.give_cryoprecipitate(200.0)
    eng.give_calcium_chloride(1000.0)
    eng.give_magnesium_sulfate(4.0)
    eng.give_drug_bolus("epi", 1000.0)
    eng.give_drug_bolus("roc", 70.0)
    eng.give_drug_bolus("propofol", 140.0)
    eng.give_drug_bolus("heparin", 21000.0)
    eng.give_drug_bolus("protamine", 50.0)
    eng.give_drug_bolus("insulin", 10.0)
    eng.give_drug_bolus("methylene_blue", 105.0)
    eng.place_epidural(True)
    eng.set_epidural_infusion(12.0, drug="bupivacaine", concentration_pct=0.25)
    eng.airway_crisis.trauma_obstruction = 0.4
    trauma0 = eng.airway_crisis.trauma_obstruction
    advance_time(eng, 20.0, dt=0.5, monitors=False)

    abg1 = eng.draw_blood_gas()
    poc1 = eng.measure_glucose()
    panel1 = eng.measure_coag_panel()
    assert abs(abg1.ph - abg0.ph) < 0.005
    assert abs(abg1.pa_co2 - abg0.pa_co2) < 0.25
    assert abg1.hco3 == pytest.approx(abg0.hco3, abs=1e-5)
    assert abs(abg1.sao2 - abg0.sao2) < 0.25
    assert abg1.sodium == pytest.approx(abg0.sodium, abs=1e-6)
    assert abg1.potassium == pytest.approx(abg0.potassium, abs=1e-6)
    assert abg1.chloride == pytest.approx(abg0.chloride, abs=1e-6)
    assert abg1.ionized_calcium == pytest.approx(abg0.ionized_calcium, abs=1e-6)
    assert abg1.lactate == pytest.approx(abg0.lactate, abs=1e-6)
    assert abg1.glucose == pytest.approx(abg0.glucose, abs=1e-6)
    assert poc1.glucose == pytest.approx(poc0.glucose, abs=1e-6)
    assert eng.state.insulin_mu_l == pytest.approx(ins0, abs=1e-6)
    assert abg1.hb == pytest.approx(abg0.hb, abs=1e-9)
    assert eng.state.hct == pytest.approx(hct0, abs=1e-9)
    assert eng.state.magnesium == pytest.approx(mg0, abs=1e-6)
    assert eng.state.albumin_g_l == pytest.approx(alb0, abs=1e-6)
    assert eng.state.phosphate == pytest.approx(phos0, abs=1e-6)
    assert abs(panel1.fibrinogen_g_l - panel0.fibrinogen_g_l) < 1e-6
    assert abs(panel1.platelets_10e9_l - panel0.platelets_10e9_l) < 1e-6
    assert abs(panel1.inr - panel0.inr) < 1e-6
    assert eng.methemoglobin.mb_optical_dip == pytest.approx(mb_dip0)
    assert eng.pk_sevo.state.p_art == pytest.approx(p_art_sevo0, abs=1e-4)
    assert abs(eng.state.propofol_ce - prop0) < 0.05
    assert abs(eng.state.roc_ce - roc0) < 0.05
    assert eng.state.act_s == pytest.approx(act0, abs=0.5)
    assert eng.state.heparin_u_ml == pytest.approx(0.0, abs=1e-6)
    assert eng.state.protamine_ug_ml == pytest.approx(0.0, abs=1e-6)
    assert eng.coagulation.state.protamine_svr_factor == pytest.approx(1.0, abs=1e-6)
    assert eng.hemo._hyperosmolar_svr_factor == pytest.approx(1.0, abs=1e-6)
    assert eng.pk["bupivacaine"].epidural_depot_mg > 0.1
    assert eng.pk["bupivacaine"].state.c1 == 0.0
    assert eng.neuraxial._spinal_depot == pytest.approx(spinal_depot0, abs=1e-9)
    assert eng.airway_crisis.trauma_obstruction >= trauma0 - 1e-4

    # Starting chest compressions restores circulation and delivers queued drugs/electrolytes/heparin/dextrose.
    eng.set_chest_compressions(True)
    advance_time(eng, 45.0, dt=0.5, monitors=False)
    abg2 = eng.draw_blood_gas()
    assert eng.state.epi_ce > 1.0
    assert eng.state.roc_ce > roc0 + 0.5
    assert abg2.ionized_calcium > abg1.ionized_calcium + 0.04
    assert abg2.lactate > abg1.lactate + 0.05
    assert abg2.glucose > abg1.glucose + 10.0
    assert eng.state.insulin_mu_l > ins0 + 10.0
    assert eng.state.act_s > act0 + 100.0
    assert eng.state.heparin_u_ml > 1.0


def test_zero_flow_unit_models_halt_exchange():
    """Zero circulation halts blood-borne PTX, PE, VAE, neuraxial, and MetHb kinetics, while perfused controls advance."""
    ptx = PneumothoraxModel()
    ptx.set_closed_volume(0.30)
    ptx_flow = copy.deepcopy(ptx)
    ptx.step(120.0, ppv_active=False, mean_paw_cmh2o=0.0, peep_cmh2o=0.0, p_alv_n2o=0.70, circulation=0.0)
    ptx_flow.step(120.0, ppv_active=False, mean_paw_cmh2o=0.0, peep_cmh2o=0.0, p_alv_n2o=0.70, circulation=1.0)
    assert ptx.n2o_volume_l == 0.0
    assert ptx_flow.n2o_volume_l > 0.01

    # Existing PE/VAE freeze lysis, washout, and N2O expansion; new onset/entrainment also halt at circ == 0.
    emb_existing = PulmonaryEmbolismModel(reference_weight_kg=70.0)
    emb_existing.start_pe(0.60)
    emb_existing.pe_obstruction = 0.60
    emb_existing.give_thrombolysis()
    emb_existing.start_vae(rate_ml_min=0.0, initial_bolus_ml=60.0)
    emb_existing.stop_vae()
    emb_existing_flow = copy.deepcopy(emb_existing)
    emb_existing.step(120.0, p_alv_n2o=0.70, alveolar_o2_fraction=1.0, heparin_u_ml=0.5, circulation=0.0)
    emb_existing_flow.step(120.0, p_alv_n2o=0.70, alveolar_o2_fraction=1.0, heparin_u_ml=0.5, circulation=1.0)
    assert emb_existing.pe_obstruction == pytest.approx(0.60)
    assert emb_existing.vae_air_ml == pytest.approx(60.0)
    assert emb_existing.vae_n2o_factor == pytest.approx(1.0)
    assert emb_existing_flow.pe_obstruction < 0.58
    assert emb_existing_flow.vae_air_ml < 55.0
    assert emb_existing_flow.vae_n2o_factor > 1.5

    emb_onset = PulmonaryEmbolismModel(reference_weight_kg=70.0)
    emb_onset.start_pe(0.65)
    emb_onset.start_vae(rate_ml_min=80.0, initial_bolus_ml=0.0)
    emb_onset_flow = copy.deepcopy(emb_onset)
    emb_onset.step(60.0, p_alv_n2o=0.5, alveolar_o2_fraction=0.5, circulation=0.0, pulmonary_circulation=0.0)
    emb_onset_flow.step(60.0, p_alv_n2o=0.5, alveolar_o2_fraction=0.5, circulation=1.0, pulmonary_circulation=1.0)
    assert emb_onset.pe_obstruction == 0.0
    assert emb_onset.vae_air_ml == 0.0
    assert emb_onset_flow.pe_obstruction > 0.2
    assert emb_onset_flow.vae_air_ml > 10.0

    nx = NeuraxialModel()
    nx.give_epidural_bolus("bupivacaine", 15.0, 0.5, with_epinephrine=True)
    nx_flow = copy.deepcopy(nx)
    nx.step(120.0, circulation=0.0)
    nx_flow.step(120.0, circulation=1.0)
    assert nx.absorbed_epi_ng_ml == 0.0
    assert nx_flow.absorbed_epi_ng_ml > 0.1

    mh_m = MethemoglobinModel(70.0)
    mh_m.trigger("benzocaine", severity=1.0)
    mh_m.record_methylene_blue_dose(105.0)
    dip0 = mh_m.mb_optical_dip
    ox0 = mh_m.oxidizer_load
    mh_flow = copy.deepcopy(mh_m)
    mh_m.step(120.0, methylene_blue_ce=1.0, circulation=0.0)
    mh_flow.step(120.0, methylene_blue_ce=1.0, circulation=1.0)
    assert mh_m.oxidizer_load == pytest.approx(ox0)
    assert mh_m.mb_optical_dip == pytest.approx(dip0)
    assert mh_flow.oxidizer_load < ox0 - 0.02
    assert mh_flow.mb_optical_dip < dip0 - 5.0


@pytest.mark.parametrize("mode", ["VCV", "PCV", "PCV-VG", "SIMV-VC", "SIMV-PC", "SIMV-VG", "PSV", "CPAP"])
def test_empty_bellows_zero_fgf_collapses_peep_in_every_mode(engine_factory, advance_time, mode: str):
    """Draining the bellows collapses PEEP without oscillation across zero-FGF and severe-leak
    states, draws no phantom O2, empties VT once recoil O2 is consumed, and recovers on refill."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    eng.give_drug_bolus("roc", 70.0)
    eng.set_vent_settings(rr=12, vt=0.5, peep=10.0, ie="1:2", mode=mode, p_insp=18.0, p_support=12.0)
    eng.set_vent_power(True)
    advance_time(eng, 15.0, dt=1.0, monitors=False)
    eng.set_fgf(0.0, 0.0, 0.0)
    eng.circuit.reservoir_volume = 0.0
    o2_0 = eng.resp.gas_transport.oxygen_from_air_l
    advance_time(eng, 15.0, dt=1.0, monitors=False)
    assert eng.state.peep < 0.5, f"mode {mode} bounced PEEP={eng.state.peep} right after collapse"
    if mode == "CPAP":
        assert eng.resp.gas_transport.oxygen_from_air_l <= o2_0 + 1e-6
        # Spontaneously breathing CPAP also cannot deliver phantom VT once the empty bellows has no recoil O2.
        spont = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True)
        spont.set_airway_mode("ETT")
        spont.set_vent_settings(rr=12, vt=0.5, peep=10.0, ie="1:2", mode="CPAP")
        spont.set_vent_power(True)
        advance_time(spont, 15.0, dt=1.0, monitors=False)
        assert spont.state.vt > 200.0
        spont.set_fgf(0.0, 0.0, 0.0)
        spont.circuit.reservoir_volume = 0.0
        o2_spont0 = spont.resp.gas_transport.oxygen_from_air_l
        advance_time(spont, 15.0, dt=1.0, monitors=False)
        assert spont.state.peep < 0.5
        assert spont.resp.gas_transport.oxygen_from_air_l <= o2_spont0 + 1e-6
    if mode == "VCV":
        # Sub-VO2 FGF (0.05 L/min) cannot refill the bellows or restore phantom PEEP.
        eng.set_fgf(0.05, 0.0, 0.0)
        advance_time(eng, 10.0, dt=1.0, monitors=False)
        assert eng.state.peep < 0.5, f"sub-VO2 FGF restored phantom PEEP={eng.state.peep}"
        eng.set_fgf(0.0, 0.0, 0.0)
    if mode in ("VCV", "PSV"):
        # Full recoil-O2 depletion empties delivered VT on representative mandatory and spontaneous modes.
        advance_time(eng, 285.0, dt=1.0, monitors=False)
        assert eng.state.peep < 0.5, f"mode {mode} retained phantom PEEP={eng.state.peep}"
        assert eng.state.vt < 50.0, f"mode {mode} delivered phantom VT={eng.state.vt}"

    if mode == "VCV":
        # Empty bellows with nonzero FGF still collapses PEEP during severe leak and recovers on refill.
        leak = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=4), start=True)
        leak.set_airway_mode("Mask")
        leak.set_mask_seal(0.15)
        leak.set_fgf(0.4, 0.0, 0.0)
        leak.set_vent_settings(rr=18.0, vt=0.70, peep=10.0, ie="1:2", mode="VCV")
        leak.set_vent_power(True)
        advance_time(leak, 40.0, dt=0.5, monitors=False)
        assert leak.circuit.bellows_fraction <= 0.05
        assert leak.state.peep < 5.0
        leak.set_mask_seal(1.0)
        leak.set_fgf(10.0, 0.0, 0.0)
        advance_time(leak, 20.0, dt=0.5, monitors=False)
        assert leak.circuit.bellows_fraction > 0.20
        assert leak.state.peep >= 9.0


@pytest.mark.parametrize(
    "scenario_name,fine_dt,coarse_dt,map_tol,min_ischemia",
    [
        ("mh_vcv", 0.1, 1.0, 2.5, 0.0),
        ("hemorrhage_resuscitation", 0.1, 1.0, 2.5, 0.0),
        ("anaphylaxis_psv", 0.1, 1.0, 2.5, 0.0),
        ("vfib_cpr_epi", 0.1, 1.0, 2.5, 0.0),
        ("hypothermic_shivering", 0.1, 1.0, 2.5, 0.0),
        ("massive_transfusion_ca", 0.1, 1.0, 2.5, 0.0),
        ("pneumoperitoneum_pcv_low_cfr", 0.05, 2.0, 3.0, 0.01),
    ],
)
def test_composite_scenarios_are_step_size_invariant(
    engine_factory,
    advance_time,
    scenario_name: str,
    fine_dt: float,
    coarse_dt: float,
    map_tol: float,
    min_ischemia: float,
):
    """High-stress composite scenarios perturb state off baseline and agree across fine and coarse dt."""
    outcomes = []
    baseline_snap = None
    for dt in (fine_dt, coarse_dt):
        if scenario_name == "mh_vcv":
            eng = engine_factory(
                config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=dt, rng_seed=1),
                start=True,
            )
            if baseline_snap is None:
                baseline_snap = copy.deepcopy(eng.state)
            eng.start_malignant_hyperthermia()
            advance_time(eng, 180.0, dt=dt, monitors=False)
        elif scenario_name == "hemorrhage_resuscitation":
            eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=1), start=True)
            if baseline_snap is None:
                baseline_snap = copy.deepcopy(eng.state)
            eng.hemo.add_volume(-1200.0)
            eng.give_fluid(1000.0)
            eng.set_drug_rate("nore", 0.10 * eng.patient.weight)
            advance_time(eng, 150.0, dt=dt, monitors=False)
        elif scenario_name == "anaphylaxis_psv":
            eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=1), start=True)
            eng.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="PSV", p_support=12.0)
            if baseline_snap is None:
                baseline_snap = copy.deepcopy(eng.state)
            eng.start_anaphylaxis()
            advance_time(eng, 60.0, dt=dt, monitors=False)
            eng.set_drug_rate("epi", 0.08 * eng.patient.weight)
            advance_time(eng, 90.0, dt=dt, monitors=False)
        elif scenario_name == "vfib_cpr_epi":
            eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=1), start=True)
            if baseline_snap is None:
                baseline_snap = copy.deepcopy(eng.state)
            eng.set_rhythm("VFIB")
            advance_time(eng, 20.0, dt=dt, monitors=False)
            eng.set_chest_compressions(True)
            eng.give_drug_bolus("epi", 1000.0)
            advance_time(eng, 90.0, dt=dt, monitors=False)
        elif scenario_name == "hypothermic_shivering":
            eng = engine_factory(
                config=SimulationConfig(mode="awake", dt=dt, rng_seed=1),
                start=True,
                baseline_temp=34.5,
            )
            if baseline_snap is None:
                baseline_snap = copy.deepcopy(eng.state)
            advance_time(eng, 120.0, dt=dt, monitors=False)
        elif scenario_name == "pneumoperitoneum_pcv_low_cfr":
            eng = engine_factory(
                config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=31),
                start=True,
                coronary_flow_reserve=1.0,
            )
            eng.set_vent_settings(mode="PCV", rr=14.0, vt=0.5, p_insp=18.0, peep=8.0, ie="1:2")
            if baseline_snap is None:
                baseline_snap = copy.deepcopy(eng.state)
            eng.start_pneumoperitoneum(16.0)
            advance_time(eng, 60.0, dt=dt, monitors=False)
        else:
            eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=1), start=True)
            if baseline_snap is None:
                baseline_snap = copy.deepcopy(eng.state)
            eng.hemo.add_volume(-1000.0)
            eng.give_blood(1200.0)
            eng.give_calcium_chloride(1000.0)
            advance_time(eng, 120.0, dt=dt, monitors=False)
        _assert_finite_state(eng)
        outcomes.append((eng.state, eng.hemo.coronary.ischemia, eng.thermal.shiver_level))

    assert baseline_snap is not None
    (fine, fine_isch, fine_shiver), (coarse, coarse_isch, coarse_shiver) = outcomes
    if scenario_name == "mh_vcv":
        assert fine.pa_co2 > baseline_snap.pa_co2 + 8.0 and fine.hr > baseline_snap.hr + 20.0
    elif scenario_name == "hemorrhage_resuscitation":
        assert fine.hb_g_dl < baseline_snap.hb_g_dl - 0.8 and abs(fine.map - baseline_snap.map) > 5.0
        assert abs(coarse.hb_g_dl - fine.hb_g_dl) < 0.05
    elif scenario_name == "anaphylaxis_psv":
        assert fine.map < baseline_snap.map - 15.0 and fine.hr > baseline_snap.hr + 20.0
    elif scenario_name == "vfib_cpr_epi":
        assert fine.lactate > baseline_snap.lactate + 0.15 and fine.epi_ce > 50.0
        assert abs(coarse.epi_ce - fine.epi_ce) < 0.02 * fine.epi_ce
        assert abs(coarse.lactate - fine.lactate) < 0.02
    elif scenario_name == "hypothermic_shivering":
        assert fine_shiver > 0.5
        assert abs(coarse_shiver - fine_shiver) < 0.03
    elif scenario_name == "massive_transfusion_ca":
        assert abs(fine.ionized_calcium - baseline_snap.ionized_calcium) > 0.2
        assert abs(coarse.ionized_calcium - fine.ionized_calcium) < 0.02
    assert fine_isch >= min_ischemia
    assert abs(coarse_isch - fine_isch) < 0.05
    assert abs(coarse.map - fine.map) < map_tol
    assert abs(coarse.hr - fine.hr) < 3.0
    assert abs(coarse.pa_co2 - fine.pa_co2) < 1.5
    assert abs(coarse.pao2 - fine.pao2) < 6.0
    assert abs(coarse.mv - fine.mv) < 0.35
    assert abs(coarse.ph - fine.ph) < 0.02
    assert abs(coarse.lactate - fine.lactate) < 0.05
    assert abs(coarse.temp_c - fine.temp_c) < 0.1


def test_rhythm_enum_hemodynamic_projection_invariants(engine_factory, advance_time):
    """Every RhythmType obeys hemodynamic ordering and pulseless flat-pressure invariants."""
    for rhythm in RhythmType:
        eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
        eng.set_rhythm(rhythm.name)
        advance_time(eng, 10.0, dt=0.5, monitors=False)
        _assert_finite_state(eng)
        s = eng.state
        if rhythm in PULSELESS_RHYTHMS:
            assert s.co == 0.0
            assert s.sbp == pytest.approx(s.map, abs=1e-6)
            assert s.dbp == pytest.approx(s.map, abs=1e-6)
        else:
            assert s.sbp >= s.map >= s.dbp


PAIRWISE_STRESS_CASES = [
    pytest.param(dict(heart_failure="hfref", age=68), "hemorrhage", id="hfref_hemorrhage_pressors"),
    pytest.param(dict(heart_failure="hfpef", age=74), "sepsis", id="hfpef_sepsis_nore"),
    pytest.param(dict(copd_severity=1.0, age=65), "anaphylaxis", id="copd_anaphylaxis_epi"),
    pytest.param(dict(weight=190.0, height=182.0, age=42), "mh", id="obese_mh_dantrolene"),
    pytest.param(dict(age=82.0, baseline_temp=29.0), "hypothermic_cpr", id="elderly_hypothermic_cpr"),
    pytest.param(dict(hepatic_function=0.5, age=58), "massive_prbc", id="cirrhosis_massive_prbc"),
    pytest.param(dict(renal_function=0.05, age=62), "sux_esrd", id="esrd_sux_hyperk"),
]


@pytest.mark.parametrize("patient_kw,crisis", PAIRWISE_STRESS_CASES)
def test_pairwise_condition_crisis_clinical_invariants(
    engine_factory, advance_time, patient_kw: dict[str, Any], crisis: str,
):
    """Pairwise combinations of patient conditions, crises, and drugs obey hard clinical laws."""
    if crisis == "hypothermic_cpr":
        eng = engine_factory(
            config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
            start=True,
            **patient_kw,
        )
        eng.set_rhythm("VFIB")
        advance_time(eng, 15.0, dt=1.0, monitors=False)
        eng.set_chest_compressions(True)
        eng.give_drug_bolus("epi", 1000.0)
        advance_time(eng, 180.0, dt=1.0, monitors=False)
        _assert_finite_state(eng)
        # Hypothermic CPR must never restore cortical wakefulness or spontaneous tidal breathing.
        assert eng.state.loc > 0.85
        assert eng.resp.state.neural_rr == 0.0
        return

    maint = "balanced" if crisis == "mh" else "tiva"
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type=maint, dt=1.0, rng_seed=1),
        start=True,
        **patient_kw,
    )
    if crisis == "hemorrhage":
        base_co = eng.state.co
        eng.hemo.add_volume(-0.55 * eng.hemo.blood_volume_0)
        eng.set_drug_rate("nore", 0.30 * eng.patient.weight)
        eng.set_drug_rate("epi", 0.15 * eng.patient.weight)
        advance_time(eng, 120.0, dt=1.0, monitors=False)
        _assert_finite_state(eng)
        # Pressors alone cannot restore normal CO after 55% exsanguination without volume.
        assert eng.state.co < 0.60 * base_co
    elif crisis == "sepsis":
        eng.start_sepsis()
        advance_time(eng, 90.0, dt=1.0, monitors=False)
        untreated = copy.deepcopy(eng)
        eng.give_fluid(1000.0)
        eng.set_drug_rate("nore", 0.25 * eng.patient.weight)
        advance_time(eng, 120.0, dt=1.0, monitors=False)
        advance_time(untreated, 120.0, dt=1.0, monitors=False)
        _assert_finite_state(eng)
        assert eng.state.map > untreated.state.map + 10.0
    elif crisis == "anaphylaxis":
        eng.start_anaphylaxis()
        advance_time(eng, 90.0, dt=1.0, monitors=False)
        untreated = copy.deepcopy(eng)
        eng.set_drug_rate("epi", 0.12 * eng.patient.weight)
        eng.give_fluid(1000.0)
        advance_time(eng, 120.0, dt=1.0, monitors=False)
        advance_time(untreated, 120.0, dt=1.0, monitors=False)
        _assert_finite_state(eng)
        assert eng.state.hr <= 170.0
        assert eng.state.map > untreated.state.map + 5.0
    elif crisis == "mh":
        eng.start_malignant_hyperthermia()
        advance_time(eng, 180.0, dt=2.0, monitors=False)
        assert eng.malignant_hyperthermia.severity > 0.30
        eng.set_vaporizer(0.0)
        eng.set_fgf(10.0, 0.0)
        eng.give_drug_bolus("dantrolene", 2.5 * eng.patient.weight)
        advance_time(eng, 300.0, dt=5.0, monitors=False)
        _assert_finite_state(eng)
        assert eng.malignant_hyperthermia.severity < 0.15
    elif crisis == "massive_prbc":
        ca0 = eng.state.ionized_calcium
        norm_liver = engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="tiva", dt=1.0, rng_seed=42),
            start=True,
        )
        for m in (eng, norm_liver):
            m.blood_infusion_rate_ml_min = 300.0
            m.hemo.add_volume(-1200.0)
            m.give_blood(1800.0)
            advance_time(m, 360.0, dt=5.0, monitors=False)
        _assert_finite_state(eng)
        assert eng.state.ionized_calcium < ca0 - 0.08
        # Impaired hepatic citrate clearance delays post-transfusion ionized-calcium recovery.
        advance_time(eng, 600.0, dt=5.0, monitors=False)
        advance_time(norm_liver, 600.0, dt=5.0, monitors=False)
        assert eng.state.ionized_calcium < norm_liver.state.ionized_calcium - 0.008
    elif crisis == "sux_esrd":
        k0 = eng.state.potassium
        eng.give_drug_bolus("succinylcholine", 1.5 * eng.patient.weight)
        advance_time(eng, 180.0, dt=1.0, monitors=False)
        _assert_finite_state(eng)
        assert eng.state.potassium > k0 + 0.25


def test_asystole_to_rosc_blood_o2_conservation_and_zero_flow_pneumoperitoneum_co2(engine_factory, advance_time):
    """Asystole + crystalloid or pRBC followed by ROSC conserves total blood O2 without PaO2 spike or
    collapse, and zero-flow arrest halts exogenous pneumoperitoneum CO2 absorption."""
    for give_blood in (False, True):
        eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
        eng.set_rhythm(RhythmType.ASYSTOLE)
        advance_time(eng, 10.0, dt=1.0, monitors=False)
        gt = eng.resp.gas_transport
        o2_before_inf = gt.oxygen_l
        hb_before_inf = gt.blood_amount(gt.hb)
        art_o2_0, art_hb_0, art_base_0, art_co2_0 = gt.oxygen[1], gt.hb[1], gt.base[1], gt.co2[1]
        if give_blood:
            eng.hemo.add_volume(1500.0, hematocrit=0.65, label="blood")
        else:
            eng.hemo.add_volume(3000.0, hematocrit=0.0, label="crystalloid")
        advance_time(eng, 10.0, dt=1.0, monitors=False)
        # During zero-flow asystole, neither crystalloid nor pRBC can alter the isolated arterial pool
        # or break total buffer-base accounting against FluidBalance.
        assert gt.oxygen[1] == pytest.approx(art_o2_0, abs=1e-9)
        assert gt.hb[1] == pytest.approx(art_hb_0, abs=1e-9)
        assert gt.base[1] == pytest.approx(art_base_0, abs=1e-9)
        assert gt.co2[1] == pytest.approx(art_co2_0, abs=1e-9)
        assert abs(gt.base_meq - eng.hemo.fluids.base_meq) < 0.05
        if give_blood:
            assert gt.blood_amount(gt.hb) > hb_before_inf + 25.0
            assert gt.oxygen_l > o2_before_inf + 0.15
        else:
            # Zero-flow O2/Hb-free crystalloid must not fabricate O2 or Hb via volume reset.
            assert gt.oxygen_l == pytest.approx(o2_before_inf, abs=1e-3)
            assert gt.blood_amount(gt.hb) == pytest.approx(hb_before_inf, abs=1e-2)
        o2_pre_rosc = sum(c * v for c, v in zip(gt.oxygen, gt.volumes, strict=True))
        eng.set_rhythm(RhythmType.SINUS)
        advance_time(eng, 1.0, dt=1.0, monitors=False)
        o2_post_rosc = sum(c * v for c, v in zip(gt.oxygen, gt.volumes, strict=True))
        assert abs(o2_post_rosc - o2_pre_rosc) < 0.015
        assert 65.0 < eng.state.pao2 < 650.0
        assert eng.state.sao2 > 90.0

    pneumo_ctrl = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    pneumo = copy.deepcopy(pneumo_ctrl)
    pneumo.start_pneumoperitoneum(15.0)
    for m in (pneumo_ctrl, pneumo):
        m.set_rhythm(RhythmType.ASYSTOLE)
        advance_time(m, 5.0, dt=1.0, monitors=False)
    prod_ctrl0 = pneumo_ctrl.resp.gas_transport.produced_l
    prod0 = pneumo.resp.gas_transport.produced_l
    advance_time(pneumo_ctrl, 30.0, dt=1.0, monitors=False)
    advance_time(pneumo, 30.0, dt=1.0, monitors=False)
    assert abs((pneumo.resp.gas_transport.produced_l - prod0) - (pneumo_ctrl.resp.gas_transport.produced_l - prod_ctrl0)) < 1e-6
    for m in (pneumo_ctrl, pneumo):
        m.set_rhythm(RhythmType.SINUS)
    prod_ctrl1 = pneumo_ctrl.resp.gas_transport.produced_l
    prod1 = pneumo.resp.gas_transport.produced_l
    advance_time(pneumo_ctrl, 30.0, dt=1.0, monitors=False)
    advance_time(pneumo, 30.0, dt=1.0, monitors=False)
    assert (pneumo.resp.gas_transport.produced_l - prod1) > (pneumo_ctrl.resp.gas_transport.produced_l - prod_ctrl1) + 0.001


def test_blood_gas_warming_monotonicity_methb_bound_and_37c_continuity(engine_factory, advance_time):
    """Blood-gas MetHb warming preserves SaO2 + MetHb <= 100% across all 5
    sampling sites, cold->37 C monotonicity on the 4 distinct sites (right_radial
    aliases arterial), and continuity across 37.0 C on arterial blood."""
    va = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=3, maintenance_fluid_ml_hr=0.0),
        start=True,
        baseline_temp=32.0,
    )
    va.start_va_ecmo(blood_flow_l_min=3.5, sweep_gas_l_min=3.0, sweep_fio2=0.8)
    va.trigger_methemoglobinemia("benzocaine", severity=0.8)
    va.give_blood(1000.0)
    advance_time(va, 90.0, dt=1.0, monitors=False)
    assert va.state.methb_pct > 5.0
    assert va.state.sao2 + va.state.methb_pct <= 100.1
    for site in ("arterial", "right_radial", "femoral", "pre_oxy", "post_oxy"):
        bg = va.draw_blood_gas(site)
        assert bg.sao2 + bg.methb_pct <= 100.15, f"{site} SaO2+MetHb > 100%"
    assert va.draw_blood_gas("arterial").sao2 <= va.extracorporeal.state.upper_body_sao2 + 1e-6
    assert va.draw_blood_gas("femoral").sao2 <= va.extracorporeal.state.lower_body_sao2 + 1e-6
    assert va.draw_blood_gas("pre_oxy").sao2 < va.extracorporeal.state.pre_oxy_so2 - 0.10
    assert va.draw_blood_gas("post_oxy").sao2 <= va.extracorporeal.state.post_oxy_so2 + 1e-6

    so2_around_37 = []
    for temp in (36.999, 37.0, 37.001):
        va.state.temp_c = temp
        so2_around_37.append(va.draw_blood_gas("arterial").sao2)
    assert max(so2_around_37) - min(so2_around_37) < 0.05


_FOUR_HOUR_PERTURBATIONS = {
    120: lambda engine: engine.give_drug_bolus("Propofol", 200),
    300: lambda engine: engine.start_hemorrhage(500),
    420: lambda engine: (engine.stop_hemorrhage(), engine.give_fluid(1000)),
    540: lambda engine: engine.give_blood(300),
}
_FOUR_HOUR_MONITORED = ("hr", "map", "spo2", "bis", "temp_c", "etco2", "co")


def test_four_hour_case_stays_stable(engine_factory, advance_time):
    """Four-hour TIVA case stays drift-free and finite through routine perturbations with pure Python floats."""
    engine = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", dt=2.0, rng_seed=1),
        start=True,
        age=45,
    )
    initial = {name: getattr(engine.state, name) for name in _FOUR_HOUR_MONITORED}

    samples: dict[str, list[float]] = {name: [] for name in _FOUR_HOUR_MONITORED}
    for minute in range(240):
        advance_time(engine, 60.0, dt=60.0, monitors=False)
        for name in _FOUR_HOUR_MONITORED:
            value = getattr(engine.state, name)
            assert np.isfinite(value), f"{name} is not finite at {(minute + 1) * 60} s"
            samples[name].append(value)

    assert all(abs(hr - initial["hr"]) < 8.0 for hr in samples["hr"])
    assert all(abs(map_ - initial["map"]) < 10.0 for map_ in samples["map"])
    assert abs(samples["map"][-1] - np.median(samples["map"])) < 6.0
    assert all(abs(co - initial["co"]) < 0.6 for co in samples["co"])
    assert all(abs(spo2 - initial["spo2"]) < 2.0 and 97.0 <= spo2 <= 100.0 for spo2 in samples["spo2"])
    # Unheated 4 h TIVA cools passively (~2.2 C), deepening BIS and lowering VCO2/EtCO2 modestly.
    assert all(25.0 <= bis <= 60.0 and abs(bis - initial["bis"]) < 20.0 for bis in samples["bis"])
    assert all(33.5 <= temp <= initial["temp_c"] + 0.5 for temp in samples["temp_c"])
    assert abs(samples["temp_c"][120] - initial["temp_c"]) < 2.0
    assert abs(samples["temp_c"][-1] - initial["temp_c"]) < 3.5
    assert all(25.0 <= etco2 <= 48.0 and abs(etco2 - initial["etco2"]) < 10.0 for etco2 in samples["etco2"])

    # Exercise all routine perturbations over 12 minutes, then run a 20 s full-monitor sweep.
    for sec in range(0, 720, 10):
        event = _FOUR_HOUR_PERTURBATIONS.get(sec)
        if event:
            event(engine)
        advance_time(engine, 10.0, dt=10.0, monitors=False)
    engine.output_buffer.clear()
    for _ in range(40):
        engine.step(0.5)
    assert len(engine.output_buffer) > 0
    assert all(math.isfinite(s.ecg_voltage) and math.isfinite(s.art_pressure) for s in engine.output_buffer)

    for name in _FOUR_HOUR_MONITORED:
        assert np.isfinite(getattr(engine.state, name)), f"{name} is not finite after perturbations"
    # NumPy scalars spread through coupled models and slow every later step.
    internals = (engine.pk["propofol"].state.c1, engine.hemo.blood_volume, engine.resp.state.p_alveolar_co2)
    assert all(type(value) is float for value in internals)


@pytest.mark.parametrize(
    "case",
    [
        "afib_cad_sync_shock",
        "coronary_injury_arrest",
        "nonpulsatile_cpb",
        "disconnected",
        "esophageal",
        "slow_rr",
        "standard_tiva_nmb",
    ],
)
def test_light_monitor_parity_across_critical_states(engine_factory, advance_time, case: str):
    """Light monitor stepping matches full monitor stepping across arrhythmia, ischemia, CPB,
    airway disconnect, esophageal intubation, slow RR, and routine monitor/NMB/RNG tracking."""
    if case == "afib_cad_sync_shock":
        full = engine_factory(
            config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=5),
            start=True,
            coronary_flow_reserve=1.1,
        )
        light = copy.deepcopy(full)
        for eng in (full, light):
            eng.set_rhythm(RhythmType.AFIB)
            eng.charge_defibrillator()
        advance_time(full, 20.0, dt=0.5, monitors=True)
        advance_time(light, 20.0, dt=0.5, monitors=False)
        assert full.hemo.coronary.ischemia > 0.02
        full.defibrillate(synchronized=True)
        light.defibrillate(synchronized=True)
        advance_time(full, 5.0, dt=0.5, monitors=True)
        advance_time(light, 5.0, dt=0.5, monitors=False)
        assert full.state.rhythm_type == light.state.rhythm_type
        assert abs(full.hemo.coronary.ischemia - light.hemo.coronary.ischemia) < 0.02
        return

    if case == "coronary_injury_arrest":
        full = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.1, rng_seed=1), start=True)
        light = copy.deepcopy(full)
        full.hemo.coronary.injury = light.hemo.coronary.injury = 0.96
        advance_time(full, 1.0, dt=0.1, monitors=True)
        advance_time(light, 1.0, dt=0.1, monitors=False)
        assert full._pulseless_s > 0.5
        assert abs(full._pulseless_s - light._pulseless_s) < 1e-6
        return

    if case == "standard_tiva_nmb":
        full = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=19), start=True)
        light = copy.deepcopy(full)
        for eng in (full, light):
            eng.give_drug_bolus("roc", 35.0)
            eng.set_fgf(0.2, 6.0, 0.0)
            eng.nmb.measure(eng.state.time)
        advance_time(full, 40.0, dt=0.5, monitors=True)
        advance_time(light, 40.0, dt=0.5, monitors=False)
        assert light.state.display_spo2 == pytest.approx(full.state.display_spo2, abs=0.5)
        assert light.state.display_bis == pytest.approx(full.state.display_bis, abs=0.2)
        assert set(light.state.alarms.keys()) == set(full.state.alarms.keys())
        assert full.nmb.reading is not None and light.nmb.reading is not None
        assert light.nmb.reading.count == full.nmb.reading.count
        assert light.rng.random() == pytest.approx(full.rng.random(), abs=1e-12)
        return

    full = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=9, arterial_line_enabled=True),
        start=True,
    )
    light = copy.deepcopy(full)
    for eng in (full, light):
        if case == "nonpulsatile_cpb":
            eng.give_drug_bolus("heparin", 25000.0)
            eng.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
            eng.set_cpb_cardioplegia(True)
        elif case == "disconnected":
            eng.set_airway_mode("None")
        elif case == "esophageal":
            eng.set_esophageal_intubation(True, gastric_co2_mmhg=18.0)
            eng.set_vent_power(False)
        elif case == "slow_rr":
            eng.set_vent_settings(rr=1.0, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    duration = 38.0 if case == "slow_rr" else 8.0
    advance_time(full, duration, dt=0.5, monitors=True)
    advance_time(light, duration, dt=0.5, monitors=False)
    if case == "nonpulsatile_cpb":
        assert math.isnan(full.state.art_sbp) and math.isnan(light.state.art_sbp)
        assert math.isnan(full.state.art_dbp) and math.isnan(light.state.art_dbp)
        assert not full.state.spo2_signal_valid and not light.state.spo2_signal_valid
    elif case == "disconnected":
        assert full.state.et_o2 == 0.0 and light.state.et_o2 == 0.0
        assert full.state.et_sevo == 0.0 and light.state.et_sevo == 0.0
        assert full.state.et_mac == 0.0 and light.state.et_mac == 0.0
    elif case == "esophageal":
        assert full.state.display_etco2 == 0.0 and light.state.display_etco2 == 0.0
        advance_time(full, 42.0, dt=1.0, monitors=True)
        advance_time(light, 42.0, dt=1.0, monitors=False)
        assert full.state.apnea_s >= 25.0
        assert light.state.apnea_s == pytest.approx(full.state.apnea_s, abs=1.0)
        assert full.state.alarms["Apnea"]["high"] is True
        assert light.state.alarms["Apnea"]["high"] is True
        assert light.state.art_pressure == pytest.approx(light.state.map, abs=1.0)
    elif case == "slow_rr":
        assert not full.state.etco2_signal_valid and not light.state.etco2_signal_valid


def test_nonfinite_dt_guards_across_models_and_monitors():
    """Non-finite and non-positive dt and flow inputs never hang or poison model/monitor state with NaN."""
    from anasim.extracorporeal.oxygenator import recirculation_fraction
    from anasim.extracorporeal.sequestration import CircuitSequestration
    from anasim.extracorporeal.types import CannulationType
    from anasim.machine.circuit import CircleSystem
    from anasim.monitors.airway import AirwaySensor
    from anasim.monitors.arterial import ArterialWaveformRenderer
    from anasim.monitors.capno import Capnograph, EtCO2Readout
    from anasim.monitors.cardiac_cycle import CardiacCycle, CompressionClock
    from anasim.monitors.ecg import ECGMonitor
    from anasim.monitors.neuromuscular import NeuromuscularMonitor
    from anasim.monitors.spo2 import SpO2Monitor
    from anasim.patient.pd.anesthesia import BISModel
    from anasim.patient.pk_models import HeparinPK
    from anasim.physiology.cerebral import CerebralModel
    from anasim.physiology.coagulation import CoagulationModel
    from anasim.physiology.coronary import CoronaryModel
    from anasim.physiology.disturbances import Disturbances
    from anasim.physiology.events import SeverityRamp
    from anasim.physiology.fatigue import RespiratoryFatigue
    from anasim.physiology.fluids import CrystalloidKinetics
    from anasim.physiology.glucose import GlucoseModel
    from anasim.physiology.lactate import LactateModel
    from anasim.physiology.malignant_hyperthermia import MalignantHyperthermia
    from anasim.physiology.pneumoperitoneum import PneumoperitoneumModel
    from anasim.physiology.resp_mech import RespiratoryMechanics
    from anasim.physiology.resuscitation import Defibrillator
    from anasim.physiology.thermal import ThermalModel

    pt = Patient()
    cc, cclk = CardiacCycle(), CompressionClock()
    sample = cc.seed(70.0, RhythmType.SINUS)
    cap, et_ro = Capnograph(0.15), EtCO2Readout()
    ecg, spo2, aw = ECGMonitor(), SpO2Monitor(), AirwaySensor()
    art, nmb = ArterialWaveformRenderer(40.0), NeuromuscularMonitor()
    cryst, bis = CrystalloidKinetics(), BISModel(pt)
    mh, pnp = MalignantHyperthermia(), PneumoperitoneumModel()
    fat, circ = RespiratoryFatigue(), CircleSystem()
    ramp, cm = SeverityRamp(0.1, 0.1), CoagulationModel()
    rm, seq = RespiratoryMechanics(), CircuitSequestration()
    hep, lac, cer = HeparinPK(pt), LactateModel(pt.weight), CerebralModel(pt.baseline_hb)
    cor, glu = CoronaryModel(3.5, 70.0, 90.0, 8.0), GlucoseModel(lean_mass_kg=55.0, ecf_l=14.0)
    defib, dist, therm = Defibrillator(), Disturbances(), ThermalModel(pt)
    circ.equilibrate(0.5, fi_agent=None)
    assert math.isfinite(circ.composition.fi_agent)
    for bad_dt in (-1.0, 0.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            cc.step(bad_dt, 70.0, RhythmType.SINUS)
        assert math.isfinite(cclk.step(bad_dt, RhythmType.VFIB, rate=100.0).phase)
        assert math.isfinite(cap.step(bad_dt, 0.0, 38.0))
        et_ro.interrupt(bad_dt, disconnected=False, idle_airway=True)
        assert math.isfinite(et_ro.value)
        assert math.isfinite(ecg.step(bad_dt, sample))
        with pytest.raises(ValueError):
            spo2.step(bad_dt, sample, 98.0, 1.0)
        assert math.isfinite(art.step(sample, 80.0, 70.0, dt=bad_dt).pressure)
        nmb.set_repeat(10.0, 0.0)
        nmb.step(bad_dt, 1.0, 1.0)
        assert nmb.reading is None or math.isfinite(nmb.reading.count)
        assert nmb._next_start is None or math.isfinite(nmb._next_start)
        assert all(math.isfinite(v) for v in aw.step(bad_dt, 5.0, 0.0, 0.0))
        v_delta, _, _ = cryst.step(bad_dt, 80.0, 40.0, 1.0, 500.0)
        assert math.isfinite(v_delta)
        assert math.isfinite(bis.step(bad_dt, 3.0, 0.0, cortical_function=1.0))
        assert math.isfinite(hep.step(bad_dt, 0.0).ce)
        assert math.isfinite(lac.step(bad_dt, 0.0, 1.0))
        cer.step(bad_dt, 80.0, 14.0, 98.0, 40.0, 7.4)
        assert math.isfinite(cer.last_cbf_ratio)
        cor.step(bad_dt, 70.0, 120.0, 70.0, 10.0, 14.0, 98.0)
        assert math.isfinite(cor.ischemia)
        assert math.isfinite(glu.step(bad_dt).glucose_mg_dl)
        assert isinstance(defib.status(bad_dt), str)
        assert math.isfinite(dist.compute_dist(bad_dt).svr)
        assert math.isfinite(therm.step_shivering(bad_dt, 35.0, 98.0, 0.0, 1.0))
        mh.step(bad_dt, sevo_mac=1.0, succinylcholine_cp=0.0, dantrolene_ce=0.0)
        assert math.isfinite(mh.severity)
        pnp.step(bad_dt)
        assert math.isfinite(pnp.iap_mmhg)
        fat.step(bad_dt, 0.5, load_scale=1.0)
        assert math.isfinite(fat.fatigue)
        circ.step(bad_dt, 0.0, 0.0, 0.0)
        assert math.isfinite(circ.reservoir_volume)
        assert math.isfinite(ramp.step(bad_dt))
        assert cm.neutralize_step_mg(100.0, 50.0, 3.0, bad_dt) == 0.0
        rm.effort.advance(bad_dt, rm, 0.0)
        assert math.isfinite(rm.effort.pmus()[0])
        seq.step(bad_dt, 3.0, {})
        assert math.isfinite(seq.circuit_age_s)
        assert all(math.isfinite(v) for v in seq.adsorbed_mass.values())
        assert math.isfinite(recirculation_fraction(bad_dt, 5.0, CannulationType.DUAL_LUMEN))
        assert math.isfinite(recirculation_fraction(5.0, bad_dt, CannulationType.DUAL_LUMEN))
        et_ro.update(bad_dt, True, 35.0)
        assert math.isfinite(et_ro.value)
        art.note_compression_baseline(bad_dt)
        assert math.isfinite(art.step_compressions(sample, bad_dt, bad_dt).pressure)
    # LactateModel.step(0.0) must not clear last_cleared_infused_mmol; finite guards on RespMech/exchange_va.
    from anasim.physiology.respiration import RespiratoryModel

    lac.step(10.0, 0.0, 1.0, infused_lactate_mmol=5.0)
    cleared_before = lac.last_cleared_infused_mmol
    assert cleared_before > 0.0
    lac.step(0.0, 0.0, 1.0)
    assert lac.last_cleared_infused_mmol == pytest.approx(cleared_before)
    rm.peep = float("nan")
    assert math.isfinite(rm.pressure_segment((5.0, 0.0), (0.0, 0.0), 10.0).volume(0.1))
    assert math.isfinite(RespiratoryModel(pt).exchange_va(float("nan"), 0.5))

    # CircuitSequestration ignores non-finite c1; standalone metabolic constructors reject NaN/inf.
    from types import SimpleNamespace

    seq_guard = CircuitSequestration()
    fake_pk = SimpleNamespace(state=SimpleNamespace(c1=float("inf")), v1=5.0)
    seq_guard.step(1.0, 3.0, {"propofol": fake_pk})
    assert seq_guard.adsorbed_mass == {}
    for bad in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError):
            GlucoseModel(lean_mass_kg=bad, ecf_l=14.0)
        with pytest.raises(ValueError):
            LactateModel(bad)
        with pytest.raises(ValueError):
            RespiratoryFatigue(bad)


def test_spontaneous_arrest_syncs_all_subsystem_circulation_trackers(engine_factory, monkeypatch):
    """Spontaneous live arrest immediately syncs all subsystem circulation trackers from 1.0 to 0.0."""
    sp = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=6), start=True)
    assert sp.hemo.fluids._circulation == 1.0
    assert sp.lactate._circulation == 1.0
    assert sp.methemoglobin._circulation == 1.0
    assert sp.coagulation._circulation == 1.0
    assert sp.pk["propofol"].circulation == 1.0
    monkeypatch.setattr(sp.arrhythmias, "step", lambda *a, **kw: RhythmType.ASYSTOLE)
    sp.step(0.5)
    assert sp.hemo.rhythm_type == RhythmType.ASYSTOLE
    assert sp.hemo.fluids._circulation == 0.0
    assert sp.lactate._circulation == 0.0
    assert sp.methemoglobin._circulation == 0.0
    assert sp.coagulation._circulation == 0.0
    assert sp.pk["propofol"].circulation == 0.0


def test_zero_flow_action_hooks_and_empty_cpb_reservoir_isolation(engine_factory, advance_time):
    """Zero-flow arrest blocks uncirculated succinylcholine MH unlocking, preserves pending LAST,
    defers VAE bolus until pulmonary flow returns, and stops arterial Mg2+ leaks on dry CPB."""
    eng = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=42),
        start=True,
    )
    eng.set_rhythm("ASYSTOLE")
    eng.give_drug_bolus("succinylcholine", 100.0)
    assert eng._last_succinylcholine_time is None
    with pytest.raises(ValueError, match="Malignant hyperthermia requires"):
        eng.start_malignant_hyperthermia()

    eng.trigger_last_crisis("bupivacaine", 100.0)
    advance_time(eng, 70.0, dt=1.0, monitors=False)
    assert eng._last_crisis_pending is True
    assert eng.event_active("last_crisis") is True

    eng.start_venous_air_embolism(rate_ml_min=55.0, initial_bolus_ml=45.0)
    assert eng.embolism.vae_air_ml == 0.0
    assert eng.embolism.pvr_factor == pytest.approx(1.0)
    eng.set_rhythm("SINUS")
    advance_time(eng, 10.0, dt=1.0, monitors=False)
    assert eng.embolism.vae_air_ml > 5.0

    # Empty CPB reservoir dropping flow to 0 updates pre_circ before Mg2+ infusion.
    dry = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=43),
        start=True,
    )
    dry.set_rhythm("ASYSTOLE")
    dry.start_cpb(blood_flow_l_min=4.0, prime_volume_ml=0.0, initial_reservoir_ml=0.0, venous_clamp_open=0.0)
    dry.set_magnesium_infusion(2.0)
    mg_before = dry.state.magnesium
    dry.step(1.0)
    assert dry.state.magnesium == pytest.approx(mg_before, abs=1e-6)


def test_atomic_setters_and_cross_subsystem_nonfinite_guards(engine_factory):
    """Direct setters reject invalid arguments atomically and non-finite inputs never poison engine subsystems."""
    from anasim.core.enums import RhythmType
    from anasim.extracorporeal import CannulationType
    from anasim.extracorporeal.system import watershed_ecmo_fractions
    from anasim.physiology.methemoglobin import MethemoglobinModel
    from anasim.physiology.resuscitation import Defibrillator

    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=44), start=True)
    eng._pre_clamp_rhythm = RhythmType.SINUS
    with pytest.raises(ValueError):
        eng.set_cpb_cross_clamp(True)
    assert eng._pre_clamp_rhythm == RhythmType.SINUS
    with pytest.raises(ValueError):
        eng.set_cpb_cardioplegia(True)
    assert eng._pre_clamp_rhythm == RhythmType.SINUS

    old_rate = eng.hemo.cpr_rate
    with pytest.raises(ValueError):
        eng.hemo.set_cpr_quality(rate=120.0, depth_cm=math.nan, recoil=0.9)
    assert eng.hemo.cpr_rate == old_rate

    mh_met = MethemoglobinModel()
    mh_met._circulation = 1.0
    mh_met.trigger_agent = "benzocaine"
    with pytest.raises(ValueError):
        mh_met.trigger("prilocaine", initial_fraction=math.nan, circulation=0.2)
    assert mh_met.trigger_agent == "benzocaine" and mh_met._circulation == 1.0

    defib = Defibrillator()
    defib.charge(10.0, energy_j=200.0)
    defib.charge(math.nan, energy_j=100.0)
    assert defib.energy_j == 200.0 and defib.ready_at is not None

    eng.hemo.initialize_steady_state(math.inf, 0.0, 0.0, mac_sevo=math.nan)
    assert math.isfinite(eng.hemo.ce_prop_cv) and math.isfinite(eng.hemo.ce_sevo)
    assert watershed_ecmo_fractions(3.0, math.nan, CannulationType.PERIPHERAL_FEM) == (0.0, 0.0, 0.0)
    assert watershed_ecmo_fractions(4.0, -math.inf, CannulationType.PERIPHERAL_FEM) == (1.0, 1.0, 1.0)
    assert math.isfinite(eng.resp._fentanyl_shift_target(1e308, 1.0))
    assert math.isfinite(eng.tof_pd._sugammadex_removal(1e308))
    assert eng.tof_pd.compute_tof_from_ce(0.5, mac_sevo=math.inf) < eng.tof_pd.compute_tof_from_ce(0.5, mac_sevo=0.0)
    rotem = eng.coagulation.compute_rotem(ph=-math.inf, drawn_at=math.nan)
    assert math.isfinite(rotem.drawn_at) and rotem.progress_at(math.nan)["elapsed_run_s"] == 0.0

    # Additional direct-model crash, constructor-validation, and +inf sign-inversion guards.
    from anasim.machine.gas_supply import GasSource
    from anasim.monitors.cardiac_cycle import CardiacCycle
    from anasim.monitors.spo2 import SpO2Monitor, pulse_ox_methemoglobin_spo2
    from anasim.patient.patient import Patient
    from anasim.patient.pd.anesthesia import ClinicalResponseModel
    from anasim.patient.pd.nmba import TOFModel
    from anasim.physiology.arrhythmia import antiarrhythmic_effects
    from anasim.physiology.cerebral import CerebralModel
    from anasim.physiology.coagulation import CoagulationModel
    from anasim.physiology.embolism import PulmonaryEmbolismModel
    from anasim.physiology.fluids import CrystalloidKinetics
    from anasim.physiology.neuraxial import NeuraxialModel
    from anasim.physiology.pacing import CardiacPacemaker
    from anasim.physiology.plasma_buffers import PlasmaBuffers
    from anasim.physiology.resp_mech import RespiratoryMechanics
    from anasim.physiology.respiration import RespiratoryModel
    from anasim.physiology.thermal import ThermalModel
    from anasim.physiology.toxicity import LocalAnestheticToxicity

    pt = Patient()
    assert math.isfinite(RespiratoryModel(pt).step(1.0, 0.0, 0.0, fio2=0.21, lung_volume_l=0.0).pa_co2)
    assert math.isfinite(SpO2Monitor().step_light(1.0, True, 0.5, 0.5, 1.0, 98.0, math.inf, 1.0, beat_events=[(0.5, 0.5, 1.0)]))
    for extreme_ph in (110.0, 500.0, -500.0):
        c_buf = PlasmaBuffers(42.0, 1.1).contents(extreme_ph)
        assert all(math.isfinite(x) for x in c_buf)
    with pytest.raises(ValueError):
        RespiratoryMechanics().sine_segment(math.nan, 0.5, 1.0)

    with pytest.raises(ValueError):
        CerebralModel(baseline_map=math.nan, baseline_hb=14.0)
    with pytest.raises(ValueError):
        NeuraxialModel(height_cm=math.inf)
    with pytest.raises(ValueError):
        CrystalloidKinetics(central_ml=math.nan)
    with pytest.raises(ValueError):
        GasSource("o2", 660.0, 1900.0, 500.0, pipeline_pressure_psig=math.nan)
    with pytest.raises(ValueError):
        PulmonaryEmbolismModel(reference_weight_kg=math.nan)
    with pytest.raises(ValueError):
        CoagulationModel(act_sensitivity_scale=math.inf)

    # +inf inputs must saturate to upper bounds rather than collapsing to zero (sign inversion).
    assert ClinicalResponseModel(age=40.0).tolerance(4.0, 4.0, intensity=math.inf) < 0.05
    tof_inf = TOFModel(pt)
    tof_inf._ce = 0.25
    assert tof_inf.pharyngeal_tone_fraction(mac_sevo=math.inf) < tof_inf.pharyngeal_tone_fraction(mac_sevo=0.0)
    assert tof_inf.compute_tof_from_ce(0.0, neostigmine_ce=100.0, sux_ce=math.inf) == pytest.approx(100.0)
    assert tof_inf.twitch_block(0.0, neostigmine_ce=100.0, sux_ce=math.inf) == pytest.approx(0.0)
    tof_inf._ce = 0.0
    tof_inf.neostigmine_ce = 100.0
    assert tof_inf.pharyngeal_tone_fraction(sux_ce=math.inf) == pytest.approx(1.0)
    assert math.isfinite(ThermalModel(pt).vasoconstriction_threshold(neuraxial_vc_shift_c=math.inf))
    assert antiarrhythmic_effects(3.0, 0.0, last_block=math.inf)[0] < antiarrhythmic_effects(3.0, 0.0, last_block=0.0)[0]
    lat = LocalAnestheticToxicity(weight=70.0)
    lat.step(
        1.0, neural_ce=0.0, cardiac_ce=math.inf, ph=7.4, propofol_ce=0.0,
        midazolam_ce=0.0, mac_sevo=0.0, motor_strength=1.0, cortical_function=1.0,
    )
    assert 0.5 < lat.conduction_block <= 1.0
    assert 10.0 < CardiacPacemaker().capture_threshold_ma(ischemia=math.inf) < 200.0
    assert 80.0 <= pulse_ox_methemoglobin_spo2(math.inf, 0.0) <= 100.0
    cyc = CardiacCycle()
    sample = cyc.step(0.5, hr=math.inf, rhythm_type=RhythmType.SINUS)
    assert sample.organized and math.isfinite(sample.measured_hr) and sample.measured_hr > 0.0


def _closed_circuit_o2_n2_inventory(eng: SimulationEngine) -> tuple[float, float]:
    """Total STPD liters of O2 (circuit + dead space + alveolar + blood) and N2 (circuit + dead space + alveolar)."""
    from anasim.core.projection import DEADSPACE_APNEIC_STPD_L

    c = eng.circuit
    r = eng.resp
    circ_vol = c.volume - c.reservoir_capacity + c.reservoir_volume
    o2_total = (
        circ_vol * c.composition.fio2
        + DEADSPACE_APNEIC_STPD_L * eng._tracheal_gas[0]
        + r.gas_volume_l * r._gas_capacity_per_l * r.state.p_alveolar_o2
        + r.gas_transport.oxygen_l
    )
    n2_total = (
        circ_vol * c.composition.fin2
        + DEADSPACE_APNEIC_STPD_L * eng._tracheal_gas[3]
        + r.gas_volume_l * r._btps_to_stpd * r.alveolar_fn2
    )
    return o2_total, n2_total


@pytest.mark.parametrize(
    "case",
    ["obstruction_release", "empty_reservoir", "volatile_washin", "last_collapse", "hyperosmolar", "pneumo_co2"],
)
def test_closed_circuit_o2_n2_conservation_and_fast_transient_dt_invariance(engine_factory, advance_time, case: str):
    """Closed-circuit O2/N2 mass conservation survives obstruction release and empty-reservoir
    contraction, and fast transients (LAST, volatile wash-in, hyperosmolar, pneumo)
    converge across fine vs coarse dt."""
    if case == "obstruction_release":
        res_vols, res_start = [], 0.0
        for dt in (0.05, 1.0):
            eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=81), start=True)
            res_start = eng.circuit.reservoir_volume
            eng.set_fgf(0.0, 0.0, 0.0)
            eng.set_airway_obstruction(1.0)
            o2_init, n2_init = _closed_circuit_o2_n2_inventory(eng)
            cons_init = eng.resp.gas_transport.consumed_o2_l
            advance_time(eng, 60.0, dt=dt, monitors=False)
            eng.set_airway_obstruction(0.0)
            advance_time(eng, 30.0, dt=dt, monitors=False)
            o2_final, n2_final = _closed_circuit_o2_n2_inventory(eng)
            o2_consumed = eng.resp.gas_transport.consumed_o2_l - cons_init
            assert o2_consumed > 0.20
            assert o2_final == pytest.approx(o2_init - o2_consumed, abs=0.005)
            assert n2_final == pytest.approx(n2_init, abs=0.003)
            res_vols.append(eng.circuit.reservoir_volume)
        assert res_vols[0] < res_start - 0.1
        assert abs(res_vols[0] - res_vols[1]) < 0.02
    elif case == "empty_reservoir":
        empty_res, empty_o2, consumed = [], [], []
        for dt in (0.05, 2.0):
            empty = engine_factory(config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=82), start=True)
            empty.set_fgf(0.0, 0.0, 0.0)
            empty.circuit.reservoir_volume = 0.0
            o2_init, n2_init = _closed_circuit_o2_n2_inventory(empty)
            cons_init = empty.resp.gas_transport.consumed_o2_l
            advance_time(empty, 30.0, dt=dt, monitors=False)
            o2_final, n2_final = _closed_circuit_o2_n2_inventory(empty)
            o2_consumed = empty.resp.gas_transport.consumed_o2_l - cons_init
            assert o2_consumed > 0.05
            assert o2_final == pytest.approx(o2_init - o2_consumed, abs=0.002)
            assert n2_final == pytest.approx(n2_init, abs=0.001)
            empty_res.append(empty.circuit.reservoir_volume)
            empty_o2.append(empty.resp.gas_transport.oxygen_l)
            consumed.append(o2_consumed)
        assert consumed[0] > 0.05
        assert abs(empty_res[0] - empty_res[1]) < 0.01
        assert abs(empty_o2[0] - empty_o2[1]) < 0.002
    elif case == "volatile_washin":
        sevos, n2os = [], []
        for dt in (0.05, 2.0):
            e = engine_factory(config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=83), start=True)
            e.set_fgf(4.0, 0.0, 6.0)
            e.set_vaporizer(8.0)
            advance_time(e, 40.0, dt=dt, monitors=False)
            sevos.append(e.state.mac_sevo)
            n2os.append(e.state.mac_n2o)
        assert sevos[0] > 0.05 and n2os[0] > 0.01
        assert abs(sevos[0] - sevos[1]) / max(1e-6, sevos[0]) < 0.03
        assert abs(n2os[0] - n2os[1]) / max(1e-6, n2os[0]) < 0.03
    elif case == "last_collapse":
        maps, base_map = [], 0.0
        for dt in (0.05, 2.0):
            el = engine_factory(config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=84), start=True)
            base_map = el.state.map
            el.trigger_last_crisis("bupivacaine", 150.0)
            el.give_lipid_emulsion(150.0)
            el.give_drug_bolus("epi", 100.0)
            advance_time(el, 40.0, dt=dt, monitors=False)
            maps.append(el.state.map)
        assert maps[0] < base_map - 10.0
        assert abs(maps[0] - maps[1]) / max(10.0, maps[0]) < 0.04
    elif case == "hyperosmolar":
        osm_vals = []
        for dt in (0.05, 2.0):
            eb = engine_factory(config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=85), start=True)
            eb.give_sodium_bicarbonate(150.0)
            advance_time(eb, 20.0, dt=dt, monitors=False)
            osm_vals.append(eb.hemo._hyperosmolar_load)
        assert osm_vals[0] > 1e-3
        assert abs(osm_vals[0] - osm_vals[1]) / max(1e-3, osm_vals[0]) < 0.06
    else:
        from anasim.physiology.pneumoperitoneum import PneumoperitoneumModel

        pneumo_co2 = []
        for dt in (0.05, 2.0):
            pm = PneumoperitoneumModel()
            pm.start(iap_mmhg=15.0)
            for _ in range(round(10.0 / dt)):
                pm.step(dt, circulation=1.0)
            pneumo_co2.append(pm.co2_absorption_ml_min(200.0))
        assert pneumo_co2[0] > 0.3
        assert abs(pneumo_co2[0] - pneumo_co2[1]) / max(1.0, pneumo_co2[0]) < 0.03


def test_zero_dt_sync_idempotency_and_zero_flow_baro_setpoint(engine_factory, advance_time):
    """Two-call sync_state_from_models is idempotent across inhaled/hemo/resp/glucose,
    paused PEEP toggles do not drift EtCO2, and VFIB cache invalidation preserves _baro_setpoint."""
    from anasim.core.projection import sync_state_from_models

    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=86), start=True)
    eng.set_fgf(2.0, 0.0, 4.0)
    eng.set_vaporizer(2.0)
    advance_time(eng, 30.0, dt=0.5, monitors=False)
    sync_state_from_models(eng)
    snap1 = (eng.state.et_sevo, eng.state.et_n2o, eng.state.et_mac, eng.state.map, eng.hemo.state.pvr)
    sync_state_from_models(eng)
    snap2 = (eng.state.et_sevo, eng.state.et_n2o, eng.state.et_mac, eng.state.map, eng.hemo.state.pvr)
    assert snap2 == pytest.approx(snap1, abs=1e-4)

    # sync_electrolyte_effects invalidates cached hemo state immediately.
    orig_ca = eng.hemo.fluids.amounts["calcium"]
    eng.hemo.fluids.amounts["calcium"] = orig_ca * 0.45
    eng.hemo.sync_electrolyte_effects(7.40)
    map_low_ca = eng.hemo.state.map
    eng.hemo.fluids.amounts["calcium"] = orig_ca
    eng.hemo.sync_electrolyte_effects(7.40)
    assert eng.hemo.state.map > map_low_ca + 2.0

    # Paused lung-volume / PEEP toggles (dt == 0) do not drift EtCO2 across 20 cycles.
    eng.resp.step(0.0, 0.0, 0.0, eng.state.mv, fio2=0.5, lung_volume_l=2.2)
    etco2_start = eng.resp.state.etco2
    for i in range(20):
        eng.resp.step(0.0, 0.0, 0.0, eng.state.mv, fio2=0.5, lung_volume_l=2.6 if i % 2 == 0 else 2.2)
    assert eng.resp.state.etco2 == pytest.approx(etco2_start, abs=1e-6)

    # GlucoseModel.sync_circulation refreshes public .state immediately.
    g0 = eng.glucose.state.glucose_mg_dl
    eng.hemo.fluids.glucose_mmol += 40.0
    eng.glucose.sync_circulation(1.0)
    assert eng.glucose.state.glucose_mg_dl > g0 + 30.0

    # VFIB + cache invalidation must not drift _baro_setpoint.
    vf = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=87), start=True)
    vf.set_rhythm("VFIB")
    advance_time(vf, 5.0, dt=1.0, monitors=False)
    sp0 = vf.hemo._baro_setpoint
    for _ in range(15):
        vf.hemo.invalidate_state_cache()
        advance_time(vf, 2.0, dt=1.0, monitors=False)
    assert vf.hemo._baro_setpoint == pytest.approx(sp0, abs=1e-4)


NON_SUPINE_POSITIONS = (
    "trendelenburg",
    "reverse_trendelenburg",
    "prone",
    "sitting",
    "left_lateral",
    "right_lateral",
)

STARTUP_PHENOTYPE_AND_POSITION_CASES = [
    pytest.param({"aortic_stenosis": True}, id="aortic_stenosis"),
    pytest.param({"pulmonary_hypertension": True}, id="pulmonary_hypertension"),
    pytest.param({"chronic_acei_arb": True}, id="chronic_acei_arb"),
    pytest.param({"chronic_beta_blocker": True}, id="chronic_beta_blocker"),
    *(pytest.param({"position": pos}, id=pos) for pos in NON_SUPINE_POSITIONS),
]


@pytest.mark.parametrize("position", NON_SUPINE_POSITIONS)
def test_position_round_trip_symmetry(engine_factory, advance_time, position: str):
    """Every non-supine position round-trips symmetrically back to undisturbed supine control."""
    base_pos = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=91), start=True)
    ctrl_pos = copy.deepcopy(base_pos)
    advance_time(ctrl_pos, 420.0, dt=5.0, monitors=False)

    eng = copy.deepcopy(base_pos)
    eng.set_position(position)
    advance_time(eng, 120.0, dt=5.0, monitors=False)
    eng.set_position("supine")
    advance_time(eng, 300.0, dt=5.0, monitors=False)
    assert eng.hemo.position == "supine"
    assert eng.hemo._trendelenburg_level == 0.0
    assert eng.hemo._reverse_trend_level == 0.0
    assert eng.hemo._prone_level == 0.0
    assert eng.hemo._sitting_level == 0.0
    assert eng.hemo._sitting_hbe_drive == 0.0
    assert eng.state.map == pytest.approx(ctrl_pos.state.map, abs=2.0)
    assert eng.state.co == pytest.approx(ctrl_pos.state.co, rel=0.04)
    assert eng.resp.frc == pytest.approx(ctrl_pos.resp.frc, rel=0.02)
    assert eng.cerebral.icp_mmhg == pytest.approx(ctrl_pos.cerebral.icp_mmhg, abs=1.0)


@pytest.mark.parametrize("kw", STARTUP_PHENOTYPE_AND_POSITION_CASES)
def test_phenotype_and_position_steady_state_startup(engine_factory, advance_time, kw: dict[str, Any]):
    """Steady-state startup remains settled across all 4 cardiovascular phenotypes and 6 non-supine positions."""
    ss = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=92), start=True, **kw)
    m0, hr0, co0 = ss.state.map, ss.state.hr, ss.state.co
    advance_time(ss, 60.0, dt=5.0, monitors=False)
    assert ss.state.map == pytest.approx(m0, abs=1.5)
    assert ss.state.hr == pytest.approx(hr0, abs=1.5)
    assert ss.state.co == pytest.approx(co0, rel=0.04)


def test_remimazolam_clevidipine_sitting_brain_zeroing_dt_invariance(engine_factory, advance_time):
    """Fine (0.25 s) vs coarse (2.0 s) stepping agrees for remimazolam, clevidipine, and sitting + brain zeroing."""
    snaps = []
    for dt in (0.25, 2.0):
        e = engine_factory(
            config=SimulationConfig(mode="awake", dt=dt, rng_seed=93, arterial_line_enabled=True),
            start=True, chronic_acei_arb=True,
        )
        e.give_drug_bolus("roc", 0.6 * e.patient.weight)
        e.set_airway_mode("ETT")
        e.set_vent_settings(mode="VCV", vt=0.50, rr=12, peep=5.0, ie="1:2")
        e.set_vent_power(True)
        e.set_position("sitting")
        e.set_arterial_transducer_level("brain")
        e.set_drug_rate("remimazolam", 6.0)
        e.set_drug_rate("clevidipine", 6.0)
        advance_time(e, 86.0, dt=dt, monitors=False)
        advance_time(e, 4.0, dt=dt, monitors=True)
        _assert_finite_state(e)
        snaps.append((e.state.map, e.state.bis, e.state.remimazolam_ce, e.state.clevidipine_ce, e.state.art_map))
    assert snaps[0][2] > 0.1 and snaps[0][3] > 0.5 and snaps[0][1] < 95.0
    assert snaps[0][4] < snaps[0][0] - 15.0
    assert snaps[0][0] == pytest.approx(snaps[1][0], abs=1.5)
    assert snaps[0][1] == pytest.approx(snaps[1][1], abs=1.5)
    assert snaps[0][2] == pytest.approx(snaps[1][2], rel=0.03)
    assert snaps[0][3] == pytest.approx(snaps[1][3], rel=0.03)
    assert snaps[0][4] == pytest.approx(snaps[1][4], abs=3.0)


def test_sitting_brain_zeroing_arrest_continuity(engine_factory, advance_time):
    """Arrest continuity under sitting + brain zeroing keeps art_map non-negative and finite."""
    arr = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=94, arterial_line_enabled=True),
        start=True, aortic_stenosis=True,
    )
    arr.set_position("sitting")
    arr.set_arterial_transducer_level("brain")
    arr.set_rhythm("VFIB")
    advance_time(arr, 15.0, dt=0.5)
    assert math.isfinite(arr.state.art_map) and arr.state.art_map >= 0.0
