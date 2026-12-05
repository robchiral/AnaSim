"""Unit and physiological integration tests for glucose, insulin, and dextrose."""

from __future__ import annotations

import copy
import math

import pytest

from anasim.cli import build_models_from_config
from anasim.core.action_log import ACTION_FLUID, ACTION_GLUCOSE
from anasim.core.clinical_actions import check_drug_administration
from anasim.core.engine import SimulationEngine
from anasim.core.runtime import step_simulation
from anasim.core.state import SimulationConfig
from anasim.patient.patient import Patient
from anasim.patient.pk_models import InsulinPK
from anasim.physiology.glucose import GLUCOSE_ANALYSIS_TIME_S, MG_DL_PER_MMOL_L


def _fast_advance(engine: SimulationEngine, seconds: float, dt: float = 2.0) -> None:
    steps = max(1, round(seconds / dt))
    h = seconds / steps
    engine.start()
    for _ in range(steps):
        step_simulation(engine, h, update_monitors=False)
        engine.state.time = round(engine.state.time + h, 9)
    engine.stop()


def test_patient_baseline_glucose_and_type2_diabetes_validation():
    healthy = Patient()
    assert healthy.type2_diabetes is False
    assert healthy.baseline_glucose == pytest.approx(90.0)

    diabetic = Patient(type2_diabetes=True)
    assert diabetic.type2_diabetes is True
    assert diabetic.baseline_glucose == pytest.approx(150.0)

    custom = Patient(type2_diabetes=True, baseline_glucose=240.0)
    assert custom.baseline_glucose == pytest.approx(240.0)

    cli_patient, _ = build_models_from_config({"type2_diabetes": True, "baseline_glucose": 185.0})
    assert cli_patient.type2_diabetes is True
    assert cli_patient.baseline_glucose == pytest.approx(185.0)

    for bad_glucose in (20.0, 500.0, math.nan, math.inf, True):
        with pytest.raises(ValueError, match="baseline_glucose"):
            Patient(baseline_glucose=bad_glucose)
    with pytest.raises(ValueError, match="type2_diabetes"):
        Patient(type2_diabetes="yes")  # type: ignore[arg-type]


@pytest.mark.clinical
def test_insulin_pk_sherwin_plateau_and_organ_impairment():
    """Sherwin 1974 1 mU/kg/min infusion plateaus near 90-100 uU/mL; CKD and cirrhosis lower clearance."""
    healthy = InsulinPK(Patient(weight=70.0, height=170.0, sex="male"))
    esrd = InsulinPK(Patient(weight=70.0, height=170.0, sex="male", renal_function=0.05))
    cirrhosis = InsulinPK(Patient(weight=70.0, height=170.0, sex="male", hepatic_function=0.5))

    assert esrd.cl1_base < healthy.cl1_base * 0.80
    assert cirrhosis.cl1_base < healthy.cl1_base * 0.80

    # 1 mU/kg/min = 70 mU/min = 70/60 mU/s for 70 kg adult (Sherwin 1974: ~93 uU/mL plateau).
    rate_mu_s = 70.0 / 60.0
    for _ in range(180):
        healthy.step(60.0, rate_mu_s)
        esrd.step(60.0, rate_mu_s)
        cirrhosis.step(60.0, rate_mu_s)
    assert 75.0 <= healthy.state.c1 <= 105.0
    assert esrd.state.c1 > healthy.state.c1 * 1.20
    assert cirrhosis.state.c1 > healthy.state.c1 * 1.20


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"type2_diabetes": True},
        {"renal_function": 0.05},
        {"hepatic_function": 0.5},
        {"type2_diabetes": True, "baseline_glucose": 220.0},
    ],
)
def test_resting_glucose_and_electrolytes_stay_drift_free(engine_factory, kwargs):
    eng = engine_factory(config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0), **kwargs)
    g0, k0, na0 = eng.state.glucose, eng.state.potassium, eng.state.sodium
    _fast_advance(eng, 1800.0, dt=2.0)
    assert abs(eng.state.glucose - g0) < 2.0
    assert abs(eng.state.potassium - k0) < 0.05
    assert abs(eng.state.sodium - na0) < 0.3


@pytest.mark.clinical
def test_insulin_potassium_shift_preserved_in_uremia_and_additive_with_epinephrine():
    """Alvestrand 1984 / Allon and Copkney 1990: insulin lowers K+ equally in uremia despite
    blunted glucose uptake, and is additive with beta-2 adrenergic stimulation (modeled here with IV epinephrine)."""
    from anasim.patient.pk_models import EpinephrinePK
    from anasim.physiology.fluid_balance import FluidBalance
    from anasim.physiology.glucose import GlucoseModel

    def _run_clamp(renal_fn: float, *, epi_ug_min: float = 0.0) -> tuple[float, float]:
        p = Patient(weight=70.0, height=170.0, sex="male", renal_function=renal_fn)
        fb = FluidBalance(p.weight, 4900.0, 1984.5)
        ins_pk = InsulinPK(p)
        epi_pk = EpinephrinePK(p)
        gm = GlucoseModel(
            lean_mass_kg=fb.lean_mass_kg,
            ecf_l=fb.ecf_l,
            fluids=fb,
            renal_function=p.renal_function,
            renal_clearance_factor=p.renal_clearance_factor,
            hepatic_function=p.hepatic_function,
            insulin_v1_l=ins_pk.v1_base,
        )
        ins_rate_mu_s = 4.2 * 1000.0 / 3600.0
        epi_rate_ug_s = epi_ug_min / 60.0
        for _ in range(90 * 6):
            fb.glucose_mmol = (90.0 / MG_DL_PER_MMOL_L) * fb.ecf_l
            ins_pk.step(10.0, ins_rate_mu_s)
            if epi_rate_ug_s > 0.0:
                epi_pk.step(10.0, epi_rate_ug_s)
            gs = gm.step(
                10.0,
                fluids=fb,
                exo_insulin_cp=ins_pk.state.c1,
                exo_epinephrine_ng_ml=epi_pk.state.ce,
            )
            fb.step(
                10.0,
                ph=7.40,
                paco2=40.0,
                resting_paco2=40.0,
                renal_function=p.renal_function,
                renal_clearance_factor=p.renal_clearance_factor,
                renal_perfusion=1.0,
                hepatic_function=p.hepatic_function,
                oxygen_supply=1.0,
                epinephrine=epi_pk.state.ce,
                insulin_k_uptake=gs.insulin_k_uptake,
            )
        return fb.arterial_potassium - 4.0, gm.state.rd_mg_kg_min

    dk_healthy, rd_healthy = _run_clamp(1.0)
    dk_esrd, rd_esrd = _run_clamp(0.05)
    dk_combo, _ = _run_clamp(0.05, epi_ug_min=3.0)
    # Potassium uptake is preserved in uremia despite impaired glucose disposal (Alvestrand 1984).
    assert dk_healthy <= -0.75
    assert dk_esrd <= -0.75
    assert abs(dk_esrd - dk_healthy) < 0.30
    assert rd_esrd < rd_healthy * 0.78
    # Beta-2 agonist adds to insulin K+ lowering (albuterol in Allon and Copkney 1990; IV epinephrine here).
    assert dk_combo < dk_esrd - 0.15


@pytest.mark.clinical
def test_dextrose_fluids_osmotic_sodium_shift_and_d5w_free_water_redistribution(engine_factory, advance_time):
    """Hillier 1999 osmotic Na+ shift and Sjöstrand 2001 D5W ICF shift and diuresis vs balanced crystalloid (LR)."""
    d5w = engine_factory(config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0), start=True)
    lr = copy.deepcopy(d5w)
    icf_d5w_0 = d5w.hemo.fluids.icf_l
    icf_lr_0 = lr.hemo.fluids.icf_l
    d5w._queue_infusion(1000.0, 1000.0 / 45.0, hematocrit=0.0, label="d5w")
    lr._queue_infusion(1000.0, 1000.0 / 45.0, hematocrit=0.0, label="crystalloid")

    advance_time(d5w, 45.0 * 60.0, dt=10.0, monitors=False)
    advance_time(lr, 45.0 * 60.0, dt=10.0, monitors=False)
    assert d5w.state.glucose > 220.0
    assert d5w.state.sodium < lr.state.sodium - 4.0

    advance_time(d5w, 75.0 * 60.0, dt=10.0, monitors=False)
    advance_time(lr, 75.0 * 60.0, dt=10.0, monitors=False)
    # Glucose enters cells, pulling free water into ICF and yielding more urine than LR.
    assert (d5w.hemo.fluids.icf_l - icf_d5w_0) > (lr.hemo.fluids.icf_l - icf_lr_0) + 0.35
    assert d5w.state.urine_out_ml > lr.state.urine_out_ml * 1.3
    assert d5w.state.glucose < 140.0


@pytest.mark.clinical
def test_renal_glycosuria_and_osmotic_diuresis_healthy_vs_t2d(engine_factory):
    """DeFronzo 2013: T2D has higher TmG (threshold and osmotic diuresis are calibrated in AnaSim)."""
    normo = engine_factory(config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0), baseline_glucose=90.0)
    hyper_h = engine_factory(config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0), baseline_glucose=320.0)
    hyper_d = engine_factory(
        config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0),
        type2_diabetes=True, baseline_glucose=320.0,
    )

    assert normo.glucose.state.glycosuria_mg_min == 0.0
    assert normo.glucose.state.osmotic_diuresis_ml_min == 0.0
    assert hyper_h.glucose.state.glycosuria_mg_min > 50.0
    assert hyper_h.glucose.state.osmotic_diuresis_ml_min > 1.0
    assert 10.0 < hyper_d.glucose.state.glycosuria_mg_min < hyper_h.glucose.state.glycosuria_mg_min

    _fast_advance(normo, 600.0, dt=2.0)
    _fast_advance(hyper_h, 600.0, dt=2.0)
    assert hyper_h.state.urine_out_ml > normo.state.urine_out_ml + 20.0


@pytest.mark.clinical
def test_neuroglycopenic_dysfunction_from_insulin_overdose_and_d10w_vs_d50w_rescue(engine_factory):
    """Pramming 1988 / Mitrakou 1991 / Moore and Woollard 2005: IV insulin overdose causes severe
    hypoglycemia with neuroglycopenic cortical dysfunction and unresponsiveness that recovers on D10W or D50W."""
    d10 = engine_factory(config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0))
    d10.give_drug_bolus("insulin", 25.0)
    _fast_advance(d10, 1500.0, dt=2.0)
    assert d10.state.glucose < 35.0
    assert d10.cerebral.hypoglycemic_dysfunction > 0.40
    assert d10.cerebral.cortical_function < 0.70
    assert d10.cerebral.unresponsiveness > 0.40

    d50 = copy.deepcopy(d10)
    d10.give_d10w(100.0)  # 10 g dextrose
    d50.give_d50w(50.0)   # 25 g dextrose
    assert d10.actions.total(ACTION_FLUID, "d10w") == pytest.approx(100.0)
    assert d50.actions.total(ACTION_FLUID, "d50w") == pytest.approx(50.0)
    _fast_advance(d10, 600.0, dt=2.0)
    _fast_advance(d50, 600.0, dt=2.0)

    # Both reverse neuroglycopenia cleanly, while D10W avoids excessive rebound hyperglycemia (Moore and Woollard 2005).
    assert d10.cerebral.unresponsiveness < 0.25
    assert d50.cerebral.unresponsiveness < 0.25
    assert 55.0 <= d10.state.glucose <= 130.0
    assert d50.state.glucose > d10.state.glucose + 40.0

    # Starting hypoglycemic (40 mg/dL) must not permanently disable beta-cell insulin secretion after rescue.
    hypo_start = engine_factory(config=SimulationConfig(dt=2.0, maintenance_fluid_ml_hr=0.0), baseline_glucose=40.0)
    assert hypo_start.glucose.state.endogenous_insulin_mu_l == 0.0
    hypo_start.give_d50w(50.0)
    hypo_start.give_d50w(50.0)
    _fast_advance(hypo_start, 900.0, dt=2.0)
    assert hypo_start.glucose.state.endogenous_insulin_mu_l > 40.0


@pytest.mark.clinical
def test_surgery_impairs_egp_suppression_schricker_2004(engine_factory, advance_time):
    """Schricker 2004: sustained surgical stimulation impairs EGP suppression on dextrose."""
    awake = engine_factory(config=SimulationConfig(dt=2.0, maintenance_fluid_ml_hr=0.0), start=True)
    surg = engine_factory(
        config=SimulationConfig(
            dt=2.0, mode="steady_state", maint_type="balanced",
            disturbance_profile="stim_sustained_surgery", maintenance_fluid_ml_hr=0.0,
        ),
        start=True,
    )
    for eng in (awake, surg):
        eng._queue_infusion(168.0, 1.4, hematocrit=0.0, label="d10w")
    advance_time(awake, 7200.0, dt=10.0, monitors=False)
    advance_time(surg, 7200.0, dt=10.0, monitors=False)
    assert surg.state.glucose > awake.state.glucose + 30.0
    assert surg.glucose.state.egp_mg_kg_min > awake.glucose.state.egp_mg_kg_min + 0.4


@pytest.mark.clinical
def test_sepsis_causes_stress_hyperglycemia_revelly_2005(engine_factory, advance_time):
    """Revelly 2005: sepsis raises EGP and produces stress hyperglycemia with elevated insulin."""
    septic = engine_factory(config=SimulationConfig(dt=2.0, maintenance_fluid_ml_hr=0.0), start=True)
    egp0 = septic.glucose.state.egp_mg_kg_min
    septic.start_sepsis()
    advance_time(septic, 5400.0, dt=10.0, monitors=False)
    assert septic.state.glucose > 120.0
    assert septic.state.insulin_mu_l > 20.0
    assert septic.glucose.state.egp_mg_kg_min > egp0 * 1.25


@pytest.mark.clinical
def test_hypothermic_cpb_suppresses_and_rewarming_rebounds_insulin_lehot_1992(engine_factory, advance_time):
    """Lehot 1992: hypothermic CPB suppresses insulin secretion, rebounding sharply on rewarming."""
    cpb = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=2.0, maintenance_fluid_ml_hr=0.0), start=True
    )
    cpb.give_drug_bolus("heparin", 21000.0)
    cpb.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, water_target_c=25.5, prime_volume_ml=1400.0)
    cpb.set_vent_power(False)
    advance_time(cpb, 2700.0, dt=10.0, monitors=False)
    cold_ins = cpb.state.insulin_mu_l
    cold_bg = cpb.state.glucose
    assert cold_ins < 9.5
    cpb.set_ecmo_heater_cooler(True, 37.5)
    advance_time(cpb, 2700.0, dt=10.0, monitors=False)
    assert cpb.state.insulin_mu_l > cold_ins * 2.0
    assert cpb.state.glucose > cold_bg + 15.0


@pytest.mark.clinical
def test_epinephrine_raises_blood_glucose_clutter_1980(engine_factory, advance_time):
    """Clutter 1980 / Marker 1998: epinephrine infusion raises blood glucose."""
    epi_eng = engine_factory(config=SimulationConfig(dt=2.0, maintenance_fluid_ml_hr=0.0), start=True)
    epi_eng.set_drug_rate("epi", 2.5)
    advance_time(epi_eng, 3600.0, dt=10.0, monitors=False)
    assert epi_eng.state.glucose > 115.0


@pytest.mark.clinical
def test_t2d_impairs_insulin_glucose_disposal_kolterman_1981(engine_factory, advance_time):
    """Kolterman 1981: T2D reduces insulin-stimulated glucose disposal."""
    t2d = engine_factory(
        config=SimulationConfig(dt=2.0, maintenance_fluid_ml_hr=0.0), start=True, type2_diabetes=True
    )
    ctrl = engine_factory(config=SimulationConfig(dt=2.0, maintenance_fluid_ml_hr=0.0), start=True)
    t2d.set_drug_rate("insulin", 4.2)
    ctrl.set_drug_rate("insulin", 4.2)
    for _ in range(90 * 6):
        t2d.hemo.fluids.glucose_mmol = (150.0 / MG_DL_PER_MMOL_L) * t2d.hemo.fluids.ecf_l
        ctrl.hemo.fluids.glucose_mmol = (90.0 / MG_DL_PER_MMOL_L) * ctrl.hemo.fluids.ecf_l
        advance_time(t2d, 10.0, dt=10.0, monitors=False)
        advance_time(ctrl, 10.0, dt=10.0, monitors=False)
    assert t2d.glucose.state.rd_mg_kg_min < ctrl.glucose.state.rd_mg_kg_min * 0.78


@pytest.mark.clinical
def test_sagm_prbc_raises_blood_glucose_rabcuka_2025(engine_factory, advance_time):
    """Rabcuka 2025: stored SAGM PRBC infusion raises blood glucose above a matched saline control."""
    prbc = engine_factory(config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0), start=True)
    saline_ctrl = copy.deepcopy(prbc)
    prbc.hemo.add_volume(600.0, hematocrit=0.55, label="blood")
    saline_ctrl.hemo.add_volume(600.0, hematocrit=0.0, label="saline")
    advance_time(prbc, 60.0, dt=1.0, monitors=False)
    advance_time(saline_ctrl, 60.0, dt=1.0, monitors=False)
    assert prbc.state.glucose > saline_ctrl.state.glucose + 5.0


def test_poc_glucose_abg_glucose_and_insulin_safety_warnings(engine_factory):
    eng = engine_factory(config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0), baseline_glucose=185.0)
    poc = eng.measure_glucose()
    abg = eng.draw_blood_gas()
    assert poc.glucose == pytest.approx(185.0, abs=0.5)
    assert poc.ready_at == pytest.approx(poc.drawn_at + GLUCOSE_ANALYSIS_TIME_S)
    assert abg.glucose == pytest.approx(185.0, abs=0.5)
    assert eng.actions.since_case(ACTION_GLUCOSE)[-1].amount == pytest.approx(185.0, abs=0.5)

    # No warning when normoglycemic/hyperglycemic and normokalemic.
    assert check_drug_administration(eng, "insulin") is None

    # Hypoglycemia triggers warning.
    hypo = engine_factory(config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0), baseline_glucose=58.0)
    fb_hypo = check_drug_administration(hypo, "insulin")
    assert fb_hypo is not None and fb_hypo.code == "insulin_in_hypoglycemia" and not fb_hypo.blocked

    # Hypokalemia triggers warning.
    eng.state.potassium = 3.1
    fb_k = check_drug_administration(eng, "insulin")
    assert fb_k is not None and fb_k.code == "insulin_in_hypokalemia" and not fb_k.blocked

    # Giving an insulin bolus while paused updates insulin_mu_l without clobbering active EGP/Rd fluxes.
    eng.start_sepsis()
    _fast_advance(eng, 600.0, dt=2.0)
    egp_before, rd_before = eng.glucose.state.egp_mg_kg_min, eng.glucose.state.rd_mg_kg_min
    eng.give_drug_bolus("insulin", 2.0)
    assert eng.glucose.state.egp_mg_kg_min == pytest.approx(egp_before, abs=1e-9)
    assert eng.glucose.state.rd_mg_kg_min == pytest.approx(rd_before, abs=1e-9)
    assert eng.state.insulin_mu_l > 500.0

    # Case timeline descriptions format dextrose fluids and POC glucose checks without KeyError.
    from anasim.core.action_log import ActionRecord
    from anasim.scenarios.runtime import _describe

    d5w_desc = _describe(ActionRecord(10.0, ACTION_FLUID, "d5w", 250.0))
    d10w_desc = _describe(ActionRecord(12.0, ACTION_FLUID, "d10w", 100.0))
    d50w_desc = _describe(ActionRecord(14.0, ACTION_FLUID, "d50w", 50.0))
    poc_desc = _describe(ActionRecord(16.0, ACTION_GLUCOSE, "poc", 185.0))
    assert d5w_desc is not None and "D5W" in d5w_desc and "250" in d5w_desc
    assert d10w_desc is not None and "D10W" in d10w_desc and "100" in d10w_desc
    assert d50w_desc is not None and "D50W" in d50w_desc and "50" in d50w_desc
    assert poc_desc is not None and "glucose" in poc_desc.lower() and "185" in poc_desc


def test_osmotic_water_plasma_partitioning_and_hyperglycemic_diuresis_refill(engine_factory):
    """Acute hyperglycemic osmotic water shifts enter plasma without adding fake solute, and diuresis draws from interstitial excess."""
    eng = engine_factory(
        config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=3),
        baseline_glucose=90.0,
    )
    bv0 = eng.hemo.blood_volume
    na0 = eng.hemo.fluids.amounts["sodium"]
    k0 = eng.hemo.fluids.amounts["potassium"]
    cl0 = eng.hemo.fluids.amounts["chloride"]

    # Raise ECF glucose directly by 25 mmol/L (~450 mg/dL) with no fluid volume added to isolate the osmotic free-water shift.
    eng.hemo.fluids.glucose_mmol += 25.0 * eng.hemo.fluids.ecf_l
    _fast_advance(eng, 120.0, dt=1.0)

    # Free-water translocation into ECF partitions ~plasma_fraction into blood volume and dilutes [Na+] without creating Na/K/Cl solute.
    initial_isf_l = eng.hemo.fluids.initial_ecf_l - eng.hemo.fluids.initial_plasma_l
    isf_excess_after_shift = (eng.hemo.fluids.interstitial_l - initial_isf_l) * 1000.0
    assert eng.hemo.total_osmotic_plasma_shift_ml > 50.0
    assert eng.hemo.blood_volume > bv0 + 30.0
    assert isf_excess_after_shift > 100.0
    assert eng.hemo.fluids.amounts["sodium"] <= na0 + 1e-6
    assert eng.hemo.fluids.amounts["sodium"] + eng.hemo.fluids.amounts["potassium"] <= na0 + k0 + 1e-6
    assert eng.hemo.fluids.amounts["chloride"] <= cl0 + 1e-6
    assert eng.hemo.fluids.concentration("sodium") < 138.0

    # Continued hyperglycemic osmotic diuresis drives urine loss while interstitial excess buffers blood volume via Starling refill.
    uo_before = eng.hemo.total_urine_out_ml
    _fast_advance(eng, 1800.0, dt=2.0)
    uo_delta = eng.hemo.total_urine_out_ml - uo_before
    isf_excess_after_diuresis = (eng.hemo.fluids.interstitial_l - initial_isf_l) * 1000.0
    assert uo_delta > 150.0
    assert isf_excess_after_diuresis < isf_excess_after_shift
    assert eng.hemo.blood_volume > 4000.0


@pytest.mark.invariant
def test_pregnancy_insulin_clearance_no_gfr_double_count_and_hypotonic_d5w_bv_conservation(engine_factory):
    """Term pregnancy insulin clearance does not double-count GFR; hypotonic D5W drains crystalloid
    volume during intracellular water shift without a ghost blood-volume collapse; venous ABG uses live glucose."""
    preg = engine_factory(
        config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=1),
        sex="female", weight=80.0, height=165.0, gestational_age_weeks=39.0,
    )
    nonpreg = engine_factory(
        config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=1),
        sex="female", weight=80.0, height=165.0, gestational_age_weeks=0.0,
    )
    # Term pregnancy clearance ratio matches pregnancy.insulin_clearance (~1.24x scaled by lean mass),
    # without double-counting the pregnancy GFR factor (~1.5x) in the 27% renal share.
    cl_ratio = preg.pk["insulin"].cl1 / nonpreg.pk["insulin"].cl1
    assert 1.15 < cl_ratio < 1.26

    # Hypotonic D5W infusion preserves blood volume near baseline rather than dropping by > 1 L.
    d5 = engine_factory(
        config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True, baseline_glucose=90.0,
    )
    bv0 = d5.hemo.blood_volume
    d5.fluid_infusion_rate_ml_min = 100.0
    d5.give_d5w(1500.0)
    _fast_advance(d5, 1800.0, dt=2.0)
    assert d5.hemo.blood_volume > bv0 - 300.0

    # Venous/circuit blood gas reads live glucose rather than frozen arterial glucose during arrest.
    d5.start_va_ecmo(blood_flow_l_min=0.0, sweep_gas_l_min=0.0, prime_volume_ml=0.0)
    d5.set_rhythm("ASYSTOLE")
    _fast_advance(d5, 5.0, dt=1.0)
    art_frozen = d5.glucose.arterial_glucose_mg_dl
    d5.give_d50w(50.0)
    _fast_advance(d5, 120.0, dt=1.0)
    assert d5.glucose.live_glucose_mg_dl > art_frozen + 100.0
    art_abg = d5.draw_blood_gas(site="arterial")
    pre_abg = d5.draw_blood_gas(site="pre_oxy")
    assert art_abg.glucose == pytest.approx(art_frozen, abs=1.0)
    assert pre_abg.glucose == pytest.approx(d5.glucose.live_glucose_mg_dl, abs=1.0)
    assert pre_abg.glucose > art_abg.glucose + 100.0


@pytest.mark.invariant
def test_glucose_insulin_dextrose_step_size_invariance(engine_factory, advance_time):
    """Coupled glucose, insulin, K+, and osmotic Na+ dynamics agree closely across dt=0.2 s and dt=2.0 s."""
    results = []
    for dt in (0.2, 2.0):
        eng = engine_factory(
            config=SimulationConfig(mode="awake", dt=dt, rng_seed=11, maintenance_fluid_ml_hr=0.0),
            start=True,
            type2_diabetes=True,
            baseline_glucose=210.0,
        )
        eng.give_drug_bolus("insulin", 5.0)
        eng.set_drug_rate("insulin", 3.0)
        eng.give_d50w(25.0)
        advance_time(eng, 600.0, dt=dt, monitors=False)
        results.append(eng)

    fine, coarse = results
    assert abs(coarse.state.glucose - fine.state.glucose) < 1.5
    assert abs(coarse.state.insulin_mu_l - fine.state.insulin_mu_l) < 1.5
    assert abs(coarse.state.potassium - fine.state.potassium) < 0.05
    assert abs(coarse.state.sodium - fine.state.sodium) < 0.2


@pytest.mark.invariant
def test_glucose_low_flow_glycosuria_cpb_prime_and_hypo_settle_invariants(engine_factory):
    """Low-flow glycosuria conserves mass, CPB prime updates glucose immediately, and steady_state starts clean."""
    from anasim.physiology.glucose import MG_PER_MMOL, GlucoseModel

    # 1. Low-flow (circ=0.5) glycosuria mass removed matches reported glycosuria_mg_min (no double attenuation).
    g_perf = GlucoseModel(lean_mass_kg=70.0, ecf_l=14.0, baseline_glucose_mg_dl=350.0)
    g_anuric = GlucoseModel(lean_mass_kg=70.0, ecf_l=14.0, baseline_glucose_mg_dl=350.0)
    g_perf.step(60.0, renal_perfusion=1.0, circulation=0.5)
    g_anuric.step(60.0, renal_perfusion=0.0, circulation=0.5)
    removed_mg = (g_anuric._standalone_glucose_mmol - g_perf._standalone_glucose_mmol) * MG_PER_MMOL
    assert removed_mg == pytest.approx(g_perf.state.glycosuria_mg_min, rel=0.03)

    # 2. Immediate CPB prime and reservoir additions update arterial/POC/ABG glucose before the next step.
    cpb = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=3, maintenance_fluid_ml_hr=0.0),
        start=True,
        baseline_glucose=200.0,
    )
    cpb.start_cpb(blood_flow_l_min=4.5, prime_volume_ml=1400.0)
    expected_prime = (cpb.hemo.fluids.glucose_mmol / cpb.hemo.fluids.ecf_l) * MG_DL_PER_MMOL_L
    assert cpb.state.glucose == pytest.approx(expected_prime, abs=0.05)
    assert cpb.measure_glucose().glucose == pytest.approx(expected_prime, abs=0.05)
    assert cpb.draw_blood_gas().glucose == pytest.approx(expected_prime, abs=0.05)

    cpb.add_cpb_reservoir_fluid(500.0, kind="crystalloid")
    expected_res = (cpb.hemo.fluids.glucose_mmol / cpb.hemo.fluids.ecf_l) * MG_DL_PER_MMOL_L
    assert cpb.state.glucose == pytest.approx(expected_res, abs=0.05)
    assert cpb.measure_glucose().glucose == pytest.approx(expected_res, abs=0.05)

    # 3. Hidden steady_state settle at baseline_glucose=40 leaves t=0 cerebral hypoglycemic_dysfunction at 0.
    hypo_ss = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=3, maintenance_fluid_ml_hr=0.0),
        start=False,
        baseline_glucose=40.0,
    )
    assert hypo_ss.cerebral.hypoglycemic_dysfunction == 0.0

    # 4. Low-flow osmotic diuresis in hemo_volume is not double-scaled by circulation^2.
    hi_g = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=3, maintenance_fluid_ml_hr=0.0),
        start=True, baseline_glucose=380.0,
    )
    lo_g = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=3, maintenance_fluid_ml_hr=0.0),
        start=True, baseline_glucose=90.0,
    )
    for e in (hi_g, lo_g):
        e.start_va_ecmo(blood_flow_l_min=1.2, sweep_gas_l_min=2.0, prime_volume_ml=0.0)
        e.set_rhythm("VFIB")
        e.give_drug_bolus("vasopressin", 4.0)
        e.set_drug_rate("nore", 30.0)
        _fast_advance(e, 60.0, dt=1.0)
    u_hi0, u_lo0 = hi_g.hemo.total_urine_out_ml, lo_g.hemo.total_urine_out_ml
    _fast_advance(hi_g, 1.0, dt=1.0)
    _fast_advance(lo_g, 1.0, dt=1.0)
    excess_rate = (hi_g.hemo.total_urine_out_ml - u_hi0 - (lo_g.hemo.total_urine_out_ml - u_lo0)) * 60.0
    assert 0.5 < hi_g.hemo.circulation_fraction(hi_g.state.co) < 0.85
    assert hi_g.glucose.state.osmotic_diuresis_ml_min > 0.02
    assert excess_rate == pytest.approx(hi_g.glucose.state.osmotic_diuresis_ml_min, rel=0.05)


@pytest.mark.clinical
def test_hillier_1999_hyperglycemic_osmotic_hyponatremia(engine_factory):
    """Hillier 1999 (n=6 somatostatin-clamped healthy adults): acute hyperglycemia draws water out of cells,
    lowering Na+ by ~1.6 mEq/L per 100 mg/dL below 400 mg/dL (2.4 overall across >600 mg/dL)."""
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, maintenance_fluid_ml_hr=0.0))
    na0 = eng.state.sodium
    eng.hemo.fluids.glucose_mmol += (200.0 / MG_DL_PER_MMOL_L) * eng.hemo.fluids.ecf_l
    eng.hemo.fluids._equilibrate_cell_water()
    g1 = (eng.hemo.fluids.glucose_mmol / eng.hemo.fluids.ecf_l) * MG_DL_PER_MMOL_L
    slope_per_100 = (eng.hemo.fluids.concentration("sodium") - na0) / ((g1 - 90.0) / 100.0)
    assert -2.1 <= slope_per_100 <= -1.4


def test_glucose_shock_stress_gates_on_brainstem_viability(engine_factory):
    """Brain death (brainstem_viability == 0) extinguishes neuroendocrine shock_stress EGP surge."""
    intact = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=2), start=True)
    bd = copy.deepcopy(intact)
    bd.cerebral.anoxic_s = 700.0
    bd.cerebral.cortical_injury = 1.0
    bd.cerebral.brainstem_injury = 1.0
    for e in (intact, bd):
        e.hemo.add_volume(-1600.0)
        _fast_advance(e, 180.0, dt=1.0)
    assert intact.glucose.state.egp_mg_kg_min > bd.glucose.state.egp_mg_kg_min + 0.5


@pytest.mark.clinical
def test_late_pregnancy_insulin_resistance(engine_factory):
    """Catalano 1991/1992: late gestation reduces insulin-mediated glucose disposal
    (-56% GIR/FFM at 34-36 wk, modeled as -55% at term)."""
    nonpreg = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=40, maintenance_fluid_ml_hr=0.0),
        start=True, sex="female", age=30, weight=65.0, height=165.0, baseline_glucose=180.0,
    )
    preg = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=40, maintenance_fluid_ml_hr=0.0),
        start=True, sex="female", age=30, weight=65.0, height=165.0,
        gestational_age_weeks=38.0, baseline_glucose=180.0,
    )
    for eng in (nonpreg, preg):
        eng.set_drug_rate("insulin", 6.0)
        _fast_advance(eng, 1800.0, dt=10.0)
    assert preg.state.glucose > nonpreg.state.glucose + 10.0


def test_dextrose_fluid_label_specificity(engine_factory):
    """Dextrose fluids (D5W) add substantial exogenous glucose mass while saline adds none."""
    eng = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=40, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    g_before = eng.hemo.fluids.glucose_mmol
    eng.hemo.add_volume(500.0, label="d5w")
    g_after_d5w = eng.hemo.fluids.glucose_mmol
    assert g_after_d5w > g_before + 100.0
    eng.hemo.add_volume(500.0, label="saline")
    assert eng.hemo.fluids.glucose_mmol == pytest.approx(g_after_d5w, abs=1e-9)
