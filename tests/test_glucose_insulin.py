"""Unit and physiological integration tests for glucose, insulin, and dextrose."""

from __future__ import annotations

import copy
import math

import pytest

from anasim.cli import build_models_from_config
from anasim.core.action_log import ACTION_FLUID, ACTION_GLUCOSE
from anasim.core.runtime import step_temperature
from anasim.core.state import SimulationConfig
from anasim.core.utils import clamp, clamp01, hill_function
from anasim.patient.patient import Patient
from anasim.patient.pk_models import InsulinPK
from anasim.physiology.glucose import GLUCOSE_ANALYSIS_TIME_S, MG_DL_PER_MMOL_L


def _step_glucose_fluids_direct(
    eng,
    dt_s: float,
    *,
    exo_ins: float = 0.0,
    exo_epi: float = 0.0,
    mac_sevo: float = 0.0,
    anesthetic_depth: float | None = None,
    surg_stim: float = 0.0,
    sepsis_sev: float = 0.0,
    cpb_active: bool = False,
    temp_c: float | None = None,
    shock_stress: float = 0.0,
):
    fb = eng.hemo.fluids
    t_c = eng.state.temp_c if temp_c is None else temp_c
    ga_depth = clamp(eng.thermal.depth_index, 0.0, 1.0) if anesthetic_depth is None else anesthetic_depth
    co_ratio = clamp(eng.state.co / max(0.1, eng.hemo.base_co_l_min), 0.1, 2.0)
    gs = eng.glucose.step(
        dt_s,
        fluids=fb,
        exo_insulin_cp=exo_ins,
        exo_epinephrine_ng_ml=exo_epi,
        mac_sevo=mac_sevo,
        anesthetic_depth=ga_depth,
        surgical_stimulation=surg_stim,
        sepsis_severity=sepsis_sev,
        cpb_active=cpb_active,
        cpb_flow_fraction=1.0 if cpb_active else 0.0,
        temp_c=t_c,
        co_ratio=co_ratio,
        renal_perfusion=eng.hemo.renal_perfusion,
        shock_stress=shock_stress,
    )
    fb.step(
        dt_s,
        ph=eng.state.ph,
        paco2=eng.state.pa_co2,
        resting_paco2=40.0,
        renal_function=eng.patient.renal_function,
        renal_clearance_factor=eng.patient.renal_clearance_factor,
        renal_perfusion=eng.hemo.renal_perfusion,
        hepatic_function=eng.patient.hepatic_function,
        oxygen_supply=1.0,
        epinephrine=exo_epi,
        insulin_k_uptake=gs.insulin_k_uptake,
        temp_c=t_c,
    )
    return gs


@pytest.mark.invariant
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


@pytest.mark.invariant
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"type2_diabetes": True},
        {"renal_function": 0.05},
        {"hepatic_function": 0.5},
        {"baseline_glucose": 160.0},
        {"type2_diabetes": True, "baseline_glucose": 220.0},
    ],
)
def test_resting_glucose_and_electrolytes_stay_drift_free(engine_factory, advance_time, kwargs):
    eng = engine_factory(config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0), start=True, **kwargs)
    g0, k0, na0 = eng.state.glucose, eng.state.potassium, eng.state.sodium
    # Verify 5 min full-engine resting stability, then integrate GlucoseModel + FluidBalance directly to 30 min.
    advance_time(eng, 300.0, dt=10.0, monitors=False)
    for _ in range(150):
        _step_glucose_fluids_direct(eng, 10.0)
    assert abs(eng.glucose.state.glucose_mg_dl - g0) < 2.0
    assert abs(eng.hemo.fluids.arterial_potassium - k0) < 0.05
    assert abs(eng.hemo.fluids.concentration("sodium") - na0) < 0.3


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
    label_check = copy.deepcopy(d5w)
    g_before = label_check.hemo.fluids.glucose_mmol
    label_check.hemo.add_volume(500.0, label="d5w")
    g_after_d5w = label_check.hemo.fluids.glucose_mmol
    assert g_after_d5w > g_before + 100.0
    label_check.hemo.add_volume(500.0, label="saline")
    assert label_check.hemo.fluids.glucose_mmol == pytest.approx(g_after_d5w, abs=1e-9)

    icf_d5w_0 = d5w.hemo.fluids.icf_l
    icf_lr_0 = lr.hemo.fluids.icf_l
    rate_ml_min = 1000.0 / 45.0
    d5w._queue_infusion(1000.0, rate_ml_min, hematocrit=0.0, label="d5w")
    lr._queue_infusion(1000.0, rate_ml_min, hematocrit=0.0, label="crystalloid")

    # Verify full-engine infusion wiring for 10 min, then continue direct integration to 45 and 120 min.
    advance_time(d5w, 600.0, dt=10.0, monitors=False)
    advance_time(lr, 600.0, dt=10.0, monitors=False)
    assert d5w.state.glucose > 130.0
    assert d5w.state.sodium < lr.state.sodium - 0.8

    def _continue_direct(eng, minutes: int, label: str | None) -> None:
        hemo = eng.hemo
        fb = hemo.fluids
        gm = eng.glucose
        for _ in range(minutes * 60):
            if label is not None:
                hemo.add_volume(rate_ml_min / 60.0, hematocrit=0.0, label=label)
            gs = gm.step(1.0, fluids=fb, renal_perfusion=hemo.renal_perfusion)
            hemo.step(
                1.0, 0.0, 0.0, 0.0, -1.4, 40.0, 95.0, ph=7.40,
                osmotic_diuresis_ml_min=gs.osmotic_diuresis_ml_min,
            )
            fb.step(
                1.0, ph=7.40, paco2=40.0, resting_paco2=40.0,
                renal_function=eng.patient.renal_function,
                renal_clearance_factor=eng.patient.renal_clearance_factor,
                renal_perfusion=hemo.renal_perfusion,
                hepatic_function=eng.patient.hepatic_function,
                oxygen_supply=1.0, epinephrine=0.0,
                insulin_k_uptake=gs.insulin_k_uptake,
            )

    _continue_direct(d5w, 35, "d5w")
    _continue_direct(lr, 35, "crystalloid")
    assert d5w.glucose.state.glucose_mg_dl > 220.0
    assert d5w.hemo.fluids.concentration("sodium") < lr.hemo.fluids.concentration("sodium") - 4.0

    _continue_direct(d5w, 75, None)
    _continue_direct(lr, 75, None)
    # Glucose enters cells, pulling free water into ICF and yielding more urine than LR.
    assert (d5w.hemo.fluids.icf_l - icf_d5w_0) > (lr.hemo.fluids.icf_l - icf_lr_0) + 0.35
    assert d5w.hemo.total_urine_out_ml > lr.hemo.total_urine_out_ml * 1.3
    assert d5w.glucose.state.glucose_mg_dl < 140.0


@pytest.mark.clinical
def test_renal_glycosuria_and_osmotic_diuresis_healthy_vs_t2d(engine_factory, advance_time):
    """DeFronzo 2013: T2D has higher TmG (threshold and osmotic diuresis are calibrated in AnaSim)."""
    normo = engine_factory(config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0), start=True, baseline_glucose=90.0)
    hyper_h = engine_factory(config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0), start=True, baseline_glucose=320.0)
    hyper_d = engine_factory(
        config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0),
        start=True, type2_diabetes=True, baseline_glucose=320.0,
    )

    assert normo.glucose.state.glycosuria_mg_min == 0.0
    assert normo.glucose.state.osmotic_diuresis_ml_min == 0.0
    assert hyper_h.glucose.state.glycosuria_mg_min > 50.0
    assert hyper_h.glucose.state.osmotic_diuresis_ml_min > 1.0
    assert 10.0 < hyper_d.glucose.state.glycosuria_mg_min < hyper_h.glucose.state.glycosuria_mg_min

    advance_time(normo, 600.0, dt=10.0, monitors=False)
    advance_time(hyper_h, 600.0, dt=10.0, monitors=False)
    assert hyper_h.state.urine_out_ml > normo.state.urine_out_ml + 20.0


@pytest.mark.clinical
def test_neuroglycopenic_dysfunction_from_insulin_overdose_and_d10w_vs_d50w_rescue(engine_factory, advance_time):
    """Pramming 1988 / Mitrakou 1991 / Moore and Woollard 2005: IV insulin overdose causes severe
    hypoglycemia with neuroglycopenic cortical dysfunction and unresponsiveness that recovers on D10W or D50W."""
    def _advance_normokalemic_hybrid(eng, engine_s: float, direct_s: float) -> None:
        # Replete potassium as insulin shifts K+ intracellularly so the test isolates
        # neuroglycopenia from hypokalemic VT/VF arrest (K+ < 3.2 mmol/L).
        for _ in range(round(engine_s / 10.0)):
            advance_time(eng, 10.0, dt=10.0, monitors=False)
            if eng.state.potassium < 3.5:
                eng.hemo.fluids.add_kcl(3.0)
        ins_pk = eng.pk["insulin"]
        fb = eng.hemo.fluids
        for _ in range(round(direct_s / 10.0)):
            ins_pk.step(10.0, 0.0)
            gs = _step_glucose_fluids_direct(eng, 10.0, exo_ins=ins_pk.state.c1)
            if fb.arterial_potassium < 3.5:
                fb.add_kcl(3.0)
            eng.cerebral.step(
                10.0, eng.state.map, eng.hemo.hb_conc, eng.state.sao2, eng.state.pa_co2, eng.state.ph,
                temp_c=eng.state.temp_c, glucose_mg_dl=gs.arterial_glucose_mg_dl,
            )
        advance_time(eng, 10.0, dt=10.0, monitors=False)

    d10 = engine_factory(config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=1), start=True)
    d10.give_drug_bolus("insulin", 25.0)
    _advance_normokalemic_hybrid(d10, engine_s=300.0, direct_s=1200.0)
    assert d10.state.glucose < 35.0
    assert d10.cerebral.hypoglycemic_dysfunction > 0.40
    assert d10.cerebral.cortical_function < 0.70
    assert d10.cerebral.unresponsiveness > 0.40

    d50 = copy.deepcopy(d10)
    d10.give_d10w(100.0)  # 10 g dextrose
    d50.give_d50w(50.0)   # 25 g dextrose
    assert d10.actions.total(ACTION_FLUID, "d10w") == pytest.approx(100.0)
    assert d50.actions.total(ACTION_FLUID, "d50w") == pytest.approx(50.0)
    _advance_normokalemic_hybrid(d10, engine_s=180.0, direct_s=420.0)
    _advance_normokalemic_hybrid(d50, engine_s=180.0, direct_s=420.0)

    # Both reverse neuroglycopenia cleanly, while D10W avoids excessive rebound hyperglycemia (Moore and Woollard 2005).
    assert d10.cerebral.unresponsiveness < 0.25
    assert d50.cerebral.unresponsiveness < 0.25
    assert 55.0 <= d10.state.glucose <= 130.0
    assert d50.state.glucose > d10.state.glucose + 40.0

    # Starting hypoglycemic (40 mg/dL) must not permanently disable beta-cell insulin secretion after rescue.
    hypo_start = engine_factory(
        config=SimulationConfig(dt=2.0, maintenance_fluid_ml_hr=0.0), start=True, baseline_glucose=40.0,
    )
    assert hypo_start.glucose.state.endogenous_insulin_mu_l == 0.0
    hypo_start.give_d50w(50.0)
    hypo_start.give_d50w(50.0)
    advance_time(hypo_start, 300.0, dt=10.0, monitors=False)
    for _ in range(60):
        _step_glucose_fluids_direct(hypo_start, 10.0)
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
    surg.give_drug_bolus("rocuronium", 70.0)
    surg.set_drug_rate("roc", 10.0)
    for eng in (awake, surg):
        eng._queue_infusion(168.0, 1.4, hematocrit=0.0, label="d10w")
    # Verify full-engine surgical stimulation wiring for 15 min, then continue directly to 120 min.
    advance_time(awake, 900.0, dt=10.0, monitors=False)
    advance_time(surg, 900.0, dt=10.0, monitors=False)
    assert surg.glucose.state.egp_mg_kg_min > awake.glucose.state.egp_mg_kg_min + 0.10

    for eng, stim, mac_sevo, ga_depth in (
        (awake, 0.0, 0.0, 0.0),
        (surg, 1.0, surg.pk_sevo.state.mac, min(1.0, max(0.0, surg.thermal.depth_index))),
    ):
        fb = eng.hemo.fluids
        gm = eng.glucose
        for _ in range(105 * 6):
            eng.hemo.add_volume(1.4 / 6.0, hematocrit=0.0, label="d10w")
            gs = gm.step(
                10.0, fluids=fb, mac_sevo=mac_sevo, anesthetic_depth=ga_depth, surgical_stimulation=stim,
            )
            fb.step(
                10.0, ph=eng.state.ph, paco2=eng.state.pa_co2, resting_paco2=40.0,
                renal_function=eng.patient.renal_function,
                renal_clearance_factor=eng.patient.renal_clearance_factor,
                renal_perfusion=eng.hemo.renal_perfusion,
                hepatic_function=eng.patient.hepatic_function,
                oxygen_supply=1.0, epinephrine=0.0,
                insulin_k_uptake=gs.insulin_k_uptake,
            )
    assert surg.glucose.state.glucose_mg_dl > awake.glucose.state.glucose_mg_dl + 30.0
    assert surg.glucose.state.egp_mg_kg_min > awake.glucose.state.egp_mg_kg_min + 0.4


@pytest.mark.clinical
def test_sepsis_causes_stress_hyperglycemia_revelly_2005(engine_factory, advance_time):
    """Revelly 2005: sepsis raises EGP and produces stress hyperglycemia with elevated insulin."""
    septic = engine_factory(config=SimulationConfig(dt=2.0, maintenance_fluid_ml_hr=0.0), start=True)
    egp0 = septic.glucose.state.egp_mg_kg_min
    septic.start_sepsis()
    # Verify 10 min full-engine sepsis wiring, then step sepsis, glucose, and fluids directly to 60 min.
    advance_time(septic, 600.0, dt=10.0, monitors=False)
    for _ in range(50 * 6):
        septic.sepsis.step(10.0)
        _step_glucose_fluids_direct(septic, 10.0, sepsis_sev=septic.sepsis.severity)
    assert septic.glucose.state.glucose_mg_dl > 120.0
    assert septic.glucose.state.insulin_mu_l > 20.0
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
    # Verify 5 min full-engine CPB cooling wiring, then step thermal, glucose, and fluids directly to 45 min.
    advance_time(cpb, 300.0, dt=10.0, monitors=False)
    for _ in range(40 * 6):
        step_temperature(cpb, 10.0, cpb_mean_flow_l_min=4.5)
        _step_glucose_fluids_direct(cpb, 10.0, cpb_active=True, temp_c=cpb.state.temp_c)
    cold_ins = cpb.glucose.state.insulin_mu_l
    cold_bg = cpb.glucose.state.glucose_mg_dl
    assert cold_ins < 7.0

    cpb.set_ecmo_heater_cooler(True, 37.5)
    advance_time(cpb, 300.0, dt=10.0, monitors=False)
    for _ in range(40 * 6):
        step_temperature(cpb, 10.0, cpb_mean_flow_l_min=4.5)
        _step_glucose_fluids_direct(cpb, 10.0, cpb_active=True, temp_c=cpb.state.temp_c)
    assert cpb.glucose.state.insulin_mu_l > cold_ins * 2.0
    assert cpb.glucose.state.glucose_mg_dl > cold_bg + 15.0


@pytest.mark.clinical
def test_kuntschen_1985_1986_hypothermic_cpb_egp_insulin_and_clamp_ir():
    """Kuntschen 1985 and 1986: 28 C hypothermic CPB blocks hyperglycemia-stimulated insulin
    release and suppresses hepatic EGP (flattening glucose-free BG and accelerating early
    0.5 g/kg glucose-prime clearance vs normothermia), then rebounds on rewarming; CPB
    markedly lowers hyperinsulinemic-clamp peripheral disposal (2.6-2.8 vs 4.6-4.8 mg/kg/min)."""
    from anasim.physiology.glucose import GlucoseModel

    # 1. Hyperinsulinemic euglycemic clamp (~300 mU/L, BG 106 mg/dL): CPB adds peripheral IR.
    gm_clamp = GlucoseModel(lean_mass_kg=56.0, ecf_l=14.0, age=55.0)
    gir_pre = gm_clamp._compute_rd_mg_kg_min(
        106.0, 300.0, epi_met=0.0, sepsis_severity=0.0, surg_stress=0.35, temp_q10=1.0, anesthetic_depth=0.8, cpb_ir=0.0,
    )
    gir_cpb = gm_clamp._compute_rd_mg_kg_min(
        106.0, 300.0, epi_met=0.0, sepsis_severity=0.0, surg_stress=1.0, temp_q10=1.0, anesthetic_depth=0.8, cpb_ir=1.0,
    )
    assert gir_cpb < gir_pre * 0.65

    # 2. 0.5 g/kg glucose prime under volatile CPB (Kuntschen 1986 Fig. 3): 28 C CPB blocks
    # hyperglycemia-stimulated insulin secretion while suppressing hepatic EGP.
    gm_norm = GlucoseModel(lean_mass_kg=56.0, ecf_l=14.0, age=55.0)
    gm_hypo = GlucoseModel(lean_mass_kg=56.0, ecf_l=14.0, age=55.0)
    for gm in (gm_norm, gm_hypo):
        gm._standalone_glucose_mmol += (35.0 * 1000.0) / 180.156
    for _ in range(45):
        gm_norm.step(60.0, temp_c=37.0, cpb_active=True, mac_sevo=1.0, anesthetic_depth=0.8)
        gm_hypo.step(60.0, temp_c=28.0, cpb_active=True, mac_sevo=1.0, anesthetic_depth=0.8)
    assert gm_hypo.state.insulin_mu_l < gm_norm.state.insulin_mu_l * 0.40
    assert gm_hypo.state.egp_mg_kg_min < gm_norm.state.egp_mg_kg_min * 0.45

    # 3. Glucose-free 28 C CPB stays flatter during cooling than 37 C CPB, then rebounds on rewarming.
    gf_norm = GlucoseModel(lean_mass_kg=56.0, ecf_l=14.0, age=55.0)
    gf_hypo = GlucoseModel(lean_mass_kg=56.0, ecf_l=14.0, age=55.0)
    for _ in range(50):
        gf_norm.step(60.0, temp_c=37.0, cpb_active=True, anesthetic_depth=0.8)
        gf_hypo.step(60.0, temp_c=28.0, cpb_active=True, anesthetic_depth=0.8)
    bg_hypo_cool = gf_hypo.state.glucose_mg_dl
    assert bg_hypo_cool < gf_norm.state.glucose_mg_dl - 12.0
    for _ in range(50):
        gf_hypo.step(60.0, temp_c=36.5, cpb_active=True, anesthetic_depth=0.8)
    assert gf_hypo.state.glucose_mg_dl > bg_hypo_cool + 25.0


@pytest.mark.clinical
def test_t2d_impairs_insulin_glucose_disposal_kolterman_1981(engine_factory, advance_time):
    """Kolterman 1981: T2D reduces insulin-stimulated glucose disposal."""
    t2d = engine_factory(
        config=SimulationConfig(dt=2.0, maintenance_fluid_ml_hr=0.0), start=True, type2_diabetes=True
    )
    ctrl = engine_factory(config=SimulationConfig(dt=2.0, maintenance_fluid_ml_hr=0.0), start=True)
    t2d.set_drug_rate("insulin", 4.2)
    ctrl.set_drug_rate("insulin", 4.2)
    # Verify full-engine insulin infusion wiring for 10 min, then continue the euglycemic clamp directly to 90 min.
    for _ in range(10 * 6):
        t2d.hemo.fluids.glucose_mmol = (150.0 / MG_DL_PER_MMOL_L) * t2d.hemo.fluids.ecf_l
        ctrl.hemo.fluids.glucose_mmol = (90.0 / MG_DL_PER_MMOL_L) * ctrl.hemo.fluids.ecf_l
        advance_time(t2d, 10.0, dt=10.0, monitors=False)
        advance_time(ctrl, 10.0, dt=10.0, monitors=False)
    for eng, clamp_g in ((t2d, 150.0), (ctrl, 90.0)):
        ins_pk = eng.pk["insulin"]
        fb = eng.hemo.fluids
        gm = eng.glucose
        rate_mu_s = eng.infusion_rates["insulin"]
        for _ in range(80 * 6):
            fb.glucose_mmol = (clamp_g / MG_DL_PER_MMOL_L) * fb.ecf_l
            ins_pk.step(10.0, rate_mu_s)
            gs = gm.step(10.0, fluids=fb, exo_insulin_cp=ins_pk.state.c1)
            fb.step(
                10.0, ph=eng.state.ph, paco2=eng.state.pa_co2, resting_paco2=40.0,
                renal_function=eng.patient.renal_function,
                renal_clearance_factor=eng.patient.renal_clearance_factor,
                renal_perfusion=eng.hemo.renal_perfusion,
                hepatic_function=eng.patient.hepatic_function,
                oxygen_supply=1.0, epinephrine=0.0,
                insulin_k_uptake=gs.insulin_k_uptake,
            )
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


def test_poc_glucose_and_abg_report_matched_values(engine_factory):
    """POC glucose and ABG report matched glucose values with 10 s POC analysis latency."""
    eng = engine_factory(config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0), baseline_glucose=185.0)
    poc = eng.measure_glucose()
    abg = eng.draw_blood_gas()
    assert poc.glucose == pytest.approx(185.0, abs=0.5)
    assert poc.ready_at == pytest.approx(poc.drawn_at + GLUCOSE_ANALYSIS_TIME_S)
    assert abg.glucose == pytest.approx(185.0, abs=0.5)
    assert eng.actions.since_case(ACTION_GLUCOSE)[-1].amount == pytest.approx(185.0, abs=0.5)


@pytest.mark.invariant
def test_paused_insulin_bolus_updates_insulin_without_clobbering_fluxes(engine_factory, advance_time):
    """Giving an insulin bolus while paused updates insulin_mu_l without clobbering active EGP/Rd fluxes."""
    eng = engine_factory(
        config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0), start=True, baseline_glucose=185.0,
    )
    eng.start_sepsis()
    advance_time(eng, 600.0, dt=10.0, monitors=False)
    eng.stop()
    egp_before, rd_before = eng.glucose.state.egp_mg_kg_min, eng.glucose.state.rd_mg_kg_min
    eng.give_drug_bolus("insulin", 2.0)
    assert eng.glucose.state.egp_mg_kg_min == pytest.approx(egp_before, abs=1e-9)
    assert eng.glucose.state.rd_mg_kg_min == pytest.approx(rd_before, abs=1e-9)
    assert eng.state.insulin_mu_l > 500.0


@pytest.mark.invariant
def test_osmotic_water_plasma_partitioning_and_hyperglycemic_diuresis_refill(engine_factory, advance_time):
    """Acute hyperglycemic osmotic water shifts enter plasma without adding fake solute, and diuresis draws from interstitial excess."""
    eng = engine_factory(
        config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=3),
        start=True,
        baseline_glucose=90.0,
    )
    bv0 = eng.hemo.blood_volume
    na0 = eng.hemo.fluids.amounts["sodium"]
    k0 = eng.hemo.fluids.amounts["potassium"]
    cl0 = eng.hemo.fluids.amounts["chloride"]

    # Raise ECF glucose directly by 25 mmol/L (~450 mg/dL) with no fluid volume added to isolate the osmotic free-water shift.
    eng.hemo.fluids.glucose_mmol += 25.0 * eng.hemo.fluids.ecf_l
    advance_time(eng, 120.0, dt=2.0, monitors=False)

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
    advance_time(eng, 1800.0, dt=10.0, monitors=False)
    uo_delta = eng.hemo.total_urine_out_ml - uo_before
    isf_excess_after_diuresis = (eng.hemo.fluids.interstitial_l - initial_isf_l) * 1000.0
    assert uo_delta > 150.0
    assert isf_excess_after_diuresis < isf_excess_after_shift
    assert eng.hemo.blood_volume > 4000.0


@pytest.mark.invariant
def test_hypotonic_d5w_preserves_blood_volume(engine_factory, advance_time):
    """Hypotonic D5W distributes into ICF while preserving blood volume without ghost collapse."""
    d5 = engine_factory(
        config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True, baseline_glucose=90.0,
    )
    bv0 = d5.hemo.blood_volume
    icf0 = d5.hemo.fluids.icf_l
    d5.fluid_infusion_rate_ml_min = 100.0
    d5.give_d5w(1500.0)
    advance_time(d5, 1800.0, dt=10.0, monitors=False)
    assert d5.state.fluid_in_ml >= 1490.0
    assert d5.hemo.fluids.icf_l > icf0 + 0.05
    assert d5.hemo.blood_volume > bv0 - 300.0


@pytest.mark.invariant
def test_arrest_pre_oxy_blood_gas_reads_live_glucose(engine_factory, advance_time):
    """Venous/circuit blood gas reads live glucose rather than frozen arterial glucose during arrest."""
    d5 = engine_factory(
        config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True, baseline_glucose=90.0,
    )
    d5.start_va_ecmo(blood_flow_l_min=0.0, sweep_gas_l_min=0.0, prime_volume_ml=0.0)
    d5.set_rhythm("ASYSTOLE")
    advance_time(d5, 5.0, dt=1.0, monitors=False)
    art_frozen = d5.glucose.arterial_glucose_mg_dl
    d5.give_d50w(50.0)
    advance_time(d5, 120.0, dt=1.0, monitors=False)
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
        advance_time(eng, 300.0, dt=dt, monitors=False)
        results.append(eng)

    fine, coarse = results
    assert abs(coarse.state.glucose - fine.state.glucose) < 1.5
    assert abs(coarse.state.insulin_mu_l - fine.state.insulin_mu_l) < 1.5
    assert abs(coarse.state.potassium - fine.state.potassium) < 0.05
    assert abs(coarse.state.sodium - fine.state.sodium) < 0.2


@pytest.mark.invariant
def test_low_flow_glycosuria_conserves_mass():
    """Low-flow (circ=0.5) glycosuria mass removed matches reported glycosuria_mg_min without double attenuation."""
    from anasim.physiology.glucose import MG_PER_MMOL, GlucoseModel

    g_perf = GlucoseModel(lean_mass_kg=70.0, ecf_l=14.0, baseline_glucose_mg_dl=350.0)
    g_anuric = GlucoseModel(lean_mass_kg=70.0, ecf_l=14.0, baseline_glucose_mg_dl=350.0)
    g_perf.step(60.0, renal_perfusion=1.0, circulation=0.5)
    g_anuric.step(60.0, renal_perfusion=0.0, circulation=0.5)
    removed_mg = (g_anuric._standalone_glucose_mmol - g_perf._standalone_glucose_mmol) * MG_PER_MMOL
    assert removed_mg == pytest.approx(g_perf.state.glycosuria_mg_min, rel=0.03)


@pytest.mark.invariant
def test_cpb_prime_and_reservoir_update_glucose_immediately(engine_factory):
    """CPB prime and reservoir additions update arterial, POC, and ABG glucose immediately before stepping."""
    cpb = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=3, maintenance_fluid_ml_hr=0.0),
        start=True,
        baseline_glucose=200.0,
    )
    cpb.start_cpb(blood_flow_l_min=4.5, prime_volume_ml=1400.0)
    expected_prime = (cpb.hemo.fluids.glucose_mmol / cpb.hemo.fluids.ecf_l) * MG_DL_PER_MMOL_L
    assert expected_prime < 190.0
    assert cpb.state.glucose == pytest.approx(expected_prime, abs=0.05)
    assert cpb.measure_glucose().glucose == pytest.approx(expected_prime, abs=0.05)
    assert cpb.draw_blood_gas().glucose == pytest.approx(expected_prime, abs=0.05)

    cpb.add_cpb_reservoir_fluid(500.0, kind="crystalloid")
    expected_res = (cpb.hemo.fluids.glucose_mmol / cpb.hemo.fluids.ecf_l) * MG_DL_PER_MMOL_L
    assert expected_res < expected_prime - 2.0
    assert cpb.state.glucose == pytest.approx(expected_res, abs=0.05)
    assert cpb.measure_glucose().glucose == pytest.approx(expected_res, abs=0.05)


@pytest.mark.invariant
def test_hypoglycemic_steady_state_matches_awake_equilibrium(engine_factory):
    """Hidden steady_state settle at baseline_glucose=40 seeds the same cerebral hypoglycemic_dysfunction as awake."""
    hypo_ss = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=3, maintenance_fluid_ml_hr=0.0),
        start=False,
        baseline_glucose=40.0,
    )
    hypo_awake = engine_factory(
        config=SimulationConfig(mode="awake", dt=0.5, rng_seed=3, maintenance_fluid_ml_hr=0.0),
        start=False,
        baseline_glucose=40.0,
    )
    assert hypo_ss.cerebral.hypoglycemic_dysfunction > 0.0
    assert hypo_ss.cerebral.hypoglycemic_dysfunction == pytest.approx(
        hypo_awake.cerebral.hypoglycemic_dysfunction, abs=1e-6,
    )


@pytest.mark.invariant
def test_low_flow_osmotic_diuresis_avoids_double_circulation_scaling(engine_factory, advance_time):
    """Low-flow osmotic diuresis in hemo_volume scales linearly with circulation rather than circulation^2."""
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
        advance_time(e, 60.0, dt=1.0, monitors=False)
    u_hi0, u_lo0 = hi_g.hemo.total_urine_out_ml, lo_g.hemo.total_urine_out_ml
    advance_time(hi_g, 1.0, dt=1.0, monitors=False)
    advance_time(lo_g, 1.0, dt=1.0, monitors=False)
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


def test_glucose_shock_stress_gates_on_brainstem_viability(engine_factory, advance_time):
    """Brain death (brainstem_viability == 0) extinguishes neuroendocrine shock_stress EGP surge."""
    intact = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=2), start=True)
    bd = copy.deepcopy(intact)
    bd.cerebral.anoxic_s = 700.0
    bd.cerebral.cortical_injury = 1.0
    bd.cerebral.brainstem_injury = 1.0
    for e in (intact, bd):
        e.hemo.add_volume(-1600.0)
        advance_time(e, 180.0, dt=1.0, monitors=False)
    assert intact.glucose.state.egp_mg_kg_min > bd.glucose.state.egp_mg_kg_min + 0.5


@pytest.mark.clinical
def test_late_pregnancy_insulin_resistance(engine_factory, advance_time):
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
        advance_time(eng, 300.0, dt=10.0, monitors=False)
        ins_pk = eng.pk["insulin"]
        rate = eng.infusion_rates["insulin"]
        for _ in range(25 * 6):
            ins_pk.step(10.0, rate)
            _step_glucose_fluids_direct(eng, 10.0, exo_ins=ins_pk.state.c1)
    assert preg.glucose.state.glucose_mg_dl > nonpreg.glucose.state.glucose_mg_dl + 10.0


@pytest.mark.clinical
def test_rizza_1979_insulin_hypoglycemia_counterregulation(engine_factory, advance_time):
    """Rizza 1979 (n=13 healthy adults, 0.04 U/kg IV insulin bolus): reported saline control nadir
    47 +/- 2 mg/dL (SEM) at 30 min, peak Ra 3.70 +/- 0.24 mg/kg/min at 40 min, recovery to 92 +/- 3 mg/dL
    by 85-90 min; checks model nadir, EGP surge, and spontaneous recovery bands."""
    eng = engine_factory(
        config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    eng.give_drug_bolus("insulin", 0.04 * 70.0)
    min_g = eng.state.glucose
    peak_egp = 0.0
    # Verify 10 min full-engine bolus wiring, then integrate insulin PK, glucose, and fluids directly to 90 min.
    for _ in range(10 * 6):
        advance_time(eng, 10.0, dt=10.0, monitors=False)
        min_g = min(min_g, eng.state.glucose)
        peak_egp = max(peak_egp, eng.glucose.state.egp_mg_kg_min)
    ins_pk = eng.pk["insulin"]
    for _ in range(80 * 6):
        ins_pk.step(10.0, 0.0)
        gs = _step_glucose_fluids_direct(eng, 10.0, exo_ins=ins_pk.state.c1)
        min_g = min(min_g, gs.glucose_mg_dl)
        peak_egp = max(peak_egp, gs.egp_mg_kg_min)
    assert 42.0 <= min_g <= 62.0
    assert 2.8 <= peak_egp <= 4.6
    assert eng.glucose.state.glucose_mg_dl > min_g + 12.0


@pytest.mark.clinical
def test_allon_1990_esrd_insulin_d50w_hyperkalemia_and_rebound_hypoglycemia(engine_factory, advance_time):
    """Allon and Copkney 1990 (n=12 hemodialysis patients, K0 = 5.48 +/- 0.21 SE mmol/L,
    10 U regular insulin + 25 g D50W): reported maximal K+ fall 0.65 +/- 0.09 mmol/L (SE)
    at 45 min (1.21 +/- 0.19 with 20 mg nebulized albuterol), and glucose 10.3 +/- 0.6 mmol/L
    (~186 mg/dL) at 15 min falling to 2.8 +/- 0.3 mmol/L (~50 mg/dL) at 60 min."""
    eng = engine_factory(
        config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
        start=True,
        renal_function=0.05,
    )
    eng.hemo.fluids.amounts["potassium"] = 5.48 * eng.hemo.fluids.ecf_l
    eng.hemo.fluids.cell_k_mmol *= 5.48 / 4.0
    eng.state.potassium = eng.hemo.fluids.arterial_potassium
    k0 = eng.state.potassium
    eng.give_drug_bolus("insulin", 10.0)
    eng.give_d50w(50.0)
    g_15 = None
    min_k = k0
    # Verify 10 min full-engine bolus and dextrose wiring, then integrate directly to 60 min.
    for _ in range(10):
        advance_time(eng, 60.0, dt=10.0, monitors=False)
        min_k = min(min_k, eng.state.potassium)
    ins_pk = eng.pk["insulin"]
    for minute in range(11, 61):
        for _ in range(6):
            ins_pk.step(10.0, 0.0)
            _step_glucose_fluids_direct(eng, 10.0, exo_ins=ins_pk.state.c1)
            min_k = min(min_k, eng.hemo.fluids.arterial_potassium)
        if minute == 15:
            g_15 = eng.glucose.state.glucose_mg_dl
    assert g_15 is not None and 155.0 <= g_15 <= 230.0
    assert 0.55 <= k0 - min_k <= 1.15
    assert eng.glucose.state.glucose_mg_dl < 70.0


@pytest.mark.clinical
def test_chothia_2014_insulin_d50w_vs_d50w_alone_and_k0_independence(engine_factory, advance_time):
    """Chothia 2014 (n=10 nondiabetic HD crossover, mean +/- SD): 10 U insulin + 50 g D50W
    lowered K+ by 0.83 +/- 0.53 mmol/L at 60 min (K0 = 6.01 +/- 0.87), while 50 g D50W alone
    lowered K+ by 0.50 +/- 0.31 mmol/L (K0 = 6.23 +/- 1.20); ΔK is independent of baseline K0
    (Alvestrand 1984)."""
    base = engine_factory(
        config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
        start=True,
        renal_function=0.05,
    )

    def _run_k(k0: float, give_insulin: bool) -> float:
        eng = copy.deepcopy(base)
        eng.hemo.fluids.amounts["potassium"] = k0 * eng.hemo.fluids.ecf_l
        eng.hemo.fluids.cell_k_mmol *= k0 / 4.0
        eng.state.potassium = k0
        if give_insulin:
            eng.give_drug_bolus("insulin", 10.0)
        eng.give_d50w(100.0)  # 50 g dextrose
        # Verify full-engine bolus and dextrose infusion wiring over 10 min, then continue direct integration to 60 min.
        advance_time(eng, 600.0, dt=10.0, monitors=False)
        ins_pk = eng.pk["insulin"]
        fb = eng.hemo.fluids
        gm = eng.glucose
        for _ in range(50 * 6):
            ins_pk.step(10.0, 0.0)
            gs = gm.step(10.0, fluids=fb, exo_insulin_cp=ins_pk.state.c1)
            fb.step(
                10.0, ph=eng.state.ph, paco2=eng.state.pa_co2, resting_paco2=40.0,
                renal_function=eng.patient.renal_function,
                renal_clearance_factor=eng.patient.renal_clearance_factor,
                renal_perfusion=eng.hemo.renal_perfusion,
                hepatic_function=eng.patient.hepatic_function,
                oxygen_supply=1.0, epinephrine=0.0,
                insulin_k_uptake=gs.insulin_k_uptake,
            )
        return fb.arterial_potassium - k0

    dk_ins_high = _run_k(6.0, give_insulin=True)
    dk_ins_norm = _run_k(4.0, give_insulin=True)
    dk_d50_only = _run_k(6.2, give_insulin=False)

    assert -1.20 <= dk_ins_high <= -0.60
    assert -0.85 <= dk_d50_only <= -0.35
    assert dk_ins_high < dk_d50_only - 0.12
    assert abs(dk_ins_high - dk_ins_norm) < 0.15


@pytest.mark.clinical
def test_porte_1966_epinephrine_and_shock_stress_hyperglycemia(engine_factory, advance_time):
    """IV epinephrine suppresses insulin while raising glucose (Porte 1966, n=5 at 6 mcg/min; Clutter 1980; Marker 1998); AnaSim's hemorrhagic-shock stress coupling reproduces the same pattern."""
    epi = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
        start=True, age=35.0, weight=70.0, height=175.0, sex="male",
    )
    shock = copy.deepcopy(epi)
    glu0, ins0 = epi.state.glucose, epi.state.insulin_mu_l
    epi.set_drug_rate("epi", 6.0)
    advance_time(epi, 300.0, dt=10.0, monitors=False)
    epi_pk = epi.pk["epi"]
    epi_rate = epi.infusion_rates["epi"]
    for _ in range(25 * 6):
        epi_pk.step(10.0, epi_rate)
        _step_glucose_fluids_direct(epi, 10.0, exo_epi=epi_pk.state.ce)
    assert epi.glucose.state.glucose_mg_dl > glu0 + 25.0
    assert epi.glucose.state.insulin_mu_l < ins0 * 0.80

    shock.hemo.add_volume(-1500.0)
    advance_time(shock, 300.0, dt=10.0, monitors=False)
    hem_shock = max(
        clamp01((shock.hemo._volume_deficit_fraction - 0.12) / 0.28),
        clamp01((60.0 - shock.state.map) / 28.0),
    )
    for _ in range(25 * 6):
        _step_glucose_fluids_direct(shock, 10.0, shock_stress=hem_shock)
    assert shock.glucose.state.glucose_mg_dl > glu0 + 3.0
    assert shock.glucose.state.insulin_mu_l < ins0 * 0.90


@pytest.mark.clinical
def test_polonsky_1988_catalano_1998_insulin_clearance_scaling():
    """Polonsky 1988 (n=14 lean vs 15 obese) and Catalano 1998 (n=16 pregnancy): exogenous insulin
    clearance per BSA stays steady in obesity and rises ~22-24% in pregnancy."""
    p_np = Patient(age=30.0, weight=65.0, height=165.0, sex="female")
    p_pg = Patient(age=30.0, weight=65.0, height=165.0, sex="female", gestational_age_weeks=36.0)
    cl_ratio = InsulinPK(p_pg).cl1 / InsulinPK(p_np).cl1
    assert 1.18 < cl_ratio < 1.26

    p_obese = Patient(age=40.0, weight=135.0, height=175.0, sex="male")
    p_lean = Patient(age=40.0, weight=70.0, height=175.0, sex="male")
    assert InsulinPK(p_obese).cl1 / p_obese.bsa == pytest.approx(
        InsulinPK(p_lean).cl1 / p_lean.bsa, rel=0.12,
    )


@pytest.mark.invariant
def test_glucose_zero_dt_step_syncs_glucose(engine_factory):
    """GlucoseModel.step(0.0) refreshes state.glucose_mg_dl alongside arterial_glucose_mg_dl."""
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=15), start=False)
    eng.hemo.fluids.infuse(50.0, 50.0, 0.0, "d50w")
    gs = eng.glucose.step(0.0, fluids=eng.hemo.fluids)
    assert gs.glucose_mg_dl == pytest.approx(gs.arterial_glucose_mg_dl, abs=1e-6)
    assert gs.glucose_mg_dl > 200.0


@pytest.mark.clinical
def test_tanaka_2005_sevoflurane_blunts_glucose_stimulated_insulin(engine_factory, advance_time):
    """Tanaka 2005 (n=15 sevoflurane + n=15 isoflurane across 0.5-1.5 MAC with 66% N2O vs n=5 awake controls,
    20 g D50W IVGTT): volatile anesthesia suppresses acute insulin secretion by ~77% and slows glucose clearance."""
    awake = engine_factory(config=SimulationConfig(mode="awake", dt=2.0, maintenance_fluid_ml_hr=0.0), start=True)
    sevo = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=2.0, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    sevo.give_drug_bolus("roc", 70.0)
    sevo.set_drug_rate("roc", 10.0)
    awake_ins0, sevo_ins0 = awake.state.insulin_mu_l, sevo.state.insulin_mu_l
    awake.give_d50w(40.0)  # 20 g IVGTT
    sevo.give_d50w(40.0)
    peak_awake_delta = 0.0
    peak_sevo_delta = 0.0
    # Verify 5 min full-engine IVGTT wiring, then continue direct integration to 30 min.
    for _ in range(5 * 12):
        advance_time(awake, 5.0, dt=5.0, monitors=False)
        advance_time(sevo, 5.0, dt=5.0, monitors=False)
        peak_awake_delta = max(peak_awake_delta, awake.state.insulin_mu_l - awake_ins0)
        peak_sevo_delta = max(peak_sevo_delta, sevo.state.insulin_mu_l - sevo_ins0)
    for _ in range(25 * 6):
        gs_a = _step_glucose_fluids_direct(awake, 10.0)
        gs_s = _step_glucose_fluids_direct(sevo, 10.0, mac_sevo=sevo.state.mac_sevo)
        peak_awake_delta = max(peak_awake_delta, gs_a.insulin_mu_l - awake_ins0)
        peak_sevo_delta = max(peak_sevo_delta, gs_s.insulin_mu_l - sevo_ins0)
    suppression = 1.0 - peak_sevo_delta / max(1e-6, peak_awake_delta)
    assert 0.55 <= suppression <= 0.88
    assert sevo.glucose.state.glucose_mg_dl > awake.glucose.state.glucose_mg_dl + 10.0


@pytest.mark.clinical
def test_surgical_hyperglycemia_blunted_by_epidural_and_high_dose_opioid(engine_factory, advance_time):
    """Lattermann 2002 (N=16 colorectal surgery: GA +40 vs GA+EDA +13 mg/dL, -68%);
    Schricker 2001 (remifentanil-based anesthesia lowers surgical endogenous glucose production):
    neuraxial analgesia and high-dose remifentanil attenuate intraoperative surgical hyperglycemia."""
    ga = engine_factory(
        config=SimulationConfig(mode="steady_state", tci_enabled=False, dt=2.0, maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True, age=60.0, weight=70.0, height=170.0, sex="male", surgical_site="lower_abdominal",
    )
    eda = copy.deepcopy(ga)
    eda.place_epidural()
    eda.give_epidural_bolus("bupivacaine", 15.0)
    eda.set_epidural_infusion(8.0)
    for _ in range(150):
        eda.neuraxial.step(10.0, circulation=1.0)
    advance_time(eda, 60.0, dt=5.0, monitors=False)

    hi_op = copy.deepcopy(ga)
    hi_op.give_drug_bolus("remi", 140.0)
    hi_op.set_drug_rate("remi", 0.40)
    advance_time(hi_op, 180.0, dt=5.0, monitors=False)

    g0_ga, g0_eda, g0_op = ga.state.glucose, eda.state.glucose, hi_op.state.glucose
    # Verify 5 min full-engine GA/EDA/high-opioid stress attenuation wiring, then integrate directly to 60 min.
    for eng in (ga, eda, hi_op):
        eng.start_disturbance("stim_sustained_surgery")
        advance_time(eng, 300.0, dt=10.0, monitors=False)
    assert eda.glucose.state.egp_mg_kg_min < ga.glucose.state.egp_mg_kg_min
    assert hi_op.glucose.state.egp_mg_kg_min < ga.glucose.state.egp_mg_kg_min

    for eng in (ga, eda, hi_op):
        nx_keep = 0.15 + 0.85 * (1.0 - eng.neuraxial.surgical_analgesia(eng.patient.surgical_site))
        op_ce = eng.state.opioid_ce
        op_keep = 1.0 - 0.55 * hill_function(op_ce - 2.5, 4.0, 1.5) if op_ce > 2.5 else 1.0
        surg_stim = nx_keep * op_keep
        for _ in range(55 * 6):
            _step_glucose_fluids_direct(eng, 10.0, mac_sevo=eng.state.mac_sevo, surg_stim=surg_stim)

    # General anesthesia reduces peripheral/CNS glucose clearance (~20-30%) across both GA and EDA
    # (Lattermann 2002; Schricker 2001; Kaisti 2003), while epidural block lowers EGP below awake rest.
    assert eda.glucose.state.egp_mg_kg_min < ga.glucose.state.egp_mg_kg_min - 0.10
    assert hi_op.glucose.state.egp_mg_kg_min < ga.glucose.state.egp_mg_kg_min - 0.02
    assert eda.glucose.state.egp_mg_kg_min < eda.glucose._rest_egp_mg_kg_min
    ga_clearance = ga.glucose.state.rd_mg_kg_min / (ga.glucose.state.glucose_mg_dl / 100.0)
    base_clearance = ga.glucose._rest_egp_mg_kg_min / (ga.glucose.baseline_glucose_mg_dl / 100.0)
    assert ga_clearance < 0.85 * base_clearance

    d_ga = ga.glucose.state.glucose_mg_dl - g0_ga
    d_eda = eda.glucose.state.glucose_mg_dl - g0_eda
    d_op = hi_op.glucose.state.glucose_mg_dl - g0_op
    assert d_ga > 10.0
    assert d_eda < 0.65 * d_ga
    assert d_op < 0.85 * d_ga


@pytest.mark.clinical
def test_unstimulated_ga_glucose_stability_and_volatile_surgical_hyperglycemia(engine_factory, advance_time):
    """Diltoer and Camu 1988 / Cok 2011 / Tanaka 2005: unstimulated general anesthesia holds
    blood glucose near baseline by suppressing basal hepatic EGP alongside CNS glucose uptake,
    whereas sustained surgical stress produces greater hyperglycemia under volatile anesthesia
    than propofol TIVA."""
    tiva_unstim = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", dt=2.0, maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True,
    )
    sevo_unstim = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=2.0, maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True,
    )
    for eng in (tiva_unstim, sevo_unstim):
        g0 = eng.state.glucose
        egp0 = eng.glucose.state.egp_mg_kg_min
        advance_time(eng, 2.0, dt=2.0, monitors=False)
        assert eng.glucose.state.egp_mg_kg_min == pytest.approx(egp0, rel=0.02)
        advance_time(eng, 298.0, dt=2.0, monitors=False)
        for _ in range(55 * 6):
            _step_glucose_fluids_direct(eng, 10.0, mac_sevo=eng.state.mac_sevo, surg_stim=0.0)
        assert abs(eng.glucose.state.glucose_mg_dl - g0) < 4.0
        assert eng.glucose.state.egp_mg_kg_min < eng.glucose._rest_egp_mg_kg_min * 0.88

    tiva_surg = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", dt=2.0, maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True,
    )
    sevo_surg = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=2.0, maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True,
    )
    for eng in (tiva_surg, sevo_surg):
        eng.start_disturbance("stim_sustained_surgery")
        advance_time(eng, 300.0, dt=10.0, monitors=False)
        for _ in range(115 * 6):
            _step_glucose_fluids_direct(eng, 10.0, mac_sevo=eng.state.mac_sevo, surg_stim=1.0)
    assert sevo_surg.glucose.state.glucose_mg_dl > tiva_surg.glucose.state.glucose_mg_dl + 2.0


@pytest.mark.clinical
def test_esrd_renal_gluconeogenesis_and_pregnancy_beta_reserve(engine_factory, advance_time):
    """Meyer 1999 / Woerle 2003: severe renal impairment blunts epinephrine-stimulated and
    hypoglycemic counter-regulatory EGP (renal gluconeogenesis ~50% of epi-stimulated EGP
    and ~20% of hypoglycemic basal EGP rebound), while term pregnancy avoids double-counting
    beta-cell secretory reserve on top of basal insulin scaling."""
    from anasim.physiology.glucose import GlucoseModel

    g_norm = GlucoseModel(lean_mass_kg=60.0, ecf_l=14.0, renal_function=1.0, baseline_glucose_mg_dl=90.0)
    g_esrd = GlucoseModel(lean_mass_kg=60.0, ecf_l=14.0, renal_function=0.10, baseline_glucose_mg_dl=90.0)
    # Resting euglycemic EGP stays within ~1% before counter-regulatory challenge.
    g_norm.step(60.0)
    g_esrd.step(60.0)
    assert g_esrd.state.egp_mg_kg_min == pytest.approx(g_norm.state.egp_mg_kg_min, rel=0.01)

    # Epinephrine challenge raises EGP less in ESRD than in normal renal function.
    for _ in range(15):
        g_norm.step(60.0, exo_epinephrine_ng_ml=1.0)
        g_esrd.step(60.0, exo_epinephrine_ng_ml=1.0)
    assert g_esrd.state.egp_mg_kg_min < g_norm.state.egp_mg_kg_min - 0.15

    # Hypoglycemic EGP rebound is also attenuated in ESRD.
    h_norm = GlucoseModel(lean_mass_kg=60.0, ecf_l=14.0, renal_function=1.0, baseline_glucose_mg_dl=90.0)
    h_esrd = GlucoseModel(lean_mass_kg=60.0, ecf_l=14.0, renal_function=0.10, baseline_glucose_mg_dl=90.0)
    h_norm._standalone_glucose_mmol = h_esrd._standalone_glucose_mmol = (52.0 / MG_DL_PER_MMOL_L) * 14.0
    for _ in range(10):
        h_norm.step(60.0)
        h_esrd.step(60.0)
    assert h_esrd.state.egp_mg_kg_min < h_norm.state.egp_mg_kg_min - 0.10

    # Pregnancy _beta_stim_max remains bounded without double-counting basal_insulin_scale.
    e_np = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=21), sex="female")
    e_preg = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=21),
        sex="female", gestational_age_weeks=39.0,
    )
    assert 1.15 <= e_preg.glucose._beta_stim_max / e_np.glucose._beta_stim_max <= 1.45
