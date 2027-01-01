"""Tests for heparin and protamine PK/PD, ACT, protamine reactions, dilutional coagulopathy, blood products, ROTEM, and TXA."""

import copy
import math

import pytest

from anasim.core.state import SimulationConfig
from anasim.patient.patient import Patient
from anasim.patient.pk_models import HeparinPK, ProtaminePK, TranexamicAcidPK
from anasim.physiology.coagulation import CoagulationModel
from anasim.physiology.hemodynamics import BLOOD_VOLUME_MIN


def _steady_engine(engine_factory, *, dt: float = 0.5, seed: int = 11):
    return engine_factory(
        config=SimulationConfig(
            mode="steady_state", dt=dt, rng_seed=seed, arterial_line_enabled=True,
        ),
        start=True,
        age=60, weight=70, height=172, sex="male", baseline_hb=13.5,
    )


@pytest.mark.clinical
def test_bull_1975_heparin_act_dose_response_and_cpb_hemodilution(engine_factory, advance_time):
    """Bull 1975: baseline ACT ~120 s, 100 U/kg -> ~250-300 s, 300 U/kg -> >=480 s."""
    eng = _steady_engine(engine_factory)
    assert eng.state.act_s == pytest.approx(120.0, abs=1.0)
    assert eng.coagulation.state.bleeding_multiplier == 1.0
    assert eng.coagulation.state.protamine_svr_factor == 1.0
    assert eng.coagulation.state.protamine_pvr_factor == 1.0

    # 100 U/kg (7,000 U): vascular / ECMO range
    eng.give_drug_bolus("heparin", 7000.0)
    advance_time(eng, 120.0, dt=0.5, monitors=False)
    act_100 = eng.state.act_s
    assert 220.0 <= act_100 <= 340.0

    # Additional 200 U/kg (total 300 U/kg): CPB therapeutic range (>=480 s)
    eng.give_drug_bolus("heparin", 14000.0)
    advance_time(eng, 120.0, dt=0.5, monitors=False)
    act_300 = eng.state.act_s
    assert act_300 >= 480.0
    hep_pre_cpb = eng.state.heparin_u_ml

    # Point-of-care ACT measurement records drawn time and 60 s analysis latency
    sample = eng.measure_act()
    assert sample.act_s == pytest.approx(act_300, abs=1.0)
    assert sample.ready_at == pytest.approx(sample.drawn_at + 60.0)

    # CPB crystalloid prime expands plasma V1, diluting heparin concentration
    eng.start_cpb(blood_flow_l_min=4.5, prime_volume_ml=1500.0, prime_hematocrit=0.0)
    advance_time(eng, 30.0, dt=0.5, monitors=False)
    assert eng.state.heparin_u_ml < hep_pre_cpb * 0.85


@pytest.mark.clinical
def test_bjornsson_1982_nonlinear_heparin_half_life(measure_decay):
    """Bjornsson 1982 (25-75 U/kg, extrapolated to 100/300 U/kg): heparin half-life lengthens markedly with dose."""
    patient = Patient(age=40, weight=70, height=170, sex="male")

    def _time_to_half_c1(dose_u_kg: float) -> float:
        hep = HeparinPK(patient)
        coag = CoagulationModel()
        prot = ProtaminePK(patient)
        hep.state.c1 += (dose_u_kg * patient.weight) / hep.v1
        # Wait 10 min for initial central mixing, then measure apparent decay t1/2.
        for _ in range(300):
            coag.step(2.0, hep, prot)
        c0 = coag.state.heparin_u_ml
        elapsed_s = 0.0
        while elapsed_s < 18000.0 and coag.state.heparin_u_ml > 0.5 * c0:
            coag.step(2.0, hep, prot)
            elapsed_s += 2.0
        return elapsed_s / 60.0

    t_25 = _time_to_half_c1(25.0)
    t_100 = _time_to_half_c1(100.0)
    t_300 = _time_to_half_c1(300.0)
    assert 18.0 <= t_25 <= 45.0
    assert t_100 > t_25 + 15.0
    assert t_300 > t_100 + 30.0
    assert t_300 >= 95.0

    hep_low, hep_high = HeparinPK(patient), HeparinPK(patient)
    hep_low.state.c1 = hep_low.state.ce = 100.0
    hep_high.state.c1 = hep_high.state.ce = 5000.0
    assert measure_decay(hep_high, 0.5, 14400, step_s=5.0) > measure_decay(hep_low, 0.5, 14400, step_s=5.0) * 3.0


@pytest.mark.clinical
def test_butterworth_2002_protamine_clearance_and_teoh_2004_heparin_rebound():
    """Butterworth 2002: rapid protamine disappearance (t1/2 ~4.5 min post-CPB);
    Teoh 2004: peripheral heparin redistribution produces heparin rebound after initial slow infusion reversal,
    abolished by low-dose continuous protamine infusion (25 mg/hr).
    """
    patient = Patient(age=40, weight=70, height=170, sex="male")

    # 1. Rapid protamine clearance alone
    hep_p, prot_p, coag_p = HeparinPK(patient), ProtaminePK(patient), CoagulationModel()
    prot_p.state.c1 += 50.0 / prot_p.v1
    coag_p.record_protamine_bolus(50.0, prot_p.v1, circulation=1.0)
    coag_p.step(0.01, hep_p, prot_p)
    c0 = coag_p.state.protamine_ug_ml
    assert c0 > 7.0
    for _ in range(270):
        coag_p.step(1.0, hep_p, prot_p)  # 4.5 min ~= 1 half-life
    assert 0.35 * c0 <= coag_p.state.protamine_ug_ml <= 0.65 * c0
    for _ in range(930):
        coag_p.step(1.0, hep_p, prot_p)  # 20 min total -> nearly cleared
    assert coag_p.state.protamine_ug_ml < 0.08 * c0

    # 2. Heparin rebound after initial slow infusion reversal vs prevention with 25 mg/hr infusion
    base_hep, base_prot, base_coag = HeparinPK(patient), ProtaminePK(patient), CoagulationModel()
    base_hep.state.c1 += (300.0 * patient.weight) / base_hep.v1
    # Allow 60 min for peripheral compartment loading (typical CPB duration).
    for _ in range(720):
        base_coag.step(5.0, base_hep, base_prot)
    # Neutralize remaining central heparin slowly (~150 mg over 10 min = 0.25 mg/s).
    for _ in range(300):
        base_coag.step(2.0, base_hep, base_prot, protamine_rate_mg_s=15.0 / 60.0)

    def _run_reversal(post_infusion_mg_min: float) -> tuple[float, float]:
        hep, prot, coag = copy.deepcopy((base_hep, base_prot, base_coag))
        rate_mg_s = post_infusion_mg_min / 60.0
        for _ in range(90):
            coag.step(2.0, hep, prot, protamine_rate_mg_s=rate_mg_s)
        act_post = coag.state.act_s
        for _ in range(900):
            coag.step(5.0, hep, prot, protamine_rate_mg_s=rate_mg_s)
        return act_post, coag.state.act_s

    act_post_bolus, act_rebound = _run_reversal(0.0)
    act_post_inf, act_no_rebound = _run_reversal(25.0 / 60.0)  # 25 mg/hr (Teoh 2004)
    assert act_post_bolus <= 135.0
    assert act_rebound > act_post_bolus + 20.0
    assert act_post_inf <= 135.0
    assert act_no_rebound < act_rebound - 15.0
    assert act_no_rebound <= 135.0


@pytest.mark.clinical
def test_mochizuki_1998_excess_protamine_prolongs_act(engine_factory, advance_time):
    """Mochizuki 1998 (in vitro P:H 1.3:1 to 7.8:1), Boer 2018 (INTEM CT more sensitive
    than ACT + excess bleeding), and Hanke 2021 (in vitro 4:1 ROTEM CT/CFT/MCF reversed by
    re-heparinization): excess free protamine prolongs ROTEM INTEM/HEPTEM early, raises
    bleeding multiplier, and prolongs ACT steeply at higher P:H ratios (exceeding +170 s at 7.8:1)."""
    eng = _steady_engine(engine_factory, dt=2.0)
    eng.give_drug_bolus("heparin", 15000.0)  # 150 mg protamine equivalent
    advance_time(eng, 120.0, dt=2.0, monitors=False)
    assert eng.state.act_s > 380.0

    # Appropriate slow neutralization (~150 mg over 10 min) normalizes ACT.
    eng.set_drug_rate("protamine", 15.0)
    advance_time(eng, 600.0, dt=2.0, monitors=False)
    eng.set_drug_rate("protamine", 0.0)
    advance_time(eng, 120.0, dt=2.0, monitors=False)
    act_neutralized = eng.state.act_s
    rotem_neut = eng.measure_rotem()
    assert act_neutralized <= 135.0

    # Moderate excess protamine (200 mg) prolongs ROTEM INTEM/HEPTEM CT strongly and raises
    # bleeding multiplier even while ACT rises modestly (Boer 2018).
    eng.give_drug_bolus("protamine", 200.0)
    advance_time(eng, 60.0, dt=2.0, monitors=False)
    assert eng.state.heparin_u_ml < 0.05
    assert eng.state.protamine_ug_ml > 20.0
    rotem_mod = eng.measure_rotem()
    assert rotem_mod.intem.ct_s > rotem_neut.intem.ct_s + 40.0
    assert rotem_mod.heptem_intem_ct_ratio == pytest.approx(1.0, abs=1e-6)
    assert eng.coagulation.state.bleeding_multiplier > 1.12
    assert eng.state.act_s > act_neutralized + 2.0

    # Mochizuki 1998 Fig. 1 (1.3:1 to 7.8:1) & Hanke 2021 Table 2 (4:1 = 150 mcg/mL excess):
    # ACT climbs steeply above 2.6:1 (>+150 s at 7.8:1), INTEM/HEPTEM CT & CFT prolong and
    # MCF drops while FIBTEM stays intact, and stoichiometric re-heparinization reverses all.
    cm = CoagulationModel()
    base_act = cm.compute_act(0.0, 0.0)
    base_rotem = cm.compute_rotem(drawn_at=0.0, ph=7.40)
    acts = {}
    for ratio_label, excess in (("1.3:1", 17.0), ("2.6:1", 67.0), ("5.2:1", 167.0), ("7.8:1", 267.0)):
        acts[ratio_label] = cm.compute_act(0.0, excess) - base_act
    assert acts["1.3:1"] < 5.0
    assert 10.0 <= acts["2.6:1"] <= 28.0
    assert 45.0 <= acts["5.2:1"] <= 95.0
    assert acts["7.8:1"] > 170.0

    cm._arterial_hep_u_ml = 5.0
    cm._arterial_prot_ug_ml = 200.0  # Hanke 2021 4:1 (150 mcg/mL excess)
    over = cm.compute_rotem(drawn_at=0.0, ph=7.40)
    assert over.intem.ct_s > base_rotem.intem.ct_s + 120.0
    assert over.heptem.ct_s == pytest.approx(over.intem.ct_s, abs=1e-6)
    assert over.intem.cft_s is not None and base_rotem.intem.cft_s is not None
    assert over.intem.cft_s > base_rotem.intem.cft_s * 1.45
    assert over.intem.mcf_mm < base_rotem.intem.mcf_mm - 3.0
    assert over.fibtem.mcf_mm == pytest.approx(base_rotem.fibtem.mcf_mm, abs=1e-6)

    cm._arterial_hep_u_ml = 20.0  # Hanke 2021 REHEP2 (1:1 stoichiometric neutralization)
    rehep = cm.compute_rotem(drawn_at=0.0, ph=7.40)
    assert rehep.intem.ct_s == pytest.approx(base_rotem.intem.ct_s, abs=1.0)
    assert rehep.intem.mcf_mm == pytest.approx(base_rotem.intem.mcf_mm, abs=0.5)


@pytest.mark.clinical
def test_dirkmann_2008_2013_hypothermia_acidemia_rotem_synergy_and_lysis():
    """Dirkmann 2008 (in vitro n=10, 30-39 C, pH 7.01-7.36) and Dirkmann 2013 (33 vs 37 C
    r-tPA lysis): normothermic acidemia alone causes minimal ROTEM CT shift and leaves FIBTEM
    intact, hypothermia x acidemia synergistically prolongs CFT and lowers platelet MCF without
    affecting FIBTEM, and hypothermia suppresses fibrinolysis until rewarming."""
    cm = CoagulationModel()
    norm = cm.compute_rotem(drawn_at=0.0, ph=7.36, assay_temp_c=36.0)
    acid_36 = cm.compute_rotem(drawn_at=0.0, ph=7.01, assay_temp_c=36.0)
    cold_30 = cm.compute_rotem(drawn_at=0.0, ph=7.36, assay_temp_c=30.0)
    both = cm.compute_rotem(drawn_at=0.0, ph=7.01, assay_temp_c=30.0)

    # Dirkmann 2008 Fig. 3: FIBTEM MCF is invariant across hypothermia and acidemia.
    for res in (acid_36, cold_30, both):
        assert res.fibtem.mcf_mm == pytest.approx(norm.fibtem.mcf_mm, abs=0.1)
    # Normothermic acidemia has minimal CT shift; hypothermia prolongs CT and CFT.
    assert acid_36.extem.ct_s < norm.extem.ct_s * 1.12
    assert cold_30.extem.ct_s > norm.extem.ct_s * 1.25
    assert norm.extem.cft_s is not None and acid_36.extem.cft_s is not None
    assert cold_30.extem.cft_s is not None and both.extem.cft_s is not None
    d_acid = acid_36.extem.cft_s - norm.extem.cft_s
    d_cold = cold_30.extem.cft_s - norm.extem.cft_s
    d_both = both.extem.cft_s - norm.extem.cft_s
    # Super-additive CFT synergy (Dirkmann 2008 Fig. 2C).
    assert d_both > (d_acid + d_cold) * 1.15
    assert both.extem.mcf_mm < norm.extem.mcf_mm - 6.0

    # Live in-vivo lethal-triad bleeding synergy exceeds additive cold + acid sums.
    cm.sync_hemostasis(temp_c=37.0, ph=7.40)
    m_base = cm.state.bleeding_multiplier
    cm.sync_hemostasis(temp_c=30.0, ph=7.40)
    m_cold = cm.state.bleeding_multiplier
    cm.sync_hemostasis(temp_c=37.0, ph=7.00)
    m_acid = cm.state.bleeding_multiplier
    cm.sync_hemostasis(temp_c=30.0, ph=7.00)
    m_both = cm.state.bleeding_multiplier
    assert m_base == pytest.approx(1.0)
    assert (m_both - m_base) > (m_cold - m_base) + (m_acid - m_base) + 0.15

    # Dirkmann 2013: 33 C strongly inhibits r-tPA fibrinolysis; rewarming unmasks it; TXA blocks.
    tpa_37 = cm.compute_rotem(drawn_at=0.0, ph=7.37, thrombolysis_level=0.5, assay_temp_c=37.0)
    tpa_33 = cm.compute_rotem(drawn_at=0.0, ph=7.37, thrombolysis_level=0.5, assay_temp_c=33.0)
    tpa_txa = cm.compute_rotem(
        drawn_at=0.0, ph=6.91, thrombolysis_level=0.5, txa_plasma_mg_l=20.0, assay_temp_c=37.0,
    )
    assert tpa_37.extem.ml_pct is not None and tpa_33.extem.ml_pct is not None
    assert tpa_txa.extem.ml_pct is not None
    assert tpa_33.extem.ml_pct < tpa_37.extem.ml_pct * 0.45
    assert tpa_txa.extem.ml_pct < 12.0


@pytest.mark.clinical
def test_horrow_1985_rate_dependent_type1_hypotension_vs_slow_infusion(engine_factory, advance_time):
    """Horrow 1985: slow protamine infusion preserves MAP,
    whereas a rapid IV bolus causes acute Type I vasodilation and hypotension.
    """
    slow = _steady_engine(engine_factory, dt=1.0)
    slow.give_drug_bolus("heparin", 15000.0)
    advance_time(slow, 120.0, dt=2.0, monitors=False)
    fast = copy.deepcopy(slow)
    map_base_slow = slow.state.map
    map_base_fast = fast.state.map

    # Slow infusion: 15 mg/min over 10 min (150 mg total)
    slow.set_drug_rate("protamine", 15.0)
    min_map_slow = map_base_slow
    for _ in range(300):
        advance_time(slow, 2.0, dt=2.0, monitors=False)
        min_map_slow = min(min_map_slow, slow.state.map)

    # Rapid IV bolus: 200 mg push
    fast.give_drug_bolus("protamine", 200.0)
    min_map_fast = map_base_fast
    min_svr_factor = 1.0
    for _ in range(120):
        advance_time(fast, 1.0, dt=1.0, monitors=False)
        min_map_fast = min(min_map_fast, fast.state.map)
        min_svr_factor = min(min_svr_factor, fast.coagulation.state.protamine_svr_factor)

    assert (map_base_slow - min_map_slow) < 6.0
    assert min_svr_factor < 0.72
    assert (map_base_fast - min_map_fast) > 12.0

    # Recovers toward baseline over 6 minutes
    advance_time(fast, 360.0, dt=2.0, monitors=False)
    assert fast.state.map > min_map_fast + 8.0


@pytest.mark.clinical
def test_lowenstein_1983_type3_catastrophic_pulmonary_vasoconstriction(engine_factory, advance_time):
    """Lowenstein 1983: Type III protamine reaction triggers severe PVR surge,
    acute RV failure (high RAP, low CO, low EtCO2), and hypotension.
    """
    eng = _steady_engine(engine_factory, dt=2.0)
    eng.give_drug_bolus("heparin", 15000.0)
    advance_time(eng, 60.0, dt=2.0, monitors=False)
    base_pvr = eng.hemo.state.pvr
    base_rap = eng.hemo.state.rap
    base_co = eng.state.co
    base_map = eng.state.map
    base_etco2 = eng.state.etco2

    # Arm reaction so it triggers automatically upon protamine delivery
    eng.arm_protamine_reaction(True)
    eng.set_drug_rate("protamine", 15.0)
    advance_time(eng, 120.0, dt=2.0, monitors=False)

    assert eng.state.protamine_reaction is True
    assert eng.hemo.state.pvr > base_pvr * 3.0
    assert eng.hemo.state.rap > base_rap + 2.0
    assert eng.state.co < base_co * 0.75
    assert eng.state.map < base_map - 10.0
    assert eng.state.etco2 < base_etco2 - 3.0

    # Stopping the reaction restores PVR and cardiac output
    eng.set_drug_rate("protamine", 0.0)
    eng.stop_protamine_reaction()
    advance_time(eng, 480.0, dt=2.0, monitors=False)
    assert eng.state.protamine_reaction is False
    assert eng.hemo.state.pvr < base_pvr * 1.4
    assert eng.state.co > base_co * 0.85


def test_anticoagulation_amplifies_active_hemorrhage(engine_factory, advance_time):
    """High ACT from therapeutic heparinization amplifies active surgical bleeding."""
    ctrl = _steady_engine(engine_factory, dt=0.5)
    hep = copy.deepcopy(ctrl)
    hep.give_drug_bolus("heparin", 300.0 * hep.patient.weight)
    advance_time(ctrl, 60.0, dt=0.5, monitors=False)
    advance_time(hep, 60.0, dt=0.5, monitors=False)

    ctrl.start_hemorrhage(400.0)
    hep.start_hemorrhage(400.0)
    advance_time(ctrl, 60.0, dt=0.5, monitors=False)
    advance_time(hep, 60.0, dt=0.5, monitors=False)
    assert hep.state.blood_out_ml > ctrl.state.blood_out_ml * 1.25


@pytest.mark.clinical
def test_hiippala_1995_dilutional_coagulopathy_milestones_and_lethal_triad(engine_factory, advance_time):
    """Hiippala 1995: during massive blood loss replaced with red cells and plasma-poor fluids,
    fibrinogen falls below 1.0 g/L first (~142% CBV), clotting factors / INR worsen next, and
    platelets deplete across ongoing resuscitation; hypothermia and hypocalcemia amplify bleeding.
    """
    eng = _steady_engine(engine_factory, dt=1.0)
    assert eng.state.fibrinogen_g_l == pytest.approx(3.2, abs=0.01)
    assert eng.state.platelets_10e9_l == pytest.approx(250.0, abs=1.0)
    assert eng.state.inr == pytest.approx(1.0, abs=0.01)
    assert eng.coagulation.state.bleeding_multiplier == 1.0

    # Mass-conserving staged hemorrhage + crystalloid/PRBC resuscitation drives
    # hypofibrinogenemia (< 1.0 g/L) first while platelets remain above 50 x 10^9/L.
    eng.fluid_infusion_rate_ml_min = 1200.0
    eng.blood_infusion_rate_ml_min = 1200.0
    for _ in range(10):
        eng.start_hemorrhage(600.0)
        advance_time(eng, 60.0, dt=5.0, monitors=False)
        eng.stop_hemorrhage()
        eng.give_blood(300.0)
        eng.give_fluid(600.0)
        advance_time(eng, 60.0, dt=5.0, monitors=False)
        if eng.coagulation.state.fibrinogen_g_l < 1.0:
            break
    assert eng.coagulation.state.fibrinogen_g_l < 1.0
    assert eng.coagulation.state.platelets_10e9_l > 50.0
    assert eng.coagulation.state.inr > 1.50

    # Further washout pushes platelets down near the 50 x 10^9/L threshold and worsens INR.
    for _ in range(12):
        eng.start_hemorrhage(600.0)
        advance_time(eng, 60.0, dt=5.0, monitors=False)
        eng.stop_hemorrhage()
        eng.give_blood(300.0)
        eng.give_fluid(600.0)
        advance_time(eng, 60.0, dt=5.0, monitors=False)
        if eng.coagulation.state.platelets_10e9_l <= 55.0:
            break
    assert eng.coagulation.state.fibrinogen_g_l < 0.65
    assert 30.0 <= eng.coagulation.state.platelets_10e9_l <= 58.0
    assert eng.coagulation.state.inr > 1.85

    # Lethal triad amplifies bleeding_multiplier cumulatively.
    eng.coagulation.sync_hemostasis(temp_c=37.0, ionized_calcium_mmol_l=1.20)
    mult_dil = eng.coagulation.state.bleeding_multiplier
    assert mult_dil > 1.55
    eng.coagulation.sync_hemostasis(temp_c=33.0, ionized_calcium_mmol_l=0.70)
    mult_triad = eng.coagulation.state.bleeding_multiplier
    assert mult_triad > mult_dil + 0.25


@pytest.mark.clinical
def test_hiippala_1995_quantitative_washout_benchmark():
    """Hiippala 1995 (PMID 7542432, N=60): under exact study baseline (fibrinogen 3.7 g/L,
    platelets 257 x 10^9/L, Hct 0.42) and isovolemic replacement (first 20% CBV colloid only,
    thereafter 1:1 plasma-poor RCC Hct 60% + colloid), critical thresholds fall within the
    published 95% CIs: fibrinogen <1.0 g/L at 142% (117-169%), factors <20% at 201-236%
    (160-277%), and platelets <50 x 10^9/L at 230% (169-294%)."""
    pt = Patient(age=40, weight=70, height=170, sex="male")
    hep, prot = HeparinPK(pt), ProtaminePK(pt)
    cm = CoagulationModel()
    cbv = 5000.0
    hct = 0.42
    cm.set_baseline_volumes(cbv * (1.0 - hct), cbv)
    cm.configure_baseline(fibrinogen_g_l=3.7, platelets_10e9_l=257.0)

    fib_cbv = fac_cbv = plt_cbv = None
    for step_idx in range(1, 61):
        d_loss = 0.05 * cbv
        cm.record_blood_loss(d_loss, cbv, hematocrit=hct)
        pct = step_idx * 5.0
        rbc_add = 0.0 if pct <= 20.0 + 1e-6 else 0.5 * d_loss * 0.60
        hct = (cbv * hct - d_loss * hct + rbc_add) / cbv
        cm.step(
            120.0, hep, prot,
            plasma_volume_ml=cbv * (1.0 - hct),
            blood_volume_ml=cbv,
            hematocrit=hct,
            baseline_hct=0.42,
        )
        if fib_cbv is None and cm.state.fibrinogen_g_l <= 1.0:
            fib_cbv = pct
        if fac_cbv is None and cm.state.factor_activity_pct <= 20.0:
            fac_cbv = pct
        if plt_cbv is None and cm.state.platelets_10e9_l <= 50.0:
            plt_cbv = pct

    assert fib_cbv is not None and 125.0 <= fib_cbv <= 160.0
    assert fac_cbv is not None and 180.0 <= fac_cbv <= 245.0
    assert plt_cbv is not None and 205.0 <= plt_cbv <= 265.0
    assert fib_cbv < fac_cbv < plt_cbv

    # FFP contains no platelets and must still allow splenic platelet mobilization equal to colloid.
    cm_col, cm_ffp = CoagulationModel(), CoagulationModel()
    for m in (cm_col, cm_ffp):
        m.set_baseline_volumes(2900.0, 5000.0)
        m.configure_baseline(fibrinogen_g_l=3.7, platelets_10e9_l=257.0)
    for _ in range(10):
        cm_col.record_blood_loss(250.0, 5000.0, hematocrit=0.42)
        cm_col.step(120.0, hep, prot, plasma_volume_ml=2900.0, blood_volume_ml=5000.0, hematocrit=0.42)
        cm_ffp.record_blood_loss(250.0, 5000.0, hematocrit=0.42)
        cm_ffp.record_transfusion("ffp", 250.0, 2755.0, retained_ml=250.0, blood_volume_ml=4750.0)
        cm_ffp.step(120.0, hep, prot, plasma_volume_ml=3005.0, blood_volume_ml=5000.0, hematocrit=0.40)
    assert cm_ffp.state.platelets_10e9_l == pytest.approx(cm_col.state.platelets_10e9_l, rel=0.02)

    # Post-bleed hemodilution (e.g. CPB prime) consumes bleed debt consistently across circulation levels.
    cm_c1, cm_c05 = CoagulationModel(), CoagulationModel()
    for m in (cm_c1, cm_c05):
        m.set_baseline_volumes(2900.0, 5000.0)
        m.record_blood_loss(1000.0, 5000.0, hematocrit=0.42)
    cm_c1.record_hemodilution(2320.0, 3820.0, 4000.0, 5500.0, circulation=1.0)
    cm_c05.record_hemodilution(2320.0, 3820.0, 4000.0, 5500.0, circulation=0.5)
    for _ in range(20):
        cm_c05.step(10.0, hep, prot, plasma_volume_ml=3820.0, blood_volume_ml=5500.0, hematocrit=0.31)
    assert cm_c1._unreplaced_bleed_plasma_ml == pytest.approx(0.0, abs=1e-6)
    assert cm_c1.state.fibrinogen_g_l == pytest.approx(cm_c05.state.fibrinogen_g_l, rel=0.03)


def test_targeted_blood_products_and_coag_panel_turnaround(engine_factory, advance_time):
    """Cryoprecipitate, FFP, and platelets selectively restore fibrinogen, INR, and platelets,
    and measure_coag_panel posts results after a 120 s turnaround."""
    live = _steady_engine(engine_factory, dt=1.0)
    live.blood_infusion_rate_ml_min = 300.0
    live.coagulation.state.fibrinogen_g_l = 0.85
    live.coagulation.state.factor_activity_pct = 35.0
    live.coagulation.state.platelets_10e9_l = 85.0
    live.coagulation.sync_hemostasis(temp_c=37.0, ph=7.4, ionized_calcium_mmol_l=1.2)
    advance_time(live, 1.0, dt=1.0, monitors=False)
    panel_pre = live.measure_coag_panel()
    assert panel_pre.ready_at == pytest.approx(panel_pre.drawn_at + 120.0)
    assert panel_pre.fibrinogen_g_l < 1.0
    assert panel_pre.inr > 1.55
    assert panel_pre.platelets_10e9_l < 100.0

    # Cryoprecipitate (2 pools = 200 mL) selectively raises fibrinogen rapidly without repairing INR.
    fib_before_cryo = live.state.fibrinogen_g_l
    plt_before_cryo = live.state.platelets_10e9_l
    inr_before_cryo = live.state.inr
    live.give_cryoprecipitate(200.0)
    advance_time(live, 60.0, dt=1.0, monitors=False)
    assert live.state.fibrinogen_g_l > fib_before_cryo + 0.90
    assert abs(live.state.platelets_10e9_l - plt_before_cryo) < 5.0
    assert live.state.inr >= inr_before_cryo - 0.02

    # FFP (1000 mL = 4 U) raises clotting factor activity and improves INR.
    inr_before_ffp = live.state.inr
    live.give_ffp(1000.0)
    advance_time(live, 240.0, dt=1.0, monitors=False)
    assert live.state.inr < inr_before_ffp - 0.15

    # Platelets (500 mL = 2 apheresis units) selectively raises platelet count.
    plt_before_plt = live.state.platelets_10e9_l
    live.give_platelets(500.0)
    advance_time(live, 120.0, dt=1.0, monitors=False)
    assert live.state.platelets_10e9_l > plt_before_plt + 40.0


def test_unwarmed_ffp_cools_core_more_than_warmed_ffp(engine_factory, advance_time):
    """Unwarmed refrigerated FFP (6 C) lowers core temperature more than warmed FFP."""
    cold_ffp = _steady_engine(engine_factory, dt=1.0)
    warm_ffp = copy.deepcopy(cold_ffp)
    cold_ffp.set_fluid_warmer(False)
    warm_ffp.set_fluid_warmer(True)
    cold_ffp.give_ffp(1000.0)
    warm_ffp.give_ffp(1000.0)
    advance_time(cold_ffp, 180.0, dt=1.0, monitors=False)
    advance_time(warm_ffp, 180.0, dt=1.0, monitors=False)
    assert cold_ffp.state.temp_c < warm_ffp.state.temp_c - 0.08


@pytest.mark.invariant
def test_coag_arrest_transfusion_telescoping():
    """Arrest-to-ROSC pending transfusions conserve fibrinogen and platelet mass across sequential units."""
    c_live = CoagulationModel()
    c_pend = CoagulationModel()
    c_live.state.fibrinogen_g_l = c_pend.state.fibrinogen_g_l = 1.0
    c_live.state.platelets_10e9_l = c_pend.state.platelets_10e9_l = 50.0
    c_live.record_transfusion("ffp", 250.0, 3000.0, retained_ml=250.0, blood_volume_ml=5000.0, circulation=1.0)
    c_live.record_transfusion("platelets", 250.0, 3250.0, retained_ml=250.0, blood_volume_ml=5250.0, circulation=1.0)
    c_pend.record_transfusion("ffp", 250.0, 3000.0, retained_ml=250.0, blood_volume_ml=5000.0, circulation=0.0)
    c_pend.record_transfusion("platelets", 250.0, 3250.0, retained_ml=250.0, blood_volume_ml=5250.0, circulation=0.0)
    hep, prot = HeparinPK(Patient()), ProtaminePK(Patient())
    for _ in range(120):
        c_pend.step(1.0, hep, prot, circulation=1.0, plasma_volume_ml=3500.0, blood_volume_ml=5500.0)
    assert c_pend.state.fibrinogen_g_l == pytest.approx(c_live.state.fibrinogen_g_l, rel=0.03)
    assert c_pend.state.platelets_10e9_l == pytest.approx(c_live.state.platelets_10e9_l, rel=0.03)


@pytest.mark.invariant
def test_excess_protamine_bolus_neutralizes_heparin_without_t0_act_spike(engine_factory, advance_time):
    """Excess protamine bolus neutralizes heparin stoichiometrically in the ACT cuvette at t=0."""
    eng = _steady_engine(engine_factory, dt=1.0)
    eng.give_drug_bolus("heparin", 20000.0)
    advance_time(eng, 15.0, dt=1.0, monitors=False)
    act_before = eng.state.act_s
    assert act_before > 350.0
    eng.give_drug_bolus("protamine", 300.0)
    assert eng.state.act_s < act_before - 150.0


@pytest.mark.invariant
def test_protamine_rosc_flush_and_heparin_protamine_step_size_invariance(engine_factory, advance_time):
    """Arrest-queued protamine ROSC flush and coupled heparin+protamine ACT dynamics are dt-invariant."""
    exposures = []
    for dt in (0.1, 1.0):
        p = Patient()
        coag = CoagulationModel()
        hep, prot = HeparinPK(p), ProtaminePK(p)
        coag.record_protamine_bolus(50.0, prot.v1, circulation=0.0)
        for _ in range(round(20.0 / dt)):
            coag.step(dt, hep, prot, circulation=0.5)
        exposures.append(coag._vaso_exposure_ug_ml)
    assert exposures[0] == pytest.approx(exposures[1], rel=0.03)

    acts = {}
    for dt in (0.5, 2.0):
        coag_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=1), start=True)
        coag_eng.give_drug_bolus("heparin", 25000.0)
        advance_time(coag_eng, 180.0, dt=dt, monitors=False)
        coag_eng.give_drug_bolus("protamine", 200.0)
        advance_time(coag_eng, 300.0, dt=dt, monitors=False)
        acts[dt] = coag_eng.state.act_s
    assert abs(acts[0.5] - acts[2.0]) < 15.0


@pytest.mark.clinical
def test_rotem_hemostasis_heparin_dilutional_and_thrombolysis_panels(engine_factory, advance_time):
    """Schöchl 2010, Weber 2012, and Whiting and DiNardo 2014:
    ROTEM EXTEM/INTEM/HEPTEM/FIBTEM/APTEM reflect baseline reference ranges, CPB heparin flatlining
    INTEM vs preserved HEPTEM, dilutional hypofibrinogenemia/thrombocytopenia recovery, PE
    thrombolysis corrected by APTEM, and real-time progressive streaming."""
    from anasim.physiology.coagulation import (
        MAX_ROTEM_CT_S,
        ROTEM_PREP_TIME_S,
        ROTEM_RUN_DURATION_S,
    )

    eng = _steady_engine(engine_factory, dt=1.0)
    r0 = eng.measure_rotem()
    # Schöchl 2010 adult reference ranges
    assert 35.0 <= r0.extem.ct_s <= 80.0
    assert 43.0 <= r0.extem.a10_mm <= 65.0
    assert 53.0 <= r0.extem.mcf_mm <= 72.0
    assert 100.0 <= r0.intem.ct_s <= 240.0
    assert 7.0 <= r0.fibtem.a10_mm <= 23.0
    assert 9.0 <= r0.fibtem.mcf_mm <= 25.0
    assert r0.heptem_intem_ct_ratio == pytest.approx(1.0, abs=0.05)

    # CPB-level heparin flatlines INTEM while HEPTEM and EXTEM still clot (Whiting and DiNardo 2014).
    eng.give_drug_bolus("heparin", 21000.0)
    advance_time(eng, 120.0, dt=1.0, monitors=False)
    r_hep = eng.measure_rotem()
    assert r_hep.intem.ct_s == pytest.approx(MAX_ROTEM_CT_S)
    assert r_hep.intem.mcf_mm == 0.0
    assert r_hep.heptem.ct_s <= 240.0 and r_hep.heptem.mcf_mm >= 50.0
    assert r_hep.heptem_intem_ct_ratio is not None and r_hep.heptem_intem_ct_ratio < 0.3
    assert r_hep.extem.ct_s <= 120.0

    # Protamine reversal restores INTEM CT and HEPTEM/INTEM ratio near 1.0.
    eng.give_drug_bolus("protamine", 210.0)
    advance_time(eng, 180.0, dt=1.0, monitors=False)
    r_rev = eng.measure_rotem()
    assert r_rev.intem.ct_s < 280.0
    assert r_rev.heptem_intem_ct_ratio is not None and r_rev.heptem_intem_ct_ratio > 0.75

    # Dilutional hypofibrinogenemia triggers Weber 2012 FIBTEM A10 <= 10 mm and improves with cryoprecipitate.
    eng.coagulation.state.fibrinogen_g_l = 0.9
    eng.coagulation.state.platelets_10e9_l = 90.0
    eng.coagulation.state.factor_activity_pct = 55.0
    r_dil = eng.measure_rotem()
    assert r_dil.fibtem.a10_mm <= 7.0
    assert r_dil.extem.a10_mm <= 40.0
    assert r_dil.extem.ct_s > 75.0
    eng.give_cryoprecipitate(200.0)
    eng.give_platelets(250.0)
    advance_time(eng, 60.0, dt=1.0, monitors=False)
    r_tx = eng.measure_rotem()
    assert r_tx.fibtem.a10_mm > r_dil.fibtem.a10_mm + 2.0
    assert r_tx.extem.a10_mm > r_dil.extem.a10_mm + 4.0

    # Systemic thrombolysis produces EXTEM hyperfibrinolysis (ML > 15%) reversed in APTEM.
    eng.start_pulmonary_embolism()
    eng.give_thrombolysis()
    advance_time(eng, 180.0, dt=1.0, monitors=False)
    r_lys = eng.measure_rotem()
    assert r_lys.extem.ml_pct is not None and r_lys.extem.ml_pct > 40.0
    assert r_lys.aptem.ml_pct is not None and r_lys.aptem.ml_pct < 10.0

    # Progressive streaming reveals CT -> CFT/alpha -> A5 -> A10 -> live MCF/ML in chronological order.
    t0 = r_lys.drawn_at
    assert r_lys.started_at == pytest.approx(t0 + ROTEM_PREP_TIME_S)
    assert r_lys.complete_at == pytest.approx(t0 + ROTEM_PREP_TIME_S + ROTEM_RUN_DURATION_S)
    assert r_lys.progress_at(t0 + 30.0)["status"] == "preparing"
    p_ct = r_lys.progress_at(r_lys.started_at + r_lys.extem.ct_s + 5.0)
    assert p_ct["status"] == "running"
    assert p_ct["extem"]["ct_s"] is not None and p_ct["extem"]["a5_mm"] is None and p_ct["intem"]["ct_s"] is None
    p_a5 = r_lys.progress_at(r_lys.started_at + r_lys.extem.ct_s + 320.0)
    assert p_a5["extem"]["a5_mm"] is not None and p_a5["extem"]["a10_mm"] is None
    p_a10 = r_lys.progress_at(r_lys.started_at + r_lys.extem.ct_s + 620.0)
    assert p_a10["extem"]["a10_mm"] is not None
    p_done = r_lys.progress_at(r_lys.complete_at + 10.0)
    assert p_done["status"] == "complete" and p_done["extem"]["ml_pct"] > 40.0


@pytest.mark.invariant
def test_rotem_mcf20_cft_a10_and_heparin_mcf_continuity():
    """ROTEM kinetics stay continuous across MCF=20 mm, CFT/A10 threshold, and INTEM heparin attenuation."""
    cm = CoagulationModel()
    prev_alpha = -1.0
    saw_cft = False
    for fib in (0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 3.2):
        cm.state.fibrinogen_g_l = fib
        cm.state.platelets_10e9_l = 45.0
        cm.state.factor_activity_pct = 70.0
        r = cm.compute_rotem(drawn_at=0.0)
        if r.extem.alpha_deg is not None:
            assert r.extem.alpha_deg >= prev_alpha - 1e-6
            prev_alpha = r.extem.alpha_deg
        if r.extem.cft_s is not None:
            saw_cft = True
            assert (r.extem.cft_s < 600.0) == (r.extem.a10_mm > 20.0)
    assert prev_alpha > 40.0 and saw_cft
    cm.reset()
    prev_mcf = 100.0
    for hep in (0.0, 0.5, 1.0, 1.5, 2.0, 2.3, 2.5, 3.0):
        cm._arterial_hep_u_ml = hep
        r = cm.compute_rotem(drawn_at=0.0)
        assert r.intem.mcf_mm <= prev_mcf + 1e-6
        prev_mcf = r.intem.mcf_mm
    assert prev_mcf == 0.0


@pytest.mark.invariant
def test_rotem_non_lytic_streaming_and_completion_continuity():
    """Non-lytic coagulopathic/heparinized clots stay monotone without false hyperfibrinolysis,
    and ROTEM progress_at / amplitude_at stay continuous across completion and ct_s = 900 s."""
    from anasim.physiology.coagulation import ROTEM_RUN_DURATION_S, ROTEMChannelResult

    cm = CoagulationModel()
    for fib, plt, fac, hep in ((0.8, 70.0, 45.0, 0.0), (1.5, 110.0, 60.0, 1.4)):
        cm.reset()
        cm.state.fibrinogen_g_l = fib
        cm.state.platelets_10e9_l = plt
        cm.state.factor_activity_pct = fac
        cm._arterial_hep_u_ml = hep
        r = cm.compute_rotem(drawn_at=0.0)
        for ch_name in ("extem", "intem", "fibtem", "heptem", "aptem"):
            ch = getattr(r, ch_name)
            assert ch.li30_pct >= 98.0
            prev_mcf = 0.0
            for t in (r.started_at + 180.0, r.started_at + 600.0, r.started_at + 1500.0, r.complete_at):
                snap = r.progress_at(t)[ch_name]
                assert isinstance(snap, dict)
                if snap["mcf_mm"] is not None:
                    assert snap["mcf_mm"] >= prev_mcf - 1e-6
                    prev_mcf = snap["mcf_mm"]
                if snap["ml_pct"] is not None:
                    assert snap["ml_pct"] <= 3.0

    ch = ROTEMChannelResult(
        ct_s=55.0, cft_s=76.0, alpha_deg=79.0, a5_mm=48.0, a10_mm=60.0,
        mcf_mm=64.0, li30_pct=36.0, ml_pct=75.0, tau_s=225.0,
    )
    p_pre = ch.progress_at(ROTEM_RUN_DURATION_S - 1.0)
    p_at = ch.progress_at(ROTEM_RUN_DURATION_S)
    p_post = ch.progress_at(ROTEM_RUN_DURATION_S + 10.0)
    assert p_pre["ml_pct"] is not None and p_at["ml_pct"] is not None and p_post["ml_pct"] is not None
    assert abs(float(p_at["ml_pct"]) - float(p_pre["ml_pct"])) < 0.2
    assert float(p_at["ml_pct"]) == pytest.approx(75.0, abs=0.05)
    assert float(p_post["ml_pct"]) == pytest.approx(75.0, abs=0.05)

    ch_lo = ROTEMChannelResult(
        ct_s=899.0, cft_s=200.0, alpha_deg=55.0, a5_mm=20.0, a10_mm=30.0,
        mcf_mm=50.0, li30_pct=90.0, ml_pct=35.0, tau_s=225.0,
    )
    ch_hi = ROTEMChannelResult(
        ct_s=901.0, cft_s=200.0, alpha_deg=55.0, a5_mm=20.0, a10_mm=30.0,
        mcf_mm=50.0, li30_pct=90.0, ml_pct=35.0, tau_s=225.0,
    )
    assert abs(ch_lo.amplitude_at(899.0 + 1799.0) - ch_hi.amplitude_at(901.0 + 1799.0)) < 0.5
    ch_slow = ROTEMChannelResult(
        ct_s=403.5, cft_s=500.0, alpha_deg=35.0, a5_mm=15.0, a10_mm=24.0,
        mcf_mm=35.0, li30_pct=98.0, ml_pct=3.0, tau_s=463.8,
    )
    prev_ml = 0.0
    for t_s in range(1200, int(ROTEM_RUN_DURATION_S) + 1, 60):
        ml_v = ch_slow.progress_at(float(t_s))["ml_pct"]
        if ml_v is not None:
            assert prev_ml - 1e-9 <= float(ml_v) <= 3.0 + 1e-6
            prev_ml = float(ml_v)
    assert prev_ml == pytest.approx(3.0, abs=1e-4)

    # Post-peak ROTEM curve amplitude agrees directly with reported numeric ML across lysis severities.
    for ml_target, li30 in ((18.0, 88.0), (55.0, 52.0), (75.0, 36.0)):
        ch_lyse = ROTEMChannelResult(
            ct_s=60.0, cft_s=80.0, alpha_deg=76.0, a5_mm=45.0, a10_mm=58.0,
            mcf_mm=62.0, li30_pct=li30, ml_pct=ml_target, tau_s=225.0,
        )
        t_end = ROTEM_RUN_DURATION_S
        prog = ch_lyse.progress_at(t_end)
        amp_end = ch_lyse.amplitude_at(t_end)
        mcf_live = prog["mcf_mm"]
        ml_live = prog["ml_pct"]
        assert isinstance(mcf_live, (int, float)) and not isinstance(mcf_live, bool)
        assert isinstance(ml_live, (int, float)) and not isinstance(ml_live, bool)
        expected_ml = 100.0 * (1.0 - amp_end / mcf_live)
        assert ml_live == pytest.approx(expected_ml, abs=0.1)
        assert ml_live == pytest.approx(ml_target, abs=0.1)


@pytest.mark.invariant
def test_rotem_prolonged_ct_channel_amplitude_stays_monotone_and_bounded():
    """Severely prolonged ROTEM CT (>2000 s) keeps A5 <= A10 <= MCF without Hermite overshoot."""
    from anasim.physiology.coagulation import ROTEMChannelResult

    ch = ROTEMChannelResult(
        ct_s=2400.0, cft_s=180.0, alpha_deg=55.0,
        a5_mm=41.0, a10_mm=51.5, mcf_mm=55.0, li30_pct=96.0, ml_pct=5.0, tau_s=230.0,
    )
    a5 = ch.amplitude_at(ch.ct_s + 300.0)
    a10 = ch.amplitude_at(ch.ct_s + 600.0)
    assert 0.0 < a5 <= a10 <= ch.mcf_mm + 1e-6
    samples = [ch.amplitude_at(ch.ct_s + t) for t in range(0, 781, 30)]
    assert all(0.0 <= s <= ch.mcf_mm + 1e-6 for s in samples)


@pytest.mark.clinical
def test_crystalloid_hemodilution_and_unheparinized_coagulopathy_prolong_act(engine_factory, advance_time):
    """Crystalloid loading hemodilutes factors/platelets (Mittermayr 2007; Ruttmann 2002), and
    severe unheparinized factor/fibrinogen depletion prolongs celite ACT (in vitro Huyzen 1996;
    on-CPB heparinase ACT Baugh 1992)."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=11, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    fib0 = eng.state.fibrinogen_g_l
    plt0 = eng.state.platelets_10e9_l
    act0 = eng.state.act_s
    eng.give_fluid(1500.0)
    advance_time(eng, 180.0, dt=1.0, monitors=False)
    assert eng.state.fibrinogen_g_l < fib0 * 0.94
    assert eng.state.platelets_10e9_l < plt0 * 0.94
    assert eng.state.act_s > act0 + 1.0

    pt = Patient()
    cm = CoagulationModel()
    cm.state.factor_activity_pct = 35.0
    cm.state.fibrinogen_g_l = 0.7
    cm.state.platelets_10e9_l = 60.0
    cm.sync_state(
        HeparinPK(pt),
        ProtaminePK(pt),
        temp_c=37.0,
        ph=7.40,
        hematocrit=0.28,
        baseline_hct=0.41,
        circulation=1.0,
        ionized_calcium_mmol_l=1.18,
        plasma_volume_ml=3000.0,
        blood_volume_ml=5000.0,
    )
    assert cm.state.act_s > 150.0


@pytest.mark.invariant
def test_stop_events_clears_protamine_reaction_and_bolus_accumulators(engine_factory, advance_time):
    """stop_events clears active protamine reactions, vascular factors, and bolus-rate accumulators."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=11, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    eng.give_drug_bolus("heparin", 15000.0)
    advance_time(eng, 10.0, dt=1.0, monitors=False)
    eng.give_drug_bolus("protamine", 150.0)
    advance_time(eng, 10.0, dt=1.0, monitors=False)
    eng.start_protamine_reaction()
    eng.stop_events()
    assert eng.coagulation.state.protamine_svr_factor == 1.0
    assert eng.coagulation.state.protamine_pvr_factor == 1.0
    assert eng.coagulation._pending_bolus_vaso_ug_ml == 0.0
    assert not eng.coagulation.reaction_active


@pytest.mark.invariant
def test_coagulation_mass_conservation_across_hemodilution_transfusion_and_bleed():
    """CoagulationModel conserves fibrinogen mass across hypervolemic hemodilution,
    cryoprecipitate/FFP transfusion, and hemorrhage at varying hematocrit."""
    pt = Patient()
    hep, prot = HeparinPK(pt), ProtaminePK(pt)
    cm = CoagulationModel()
    cm.sync_state(
        hep, prot, temp_c=37.0, ph=7.40,
        hematocrit=0.41, baseline_hct=0.41, circulation=1.0,
        ionized_calcium_mmol_l=1.18, plasma_volume_ml=3000.0, blood_volume_ml=5000.0,
    )
    cm.step(
        1.0, hep, prot, temp_c=37.0, ph=7.40,
        hematocrit=0.35, baseline_hct=0.41, circulation=1.0,
        ionized_calcium_mmol_l=1.18, plasma_volume_ml=4000.0, blood_volume_ml=6000.0,
    )
    mass_before = cm.state.fibrinogen_g_l * 4.0
    cm.record_hemodilution(4000.0, 5000.0, 6000.0, 7000.0)
    cm.step(
        1.0, hep, prot, temp_c=37.0, ph=7.40,
        hematocrit=0.30, baseline_hct=0.41, circulation=1.0,
        ionized_calcium_mmol_l=1.18, plasma_volume_ml=5000.0, blood_volume_ml=7000.0,
    )
    assert cm.state.fibrinogen_g_l * 5.0 == pytest.approx(mass_before, rel=1e-4)

    # Transfusion preserves unapplied crystalloid lag and consumes pending bleed without double-drop.
    cm.reset()
    cm.set_baseline_volumes(3000.0, 5000.0)
    fib_init = cm.state.fibrinogen_g_l
    cm.record_transfusion("cryoprecipitate", 100.0, 4500.0, retained_ml=100.0, blood_volume_ml=6500.0)
    for _ in range(120):
        cm.step(
            1.0, hep, prot, temp_c=37.0, ph=7.40,
            hematocrit=0.30, baseline_hct=0.41, circulation=1.0,
            ionized_calcium_mmol_l=1.18, plasma_volume_ml=4600.0, blood_volume_ml=6600.0,
        )
    expected_fib = (fib_init * 3000.0 + 18.0 * 100.0) / 4600.0
    assert cm.state.fibrinogen_g_l == pytest.approx(expected_fib, rel=1e-3)
    cm.record_blood_loss(1000.0, 6600.0, hematocrit=0.30)
    cm.record_transfusion("ffp", 250.0, 3900.0, retained_ml=250.0, blood_volume_ml=5600.0)
    fib_post_tx = cm.state.fibrinogen_g_l
    cm.step(
        1.0, hep, prot, temp_c=37.0, ph=7.40,
        hematocrit=0.30, baseline_hct=0.41, circulation=1.0,
        ionized_calcium_mmol_l=1.18, plasma_volume_ml=4150.0, blood_volume_ml=5850.0,
    )
    assert cm.state.fibrinogen_g_l == pytest.approx(fib_post_tx, rel=1e-4)

    for hct in (0.20, 0.50):
        c_mod = CoagulationModel()
        pv0 = 5000.0 * (1.0 - hct)
        c_mod.set_baseline_volumes(pv0, 5000.0)
        c_mod.record_blood_loss(1000.0, 5000.0, hematocrit=hct)
        fib_post = c_mod.state.fibrinogen_g_l
        c_mod.step(
            1.0, hep, prot, temp_c=37.0, ph=7.40,
            hematocrit=hct, baseline_hct=0.41, circulation=1.0,
            ionized_calcium_mmol_l=1.18,
            plasma_volume_ml=pv0 - 1000.0 * (1.0 - hct),
            blood_volume_ml=4000.0,
        )
        assert c_mod.state.fibrinogen_g_l == pytest.approx(fib_post, rel=1e-3)

    # Platelet transfusion mixes by mass rather than unbounded raw addition at high baseline count.
    coag_plt = CoagulationModel()
    coag_plt.record_transfusion("platelets", 250.0, 3000.0, retained_ml=250.0, circulation=1.0)
    assert 260.0 < coag_plt.state.platelets_10e9_l < 305.0

    # Hemodilution conserves both fibrinogen and platelet mass, and capillary leak scales proportionally.
    cm_hd = CoagulationModel()
    cm_hd.set_baseline_volumes(3000.0, 5000.0)
    fib0, plt0 = cm_hd.state.fibrinogen_g_l, cm_hd.state.platelets_10e9_l
    cm_hd.record_hemodilution(3000.0, 4400.0, 5000.0, 6400.0)
    assert cm_hd.state.fibrinogen_g_l * 4.4 == pytest.approx(fib0 * 3.0, rel=1e-4)
    assert cm_hd.state.platelets_10e9_l * 6.4 == pytest.approx(plt0 * 5.0, rel=1e-4)
    cm_hd.step(
        1.0, hep, prot, temp_c=37.0, ph=7.40,
        hematocrit=0.31, baseline_hct=0.41, circulation=1.0,
        ionized_calcium_mmol_l=1.18, plasma_volume_ml=4400.0, blood_volume_ml=6400.0,
    )
    assert cm_hd.state.fibrinogen_g_l * 4.4 == pytest.approx(fib0 * 3.0, rel=1e-3)

    cm_leak = CoagulationModel()
    cm_leak.set_baseline_volumes(3000.0, 5000.0)
    fib0_leak = cm_leak.state.fibrinogen_g_l
    fac0_leak = cm_leak.state.factor_activity_pct
    cm_leak.step(
        1.0, hep, prot, temp_c=37.0, ph=7.40,
        hematocrit=0.44, baseline_hct=0.41, circulation=1.0,
        ionized_calcium_mmol_l=1.18, plasma_volume_ml=2700.0, blood_volume_ml=4700.0,
        capillary_leak_ml=300.0,
    )
    # Rippe and Haraldsson 1994: 340 kDa fibrinogen is partially reflected (~0.55 sieving),
    # mildly concentrating intravascular fibrinogen during capillary leak, and lymphatic refill
    # conserves the leaked pool exactly.
    assert fib0_leak * 1.02 < cm_leak.state.fibrinogen_g_l < fib0_leak * 1.08
    cm_leak.step(
        1.0, hep, prot, temp_c=37.0, ph=7.40,
        hematocrit=0.41, baseline_hct=0.41, circulation=1.0,
        ionized_calcium_mmol_l=1.18, plasma_volume_ml=3000.0, blood_volume_ml=5000.0,
        capillary_leak_ml=0.0,
    )
    assert cm_leak.state.fibrinogen_g_l == pytest.approx(fib0_leak, rel=1e-4)
    assert cm_leak.state.factor_activity_pct == pytest.approx(fac0_leak, rel=1e-4)


@pytest.mark.invariant
def test_coagulation_zero_dt_is_idempotent_and_zero_flow_isolates_heparin():
    """Zero-dt coagulation steps leave ACT unchanged, and zero-flow arrest isolates arterial heparin."""
    pt = Patient()
    hep, prot = HeparinPK(pt), ProtaminePK(pt)
    cm = CoagulationModel()
    cm.set_baseline_volumes(3000.0, 5000.0)
    cm.sync_circulation(0.0, heparin_pk=hep, protamine_pk=prot)
    act_before = cm.state.act_s
    cm.step(
        0.0, hep, prot, temp_c=37.0, ph=7.40,
        hematocrit=0.41, baseline_hct=0.41, circulation=1.0,
        ionized_calcium_mmol_l=1.18, plasma_volume_ml=3000.0, blood_volume_ml=5000.0,
    )
    assert cm.state.act_s == pytest.approx(act_before)
    hep.state.c1 = 4000.0
    cm.step(
        5.0, hep, prot, temp_c=37.0, ph=7.40,
        hematocrit=0.41, baseline_hct=0.41, circulation=0.0,
        ionized_calcium_mmol_l=1.18, plasma_volume_ml=3000.0, blood_volume_ml=5000.0,
    )
    assert cm.state.heparin_u_ml == 0.0
    assert cm.state.act_s == pytest.approx(act_before)


@pytest.mark.clinical
def test_rotem_intem_heptem_heparin_vs_protamine_excess_mittermayr_2005_gertler_2011():
    """Mittermayr 2005 and Gertler 2011 (in vitro) and Mittermayr 2009 (CABG): UFH selectively
    prolongs INTEM CT and depresses INTEM MCF while HEPTEM stays unchanged; protamine excess
    prolongs CT and reduces MCF equally on both INTEM and HEPTEM (ratio ~1.0)."""
    cm_base = CoagulationModel()
    base = cm_base.compute_rotem(drawn_at=0.0, ph=7.40)

    cm_ufh = CoagulationModel()
    cm_ufh._arterial_hep_u_ml = 1.0
    ufh = cm_ufh.compute_rotem(drawn_at=0.0, ph=7.40)
    assert ufh.intem.ct_s > ufh.heptem.ct_s + 200.0
    assert ufh.intem.mcf_mm < ufh.heptem.mcf_mm - 5.0
    assert ufh.heptem.ct_s == pytest.approx(base.heptem.ct_s, abs=1.0)
    assert ufh.heptem.mcf_mm == pytest.approx(base.heptem.mcf_mm, abs=1.0)

    cm_prot = CoagulationModel()
    cm_prot._arterial_hep_u_ml = 0.0
    cm_prot._arterial_prot_ug_ml = 35.0
    prot = cm_prot.compute_rotem(drawn_at=0.0, ph=7.40)
    assert prot.intem.ct_s > base.intem.ct_s + 30.0
    assert prot.intem.ct_s == pytest.approx(prot.heptem.ct_s, abs=1e-6)
    assert prot.intem.mcf_mm == pytest.approx(prot.heptem.mcf_mm, abs=1e-6)
    assert prot.heptem_intem_ct_ratio == pytest.approx(1.0, abs=1e-6)

    # Severe coagulopathy without heparin keeps INTEM identical to HEPTEM (no false heparin signature).
    cm_coag = CoagulationModel()
    cm_coag.state.factor_activity_pct = 15.0
    coag = cm_coag.compute_rotem(drawn_at=0.0, ph=7.05)
    assert coag.intem.ct_s > 450.0
    assert coag.intem.ct_s == pytest.approx(coag.heptem.ct_s, abs=1e-6)
    assert coag.intem.mcf_mm == pytest.approx(coag.heptem.mcf_mm, abs=1e-6)


@pytest.mark.clinical
def test_cohen_1977_hypothermic_heparin_clearance():
    """Cohen 1977 (n=11 CPB): 25 °C heparin decay 0.21 +/- 0.12 U/mL/hr (SD) vs 0.37-2.01 at 37 °C."""
    p = Patient(age=55, weight=75, height=175, sex="male")
    decays = {}
    for temp_c in (37.0, 25.0):
        hep = HeparinPK(p)
        hep.state.c1 = hep.state.c2 = 3500.0  # Equilibrated 3.5 U/mL on CPB
        hep.update_hemodynamics(1.0, 1.0, 1.0, temp_c=temp_c)
        for _ in range(3600):
            hep.update_nonlinear_clearance()
            hep.step(1.0, 0.0)
        decays[temp_c] = (3500.0 - hep.state.c1) / 1000.0
    assert 0.37 <= decays[37.0] <= 1.20
    assert 0.09 <= decays[25.0] <= 0.36
    assert decays[25.0] < decays[37.0] * 0.72


@pytest.mark.clinical
def test_martini_2005_meng_2003_acidemia_and_hypothermia_bleeding_multiplier():
    """Martini 2005 (porcine pH 7.1 +41% BT, 32 C +57% BT, 37 C lab PT unchanged) and Meng 2003
    (in vitro pH 7.0 -55/-70% enzyme activity, Q10 ~2): acidemia and hypothermia amplify bleeding
    multiplier without altering 37 C INR."""
    coag = CoagulationModel()
    coag.sync_hemostasis(temp_c=37.0, ph=7.40, ionized_calcium_mmol_l=1.20)
    inr_base = coag.state.inr
    mult_base = coag.state.bleeding_multiplier
    coag.sync_hemostasis(temp_c=37.0, ph=7.55, ionized_calcium_mmol_l=1.20)
    assert coag.state.bleeding_multiplier == pytest.approx(mult_base, abs=1e-9)
    coag.sync_hemostasis(temp_c=37.0, ph=7.10, ionized_calcium_mmol_l=1.20)
    mult_acid = coag.state.bleeding_multiplier
    assert coag.state.inr == pytest.approx(inr_base, abs=1e-9)
    assert mult_acid >= mult_base + 0.22
    coag.sync_hemostasis(temp_c=33.0, ph=7.40, ionized_calcium_mmol_l=1.20)
    mult_33 = coag.state.bleeding_multiplier
    coag.sync_hemostasis(temp_c=26.0, ph=7.40, ionized_calcium_mmol_l=1.20)
    mult_26 = coag.state.bleeding_multiplier
    assert mult_26 > mult_33 > mult_base
    coag.sync_hemostasis(temp_c=32.0, ph=7.10, ionized_calcium_mmol_l=0.75)
    assert coag.state.bleeding_multiplier > mult_acid + 0.25
    assert coag.state.inr == pytest.approx(inr_base, abs=1e-9)


@pytest.mark.clinical
def test_ternstrom_2010_harker_1980_cpb_hemodilution_consumption_and_platelet_dysfunction(engine_factory, advance_time):
    """Ternström 2010 (n=57 membrane CPB hemodilution -32% fibrinogen and -9 to -14% Hct-adjusted
    consumption) and Harker 1980 (n=31 CPB reversible platelet dysfunction corrected by fresh
    platelet transfusion)."""
    cpb = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=41),
        start=True, age=62.0, weight=75.0, height=175.0, sex="male",
    )
    fib0 = cpb.state.fibrinogen_g_l
    plt0 = cpb.state.platelets_10e9_l
    cpb.give_drug_bolus("heparin", 22500.0)
    advance_time(cpb, 10.0, dt=10.0, monitors=False)
    cpb.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=1400.0, water_target_c=34.0)
    cpb.set_vent_power(False)
    assert 0.62 * fib0 <= cpb.state.fibrinogen_g_l <= 0.78 * fib0
    assert 0.72 * plt0 <= cpb.state.platelets_10e9_l <= 0.86 * plt0
    fib_prime = cpb.state.fibrinogen_g_l
    plt_prime = cpb.state.platelets_10e9_l
    pv_prime = cpb.hemo.fluids.plasma_l
    bv_prime = cpb.hemo.blood_volume / 1000.0

    # Verify 5-min live on-CPB engine wiring, then advance remaining 55 min of CPB consumption directly.
    advance_time(cpb, 300.0, dt=10.0, monitors=False)
    for _ in range(110):
        cpb.coagulation.step(
            30.0, cpb.pk["heparin"], cpb.pk["protamine"],
            temp_c=cpb.state.temp_c, ph=cpb.state.ph, hematocrit=cpb.state.hct,
            ionized_calcium_mmol_l=cpb.state.ionized_calcium,
            plasma_volume_ml=cpb.hemo.fluids.active_plasma_l * 1000.0,
            blood_volume_ml=cpb.hemo.blood_volume,
            cpb_active=True, cpb_flow_fraction=1.0,
        )
    advance_time(cpb, 10.0, dt=10.0, monitors=False)
    assert cpb.state.fibrinogen_g_l * cpb.hemo.fluids.plasma_l < fib_prime * pv_prime * 0.96
    assert cpb.state.platelets_10e9_l * (cpb.hemo.blood_volume / 1000.0) < plt_prime * bv_prime * 0.97
    dys_cpb = cpb.coagulation.state.cpb_platelet_dysfunction
    assert 0.35 <= dys_cpb <= 0.65

    fib_pre_sep = cpb.state.fibrinogen_g_l
    plt_pre_sep = cpb.state.platelets_10e9_l
    cpb.set_vent_power(True)
    cpb.stop_extracorporeal(reinfuse=True)
    cpb_plt = copy.deepcopy(cpb)
    advance_time(cpb, 60.0, dt=2.0, monitors=False)
    assert cpb.state.fibrinogen_g_l == pytest.approx(fib_pre_sep, rel=0.02)
    assert cpb.state.platelets_10e9_l == pytest.approx(plt_pre_sep, rel=0.02)
    cpb_plt.blood_infusion_rate_ml_min = 300.0
    cpb_plt.give_platelets(500.0)
    advance_time(cpb_plt, 120.0, dt=2.0, monitors=False)
    assert cpb_plt.coagulation.state.cpb_platelet_dysfunction < dys_cpb * 0.78

    # 60 min post-CPB natural platelet recovery directly on CoagulationModel after verifying separation.
    for _ in range(118):
        cpb.coagulation.step(
            30.0, cpb.pk["heparin"], cpb.pk["protamine"],
            temp_c=cpb.state.temp_c, ph=cpb.state.ph, hematocrit=cpb.state.hct,
            ionized_calcium_mmol_l=cpb.state.ionized_calcium,
            plasma_volume_ml=cpb.hemo.fluids.active_plasma_l * 1000.0,
            blood_volume_ml=cpb.hemo.blood_volume,
            cpb_active=False,
        )
    assert cpb.coagulation.state.cpb_platelet_dysfunction < dys_cpb * 0.55


@pytest.mark.invariant
def test_hemorrhage_at_blood_volume_floor_halts_fibrinogen_washout(engine_factory, advance_time):
    """Hemorrhage at BLOOD_VOLUME_MIN stops phantom coagulation washout."""
    floor_eng = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=5, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    floor_eng.hemo.blood_volume = BLOOD_VOLUME_MIN
    fib_floor0 = floor_eng.coagulation.state.fibrinogen_g_l
    floor_eng.start_hemorrhage(1000.0)
    advance_time(floor_eng, 10.0, dt=1.0, monitors=False)
    assert abs(floor_eng.coagulation.state.fibrinogen_g_l - fib_floor0) < 0.02


@pytest.mark.invariant
def test_acidemia_bicarbonate_and_cardioplegia_refresh_hemostasis_same_step(engine_factory, advance_time):
    """Acidemia NaHCO3 and del Nido cardioplegia refresh hemostasis outputs on the same step."""
    acid = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=21),
        start=True,
    )
    acid.hemo.fluids.base_meq -= 180.0
    acid.resp.sync_fluid_balance_now(acid.hemo.hb_conc, acid.hemo.get_hematocrit(), acid.hemo.blood_volume)
    advance_time(acid, 2.0, dt=2.0, monitors=False)
    assert acid.coagulation.state.bleeding_multiplier > 1.1
    acid.give_sodium_bicarbonate(100.0)
    advance_time(acid, 2.0, dt=2.0, monitors=False)
    bm1 = acid.coagulation.state.bleeding_multiplier
    advance_time(acid, 0.01, dt=0.01, monitors=False)
    assert abs(acid.coagulation.state.bleeding_multiplier - bm1) < 0.002

    cpg = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=22),
        start=True,
    )
    cpg.start_cpb(blood_flow_l_min=4.5)
    advance_time(cpg, 5.0, dt=1.0, monitors=False)
    cpg.set_cpb_cross_clamp(True)
    fib_pre = cpg.state.fibrinogen_g_l
    cpg.give_cardioplegia("del_nido")
    advance_time(cpg, 2.0, dt=2.0, monitors=False)
    fib1 = cpg.state.fibrinogen_g_l
    assert fib1 < fib_pre
    advance_time(cpg, 0.01, dt=0.01, monitors=False)
    assert cpg.state.fibrinogen_g_l == pytest.approx(fib1, abs=0.01)


@pytest.mark.invariant
def test_coagulation_zero_flow_act_continuity_and_refresh_monotonicity():
    """Standalone CoagulationModel.step stays continuous across circulation 0 -> 1e-6,
    and refresh_post_physiology preserves convex-hull monotonicity."""
    pt = Patient()
    c0, c1 = CoagulationModel(), CoagulationModel()
    h0, p0 = HeparinPK(pt), ProtaminePK(pt)
    h1, p1 = HeparinPK(pt), ProtaminePK(pt)
    h0.state.c1 = h1.state.c1 = 2000.0  # 2.0 U/mL in HeparinPK's U/L units
    act0 = c0.step(1.0, h0, p0, circulation=0.0).act_s
    act1 = c1.step(1.0, h1, p1, circulation=1e-6).act_s
    assert abs(act1 - act0) < 0.1
    assert c0.step(30.0, h0, p0, circulation=1.0).act_s > act0 + 100.0

    # refresh_post_physiology preserves convex-hull monotonicity when lagged above pv_eff.
    cm_lag = CoagulationModel()
    cm_lag._pv_mix_ml = 3200.0
    cm_lag._last_target_pv_ml = 3000.0
    cm_lag.refresh_post_physiology(
        5.0,
        plasma_volume_ml=3100.0,
        temp_c=37.0,
        ph=7.4,
        hematocrit=0.41,
        baseline_hct=0.41,
        ionized_calcium_mmol_l=1.2,
        circulation=0.5,
    )
    assert 3100.0 <= cm_lag._pv_mix_ml <= 3200.0


@pytest.mark.clinical
def test_dowd_2002_picetti_2019_txa_pk_and_hyperfibrinolysis_inhibition():
    """Dowd 2002 / Grassin-Delyle 2013 (PK and allometric scaling), Picetti 2019 (in vitro
    fibrinolysis review), Schöchl 2009 (fulminant ROTEM lysis), and Dalla-Volta 1992 / Meneveau
    1998 (systemic thrombolysis fibrinogen depletion): TXA 1 g yields ~25-75 mg/L, freezes arterial
    lag during zero-flow arrest (AnaSim invariant), and inhibits fulminant ROTEM lysis."""
    patient = Patient(age=40, weight=70, height=170, sex="male")
    pk = TranexamicAcidPK(patient)
    pk.step(1.0, 1000.0)
    pk.step(60.0, 0.0)
    assert 50.0 < pk.state.c1 < 160.0
    for _ in range(14):
        pk.step(60.0, 0.0)
    assert 20.0 < pk.state.c1 < 75.0

    # Lean/allometric TXA scaling: obese 140 kg patient has <1.6x central volume of 70 kg patient.
    obese = Patient(age=40, weight=140, height=170, sex="male")
    pk_obese = TranexamicAcidPK(obese)
    assert pk.v1 < pk_obese.v1 < 1.6 * pk.v1

    # Arterial TXA sample freezes during zero-flow arrest (circulation == 0).
    coag_arrest = CoagulationModel()
    hep0, prot0 = HeparinPK(patient), ProtaminePK(patient)
    coag_arrest.step(10.0, hep0, prot0, circulation=0.0, txa_plasma_mg_l=40.0)
    assert coag_arrest.state.txa_plasma_mg_l == pytest.approx(0.0, abs=1e-6)
    coag_arrest.step(30.0, hep0, prot0, circulation=1.0, txa_plasma_mg_l=40.0)
    assert coag_arrest.state.txa_plasma_mg_l > 25.0

    no_txa = CoagulationModel()
    with_txa = CoagulationModel()
    for model, txa_mg_l in ((no_txa, 0.0), (with_txa, 30.0)):
        hep, prot = HeparinPK(patient), ProtaminePK(patient)
        for _ in range(60):
            model.step(10.0, hep, prot, ph=6.90, thrombolysis_level=0.8, txa_plasma_mg_l=txa_mg_l)

    rotem_no = no_txa.compute_rotem(drawn_at=600.0, ph=6.90, thrombolysis_level=0.8, txa_plasma_mg_l=0.0)
    rotem_txa = with_txa.compute_rotem(drawn_at=600.0, ph=6.90, thrombolysis_level=0.8, txa_plasma_mg_l=30.0)
    assert rotem_no.extem.ml_pct is not None and rotem_txa.extem.ml_pct is not None
    assert rotem_no.extem.ml_pct > 50.0
    assert rotem_txa.extem.ml_pct < rotem_no.extem.ml_pct - 30.0
    assert no_txa.state.fibrinogen_g_l < 3.0


@pytest.mark.invariant
def test_protamine_type_iii_heparin_complex_gating_resolution_and_dt_invariance():
    """Type III pulmonary vasoconstriction requires heparin-protamine complex formation,
    resolves spontaneously once dosing stops, and is dt-invariant across dt = 0.1 vs 2.0 s."""
    patient = Patient(age=40, weight=70, height=170, sex="male")

    no_hep = CoagulationModel()
    no_hep.reaction_armed = True
    hep_zero = HeparinPK(patient)
    prot_a = ProtaminePK(patient)
    prot_a.step(1.0, 50.0)
    no_hep.record_protamine_bolus(50.0, prot_a.v1)
    no_hep.step(10.0, hep_zero, prot_a)
    assert no_hep.reaction_active is False
    assert no_hep.state.protamine_pvr_factor == pytest.approx(1.0, abs=0.05)

    with_hep = CoagulationModel()
    with_hep.reaction_armed = True
    hep_b = HeparinPK(patient)
    prot_b = ProtaminePK(patient)
    hep_b.step(1.0, 21000.0)
    with_hep.step(30.0, hep_b, prot_b)
    peak_pvr = 1.0
    for step_idx in range(45):
        rate = 10.0 if step_idx < 15 else 0.0
        prot_b.step(1.0, rate)
        with_hep.step(1.0, hep_b, prot_b, protamine_rate_mg_s=rate)
        peak_pvr = max(peak_pvr, with_hep.state.protamine_pvr_factor)
    assert with_hep.reaction_active is True
    assert peak_pvr > 2.5

    for _ in range(180):
        with_hep.step(5.0, hep_b, prot_b)
    assert with_hep.state.protamine_pvr_factor < 1.3

    pvr_end = []
    for dt in (0.1, 2.0):
        cm = CoagulationModel()
        cm.reaction_armed = True
        hb, pb = HeparinPK(patient), ProtaminePK(patient)
        hb.step(1.0, 21000.0)
        cm.step(30.0, hb, pb)
        for _ in range(round(10.0 / dt)):
            pb.step(dt, 10.0)
            cm.step(dt, hb, pb, protamine_rate_mg_s=10.0)
        pvr_end.append(cm.state.protamine_pvr_factor)
    assert pvr_end[0] > 1.5
    assert abs(pvr_end[0] - pvr_end[1]) < 0.05


@pytest.mark.clinical
@pytest.mark.invariant
def test_ffp_factor_retention_cannot_exceed_normal_in_esrd(engine_factory, advance_time):
    """FFP with 90% factor activity (ICU dosing basis in Chowdhury 2004) cannot concentrate factors
    above 100% or drop INR below 1.0 in a low-urine adult (renal_function=0.05)."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=19, maintenance_fluid_ml_hr=0.0),
        start=True,
        renal_function=0.05,
    )
    eng.blood_infusion_rate_ml_min = 1000.0
    advance_time(eng, 10.0, dt=1.0, monitors=False)
    eng.give_ffp(1000.0)
    advance_time(eng, 60.0, dt=1.0, monitors=False)
    assert eng.state.blood_in_ml > 950.0
    assert eng.coagulation.state.factor_activity_pct <= 100.05
    assert eng.coagulation.state.inr >= 0.995


@pytest.mark.invariant
def test_sync_circulation_refreshes_act_immediately_when_paused():
    """CoagulationModel.sync_circulation refreshes public state.act_s immediately when paused."""
    patient = Patient(age=40, weight=70, height=175, sex="male")
    cm = CoagulationModel()
    hep, prot = HeparinPK(patient), ProtaminePK(patient)
    hep.step(1.0, 21000.0)
    cm.step(30.0, hep, prot, circulation=1.0)
    assert cm.state.act_s > 350.0
    hep.state.c1 *= 0.2
    cm.sync_circulation(1.0, hep, prot, plasma_volume_ml=3000.0)
    assert cm.state.act_s < 250.0


@pytest.mark.invariant
def test_fulminant_rotem_extem_never_exceeds_aptem():
    """Fulminant lysis keeps EXTEM <= APTEM at every post-CT time so TXA never worsens A10 or CFT."""
    c_trauma = CoagulationModel()
    c_trauma.configure_baseline(fibrinogen_g_l=0.9, platelets_10e9_l=55.0, factor_activity_pct=40.0)
    r_no = c_trauma.compute_rotem(drawn_at=0.0, ph=7.1, thrombolysis_level=1.0, txa_plasma_mg_l=0.0)
    r_txa = c_trauma.compute_rotem(drawn_at=0.0, ph=7.1, thrombolysis_level=1.0, txa_plasma_mg_l=20.0)
    assert r_no.extem.a10_mm <= r_no.aptem.a10_mm + 1e-9
    assert r_txa.extem.a10_mm >= r_no.extem.a10_mm - 1e-9
    assert r_no.extem.cft_s == r_no.aptem.cft_s == r_txa.extem.cft_s
    for t_post in range(0, 2701, 60):
        assert r_no.extem.amplitude_at(r_no.extem.ct_s + t_post) <= r_no.aptem.amplitude_at(r_no.aptem.ct_s + t_post) + 1e-9


@pytest.mark.invariant
def test_txa_arterial_lag_is_dt_invariant():
    """Low-flow TXA arterial lag stays dt-invariant across dt = 0.1 to 15.0 s without double-committing."""
    patient = Patient(age=40, weight=70, height=170, sex="male")
    txa_art = []
    for dt in (0.1, 1.0, 5.0, 15.0):
        model = CoagulationModel()
        hep, prot, txa = HeparinPK(patient), ProtaminePK(patient), TranexamicAcidPK(patient)
        for _ in range(round(30.0 / dt)):
            txa.step(dt, 6000.0 / 3600.0)
            model.step(dt, hep, prot, circulation=0.4, txa_plasma_mg_l=txa.state.c1)
        txa_art.append(model.state.txa_plasma_mg_l)
    assert max(txa_art) - min(txa_art) < 0.05


@pytest.mark.invariant
def test_coagulation_step_clamps_extreme_finite_inputs_and_bounds_huge_dt():
    """Finite fast-path clamps extreme finite rates and iCa without NaN, and bounds huge dt."""
    pt = Patient()

    cm_hep = CoagulationModel()
    hep, prot = HeparinPK(pt), ProtaminePK(pt)
    st_hep = cm_hep.step(1.0, hep, prot, heparin_rate_u_s=1e308)
    assert math.isfinite(st_hep.act_s)
    assert math.isfinite(st_hep.heparin_u_ml)
    assert math.isfinite(st_hep.bleeding_multiplier)
    assert math.isfinite(st_hep.inr)

    cm_ica, cm_ica_ref = CoagulationModel(), CoagulationModel()
    st_ica = cm_ica.step(1.0, HeparinPK(pt), ProtaminePK(pt), ionized_calcium_mmol_l=1e308)
    st_ica_ref = cm_ica_ref.step(1.0, HeparinPK(pt), ProtaminePK(pt), ionized_calcium_mmol_l=10.0)
    assert math.isfinite(st_ica.act_s) and math.isfinite(st_ica.bleeding_multiplier)
    assert st_ica.bleeding_multiplier == pytest.approx(st_ica_ref.bleeding_multiplier, abs=1e-12)

    cm_env, cm_env_ref = CoagulationModel(), CoagulationModel()
    st_env = cm_env.step(1.0, HeparinPK(pt), ProtaminePK(pt), temp_c=-1e6, ph=1e6)
    st_env_ref = cm_env_ref.step(1.0, HeparinPK(pt), ProtaminePK(pt), temp_c=15.0, ph=8.2)
    assert st_env.act_s == pytest.approx(st_env_ref.act_s, abs=1e-12)
    assert st_env.bleeding_multiplier == pytest.approx(st_env_ref.bleeding_multiplier, abs=1e-12)

    # Huge dt with interacting heparin and protamine is capped at 3600 s without hanging.
    cm_huge, cm_cap = CoagulationModel(), CoagulationModel()
    h1, p1 = HeparinPK(pt), ProtaminePK(pt)
    h2, p2 = HeparinPK(pt), ProtaminePK(pt)
    h1.state.c1 = h2.state.c1 = 2000.0
    p1.state.c1 = p2.state.c1 = 10.0
    st_huge = cm_huge.step(1e10, h1, p1, circulation=1.0)
    st_cap = cm_cap.step(3600.0, h2, p2, circulation=1.0)
    assert math.isfinite(st_huge.act_s)
    assert st_huge.act_s == pytest.approx(st_cap.act_s, abs=1e-9)


@pytest.mark.invariant
def test_pending_transfusion_and_bolus_vaso_tail_flush_preserve_mass_at_fine_dt():
    """Slow low-flow cryoprecipitate, FFP, and protamine at dt=0.01 s preserve mass without tail deletion."""
    pt = Patient()
    hep_f, prot_f = HeparinPK(pt), ProtaminePK(pt)
    hep_c, prot_c = HeparinPK(pt), ProtaminePK(pt)
    cm_fine = CoagulationModel()
    cm_coarse = CoagulationModel()
    for cm in (cm_fine, cm_coarse):
        cm.set_baseline_volumes(3000.0, 5000.0)
        cm.state.fibrinogen_g_l = 1.0
        cm.state.factor_activity_pct = 40.0

    # 200 steps at dt=0.01 s with 0.0005 mL/step (< 1e-3 mL) at low circulation.
    pv_f = 3000.0
    bv_f = 5000.0
    for _ in range(200):
        cm_fine.record_transfusion("cryoprecipitate", 0.0005, pv_f, retained_ml=0.0005, blood_volume_ml=bv_f, circulation=0.05)
        pv_f += 0.0005
        bv_f += 0.0005
        cm_fine.record_transfusion("ffp", 0.0005, pv_f, retained_ml=0.0005, blood_volume_ml=bv_f, circulation=0.05)
        pv_f += 0.0005
        bv_f += 0.0005
        cm_fine.step(0.01, hep_f, prot_f, circulation=0.05, plasma_volume_ml=pv_f, blood_volume_ml=bv_f)

    # Flush both fine and coarse reference to complete mixing at circulation=1.0.
    cm_coarse.record_transfusion("cryoprecipitate", 0.1, 3000.0, retained_ml=0.1, blood_volume_ml=5000.0, circulation=1.0)
    cm_coarse.record_transfusion("ffp", 0.1, 3000.1, retained_ml=0.1, blood_volume_ml=5000.1, circulation=1.0)
    for _ in range(180):
        cm_fine.step(1.0, hep_f, prot_f, circulation=1.0, plasma_volume_ml=pv_f, blood_volume_ml=bv_f)
        cm_coarse.step(1.0, hep_c, prot_c, circulation=1.0, plasma_volume_ml=3000.2, blood_volume_ml=5000.2)

    assert not cm_fine._pending_transfusions
    fib_gain_ref = cm_coarse.state.fibrinogen_g_l - 1.0
    fac_gain_ref = cm_coarse.state.factor_activity_pct - 40.0
    assert fib_gain_ref > 0.0 and fac_gain_ref > 0.0
    assert (cm_fine.state.fibrinogen_g_l - 1.0) == pytest.approx(fib_gain_ref, rel=0.02)
    assert (cm_fine.state.factor_activity_pct - 40.0) == pytest.approx(fac_gain_ref, rel=0.02)

    # Slow low-flow protamine infusion at dt=0.01 s adds < 1e-6 ug/mL/step to _pending_bolus_vaso_ug_ml.
    pv_fine, pv_coarse = CoagulationModel(), CoagulationModel()
    hp1, pp1 = HeparinPK(pt), ProtaminePK(pt)
    hp2, pp2 = HeparinPK(pt), ProtaminePK(pt)
    for _ in range(200):
        pv_fine.step(0.01, hp1, pp1, protamine_rate_mg_s=0.0001, circulation=0.05)
    for _ in range(8):
        pv_coarse.step(0.25, hp2, pp2, protamine_rate_mg_s=0.0001, circulation=0.05)
    assert pv_fine._pending_bolus_vaso_ug_ml > 0.0
    assert pv_fine._pending_bolus_vaso_ug_ml == pytest.approx(pv_coarse._pending_bolus_vaso_ug_ml, rel=0.01)
    assert pv_fine._vaso_exposure_ug_ml == pytest.approx(pv_coarse._vaso_exposure_ug_ml, rel=0.02)

    # Sub-1e-6 tail flushes completely into _vaso_exposure_ug_ml rather than dropping remainder.
    cm_tail, cm_base = CoagulationModel(), CoagulationModel()
    cm_tail._vaso_exposure_ug_ml = cm_base._vaso_exposure_ug_ml = 1e-4
    cm_tail._pending_bolus_vaso_ug_ml = 5e-7
    cm_tail.step(0.01, HeparinPK(pt), ProtaminePK(pt), protamine_rate_mg_s=0.0, circulation=1.0)
    cm_base.step(0.01, HeparinPK(pt), ProtaminePK(pt), protamine_rate_mg_s=0.0, circulation=1.0)
    assert cm_tail._pending_bolus_vaso_ug_ml == 0.0
    assert (cm_tail._vaso_exposure_ug_ml - cm_base._vaso_exposure_ug_ml) == pytest.approx(5e-7, rel=1e-3)


@pytest.mark.invariant
def test_coagulation_refresh_continuity_across_circ_1_and_rotem_inf_safety():
    """refresh_post_physiology is continuous across circ=1.0 vs 0.9999 and compute_rotem stays finite at +inf."""
    pt = Patient()
    cm1, cm2 = CoagulationModel(), CoagulationModel()
    h1, p1 = HeparinPK(pt), ProtaminePK(pt)
    h2, p2 = HeparinPK(pt), ProtaminePK(pt)
    h1.step(1.0, 15000.0)
    h2.step(1.0, 15000.0)
    cm1.step(1.0, h1, p1, circulation=1.0, refresh_outputs=False)
    cm2.step(1.0, h2, p2, circulation=0.9999, refresh_outputs=False)
    cm1.refresh_post_physiology(
        1.0, temp_c=37.0, ph=7.4, hematocrit=0.40, baseline_hct=0.40,
        ionized_calcium_mmol_l=1.2, plasma_volume_ml=3000.0, circulation=1.0,
    )
    cm2.refresh_post_physiology(
        1.0, temp_c=37.0, ph=7.4, hematocrit=0.40, baseline_hct=0.40,
        ionized_calcium_mmol_l=1.2, plasma_volume_ml=3000.0, circulation=0.9999,
    )
    assert abs(cm1.state.act_s - cm2.state.act_s) < 1.0

    cm_inf = CoagulationModel()
    cm_inf.state.fibrinogen_g_l = math.inf
    cm_inf.state.platelets_10e9_l = math.inf
    rotem = cm_inf.compute_rotem(drawn_at=0.0, ph=math.inf)
    assert math.isfinite(rotem.extem.mcf_mm) and math.isfinite(rotem.fibtem.mcf_mm)


@pytest.mark.clinical
def test_cirrhosis_rebalanced_hemostasis_and_rotem(engine_factory):
    """O'Leary 2019 / Adam 2020 / Bedreli 2017: cirrhosis reduces baseline fibrinogen and
    platelets and prolongs lab INR (~1.62) and ROTEM CT (EXTEM ~73 s, INTEM ~205 s), while
    maintaining rebalanced resting whole-blood hemostasis (bleeding_multiplier == 1.0)."""
    norm = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True, hepatic_function=1.0,
    )
    cirr = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True, hepatic_function=0.5,
    )
    assert norm.state.inr == pytest.approx(1.0, abs=0.02)
    assert norm.state.fibrinogen_g_l == pytest.approx(3.2, abs=0.05)
    assert norm.state.platelets_10e9_l == pytest.approx(250.0, abs=2.0)

    assert 1.7 <= cirr.state.fibrinogen_g_l <= 2.1
    assert 90.0 <= cirr.state.platelets_10e9_l <= 115.0
    assert 1.50 <= cirr.state.inr <= 1.75
    assert cirr.coagulation.state.bleeding_multiplier == pytest.approx(1.0, abs=0.02)

    rotem_norm = norm.measure_rotem()
    rotem_cirr = cirr.measure_rotem()
    assert rotem_cirr.extem.ct_s > rotem_norm.extem.ct_s + 10.0
    assert rotem_cirr.intem.ct_s > rotem_norm.intem.ct_s + 25.0
    assert rotem_cirr.extem.mcf_mm < rotem_norm.extem.mcf_mm - 5.0
    assert rotem_cirr.fibtem.mcf_mm < rotem_norm.fibtem.mcf_mm - 2.0


@pytest.mark.invariant
def test_protamine_reaction_restart_resets_quiet_timer(engine_factory, advance_time):
    """Stopping and restarting a protamine reaction resets the 300 s post-reaction quiet timer."""
    p_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=62), start=True)
    p_eng.start_protamine_reaction()
    advance_time(p_eng, 10.0, dt=0.5, monitors=False)
    p_eng.coagulation._reaction_quiet_s = 299.0
    p_eng.stop_protamine_reaction()
    p_eng.start_protamine_reaction()
    sev_before = p_eng.coagulation.reaction_severity
    advance_time(p_eng, 2.0, dt=0.5, monitors=False)
    assert p_eng.coagulation.reaction_active is True
    assert p_eng.coagulation.reaction_severity > sev_before


@pytest.mark.invariant
@pytest.mark.parametrize("circulation", [1.0, 0.5])
def test_refresh_post_physiology_handles_capillary_leak_identically_to_step(circulation):
    """CoagulationModel.refresh_post_physiology applies capillary_leak_ml identically to single-pass step()."""
    patient = Patient(age=45, weight=75, height=175, sex="male")
    cm_single, cm_split = CoagulationModel(), CoagulationModel()
    hep_s, prot_s = HeparinPK(patient), ProtaminePK(patient)
    hep_p, prot_p = HeparinPK(patient), ProtaminePK(patient)
    for cm, hep, prot in ((cm_single, hep_s, prot_s), (cm_split, hep_p, prot_p)):
        cm.step(
            1.0, hep, prot,
            plasma_volume_ml=3000.0, blood_volume_ml=5000.0,
            capillary_leak_ml=0.0, circulation=1.0,
        )

    dt = 2.0
    st_single = cm_single.step(
        dt, hep_s, prot_s,
        temp_c=36.5, ph=7.35, hematocrit=0.38, baseline_hct=0.40, ionized_calcium_mmol_l=1.15,
        plasma_volume_ml=2500.0, blood_volume_ml=4500.0,
        capillary_leak_ml=500.0, circulation=circulation, refresh_outputs=True,
    )
    cm_split.step(
        dt, hep_p, prot_p,
        temp_c=36.5, ph=7.35, hematocrit=0.38, baseline_hct=0.40, ionized_calcium_mmol_l=1.15,
        plasma_volume_ml=3000.0, blood_volume_ml=5000.0,
        capillary_leak_ml=0.0, circulation=circulation, refresh_outputs=False,
    )
    st_split = cm_split.refresh_post_physiology(
        dt,
        temp_c=36.5, ph=7.35, hematocrit=0.38, baseline_hct=0.40, ionized_calcium_mmol_l=1.15,
        plasma_volume_ml=2500.0, blood_volume_ml=4500.0,
        capillary_leak_ml=500.0, circulation=circulation,
    )
    assert st_split.fibrinogen_g_l == pytest.approx(st_single.fibrinogen_g_l, rel=1e-9, abs=1e-9)
    assert st_split.platelets_10e9_l == pytest.approx(st_single.platelets_10e9_l, rel=1e-9, abs=1e-9)
    assert st_split.factor_activity_pct == pytest.approx(st_single.factor_activity_pct, rel=1e-9, abs=1e-9)
    assert st_split.act_s == pytest.approx(st_single.act_s, rel=1e-9, abs=1e-9)
    assert cm_split._last_capillary_leak_ml == pytest.approx(cm_single._last_capillary_leak_ml, abs=1e-9)
    assert cm_split._last_target_leak_ml == pytest.approx(cm_single._last_target_leak_ml, abs=1e-9)
