"""Tests for heparin and protamine PK/PD, ACT, heparin rebound, and protamine reactions."""

import copy

import pytest

from anasim.core.state import SimulationConfig
from anasim.patient.patient import Patient
from anasim.patient.pk_models import HeparinPK, ProtaminePK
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
def test_bjornsson_1982_nonlinear_heparin_half_life():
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
    assert hep_high.simulate_decay(0.5, 14400) > hep_low.simulate_decay(0.5, 14400) * 3.0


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
    """Mochizuki 1998 (in vitro): excess free protamine (>1.3:1) paradoxically prolongs ACT."""
    eng = _steady_engine(engine_factory, dt=0.5)
    eng.give_drug_bolus("heparin", 15000.0)  # 150 mg protamine equivalent
    advance_time(eng, 120.0, dt=0.5, monitors=False)
    assert eng.state.act_s > 380.0

    # Appropriate slow neutralization (~150 mg over 10 min) normalizes ACT
    eng.set_drug_rate("protamine", 15.0)
    advance_time(eng, 600.0, dt=0.5, monitors=False)
    eng.set_drug_rate("protamine", 0.0)
    advance_time(eng, 120.0, dt=0.5, monitors=False)
    act_neutralized = eng.state.act_s
    assert act_neutralized <= 135.0

    # Excess protamine (additional 200 mg) prolongs ACT despite zero free heparin
    eng.give_drug_bolus("protamine", 200.0)
    advance_time(eng, 60.0, dt=0.5, monitors=False)
    assert eng.state.heparin_u_ml < 0.05
    assert eng.state.protamine_ug_ml > 20.0
    assert eng.state.act_s > act_neutralized + 30.0


@pytest.mark.clinical
def test_horrow_1985_rate_dependent_type1_hypotension_vs_slow_infusion(engine_factory, advance_time):
    """Horrow 1985: slow protamine infusion preserves MAP,
    whereas a rapid IV bolus causes acute Type I vasodilation and hypotension.
    """
    slow = _steady_engine(engine_factory, dt=0.5)
    slow.give_drug_bolus("heparin", 15000.0)
    advance_time(slow, 120.0, dt=0.5, monitors=False)
    fast = copy.deepcopy(slow)
    map_base_slow = slow.state.map
    map_base_fast = fast.state.map

    # Slow infusion: 15 mg/min over 10 min (150 mg total)
    slow.set_drug_rate("protamine", 15.0)
    min_map_slow = map_base_slow
    for _ in range(1200):
        advance_time(slow, 0.5, dt=0.5, monitors=False)
        min_map_slow = min(min_map_slow, slow.state.map)

    # Rapid IV bolus: 200 mg push
    fast.give_drug_bolus("protamine", 200.0)
    min_map_fast = map_base_fast
    min_svr_factor = 1.0
    for _ in range(240):
        advance_time(fast, 0.5, dt=0.5, monitors=False)
        min_map_fast = min(min_map_fast, fast.state.map)
        min_svr_factor = min(min_svr_factor, fast.coagulation.state.protamine_svr_factor)

    assert (map_base_slow - min_map_slow) < 6.0
    assert min_svr_factor < 0.72
    assert (map_base_fast - min_map_fast) > 12.0

    # Recovers toward baseline over 6 minutes
    advance_time(fast, 360.0, dt=0.5, monitors=False)
    assert fast.state.map > min_map_fast + 8.0


@pytest.mark.clinical
def test_lowenstein_1983_type3_catastrophic_pulmonary_vasoconstriction(engine_factory, advance_time):
    """Lowenstein 1983: Type III protamine reaction triggers severe PVR surge,
    acute RV failure (high RAP, low CO, low EtCO2), and hypotension.
    """
    eng = _steady_engine(engine_factory, dt=0.5)
    eng.give_drug_bolus("heparin", 15000.0)
    advance_time(eng, 60.0, dt=0.5, monitors=False)
    base_pvr = eng.hemo.state.pvr
    base_rap = eng.hemo.state.rap
    base_co = eng.state.co
    base_map = eng.state.map
    base_etco2 = eng.state.etco2

    # Arm reaction so it triggers automatically upon protamine delivery
    eng.arm_protamine_reaction(True)
    eng.set_drug_rate("protamine", 15.0)
    advance_time(eng, 120.0, dt=0.5, monitors=False)

    assert eng.state.protamine_reaction is True
    assert eng.hemo.state.pvr > base_pvr * 3.0
    assert eng.hemo.state.rap > base_rap + 2.0
    assert eng.state.co < base_co * 0.75
    assert eng.state.map < base_map - 10.0
    assert eng.state.etco2 < base_etco2 - 3.0

    # Stopping the reaction restores PVR and cardiac output
    eng.set_drug_rate("protamine", 0.0)
    eng.stop_protamine_reaction()
    advance_time(eng, 480.0, dt=0.5, monitors=False)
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
def test_hiippala_1995_dilutional_coagulopathy_milestones_and_lethal_triad(engine_factory):
    """Hiippala 1995: during massive blood loss replaced with red cells and plasma-poor fluids,
    fibrinogen falls below 1.0 g/L first (~142% CBV), clotting factors / INR worsen next, and
    platelets reach 50 x 10^9/L last (~230% CBV); hypothermia and hypocalcemia amplify bleeding.
    """
    eng = _steady_engine(engine_factory, dt=1.0)
    cbv = eng.hemo.blood_volume_0
    assert eng.state.fibrinogen_g_l == pytest.approx(3.2, abs=0.01)
    assert eng.state.platelets_10e9_l == pytest.approx(250.0, abs=1.0)
    assert eng.state.inr == pytest.approx(1.0, abs=0.01)
    assert eng.coagulation.state.bleeding_multiplier == 1.0

    # Exact Hiippala 1995 washout milestones (142% CBV and 230% CBV).
    eng.coagulation.record_blood_loss(1.42 * cbv, cbv)
    assert eng.coagulation.state.fibrinogen_g_l == pytest.approx(1.00, abs=0.08)
    assert eng.coagulation.state.platelets_10e9_l > 80.0
    assert eng.coagulation.state.inr > 1.50

    eng.coagulation.record_blood_loss((2.30 - 1.42) * cbv, cbv)
    assert eng.coagulation.state.fibrinogen_g_l < 0.60
    assert eng.coagulation.state.platelets_10e9_l == pytest.approx(50.0, abs=5.0)
    assert eng.coagulation.state.inr > 2.2

    # Lethal triad amplifies bleeding_multiplier cumulatively.
    eng.coagulation.sync_hemostasis(temp_c=37.0, ionized_calcium_mmol_l=1.20)
    mult_dil = eng.coagulation.state.bleeding_multiplier
    assert mult_dil > 1.55
    eng.coagulation.sync_hemostasis(temp_c=33.0, ionized_calcium_mmol_l=0.70)
    mult_triad = eng.coagulation.state.bleeding_multiplier
    assert mult_triad > mult_dil + 0.25


@pytest.mark.clinical
def test_targeted_blood_products_and_coag_panel_turnaround(engine_factory, advance_time):
    """Cryoprecipitate, FFP, and platelets selectively restore fibrinogen, INR, and platelets,
    and measure_coag_panel posts results after a 120 s turnaround."""
    live = _steady_engine(engine_factory, dt=1.0)
    live.blood_infusion_rate_ml_min = 300.0
    live.coagulation.record_blood_loss(1.50 * live.hemo.blood_volume_0, live.hemo.blood_volume_0)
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


@pytest.mark.invariant
def test_platelet_transfusion_mixes_by_mass_not_raw_addition():
    """Platelet transfusion mixes by mass rather than unbounded raw addition at high baseline count."""
    coag = CoagulationModel()
    coag.record_transfusion("platelets", 250.0, 3000.0, retained_ml=250.0, circulation=1.0)
    assert 260.0 < coag.state.platelets_10e9_l < 305.0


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
def test_coag_arrest_transfusion_telescoping_and_pea_lag_smoothness():
    """Arrest-to-ROSC pending transfusions conserve mass across sequential units, and
    low-flow arterial lag removes PEA discontinuity."""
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

    c0, c1 = CoagulationModel(), CoagulationModel()
    h0, p0 = HeparinPK(Patient()), ProtaminePK(Patient())
    h1, p1 = HeparinPK(Patient()), ProtaminePK(Patient())
    for c, h, p, circ in ((c0, h0, p0, 0.0), (c1, h1, p1, 0.001)):
        h.state.c1 = 4.0
        c.step(1.0, h, p, circulation=circ)
    assert abs(c0.state.act_s - c1.state.act_s) < 5.0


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
    for fib in (0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 3.2):
        cm.state.fibrinogen_g_l = fib
        cm.state.platelets_10e9_l = 45.0
        cm.state.factor_activity_pct = 70.0
        r = cm.compute_rotem(drawn_at=0.0)
        if r.extem.alpha_deg is not None:
            assert r.extem.alpha_deg >= prev_alpha - 1e-6
            prev_alpha = r.extem.alpha_deg
        if r.extem.cft_s is not None:
            assert (r.extem.cft_s < 600.0) == (r.extem.a10_mm > 20.0)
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
    cm.record_blood_loss(1000.0, 6600.0, hematocrit=0.30, isovolemic=False)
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
        c_mod.record_blood_loss(1000.0, 5000.0, hematocrit=hct, isovolemic=False)
        fib_post = c_mod.state.fibrinogen_g_l
        c_mod.step(
            1.0, hep, prot, temp_c=37.0, ph=7.40,
            hematocrit=hct, baseline_hct=0.41, circulation=1.0,
            ionized_calcium_mmol_l=1.18,
            plasma_volume_ml=pv0 - 1000.0 * (1.0 - hct),
            blood_volume_ml=4000.0,
        )
        assert c_mod.state.fibrinogen_g_l == pytest.approx(fib_post, rel=1e-3)


@pytest.mark.invariant
def test_coagulation_circuit_reinfusion_capillary_leak_and_zero_flow_isolation():
    """Circuit reinfusion and capillary leak conserve fibrinogen/platelet concentration,
    zero-dt steps are idempotent, and zero-flow arrest isolates arterial heparin."""
    pt = Patient()
    hep, prot = HeparinPK(pt), ProtaminePK(pt)
    cm = CoagulationModel()
    cm.set_baseline_volumes(3000.0, 5000.0)
    fib0 = cm.state.fibrinogen_g_l
    plt0 = cm.state.platelets_10e9_l
    cm.record_hemodilution(3000.0, 4400.0, 5000.0, 6400.0)
    assert cm.state.fibrinogen_g_l * 4.4 == pytest.approx(fib0 * 3.0, rel=1e-4)
    assert cm.state.platelets_10e9_l * 6.4 == pytest.approx(plt0 * 5.0, rel=1e-4)
    cm.record_circuit_reinfusion()
    cm.step(
        1.0, hep, prot, temp_c=37.0, ph=7.40,
        hematocrit=0.31, baseline_hct=0.41, circulation=1.0,
        ionized_calcium_mmol_l=1.18, plasma_volume_ml=4400.0, blood_volume_ml=6400.0,
    )
    assert cm.state.fibrinogen_g_l * 4.4 == pytest.approx(fib0 * 3.0, rel=1e-3)

    # Capillary protein leak removes plasma and coagulation proteins proportionally.
    cm_leak = CoagulationModel()
    cm_leak.set_baseline_volumes(3000.0, 5000.0)
    fib0_leak = cm_leak.state.fibrinogen_g_l
    cm_leak.step(
        1.0, hep, prot, temp_c=37.0, ph=7.40,
        hematocrit=0.44, baseline_hct=0.41, circulation=1.0,
        ionized_calcium_mmol_l=1.18, plasma_volume_ml=2700.0, blood_volume_ml=4700.0,
        capillary_leak_ml=300.0,
    )
    assert cm_leak.state.fibrinogen_g_l == pytest.approx(fib0_leak, rel=0.02)

    cm.sync_circulation(0.0, heparin_pk=hep, protamine_pk=prot)
    assert cm._circulation == 0.0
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
    assert cm._arterial_hep_u_ml == 0.0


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


def test_protamine_neutralization_collapses_predicted_heparin_csht(engine_factory, advance_time):
    """Protamine neutralization collapses predicted heparin context-sensitive half-time."""
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True)
    eng.give_drug_bolus("heparin", 21000.0)
    advance_time(eng, 180.0, dt=1.0, monitors=False)
    csht_alone = eng.get_predicted_csht("heparin")
    eng.give_drug_bolus("protamine", 210.0)
    csht_with_prot = eng.get_predicted_csht("heparin")
    assert csht_alone > 40.0
    assert csht_with_prot < 5.0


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

    advance_time(cpb, 3600.0, dt=10.0, monitors=False)  # 60 min CPB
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

    advance_time(cpb, 3540.0, dt=10.0, monitors=False)  # 60 min post-CPB natural platelet recovery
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
def test_coagulation_post_physiology_refresh_and_zero_flow_continuity(engine_factory, advance_time):
    """Acidemia NaHCO3 and del Nido cardioplegia refresh hemostasis outputs on the same step,
    and standalone CoagulationModel.step stays continuous at circulation 0 -> 1e-6."""
    acid = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=21),
        start=True,
    )
    acid.hemo.fluids.base_meq -= 180.0
    acid.resp.sync_fluid_balance_now(acid.hemo.hb_conc, acid.hemo.get_hematocrit(), acid.hemo.blood_volume)
    acid.step(2.0)
    assert acid.coagulation.state.bleeding_multiplier > 1.1
    acid.give_sodium_bicarbonate(100.0)
    acid.step(2.0)
    bm1 = acid.coagulation.state.bleeding_multiplier
    acid.step(0.01)
    assert abs(acid.coagulation.state.bleeding_multiplier - bm1) < 0.002

    cpg = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=22),
        start=True,
    )
    cpg.start_cpb(blood_flow_l_min=4.5)
    advance_time(cpg, 5.0, dt=1.0, monitors=False)
    cpg.set_cpb_cross_clamp(True)
    cpg.give_cardioplegia("del_nido")
    cpg.step(2.0)
    fib1 = cpg.state.fibrinogen_g_l
    cpg.step(0.01)
    assert cpg.state.fibrinogen_g_l <= fib1 + 1e-4

    pt = Patient()
    c0, c1 = CoagulationModel(), CoagulationModel()
    h0, p0 = HeparinPK(pt), ProtaminePK(pt)
    h1, p1 = HeparinPK(pt), ProtaminePK(pt)
    h0.state.c1 = h1.state.c1 = 2.0
    s0 = c0.step(1.0, h0, p0, circulation=0.0)
    s1 = c1.step(1.0, h1, p1, circulation=1e-6)
    assert abs(s1.act_s - s0.act_s) < 0.1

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
