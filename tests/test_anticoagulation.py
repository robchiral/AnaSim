"""Tests for heparin and protamine PK/PD, ACT, heparin rebound, and protamine reactions."""

import copy

import pytest

from anasim.core.clinical_actions import (
    check_drug_administration,
    check_extracorporeal_start,
)
from anasim.core.state import SimulationConfig
from anasim.patient.patient import Patient
from anasim.patient.pk_models import HeparinPK, ProtaminePK
from anasim.physiology.coagulation import CoagulationModel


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
    fast = _steady_engine(engine_factory, dt=0.5)
    for eng in (slow, fast):
        eng.give_drug_bolus("heparin", 15000.0)
    advance_time(slow, 120.0, dt=0.5, monitors=False)
    advance_time(fast, 120.0, dt=0.5, monitors=False)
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


def test_anticoagulation_hemorrhage_and_clinical_safety_warnings(engine_factory, advance_time):
    """High ACT amplifies surgical bleeding; safety checks warn on protamine during CPB/ECMO
    and on starting CPB with ACT < 400 s.
    """
    ctrl = _steady_engine(engine_factory, dt=0.5)
    hep = _steady_engine(engine_factory, dt=0.5)
    hep.give_drug_bolus("heparin", 300.0 * hep.patient.weight)
    advance_time(ctrl, 60.0, dt=0.5, monitors=False)
    advance_time(hep, 60.0, dt=0.5, monitors=False)

    # Low ACT CPB warning vs therapeutic ACT clearance
    warn_low = check_extracorporeal_start(ctrl, "cpb")
    assert warn_low is not None and warn_low.code == "cpb_low_act"
    assert check_extracorporeal_start(hep, "cpb") is None

    # Protamine during active CPB, VV ECMO, or VA ECMO triggers warning
    hep.start_cpb(blood_flow_l_min=4.5, prime_volume_ml=0.0)
    warn_prot = check_drug_administration(hep, "protamine")
    assert warn_prot is not None and warn_prot.code == "protamine_on_bypass"
    hep.start_vv_ecmo(blood_flow_l_min=4.0, prime_volume_ml=0.0)
    warn_vv = check_drug_administration(hep, "protamine")
    assert warn_vv is not None and warn_vv.code == "protamine_on_bypass"
    hep.start_va_ecmo(blood_flow_l_min=4.0, prime_volume_ml=0.0)
    warn_va = check_drug_administration(hep, "protamine")
    assert warn_va is not None and warn_va.code == "protamine_on_bypass"
    hep.stop_extracorporeal(reinfuse=False)
    assert check_drug_administration(hep, "protamine") is None

    # Anticoagulation amplifies active hemorrhage blood loss
    ctrl.start_hemorrhage(400.0)
    hep.start_hemorrhage(400.0)
    advance_time(ctrl, 60.0, dt=0.5, monitors=False)
    advance_time(hep, 60.0, dt=0.5, monitors=False)
    assert hep.state.blood_out_ml > ctrl.state.blood_out_ml * 1.25


@pytest.mark.clinical
def test_hiippala_1995_dilutional_coagulopathy_lethal_triad_and_targeted_rescue(engine_factory, advance_time):
    """Hiippala 1995: during massive blood loss replaced with red cells and plasma-poor fluids,
    fibrinogen falls below 1.0 g/L first (~142% CBV), clotting factors / INR worsen next, and
    platelets reach 50 x 10^9/L last (~230% CBV). Dilutional coagulopathy, hypothermia, and
    severe hypocalcemia amplify active bleeding; FFP, platelets, and cryoprecipitate selectively
    restore factors/INR, platelet count, and fibrinogen; measure_coag_panel posts after 120 s.
    """
    eng = _steady_engine(engine_factory, dt=1.0)
    cbv = eng.hemo.blood_volume_0
    assert eng.state.fibrinogen_g_l == pytest.approx(3.2, abs=0.01)
    assert eng.state.platelets_10e9_l == pytest.approx(250.0, abs=1.0)
    assert eng.state.inr == pytest.approx(1.0, abs=0.01)
    assert eng.coagulation.state.bleeding_multiplier == 1.0

    # 1. Exact Hiippala 1995 washout milestones (142% CBV and 230% CBV)
    eng.coagulation.record_blood_loss(1.42 * cbv, cbv)
    assert eng.coagulation.state.fibrinogen_g_l == pytest.approx(1.00, abs=0.08)
    assert eng.coagulation.state.platelets_10e9_l > 80.0
    assert eng.coagulation.state.inr > 1.50

    eng.coagulation.record_blood_loss((2.30 - 1.42) * cbv, cbv)
    assert eng.coagulation.state.fibrinogen_g_l < 0.60
    assert eng.coagulation.state.platelets_10e9_l == pytest.approx(50.0, abs=5.0)
    assert eng.coagulation.state.inr > 2.2

    # 2. Lethal triad amplifies bleeding_multiplier cumulatively
    eng.coagulation.sync_hemostasis(temp_c=37.0, ionized_calcium_mmol_l=1.20)
    mult_dil = eng.coagulation.state.bleeding_multiplier
    assert mult_dil > 1.55
    eng.coagulation.sync_hemostasis(temp_c=33.0, ionized_calcium_mmol_l=0.70)
    mult_triad = eng.coagulation.state.bleeding_multiplier
    assert mult_triad > mult_dil + 0.25

    # 3. Live hemorrhage + targeted rescue + measure_coag_panel turnaround
    live = _steady_engine(engine_factory, dt=1.0)
    live.blood_infusion_rate_ml_min = 300.0
    # Apply 1.5 CBV cumulative dilutional blood loss directly to the coagulation model.
    live.coagulation.record_blood_loss(1.50 * live.hemo.blood_volume_0, live.hemo.blood_volume_0)
    advance_time(live, 1.0, dt=1.0, monitors=False)
    panel_pre = live.measure_coag_panel()
    assert panel_pre.ready_at == pytest.approx(panel_pre.drawn_at + 120.0)
    assert panel_pre.fibrinogen_g_l < 1.0
    assert panel_pre.inr > 1.55
    assert panel_pre.platelets_10e9_l < 100.0

    # Cryoprecipitate (2 pools = 200 mL) selectively raises fibrinogen rapidly without repairing INR
    fib_before_cryo = live.state.fibrinogen_g_l
    plt_before_cryo = live.state.platelets_10e9_l
    inr_before_cryo = live.state.inr
    live.give_cryoprecipitate(200.0)
    advance_time(live, 60.0, dt=1.0, monitors=False)
    assert live.state.fibrinogen_g_l > fib_before_cryo + 0.90
    assert abs(live.state.platelets_10e9_l - plt_before_cryo) < 5.0
    assert live.state.inr >= inr_before_cryo - 0.02

    # FFP (1000 mL = 4 U) raises clotting factor activity and improves INR
    inr_before_ffp = live.state.inr
    live.give_ffp(1000.0)
    advance_time(live, 240.0, dt=1.0, monitors=False)
    assert live.state.inr < inr_before_ffp - 0.15

    # Platelets (500 mL = 2 apheresis units) selectively raises platelet count
    plt_before_plt = live.state.platelets_10e9_l
    live.give_platelets(500.0)
    advance_time(live, 120.0, dt=1.0, monitors=False)
    assert live.state.platelets_10e9_l > plt_before_plt + 40.0


def test_platelet_dilution_mixing_and_ffp_cooling(engine_factory, advance_time):
    """Platelets dilute existing baseline count by mass mixing rather than raw addition,
    and unwarmed FFP cools core temperature more than warmed FFP."""
    # High baseline platelet count (250) with 250 mL apheresis unit mixes by mass rather than unbounded raw sum.
    norm = _steady_engine(engine_factory, dt=1.0)
    norm.coagulation.record_transfusion("platelets", 250.0, 3000.0, retained_ml=250.0, circulation=1.0)
    # 3000*250 + 250*(250 + ~360) divided by 3250 is strictly below 250 + 360*250/3000 raw addition.
    assert 260.0 < norm.coagulation.state.platelets_10e9_l < 305.0

    # Unwarmed refrigerated FFP (6 C) lowers core temperature more than warmed FFP.
    cold_ffp = _steady_engine(engine_factory, dt=1.0)
    warm_ffp = _steady_engine(engine_factory, dt=1.0)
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
def test_rotem_hemostasis_heparin_lysis_continuity_and_progressive_streaming(engine_factory, advance_time):
    """Schöchl 2010, Weber 2012, and Whiting and DiNardo 2014:
    ROTEM EXTEM/INTEM/HEPTEM/FIBTEM/APTEM reflect baseline reference ranges, CPB heparin flatlining
    INTEM vs preserved HEPTEM, dilutional hypofibrinogenemia/thrombocytopenia recovery, PE
    thrombolysis corrected by APTEM, continuous kinetics across MCF=20, and real-time streaming."""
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

    # Mathematical continuity across MCF = 20 mm, CFT/A10 identity, and smooth heparin MCF attenuation.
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
def test_hypervolemic_hemodilution_unheparinized_act_and_protamine_teardown(engine_factory, advance_time):
    """Crystalloid loading hemodilutes factors/platelets (Mittermayr 2007 / Ruttmann 2002), severe
    unheparinized factor/fibrinogen depletion prolongs celite ACT (in vitro Huyzen 1996;
    on-CPB heparinase ACT Baugh 1992), and stop_events clears protamine bolus-rate accumulators."""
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

    cm = CoagulationModel()
    cm.state.factor_activity_pct = 35.0
    cm.state.fibrinogen_g_l = 0.7
    cm.state.platelets_10e9_l = 60.0
    cm.step(
        0.0,
        eng.pk["heparin"],
        eng.pk["protamine"],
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
def test_coagulation_mass_conservation_across_hemodilution_transfusion_bleed_and_reinfusion(engine_factory):
    """CoagulationModel conserves fibrinogen and platelet mass across hypervolemic hemodilution,
    cryoprecipitate/FFP transfusion, hemorrhage at varying Hct, circuit reinfusion, and zero flow."""
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=11))
    cm = CoagulationModel()
    cm.step(
        0.0, eng.pk["heparin"], eng.pk["protamine"], temp_c=37.0, ph=7.40,
        hematocrit=0.41, baseline_hct=0.41, circulation=1.0,
        ionized_calcium_mmol_l=1.18, plasma_volume_ml=3000.0, blood_volume_ml=5000.0,
    )
    cm.step(
        1.0, eng.pk["heparin"], eng.pk["protamine"], temp_c=37.0, ph=7.40,
        hematocrit=0.35, baseline_hct=0.41, circulation=1.0,
        ionized_calcium_mmol_l=1.18, plasma_volume_ml=4000.0, blood_volume_ml=6000.0,
    )
    mass_before = cm.state.fibrinogen_g_l * 4.0
    cm.record_hemodilution(4000.0, 5000.0, 6000.0, 7000.0)
    cm.step(
        1.0, eng.pk["heparin"], eng.pk["protamine"], temp_c=37.0, ph=7.40,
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
            1.0, eng.pk["heparin"], eng.pk["protamine"], temp_c=37.0, ph=7.40,
            hematocrit=0.30, baseline_hct=0.41, circulation=1.0,
            ionized_calcium_mmol_l=1.18, plasma_volume_ml=4600.0, blood_volume_ml=6600.0,
        )
    expected_fib = (fib_init * 3000.0 + 18.0 * 100.0) / 4600.0
    assert cm.state.fibrinogen_g_l == pytest.approx(expected_fib, rel=1e-3)
    cm.record_blood_loss(1000.0, 6600.0, hematocrit=0.30, isovolemic=False)
    cm.record_transfusion("ffp", 250.0, 3900.0, retained_ml=250.0, blood_volume_ml=5600.0)
    fib_post_tx = cm.state.fibrinogen_g_l
    cm.step(
        1.0, eng.pk["heparin"], eng.pk["protamine"], temp_c=37.0, ph=7.40,
        hematocrit=0.30, baseline_hct=0.41, circulation=1.0,
        ionized_calcium_mmol_l=1.18, plasma_volume_ml=4150.0, blood_volume_ml=5850.0,
    )
    assert cm.state.fibrinogen_g_l == pytest.approx(fib_post_tx, rel=1e-4)

    # Hemorrhage respects actual hematocrit, circuit reinfusion conserves mass, and sync_circulation updates.
    cm.reset()
    cm.set_baseline_volumes(3000.0, 5000.0)
    fib0 = cm.state.fibrinogen_g_l
    plt0 = cm.state.platelets_10e9_l
    cm.record_hemodilution(3000.0, 4400.0, 5000.0, 6400.0)
    assert cm.state.fibrinogen_g_l * 4.4 == pytest.approx(fib0 * 3.0, rel=1e-4)
    assert cm.state.platelets_10e9_l * 6.4 == pytest.approx(plt0 * 5.0, rel=1e-4)
    cm.record_circuit_reinfusion()
    cm.step(
        1.0, eng.pk["heparin"], eng.pk["protamine"], temp_c=37.0, ph=7.40,
        hematocrit=0.31, baseline_hct=0.41, circulation=1.0,
        ionized_calcium_mmol_l=1.18, plasma_volume_ml=4400.0, blood_volume_ml=6400.0,
    )
    assert cm.state.fibrinogen_g_l * 4.4 == pytest.approx(fib0 * 3.0, rel=1e-3)
    # Capillary protein leak removes plasma and coagulation proteins proportionally without inflating concentration.
    cm_leak = CoagulationModel()
    cm_leak.set_baseline_volumes(3000.0, 5000.0)
    fib0_leak = cm_leak.state.fibrinogen_g_l
    cm_leak.step(
        1.0, eng.pk["heparin"], eng.pk["protamine"], temp_c=37.0, ph=7.40,
        hematocrit=0.44, baseline_hct=0.41, circulation=1.0,
        ionized_calcium_mmol_l=1.18, plasma_volume_ml=2700.0, blood_volume_ml=4700.0,
        capillary_leak_ml=300.0,
    )
    assert cm_leak.state.fibrinogen_g_l == pytest.approx(fib0_leak, rel=0.02)
    for hct in (0.20, 0.50):
        c_mod = CoagulationModel()
        pv0 = 5000.0 * (1.0 - hct)
        c_mod.set_baseline_volumes(pv0, 5000.0)
        c_mod.record_blood_loss(1000.0, 5000.0, hematocrit=hct, isovolemic=False)
        fib_post = c_mod.state.fibrinogen_g_l
        c_mod.step(
            1.0, eng.pk["heparin"], eng.pk["protamine"], temp_c=37.0, ph=7.40,
            hematocrit=hct, baseline_hct=0.41, circulation=1.0,
            ionized_calcium_mmol_l=1.18,
            plasma_volume_ml=pv0 - 1000.0 * (1.0 - hct),
            blood_volume_ml=4000.0,
        )
        assert c_mod.state.fibrinogen_g_l == pytest.approx(fib_post, rel=1e-3)
    cm.sync_circulation(0.0, heparin_pk=eng.pk["heparin"], protamine_pk=eng.pk["protamine"])
    assert cm._circulation == 0.0
