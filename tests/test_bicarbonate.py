"""Sodium bicarbonate (8.4% NaHCO3) acid-base, CO2, hemodynamic, LAST, and safety tests."""

import copy
import math

import pytest

from anasim.core.action_log import ACTION_DRUG_BOLUS
from anasim.core.state import SimulationConfig
from anasim.physiology.toxicity import LocalAnestheticToxicity


@pytest.mark.invariant
def test_bicarbonate_validation_and_stoichiometry_conservation(engine_factory):
    """8.4% NaHCO3 rejects invalid doses and conserves Na+, strong-ion base, and CO2 carbon."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True,
    )
    for bad in (0.0, -10.0, math.nan, math.inf, 501.0):
        with pytest.raises(ValueError):
            eng.give_sodium_bicarbonate(bad)

    transport = eng.resp.gas_transport
    fluids = eng.hemo.fluids
    na0 = fluids.amounts["sodium"]
    base0 = transport.base_meq
    co2_0 = transport.co2_l
    icf0 = fluids.icf_l

    # Direct 50 mL (50 mEq) infusion conserves Na+, buffer base, and CO2 carbon exactly.
    eng.hemo.add_volume(50.0, label="bicarbonate")
    eng.resp.update_fluid_balance(eng.hemo.hb_conc, eng.hemo.get_hematocrit(), eng.hemo.blood_volume)
    fluids._equilibrate_cell_water()
    assert fluids.amounts["sodium"] - na0 == pytest.approx(50.0, abs=1e-9)
    assert transport.base_meq - base0 == pytest.approx(50.0, abs=1e-9)
    assert (transport.co2_l - co2_0) / 0.022414 == pytest.approx(50.0, rel=1e-5)
    # Hyperosmolar 2000 mOsm/L load pulls intracellular water into ECF.
    assert fluids.icf_l < icf0 - 0.12


@pytest.mark.invariant
def test_bicarbonate_dedicated_iv_channel_and_hemo_sync(engine_factory, advance_time):
    """8.4% NaHCO3 delivers on its own IV channel ahead of queued saline and keeps hemo.state synced."""
    eng2 = engine_factory(
        config=SimulationConfig(mode="steady_state", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True,
    )
    eng2.give_saline(1000.0)
    eng2.give_sodium_bicarbonate(50.0)
    assert eng2.actions.total(ACTION_DRUG_BOLUS, "sodium_bicarbonate") == pytest.approx(50.0)
    advance_time(eng2, 30.0, dt=1.0, monitors=False)
    # 50 mEq at 100 mL/min finishes within 30 s while saline still has >900 mL queued.
    assert not any(inf.label == "bicarbonate" for inf in eng2.pending_infusions)
    assert any(inf.label == "saline" and inf.remaining_ml > 900.0 for inf in eng2.pending_infusions)

    # Direct bicarbonate bolus leaves hemo.state synchronized with evaluate_state().
    bic_eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True)
    bic_eng.hemo.add_volume(100.0, hematocrit=0.0, label="bicarbonate")
    assert bic_eng.hemo.state.sv == pytest.approx(bic_eng.hemo.evaluate_state().sv, rel=1e-6)


def test_bicarbonate_acute_etco2_spike_and_apneic_co2_retention(engine_factory, advance_time):
    """Fixed-ventilation 50 mEq push spikes EtCO2 promptly; apnea traps generated CO2."""
    vented = engine_factory(
        config=SimulationConfig(mode="steady_state", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True,
    )
    ctrl = copy.deepcopy(vented)
    vented.give_sodium_bicarbonate(50.0)
    peak_delta_etco2 = 0.0
    peak_t = 0
    for sec in range(1, 181):
        advance_time(vented, 1.0, dt=1.0, monitors=False)
        advance_time(ctrl, 1.0, dt=1.0, monitors=False)
        delta = vented.state.etco2 - ctrl.state.etco2
        if delta > peak_delta_etco2:
            peak_delta_etco2 = delta
            peak_t = sec
    assert 4.0 <= peak_delta_etco2 <= 12.0
    assert 20 <= peak_t <= 60

    # Without ventilation (apnea), the CO2 load cannot be exhaled and PaCO2/PvCO2 climb sharply.
    apnea_ctrl = engine_factory(
        config=SimulationConfig(mode="steady_state", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True,
    )
    apnea_ctrl.set_vent_power(False)
    apnea_ctrl.give_drug_bolus("roc", 50.0)
    advance_time(apnea_ctrl, 30.0, dt=1.0, monitors=False)
    apnea_bicarb = copy.deepcopy(apnea_ctrl)
    apnea_bicarb.give_sodium_bicarbonate(100.0)
    advance_time(apnea_ctrl, 180.0, dt=1.0, monitors=False)
    advance_time(apnea_bicarb, 180.0, dt=1.0, monitors=False)
    assert apnea_bicarb.state.pa_co2 > apnea_ctrl.state.pa_co2 + 4.0
    assert apnea_bicarb.resp._blood_pressures[2] > apnea_ctrl.resp._blood_pressures[2] + 4.0


@pytest.mark.clinical
def test_bicarbonate_rate_dependent_hyperosmolar_and_alkalemic_vasodilation(engine_factory, advance_time):
    """Rapid hypertonic bolus briefly dips SVR and MAP (canine data in Huseby and Gumprecht 1981)
    while slow infusion is mild; calibrated alkalemia above pH 7.50 reduces SVR (anchored to
    halothane-volunteer data in Kaplan 1975)."""
    base = engine_factory(
        config=SimulationConfig(mode="steady_state", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True,
    )
    rapid = copy.deepcopy(base)
    slow = copy.deepcopy(base)

    # Rapid 1 mEq/kg (70 mEq) bolus over 5 s vs slow 60 s push.
    rapid_min_svr = rapid.state.svr
    rapid_min_map = rapid.state.map
    slow_min_svr = slow.state.svr
    slow_min_map = slow.state.map
    for sec in range(120):
        if sec < 5:
            rapid.hemo.add_volume(70.0 / 5.0, label="bicarbonate")
        if sec < 60:
            slow.hemo.add_volume(70.0 / 60.0, label="bicarbonate")
        advance_time(rapid, 1.0, dt=1.0, monitors=False)
        advance_time(slow, 1.0, dt=1.0, monitors=False)
        if sec < 30:
            rapid_min_svr = min(rapid_min_svr, rapid.state.svr)
            rapid_min_map = min(rapid_min_map, rapid.state.map)
        slow_min_svr = min(slow_min_svr, slow.state.svr)
        slow_min_map = min(slow_min_map, slow.state.map)
    assert rapid_min_svr < base.state.svr * 0.90
    assert rapid_min_map < base.state.map * 0.92
    # Transient hyperosmolar vasodilation recovers by 2 min and stays much milder on a 60 s push.
    assert rapid.state.svr > rapid_min_svr + 0.08 * base.state.svr
    assert slow_min_svr > base.state.svr * 0.90
    assert slow_min_svr > rapid_min_svr + 0.05 * base.state.svr
    assert slow_min_map > base.state.map * 0.92
    assert slow_min_map > rapid_min_map + 3.0

    # Calibrated alkalemia above pH 7.50 produces direct alkalemic vasodilation.
    norm_h, alk_h = copy.deepcopy(base.hemo), copy.deepcopy(base.hemo)
    s_norm = norm_h.step(1.0, 0.0, 0.0, 0.0, pit=-1.4, paco2=40.0, pao2=95.0, ph=7.40, ph_37=7.40)
    s_alk = alk_h.step(1.0, 0.0, 0.0, 0.0, pit=-1.4, paco2=40.0, pao2=95.0, ph=7.65, ph_37=7.65)
    assert s_alk.svr < s_norm.svr * 0.88


@pytest.mark.invariant
def test_bicarbonate_va_ecmo_zero_pulm_flow_isolates_pool_zero(engine_factory, advance_time):
    """VA-ECMO during VFIB (zero native pulmonary flow) isolates pulmonary pool 0 across 500 mEq NaHCO3."""
    from anasim.core.enums import RhythmType

    ecmo = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    ecmo.set_rhythm(RhythmType.VFIB)
    ecmo.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, sweep_fio2=1.0, prime_volume_ml=0.0)
    ecmo.set_vent_settings(rr=30.0, vt=0.60, peep=5.0, ie="1:2", mode="VCV")
    base0_before = ecmo.resp.gas_transport.base[0]
    ecmo.give_sodium_bicarbonate(500.0)
    advance_time(ecmo, 180.0, dt=1.0, monitors=False)
    assert ecmo.resp.gas_transport.base[0] == pytest.approx(base0_before, abs=0.05)
    assert 6.8 < ecmo.state.ph < 8.0 and ecmo.resp._blood_ph[0] < 9.5


@pytest.mark.invariant
def test_bicarbonate_bolus_stable_during_floor_clamped_acidosis(engine_factory, advance_time):
    """Direct single-step 50 mEq NaHCO3 during floor-clamped severe acidosis stays within pH bounds."""
    acid = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    for _ in range(25):
        acid.resp.remove_buffer_base(40.0)
        advance_time(acid, 1.0, dt=1.0, monitors=False)
    debt_before = acid.resp._unbuffered_acid_meq
    assert debt_before > 20.0
    acid.hemo.add_volume(50.0, label="bicarbonate")
    advance_time(acid, 1.0, dt=1.0, monitors=False)
    assert math.isfinite(acid.state.ph) and 5.0 <= acid.state.ph <= 7.8
    assert acid.resp._unbuffered_acid_meq < debt_before - 20.0


@pytest.mark.invariant
def test_bicarbonate_vfib_zero_flow_isolates_arterial_sodium_without_rosc_shock(engine_factory, advance_time):
    """Immediate VFIB plus NaHCO3 has zero arterial Na leak and avoids post-ROSC hyperosmolar shock."""
    from anasim.core.enums import RhythmType

    arrest = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=2.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    ctrl = copy.deepcopy(arrest)
    abg0 = arrest.draw_blood_gas()
    arrest.set_rhythm(RhythmType.VFIB)
    ctrl.set_rhythm(RhythmType.VFIB)
    arrest.give_sodium_bicarbonate(100.0)
    advance_time(arrest, 60.0, dt=2.0, monitors=False)
    advance_time(ctrl, 60.0, dt=2.0, monitors=False)
    abg1 = arrest.draw_blood_gas()
    assert abg1.sodium == pytest.approx(abg0.sodium, abs=1e-6)
    arrest.set_rhythm(RhythmType.SINUS)
    ctrl.set_rhythm(RhythmType.SINUS)
    advance_time(arrest, 1.0, dt=1.0, monitors=False)
    advance_time(ctrl, 1.0, dt=1.0, monitors=False)
    assert arrest.state.svr > ctrl.state.svr * 0.92
    assert arrest.state.map >= ctrl.state.map - 2.0


@pytest.mark.invariant
def test_bicarbonate_reset_and_preroll_clear_pending_infusions(engine_factory):
    """initialize_state() and preroll_scenario(..., reset_fluid_totals=True) clear pending infusions."""
    from anasim.scenarios.base import preroll_scenario

    reset_eng = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    reset_eng.give_sodium_bicarbonate(100.0)
    reset_eng.give_d50w(50.0)
    reset_eng.initialize_state()
    assert reset_eng.pending_infusions == []
    reset_eng.give_sodium_bicarbonate(100.0)
    preroll_scenario(reset_eng, 10.0, reset_fluid_totals=True)
    assert reset_eng.pending_infusions == []
    assert reset_eng.hemo._hyperosmolar_load == 0.0
    assert reset_eng.hemo._hyperosmolar_svr_factor == 1.0


def test_bicarbonate_reverses_local_anesthetic_conduction_block():
    """Alkalinization and extracellular Na+ loading attenuate lidocaine conduction block
    without replacing lipid emulsion for myocardial contractility recovery."""
    tox_base = LocalAnestheticToxicity(70.0)
    tox_bicarb = LocalAnestheticToxicity(70.0)
    common = dict(
        neural_ce=0.0,
        cardiac_ce=32.0,
        propofol_ce=0.0,
        midazolam_ce=0.0,
        mac_sevo=0.0,
        motor_strength=1.0,
        cortical_function=1.0,
    )
    tox_base.step(1.0, ph=7.40, sodium=140.0, **common)
    tox_bicarb.step(1.0, ph=7.56, sodium=146.0, **common)
    assert tox_base.conduction_block > 0.35
    assert tox_bicarb.conduction_block < tox_base.conduction_block * 0.55
    assert tox_bicarb.cardiac_stress < tox_base.cardiac_stress
    # Contractility depression above pH 7.40 still requires lipid emulsion.
    assert tox_bicarb.contractility_loss == pytest.approx(tox_base.contractility_loss)


@pytest.mark.clinical
def test_zaballos_2019_bicarbonate_rapidly_reduces_last_conduction_block(engine_factory, advance_time):
    """Zaballos 2019 (porcine bupivacaine cardiotoxicity, 2 mEq/kg NaHCO3 over 1-2 min;
    extrapolated conservatively to lidocaine): NaHCO3 rapidly reduces Na+-channel conduction block."""
    base = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    base.set_vent_settings(rr=14.0, vt=0.55, peep=5.0, ie="1:2", mode="VCV")
    lido = base.pk["lidocaine"]
    lido.state.c1 = lido.state.c2 = lido.state.c3 = lido.state.ce_cv = 32.0
    advance_time(base, 20.0, dt=1.0, monitors=False)
    ctrl = copy.deepcopy(base)
    base.give_sodium_bicarbonate(140.0)
    advance_time(base, 180.0, dt=1.0, monitors=False)
    advance_time(ctrl, 180.0, dt=1.0, monitors=False)
    assert ctrl.toxicity.conduction_block > 0.25
    assert base.toxicity.conduction_block < ctrl.toxicity.conduction_block * 0.70
    assert base.state.sodium > ctrl.state.sodium + 2.0
    assert base.state.ph > ctrl.state.ph + 0.06


@pytest.mark.invariant
def test_sodium_bicarbonate_step_size_invariance(engine_factory, advance_time):
    """Coupled NaHCO3 acid-base, CO2, electrolyte, and MAP dynamics agree across dt=0.2 s and dt=2.0 s."""
    results = []
    for dt in (0.2, 2.0):
        eng = engine_factory(
            config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=17, maintenance_fluid_ml_hr=0.0),
            start=True,
        )
        # Controlled VCV isolates NaHCO3 acid-base/osmotic dynamics from asynchronous spontaneous-over-VCV beat phase.
        eng.give_drug_bolus("roc", 50.0)
        eng.resp.remove_buffer_base(120.0)
        advance_time(eng, 60.0, dt=dt, monitors=False)
        eng.give_sodium_bicarbonate(100.0)
        advance_time(eng, 300.0, dt=dt, monitors=False)
        results.append(eng)

    fine, coarse = results
    assert abs(coarse.state.ph - fine.state.ph) < 0.008
    assert abs(coarse.state.pa_co2 - fine.state.pa_co2) < 0.6
    assert abs(coarse.state.hco3 - fine.state.hco3) < 0.4
    assert abs(coarse.state.sodium - fine.state.sodium) < 0.2
    assert abs(coarse.state.ionized_calcium - fine.state.ionized_calcium) < 0.02
    assert abs(coarse.state.map - fine.state.map) < 1.5


def test_bicarbonate_lowers_potassium_in_mineral_acidemia(engine_factory, advance_time):
    """In mineral metabolic acidemia, restoring pH toward 7.40 lowers K+ substantially."""
    acid = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=2.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    acid.give_drug_bolus("rocuronium", 70.0)
    acid.set_drug_rate("roc", 10.0)
    acid.resp.remove_buffer_base(220.0)
    advance_time(acid, 600.0, dt=10.0, monitors=False)
    acid_ctrl = copy.deepcopy(acid)
    acid.give_sodium_bicarbonate(150.0)
    advance_time(acid, 1200.0, dt=10.0, monitors=False)
    advance_time(acid_ctrl, 1200.0, dt=10.0, monitors=False)
    assert acid_ctrl.state.potassium - acid.state.potassium > 0.45


@pytest.mark.invariant
def test_extreme_alkalosis_low_co_vv_ecmo_does_not_crash_tissue_solver(engine_factory, advance_time):
    """Massive venous NaHCO3 during arrest + high-sweep VV ECMO and low-CO CPR preserves
    physiological tissue PCO2, and direct GasTransport.prepare clamps out-of-range tissue pH."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=41), start=True)
    eng.set_rhythm("ASYSTOLE")
    eng.give_sodium_bicarbonate(500.0)
    advance_time(eng, 180.0, dt=1.0, monitors=False)
    eng.start_vv_ecmo(blood_flow_l_min=3.0, sweep_gas_l_min=8.0, sweep_fio2=1.0, prime_volume_ml=0.0)
    eng.set_chest_compressions(True)
    advance_time(eng, 180.0, dt=1.0, monitors=False)
    gt = eng.resp.gas_transport
    assert gt.tissue_co2[0] / gt.capacities[0] > 10.0
    assert math.isfinite(eng.state.ph) and 5.0 <= eng.state.ph <= 10.0

    # Even synthetic extreme buffer base at very low tissue PCO2 clamps cleanly to [5.0, 10.0].
    gt.base = [160.0, 160.0, 160.0]
    gt.tissue_co2 = [0.2 * gt.capacities[0], 0.2 * gt.capacities[1]]
    gt.prepare(1.0, 0.2, 0.05, 0.15, 0.20, eng.resp.chemistry, 0.75)
    assert all(5.0 <= ph <= 10.0 for ph in gt._tissue_ph)
    gt.base = [-50.0, -50.0, -50.0]
    gt.prepare(1.0, 0.2, 0.05, 0.15, 0.20, eng.resp.chemistry, 0.75)
    assert all(5.0 <= ph <= 10.0 for ph in gt._tissue_ph)


@pytest.mark.clinical
def test_cooper_1990_acidosis_bicarbonate_acid_base_etco2_and_ica(engine_factory, advance_time):
    """Cooper 1990 (n=14 ICU lactic acidosis, 0.9 M NaHCO3 2 mmol/kg over 15 min on fixed MV,
    replayed equimolarly with AnaSim's 8.4% NaHCO3 in fixed mineral acidosis): raised arterial
    pH (+0.14), HCO3- (+6 mmol/L), PaCO2 (+6 mmHg in Results/Fig 1), and EtCO2 (+6 mmHg, SD, Table 2)
    while lowering ionized calcium by ~8.5% (-0.08 mmol/L, n=10, SE, Fig 3)."""
    base = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=2.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
        age=60.0, weight=70.0, height=170.0, sex="male", start=True,
    )
    base.set_vent_settings(rr=14.0, vt=0.48, peep=5.0, ie="1:2", mode="VCV")
    # Paralyze to hold minute ventilation fixed against severe acidemic respiratory drive.
    base.give_drug_bolus("rocuronium", 70.0)
    base.resp.remove_buffer_base(220.0)
    advance_time(base, 600.0, dt=10.0, monitors=False)
    ctrl = copy.deepcopy(base)
    for _ in range(90):
        base.hemo.add_volume(140.0 / 90.0, label="bicarbonate")
        advance_time(base, 10.0, dt=10.0, monitors=False)
        advance_time(ctrl, 10.0, dt=10.0, monitors=False)
    dph = base.state.ph - ctrl.state.ph
    dhco3 = base.state.hco3 - ctrl.state.hco3
    dpaco2 = base.state.pa_co2 - ctrl.state.pa_co2
    detco2 = base.state.etco2 - ctrl.state.etco2
    dica = base.state.ionized_calcium - ctrl.state.ionized_calcium
    assert 0.08 <= dph <= 0.19
    assert 4.5 <= dhco3 <= 10.0
    assert 3.5 <= dpaco2 <= 9.5
    assert 3.5 <= detco2 <= 9.0
    assert -0.14 <= dica <= -0.05


@pytest.mark.clinical
def test_mark_1993_intraoperative_bicarbonate_bolus_kinetics(engine_factory, advance_time):
    """Mark 1993 (n=40 OR RCT, n=20 NaHCO3 vs n=20 NaCl on fixed MV, 72 +/- 16 mmol SD of
    7.2% / 0.86 M NaHCO3 over 30 s, replayed equimolarly with AnaSim's 8.4% solution against
    an untreated control): raised arterial pH (+0.03), HCO3- (+4 at 5 min, +2 at 20 min), Na+
    (+2 mEq/L), and PaCO2 transiently with negligible net K+ change vs equimolar NaCl."""
    base = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
        age=60.0, weight=72.0, height=172.0, sex="male", start=True,
    )
    base.set_vent_settings(rr=12.0, vt=0.52, peep=5.0, ie="1:2", mode="VCV")
    base.give_drug_bolus("rocuronium", 72.0)
    base.set_drug_rate("roc", 10.0)
    base.resp.remove_buffer_base(75.0)
    advance_time(base, 600.0, dt=10.0, monitors=False)
    ctrl = copy.deepcopy(base)
    peak_dpaco2 = 0.0
    for sec in range(1, 301):
        if sec <= 30:
            base.hemo.add_volume(72.0 / 30.0, label="bicarbonate")
        advance_time(base, 1.0, dt=1.0, monitors=False)
        advance_time(ctrl, 1.0, dt=1.0, monitors=False)
        peak_dpaco2 = max(peak_dpaco2, base.state.pa_co2 - ctrl.state.pa_co2)
    dph_5 = base.state.ph - ctrl.state.ph
    dhco3_5 = base.state.hco3 - ctrl.state.hco3
    dna_5 = base.state.sodium - ctrl.state.sodium
    dk_5 = base.state.potassium - ctrl.state.potassium
    advance_time(base, 900.0, dt=10.0, monitors=False)
    advance_time(ctrl, 900.0, dt=10.0, monitors=False)
    assert peak_dpaco2 >= 6.0
    assert 0.02 <= dph_5 <= 0.08
    assert 2.0 <= dhco3_5 <= 5.5
    assert 1.0 <= dna_5 <= 3.0
    assert abs(dk_5) <= 0.25
    assert 1.5 <= base.state.hco3 - ctrl.state.hco3 <= 4.5


@pytest.mark.clinical
def test_blumberg_1988_esrd_hyperkalemia_bicarbonate_minimal(engine_factory, advance_time):
    """Blumberg 1988 (n=10 ESRD, 240 mmol 8.4% NaHCO3 over 60 min): hypertonic NaHCO3 in
    non-acidemic ESRD raises pH, HCO3-, and Na+ without lowering K+ substantially (peak 5.83
    +/- 0.23 vs baseline 5.66 +/- 0.19 mmol/L SEM, NS)."""
    esrd = engine_factory(
        config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
        age=55.0, weight=70.0, height=170.0, sex="male", renal_function=0.05, start=True,
    )
    scale = 5.66 / 4.0
    esrd.hemo.fluids.amounts["potassium"] *= scale
    esrd.hemo.fluids.cell_k_mmol *= scale
    advance_time(esrd, 60.0, dt=5.0, monitors=False)
    ctrl = copy.deepcopy(esrd)
    # Verify full-engine infusion wiring for 10 min, then continue direct coupled stepping to 60 min.
    for _ in range(60):
        esrd.hemo.add_volume(240.0 / 360.0, label="bicarbonate")
        advance_time(esrd, 10.0, dt=10.0, monitors=False)

    def _step_direct(eng, n_steps: int, *, infuse_bicarb: bool) -> None:
        hemo = eng.hemo
        fb = hemo.fluids
        resp = eng.resp
        for _ in range(n_steps):
            if infuse_bicarb:
                hemo.add_volume(240.0 / 360.0, label="bicarbonate")
            resp.update_fluid_balance(hemo.hb_conc, hemo.get_hematocrit(), hemo.blood_volume)
            rs = resp.step(
                10.0, 0.0, 0.0,
                cardiac_output=hemo.state.co,
                hb_g_dl=hemo.hb_conc,
                blood_volume_ml=hemo.blood_volume,
            )
            hemo.step(10.0, 0.0, 0.0, 0.0, -2.0, rs.pa_co2, rs.p_arterial_o2, ph=rs.ph)
            fb.step(
                10.0, ph=rs.ph, paco2=rs.pa_co2, resting_paco2=resp.paco2_setpoint,
                renal_function=eng.patient.renal_function,
                renal_clearance_factor=eng.patient.renal_clearance_factor,
                renal_perfusion=hemo.renal_perfusion,
                hepatic_function=eng.patient.hepatic_function,
                oxygen_supply=resp.oxygen_supply_fraction,
                epinephrine=0.0,
            )

    _step_direct(esrd, 300, infuse_bicarb=True)
    _step_direct(ctrl, 360, infuse_bicarb=False)
    advance_time(esrd, 10.0, dt=10.0, monitors=False)
    advance_time(ctrl, 10.0, dt=10.0, monitors=False)
    assert esrd.state.ph > ctrl.state.ph + 0.07
    assert esrd.state.hco3 > ctrl.state.hco3 + 9.0
    assert esrd.state.sodium > ctrl.state.sodium + 3.5
    assert abs(esrd.state.potassium - ctrl.state.potassium) < 0.25


@pytest.mark.invariant
def test_bicarbonate_flushes_gas_transport_without_next_step_snap(engine_factory, advance_time):
    """Post-fluid gas-transport refresh eliminates one-step PaCO2/HCO3/BE lag after NaHCO3."""
    eng = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=19),
        start=True,
    )
    g0 = (eng.state.pa_co2, eng.state.hco3, eng.state.base_excess)
    eng.give_sodium_bicarbonate(100.0)
    advance_time(eng, 2.0, dt=2.0, monitors=False)
    g1 = (eng.state.pa_co2, eng.state.hco3, eng.state.base_excess)
    assert g1[0] > g0[0] + 0.5
    assert g1[1] > g0[1] + 0.4
    assert g1[2] > g0[2] + 0.4
    advance_time(eng, 0.01, dt=0.01, monitors=False)
    g2 = (eng.state.pa_co2, eng.state.hco3, eng.state.base_excess)
    assert abs(g2[0] - g1[0]) < 0.05
    assert abs(g2[1] - g1[1]) < 0.05
    assert abs(g2[2] - g1[2]) < 0.05
