"""Quantitative physiology tests for tension pneumothorax, massive PE, and VAE."""

import copy

import pytest

from anasim.core.state import SimulationConfig


@pytest.mark.clinical
def test_tension_pneumothorax_ppv_vs_spontaneous_and_decompression_reverses_pea(engine_factory, advance_time):
    """PPV drives rapid Ppeak+Pplat rise, PCV VT collapse, hypoxemia, and obstructive PEA reversible by
    decompression (porcine Nelson 2013; Roberts 2015), whereas spontaneous breathing and CPAP PEEP=0 progress slowly."""
    ppv = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1), start=True,
    )
    ppv.set_fgf(0.8, 1.2, 0.0)
    advance_time(ppv, 30.0, dt=0.5, monitors=False)
    ppeak0, pplat0, map0, pao2_0 = ppv.state.paw_peak, ppv.state.paw_plat, ppv.state.map, ppv.state.pao2
    ppv.start_pneumothorax(severity=1.25, initial_volume_l=0.60)

    # Early phase (~45 s): both Ppeak and Pplat climb together (narrow resistive gap) with shunt hypoxemia.
    advance_time(ppv, 45.0, dt=0.5, monitors=False)
    assert ppv.state.paw_peak > ppeak0 + 6.0
    assert ppv.state.paw_plat > pplat0 + 6.0
    assert (ppv.state.paw_peak - ppv.state.paw_plat) < 8.0
    assert ppv.state.pao2 < pao2_0 - 30.0
    assert ppv.state.map < map0 - 15.0

    # Sustained PPV progression drives obstructive PEA cardiac arrest (Nelson 2013).
    advance_time(ppv, 140.0, dt=0.5, monitors=False)
    assert ppv.state.pneumothorax_pressure >= 14.0
    assert ppv.state.co < 0.5
    assert ppv.state.cardiac_arrest

    # Immediate needle/chest decompression rapidly reverses PEA and restores perfusion (Nelson 2013).
    ppv.decompress_pneumothorax()
    advance_time(ppv, 45.0, dt=0.5, monitors=False)
    assert ppv.state.pneumothorax_pressure < 1.0
    assert not ppv.state.cardiac_arrest
    assert ppv.state.map >= 60.0 and ppv.state.co >= 3.0

    # Under PCV, rising pleural tension collapses delivered tidal volume (Nelson 2013).
    pcv = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1), start=True,
    )
    pcv.set_vent_settings(rr=12.0, vt=0.5, peep=5.0, ie="1:2", mode="PCV", p_insp=14.0)
    advance_time(pcv, 30.0, dt=0.5, monitors=False)
    vt0 = pcv.state.vt
    pcv.start_pneumothorax(severity=1.4, initial_volume_l=0.90)
    advance_time(pcv, 120.0, dt=0.5, monitors=False)
    assert pcv.state.vt < 0.35 * vt0

    # Spontaneous breathing without PPV progresses much more slowly and avoids immediate arrest (Roberts 2015).
    spont = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    spont.start_pneumothorax(severity=1.25, initial_volume_l=0.60)
    advance_time(spont, 185.0, dt=0.5, monitors=False)
    assert not spont.state.cardiac_arrest
    assert spont.state.pneumothorax_pressure < 9.5
    assert spont.state.map >= 65.0

    # CPAP with PEEP=0 does not pump positive-pressure tension into an apneic pneumothorax.
    cpap = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1), start=True,
    )
    cpap.set_vent_settings(rr=0.0, vt=0.5, peep=0.0, ie="1:2", mode="CPAP")
    cpap.start_pneumothorax(severity=1.25, initial_volume_l=0.30)
    vol0 = cpap.pneumothorax.air_volume_l
    advance_time(cpap, 30.0, dt=0.5, monitors=False)
    assert cpap.pneumothorax.air_volume_l == pytest.approx(vol0, abs=0.02)


@pytest.mark.clinical
def test_pneumothorax_n2o_expansion_matches_eger_saidman_1965(engine_factory, advance_time):
    """Closed intrapleural air under ~73% N2O doubles by ~10 min and approaches 1/(1-F_A_N2O) (canine Eger and Saidman 1965)."""
    engine = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=1), start=True,
    )
    engine.set_fgf(0.8, 0.0, 2.2)
    engine.set_vaporizer(1.2)
    engine.circuit.composition.fin2o = 0.73
    engine.circuit.composition.fio2 = 0.26
    engine.circuit.composition.fin2 = 0.01
    engine.pk_n2o.state.p_alv = 0.73
    engine.pk_n2o.state.p_vrg = 0.73
    engine.pneumothorax.set_closed_volume(0.30)

    advance_time(engine, 600.0, dt=2.0, monitors=False)
    vol_10m = engine.pneumothorax.total_volume_l
    assert 0.50 <= vol_10m <= 0.72  # ~2x at 10 min (Eger and Saidman 1965)

    advance_time(engine, 2100.0, dt=2.0, monitors=False)  # Total 45 min
    vol_45m = engine.pneumothorax.total_volume_l
    assert 0.85 <= vol_45m <= 1.15  # ~3x at 45 min

    # Turning N2O off shrinks the pleural cavity back toward baseline air volume.
    engine.set_fgf(8.0, 0.0, 0.0)
    advance_time(engine, 1800.0, dt=2.0, monitors=False)
    assert engine.pneumothorax.total_volume_l < vol_45m - 0.35


@pytest.mark.clinical
def test_massive_pe_deadspace_etco2_drop_pvr_heparin_and_thrombolysis(engine_factory, advance_time):
    """Massive PE raises PVR, widens PaCO2-EtCO2 > 20 mmHg without bronchospastic capnogram slope
    (McIntyre and Sasahara 1971; Eriksson 1989), and responds to heparin and thrombolysis."""
    engine = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1), start=True,
    )
    engine.set_fgf(0.8, 1.2, 0.0)
    advance_time(engine, 30.0, dt=0.5, monitors=False)
    et0, map0, co0 = engine.state.etco2, engine.state.map, engine.state.co

    engine.start_pulmonary_embolism(0.62)
    advance_time(engine, 90.0, dt=0.5, monitors=False)
    gap = engine.state.pa_co2 - engine.state.etco2
    assert engine.state.etco2 < et0 - 12.0
    assert gap > 20.0  # Unconstrained parallel alveolar dead-space gradient (Eriksson 1989)
    assert engine.airway_status.capno_obstruction < 0.05  # Flat plateau, not bronchospasm
    assert engine.hemo.state.pvr > 3.5
    assert engine.state.co < 0.72 * co0
    assert engine.state.map < map0 - 18.0

    # Thrombolysis dissolves clot and restores pulmonary blood flow and EtCO2.
    engine.give_thrombolysis()
    advance_time(engine, 240.0, dt=1.0, monitors=False)
    assert engine.state.pe_obstruction < 0.25
    assert engine.state.etco2 > et0 - 8.0
    assert engine.state.map > map0 - 10.0

    # Therapeutic heparin drives slow endogenous lysis without reversing back toward baseline target.
    hep = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1), start=True,
    )
    hep.start_pulmonary_embolism(0.55)
    advance_time(hep, 90.0, dt=1.0, monitors=False)
    ctrl = copy.deepcopy(hep)
    obs_peak = hep.state.pe_obstruction
    hep.give_drug_bolus("heparin", 7000.0)
    advance_time(hep, 600.0, dt=2.0, monitors=False)
    advance_time(ctrl, 600.0, dt=2.0, monitors=False)
    assert hep.state.pe_obstruction < obs_peak - 0.008
    assert hep.state.pe_obstruction < ctrl.state.pe_obstruction - 0.015

    # Early thrombolysis when obstruction is still below PE_RESIDUAL_AFTER_LYSIS never grows clot upward.
    early = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1), start=True,
    )
    early.start_pulmonary_embolism(0.55)
    early.embolism.pe_obstruction = 0.05
    early.give_thrombolysis()
    advance_time(early, 30.0, dt=1.0, monitors=False)
    assert early.state.pe_obstruction <= 0.055


@pytest.mark.clinical
def test_vae_n2o_expansion_o2_clearance_durant_and_cvc_aspiration(engine_factory, advance_time):
    """VAE expands >2.5x under 74% N2O (rabbit Munson and Merrick 1966), clears faster on 100% O2,
    and responds to Durant positioning and CVC aspiration (Mirski 2007)."""
    o2_eng = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=1), start=True,
    )
    n2o_eng = copy.deepcopy(o2_eng)
    o2_eng.set_fgf(6.0, 0.0, 0.0)
    n2o_eng.set_fgf(0.8, 0.0, 2.2)
    n2o_eng.circuit.composition.fin2o = 0.74
    n2o_eng.circuit.composition.fio2 = 0.25
    n2o_eng.pk_n2o.state.p_alv = 0.74
    n2o_eng.pk_n2o.state.p_vrg = 0.74

    # Same 70 mL room-air bolus produces >2.5x effective volume and much worse shock/EtCO2 drop on 74% N2O.
    o2_eng.start_venous_air_embolism(rate_ml_min=0.0, initial_bolus_ml=70.0)
    o2_eng.stop_venous_air_embolism()
    n2o_eng.start_venous_air_embolism(rate_ml_min=0.0, initial_bolus_ml=70.0)
    n2o_eng.stop_venous_air_embolism()
    advance_time(o2_eng, 45.0, dt=0.5, monitors=False)
    advance_time(n2o_eng, 45.0, dt=0.5, monitors=False)
    assert n2o_eng.embolism.vae_n2o_factor > 2.5
    assert n2o_eng.state.etco2 < o2_eng.state.etco2 - 6.0
    assert n2o_eng.state.map < o2_eng.state.map - 10.0

    # Durant left-lateral position reduces effective RVOT obstruction; CVC aspiration removes ~45% air.
    obs_supine = n2o_eng.embolism.vae_obstruction
    n2o_eng.set_position("left_lateral")
    advance_time(n2o_eng, 2.0, dt=0.5, monitors=False)
    assert n2o_eng.embolism.vae_obstruction < obs_supine
    air_before = n2o_eng.state.vae_air_ml
    removed = n2o_eng.aspirate_vae_air()
    assert removed == pytest.approx(0.45 * air_before, rel=0.05)
    # Rapid repeat aspiration cannot evacuate distal pulmonary microvascular air (Mirski 2007).
    assert n2o_eng.aspirate_vae_air() == 0.0

    # 100% O2 washes out residual nitrogen markedly faster than room air (Mirski 2007).
    air_hi = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    air_lo = copy.deepcopy(air_hi)
    air_hi.set_fgf(8.0, 0.0, 0.0)
    air_hi.circuit.composition.fio2 = 1.0
    air_hi.circuit.composition.fin2 = 0.0
    air_lo.set_fgf(0.0, 8.0, 0.0)
    air_lo.circuit.composition.fio2 = 0.21
    air_lo.circuit.composition.fin2 = 0.79
    for eng in (air_hi, air_lo):
        advance_time(eng, 60.0, dt=1.0, monitors=False)
        eng.start_venous_air_embolism(rate_ml_min=0.0, initial_bolus_ml=80.0)
        eng.stop_venous_air_embolism()
        advance_time(eng, 300.0, dt=1.0, monitors=False)
    assert air_hi.state.vae_air_ml < 0.70 * air_lo.state.vae_air_ml


@pytest.mark.invariant
@pytest.mark.parametrize(
    "setup_fn",
    [
        lambda e: e.start_pneumothorax(severity=0.9, initial_volume_l=0.4),
        lambda e: e.start_pulmonary_embolism(0.55),
        lambda e: e.start_venous_air_embolism(rate_ml_min=50.0, initial_bolus_ml=40.0),
    ],
    ids=["pneumothorax", "pulmonary_embolism", "venous_air_embolism"],
)
def test_pneumothorax_and_embolism_step_size_invariance(engine_factory, advance_time, setup_fn):
    """Pneumothorax, PE, and VAE produce matching state at dt=0.1 s vs dt=0.5 s."""
    res = []
    for dt in (0.1, 0.5):
        e = engine_factory(config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=1), start=True)
        setup_fn(e)
        advance_time(e, 60.0, dt=dt, monitors=False)
        res.append((e.state.map, e.state.etco2, e.state.pneumothorax_pressure, e.state.pe_obstruction, e.state.vae_air_ml))
    a, b = res
    assert a[0] == pytest.approx(b[0], abs=2.0)
    assert a[1] == pytest.approx(b[1], abs=1.5)
    assert a[2] == pytest.approx(b[2], abs=0.5)
    assert a[3] == pytest.approx(b[3], abs=0.02)
    assert a[4] == pytest.approx(b[4], abs=1.5)


@pytest.mark.invariant
def test_massive_pe_obeys_lv_inflow_conservation_and_crisis_input_validation(engine_factory, advance_time):
    """Massive PE with inotropes obeys LV inflow mass conservation, and crisis starters reject non-finite inputs."""
    pe = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    with pytest.raises(ValueError):
        pe.start_pneumothorax(1.0, initial_volume_l=float("nan"))
    with pytest.raises(ValueError):
        pe.start_venous_air_embolism(10.0, initial_bolus_ml=float("inf"))

    pe.start_pulmonary_embolism(0.80)
    pe.set_drug_rate("epi", 12.0)
    pe.set_drug_rate("dobu", 10.0)
    advance_time(pe, 120.0, dt=1.0, monitors=False)
    assert pe.state.co <= 1.15 * max(0.2, pe.hemo._last_lv_inflow)

    # Non-heparin ACT prolongation (excess protamine) must not drive therapeutic PE clot lysis.
    pe_prot = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    pe_prot.start_pulmonary_embolism(0.60)
    pe_prot.give_drug_bolus("protamine", 300.0)
    advance_time(pe_prot, 180.0, dt=1.0, monitors=False)
    assert pe_prot.state.act_s > 155.0 and pe_prot.state.heparin_u_ml == 0.0
    assert pe_prot.embolism.pe_target_obstruction == pytest.approx(0.60, abs=1e-6)


@pytest.mark.invariant
def test_pneumothorax_rebase_and_airway_obstruction_gate(engine_factory, advance_time):
    """Instantaneous large pneumothorax rebases resp_mech without an unphysical paw_peak spike,
    and complete airway obstruction prevents ventilator Paw from inflating a tension pneumothorax."""
    ptx = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.1, rng_seed=1), start=True)
    advance_time(ptx, 10.0, dt=0.1, monitors=False)
    base_paw = ptx.state.paw_peak
    ptx.start_pneumothorax(1.0, initial_volume_l=2.0)
    advance_time(ptx, 0.1, dt=0.1, monitors=False)
    assert ptx.state.paw_peak < 80.0
    advance_time(ptx, 5.0, dt=0.1, monitors=False)
    assert base_paw + 2.0 < ptx.state.paw_peak < 80.0

    ptx_obs = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=3), start=True)
    ptx_open = copy.deepcopy(ptx_obs)
    ptx_obs.set_airway_obstruction(1.0)
    ptx_obs.start_pneumothorax(1.0, initial_volume_l=0.4)
    ptx_open.start_pneumothorax(1.0, initial_volume_l=0.4)
    advance_time(ptx_obs, 30.0, dt=0.5, monitors=False)
    advance_time(ptx_open, 30.0, dt=0.5, monitors=False)
    assert ptx_obs.pneumothorax.total_volume_l < ptx_open.pneumothorax.total_volume_l - 0.10


@pytest.mark.invariant
def test_thrombolysis_pulmonary_flow_gate_and_small_dt_progress(engine_factory, advance_time):
    """Thrombolysis produces zero PE lysis at zero pulmonary circulation and makes normal
    progress without stalling under fine step sizes (dt = 0.01 s)."""
    from anasim.physiology.embolism import PulmonaryEmbolismModel

    pe0 = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=2), start=True)
    pe0.start_pulmonary_embolism(0.65)
    advance_time(pe0, 30.0, dt=1.0, monitors=False)
    pe0.set_rhythm("VFIB")
    obs_before = pe0.embolism.pe_obstruction
    pe0.give_thrombolysis()
    advance_time(pe0, 30.0, dt=1.0, monitors=False)
    assert pe0.embolism.pe_obstruction >= obs_before - 0.01

    pe_fine = PulmonaryEmbolismModel()
    pe_fine.start_pe(0.60)
    for _ in range(1000):
        pe_fine.step(0.01)
    obs0 = pe_fine.pe_obstruction
    pe_fine.give_thrombolysis()
    for _ in range(12000):
        pe_fine.step(0.01)
    assert pe_fine.pe_obstruction < obs0 - 0.05


@pytest.mark.invariant
def test_vae_air_entrainment_requires_pulmonary_blood_flow(engine_factory, advance_time):
    """Venous air embolism entrains air under normal perfusion but stalls during asystole."""
    vae_perf = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=4), start=True)
    vae_arrest = copy.deepcopy(vae_perf)

    vae_perf.start_venous_air_embolism(25.0, initial_bolus_ml=0.0)
    advance_time(vae_perf, 15.0, dt=0.5, monitors=False)
    assert vae_perf.embolism.vae_air_ml > 4.0

    vae_arrest.set_rhythm("ASYSTOLE")
    advance_time(vae_arrest, 5.0, dt=0.5, monitors=False)
    vae_arrest.start_venous_air_embolism(25.0, initial_bolus_ml=0.0)
    advance_time(vae_arrest, 15.0, dt=0.5, monitors=False)
    assert vae_arrest.embolism.vae_air_ml < 1.0


@pytest.mark.clinical
def test_pneumoperitoneum_humoral_svr_surge_gates_on_brainstem_viability(engine_factory, advance_time):
    """Pneumoperitoneum humoral SVR surge (Joris 1998; Melville 1985) gates on brainstem viability in AnaSim."""
    intact = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=3), start=True)
    bd = copy.deepcopy(intact)
    bd.cerebral.anoxic_s = 700.0
    bd.cerebral.cortical_injury = 1.0
    bd.cerebral.brainstem_injury = 1.0
    for e in (intact, bd):
        e.start_pneumoperitoneum(15.0)
        advance_time(e, 180.0, dt=1.0, monitors=False)
    assert intact.pneumoperitoneum.svr_factor > bd.pneumoperitoneum.svr_factor + 0.15


@pytest.mark.clinical
def test_marti_2015_thrombolysis_increases_surgical_bleeding(engine_factory, advance_time):
    """Marti 2015 (15 RCTs, n=2,057, major bleeding OR 2.91): PE thrombolysis increases active hemorrhage rate."""
    base = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    lysed = copy.deepcopy(base)
    lysed.start_pulmonary_embolism(0.45)
    lysed.give_thrombolysis()
    advance_time(lysed, 60.0, dt=1.0, monitors=False)
    assert lysed.embolism.thrombolysis_bleeding_multiplier > 1.40

    base.start_hemorrhage(300.0)
    lysed.start_hemorrhage(300.0)
    advance_time(base, 60.0, dt=1.0, monitors=False)
    advance_time(lysed, 60.0, dt=1.0, monitors=False)
    assert lysed.state.blood_out_ml > base.state.blood_out_ml * 1.35
