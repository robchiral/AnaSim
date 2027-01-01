"""Quantitative physiology tests for tension pneumothorax, massive PE, VAE, pneumoperitoneum, and cardiac tamponade."""

import copy

import pytest

from anasim.core.state import SimulationConfig
from anasim.physiology.embolism import PulmonaryEmbolismModel
from anasim.physiology.pneumoperitoneum import PneumoperitoneumModel


@pytest.mark.clinical
def test_tension_pneumothorax_ppv_pea_pcv_collapse_and_decompression(engine_factory, advance_time):
    """PPV drives rapid Ppeak+Pplat rise, PCV VT collapse, hypoxemia, and obstructive PEA reversible
    by decompression (porcine Nelson 2013)."""
    base = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1), start=True,
    )
    ppv = copy.deepcopy(base)
    ppv.set_fgf(0.8, 1.2, 0.0)
    advance_time(ppv, 30.0, dt=0.5, monitors=False)
    ctrl = copy.deepcopy(ppv)
    ppeak0, pplat0, pao2_0 = ppv.state.paw_peak, ppv.state.paw_plat, ppv.state.pao2
    ppv.start_pneumothorax(severity=1.25, initial_volume_l=0.60)

    # Early phase (~45 s): both Ppeak and Pplat climb together (narrow resistive gap) with
    # shunt hypoxemia and obstructive hypotension relative to a matched no-pneumothorax control.
    advance_time(ppv, 45.0, dt=0.5, monitors=False)
    advance_time(ctrl, 45.0, dt=0.5, monitors=False)
    assert ppv.state.paw_peak > ppeak0 + 6.0
    assert ppv.state.paw_plat > pplat0 + 6.0
    assert (ppv.state.paw_peak - ppv.state.paw_plat) < 8.0
    assert ppv.state.pao2 < pao2_0 - 30.0
    assert ppv.state.map < ctrl.state.map - 10.0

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
    pcv = copy.deepcopy(base)
    pcv.set_vent_settings(rr=12.0, vt=0.5, peep=5.0, ie="1:2", mode="PCV", p_insp=14.0)
    advance_time(pcv, 30.0, dt=0.5, monitors=False)
    vt0 = pcv.state.vt
    pcv.start_pneumothorax(severity=1.4, initial_volume_l=0.90)
    advance_time(pcv, 120.0, dt=0.5, monitors=False)
    assert pcv.state.vt < 0.35 * vt0

    # Right-lung isolation shields a right pneumothorax from positive-pressure air-leak escalation.
    iso_ptx = copy.deepcopy(base)
    two_ptx = copy.deepcopy(base)
    iso_ptx.set_lung_isolation("dlt_left", isolated_lung="right")
    iso_ptx.start_pneumothorax(severity=1.0, initial_volume_l=0.4)
    two_ptx.start_pneumothorax(severity=1.0, initial_volume_l=0.4)
    advance_time(iso_ptx, 60.0, dt=0.5, monitors=False)
    advance_time(two_ptx, 60.0, dt=0.5, monitors=False)
    assert iso_ptx.pneumothorax.total_volume_l < two_ptx.pneumothorax.total_volume_l - 0.15


@pytest.mark.clinical
def test_tension_pneumothorax_spontaneous_progression(engine_factory, advance_time):
    """Spontaneous breathing progresses slowly without immediate arrest (Roberts 2015)."""
    spont = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    spont.start_pneumothorax(severity=1.25, initial_volume_l=0.60)
    advance_time(spont, 185.0, dt=0.5, monitors=False)
    assert not spont.state.cardiac_arrest
    assert spont.pneumothorax.total_volume_l > 0.60
    assert 1.0 < spont.state.pneumothorax_pressure < 9.5
    assert spont.state.map >= 65.0


@pytest.mark.clinical
def test_pneumothorax_n2o_expansion_matches_eger_saidman_1965(engine_factory, advance_time):
    """Closed intrapleural air under ~73% N2O doubles by ~10 min and approaches 1/(1-F_A_N2O) (canine Eger and Saidman 1965)."""
    engine = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=1), start=True,
    )
    engine.give_drug_bolus("roc", 70.0)
    engine.set_drug_rate("roc", 10.0)
    engine.set_fgf(2.7, 0.0, 7.3)
    engine.set_vaporizer(1.2)
    engine.circuit.composition.fin2o = 0.73
    engine.circuit.composition.fio2 = 0.26
    engine.circuit.composition.fin2 = 0.01
    engine.pk_n2o.state.p_alv = 0.73
    engine.pk_n2o.state.p_vrg = 0.73
    engine.pneumothorax.set_closed_volume(0.30)

    advance_time(engine, 600.0, dt=5.0, monitors=False)
    vol_10m = engine.pneumothorax.total_volume_l
    assert 0.50 <= vol_10m <= 0.72  # ~2x at 10 min (Eger and Saidman 1965)

    advance_time(engine, 2100.0, dt=5.0, monitors=False)  # Total 45 min
    vol_45m = engine.pneumothorax.total_volume_l
    n2o_45m = engine.pneumothorax.n2o_volume_l
    assert 0.85 <= vol_45m <= 1.15  # ~3x at 45 min

    # Turning N2O off shrinks the pleural cavity as intrapleural N2O washes out.
    engine.set_fgf(8.0, 0.0, 0.0)
    advance_time(engine, 300.0, dt=5.0, monitors=False)
    assert engine.pneumothorax.total_volume_l < vol_45m - 0.06
    assert engine.pneumothorax.n2o_volume_l < n2o_45m - 0.06


@pytest.mark.clinical
def test_massive_pe_deadspace_etco2_drop_pvr_and_thrombolysis(engine_factory, advance_time):
    """Massive PE raises PVR, widens PaCO2-EtCO2 > 20 mmHg without bronchospastic capnogram slope
    (McIntyre and Sasahara 1971; Eriksson 1989), and responds to thrombolysis."""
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

    # Thrombolysis dissolves clot over clinical Dalla-Volta 1992 / Meneveau 1998 timescales
    # (base tau = 12 min, effective ~18-20 min under PE hypoperfusion; substantial pulmonary
    # hemodynamic recovery by 45-60 min).
    engine.give_thrombolysis()
    advance_time(engine, 2700.0, dt=2.0, monitors=False)
    assert engine.state.pe_obstruction < 0.30
    assert engine.state.etco2 > et0 - 10.0
    assert engine.state.map > map0 - 12.0


@pytest.mark.clinical
def test_massive_pe_heparin_endogenous_lysis_and_early_thrombolysis_floor(engine_factory, advance_time):
    """Therapeutic heparin halts propagation with minimal acute dissolution (Dalla-Volta 1992
    showed -0.4% Miller score at 2 h angiography on heparin alone) and slow multi-hour
    endogenous lysis, while early thrombolysis never grows clot obstruction upward."""
    hep = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1), start=True,
    )
    hep.start_pulmonary_embolism(0.55)
    advance_time(hep, 90.0, dt=1.0, monitors=False)
    ctrl = copy.deepcopy(hep)
    obs_peak = hep.state.pe_obstruction
    hep.give_drug_bolus("heparin", 7000.0)
    # Minimal acute lysis at 10 min (consistent with Dalla-Volta 1992 2 h heparin control);
    # measurable slow endogenous lysis over subsequent hours.
    advance_time(hep, 600.0, dt=5.0, monitors=False)
    assert hep.state.pe_obstruction > obs_peak - 0.02
    # Advance the multi-hour endogenous lysis tail on the coupled heparin/coagulation/PE submodels
    # after verifying 10-min full-engine wiring, then resync through one engine step.
    hep_pulm = max(0.0, hep.state.pulmonary_flow / max(1e-6, hep.hemo.base_co_l_min))
    ctrl_pulm = max(0.0, ctrl.state.pulmonary_flow / max(1e-6, ctrl.hemo.base_co_l_min))
    for _ in range(50):
        hep.coagulation.step(
            60.0, hep.pk["heparin"], hep.pk["protamine"],
            temp_c=hep.state.temp_c, ph=hep.state.ph, hematocrit=hep.state.hct,
            plasma_volume_ml=hep.hemo.fluids.active_plasma_l * 1000.0,
            blood_volume_ml=hep.hemo.blood_volume,
        )
        hep.embolism.step(
            60.0, heparin_u_ml=hep.coagulation.state.heparin_u_ml,
            circulation=1.0, pulmonary_circulation=hep_pulm,
        )
    for _ in range(60):
        ctrl.embolism.step(60.0, heparin_u_ml=0.0, circulation=1.0, pulmonary_circulation=ctrl_pulm)
    advance_time(hep, 1.0, dt=1.0, monitors=False)
    advance_time(ctrl, 1.0, dt=1.0, monitors=False)
    assert hep.state.pe_obstruction < obs_peak - 0.01
    assert hep.state.pe_obstruction < ctrl.state.pe_obstruction - 0.015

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
    ("setup_fn", "metric_idx", "min_value"),
    [
        (lambda e: e.start_pneumothorax(severity=0.9, initial_volume_l=0.4), 2, 2.0),
        (lambda e: e.start_pulmonary_embolism(0.55), 3, 0.2),
        (lambda e: e.start_venous_air_embolism(rate_ml_min=50.0, initial_bolus_ml=40.0), 4, 20.0),
    ],
    ids=["pneumothorax", "pulmonary_embolism", "venous_air_embolism"],
)
def test_pneumothorax_and_embolism_step_size_invariance(
    engine_factory, advance_time, setup_fn, metric_idx, min_value
):
    """Pneumothorax, PE, and VAE progress non-trivially and match across dt=0.1 s vs dt=0.5 s."""
    res = []
    for dt in (0.1, 0.5):
        e = engine_factory(config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=1), start=True)
        setup_fn(e)
        advance_time(e, 60.0, dt=dt, monitors=False)
        res.append((e.state.map, e.state.etco2, e.state.pneumothorax_pressure, e.state.pe_obstruction, e.state.vae_air_ml))
    a, b = res
    assert a[metric_idx] > min_value and b[metric_idx] > min_value
    assert a[0] == pytest.approx(b[0], abs=2.0)
    assert a[1] == pytest.approx(b[1], abs=1.5)
    assert a[2] == pytest.approx(b[2], abs=0.5)
    assert a[3] == pytest.approx(b[3], abs=0.02)
    assert a[4] == pytest.approx(b[4], abs=1.5)


@pytest.mark.invariant
def test_crisis_starters_reject_non_finite_inputs(engine_factory):
    """Pneumothorax and VAE starters reject non-finite volumes, and pneumothorax respects MAX_PLEURAL_VOLUME_L."""
    from anasim.physiology.pneumothorax import MAX_PLEURAL_VOLUME_L, PneumothoraxModel

    pe = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=False)
    with pytest.raises(ValueError):
        pe.start_pneumothorax(1.0, initial_volume_l=float("nan"))
    with pytest.raises(ValueError):
        pe.start_venous_air_embolism(10.0, initial_bolus_ml=float("inf"))
    with pytest.raises(ValueError):
        PneumothoraxModel(float("nan"))
    ptx = PneumothoraxModel()
    ptx.n2o_volume_l = 2.4
    ptx.start(initial_volume_l=3.0)
    assert ptx.total_volume_l <= MAX_PLEURAL_VOLUME_L + 1e-9


@pytest.mark.invariant
def test_massive_pe_obeys_lv_inflow_conservation(engine_factory, advance_time):
    """Massive PE with inotropes obeys LV inflow mass conservation."""
    pe = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    pe.start_pulmonary_embolism(0.80)
    pe.set_drug_rate("epi", 12.0)
    pe.set_drug_rate("dobu", 10.0)
    advance_time(pe, 120.0, dt=1.0, monitors=False)
    assert pe.hemo._last_lv_inflow > 0.2
    assert pe.state.co <= 1.15 * pe.hemo._last_lv_inflow


@pytest.mark.invariant
def test_non_heparin_protamine_act_does_not_drive_pe_lysis(engine_factory, advance_time):
    """Non-heparin ACT prolongation from excess protamine does not drive therapeutic PE clot lysis."""
    pe_prot = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    pe_prot.start_pulmonary_embolism(0.60)
    pe_prot.give_drug_bolus("protamine", 1000.0)
    advance_time(pe_prot, 45.0, dt=1.0, monitors=False)
    assert pe_prot.state.act_s > 155.0 and pe_prot.state.heparin_u_ml == 0.0
    advance_time(pe_prot, 135.0, dt=1.0, monitors=False)
    assert pe_prot.embolism.pe_target_obstruction == pytest.approx(0.60, abs=1e-6)


@pytest.mark.invariant
def test_large_pneumothorax_rebases_without_paw_spike(engine_factory, advance_time):
    """Instantaneous large pneumothorax rebases resp_mech without an unphysical paw_peak spike."""
    ptx = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.1, rng_seed=1), start=True)
    advance_time(ptx, 10.0, dt=0.1, monitors=False)
    base_paw = ptx.state.paw_peak
    ptx.start_pneumothorax(1.0, initial_volume_l=2.0)
    advance_time(ptx, 0.1, dt=0.1, monitors=False)
    assert ptx.state.paw_peak < 80.0
    advance_time(ptx, 5.0, dt=0.1, monitors=False)
    assert base_paw + 2.0 < ptx.state.paw_peak < 80.0


@pytest.mark.invariant
@pytest.mark.parametrize(
    ("configure_fn", "severity", "initial_vol", "duration_s", "max_self_gain", "min_ppv_gap"),
    [
        (
            lambda e: e.set_vent_settings(rr=0.0, vt=0.5, peep=0.0, ie="1:2", mode="CPAP"),
            1.25, 0.30, 30.0, 0.02, 0.10,
        ),
        (
            lambda e: e.set_airway_obstruction(1.0),
            1.0, 0.40, 30.0, None, 0.10,
        ),
        (
            lambda e: e.set_vent_settings(rr=12.0, vt=0.5, peep=0.0, ie="1:2", mode="PCV", p_insp=0.0),
            1.0, 0.40, 10.0, 0.01, 0.05,
        ),
    ],
    ids=["zero_peep_cpap", "complete_airway_obstruction", "zero_delivery_pcv"],
)
def test_non_ppv_conditions_do_not_expand_pneumothorax_like_active_ppv(
    engine_factory, advance_time, configure_fn, severity, initial_vol, duration_s, max_self_gain, min_ppv_gap
):
    """Zero-PEEP CPAP, complete airway obstruction, and zero-delivery PCV do not pump PPV tension."""
    blocked = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=3), start=True)
    active = copy.deepcopy(blocked)
    configure_fn(blocked)
    blocked.start_pneumothorax(severity=severity, initial_volume_l=initial_vol)
    active.start_pneumothorax(severity=severity, initial_volume_l=initial_vol)
    vol0 = blocked.pneumothorax.total_volume_l
    advance_time(blocked, duration_s, dt=0.5, monitors=False)
    advance_time(active, duration_s, dt=0.5, monitors=False)
    if max_self_gain is not None:
        assert blocked.pneumothorax.total_volume_l <= vol0 + max_self_gain
    assert active.pneumothorax.total_volume_l > blocked.pneumothorax.total_volume_l + min_ppv_gap


@pytest.mark.invariant
def test_thrombolysis_requires_pulmonary_blood_flow_and_clears_systemically(engine_factory, advance_time):
    """Thrombolysis produces zero PE lysis at zero pulmonary circulation and clears systemically during prolonged arrest."""
    pe0 = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=2), start=True)
    pe0.start_pulmonary_embolism(0.65)
    advance_time(pe0, 30.0, dt=1.0, monitors=False)
    pe0.set_rhythm("VFIB")
    obs_before = pe0.embolism.pe_obstruction
    pe0.give_thrombolysis()
    advance_time(pe0, 30.0, dt=1.0, monitors=False)
    assert pe0.embolism.pe_obstruction == pytest.approx(obs_before, abs=1e-9)

    pe_part = PulmonaryEmbolismModel()
    pe_part.start_pe(0.70)
    for _ in range(120):
        pe_part.step(1.0, circulation=1.0, pulmonary_circulation=1.0)
    pe_part.give_thrombolysis(circulation=1.0, pulmonary_circulation=0.0)
    for _ in range(4500):
        pe_part.step(1.0, circulation=1.0, pulmonary_circulation=0.0)
    assert pe_part.thrombolysis_active is False
    for _ in range(1800):
        pe_part.step(1.0, circulation=1.0, pulmonary_circulation=1.0)
    assert pe_part.pe_active and pe_part.pe_obstruction > 0.55


@pytest.mark.invariant
def test_thrombolysis_makes_progress_at_small_dt():
    """Thrombolysis makes normal progress without stalling under fine step sizes (dt = 0.01 s)."""
    pe_fine = PulmonaryEmbolismModel()
    pe_fine.start_pe(0.60)
    for _ in range(1000):
        pe_fine.step(0.01)
    obs0 = pe_fine.pe_obstruction
    pe_fine.give_thrombolysis()
    for _ in range(12000):
        pe_fine.step(0.01)
    assert pe_fine.pe_obstruction < obs0 - 0.012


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
@pytest.mark.invariant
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
    assert lysed.embolism.thrombolysis_level > 0.60

    base.start_hemorrhage(300.0)
    lysed.start_hemorrhage(300.0)
    advance_time(base, 60.0, dt=1.0, monitors=False)
    advance_time(lysed, 60.0, dt=1.0, monitors=False)
    assert lysed.state.blood_out_ml > base.state.blood_out_ml * 1.35


@pytest.mark.clinical
def test_joris_1993_and_tan_1992_pneumoperitoneum_hemodynamics_and_gas_exchange(engine_factory, advance_time):
    """Joris 1993 (n=15, 14 mmHg CO2 pneumoperitoneum): MAP rises, CI falls ~15-25%, SVR and PVR
    climb, RAP and PCWP/LAP rise with intrathoracic pressure, and airway pressures increase;
    Fahy 1995: respiratory compliance falls ~25-35%; Tan 1992 / Mullett 1993: peritoneal CO2
    absorption raises venous CO2 load ~30% without raising O2 consumption; Kazama 1996 /
    Nguyen 2004: alveolar dead space widens PaCO2-EtCO2; over-insufflation (22 mmHg) compresses the IVC and lowers CO."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=2.0, rng_seed=1),
        start=True,
        age=49.0, weight=67.0, height=165.0, sex="female",
    )
    eng.set_vent_settings(mode="VCV", vt=0.50, rr=12.0, peep=5.0, ie="1:2")
    advance_time(eng, 120.0, dt=2.0, monitors=False)

    base_map = eng.state.map
    base_ci = eng.state.co / eng.patient.bsa
    base_svr = eng.state.svr
    base_pvr = eng.hemo.state.pvr
    base_rap = eng.hemo.state.rap
    base_lap = eng.hemo.state.lap
    base_comp = eng.aeration.static_compliance
    base_pplat = eng.state.paw_plat
    base_grad = eng.state.pa_co2 - eng.state.etco2
    base_vo2 = eng.resp._pulmonary_o2_uptake

    eng.start_pneumoperitoneum(14.0)
    advance_time(eng, 300.0, dt=2.0, monitors=False)
    m5_map, m5_ci = eng.state.map, eng.state.co / eng.patient.bsa
    m5_svr, m5_pvr = eng.state.svr, eng.hemo.state.pvr
    m5_rap, m5_lap = eng.hemo.state.rap, eng.hemo.state.lap
    assert m5_map > base_map + 8.0
    assert 0.70 * base_ci <= m5_ci <= 0.90 * base_ci
    assert m5_svr > base_svr * 1.30
    assert m5_pvr > base_pvr * 1.45
    assert m5_rap > base_rap + 3.5
    assert m5_lap > base_lap + 1.0
    assert 0.62 * base_comp <= eng.aeration.static_compliance <= 0.80 * base_comp
    assert eng.state.paw_plat > base_pplat + 3.0
    assert (eng.state.pa_co2 - eng.state.etco2) > base_grad + 1.5

    # Sustained CO2 absorption over 15 more min raises PaCO2 without raising metabolic O2 demand.
    paco2_5 = eng.state.pa_co2
    advance_time(eng, 900.0, dt=5.0, monitors=False)
    assert eng.state.pa_co2 > paco2_5 + 3.0
    assert eng.pneumoperitoneum.co2_absorption_for_bsa_ml_min(eng.patient.bsa) > 40.0
    assert eng.resp._pulmonary_o2_uptake <= base_vo2 * 1.05

    # Over-insufflation (22 mmHg) causes IVC compression and marked cardiac output fall.
    eng.start_pneumoperitoneum(22.0)
    advance_time(eng, 240.0, dt=2.0, monitors=False)
    assert eng.state.co / eng.patient.bsa < m5_ci * 0.82

    # Desufflation restores compliance, pressures, and CI while tissue CO2 washes out gradually.
    eng.stop_pneumoperitoneum()
    advance_time(eng, 300.0, dt=5.0, monitors=False)
    assert eng.state.pneumoperitoneum_iap == pytest.approx(0.0, abs=0.1)
    assert eng.aeration.static_compliance == pytest.approx(base_comp, rel=0.05)
    desuff_ci = eng.state.co / eng.patient.bsa
    assert desuff_ci > m5_ci * 1.10
    assert desuff_ci >= 0.92 * base_ci


@pytest.mark.clinical
def test_takata_1990_kashtan_1981_pneumoperitoneum_zone_ii_vs_zone_iii_venous_return():
    """Canine Takata 1990 / Kashtan 1981: Zone III hypervolemia preserves venous return while Zone II hypovolemia collapses it."""
    p = PneumoperitoneumModel()
    p.start(15.0)
    for _ in range(60):
        p.step(5.0)

    mcfp_z3, r_z3 = p.venous_return_effects(mcfp_mmhg=16.0, rap_tm_mmhg=12.0)
    mcfp_z2, r_z2 = p.venous_return_effects(mcfp_mmhg=6.0, rap_tm_mmhg=2.0)
    assert r_z2 > r_z3
    assert mcfp_z3 > mcfp_z2


@pytest.mark.clinical
def test_demyttenaere_2007_pneumoperitoneum_reversible_oliguria_and_vagal_bradycardia(engine_factory, advance_time):
    """15 mmHg IAP reduces renal perfusion and urine output reversibly (animal RBF and
    human/animal renal function review in Demyttenaere 2007); initial insufflation also
    triggers a calibrated transient vagal HR dip blocked by atropine."""
    p = PneumoperitoneumModel()
    p.start(15.0)
    p.step(5.0)
    assert p.vagal_hr_delta_bpm < -2.0

    for _ in range(60):
        p.step(5.0)
    assert p.renal_perfusion_factor < 0.70

    p.stop()
    for _ in range(60):
        p.step(5.0)
    assert p.renal_perfusion_factor > 0.95

    # Paired insufflation vs sham control (both unblocked and atropinized).
    base_raw = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=13), start=True)
    advance_time(base_raw, 60.0, dt=1.0, monitors=False)
    raw_sham = copy.deepcopy(base_raw)
    raw_insuff = copy.deepcopy(base_raw)
    raw_insuff.start_pneumoperitoneum(15.0)
    advance_time(raw_sham, 15.0, dt=0.5, monitors=False)
    advance_time(raw_insuff, 15.0, dt=0.5, monitors=False)
    raw_insuff_dip = raw_insuff.state.hr - raw_sham.state.hr
    assert raw_insuff_dip < -2.0

    base_atr = copy.deepcopy(base_raw)
    base_atr.give_drug_bolus("atropine", 1.0)
    advance_time(base_atr, 60.0, dt=1.0, monitors=False)
    atr_sham = copy.deepcopy(base_atr)
    atr_insuff = copy.deepcopy(base_atr)
    atr_insuff.start_pneumoperitoneum(15.0)
    advance_time(atr_sham, 15.0, dt=0.5, monitors=False)
    advance_time(atr_insuff, 15.0, dt=0.5, monitors=False)
    atr_insuff_dip = atr_insuff.state.hr - atr_sham.state.hr
    assert atr_insuff_dip > raw_insuff_dip + 1.5

    # Sustained 12 mmHg IAP (Odeberg 1994: 11-13 mmHg) under propofol TIVA stays in Zone III
    # (MAP rises, modest CO drop) while reducing urine output (Demyttenaere 2007).
    tiva_base = copy.deepcopy(base_raw)
    tiva_insuff = copy.deepcopy(base_raw)
    u_sham0 = tiva_base.state.urine_out_ml
    u_insuff0 = tiva_insuff.state.urine_out_ml
    tiva_insuff.start_pneumoperitoneum(12.0)
    advance_time(tiva_base, 900.0, dt=2.0, monitors=False)
    advance_time(tiva_insuff, 900.0, dt=2.0, monitors=False)
    assert tiva_insuff.state.map > tiva_base.state.map + 7.0
    assert tiva_insuff.state.co > 0.65 * tiva_base.state.co
    assert (tiva_insuff.state.urine_out_ml - u_insuff0) < 0.75 * (tiva_base.state.urine_out_ml - u_sham0)


@pytest.mark.invariant
def test_vae_cvp_overrides_peep_and_peep_fallback_reduces_entrainment():
    """VAE uses CVP without double-counting PEEP, and falls back to PEEP when CVP is None."""
    vae_cvp_lo = PulmonaryEmbolismModel()
    vae_cvp_hi = PulmonaryEmbolismModel()
    vae_fb_lo = PulmonaryEmbolismModel()
    vae_fb_hi = PulmonaryEmbolismModel()
    for m in (vae_cvp_lo, vae_cvp_hi, vae_fb_lo, vae_fb_hi):
        m.start_vae(rate_ml_min=30.0)
    for _ in range(20):
        vae_cvp_lo.step(1.0, cvp_mmhg=8.0, peep_cmh2o=0.0, circulation=1.0)
        vae_cvp_hi.step(1.0, cvp_mmhg=8.0, peep_cmh2o=15.0, circulation=1.0)
        vae_fb_lo.step(1.0, cvp_mmhg=None, peep_cmh2o=0.0, circulation=1.0)
        vae_fb_hi.step(1.0, cvp_mmhg=None, peep_cmh2o=15.0, circulation=1.0)
    assert vae_cvp_hi.vae_air_ml == pytest.approx(vae_cvp_lo.vae_air_ml, rel=1e-6)
    assert vae_fb_hi.vae_air_ml < vae_fb_lo.vae_air_ml * 0.90


@pytest.mark.invariant
def test_aspirate_vae_air_records_action_at_zero_recovery(engine_factory):
    """aspirate_vae_air records ACTION_EMBOLISM_TREAT even when 0 mL is recovered."""
    from anasim.core.action_log import ACTION_EMBOLISM_TREAT

    eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=85), start=True)
    assert eng.aspirate_vae_air() == 0.0
    assert any(r.action == ACTION_EMBOLISM_TREAT and r.label == "vae_aspirate" for r in eng.actions.records)


@pytest.mark.invariant
def test_pneumoperitoneum_vagal_stretch_is_dt_invariant():
    """Pneumoperitoneum vagal stretch response matches across fine and coarse step sizes."""
    p_fine = PneumoperitoneumModel()
    p_coarse = PneumoperitoneumModel()
    p_fine.start(15.0)
    p_coarse.start(15.0)
    for _ in range(20):
        p_fine.step(0.5)
    p_coarse.step(10.0)
    assert p_fine.vagal_hr_delta_bpm < -1.0
    assert p_coarse.vagal_hr_delta_bpm == pytest.approx(p_fine.vagal_hr_delta_bpm, abs=0.25)


@pytest.mark.clinical
@pytest.mark.invariant
def test_pneumoperitoneum_svr_attenuated_by_opioid_and_neuraxial_sympatholysis(engine_factory, advance_time):
    """Sympathetic blunting (opioid or neuraxial block; extending clonidine sympatholysis in
    Joris 1998 Study 2 and ketamine MAC-BAR reduction in Chen 2021) attenuates the catecholamine
    limb of pneumoperitoneum SVR rise while preserving vasopressin and mechanical components;
    stop_events resets tone."""
    sevo = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", tci_enabled=True, dt=1.0, rng_seed=1),
        start=True, age=45.0, weight=70.0, height=175.0, sex="male", surgical_site="lower_abdominal",
    )
    sevo.set_drug_rate("remi", 0.0)
    sevo.set_vaporizer(1.8)
    advance_time(sevo, 600.0, dt=2.0, monitors=False)
    remi = copy.deepcopy(sevo)
    remi.enable_tci("remi", 4.0)
    advance_time(remi, 300.0, dt=2.0, monitors=False)

    s_svr0, r_svr0 = sevo.state.svr, remi.state.svr
    sevo.start_pneumoperitoneum(14.0)
    remi.start_pneumoperitoneum(14.0)
    advance_time(sevo, 420.0, dt=2.0, monitors=False)
    advance_time(remi, 420.0, dt=2.0, monitors=False)

    sevo_pct = (sevo.state.svr - s_svr0) / s_svr0
    remi_pct = (remi.state.svr - r_svr0) / r_svr0
    assert 0.35 <= sevo_pct <= 0.85
    assert 0.20 <= remi_pct < sevo_pct - 0.08
    assert remi.pneumoperitoneum._catechol_tone < 0.50 * sevo.pneumoperitoneum._catechol_tone
    assert remi.pneumoperitoneum._humoral_tone == pytest.approx(sevo.pneumoperitoneum._humoral_tone, abs=0.05)

    sevo.stop_events()
    assert sevo.pneumoperitoneum._catechol_tone == 0.0

    # Thoracic epidural attenuates pneumoperitoneum SVR rise whereas low lumbar spinal spares it.
    low_sp = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True, surgical_site="lower_abdominal",
    )
    low_sp.set_airway_mode("ETT")
    low_sp.set_vent_power(True)
    hi_eda = copy.deepcopy(low_sp)
    low_sp.give_spinal("bupivacaine", 8.0)
    hi_eda.place_epidural(True)
    hi_eda.give_epidural_bolus("bupivacaine", 18.0, 0.5)
    for _ in range(60):
        low_sp.neuraxial.step(10.0, circulation=1.0)
        hi_eda.neuraxial.step(10.0, circulation=1.0)
    advance_time(low_sp, 60.0, dt=2.0, monitors=False)
    advance_time(hi_eda, 60.0, dt=2.0, monitors=False)
    low_svr0, hi_svr0 = low_sp.state.svr, hi_eda.state.svr
    low_sp.start_pneumoperitoneum(14.0)
    hi_eda.start_pneumoperitoneum(14.0)
    advance_time(low_sp, 300.0, dt=2.0, monitors=False)
    advance_time(hi_eda, 300.0, dt=2.0, monitors=False)
    assert low_sp.pneumoperitoneum._catechol_tone > 0.35
    assert hi_eda.pneumoperitoneum._catechol_tone < 0.50 * low_sp.pneumoperitoneum._catechol_tone
    assert (hi_eda.state.svr / hi_svr0 - 1.0) < (low_sp.state.svr / low_svr0 - 1.0) - 0.05


@pytest.mark.invariant
def test_pneumoperitoneum_svr_dt_invariance_and_zero_flow_freeze():
    """Pneumoperitoneum SVR tone is dt-invariant and freezes at zero circulation."""
    p_fine, p_coarse = PneumoperitoneumModel(), PneumoperitoneumModel()
    p_fine.start(14.0)
    p_coarse.start(14.0)
    for _ in range(3000):
        p_fine.step(0.2, sympathetic_keep=0.35)
    for _ in range(300):
        p_coarse.step(2.0, sympathetic_keep=0.35)
    assert p_fine.svr_factor > 1.15
    assert p_coarse.svr_factor == pytest.approx(p_fine.svr_factor, abs=0.005)
    h0, c0 = p_coarse._humoral_tone, p_coarse._catechol_tone
    p_coarse.step(60.0, circulation=0.0, sympathetic_keep=0.0)
    assert p_coarse._humoral_tone == h0 and p_coarse._catechol_tone == c0


@pytest.mark.clinical
def test_feneck_1992_milrinone_pvr_reduction_and_rv_septal_shift(engine_factory, advance_time):
    """Feneck 1992 (n=99, mean +/- SEM): milrinone (50 mcg/kg + 0.5 mcg/kg/min) lowers
    elevated PVR by 15-40% (14.8% at 15 min, up to 35-40% at 12 h); acute severe PVR elevation
    with high RAP induces RV overdistension and septal-shift LV filling depression."""
    base = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=2), start=True)
    eng = copy.deepcopy(base)
    eng.start_pulmonary_embolism(obstruction=0.55)
    advance_time(eng, 120.0, dt=2.0, monitors=False)
    pvr_pre = eng.hemo.state.pvr
    eng.give_drug_bolus("milri", 50.0 * eng.patient.weight)
    eng.set_drug_rate("milri", 0.5)
    advance_time(eng, 900.0, dt=5.0, monitors=False)
    pvr_post = eng.hemo.state.pvr
    drop_frac = 1.0 - pvr_post / pvr_pre
    assert 0.12 <= drop_frac <= 0.45

    # Volume loading under severe acute PE raises RAP into RV overdistension and lowers SV vs untreated control.
    eng_rv = copy.deepcopy(base)
    eng_rv.start_pulmonary_embolism(obstruction=0.72)
    advance_time(eng_rv, 120.0, dt=2.0, monitors=False)
    eng_rv_ctrl = copy.deepcopy(eng_rv)
    sv_before = eng_rv.state.sv
    eng_rv.hemo.add_volume(2000.0)
    advance_time(eng_rv, 30.0, dt=1.0, monitors=False)
    advance_time(eng_rv_ctrl, 30.0, dt=1.0, monitors=False)
    assert eng_rv.hemo.state.rap > 12.0
    assert eng_rv.state.sv < sv_before
    assert eng_rv.state.sv < eng_rv_ctrl.state.sv - 2.0


@pytest.mark.clinical
def test_jardin_1985b_and_ghignone_1984_massive_pe_inotropes_and_pressors(engine_factory, advance_time):
    """Jardin 1985b (n=9 human massive PE): dobutamine increases CO/SV and lowers PVR and RAP;
    Ghignone 1984 (canine acute PVR): norepinephrine supports MAP and CO."""
    pe_ctrl = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    pe_ctrl.start_pulmonary_embolism(0.70)
    advance_time(pe_ctrl, 120.0, dt=1.0, monitors=False)
    pe_dobu = copy.deepcopy(pe_ctrl)
    pe_ne = copy.deepcopy(pe_ctrl)
    pe_dobu.set_drug_rate("dobu", 8.0)
    pe_ne.set_drug_rate("nore", 8.0)
    for model in (pe_ctrl, pe_dobu, pe_ne):
        advance_time(model, 240.0, dt=1.0, monitors=False)
    assert pe_dobu.state.co > pe_ctrl.state.co * 1.15
    assert pe_dobu.state.sv > pe_ctrl.state.sv * 1.10
    assert pe_dobu.hemo.state.pvr < pe_ctrl.hemo.state.pvr * 0.90
    assert pe_dobu.hemo.state.rap < pe_ctrl.hemo.state.rap
    assert pe_ne.state.map > pe_ctrl.state.map + 10.0
    assert pe_ne.state.co > pe_ctrl.state.co * 1.10


@pytest.mark.invariant
def test_pe_immediate_thrombolysis_crossing_dt_invariance_bleed_tail_and_huge_dt():
    """Immediate t=0 thrombolysis crossing is dt-invariant across coarse and fine steps, small
    bleed tails flush completely without loss, and huge dt stays bounded."""
    import math

    pe_fine, pe_coarse = PulmonaryEmbolismModel(), PulmonaryEmbolismModel()
    for model in (pe_fine, pe_coarse):
        model.start_pe(0.70)
        model.give_thrombolysis()
    for _ in range(100):
        pe_fine.step(0.05, circulation=1.0)
    pe_coarse.step(5.0, circulation=1.0)
    assert pe_fine.thrombolysis_active is True and pe_coarse.thrombolysis_active is True
    assert pe_coarse.pe_obstruction == pytest.approx(pe_fine.pe_obstruction, abs=5e-4)
    assert pe_coarse._thrombolysis_bleed_level == pytest.approx(pe_fine._thrombolysis_bleed_level, abs=1e-3)

    for _ in range(550):
        pe_fine.step(0.1, circulation=1.0)
    pe_coarse.step(55.0, circulation=1.0)
    assert pe_coarse.pe_obstruction == pytest.approx(pe_fine.pe_obstruction, abs=5e-4)
    assert pe_coarse._thrombolysis_bleed_level == pytest.approx(pe_fine._thrombolysis_bleed_level, abs=1e-3)

    # Pending bleed tail crossing below 1e-4 flushes completely rather than dropping silently.
    tail_with = PulmonaryEmbolismModel()
    tail_base = PulmonaryEmbolismModel()
    tail_with._pending_thrombolysis_bleed = 1.2e-4
    tail_with._thrombolysis_bleed_level = 0.50
    tail_base._thrombolysis_bleed_level = 0.50
    tail_with.step(5.0, circulation=1.0)
    tail_base.step(5.0, circulation=1.0)
    assert tail_with._pending_thrombolysis_bleed == 0.0
    assert tail_with._thrombolysis_bleed_level > tail_base._thrombolysis_bleed_level + 1.0e-4

    # Huge dt clamps cleanly to 3600 s without spin or non-finite values.
    pe_huge, pe_3600 = PulmonaryEmbolismModel(), PulmonaryEmbolismModel()
    for model in (pe_huge, pe_3600):
        model.start_pe(0.70)
        model.give_thrombolysis()
    pe_huge.step(1e9, circulation=1.0)
    pe_3600.step(3600.0, circulation=1.0)
    assert math.isfinite(pe_huge.pe_obstruction) and math.isfinite(pe_huge._thrombolysis_bleed_level)
    assert pe_huge.pe_obstruction == pytest.approx(pe_3600.pe_obstruction, abs=1e-12)
    assert pe_huge._thrombolysis_bleed_level == pytest.approx(pe_3600._thrombolysis_bleed_level, abs=1e-12)


@pytest.mark.clinical
def test_cardiac_tamponade_pv_equalization_pulsus_and_cvp_waveform(engine_factory, advance_time):
    """Acute cardiac tamponade exhibits a J-shaped P-V curve (canine Freeman and Little 1986;
    human Shabetai 2004), Phase III CVP=LAP=IPP equalization without false pulmonary edema
    (Reddy 1990), spontaneous arterial pulsus paradoxus (Curtiss 1988), and blunted CVP y descent
    (Shabetai 2004)."""
    from anasim.monitors.cvp import cvp_pressure
    from anasim.physiology.tamponade import CardiacTamponadeModel

    # Nonlinear acute vs chronic P-V reserve and steep last-drop decompression (Freeman and Little 1986; Shabetai 2004).
    acute, chronic = CardiacTamponadeModel(bsa=1.8), CardiacTamponadeModel(bsa=1.8)
    acute.start(rate_ml_min=0.0, initial_volume_ml=240.0, chronic=False)
    chronic.start(rate_ml_min=0.0, initial_volume_ml=240.0, chronic=True)
    p_240 = acute.transpericardial_pressure_mmhg
    assert p_240 >= 18.0 and chronic.transpericardial_pressure_mmhg < 1.0
    acute.effusion_ml = 180.0
    assert acute.transpericardial_pressure_mmhg < 0.45 * p_240

    # Awake Phase III tamponade: CVP ≈ LAP ≈ IPP, low transmural LAP (no lung water), narrow PP,
    # compensatory SVR surge, and visible beat-to-beat inspiratory SBP drop on arterial trace.
    eng = engine_factory(
        age=55, weight=72.0, height=172.0, sex="male",
        config=SimulationConfig(mode="awake", dt=0.1, arterial_line_enabled=True, central_line_enabled=True, rng_seed=1),
        start=True,
    )
    eng.start_tamponade(rate_ml_min=0.0, initial_volume_ml=230.0)
    advance_time(eng, 60.0, dt=0.5, monitors=False)
    assert eng.state.pericardial_pressure_mmhg >= 13.0
    assert abs(eng.state.cvp - eng.state.lap) <= 1.5
    assert abs(eng.state.cvp - eng.state.pericardial_pressure_mmhg) <= 1.5
    assert eng.hemo._last_lap_tm <= 2.0
    assert eng.state.lung_water < 0.1
    assert eng.state.co < 3.4 and (eng.state.sbp - eng.state.dbp) < 28.0
    assert eng.state.pulsus_paradoxus_mmhg >= 15.0

    # Live 100 Hz arterial waveform displays beat-to-beat pulsus paradoxus > 12 mmHg.
    trace = []
    for _ in range(100):
        advance_time(eng, 0.1, dt=0.1, monitors=True)
        for sample in list(eng.output_buffer)[-10:]:
            trace.append(sample.art_pressure)
    peaks = [max(trace[i:i + 55]) for i in range(0, len(trace) - 55, 55)]
    assert (max(peaks) - min(peaks)) >= 12.0

    # Blunted CVP y descent with prominent x descent preserves cycle mean (absent y descent in Shabetai 2004).
    rr = 0.60
    normal_wave = [cvp_pressure(16.0, True, t, rr, rr, atrial=True) for t in [i * 0.005 for i in range(120)]]
    tamp_wave = [
        cvp_pressure(
            16.0, True, t, rr, rr, atrial=True,
            x_descent_scale=eng.tamponade.cvp_x_descent_scale,
            y_descent_scale=eng.tamponade.cvp_y_descent_scale,
        )
        for t in [i * 0.005 for i in range(120)]
    ]
    assert sum(tamp_wave) / len(tamp_wave) == pytest.approx(16.0, abs=0.4)
    assert min(tamp_wave) < min(normal_wave)  # Deeper systolic x descent


@pytest.mark.clinical
def test_cardiac_tamponade_ppv_vasodilator_collapse_ketamine_volume_and_drainage(
    engine_factory, advance_time,
):
    """Tamponade collapses under propofol+PPV+PEEP (baboon Möller 1979) with abolished arterial
    pulsus paradoxus (Massumi 1973) or vasodilators (canine Cogswell 1986), stays stable under
    spontaneous-breathing ketamine, responds to cautious volume in hypovolemic low-pressure
    tamponade (Sagristà-Sauleda 2008), and decompresses with transient rebound HTN."""
    from anasim.core.clinical_actions import check_drug_administration

    base = engine_factory(
        age=55, weight=72.0, height=172.0, sex="male",
        config=SimulationConfig(mode="awake", dt=0.5, arterial_line_enabled=True, central_line_enabled=True, rng_seed=1),
        start=True,
    )
    base.start_tamponade(rate_ml_min=0.0, initial_volume_ml=230.0)
    advance_time(base, 60.0, dt=0.5, monitors=False)

    # Safety advisories flag vasodilators and diuretics during severe tamponade.
    ntg_fb = check_drug_administration(base, "nitroglycerin", rate_per_s=1.0)
    assert ntg_fb is not None and any(item.code == "vasodilator_in_tamponade" for item in ntg_fb.all_items())
    furo_fb = check_drug_administration(base, "furosemide", amount=20.0)
    assert furo_fb is not None and any(item.code == "diuretic_in_tamponade" for item in furo_fb.all_items())

    # Spontaneous-breathing ketamine maintains MAP and CO.
    ket = copy.deepcopy(base)
    ket.give_drug_bolus("ketamine", 70.0)
    advance_time(ket, 90.0, dt=0.5, monitors=False)
    assert ket.state.map >= 65.0 and ket.state.co >= 2.4

    # Propofol + paralytic + PPV with PEEP precipitates acute obstructive collapse and blunts PPx.
    ppv = copy.deepcopy(base)
    ppv.give_drug_bolus("propofol", 150.0)
    ppv.give_drug_bolus("roc", 50.0)
    ppv.set_airway_mode("ETT")
    ppv.set_vent_settings(rr=12.0, vt=0.5, peep=8.0, ie="1:2", mode="VCV")
    ppv.set_vent_power(True)
    advance_time(ppv, 90.0, dt=0.5, monitors=False)
    assert ppv.state.map < 40.0 and ppv.state.co < 1.2
    assert ppv.state.pericardial_pressure_mmhg > base.state.pericardial_pressure_mmhg + 1.0
    assert ppv.state.pulsus_paradoxus_mmhg == 0.0

    # Vasodilator abolishes compensatory SVR surge and drops MAP sharply.
    ntg = copy.deepcopy(base)
    ntg.set_drug_rate("nitroglycerin", 100.0)
    advance_time(ntg, 90.0, dt=0.5, monitors=False)
    assert ntg.state.map < base.state.map - 20.0

    # Low-pressure hypovolemic tamponade improves after a 500 mL crystalloid bolus.
    hypo = engine_factory(
        age=55, weight=72.0, height=172.0, sex="male",
        config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True,
    )
    hypo.start_hemorrhage(750.0)
    advance_time(hypo, 60.0, dt=0.5, monitors=False)
    hypo.stop_hemorrhage()
    hypo.start_tamponade(rate_ml_min=0.0, initial_volume_ml=205.0)
    advance_time(hypo, 60.0, dt=0.5, monitors=False)
    co_pre, map_pre = hypo.state.co, hypo.state.map
    hypo.give_fluid(500.0)
    advance_time(hypo, 90.0, dt=0.5, monitors=False)
    assert hypo.state.co > co_pre * 1.12 and hypo.state.map > map_pre + 8.0

    # Pericardiocentesis immediately decompresses IPP/CVP, restores CO, clears PPx, and produces
    # transient rebound hypertension that settles as sympathetic tone washes out.
    drain = copy.deepcopy(base)
    drain.pericardiocentesis(150.0, continuous_drain=True)
    advance_time(drain, 20.0, dt=0.5, monitors=False)
    assert drain.state.pericardial_pressure_mmhg < 2.0
    assert drain.state.cvp < 9.0
    assert drain.state.co > base.state.co * 1.6
    assert drain.state.pulsus_paradoxus_mmhg == 0.0
    rebound_map = drain.state.map
    assert rebound_map > 105.0
    advance_time(drain, 240.0, dt=0.5, monitors=False)
    assert 75.0 <= drain.state.map < rebound_map - 15.0


@pytest.mark.clinical
@pytest.mark.invariant
def test_cardiac_tamponade_dt_invariance_monitor_parity_and_teardown(engine_factory, advance_time):
    """Tamponade stays dt-invariant (0.05 vs 1.0 s), monitor-parity exact, and tears down cleanly."""
    import math

    from anasim.core.runtime import step_simulation

    fine = engine_factory(config=SimulationConfig(mode="awake", dt=0.05, rng_seed=1), start=True)
    coarse = copy.deepcopy(fine)
    for eng, step_dt in ((fine, 0.05), (coarse, 1.0)):
        eng.start_tamponade(rate_ml_min=10.0, initial_volume_ml=210.0)
        advance_time(eng, 60.0, dt=step_dt, monitors=False)
    assert coarse.state.pericardial_volume_ml == pytest.approx(fine.state.pericardial_volume_ml, abs=0.5)
    assert coarse.state.pericardial_pressure_mmhg == pytest.approx(fine.state.pericardial_pressure_mmhg, abs=0.3)
    assert coarse.state.map == pytest.approx(fine.state.map, abs=1.0)

    # Full monitor stepping matches update_monitors=False on physiology fields and avoids
    # biasing cycle-averaged art_map away from state.map.
    mon_on = copy.deepcopy(fine)
    mon_off = copy.deepcopy(fine)
    art_maps: list[float] = []
    true_maps: list[float] = []
    for _ in range(200):
        step_simulation(mon_on, 0.1, update_monitors=True)
        step_simulation(mon_off, 0.1, update_monitors=False)
        if math.isfinite(mon_on.state.art_map):
            art_maps.append(mon_on.state.art_map)
            true_maps.append(mon_on.state.map)
    assert mon_on.state.map == pytest.approx(mon_off.state.map, abs=0.1)
    assert mon_on.state.pericardial_pressure_mmhg == pytest.approx(mon_off.state.pericardial_pressure_mmhg, abs=0.1)
    assert mon_on.state.pulsus_paradoxus_mmhg == pytest.approx(mon_off.state.pulsus_paradoxus_mmhg, abs=0.1)
    assert abs(sum(art_maps) / len(art_maps) - sum(true_maps) / len(true_maps)) < 1.5

    # Pulseless arrest zeroes pulsus paradoxus and suppresses dynamic echo collapse/Doppler cues.
    arrest = copy.deepcopy(fine)
    arrest.set_rhythm("VFIB")
    advance_time(arrest, 5.0, dt=0.5, monitors=False)
    assert arrest.state.pulsus_paradoxus_mmhg == 0.0
    vf_echo = arrest.perform_exam("cardiac").summary.lower()
    assert "pericardial effusion" in vf_echo
    assert "rv early diastolic collapse" not in vf_echo
    assert "mitral inflow" not in vf_echo

    # stop_events resets tamponade completely without leaked pressure or sympathetic tone.
    coarse.stop_events()
    assert not coarse.tamponade.is_present
    assert coarse.state.pericardial_volume_ml == 0.0
    assert coarse.state.pericardial_pressure_mmhg == 0.0
    assert coarse.hemo._tamponade_p_peri == 0.0
    assert coarse.hemo._tamponade_symp_tone == 0.0

    # Drainage orders report placement immediately, count only newly scheduled volume on paused
    # finite taps, avoid double-counting on repeated clicks or window conversion, and reconcile actual removal.
    from anasim.core.action_log import ACTION_PERICARDIOCENTESIS
    from anasim.scenarios.runtime import _describe
    from anasim.web import WebSession

    tap_sess = WebSession({"mode": "awake"})
    tap_sess.engine.start_tamponade(rate_ml_min=0.0, initial_volume_ml=227.0)
    r1 = tap_sess.apply_command("pericardiocentesis", {"volume_ml": 150.0, "continuous_drain": False})
    r2 = tap_sess.apply_command("pericardiocentesis", {"volume_ml": 150.0, "continuous_drain": False})
    r3 = tap_sess.apply_command("pericardiocentesis", {"volume_ml": 150.0, "continuous_drain": False})
    assert "150 mL" in r1["procedure"]["text"] and "77 mL" in r2["procedure"]["text"]
    assert "no additional" in r3["procedure"]["text"].lower()
    assert tap_sess.engine.state.pericardial_volume_ml == pytest.approx(227.0)
    taps = [r for r in tap_sess.engine.actions.records if r.action == ACTION_PERICARDIOCENTESIS]
    assert sum(r.amount for r in taps) == pytest.approx(227.0)
    assert all("drained" not in (_describe(r) or "").lower() for r in taps)
    tap_sess.engine.start()
    advance_time(tap_sess.engine, 90.0, dt=0.5, monitors=False)
    assert tap_sess.engine.tamponade.total_drained_ml == pytest.approx(227.0, abs=1.0)
    done_recs = [r for r in tap_sess.engine.actions.records if r.label == "drainage_completed"]
    assert len(done_recs) == 1 and done_recs[0].amount == pytest.approx(227.0, abs=1.0)

    # Partial tap followed by conversion to a surgical window drains the full remaining effusion without double logging.
    win_sess = WebSession({"mode": "awake"})
    win_sess.engine.start_tamponade(rate_ml_min=0.0, initial_volume_ml=227.0)
    win_sess.apply_command("pericardiocentesis", {"volume_ml": 100.0, "continuous_drain": False})
    win_sess.engine.start()
    advance_time(win_sess.engine, 10.0, dt=0.5, monitors=False)
    w1 = win_sess.apply_command("pericardial_window", {})
    w2 = win_sess.apply_command("pericardial_window", {})
    assert "created" in w1["procedure"]["text"].lower()
    assert "already open" in w2["procedure"]["text"].lower()
    advance_time(win_sess.engine, 60.0, dt=0.5, monitors=False)
    assert win_sess.engine.state.pericardial_volume_ml == 0.0
    assert win_sess.engine.tamponade.total_drained_ml == pytest.approx(227.0, abs=1.0)

    # Positive pleural transmission ramps smoothly from p_tperi=0, arrest halts effusion/symp ramp,
    # and severe AS resting LAP blunts pulsus paradoxus.
    from anasim.physiology.tamponade import CardiacTamponadeModel

    tm = CardiacTamponadeModel()
    assert tm._transmit_pleural(8.0, 0.0) == 0.0
    assert tm._transmit_pleural(8.0, 1e-4) < 0.01
    assert tm._transmit_pleural(8.0, 10.0) == pytest.approx(20.0, abs=0.05)

    # Graded PEEP pleural-to-pericardial transmission (human Smiseth 1996; canine Kingma 1987; baboon Möller 1979):
    # sub-critical effusion unloads P_tperi under sustained PEEP (net slope ~0.40-0.72), whereas
    # tense fluid tamponade transmits a larger fraction (>0.65) and zero effusion stays 0.
    tm_mod = CardiacTamponadeModel()
    tm_mod.start(rate_ml_min=0.0, initial_volume_ml=165.0)
    tm_mod.step(1.0, pit_inst=-2.0, pit_smooth=-2.0, pit_0=-2.0)
    p_mod_0 = tm_mod.pericardial_pressure_mmhg
    t_mod_0 = tm_mod.transpericardial_pressure_mmhg
    tm_mod.step(1.0, pit_inst=4.0, pit_smooth=4.0, pit_0=-2.0)
    slope_mod = (tm_mod.pericardial_pressure_mmhg - p_mod_0) / 6.0
    assert tm_mod.transpericardial_pressure_mmhg < t_mod_0
    assert 0.40 <= slope_mod <= 0.72

    tm_sev = CardiacTamponadeModel()
    tm_sev.start(rate_ml_min=0.0, initial_volume_ml=230.0)
    tm_sev.step(1.0, pit_inst=-2.0, pit_smooth=-2.0, pit_0=-2.0)
    p_sev_0 = tm_sev.pericardial_pressure_mmhg
    tm_sev.step(1.0, pit_inst=4.0, pit_smooth=4.0, pit_0=-2.0)
    slope_sev = (tm_sev.pericardial_pressure_mmhg - p_sev_0) / 6.0
    assert slope_sev > slope_mod

    tm.start(rate_ml_min=30.0, initial_volume_ml=160.0)
    tm.step(30.0, circulation=0.0)
    assert tm.effusion_ml == pytest.approx(160.0, abs=1e-9)
    assert tm.sympathetic_tone == pytest.approx(0.0, abs=1e-9)

    as_eng = engine_factory(
        config=SimulationConfig(mode="awake", dt=0.5, rng_seed=3),
        start=True, aortic_stenosis=True,
    )
    norm_eng = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=3), start=True)
    assert as_eng.hemo.resting_lap_mmhg > norm_eng.hemo.resting_lap_mmhg + 4.0
    for e in (as_eng, norm_eng):
        e.start_tamponade(rate_ml_min=0.0, initial_volume_ml=190.0)
        advance_time(e, 30.0, dt=0.5, monitors=False)
    assert as_eng.state.pulsus_paradoxus_mmhg < norm_eng.state.pulsus_paradoxus_mmhg

    # Single-agent etomidate preserves compensatory tamponade sympathetic vasoconstriction.
    tamp_ctrl = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=5), start=True)
    tamp_ctrl.start_tamponade(rate_ml_min=0.0, initial_volume_ml=190.0)
    advance_time(tamp_ctrl, 60.0, dt=1.0, monitors=False)
    tamp_etom = copy.deepcopy(tamp_ctrl)
    tamp_etom.give_drug_bolus("etomidate", 20.0)
    advance_time(tamp_ctrl, 60.0, dt=1.0, monitors=False)
    advance_time(tamp_etom, 60.0, dt=1.0, monitors=False)
    assert tamp_etom.state.map >= tamp_ctrl.state.map - 5.0


@pytest.mark.invariant
def test_ptx_closed_circuit_conservation_and_tamponade_light_parity(engine_factory, advance_time):
    """Closed zero-FGF PTX depletes circle gas rather than creating gas, and tamponade light-mode
    monitoring matches full monitoring while scaling pulsus paradoxus linearly with native flow share."""
    from anasim.core.projection import reference_arterial_pressures

    # 1. Zero-FGF PTX depletes circle reservoir relative to matched control instead of creating gas.
    e_ptx = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=41), start=True)
    e_ctl = copy.deepcopy(e_ptx)
    e_ptx.set_fgf(0.0, 0.0, 0.0)
    e_ctl.set_fgf(0.0, 0.0, 0.0)
    e_ptx.start_pneumothorax(severity=1.0, initial_volume_l=0.10)
    advance_time(e_ptx, 120.0, dt=1.0, monitors=False)
    advance_time(e_ctl, 120.0, dt=1.0, monitors=False)
    assert e_ptx.circuit.reservoir_volume < e_ctl.circuit.reservoir_volume - 0.05

    # 2. step_light matches full step_monitors on tamponade + VA-ECMO native_share modulation,
    #    and partial native_share scales PPx linearly (not squared).
    t_full = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=94), start=True)
    t_full.start_tamponade(initial_volume_ml=260.0)
    t_full.start_va_ecmo(blood_flow_l_min=3.5, sweep_gas_l_min=2.5, prime_volume_ml=0.0)
    t_light = copy.deepcopy(t_full)
    advance_time(t_full, 20.0, dt=0.5, monitors=True)
    advance_time(t_light, 20.0, dt=0.5, monitors=False)
    assert abs(t_light.state.art_map - t_full.state.art_map) < 3.0

    t_lin = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=95), start=True)
    t_lin.start_tamponade(initial_volume_ml=220.0)
    t_lin.tamponade.step(10.0, pit_inst=-2.0, pit_smooth=-2.0, pit_0=-2.0, ppv_active=False, spont_effort_active=True)
    t_lin.tamponade.step(0.1, pit_inst=-4.5, pit_smooth=-2.0, pit_0=-2.0, ppv_active=False, spont_effort_active=True)
    t_lin.tamponade.update_hemodynamic_feedback(
        cvp_mmhg=16.0, rap_tm_mmhg=1.0, co_loss_frac=0.45, sbp_mmhg=95.0,
        pulsatile_ejection=True, native_flow_share=1.0,
    )
    sbp_100, _ = reference_arterial_pressures(t_lin, t_lin.hemo.state, include_tamponade=True)
    sbp_base, _ = reference_arterial_pressures(t_lin, t_lin.hemo.state, include_tamponade=False)
    t_lin.tamponade.update_hemodynamic_feedback(
        cvp_mmhg=16.0, rap_tm_mmhg=1.0, co_loss_frac=0.45, sbp_mmhg=95.0,
        pulsatile_ejection=True, native_flow_share=0.5,
    )
    t_lin.hemo.state.intrinsic_co = 0.5 * t_lin.hemo.state.co
    sbp_50, _ = reference_arterial_pressures(t_lin, t_lin.hemo.state, include_tamponade=True)
    d100 = abs(sbp_100 - sbp_base)
    d50 = abs(sbp_50 - sbp_base)
    assert d100 > 1.0 and 0.42 <= (d50 / d100) <= 0.58


@pytest.mark.invariant
def test_ptx_empty_circuit_rollback_partial_seal_and_n2o_disconnect_conservation(engine_factory, advance_time):
    """Sealed PTX cannot create pleural gas when the circle reservoir and FGF are empty,
    partial mask seal rolls back only the unbilled circuit share, and blood-borne N2O diffusion
    still proceeds independently after airway disconnection."""
    # 1. Sealed and partial-seal mask circuits with empty reservoir and zero FGF add zero PPV pleural gas.
    for airway, seal in (("ETT", 1.0), ("Mask", 0.99), ("Mask", 0.80)):
        empty = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.25, rng_seed=72), start=True)
        empty.set_airway_mode(airway)
        if airway == "Mask":
            empty.set_mask_seal(seal)
        empty.set_fgf(0.0, 0.0, 0.0)
        empty.circuit.reservoir_volume = 0.0
        empty.start_pneumothorax(severity=1.0, initial_volume_l=0.20)
        v0 = empty.pneumothorax.total_volume_l
        advance_time(empty, 0.25, dt=0.25, monitors=False)
        assert empty.pneumothorax.total_volume_l == pytest.approx(v0, abs=1e-9)

    # 2. Disconnecting from the circuit under N2O stops circuit debit while preserving N2O diffusion.
    n2o_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=73), start=True)
    n2o_eng.set_fgf(2.0, 0.0, 4.0)
    advance_time(n2o_eng, 60.0, dt=1.0, monitors=False)
    n2o_eng.start_pneumothorax(severity=1.0, initial_volume_l=0.30)
    advance_time(n2o_eng, 2.0, dt=0.5, monitors=False)
    n2o_before = n2o_eng.pneumothorax.n2o_volume_l
    n2o_eng.set_airway_mode("None")
    advance_time(n2o_eng, 10.0, dt=0.5, monitors=False)
    assert n2o_eng.pneumothorax.n2o_volume_l > n2o_before
