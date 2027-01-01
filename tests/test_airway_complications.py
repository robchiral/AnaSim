import copy

import pytest

from anasim.core.clinical_actions import check_airway_removal
from anasim.core.engine import SimulationEngine
from anasim.core.state import AirwayType, SimulationConfig
from anasim.patient.patient import Patient
from anasim.physiology.respiration import RespiratoryModel
from anasim.scenarios.airway import _check_esoph_removed

_PARALYZED_MASK_CACHE: dict[tuple[tuple[str, object], ...], SimulationEngine] = {}


def _induce_paralyzed_mask(engine_factory, advance_time, **patient_overrides):
    key = tuple(sorted(patient_overrides.items()))
    template = _PARALYZED_MASK_CACHE.get(key)
    if template is None:
        template = engine_factory(
            config=SimulationConfig(mode="awake", rng_seed=1), start=True, **patient_overrides,
        )
        template.set_airway_mode("Mask")
        template.set_fgf(10.0, 0.0, 0.0)
        template.set_apl_valve(20.0)
        advance_time(template, 30.0, dt=0.5, monitors=False)
        template.give_drug_bolus("fentanyl", 100.0)
        template.give_drug_bolus("propofol", 200.0)
        template.give_drug_bolus("roc", 50.0)
        template.set_drug_rate("propofol", 110.0)
        template.set_bag_mask_ventilation(True, rr=12.0, vt=0.5, p_max=20.0)
        advance_time(template, 75.0, dt=0.5, monitors=False)
        _PARALYZED_MASK_CACHE[key] = template
    return copy.deepcopy(template)


@pytest.mark.parametrize("enabled", [True, False])
def test_intubation_stimulus_triggers_laryngospasm_unless_disabled(engine_factory, advance_time, enabled):
    engine = engine_factory(start=True)
    engine.set_airway_mode("Mask")
    engine.set_auto_laryngospasm(enabled)
    engine.start_disturbance("stim_intubation_pulse")

    advance_time(engine, 2.0, dt=0.2, monitors=False)

    if not enabled:
        assert engine.state.laryngospasm < 0.01
        return
    assert engine.state.laryngospasm > 0.1
    assert engine.state.airway_obstruction >= engine.state.laryngospasm

    # Laryngoscopy ends at 40 s and the spasm resolves while the pressor
    # response continues.
    advance_time(engine, 38.0, dt=0.2, monitors=False)
    assert engine.disturbance_active
    severity_at_end = engine.state.laryngospasm
    advance_time(engine, 20.0, dt=0.2, monitors=False)
    assert engine.state.laryngospasm < severity_at_end * 0.15


def test_mask_obstruction_raises_airway_pressure_and_leaks_delivered_breaths(awake_engine, advance_time):
    """The ventilator still pushes set VT, so Ppeak rises; gas that cannot enter
    the lungs leaks at the mask, so exhaled VT and MV fall together."""
    engine = awake_engine
    engine.set_airway_mode("Mask")
    engine.set_vent_settings(rr=12, vt=0.6, peep=5.0, ie="1:2", mode="VCV", p_max=45.0)
    engine.set_vent_power(True)

    # Suppress spontaneous drive to isolate assisted ventilation.
    dose = 0.8 * engine.patient.weight
    engine.give_drug_bolus("Rocuronium", dose)
    advance_time(engine, 60.0, dt=1.0, monitors=False)

    baseline = engine.get_latest_state()

    engine.set_airway_obstruction(0.85)
    advance_time(engine, 50.0, dt=1.0, monitors=False)
    volumes = []
    for _ in range(100):
        advance_time(engine, 0.1, dt=0.1, monitors=False)
        volumes.append(engine.state.volume)

    obstructed = engine.state
    assert obstructed.paw_peak > baseline.paw_peak + 5.0
    assert obstructed.vt < baseline.vt * 0.5
    assert obstructed.mv < baseline.mv * 0.5
    assert (max(volumes) - min(volumes)) * 1000.0 < 2.0 * obstructed.vt


def test_loss_of_consciousness_collapses_unsupported_airway(engine_factory, advance_time):
    engine = engine_factory(config=SimulationConfig(tci_enabled=True), start=True)
    # Oxygen without positive pressure keeps hypoxemia from adding cerebral depression.
    engine.set_airway_mode("Mask")
    engine.set_fgf(10.0, 0.0)
    # Light unconsciousness retains respiratory effort for the assisted-breath
    # comparison below; deeper exposure can produce apnea.
    engine.enable_tci("propofol", 2.5)
    advance_time(engine, 300.0, dt=1.0, monitors=False)
    assert engine.state.loc > 0.5
    assert engine.state.airway_obstruction > 0.2
    unsupported_obstruction = engine.state.airway_obstruction

    engine.set_airway_mode("Mask")
    engine.set_vent_settings(rr=0.0, vt=0.0, peep=0.0, ie="1:2", mode="CPAP")
    engine.set_vent_power(True)
    advance_time(engine, 0.1, dt=0.1, monitors=False)
    assert engine.state.airway_obstruction > 0.2

    engine.set_vent_settings(rr=0.0, vt=0.0, peep=5.0, ie="1:2", mode="CPAP")
    advance_time(engine, 0.1, dt=0.1, monitors=False)
    assert engine.state.airway_obstruction == 0.0

    # When low-APL bag breaths alternate with spontaneous ones, the mean pressure
    # across both partially holds the airway open without switching with the type
    # of the last breath. Raising APL to 20 cmH2O adds baseline CPAP/PEEP and
    # fully relieves pharyngeal collapse.
    engine.set_vent_power(False)
    engine.set_fgf(4.0, 0.0)
    # Slow assisted breaths at low APL allow spontaneous effort without continuous CPAP.
    engine.set_bag_mask_ventilation(True, rr=6.0, vt=0.5, p_max=10.0)
    advance_time(engine, 90.0, dt=0.5, monitors=False)
    assert not engine.resp.state.apnea
    obstruction = []
    for _ in range(200):
        advance_time(engine, 0.1, dt=0.1, monitors=False)
        obstruction.append(engine.state.airway_obstruction)
    # Switching would alternate between full relief and unsupported collapse (> 0.2).
    assert 0.05 < min(obstruction) <= max(obstruction) < 0.85 * unsupported_obstruction

    engine.set_fgf(10.0, 0.0)
    engine.set_apl_valve(20.0)
    advance_time(engine, 30.0, dt=0.5, monitors=False)
    assert engine.state.peep >= 5.0
    assert engine.state.airway_obstruction == 0.0


@pytest.mark.clinical
def test_residual_and_near_recovered_block_increase_sedated_collapse_while_preserving_awake_patency(
    engine_factory, advance_time,
):
    """Herbstreit 2009 (awake volunteers): moderate awake block (TOF 40-85%) preserves
    patency, while closing-pressure reserve remains 16% below baseline at TOF 0.98.
    AnaSim models awake obstruction below TOF 10% and increased sedated collapse through TOF 0.98.
    """
    awake = engine_factory(config=SimulationConfig(mode="awake"), start=True)
    awake.set_continuous_fluid_rate(0.0)
    awake.set_airway_mode("Mask")
    assert awake.state.airway_obstruction == 0.0
    awake.give_drug_bolus("rocuronium", 0.2 * awake.patient.weight)
    advance_time(awake, 240.0, dt=2.0, monitors=False)
    assert 40.0 < awake.state.tof < 85.0
    assert awake.state.airway_obstruction == 0.0

    severe_awake = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    severe_awake.set_airway_mode("Mask")
    severe_awake.give_drug_bolus("rocuronium", 25.0)
    advance_time(severe_awake, 240.0, dt=2.0, monitors=False)
    assert severe_awake.state.tof < 10.0
    assert severe_awake.state.loc < 0.05
    assert severe_awake.state.airway_obstruction > 0.3

    control = engine_factory(config=SimulationConfig(mode="awake", tci_enabled=True), start=True)
    control.set_continuous_fluid_rate(0.0)
    control.set_airway_mode("Mask")
    # Maintain gas exchange via PSV (non-mandatory) while block recovers so CO2 narcosis does not confound collapse.
    control.set_vent_settings(mode="PSV", rr=12, vt=0.5, peep=5, ie="1:2", p_support=10.0)
    control.set_vent_power(True)
    control.enable_tci("propofol", 2.5)
    advance_time(control, 600.0, dt=2.0, monitors=False)
    blocked = copy.deepcopy(control)
    blocked.give_drug_bolus("rocuronium", 0.2 * blocked.patient.weight)
    advance_time(control, 240.0, dt=2.0, monitors=False)
    advance_time(blocked, 240.0, dt=2.0, monitors=False)

    assert control.cerebral.co2_narcosis < 0.01
    c_mid, b_mid = copy.deepcopy(control), copy.deepcopy(blocked)
    for m in (c_mid, b_mid):
        m.set_vent_power(False)
        advance_time(m, 0.1, dt=0.1, monitors=False)
    control_obstruction = c_mid.state.airway_obstruction
    assert 40.0 < b_mid.state.tof < 85.0
    assert b_mid.state.airway_obstruction > 1.4 * control_obstruction > 0.05
    b_mid.set_vent_settings(mode="CPAP", rr=0, vt=0, peep=5.0, ie="1:2")
    b_mid.set_vent_power(True)
    advance_time(b_mid, 1.0, dt=1.0, monitors=False)
    assert b_mid.state.airway_obstruction == 0.0
    b_mid.set_airway_mode("ETT")
    b_mid.set_vent_power(False)
    advance_time(b_mid, 1.0, dt=1.0, monitors=False)
    assert b_mid.state.airway_obstruction == 0.0

    # Control is already at steady-state propofol TCI; advance rocuronium washout on the plateau
    # then finish through coupled PSV steps to TOF 98%.
    roc_pk = blocked.pk["roc"]
    elapsed = 240.0
    while elapsed < 3600.0:
        if blocked.tof_pd.compute_tof_from_ce(blocked.tof_pd.ce) >= 97.4:
            break
        roc_pk.step(1.0, 0.0)
        blocked.tof_pd.step_recovery(1.0, roc_pk)
        elapsed += 1.0
    while elapsed < 3600.0:
        dt = 1.0 if blocked.state.tof >= 97.7 else 2.0
        advance_time(blocked, dt, dt=dt, monitors=False)
        elapsed += dt
        if blocked.state.tof >= 98.0:
            break
    assert 98.0 <= blocked.state.tof < 98.1
    assert blocked.cerebral.co2_narcosis < 0.01
    blocked.set_vent_power(False)
    advance_time(blocked, 0.1, dt=0.1, monitors=False)
    ratio = blocked.state.airway_obstruction / control_obstruction
    assert 1.15 < ratio < 1.25


def test_obstructed_airway_preserves_effort_without_drawing_from_circuit(awake_engine, advance_time):
    engine = awake_engine
    engine.resp.hcvr_slope_baseline = 0.0
    engine.set_airway_mode("ETT")
    engine.set_fgf(0.0, 6.0)
    advance_time(engine, 20.0, dt=0.5, monitors=False)
    baseline_effort = engine.resp_mech.effort.amplitude
    baseline_co2 = engine.resp.state.pa_co2

    engine.set_fgf(0.0, 0.0)
    engine.circuit.composition.fio2 = 0.5
    engine.circuit.composition.fin2 = 0.5
    engine.set_airway_obstruction(1.0)
    advance_time(engine, 60.0, dt=0.5, monitors=False)
    resp, effort = engine.resp.state, engine.resp_mech.effort
    assert resp.drive_central > 0.0 and resp.muscle_factor == 1.0
    assert effort.rr > 8.0 and effort.target_vt > 0.4
    # Hypoxic drive raises effort while the closed circuit remains untouched.
    assert effort.amplitude > baseline_effort * 1.1
    assert engine.state.mv < 0.01 and resp.va < 0.01
    assert engine.circuit.composition.fio2 == pytest.approx(0.5, abs=1e-8)
    assert resp.pa_co2 > baseline_co2 + 5.0

    co2_at_one_minute, saturation = resp.pa_co2, resp.sao2
    stored_carbon = engine.resp.gas_transport.co2_l
    advance_time(engine, 60.0, dt=0.5, monitors=False)
    assert resp.sao2 < saturation - 20.0
    # Desaturation changes CO2 binding, while total carbon continues to accumulate.
    assert resp.pa_co2 > co2_at_one_minute - 0.5
    assert engine.resp.gas_transport.co2_l > stored_carbon

    engine.set_airway_obstruction(0.0)
    advance_time(engine, 30.0, dt=0.5, monitors=False)
    assert engine.state.vt > 400.0 and engine.resp.state.va > 3.0
    assert engine.circuit.composition.fio2 < 0.48


@pytest.mark.clinical
def test_mask_seal_scales_ventilation_splinting_preoxygenation_and_capnography(engine_factory, advance_time):
    """Joffe 2010: at 15 cmH2O facemask PCV (PEEP 0, RR 15, I:E 1:1) in apneic
    nonparalyzed adults, a two-handed hold delivered 8.60 +/- 2.31 mL/kg PBW and
    a one-handed hold 6.80 +/- 3.10 mL/kg PBW (79%). Below 4 mL/kg PBW,
    ventilation is inadequate.
    """
    base = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="tiva", dt=0.5), start=True)
    base.give_drug_bolus("sugammadex", 4.0 * base.patient.weight)
    base.set_airway_mode("Mask")
    base.set_vent_settings(rr=15, vt=0.5, peep=0.0, ie="1:1", mode="PCV", p_insp=15.0)
    base.set_vent_power(True)

    volumes = {}
    obstructions = {}
    gases = {}
    pressures = {}
    for seal in (1.0, 0.8, 0.4, 0.2, 0.0):
        engine = copy.deepcopy(base)
        engine.set_mask_seal(seal)
        advance_time(engine, 30.0, dt=0.5, monitors=False)
        pbw = engine.patient.predicted_body_weight()
        volumes[seal] = engine.state.vt / pbw
        obstructions[seal] = engine.state.airway_obstruction
        gases[seal] = (engine.state.fio2, engine.state.display_etco2)
        pressures[seal] = engine.state.paw_peak
        assert engine.aeration.pressure_transmission == pytest.approx(seal)
        if seal == 0.4:
            engine.set_fgf(0.3, 0.0)
            advance_time(engine, 30.0, dt=0.5, monitors=False)
            assert engine.circuit.reservoir_volume < 1.5
    assert 6.3 < volumes[1.0] < 10.9
    assert volumes[0.8] == pytest.approx(0.8 * volumes[1.0], rel=0.03)
    assert 1.0 < volumes[0.4] < 4.0
    assert volumes[0.0] == 0.0
    assert pressures[0.4] < 0.5 * pressures[1.0]
    assert obstructions[1.0] == 0.0
    assert 0.1 < obstructions[0.4] < obstructions[0.0]
    # Pressurized breaths leak outward, so only circuit gas is inspired (no room-air entrainment).
    # With a very loose seal, too little exhaled gas reaches the port to clear dead space.
    assert gases[0.4][0] == pytest.approx(gases[1.0][0], abs=0.02)
    assert gases[0.8][1] > gases[1.0][1] - 2.0
    assert gases[0.2][1] < 5.0

    # Awake breathing around a loose mask preserves room-air CO2 clearance
    # and the capnogram, and stalls oxygen wash-in until the seal is tightened.
    awake = engine_factory(config=SimulationConfig(mode="awake", dt=1.0), start=True)
    awake.set_airway_mode("Mask")
    awake.set_fgf(10.0, 0.0, 0.0)
    awake.set_mask_seal(0.4)
    advance_time(awake, 180.0, dt=1.0, monitors=False)
    assert 35.0 < awake.state.et_o2 < 55.0
    assert 37.0 < awake.state.pa_co2 < 43.0
    loose_etco2, loose_fio2 = awake.state.display_etco2, awake.state.fio2
    # Bag breaths pressurize the mask, so only the breaths between them draw room air.
    awake.set_bag_mask_ventilation(True, rr=6, vt=0.5, p_max=20.0)
    advance_time(awake, 60.0, dt=1.0, monitors=False)
    assert loose_fio2 + 0.05 < awake.state.fio2 < 0.9
    awake.set_bag_mask_ventilation(False)
    awake.set_apl_valve(0.0)
    awake.set_mask_seal(1.0)
    advance_time(awake, 180.0, dt=1.0, monitors=False)
    assert awake.state.et_o2 >= 90.0
    assert loose_etco2 == pytest.approx(awake.state.display_etco2, abs=1.0)

    # At 0% mask seal, no gas crosses the Y-piece and volume-targeted modes alarm.
    awake.set_mask_seal(0.0)
    awake.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    awake.set_vent_power(True)
    advance_time(awake, 20.0, dt=0.5, monitors=True)
    assert (awake.state.paw, awake.state.flow, awake.state.volume) == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)
    assert awake.state.alarms["VTe"]["low"] and awake.state.alarms["MV"]["low"]

    for bad in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            awake.set_mask_seal(bad)
    assert awake.mask_seal == 0.0


@pytest.mark.clinical
def test_high_airway_pressure_opens_facemask_leak_above_seal_threshold(engine_factory, advance_time):
    """Bouvet 2014: facemask pressure-controlled ventilation at 20 and 25 cmH2O,
    but not at 10 or 15 cmH2O, distended the gastric antrum. AnaSim opens a
    mask leak above 20 cmH2O even with a tight seal.
    """
    base = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0), start=True)
    base.give_drug_bolus("roc", 0.8 * base.patient.weight)
    base.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV", p_max=50.0)
    base.set_vent_power(True)
    outcomes = {}
    for bronchospasm in (0.0, 1.0):
        for airway in ("ETT", "Mask"):
            engine = copy.deepcopy(base)
            engine.set_airway_mode(airway)
            engine.set_bronchospasm(bronchospasm)
            advance_time(engine, 180.0, dt=1.0, monitors=False)
            outcomes[bronchospasm, airway] = (engine.state.paw_peak, engine.state.vt, engine.state.pa_co2)

    assert outcomes[0.0, "Mask"][0] < 20.0
    assert outcomes[0.0, "Mask"][1] == pytest.approx(outcomes[0.0, "ETT"][1], rel=0.01)
    assert outcomes[1.0, "Mask"][0] > 25.0
    assert outcomes[1.0, "Mask"][1] < 0.9 * outcomes[1.0, "ETT"][1]
    assert outcomes[1.0, "Mask"][2] > outcomes[1.0, "ETT"][2] + 0.8


def test_epinephrine_and_ketamine_relieve_bronchospasm_with_beta_blocker_antagonism(engine_factory, advance_time):
    """Epinephrine (antagonized by non-selective beta blockade) and ketamine relieve bronchospasm
    without double-counting mask resistance."""
    epi_free = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    mask_bronch = copy.deepcopy(epi_free)
    mask_bronch.set_airway_mode("Mask")
    mask_bronch.set_fgf(8.0, 0.0)
    epi_blocked = copy.deepcopy(epi_free)
    epi_blocked.give_drug_bolus("labetalol", 40.0)
    for model in (epi_free, epi_blocked, mask_bronch):
        model.set_bronchospasm(0.8)
        advance_time(model, 60.0, dt=1.0, monitors=False)
    assert mask_bronch.state.va > 0.65 * epi_free.state.va
    ket_bronch = copy.deepcopy(epi_free)
    before_ket = ket_bronch.state.bronchospasm
    for model in (epi_free, epi_blocked):
        model.give_drug_bolus("epi", 20.0)
        advance_time(model, 30.0, dt=0.5, monitors=False)
    assert epi_blocked.state.bronchospasm > epi_free.state.bronchospasm + 0.10

    ket_bronch.give_drug_bolus("ketamine", 100.0)
    advance_time(ket_bronch, 60.0, dt=1.0, monitors=False)
    assert ket_bronch.state.bronchospasm < before_ket - 0.10


@pytest.mark.invariant
def test_partial_airway_patency_and_flow_limited_reopen_conserve_dry_gas_pressure(
    engine_factory, advance_time
):
    """Partial airway obstruction and flow-limited reopening conserve dry alveolar pressure and volatile agent mass."""
    engine = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    resp = engine.resp

    def _dry_pressure() -> float:
        return (
            resp.state.p_alveolar_o2
            + resp.state.p_alveolar_co2
            + resp.alveolar_fn2 * resp._atm_dry
            + (engine.pk_sevo.state.p_alv + engine.pk_n2o.state.p_alv) * resp._atm_dry
        )

    initial_dry = _dry_pressure()
    engine.give_drug_bolus("roc", 70.0)
    engine.set_vent_power(False)
    engine.set_fgf(8.0, 0.0, 0.0)
    engine.set_airway_obstruction(0.95)
    advance_time(engine, 90.0, dt=1.0, monitors=False)
    assert _dry_pressure() == pytest.approx(initial_dry, abs=2.5)

    engine.set_airway_obstruction(1.0)
    advance_time(engine, 120.0, dt=1.0, monitors=False)
    deficit_closed = resp._apneic_gas_deficit_l
    assert deficit_closed > 0.05
    engine.set_airway_obstruction(0.6)
    advance_time(engine, 30.0, dt=1.0, monitors=False)
    assert resp._apneic_gas_deficit_l < 0.2 * deficit_closed
    assert _dry_pressure() == pytest.approx(initial_dry, abs=6.0)

    sevo = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=1.0, rng_seed=1), start=True
    )
    sevo.give_drug_bolus("roc", 70.0)
    sevo.set_vent_power(False)
    sevo.set_fgf(0.0, 0.0, 0.0)
    sevo.circuit.reservoir_volume = 1.5

    def _total_sevo_stpd() -> float:
        pk = sevo.pk_sevo
        stpd = sevo.resp._btps_to_stpd
        circuit_l = (3.0 + sevo.circuit.reservoir_volume) * sevo.circuit.composition.fi_agent
        alv_l = pk.frc * pk.state.p_alv * stpd
        tissue_l = (
            pk.lambda_b_g
            * (
                pk.v_vrg * pk.lambda_t_b_vrg * pk.state.p_vrg
                + pk.v_mus * pk.lambda_t_b_mus * pk.state.p_mus
                + pk.v_fat * pk.lambda_t_b_fat * pk.state.p_fat
                + pk.v_pvf * pk.lambda_t_b_fat * pk.state.p_pvf
            )
            * stpd
        )
        return circuit_l + alv_l + tissue_l + pk.cumulative_metabolized_l * stpd

    sevo_0 = _total_sevo_stpd()
    sevo.set_airway_obstruction(1.0)
    advance_time(sevo, 90.0, dt=1.0, monitors=False)
    assert _total_sevo_stpd() == pytest.approx(sevo_0, abs=1e-3)
    sevo.set_airway_obstruction(0.6)
    advance_time(sevo, 30.0, dt=1.0, monitors=False)
    assert _total_sevo_stpd() == pytest.approx(sevo_0, abs=1e-3)


def test_psv_bronchospasm_reduces_alveolar_ventilation(engine_factory, advance_time):
    """Bronchospasm lowers alveolar ventilation during PSV."""
    psv_a = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    psv_a.set_airway_mode("ETT")
    psv_a.set_fgf(6.0, 0.0)
    psv_a.set_vent_settings(mode="PSV", rr=0, vt=0.0, peep=5.0, p_support=12.0, ie="1:2")
    psv_a.set_vent_power(True)
    advance_time(psv_a, 30.0, dt=1.0, monitors=False)
    psv_b = copy.deepcopy(psv_a)
    psv_b.set_bronchospasm(0.8)
    advance_time(psv_a, 30.0, dt=1.0, monitors=False)
    advance_time(psv_b, 30.0, dt=1.0, monitors=False)
    assert psv_b.state.va < 0.75 * psv_a.state.va


@pytest.mark.invariant
def test_near_tight_mask_empty_reservoir_does_not_bypass_starvation(engine_factory, advance_time):
    """A 99% facemask seal with an empty reservoir does not bypass starvation via room-air entrainment."""
    starved = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    starved.set_airway_mode("Mask")
    starved.set_fgf(0.0, 0.0)
    starved.circuit.reservoir_volume = 0.0
    starved.set_mask_seal(0.99)
    advance_time(starved, 10.0, dt=0.5, monitors=False)
    assert starved.state.va < 0.5


def test_succinylcholine_preserves_apneic_oxygenation(engine_factory, advance_time):
    """Succinylcholine does not seal the airway airtight during apneic oxygenation."""
    sux = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1),
        start=True, weight=115.0, height=170.0,
    )
    sux.set_airway_mode("Mask")
    sux.set_fgf(10.0, 0.0)
    advance_time(sux, 180.0, dt=1.0, monitors=False)
    sux.give_drug_bolus("propofol", 200.0)
    sux.give_drug_bolus("succinylcholine", 120.0)
    advance_time(sux, 180.0, dt=1.0, monitors=False)
    assert sux.airway_status.patency >= 0.10
    assert sux.state.sao2 > 95.0


def test_succinylcholine_laryngospasm_relief_is_dose_responsive(engine_factory, advance_time):
    """A 50 mg succinylcholine rescue bolus breaks laryngospasm faster than untreated control via central NMJ."""
    base = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    base.give_drug_bolus("propofol", 100.0)
    advance_time(base, 45.0, dt=1.0, monitors=False)
    base.laryngospasm_severity = 0.95

    times = {}
    for dose_mg in (0.0, 50.0):
        eng = copy.deepcopy(base)
        if dose_mg > 0.0:
            eng.give_drug_bolus("succinylcholine", dose_mg)
        relieved_t = None
        for t in range(1, 91):
            advance_time(eng, 1.0, dt=1.0, monitors=False)
            if eng.laryngospasm_severity < 0.25:
                relieved_t = t
                break
        times[dose_mg] = relieved_t
    assert times[50.0] is not None
    assert times[0.0] is None or times[50.0] < times[0.0]


@pytest.mark.invariant
def test_obstructed_breathing_aeration_and_oxygenation_dt_parity(engine_factory, advance_time):
    """Obstructed breathing maintains dt=0.05 vs dt=0.5 s aeration.frc and PaO2 parity."""
    obstr_pao2 = {}
    obstr_frc = {}
    for dt in (0.05, 0.5):
        obs = engine_factory(config=SimulationConfig(mode="awake", dt=dt, rng_seed=1), start=True)
        obs.set_airway_obstruction(0.85)
        advance_time(obs, 90.0, dt=dt, monitors=False)
        obstr_pao2[dt] = obs.state.pao2
        obstr_frc[dt] = obs.aeration.frc
    assert obstr_pao2[0.05] < 80.0
    assert abs(obstr_pao2[0.05] - obstr_pao2[0.5]) < 1.5
    assert abs(obstr_frc[0.05] - obstr_frc[0.5]) < 0.08


@pytest.mark.invariant
def test_dead_drive_gas_does_not_splint_obstructed_mask_airway(engine_factory, advance_time):
    """Dead ventilator drive gas does not splint an obstructed mask airway or deliver positive pressure."""
    dead_v = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    dead_v.set_ventilator_drive_gas("o2_only")
    dead_v.set_oxygen_supply_connected(False)
    dead_v.set_airway_mode("Mask")
    advance_time(dead_v, 10.0, dt=0.5, monitors=False)
    assert dead_v.state.mv < 0.5
    assert dead_v.state.paw_peak < 1.0
    assert dead_v.state.airway_obstruction > 0.30


@pytest.mark.invariant
def test_asystole_cannot_trigger_laryngospasm(engine_factory, advance_time):
    """Airway stimulation provokes laryngospasm in sinus rhythm but not in established asystole."""
    sinus = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    sinus.set_airway_mode("Mask")
    sinus.start_disturbance("stim_intubation_pulse")
    advance_time(sinus, 10.0, dt=0.2, monitors=False)
    assert sinus.laryngospasm_severity > 0.5

    arrest = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    arrest.set_airway_mode("Mask")
    arrest.set_rhythm("ASYSTOLE")
    advance_time(arrest, 30.0, dt=1.0, monitors=False)
    arrest.start_disturbance("stim_intubation_pulse")
    advance_time(arrest, 10.0, dt=0.2, monitors=False)
    assert arrest.laryngospasm_severity < 0.05


@pytest.mark.clinical
def test_propofol_rescue_breaks_laryngospasm(engine_factory, advance_time):
    """Afshan 2002 (pediatric, 0.8 mg/kg) and Nawfal and Baraka 2002 (3-case report, 0.25 mg/kg):
    propofol 0.8 mg/kg breaks Stage II laryngospasm faster than untreated control."""
    ctrl = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=7), start=True)
    ctrl.set_airway_mode("Mask")
    ctrl.pk["propofol"].state.ce = ctrl.pk["propofol"].state.ce_response = 2.2
    ctrl.pk["propofol"].state.c1 = 2.2
    ctrl.set_drug_rate("propofol", 80.0)
    ctrl.laryngospasm_severity = 0.85
    prop = copy.deepcopy(ctrl)
    prop.give_drug_bolus("propofol", round(0.8 * prop.patient.weight))
    advance_time(ctrl, 35.0, dt=0.5, monitors=False)
    advance_time(prop, 35.0, dt=0.5, monitors=False)
    assert prop.laryngospasm_severity < ctrl.laryngospasm_severity - 0.15
    assert prop.laryngospasm_severity < 0.25


@pytest.mark.invariant
def test_clear_esophageal_resets_esophageal_mechanics_and_co2(engine_factory, advance_time):
    """Clearing esophageal intubation zeros accumulated esophageal volume, PEEP, and gastric CO2."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=4), start=True)
    eng.set_esophageal_intubation(True, gastric_co2_mmhg=18.0)
    # Stop mid-inspiration so esophageal volume, PEEP, and gastric CO2 are all populated before clearing.
    advance_time(eng, 11.0, dt=0.5, monitors=False)
    assert eng.airway_crisis.esophageal_mech.volume > 0.0
    assert eng.airway_crisis.esophageal_mech.peep > 0.0
    assert eng.airway_crisis.esophageal_co2_mmhg > 0.0

    eng.set_esophageal_intubation(False)
    assert eng.airway_crisis.esophageal_mech.volume == 0.0
    assert eng.airway_crisis.esophageal_mech.peep == 0.0
    assert eng.airway_crisis.esophageal_co2_mmhg == 0.0


@pytest.mark.clinical
def test_lateral_position_halves_unsupported_pharyngeal_collapse_isono_2002(engine_factory, advance_time):
    """Isono 2002: left lateral decubitus lowers passive pharyngeal closing pressure
    ~3 cmH2O, halving unsupported sedated collapse without eliminating it."""
    supine = engine_factory(config=SimulationConfig(tci_enabled=True, rng_seed=1), start=True)
    lateral = engine_factory(
        config=SimulationConfig(tci_enabled=True, rng_seed=1), start=True, position="left_lateral",
    )
    for eng in (supine, lateral):
        eng.set_airway_mode("Mask")
        eng.set_fgf(10.0, 0.0)
        eng.enable_tci("propofol", 2.5)
    advance_time(supine, 240.0, dt=1.0, monitors=False)
    advance_time(lateral, 240.0, dt=1.0, monitors=False)
    assert supine.state.loc > 0.7 and lateral.state.loc > 0.7
    assert 0.08 < lateral.state.airway_obstruction < 0.60 * supine.state.airway_obstruction
    # Switching position dynamically updates passive pharyngeal collapse.
    supine.set_position("left_lateral")
    advance_time(supine, 1.0, dt=0.5, monitors=False)
    assert supine.state.airway_obstruction == pytest.approx(lateral.state.airway_obstruction, abs=0.03)


@pytest.mark.clinical
def test_partial_obstruction_load_compensation_hoshino_2009():
    """Hoshino 2009 Table 1: mild partial upper-airway obstruction (patency 0.80) preserves
    >85% VT and >65% VA via load compensation, whereas severe obstruction (0.20) abolishes VA."""
    base = RespiratoryModel(Patient(age=35, weight=70, height=170, sex="male"))
    mild = copy.deepcopy(base)
    severe = copy.deepcopy(base)
    s_base = base.step(0.0, ce_prop=1.5, ce_remi=0.0, airway_patency=1.0, unconscious=0.9)
    s_mild = mild.step(0.0, ce_prop=1.5, ce_remi=0.0, airway_patency=0.80, unconscious=0.9)
    s_sev = severe.step(0.0, ce_prop=1.5, ce_remi=0.0, airway_patency=0.20, unconscious=0.9)
    assert s_mild.vt > 0.88 * s_base.vt
    assert s_mild.va > 0.65 * s_base.va > 1.0
    assert s_sev.vt < 0.40 * s_base.vt
    assert s_sev.va == 0.0


@pytest.mark.clinical
@pytest.mark.parametrize("airway", ["ETT", "SGA", "FONA"])
def test_stage2_airway_removal_triggers_extubation_stimulus(engine_factory, advance_time, airway):
    """Removing an ETT (Asai 1998) or SGA (Ombaka 2019; Mathew and Mathew 2015), or
    decannulating a FONA in AnaSim, during Stage II anesthesia triggers the extubation
    airway-reflex window and raises laryngospasm risk above an unstimulated control."""
    ctrl = engine_factory(config=SimulationConfig(mode="awake", dt=0.2, rng_seed=19), start=True)
    ctrl.set_airway_mode(airway)
    ctrl.pk["propofol"].state.ce = ctrl.pk["propofol"].state.ce_response = 2.0
    ctrl.pk["propofol"].state.c1 = 2.0
    ctrl.set_drug_rate("propofol", 80.0)
    advance_time(ctrl, 2.0, dt=0.2, monitors=False)
    rem = copy.deepcopy(ctrl)
    rem.set_airway_mode("Mask")
    assert rem._extubation_stimulus_until > rem.state.time
    advance_time(ctrl, 6.0, dt=0.2, monitors=False)
    advance_time(rem, 6.0, dt=0.2, monitors=False)
    assert rem.laryngospasm_severity > ctrl.laryngospasm_severity + 0.15


@pytest.mark.clinical
def test_sga_and_opa_pressor_attenuation_and_light_plane_laryngospasm(engine_factory, advance_time):
    """Under opioid-free propofol (Hickey 1990; Wilson 1992), SGA and OPA elicit smaller, shorter
    pressor/HR surges than ETT; deep opioid-propofol TIVA blunts both (Kazama 1998a); light Stage II
    placement provokes laryngospasm (stronger for SGA than OPA; Tanaka 1999, Casati 1999), while
    aborted awake attempts elicit a brief pressor bump without glottic spasm."""
    base = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    base.set_airway_mode("Mask")
    base.set_fgf(3.0, 0.0, 6.0)
    base.give_drug_bolus("propofol", 175.0)
    advance_time(base, 90.0, dt=0.5, monitors=False)

    ctrl_cache: dict[tuple[int, float], list[tuple[float, float, float]]] = {}

    def _peak_delta(template, fn, dur=90.0):
        steps = int(dur / 0.5)
        ckey = (id(template), dur)
        ctrl_trace = ctrl_cache.get(ckey)
        if ctrl_trace is None:
            c = copy.deepcopy(template)
            ctrl_trace = []
            for _ in range(steps):
                advance_time(c, 0.5, dt=0.5, monitors=False)
                ctrl_trace.append((c.state.hr, c.state.map, c.state.bis))
            ctrl_cache[ckey] = ctrl_trace
        t = copy.deepcopy(template)
        fn(t)
        p_hr = p_map = p_bis = p_spasm = 0.0
        for c_hr, c_map, c_bis in ctrl_trace:
            advance_time(t, 0.5, dt=0.5, monitors=False)
            p_hr = max(p_hr, t.state.hr - c_hr)
            p_map = max(p_map, t.state.map - c_map)
            p_bis = max(p_bis, t.state.bis - c_bis)
            p_spasm = max(p_spasm, t.laryngospasm_severity)
        return p_hr, p_map, p_bis, p_spasm, t.state.map - ctrl_trace[-1][1]

    ett_hr, ett_map, _, _, ett_map_90 = _peak_delta(base, lambda e: e.attempt_intubation("dl"))
    sga_hr, sga_map, _, _, sga_map_90 = _peak_delta(base, lambda e: e.attempt_sga())
    opa_hr, opa_map, _, _, opa_map_90 = _peak_delta(base, lambda e: e.set_oral_airway(True))
    assert 0.35 * ett_map < sga_map < 0.65 * ett_map
    assert 8.0 < opa_map < sga_map and 8.0 < opa_hr < sga_hr < ett_hr
    assert sga_map_90 < 3.0 and opa_map_90 < 3.0 and ett_map_90 > 12.0

    # Deep opioid-propofol TIVA strongly blunts OPA and SGA pressor surges (Kazama 1998a).
    deep = engine_factory(config=SimulationConfig(mode="awake", tci_enabled=True, dt=0.5, rng_seed=1), start=True)
    deep.set_airway_mode("Mask")
    deep.set_fgf(8.0, 0.0)
    deep.set_vent_settings(rr=12, vt=0.5, peep=5, ie="1:2", mode="VCV")
    deep.set_vent_power(True)
    deep.enable_tci("propofol", 4.0)
    deep.enable_tci("remi", 4.0)
    advance_time(deep, 200.0, dt=0.5, monitors=False)
    _, deep_sga_map, _, deep_sga_spasm, _ = _peak_delta(deep, lambda e: e.attempt_sga(), dur=60.0)
    _, deep_opa_map, _, deep_opa_spasm, _ = _peak_delta(deep, lambda e: e.set_oral_airway(True), dur=60.0)
    assert deep_sga_map < 3.0 and deep_opa_map < 1.0
    assert deep_sga_spasm < 0.01 and deep_opa_spasm < 0.01

    # Light Stage II plane (propofol Ce 2.2, no opioid): SGA and OPA provoke laryngospasm and BIS arousal.
    light = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    light.set_airway_mode("Mask")
    light.set_fgf(8.0, 0.0)
    light.pk["propofol"].state.ce = light.pk["propofol"].state.ce_response = light.pk["propofol"].state.c1 = 2.2
    light.set_drug_rate("propofol", 80.0)
    advance_time(light, 0.5, dt=0.5, monitors=False)
    _, _, sga_bis, sga_spasm, _ = _peak_delta(light, lambda e: e.attempt_sga(), dur=40.0)
    _, _, opa_bis, opa_spasm, _ = _peak_delta(light, lambda e: e.set_oral_airway(True), dur=40.0)
    assert sga_spasm > 0.60 and 0.20 < opa_spasm < sga_spasm
    assert sga_bis > 3.0 and opa_bis > 2.0
    # Removing an OPA promptly stops active oropharyngeal spasm escalation compared with leaving it in.
    opa_removed = copy.deepcopy(light)
    opa_kept = copy.deepcopy(light)
    opa_removed.set_oral_airway(True)
    opa_kept.set_oral_airway(True)
    advance_time(opa_removed, 0.5, dt=0.5, monitors=False)
    advance_time(opa_kept, 0.5, dt=0.5, monitors=False)
    opa_removed.set_oral_airway(False)
    advance_time(opa_removed, 10.0, dt=0.5, monitors=False)
    advance_time(opa_kept, 10.0, dt=0.5, monitors=False)
    assert opa_removed.laryngospasm_severity < opa_kept.laryngospasm_severity - 0.10

    # Aborted awake SGA and OPA elicit a transient pressor bump without glottic laryngospasm.
    awake = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    awake.set_airway_mode("Mask")
    for fn, code in ((lambda e: e.attempt_sga(), "awake_sga"), (lambda e: e.set_oral_airway(True), "awake_opa")):
        eng = copy.deepcopy(awake)
        ctrl = copy.deepcopy(awake)
        fb = fn(eng)
        assert fb is not None and fb.blocked and fb.code == code
        advance_time(eng, 35.0, dt=0.5, monitors=False)
        advance_time(ctrl, 35.0, dt=0.5, monitors=False)
        assert eng.state.map - ctrl.state.map > 8.0
        assert eng.laryngospasm_severity == 0.0


@pytest.mark.clinical
def test_anterior_difficult_laryngoscopy_usa_or_pathway_and_trauma_escalation(engine_factory, advance_time):
    """Anterior difficult DL fails direct laryngoscopy, improves mask ventilation with OPA/2-hand (patency in Joffe 2010; seal gain calibrated in AnaSim),
    succeeds with VL+bougie, and escalates airway edema on repeated failed attempts (Apfelbaum 2022; calibrated from Mort 2004b)."""
    engine = _induce_paralyzed_mask(engine_factory, advance_time)
    engine.set_mask_seal(0.65)
    engine.set_difficult_airway("anterior_dl")
    advance_time(engine, 10.0, dt=0.5, monitors=False)

    # 1. Direct laryngoscopy fails with Cormack-Lehane Grade III view.
    fb = engine.attempt_intubation("dl")
    assert fb is not None and fb.blocked
    assert engine.state.airway_mode == AirwayType.MASK
    assert engine.state.laryngoscopy_view == "Grade III"
    assert engine.state.laryngoscopy_attempts == 1

    # 2. OPA + two-handed jaw thrust relieve obstruction and improve delivered tidal volume (Joffe 2010).
    obs_before = engine.state.airway_obstruction
    vt_before = engine.state.vt
    assert engine.set_oral_airway(True) is None
    engine.set_two_hand_mask(True)
    advance_time(engine, 15.0, dt=0.5, monitors=False)
    assert engine.state.airway_obstruction < obs_before
    assert engine.state.vt > vt_before

    # 3. Repeated futile DL attempts (>2) escalate airway trauma (calibrated from Mort 2004b) until plain VL fails,
    # while VL + bougie still succeeds.
    fb2 = engine.attempt_intubation("dl")
    fb3 = engine.attempt_intubation("dl")
    assert fb2 is not None and fb2.blocked
    assert fb3 is not None and fb3.blocked
    assert engine.airway_crisis.trauma_obstruction >= 0.35
    fb_vl = engine.attempt_intubation("vl")
    assert fb_vl is not None and fb_vl.blocked and fb_vl.code == "repeated_laryngoscopy"

    fb_bougie = engine.attempt_intubation("vl_bougie")
    assert fb_bougie is None or not fb_bougie.blocked
    assert engine.state.airway_mode == AirwayType.ETT
    assert not engine.state.esophageal_intubation
    engine.set_vent_power(True)
    advance_time(engine, 30.0, dt=0.5, monitors=False)
    assert engine.state.etco2 >= 25.0 and engine.state.sao2 >= 94.0


def test_sga_rescue_and_cico_efona_pathway(engine_factory, advance_time):
    """2nd-gen SGA rescues anterior difficult airway; severe CICO fails intubation and SGA and is rescued by eFONA."""
    sga_eng = _induce_paralyzed_mask(engine_factory, advance_time)
    sga_eng.set_difficult_airway("anterior_dl")
    fb_dl = sga_eng.attempt_intubation("dl")
    assert fb_dl is not None and fb_dl.blocked
    fb_sga = sga_eng.attempt_sga()
    assert fb_sga is None or not fb_sga.blocked
    assert sga_eng.state.airway_mode == AirwayType.SGA
    sga_eng.set_vent_power(True)
    advance_time(sga_eng, 25.0, dt=0.5, monitors=False)
    assert sga_eng.state.etco2 >= 25.0 and sga_eng.state.sao2 >= 95.0

    # Severe CICO: all supraglottic/intubation attempts fail, eFONA bypasses glottis with +3 cmH2O/(L/s) R.
    cico = _induce_paralyzed_mask(engine_factory, advance_time)
    cico.set_difficult_airway("severe_cico")
    advance_time(cico, 15.0, dt=0.5, monitors=False)
    for fb_fail in (
        cico.attempt_intubation("dl"),
        cico.attempt_intubation("vl_bougie"),
        cico.attempt_intubation("fiberoptic"),
        cico.attempt_sga(),
    ):
        assert fb_fail is not None and fb_fail.blocked
    assert cico.state.airway_obstruction >= 0.70

    r_base = cico._base_airway_resistance
    fb_fona = cico.perform_fona()
    assert fb_fona is None
    assert cico.state.airway_mode == AirwayType.FONA
    cico.set_vent_power(True)
    advance_time(cico, 30.0, dt=0.5, monitors=False)
    assert cico.state.airway_obstruction == 0.0
    assert cico.resp_mech.resistance == pytest.approx(r_base + cico.airway_tuning.fona_resistance_add, abs=0.2)
    assert cico.state.etco2 >= 25.0 and cico.state.sao2 >= 94.0


@pytest.mark.clinical
def test_esophageal_intubation_decaying_co2_low_vte_desaturation_and_puma_removal(engine_factory, advance_time):
    """Esophageal intubation shows decaying gastric CO2 after mask ventilation (0 without prior mask;
    Linko 1983, Chrimes 2022), low returned VTe (Sum-Ping 1989), progressive PaO2 loss and hypercapnia, and penalty-free removal."""
    engine = _induce_paralyzed_mask(engine_factory, advance_time)
    engine.set_bag_mask_ventilation(False)
    engine.arm_esophageal_intubation(True)
    engine.attempt_intubation("dl")
    assert engine.state.airway_mode == AirwayType.ETT
    assert engine.state.esophageal_intubation is True
    assert engine.airway_crisis.esophageal_co2_mmhg == pytest.approx(18.0, abs=0.5)

    engine.set_vent_settings(rr=12.0, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    engine.set_vent_power(True)
    paco2_start = engine.state.pa_co2

    advance_time(engine, 6.0, dt=0.5, monitors=False)
    et_b1 = engine.state.display_etco2
    assert 12.0 <= et_b1 <= 18.5
    advance_time(engine, 5.0, dt=0.5, monitors=False)
    et_b2 = engine.state.display_etco2
    assert 4.0 <= et_b2 < et_b1  # Strictly monotonic washout from breath 1 (Linko 1983; Bhavani-Shankar 1992)
    advance_time(engine, 5.0, dt=0.5, monitors=False)
    assert engine.state.display_etco2 < et_b2
    assert 0.5 < engine.state.etco2 < 12.0
    assert "FiO2" not in engine.state.alarms
    assert engine.state.fio2 > 0.85
    pao2_peak = engine.state.pao2
    advance_time(engine, 49.0, dt=0.5, monitors=False)
    assert engine.state.etco2 == 0.0
    assert engine.state.display_etco2 < 1.0
    assert engine.state.sao2 > 98.0
    assert 30.0 <= engine.state.vt <= 120.0
    assert engine.state.va == 0.0
    assert engine.state.pa_co2 > paco2_start + 3.0
    advance_time(engine, 240.0, dt=0.5, monitors=False)
    assert engine.state.pao2 < pao2_peak - 200.0
    assert engine.state.pa_co2 > paco2_start + 15.0

    # Without prior mask ventilation, esophageal placement produces 0 mmHg CO2 from breath 1 (Linko 1983).
    no_mask = engine_factory(config=SimulationConfig(mode="awake", rng_seed=2), start=True)
    no_mask.give_drug_bolus("propofol", 200.0)
    no_mask.give_drug_bolus("roc", 50.0)
    advance_time(no_mask, 60.0, dt=0.5, monitors=False)
    no_mask.arm_esophageal_intubation(True)
    no_mask.attempt_intubation("dl")
    assert no_mask.state.esophageal_intubation
    assert no_mask.airway_crisis.esophageal_co2_mmhg == 0.0

    # Direct ETT -> ETT re-intubation over an esophageal ETT clears esophageal placement for all techniques,
    # and direct VL satisfies esophageal Step 1 without deadlock.
    for tech in ("dl", "vl", "vl_bougie", "fiberoptic"):
        direct = _induce_paralyzed_mask(engine_factory, advance_time)
        direct.set_esophageal_intubation(True, gastric_co2_mmhg=18.0)
        if tech == "vl":
            assert not _check_esoph_removed(direct)[0]
        direct.attempt_intubation(tech)
        assert direct.state.airway_mode == AirwayType.ETT
        assert not direct.state.esophageal_intubation
        if tech == "vl":
            assert _check_esoph_removed(direct)[0]

    # PUMA default tube removal incurs zero safety warning even during apnea + paralysis.
    assert check_airway_removal(engine) is None
    engine.set_airway_mode("Mask")
    assert not engine.state.esophageal_intubation
    assert engine._extubation_stimulus_until == 0.0
    assert engine.laryngospasm_severity < 1e-6

    # Re-intubation under VL places tube in trachea and restores sustained EtCO2 and oxygenation.
    engine.attempt_intubation("vl")
    assert engine.state.airway_mode == AirwayType.ETT and not engine.state.esophageal_intubation
    advance_time(engine, 30.0, dt=0.5, monitors=False)
    assert engine.state.display_etco2 >= 25.0
    assert engine.state.vt >= 420.0
    assert engine.state.sao2 >= 96.0


@pytest.mark.invariant
def test_esophageal_volume_continuity_fona_exit_and_input_validation(engine_factory, advance_time):
    """Esophageal transitions preserve lung volume, eFONA avoids extubation stimulus, and NaN CO2 is rejected."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    with pytest.raises(ValueError):
        eng.set_esophageal_intubation(True, gastric_co2_mmhg=float("nan"))

    eng.set_vent_settings(mode="VCV", rr=12.0, vt=0.6, peep=12.0, ie="1:2")
    advance_time(eng, 10.0, dt=0.5, monitors=False)
    for _ in range(20):
        advance_time(eng, 0.25, dt=0.25, monitors=False)
        if eng.resp_mech.volume > 0.30:
            break
    eng.set_esophageal_intubation(True, gastric_co2_mmhg=18.0)
    advance_time(eng, 0.5, dt=0.5, monitors=False)
    vol_before_exit = eng.resp_mech.volume
    assert vol_before_exit > 0.15
    eng.set_esophageal_intubation(False)
    assert eng.resp_mech.volume == pytest.approx(vol_before_exit, abs=1e-6)

    fona = _induce_paralyzed_mask(engine_factory, advance_time)
    fona.set_esophageal_intubation(True, gastric_co2_mmhg=18.0)
    fona._extubation_stimulus_until = -1.0
    fona.perform_fona()
    assert fona._extubation_stimulus_until < 0.0


@pytest.mark.invariant
def test_mask_adjunct_relief_cleanup_and_mode_guards(engine_factory, advance_time):
    """OPA relieves sedated pharyngeal collapse on AirwayType.NONE, Mask -> ETT clears both
    mask adjuncts, and invalid airway/adjunct combinations raise ValueError."""
    opa = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    opa.give_drug_bolus("propofol", 140.0)
    advance_time(opa, 60.0, dt=0.5, monitors=False)
    obs_no_opa = opa.state.airway_obstruction
    assert opa.set_oral_airway(True) is None
    advance_time(opa, 2.0, dt=0.5, monitors=False)
    assert opa.state.airway_obstruction < obs_no_opa
    with pytest.raises(ValueError):
        opa.set_two_hand_mask(True)

    opa.set_airway_mode("Mask")
    opa.set_oral_airway(True)
    opa.set_two_hand_mask(True)
    opa.set_airway_mode("ETT")
    assert not opa.airway_crisis.oral_airway and not opa.state.oral_airway
    assert not opa.airway_crisis.two_hand_mask and not opa.state.two_hand_mask
    with pytest.raises(ValueError):
        opa.set_oral_airway(True)


@pytest.mark.invariant
def test_esophageal_intubation_keeps_pharyngeal_collapse_and_zero_initial_etco2(engine_factory, advance_time):
    """Esophageal intubation preserves upper-airway pharyngeal collapse and glottic integrity,
    and reports zero EtCO2 until at least one esophageal breath has been delivered."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=12), start=True)
    eng.set_vent_power(False)
    eng.set_esophageal_intubation(True, gastric_co2_mmhg=18.0)
    advance_time(eng, 1.0, dt=0.5, monitors=False)
    assert eng.state.etco2 == 0.0
    assert eng.aeration.glottic_intact is True
    assert eng.state.airway_obstruction > 0.25

    eng.set_vent_power(True)
    advance_time(eng, 10.0, dt=0.5, monitors=False)
    assert eng.airway_crisis.esophageal_breaths_delivered > 0
    assert eng.state.etco2 > 0.0


@pytest.mark.clinical
def test_etomidate_and_ketamine_preserve_airway_reflexes_for_sga(engine_factory, advance_time):
    """Uzun 2007 (N=50, remifentanil + propofol 2.5 vs etomidate 0.3 mg/kg): propofol suppresses
    supraglottic airway reflexes cleanly while etomidate and ketamine leave laryngeal reflexes
    reactive and provoke SGA laryngospasm."""
    def _peak_sga_spasm(drug: str, dose_mg: float, *, remi_bolus: float = 0.0) -> float:
        eng = engine_factory(
            config=SimulationConfig(mode="awake", dt=0.5, rng_seed=3),
            start=True, age=40.0, weight=70.0, height=170.0, sex="male",
        )
        if remi_bolus > 0.0:
            eng.give_drug_bolus("remi", remi_bolus)
            advance_time(eng, 30.0, dt=0.5, monitors=False)
        eng.give_drug_bolus(drug, dose_mg)
        advance_time(eng, 60.0, dt=0.5, monitors=False)
        eng.attempt_sga()
        peak = 0.0
        for _ in range(40):
            advance_time(eng, 0.5, dt=0.5, monitors=False)
            peak = max(peak, eng.laryngospasm_severity)
        return peak

    prop_spasm = _peak_sga_spasm("propofol", 175.0, remi_bolus=35.0)
    etom_spasm = _peak_sga_spasm("etomidate", 21.0, remi_bolus=35.0)
    ket_spasm = _peak_sga_spasm("ketamine", 140.0)
    assert prop_spasm < 0.15
    assert etom_spasm > 0.45
    assert ket_spasm > 0.45


@pytest.mark.clinical
@pytest.mark.invariant
def test_tracheal_extubation_sympathoadrenal_surge_and_blunting(engine_factory, advance_time):
    """Lowrie 1992, Shajar 1999, Nishina 1995, Dyson 1990, Lee 2009a: tracheal extubation elicits
    a transient MAP/HR/BIS surge blunted by remifentanil, fentanyl, and esmolol; esophageal ETT
    removal does not fire it, re-intubation clears it, and peaks stay dt-invariant."""
    base_tci = engine_factory(
        config=SimulationConfig(mode="awake", tci_enabled=True, dt=1.0, rng_seed=1),
        start=True, age=45.0, weight=70.0, height=170.0, sex="male",
    )
    base_tci.set_airway_mode("ETT")
    base_tci.set_vent_power(False)
    base_tci.enable_tci("propofol", 0.5)
    advance_time(base_tci, 240.0, dt=2.0, monitors=False)

    def _extub_peaks(*, remi_ce: float = 0.0, fent_mcg: float = 0.0, esmolol_mg: float = 0.0, dt: float = 1.0):
        eng = copy.deepcopy(base_tci)
        eng.config.dt = dt
        if remi_ce > 0.0:
            eng.enable_tci("remi", remi_ce)
            advance_time(eng, 180.0, dt=2.0, monitors=False)
        if fent_mcg > 0.0:
            eng.give_drug_bolus("fentanyl", fent_mcg)
            advance_time(eng, 180.0, dt=1.0, monitors=False)
        if esmolol_mg > 0.0:
            eng.give_drug_bolus("esmolol", esmolol_mg)
            advance_time(eng, 90.0, dt=1.0, monitors=False)
        m0, h0, b0 = eng.state.map, eng.state.hr, eng.state.bis
        eng.set_airway_mode("Mask")
        pm, ph, pb = m0, h0, b0
        for _ in range(round(120.0 / dt)):
            advance_time(eng, dt, dt=dt, monitors=False)
            pm = max(pm, eng.state.map)
            ph = max(ph, eng.state.hr)
            pb = max(pb, eng.state.bis)
        return pm - m0, ph - h0, pb - b0

    dm0, dh0, db0 = _extub_peaks()
    dm_remi, dh_remi, _ = _extub_peaks(remi_ce=1.5)
    dm_fent, dh_fent, _ = _extub_peaks(fent_mcg=140.0)
    dm_esmo, dh_esmo, _ = _extub_peaks(esmolol_mg=105.0)
    dm_fine, dh_fine, _ = _extub_peaks(dt=0.2)

    assert 12.0 <= dm0 <= 30.0 and 14.0 <= dh0 <= 26.0 and db0 >= 4.0
    assert dm_remi < 0.55 * dm0 and dh_remi < 0.45 * dh0
    assert dm_fent < 0.50 * dm0 and dh_fent < 0.40 * dh0
    assert dm_esmo < 0.60 * dm0 and dh_esmo < 0.55 * dh0
    assert abs(dm_fine - dm0) < 1.5 and abs(dh_fine - dh0) < 1.0

    esoph = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True)
    esoph.set_airway_mode("ETT")
    esoph.set_esophageal_intubation(True)
    esoph.set_airway_mode("Mask")
    assert "stim_extubation_pulse" not in esoph._airway_stimuli

    reint = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True)
    reint.set_airway_mode("ETT")
    reint.set_airway_mode("Mask")
    assert "stim_extubation_pulse" in reint._airway_stimuli
    reint.set_airway_mode("ETT")
    assert "stim_extubation_pulse" not in reint._airway_stimuli

    arrest = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    arrest.set_rhythm("VFIB")
    advance_time(arrest, 15.0, dt=1.0, monitors=False)
    arrest.set_airway_mode("Mask")
    assert "stim_extubation_pulse" not in arrest._airway_stimuli


@pytest.mark.clinical
def test_unopposed_neostigmine_m3_bronchospasm_and_bronchodilators(engine_factory, advance_time):
    """Pratt 1988 / Hazizaj and Hatija 2006 / Dhand 1996 / Silverman 2002: unopposed neostigmine
    raises airway resistance in COPD (prevented by glycopyrrolate and relieved by albuterol);
    IV MgSO4 relieves severe refractory bronchospasm while having no effect on mild bronchospasm."""
    unopposed = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1), start=True, copd_severity=0.7,
    )
    advance_time(unopposed, 30.0, dt=1.0, monitors=False)
    r0 = unopposed.resp_mech.resistance
    paired = copy.deepcopy(unopposed)
    unopposed.give_drug_bolus("neostigmine", 3.5)
    paired.give_drug_bolus("glyco", 0.7)
    paired.give_drug_bolus("neostigmine", 3.5)
    advance_time(unopposed, 300.0, dt=2.0, monitors=False)
    advance_time(paired, 300.0, dt=2.0, monitors=False)
    assert unopposed.resp_mech.resistance > r0 + 3.0
    assert paired.resp_mech.resistance < unopposed.resp_mech.resistance - 2.0

    alb = copy.deepcopy(unopposed)
    alb.give_albuterol(4.0)
    advance_time(alb, 240.0, dt=2.0, monitors=False)
    advance_time(unopposed, 240.0, dt=2.0, monitors=False)
    assert alb.resp_mech.resistance < unopposed.resp_mech.resistance - 1.0

    mild = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    severe = copy.deepcopy(mild)
    mild.set_bronchospasm(0.30)
    severe.set_bronchospasm(0.85)
    advance_time(mild, 30.0, dt=1.0, monitors=False)
    advance_time(severe, 30.0, dt=1.0, monitors=False)
    mild_b0, sev_b0 = mild.state.bronchospasm, severe.state.bronchospasm
    mild.give_magnesium_sulfate(3.0)
    severe.give_magnesium_sulfate(3.0)
    advance_time(mild, 180.0, dt=2.0, monitors=False)
    advance_time(severe, 180.0, dt=2.0, monitors=False)
    assert mild.state.bronchospasm == pytest.approx(mild_b0, abs=1e-3)
    assert severe.state.bronchospasm < sev_b0 - 0.08


@pytest.mark.invariant
@pytest.mark.parametrize(
    "setup_case",
    ["none", "unsealed", "obstructed", "apneic", "empty_bellows", "zero_vt_pcv"],
)
def test_albuterol_mdi_requires_patent_ventilated_airway(engine_factory, advance_time, setup_case):
    """MDI albuterol delivers no drug without a patent airway, tight seal, and active gas flow."""
    if setup_case == "empty_bellows":
        blocked = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
        blocked.set_airway_mode("ETT")
        blocked.set_vent_settings(mode="VCV", rr=12.0, vt=0.5, peep=0.0, ie="1:2")
        blocked.set_vent_power(True)
        blocked.set_fgf(0.0, 0.0, 0.0)
        blocked.circuit.reservoir_volume = 0.0
        advance_time(blocked, 20.0, dt=1.0, monitors=False)
        assert blocked.circuit.reservoir_volume == 0.0
        assert blocked.resp.state.va == 0.0 and blocked.state.mv == 0.0
    else:
        blocked = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
        if setup_case == "none":
            blocked.set_airway_mode("None")
        elif setup_case == "unsealed":
            blocked.set_airway_mode("Mask")
            blocked.set_mask_seal(0.0)
        elif setup_case == "obstructed":
            blocked.set_airway_obstruction(1.0)
        elif setup_case == "zero_vt_pcv":
            blocked.give_drug_bolus("roc", 100.0)
            blocked.set_vent_settings(12, 0.5, 5.0, "1:2", mode="PCV", p_insp=0.0)
            advance_time(blocked, 30.0, dt=1.0, monitors=False)
        else:
            blocked.set_vent_power(False)
            blocked.give_drug_bolus("roc", 100.0)
            advance_time(blocked, 60.0, dt=1.0, monitors=False)
    blocked.give_albuterol(8.0)
    advance_time(blocked, 30.0, dt=1.0, monitors=False)
    assert blocked.pk_albuterol.lung_depot == 0.0
    assert blocked.pk_albuterol.ce == 0.0


@pytest.mark.clinical
def test_emergence_ett_bucking_and_remifentanil_lidocaine_suppression(engine_factory, advance_time):
    """Topical lidocaine (Minogue 2004), IV lidocaine (Lee 2011), and remifentanil (Lee 2009a,
    2011): emerging intubated patients develop ETT bucking (airway resistance and sympathetic
    HR/MAP rise) suppressed by remifentanil, IV lidocaine, or extubation, while un-anesthetized
    awake ETT setup does not trigger bucking."""
    awake_setup = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    awake_setup.set_airway_mode("ETT")
    awake_setup.set_vent_power(True)
    advance_time(awake_setup, 120.0, dt=2.0, monitors=False)
    assert awake_setup._ett_bucking == 0.0

    base = engine_factory(config=SimulationConfig(mode="steady_state", tci_enabled=True, rng_seed=1), start=True)
    base.set_drug_rate("propofol", 0.0)
    base.set_drug_rate("remi", 0.0)
    if "propofol" in base.tci:
        base.disable_tci("propofol")
    if "remi" in base.tci:
        base.disable_tci("remi")
    remi = copy.deepcopy(base)
    remi.enable_tci("remi", 2.0)
    advance_time(base, 780.0, dt=2.0, monitors=False)
    lido = copy.deepcopy(base)
    lido.give_drug_bolus("lidocaine", 105.0)
    advance_time(base, 120.0, dt=2.0, monitors=False)
    advance_time(lido, 120.0, dt=2.0, monitors=False)
    advance_time(remi, 900.0, dt=2.0, monitors=False)

    assert base._ett_bucking > 0.65
    assert base.resp_mech.resistance > remi.resp_mech.resistance + 6.0
    assert base.resp_mech.resistance > lido.resp_mech.resistance + 2.0
    assert base.state.map > remi.state.map + 5.0
    assert base.state.hr > remi.state.hr + 4.0
    assert remi._ett_bucking < 0.05
    assert lido._ett_bucking < base._ett_bucking - 0.25
    r_before_extub = base.resp_mech.resistance
    base.set_airway_mode("Mask")
    assert base._ett_bucking == 0.0
    assert base.resp_mech.resistance < r_before_extub - 5.0


@pytest.mark.clinical
@pytest.mark.invariant
def test_opioid_free_propofol_maintenance_does_not_spuriously_buck(engine_factory, advance_time):
    """Surgical-depth opioid-free propofol maintenance (Sato 2005 protocol: 2.5 mg/kg +
    125 mcg/kg/min) stays free of Stage II emergence bucking while BIS remains in the surgical range."""
    maint = engine_factory(
        age=22.0,
        weight=74.0,
        height=176.0,
        sex="male",
        baseline_map=85.0,
        baseline_hr=64.0,
        config=SimulationConfig(mode="awake", dt=1.0, concomitant_opioids=False, rng_seed=1),
        start=True,
    )
    maint.infusion_rates["propofol"] = 2.5 * 74.0 / 30.0
    advance_time(maint, 30.0, dt=1.0, monitors=False)
    maint.infusion_rates["propofol"] = 0.125 * 74.0 / 60.0
    advance_time(maint, 30.0, dt=1.0, monitors=False)
    maint.set_airway_mode("ETT")
    maint.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    maint.set_vent_power(True)
    advance_time(maint, 1170.0, dt=5.0, monitors=False)
    assert maint.state.bis < 58.0
    assert maint._ett_bucking == 0.0


@pytest.mark.invariant
def test_airway_crisis_repeated_activate_esophageal_resets_mechanics():
    """Repeated activate_esophageal resets _exp_trough_vol and other esophageal mechanics state."""
    from anasim.physiology.airway_crisis import AirwayCrisisModel

    crisis = AirwayCrisisModel()
    crisis.activate_esophageal(gastric_co2_mmhg=15.0, vent_breath_count=2)
    crisis.esophageal_mech.volume = 0.35
    crisis.esophageal_mech._exp_trough_vol = 0.20
    crisis.esophageal_mech._unrefilled_absorption_l = 0.12
    crisis.esophageal_mech._prev_ee_excess_l = 0.08
    crisis.esophageal_breaths_delivered = 4

    crisis.activate_esophageal(gastric_co2_mmhg=10.0, vent_breath_count=5)
    assert crisis.esophageal_mech._exp_trough_vol is None
    assert crisis.esophageal_mech._unrefilled_absorption_l == 0.0
    assert crisis.esophageal_mech._prev_ee_excess_l is None
    assert crisis.esophageal_mech.volume == 0.0
    assert crisis.esophageal_breaths_delivered == 0
    assert crisis.esophageal_co2_mmhg == 10.0

    with pytest.raises(ValueError):
        crisis.activate_esophageal(vent_breath_count=True)


@pytest.mark.clinical
def test_right_mainstem_migration_under_pneumoperitoneum_trendelenburg_and_repositioning(
    engine_factory, advance_time,
):
    """CO2 pneumoperitoneum + Trendelenburg shortens carina-to-tip margin (Lobato 1998; Kim 2007b),
    advancing a borderline ETT into the right mainstem bronchus with rising Ppeak, unilateral shunt,
    and full reversal upon ETT withdrawal."""
    eng = engine_factory(
        age=40, weight=66.0, height=160.0, sex="female",
        config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=1),
        start=True,
    )
    eng.set_fgf(0.8, 1.8, 0.0)
    advance_time(eng, 45.0, dt=0.5, monitors=False)
    eng.one_lung.migration_sensitivity = 1.35
    eng.set_ett_depth(round(eng.one_lung.carina_neutral_cm - 0.1, 1))
    assert not eng.one_lung.is_endobronchial
    pre_ppeak = eng.state.paw_peak
    pre_sao2 = eng.state.sao2

    eng.set_position("trendelenburg")
    eng.start_pneumoperitoneum(15.0)
    advance_time(eng, 240.0, dt=0.5, monitors=False)
    assert eng.one_lung.is_endobronchial
    assert eng.state.ett_tip_to_carina_cm < -1.0
    assert eng.one_lung.isolation_strength >= 0.70
    mainstem_ppeak = eng.state.paw_peak
    assert mainstem_ppeak >= pre_ppeak + 9.0
    assert eng.state.sao2 <= pre_sao2 - 5.0

    # Withdrawing ETT restores bilateral ventilation and oxygenation despite ongoing pneumoperitoneum.
    new_depth = eng.reposition_ett()
    assert new_depth < eng.one_lung.carina_effective_cm - 2.0
    assert not eng.one_lung.is_endobronchial
    advance_time(eng, 60.0, dt=0.5, monitors=False)
    assert eng.state.paw_peak < mainstem_ppeak - 3.0
    assert eng.state.paw_peak < pre_ppeak + 11.0
    assert eng.state.sao2 >= 97.0


@pytest.mark.clinical
def test_olv_cpap_peep_ucurve_and_volatile_vs_tiva_hpv(engine_factory, advance_time):
    """OLV reflects lateral gravity (left vs right thoracotomy), volatile vs propofol TIVA HPV
    inhibition (Schorer 2023; desflurane in Cho 2017, applied to sevoflurane), dependent PEEP
    U-curve (Michelet 2005; canine Domino and Pinsky 1990), and non-dependent O2 CPAP with
    reinflation advantage (canine Alfery 1981; Kim 2012b)."""
    sevo = engine_factory(
        age=60, weight=75.0, height=175.0, sex="male", position="left_lateral",
        config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=1),
        start=True,
    )
    sevo.set_fgf(6.0, 0.0, 0.0)
    sevo.set_vaporizer(3.0)
    sevo.set_vent_settings(rr=14.0, vt=0.45, peep=2.0, ie="1:2", mode="VCV")
    sevo.set_lung_isolation("dlt_left", isolated_lung="right", dlt_size_fr=39)
    advance_time(sevo, 480.0, dt=1.0, monitors=False)
    base_pao2 = sevo.state.pao2
    base_shunt = sevo.aeration.shunt_fraction

    # Non-dependent O2 CPAP 5 cmH2O after reinflation markedly cuts shunt and boosts PaO2,
    # outperforming blind CPAP on an un-reinflated collapsed lung.
    cpap_reinf = copy.deepcopy(sevo)
    cpap_reinf.set_nondependent_cpap(5.0, reinflate=True)
    advance_time(cpap_reinf, 150.0, dt=1.0, monitors=False)
    cpap_blind = copy.deepcopy(sevo)
    cpap_blind.set_nondependent_cpap(5.0, reinflate=False)
    advance_time(cpap_blind, 150.0, dt=1.0, monitors=False)
    assert cpap_reinf.aeration.shunt_fraction < base_shunt - 0.07
    assert cpap_reinf.state.pao2 > base_pao2 + 50.0
    assert cpap_reinf.state.pao2 > cpap_blind.state.pao2 + 30.0

    # Dependent PEEP U-curve: optimal PEEP 8 improves oxygenation over PEEP 2, while excessive
    # PEEP 15 diverts flow back to the collapsed non-dependent lung and worsens shunt/PaO2.
    peep8 = copy.deepcopy(sevo)
    peep8.set_vent_settings(rr=14.0, vt=0.45, peep=8.0, ie="1:2", mode="VCV")
    advance_time(peep8, 150.0, dt=1.0, monitors=False)
    peep15 = copy.deepcopy(sevo)
    peep15.set_vent_settings(rr=14.0, vt=0.45, peep=15.0, ie="1:2", mode="VCV")
    advance_time(peep15, 150.0, dt=1.0, monitors=False)
    assert peep8.state.pao2 > base_pao2 + 15.0
    assert peep15.aeration.shunt_fraction > peep8.aeration.shunt_fraction + 0.08
    assert peep15.state.pao2 < peep8.state.pao2 - 20.0

    # Switching from high-MAC sevoflurane to propofol TIVA reduces OLV shunt and raises PaO2;
    # right-lateral (left thoracotomy, right lung dependent) oxygenates better than left-lateral.
    tiva_l = engine_factory(
        age=60, weight=75.0, height=175.0, sex="male", position="left_lateral",
        config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1),
        start=True,
    )
    tiva_l.set_fgf(6.0, 0.0, 0.0)
    tiva_l.set_vent_settings(rr=14.0, vt=0.45, peep=6.0, ie="1:2", mode="VCV")
    tiva_l.set_lung_isolation("dlt_left", isolated_lung="right", dlt_size_fr=39)
    advance_time(tiva_l, 660.0, dt=1.0, monitors=False)

    sevo_p6 = copy.deepcopy(sevo)
    sevo_p6.set_vent_settings(rr=14.0, vt=0.45, peep=6.0, ie="1:2", mode="VCV")
    advance_time(sevo_p6, 180.0, dt=1.0, monitors=False)
    assert tiva_l.aeration.shunt_fraction < sevo_p6.aeration.shunt_fraction - 0.04
    assert tiva_l.state.pao2 > sevo_p6.state.pao2 + 15.0

    tiva_r = engine_factory(
        age=60, weight=75.0, height=175.0, sex="male", position="right_lateral",
        config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1),
        start=True,
    )
    tiva_r.set_fgf(6.0, 0.0, 0.0)
    tiva_r.set_vent_settings(rr=14.0, vt=0.45, peep=6.0, ie="1:2", mode="VCV")
    tiva_r.set_lung_isolation("dlt_left", isolated_lung="left", dlt_size_fr=39)
    advance_time(tiva_r, 660.0, dt=1.0, monitors=False)
    assert tiva_r.state.pao2 > tiva_l.state.pao2 + 60.0


@pytest.mark.invariant
def test_one_lung_dt_invariance_extubation_and_teardown(engine_factory, advance_time):
    """OLV kinetics stay dt-invariant (0.05 vs 1.0 s), extubation clears isolation, and stop_events resets cleanly."""
    fine = engine_factory(
        position="left_lateral",
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=0.05, rng_seed=1),
        start=True,
    )
    coarse = copy.deepcopy(fine)
    for eng, step_dt in ((fine, 0.05), (coarse, 1.0)):
        eng.set_lung_isolation("dlt_left", isolated_lung="right")
        advance_time(eng, 120.0, dt=step_dt, monitors=False)
    assert coarse.state.pao2 == pytest.approx(fine.state.pao2, abs=1.5)
    assert coarse.aeration.shunt_fraction == pytest.approx(fine.aeration.shunt_fraction, abs=0.01)

    # Disconnecting O2 supply removes non-dependent CPAP oxygenation and does not inject O2 on reinflate.
    o2_loss = copy.deepcopy(fine)
    o2_loss.set_nondependent_cpap(5.0, reinflate=True)
    advance_time(o2_loss, 90.0, dt=1.0, monitors=False)
    shunt_with_o2 = o2_loss.one_lung.olv_shunt_fraction
    o2_loss.set_oxygen_supply_connected(False)
    assert o2_loss.one_lung.delivered_nondep_cpap_cmh2o == 0.0
    assert o2_loss.one_lung.nondep_cpap_cmh2o == 5.0
    assert o2_loss.one_lung.olv_shunt_fraction >= shunt_with_o2
    advance_time(o2_loss, 90.0, dt=1.0, monitors=False)
    assert o2_loss.one_lung.olv_shunt_fraction > shunt_with_o2 + 0.05
    assert not o2_loss.one_lung.surgical_exposure_impaired
    pao2_before = o2_loss.one_lung.nondep_pao2_mmhg
    shunt_before = o2_loss.one_lung.olv_shunt_fraction
    o2_loss.set_nondependent_cpap(5.0, reinflate=True)
    assert o2_loss.one_lung.nondep_pao2_mmhg == pytest.approx(pao2_before)
    assert o2_loss.one_lung._reinflate_boost_s == 0.0
    assert o2_loss.one_lung.olv_shunt_fraction == pytest.approx(shunt_before, abs=1e-4)

    # Preexisting ARDS shunt never paradoxically drops on mainstem entry.
    ards = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=1.0, rng_seed=1),
        start=True,
    )
    ards.set_ards_shunt(0.45)
    ards.set_fgf(6.0, 0.0, 0.0)
    advance_time(ards, 30.0, dt=1.0, monitors=False)
    shunt_pre = ards.aeration.shunt_fraction
    ards.start_right_mainstem_intubation()
    assert ards.aeration.shunt_fraction >= shunt_pre - 1e-6

    # Extubation clears lung isolation and closing pressure while preserving residual collapse
    # until ventilation re-expands the previously excluded lung.
    coarse.set_airway_mode("Mask")
    assert not coarse.one_lung.is_active
    assert coarse.state.lung_isolation_mode == "none"
    assert coarse.aeration.closing_pressure_add == 0.0
    assert coarse.aeration.one_lung_ventilated_fraction < 1.0
    coarse.set_mask_seal(1.0)
    coarse.set_vent_power(True)
    advance_time(coarse, 45.0, dt=1.0, monitors=False)
    assert coarse.aeration.one_lung_ventilated_fraction > 0.95

    # stop_events tears down right mainstem / OLV cleanly.
    fine.stop_events()
    assert not fine.one_lung.is_active
    assert fine.state.olv_shunt_fraction == 0.0
    assert fine.aeration.one_lung_ventilated_fraction == 1.0
    assert fine.hemo._olv_pvr_factor == 1.0


@pytest.mark.invariant
def test_one_lung_seeding_side_switch_blocker_o2_supply_and_ptx_overlap(engine_factory, advance_time):
    """OLV seeds excluded lungs from current alveolar gas (preserving residual gas across brief
    same-side interruptions), isolates collapse/HPV per side on switches, validates blocker
    combinations and DLT vs coaxial depth transitions, draws backup O2 cylinder gas for CPAP,
    and avoids double-counting right pneumothorax with right vs left lung isolation."""
    from anasim.core.action_log import (
        ACTION_EVENT_START,
        ACTION_EVENT_STOP,
        ACTION_LUNG_ISOLATION,
    )
    from anasim.scenarios.runtime import _describe
    from anasim.web import WebSession

    # 1. Alveolar gas seeding parity at t=0 vs t=0.05 s across balanced, TIVA, and post-intubation (N2/N2O),
    # plus non-OLV reinflate CPAP rejection and esophageal re-intubation depth reset.
    for maint in ("balanced", "tiva"):
        e0 = engine_factory(config=SimulationConfig(mode="steady_state", maint_type=maint, dt=0.05, rng_seed=1), start=True)
        e1 = copy.deepcopy(e0)
        e0.set_lung_isolation("dlt_left", isolated_lung="right")
        advance_time(e1, 0.05, dt=0.05, monitors=False)
        e1.set_lung_isolation("dlt_left", isolated_lung="right")
        assert e0.one_lung.nondep_pao2_mmhg == pytest.approx(e1.one_lung.nondep_pao2_mmhg, abs=5.0)
        assert e0.one_lung.olv_shunt_fraction == pytest.approx(e1.one_lung.olv_shunt_fraction, abs=0.02)

    guard_eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    with pytest.raises(ValueError):
        guard_eng.set_nondependent_cpap(0.0, reinflate=True)
    guard_eng.set_airway_mode("ETT")
    guard_eng.set_ett_depth(27.0)
    guard_eng.set_esophageal_intubation(True)
    guard_eng.set_airway_mode("ETT")
    guard_eng.set_esophageal_intubation(False)
    assert guard_eng.one_lung.ett_depth_cm == pytest.approx(guard_eng.one_lung.optimal_ett_depth_cm)

    awake_int = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=2), start=True)
    awake_int.set_airway_mode("Mask")
    awake_int.set_fgf(3.0, 0.0, 3.0)
    awake_int.set_bag_mask_ventilation(True)
    advance_time(awake_int, 90.0, dt=1.0, monitors=False)
    awake_int.set_airway_mode("ETT")
    awake_int.set_lung_isolation("dlt_left", isolated_lung="right")
    assert awake_int.one_lung.nondep_pao2_mmhg == pytest.approx(awake_int.resp.state.p_alveolar_o2, abs=1.0)
    assert awake_int.one_lung._nondep_fn2o == pytest.approx(awake_int.pk_n2o.state.p_alv, abs=1e-4)
    assert awake_int.one_lung._nondep_fn2o > 0.15

    # Brief same-side interruption preserves residual collapsed gas/HPV; switching to opposite side
    # keeps the previously ventilated left lung fresh and clears CPAP / reinflation boost.
    sw = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=1.0, rng_seed=3), start=True)
    sw.set_fgf(8.0, 0.0, 0.0)
    sw.set_lung_isolation("dlt_left", isolated_lung="right")
    advance_time(sw, 360.0, dt=1.0, monitors=False)
    collapsed_pao2 = sw.one_lung.nondep_pao2_mmhg
    collapsed_open = sw.one_lung.nondep_open_fraction
    collapsed_hpv = sw.one_lung._hpv_h1
    brief = copy.deepcopy(sw)
    brief.set_lung_isolation("dlt_left", isolated_lung="none")
    advance_time(brief, 1.0, dt=0.5, monitors=False)
    brief.set_lung_isolation("dlt_left", isolated_lung="right")
    assert brief.one_lung.nondep_pao2_mmhg < collapsed_pao2 + 100.0
    assert brief.one_lung.nondep_open_fraction < collapsed_open + 0.20
    assert brief.one_lung._hpv_h1 > 0.85 * collapsed_hpv

    sw.set_nondependent_cpap(5.0, reinflate=True)
    direct = copy.deepcopy(sw)
    direct.set_lung_isolation("dlt_left", isolated_lung="left")
    via_bilat = copy.deepcopy(sw)
    via_bilat.set_lung_isolation("dlt_left", isolated_lung="none")
    advance_time(via_bilat, 1.0, dt=0.5, monitors=False)
    via_bilat.set_lung_isolation("dlt_left", isolated_lung="left")
    for eng_sw in (direct, via_bilat):
        assert eng_sw.one_lung.nondep_pao2_mmhg > 550.0
        assert eng_sw.one_lung.nondep_open_fraction > 0.98
        assert eng_sw.one_lung._hpv_h1 == 0.0
        assert eng_sw.one_lung._reinflate_boost_s == 0.0
        assert eng_sw.one_lung.nondep_cpap_cmh2o == 0.0

    # 2. Blocker side validation is atomic; DLT exchange repositions deep ETT while coaxial blocker preserves it.
    blk = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=4), start=True)
    orig_fr = blk.one_lung.dlt_size_fr
    with pytest.raises(ValueError, match="blocker_right"):
        blk.set_lung_isolation("blocker_right", isolated_lung="left", dlt_size_fr=35)
    assert blk.one_lung.dlt_size_fr == orig_fr and blk.one_lung.lung_isolation_mode == "none"
    with pytest.raises(ValueError, match="blocker_left"):
        blk.set_lung_isolation("blocker_left", isolated_lung="right")

    blk.start_right_mainstem_intubation()
    deep_depth = blk.one_lung.ett_depth_cm
    with pytest.raises(ValueError, match="Withdraw the endobronchial ETT"):
        blk.set_lung_isolation("blocker_right", isolated_lung="right")
    blk.set_lung_isolation("blocker_left", isolated_lung="left")
    assert blk.one_lung.ett_depth_cm == pytest.approx(deep_depth)
    blk.set_lung_isolation("none")
    assert blk.one_lung.is_endobronchial is True
    assert any(r.action == ACTION_EVENT_STOP and r.label == "right_mainstem" for r in blk.actions.records)
    assert sum(1 for r in blk.actions.records if r.action == ACTION_EVENT_START and r.label == "right_mainstem") == 2
    iso_recs = [r for r in blk.actions.records if r.action == ACTION_LUNG_ISOLATION]
    assert "right mainstem" in (_describe(iso_recs[-1]) or "").lower()

    dlt_ex = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=5), start=True)
    dlt_ex.start_right_mainstem_intubation()
    dlt_ex.set_lung_isolation("dlt_left", isolated_lung="right")
    dlt_ex.set_lung_isolation("none")
    assert not dlt_ex.one_lung.is_endobronchial

    # 3. Backup O2 cylinder depletion and remaining time include non-dependent CPAP draw, and
    #    reinflate/exam/controls distinguish requested vs delivered CPAP on O2 loss/restoration.
    cyl = WebSession({"mode": "steady_state"})
    cyl.engine.start()
    cyl.apply_command("lung_isolation", {"mode": "dlt_left", "isolated_lung": "right"})
    cyl.apply_command("gas_cylinder", {"gas": "o2", "valve_open": True})
    cyl.apply_command("gas_pipeline", {"gas": "o2", "connected": False})
    advance_time(cyl.engine, 2.0, dt=0.5, monitors=False)
    rem_no_cpap = cyl.engine.circuit.gas_supply.o2.cylinder_minutes_remaining
    cyl.apply_command("nondependent_cpap", {"cmh2o": 5.0})
    advance_time(cyl.engine, 2.0, dt=0.5, monitors=False)
    rem_with_cpap = cyl.engine.circuit.gas_supply.o2.cylinder_minutes_remaining
    assert rem_no_cpap is not None and rem_with_cpap is not None and rem_with_cpap < rem_no_cpap * 0.75
    cyl.engine.circuit.gas_supply.o2.cylinder_volume_l = 0.0
    cyl.engine._sync_paused_respiratory_projection()
    snap_no_o2 = cyl.snapshot()["controls"]["one_lung"]
    assert snap_no_o2["nondep_cpap"] == 5 and snap_no_o2["nondep_cpap_delivered"] == 0
    assert "not delivering" in cyl.engine.perform_exam("chest").summary.lower()
    reinf_fail = cyl.apply_command("reinflate_nondependent", {})
    assert "failed" in reinf_fail["procedure"]["text"].lower()
    cyl.apply_command("gas_pipeline", {"gas": "o2", "connected": True})
    assert cyl.snapshot()["controls"]["one_lung"]["nondep_cpap_delivered"] == 5

    # 4. Right PTX + OLV overlap avoids double-loss on right isolation while collapsing sole ventilated right lung.
    ptx_r = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=6), start=True)
    ptx_l = copy.deepcopy(ptx_r)
    ptx_r.set_lung_isolation("dlt_left", isolated_lung="right")
    ptx_l.set_lung_isolation("dlt_left", isolated_lung="left")
    advance_time(ptx_r, 240.0, dt=1.0, monitors=False)
    advance_time(ptx_l, 240.0, dt=1.0, monitors=False)
    shunt_r_pre = ptx_r.aeration.shunt_fraction
    aer_r_pre = ptx_r.aeration.aerated
    ptx_r.start_pneumothorax(severity=1.0, initial_volume_l=1.6)
    ptx_l.start_pneumothorax(severity=1.0, initial_volume_l=1.6)
    assert ptx_r.pneumothorax.pleural_pressure_mmhg == pytest.approx(ptx_l.pneumothorax.pleural_pressure_mmhg)
    assert ptx_r.aeration.aerated == pytest.approx(aer_r_pre, abs=0.02)
    assert ptx_r.aeration.shunt_fraction <= shunt_r_pre + 0.03
    assert ptx_l.aeration.aerated < ptx_r.aeration.aerated - 0.15
    assert ptx_l.aeration.shunt_fraction > ptx_r.aeration.shunt_fraction + 0.20
    assert "bilaterally absent" in ptx_l.perform_exam("chest").summary.lower()
    assert "unilateral left breath sounds" in ptx_r.perform_exam("chest").summary.lower()
    ptx_l.decompress_pneumothorax()
    advance_time(ptx_l, 3.0, dt=0.5, monitors=False)
    post_decomp_exam = ptx_l.perform_exam("chest").summary.lower()
    assert "absent left breath sounds" in post_decomp_exam and "post-decompression" in post_decomp_exam
    advance_time(ptx_l, 27.0, dt=0.5, monitors=False)
    resolved_exam = ptx_l.perform_exam("chest").summary.lower()
    assert "unilateral right breath sounds" in resolved_exam and "absent left breath sounds" in resolved_exam

    # 5. Smooth partial mainstem / CPAP / near-complete obstruction transitions and OLV FRC rebasing.
    from anasim.physiology.one_lung import OneLungModel

    ol0, ol_eps = OneLungModel(), OneLungModel()
    for m, depth in ((ol0, ol0.carina_neutral_cm - 0.1), (ol_eps, ol_eps.carina_neutral_cm + 0.01)):
        m.set_ett_in_trachea(True)
        m.set_ett_depth(depth)
        m.step(300.0, p_alv_o2_mmhg=400.0, alv_fn2=0.1, alv_fn2o=0.0)
    assert abs(ol_eps.nondep_gas_fraction - ol0.nondep_gas_fraction) < 0.02

    c_lo, c_hi = OneLungModel(), OneLungModel()
    for m, cpap in ((c_lo, 8.95), (c_hi, 9.05)):
        m.set_ett_in_trachea(True)
        m.set_lung_isolation("dlt_left", isolated_lung="right")
        m.step(600.0, p_alv_o2_mmhg=300.0, alv_fn2=0.3, alv_fn2o=0.0)
        m.set_nondependent_cpap(cpap, reinflate=False, o2_available=True)
        m.step(60.0, p_alv_o2_mmhg=300.0, alv_fn2=0.3, alv_fn2o=0.0)
    assert abs(c_hi.nondep_open_fraction - c_lo.nondep_open_fraction) < 0.03

    obs_lo = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=7), start=True)
    obs_hi = copy.deepcopy(obs_lo)
    obs_lo.set_airway_obstruction(0.9999)
    obs_hi.set_airway_obstruction(1.0)
    advance_time(obs_lo, 5.0, dt=0.5, monitors=False)
    advance_time(obs_hi, 5.0, dt=0.5, monitors=False)
    assert abs(obs_lo.state.va - obs_hi.state.va) < 0.05

    frc_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=8), start=True)
    frc_eng.set_lung_isolation("dlt_left", isolated_lung="right")
    assert frc_eng.resp.frc == pytest.approx(frc_eng.aeration.frc, abs=1e-6)
    assert frc_eng.pk_sevo.frc == pytest.approx(frc_eng.aeration.frc, abs=1e-6)
    assert frc_eng.pk_n2o.frc == pytest.approx(frc_eng.aeration.frc, abs=1e-6)


@pytest.mark.clinical
def test_anaphylaxis_laryngeal_edema_responds_to_epinephrine_and_is_bypassed_by_ett(
    engine_factory, advance_time,
):
    """NAP6 (Harper 2018) / Ma 2025: epinephrine-responsive supraglottic/laryngeal edema
    activates in severe anaphylaxis (>=0.50), stays bounded, combines with airway trauma,
    and is bypassed by a tracheal ETT."""
    from anasim.physiology.airway_crisis import AirwayCrisisModel

    ac_mild = AirwayCrisisModel()
    for _ in range(120):
        ac_mild.step(1.0, anaphylaxis_severity=0.45)
    assert ac_mild.anaphylaxis_edema == 0.0

    ana = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=42), start=True)
    ana.set_airway_mode("Mask")
    ana.start_anaphylaxis()
    ana.anaphylaxis.severity = 0.90
    advance_time(ana, 360.0, dt=2.0, monitors=False)
    ed_peak = ana.airway_crisis.anaphylaxis_edema
    assert 0.12 <= ed_peak <= 0.34
    assert ana.state.airway_obstruction >= ed_peak * 0.5

    ana_epi = copy.deepcopy(ana)
    ana_epi.give_drug_bolus("epi", 100.0)
    ana_epi.set_drug_rate("epi", 10.0)
    advance_time(ana_epi, 360.0, dt=2.0, monitors=False)
    assert ana_epi.airway_crisis.anaphylaxis_edema < ed_peak * 0.65

    # ETT bypasses supraglottic anaphylaxis edema while mask/SGA reflect it.
    ana.set_airway_mode("ETT")
    advance_time(ana, 1.0, dt=0.5, monitors=False)
    assert ana.airway_status.patency == pytest.approx(1.0, abs=1e-4)

    # stop_events clears anaphylaxis_edema, and anterior_dl VL combines trauma + edema (>= 0.35).
    ana.stop_events()
    assert ana.airway_crisis.anaphylaxis_edema == 0.0
    ac_comb = AirwayCrisisModel()
    ac_comb.set_difficult_profile("anterior_dl")
    ac_comb.trauma_obstruction = 0.22
    ac_comb.anaphylaxis_edema = 0.20
    assert ac_comb.evaluate_intubation("vl").placed is False


@pytest.mark.invariant
def test_olv_cpap_washout_continuity_reopening_and_hpv_invariants(engine_factory, advance_time):
    """OLV CPAP washes out trapped N2/N2O, scales linearly with degraded O2 supply, avoids a
    3->4 cmH2O cliff without reinflation, preserves volatile p_alv at COPD OLV onset, reopens
    shunt/PVR smoothly on OLV->TLV return, and passes non_volatile_hpv_keep without distortion."""
    from anasim.physiology.one_lung import OneLungModel

    # 1. OLV O2-CPAP washes out trapped N2/N2O and scales continuously with O2 delivery.
    ol = OneLungModel()
    ol.set_ett_in_trachea(True)
    ol.seed_ventilated_gases(200.0, 0.30, 0.40)
    ol.set_lung_isolation("dlt_left", isolated_lung="right")
    fn2o_0 = ol._sides["right"].fn2o
    assert fn2o_0 == pytest.approx(0.40)
    ol.set_nondependent_cpap(5.0, reinflate=False, o2_available=True)
    ol.step(90.0, p_alv_o2_mmhg=200.0, alv_fn2=0.30, alv_fn2o=0.40, o2_supply_available=True, o2_delivery_scale=1.0)
    assert ol._sides["right"].fn2o < fn2o_0 * 0.30

    ol_deg = OneLungModel()
    ol_deg.set_ett_in_trachea(True)
    ol_deg.set_lung_isolation("dlt_left", isolated_lung="right")
    ol_deg.set_nondependent_cpap(6.0, reinflate=False, o2_available=True)
    ol_deg.step(1.0, o2_supply_available=False, o2_delivery_scale=0.5)
    assert 0.0 < ol_deg.delivered_nondep_cpap_cmh2o < 6.0

    # Degraded O2 pipeline pressure scales OLV CPAP auxiliary O2 demand once (linearly, not squared).
    o2_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=44), start=True)
    o2_eng.set_lung_isolation("dlt_left", isolated_lung="right")
    o2_eng.set_nondependent_cpap(5.0, reinflate=False)
    o2_eng.set_fgf(1.0, 0.0, 0.0)
    o2_eng.set_pipeline_pressure("o2", 6.25)  # delivery_scale = sqrt(6.25/25) = 0.50
    advance_time(o2_eng, 2.0, dt=0.5, monitors=False)
    assert o2_eng.circuit.gas_supply.o2.last_flow_l_min == pytest.approx(3.0, abs=0.15)

    # 2. COPD OLV start preserves volatile p_alv without FRC-rebase mass fabrication.
    copd_vol = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=0.5, rng_seed=43),
        start=True, copd_severity=0.8,
    )
    advance_time(copd_vol, 20.0, dt=0.5, monitors=False)
    sevo_pre = copd_vol.pk_sevo.state.p_alv
    copd_vol.set_lung_isolation("dlt_left", isolated_lung="right")
    advance_time(copd_vol, 0.5, dt=0.5, monitors=False)
    assert copd_vol.pk_sevo.state.p_alv == pytest.approx(sevo_pre, rel=0.05)

    # 3. OLV CPAP 3->4->5 is continuous without reinflation; reinflation unlocks recruitment.
    def _run_cpap(cpap_val: float, reinflate: bool = False) -> float:
        ol_c = OneLungModel()
        ol_c.set_ett_in_trachea(True)
        ol_c.set_lung_isolation("dlt_left", isolated_lung="right")
        for _ in range(180):
            ol_c.step(10.0, position="left_lateral", p_alv_o2_mmhg=500.0)
        if reinflate:
            ol_c.reinflate_nondependent_lung()
        ol_c.set_nondependent_cpap(cpap_val)
        for _ in range(60):
            ol_c.step(5.0, position="left_lateral", p_alv_o2_mmhg=500.0)
        return ol_c.nondep_open_fraction

    open3, open4, open5, open5_re = _run_cpap(3.0), _run_cpap(4.0), _run_cpap(5.0), _run_cpap(5.0, True)
    assert abs(open4 - open3) < 0.05 and open5 < 0.35 and open5_re > 0.75

    # 4. OLV->TLV resumption reopens shunt and PVR smoothly rather than snapping on tick 0.
    ol_tlv = OneLungModel()
    ol_tlv.set_ett_in_trachea(True)
    ol_tlv.set_lung_isolation("dlt_left", isolated_lung="right")
    for _ in range(180):
        ol_tlv.step(10.0, position="left_lateral", p_alv_o2_mmhg=500.0)
    ol_tlv.set_lung_isolation("none")
    ol_tlv.step(0.1, position="left_lateral", p_alv_o2_mmhg=500.0)
    assert ol_tlv.olv_shunt_fraction > 0.10 and ol_tlv.pvr_factor > 1.20
    for _ in range(120):
        ol_tlv.step(5.0, position="left_lateral", p_alv_o2_mmhg=500.0)
    assert ol_tlv.olv_shunt_fraction < 0.01 and ol_tlv.ventilated_lung_fraction > 0.99

    # 5. Passing non_volatile_hpv_keep directly preserves vasodilator HPV inhibition under high MAC.
    ol_sevo = OneLungModel()
    ol_sevo_ntg = OneLungModel()
    for ol_h in (ol_sevo, ol_sevo_ntg):
        ol_h.set_ett_in_trachea(True)
        ol_h.set_lung_isolation("dlt_left", isolated_lung="right")
    for _ in range(300):
        ol_sevo.step(2.0, hpv_keep_factor=0.40, non_volatile_hpv_keep=1.0, mac_sevo=2.5)
        ol_sevo_ntg.step(2.0, hpv_keep_factor=0.25, non_volatile_hpv_keep=0.35, mac_sevo=2.5)
    assert ol_sevo_ntg.nonvent_perfusion_fraction > ol_sevo.nonvent_perfusion_fraction + 0.04
    assert ol_sevo_ntg.olv_shunt_fraction > ol_sevo.olv_shunt_fraction + 0.04


@pytest.mark.invariant
def test_esophageal_apl_pressurization_and_direct_intubation_depth_reset(engine_factory, advance_time):
    """Esophageal manual APL pressurization stays continuous at FGF 0 -> 1e-6 L/min, and direct
    attempt_intubation() resets esophageal tube depth cleanly on re-intubation."""
    e0 = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=63), start=True)
    e0.set_esophageal_intubation(True)
    e0.set_vent_power(False)
    e0.set_apl_valve(20.0)
    e1 = copy.deepcopy(e0)
    e0.set_fgf(0.0, 0.0, 0.0)
    e1.set_fgf(1e-6, 0.0, 0.0)
    advance_time(e0, 5.0, dt=0.5, monitors=False)
    advance_time(e1, 5.0, dt=0.5, monitors=False)
    assert abs(e1.state.paw - e0.state.paw) < 0.05
    e1.set_fgf(2.0, 0.0, 0.0)
    advance_time(e1, 5.0, dt=0.5, monitors=False)
    assert e1.state.paw > 5.0

    eso = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=43), start=True)
    eso.set_ett_depth(27.5)
    eso.set_esophageal_intubation(True)
    eso.attempt_intubation("vl")
    assert not eso.airway_crisis.esophageal_intubation
    assert eso.one_lung.ett_depth_cm == pytest.approx(eso.one_lung.optimal_ett_depth_cm)


@pytest.mark.invariant
def test_right_bronchial_blocker_migration_malposition_and_withdrawal(engine_factory, advance_time):
    """Cephalad carina migration (Trendelenburg + pneumoperitoneum) past an initially tracheal ETT
    with an inflated right bronchial blocker causes explicit blocker malposition: impaired
    ventilation (higher airway resistance), degraded lung isolation, exam visibility, blocked
    further advancement, and resolution on incremental or full ETT withdrawal."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=45), start=True)
    eng.set_lung_isolation("blocker_right", isolated_lung="right")
    eng.set_ett_depth(round(eng.one_lung.carina_neutral_cm - 0.2, 1))
    assert eng.one_lung.blocker_malposition == 0.0
    r_pre, k2i_pre, _ = eng.one_lung.rohrer_overrides(4.0, 4.0)

    eng.set_position("trendelenburg")
    eng.start_pneumoperitoneum(15.0)
    advance_time(eng, 120.0, dt=1.0, monitors=False)

    assert eng.one_lung.ett_tip_to_carina_cm < -0.8
    assert eng.one_lung.blocker_malposition > 0.5
    assert eng.one_lung.is_blocker_malpositioned is True
    assert eng.one_lung.isolation_strength < 0.75
    assert eng.one_lung.surgical_exposure_impaired is False
    r_mal, k2i_mal, _ = eng.one_lung.rohrer_overrides(4.0, 4.0)
    assert r_mal > r_pre + 4.0 and k2i_mal > k2i_pre * 1.25

    chest_exam = eng.perform_exam("chest")
    assert chest_exam.status in ("caution", "critical")
    assert "malpositioned" in chest_exam.summary.lower()

    # Advancing deeper into the right mainstem remains blocked, while incremental withdrawal works.
    migrated_depth = eng.one_lung.ett_depth_cm
    with pytest.raises(ValueError, match="Cannot advance"):
        eng.set_ett_depth(migrated_depth + 0.5)
    eng.set_ett_depth(migrated_depth - 0.4)
    assert eng.one_lung.blocker_malposition < 0.7

    # Full corrective withdrawal clears malposition and restores clean right-lung isolation.
    eng.reposition_ett()
    assert eng.one_lung.ett_tip_to_carina_cm > 2.0
    assert eng.one_lung.blocker_malposition == 0.0
    assert eng.one_lung.isolation_strength == 1.0


@pytest.mark.invariant
def test_olv_residual_collapse_persists_during_apnea_and_paused_extubation(engine_factory, advance_time):
    """After OLV collapse, turning off ventilation (VA=0) or extubating while paused does not
    spontaneously re-expand the collapsed lung until breaths are actually delivered."""
    eng = engine_factory(
        position="left_lateral",
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=0.5, rng_seed=46),
        start=True,
    )
    eng.set_lung_isolation("dlt_left", isolated_lung="right")
    advance_time(eng, 360.0, dt=1.0, monitors=False)
    collapsed_open = eng.one_lung._sides["right"].open_fraction
    collapsed_shunt = eng.one_lung.olv_shunt_fraction
    collapsed_vol = eng.resp.gas_volume_l
    assert collapsed_open < 0.35 and collapsed_shunt > 0.10

    # Release isolation while apneic: lung must remain collapsed during 30 s of VA=0 apnea.
    apneic = copy.deepcopy(eng)
    apneic.set_vent_power(False)
    apneic.set_lung_isolation("none")
    advance_time(apneic, 30.0, dt=0.5, monitors=False)
    assert apneic.state.va == 0.0
    assert apneic.one_lung._sides["right"].open_fraction == pytest.approx(collapsed_open, abs=0.02)
    assert apneic.one_lung.olv_shunt_fraction > 0.10

    # Paused extubation clears isolation geometry without snapping collapsed alveoli back to full FRC.
    ext = copy.deepcopy(eng)
    ext.stop()
    ext.set_airway_mode("Mask")
    assert not ext.one_lung.is_active
    assert ext.one_lung._sides["right"].open_fraction == pytest.approx(collapsed_open, abs=1e-6)
    assert ext.one_lung.olv_shunt_fraction > 0.10
    assert ext.resp.gas_volume_l < 1.70
    assert ext.resp.gas_volume_l < collapsed_vol + 0.35

    # Restoring ventilation re-expands the previously collapsed lung smoothly.
    vented = copy.deepcopy(eng)
    vented.set_lung_isolation("none")
    advance_time(vented, 30.0, dt=0.5, monitors=False)
    assert vented.one_lung._sides["right"].open_fraction > 0.90


@pytest.mark.invariant
def test_releasing_right_olv_with_ipsilateral_pneumothorax_avoids_double_counting(engine_factory, advance_time):
    """Releasing right-lung isolation or extubating with a right pneumothorax preserves continuous
    lung gas volume, shunt, and unaffected left-lung aeration without double-counting right collapse,
    and right-lung re-expansion remains limited until pleural decompression."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=0.5, rng_seed=47),
        start=True,
    )
    eng.set_lung_isolation("dlt_left", isolated_lung="right")
    eng.start_pneumothorax(severity=0.2, initial_volume_l=1.8)
    eng.pneumothorax.active = False  # Hold 1.8 L closed pleural volume to isolate release continuity.
    advance_time(eng, 360.0, dt=0.5, monitors=False)

    gas_before = eng.resp.gas_volume_l
    shunt_before = eng.aeration.shunt_fraction
    aer_before = eng.aeration.aerated
    vent_frac_before = eng.aeration.one_lung_ventilated_fraction
    right_open_before = eng.one_lung._sides["right"].open_fraction
    assert right_open_before < 0.35
    assert vent_frac_before == pytest.approx(0.45, abs=1e-6)

    # 1. Releasing right isolation while 1.8 L right PTX remains must not drop gas volume or spike shunt.
    rel = copy.deepcopy(eng)
    assert rel.reinflate_nondependent_lung() is False
    rel.set_lung_isolation("dlt_left", isolated_lung="none")
    combined_rel = (1.0 - rel.aeration.pleural_collapse) * rel.aeration.one_lung_ventilated_fraction
    assert combined_rel >= 0.45 - 1e-6
    assert rel.aeration.aerated >= aer_before - 1e-6
    assert rel.resp.gas_volume_l >= gas_before - 0.02
    assert rel.aeration.shunt_fraction <= shunt_before + 0.02

    # 2. Paused extubation also preserves continuous aeration and shunt without double-counting.
    ext = copy.deepcopy(eng)
    ext.stop()
    ext.set_airway_mode("Mask")
    combined_ext = (1.0 - ext.aeration.pleural_collapse) * ext.aeration.one_lung_ventilated_fraction
    assert combined_ext >= 0.45 - 1e-6
    assert ext.resp.gas_volume_l >= gas_before - 0.02
    assert ext.aeration.shunt_fraction <= shunt_before + 0.02

    # 3. Left OLV with partial right PTX strictly increases shunt rather than inverting via ventilated O2 pool.
    left_ptx = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=0.5, rng_seed=48),
        start=True,
    )
    left_ptx.start_pneumothorax(severity=0.2, initial_volume_l=0.45)
    left_ptx.pneumothorax.active = False
    pure_ptx_shunt = left_ptx.aeration.shunt_fraction
    left_ptx.set_lung_isolation("dlt_left", isolated_lung="left")
    assert left_ptx.aeration.shunt_fraction >= pure_ptx_shunt

    # 4. Ventilating behind unvented tension PTX does not re-expand the collapsed right lung until decompressed.
    advance_time(rel, 30.0, dt=0.5, monitors=False)
    assert rel.one_lung._sides["right"].open_fraction == pytest.approx(right_open_before, abs=0.02)
    rel.decompress_pneumothorax()
    advance_time(rel, 45.0, dt=0.5, monitors=False)
    assert rel.one_lung._sides["right"].open_fraction > 0.85
    assert (1.0 - rel.aeration.pleural_collapse) * rel.aeration.one_lung_ventilated_fraction > 0.90
