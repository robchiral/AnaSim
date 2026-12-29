import copy

import pytest

from anasim.core.projection import DEADSPACE_APNEIC_STPD_L
from anasim.core.runtime import step_machine
from anasim.core.state import SimulationConfig
from anasim.machine.circuit import CircleSystem
from anasim.machine.gas_supply import (
    AIR_CYLINDER_CAPACITY_L,
    FAILSAFE_CUTOFF_PSIG,
    N2O_CYLINDER_FULL_PSIG,
    N2O_LIQUID_EXHAUSTION_L,
    O2_CYLINDER_CAPACITY_L,
    O2_CYLINDER_FULL_PSIG,
    GasSupplySystem,
)
from anasim.machine.volatile import Vaporizer


@pytest.mark.invariant
def test_low_flow_mixture_balances_uptake_spill_and_vaporizer_consumption():
    """Every supplied gas leaves through patient uptake or the spill valve."""
    circuit = CircleSystem()
    circuit.fgf_o2, circuit.fgf_air, circuit.fgf_n2o = 0.8, 0.6, 0.6
    vaporizer = Vaporizer()
    vaporizer.set_concentration(4.0)
    circuit.vaporizer_setting, circuit.vaporizer_on = 4.0, True
    carrier = circuit.fgf_total()
    vapor = carrier * 0.04 / 0.96

    circuit.equilibrate(uptake_o2=0.25, fi_agent=0.03)
    initial_spill = (carrier - 0.25) / 0.97
    gas = circuit.composition
    assert (gas.fio2, gas.fi_agent, gas.fin2o, gas.fin2) == pytest.approx((
        (0.8 + 0.21 * 0.6 - 0.25) / initial_spill,
        0.03,
        0.6 / initial_spill,
        0.79 * 0.6 / initial_spill,
    ))

    uptake = (0.25, 0.01, 0.05)
    spill = carrier + vapor - sum(uptake)
    expected = (
        (0.8 + 0.21 * 0.6 - uptake[0]) / spill,
        (vapor - uptake[1]) / spill,
        (0.6 - uptake[2]) / spill,
        0.79 * 0.6 / spill,
    )
    for _ in range(3600):
        circuit.step(1.0, *uptake)
    assert (gas.fio2, gas.fi_agent, gas.fin2o, gas.fin2) == pytest.approx(expected, abs=1e-7)

    initial_liquid = vaporizer.state.level
    vaporizer.step(60.0, carrier)
    assert initial_liquid - vaporizer.state.level == pytest.approx(vapor * 1000.0 / 180.0)

    # The last partial dose still enters the circuit when the reservoir empties.
    vaporizer.state.level = 0.01
    delivered = vaporizer.step(60.0, carrier) / 100.0
    assert carrier * delivered / (1.0 - delivered) == pytest.approx(0.01 * 0.18)

    # Once empty, output halts until refill restores full capacity and delivery.
    assert vaporizer.state.level == 0.0
    assert vaporizer.step(1.0, carrier) == 0.0
    vaporizer.refill()
    assert vaporizer.state.level == pytest.approx(vaporizer.CAPACITY_ML)
    vaporizer.set_concentration(4.0)
    assert vaporizer.step(1.0, carrier) > 3.0


@pytest.mark.invariant
def test_closed_circuit_stays_stable_at_metabolic_o2_flow():
    circuit = CircleSystem()
    circuit.fgf_o2 = 0.25
    circuit.composition.fio2, circuit.composition.fin2 = 0.8, 0.2
    # Oxygen supply exactly replaces uptake; no gas spills.
    for _ in range(60):
        circuit.step(1.0, uptake_o2=0.25, uptake_agent=0.0)
    assert circuit.composition.fio2 == pytest.approx(0.8)


def test_oxygen_supply_failure_stops_o2_and_n2o_delivery():
    circuit = CircleSystem(volume_l=6.0)
    circuit.fgf_o2 = 2.0
    circuit.fgf_air = 8.0
    circuit.fgf_n2o = 4.0
    circuit.composition.fio2 = 0.37
    circuit.composition.fin2 = 0.63

    circuit.oxygen_supply_connected = False

    assert circuit.delivered_o2_flow() == 0.0
    assert circuit.delivered_n2o_flow() == 0.0
    assert circuit.fgf_total() == 8.0

    for _ in range(60):
        circuit.step(1.0, uptake_o2=0.25, uptake_agent=0.0)

    assert circuit.composition.fio2 < 0.30
    assert circuit.fgf_o2 == 2.0
    assert circuit.fgf_n2o == 4.0


def test_disabling_sevoflurane_preserves_nitrous_oxide_delivery(engine_factory, advance_time):
    engine = engine_factory(config=SimulationConfig(sevoflurane_enabled=False), start=True)
    engine.set_airway_mode("ETT")
    engine.set_vent_settings(rr=12, vt=0.5, peep=5, ie="1:2", mode="VCV")
    engine.set_vent_power(True)
    engine.set_fgf(2.0, 0.0, 2.0)
    engine.set_vaporizer(4.0)
    liquid_level = engine.vaporizer.state.level
    advance_time(engine, 60.0, dt=0.5, monitors=False)

    assert engine.state.fi_sevo == engine.state.mac_sevo == 0.0
    assert not engine.circuit.vaporizer_on
    assert engine.vaporizer.state.level == liquid_level
    assert engine.state.fi_n2o > 10.0
    assert engine.state.mac_n2o > 0.0

    # Direct vaporizer dial mutation is also blocked when sevoflurane is disabled.
    engine.vaporizer.set_concentration(4.0)
    advance_time(engine, 15.0, dt=0.5, monitors=False)
    assert engine.state.fi_sevo == 0.0 and engine.pk_sevo.state.p_alv == 0.0


def test_engine_volatile_washin_washout(engine_factory, advance_time):
    """Circuit + volatile PK integration: vaporizer raises MAC, washout lowers it."""
    balanced = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=1), start=True)
    assert balanced.vaporizer.state.level == pytest.approx(250.0)
    assert balanced.resp.gas_transport.consumed_o2_l == 0.0
    assert balanced.resp.gas_transport.oxygen_from_air_l == 0.0

    config = SimulationConfig(mode="awake", dt=2.0)
    engine = engine_factory(config=config, start=True)
    engine.set_airway_mode("ETT")
    engine.give_drug_bolus("roc", 70.0)
    engine.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    engine.set_vent_power(True)
    engine.set_fgf(8.0, 0.0)

    engine.set_vaporizer(2.0)
    initial_level = engine.vaporizer.state.level
    advance_time(engine, 300.0, dt=2.0, monitors=False)

    mac_on = engine.state.mac
    fi_sevo = engine.state.fi_sevo
    fio2 = engine.state.fio2

    assert fi_sevo > 1.0, f"FiSevo too low with vaporizer on: {fi_sevo:.2f}%"
    assert fio2 > 0.8, f"FiO2 did not track circuit wash-in: {fio2:.2f}"
    assert mac_on > 0.2, f"MAC did not rise with vaporizer on: {mac_on:.2f}"
    assert engine.vaporizer.state.level < initial_level

    # Running out of liquid stops delivery and lets the circuit and patient wash out.
    engine.vaporizer.state.level = 0.01
    advance_time(engine, 1.0, dt=1.0, monitors=False)
    assert engine.vaporizer.state.level == 0.0
    assert not engine.vaporizer.state.is_on
    assert engine.vaporizer.state.setting == 2.0
    assert not engine.circuit.vaporizer_on
    assert engine.circuit.vapor_flow() == 0.0
    refilled = copy.deepcopy(engine)
    refilled.refill_vaporizer()
    assert refilled.vaporizer.state.level == pytest.approx(refilled.vaporizer.CAPACITY_ML)
    engine.set_fgf(10.0, 0.0)
    advance_time(engine, 300.0, dt=2.0, monitors=False)

    assert engine.state.mac < mac_on * 0.7, "MAC should decrease with washout/high FGF"
    assert engine.state.fi_sevo < fi_sevo * 0.1
    assert engine.state.fio2 > 0.99


def test_engine_n2o_washin_washout(engine_factory, advance_time):
    """N2O wash-in raises FiN2O and MAC fraction; disconnect zeros end-tidal gases; washout reduces MAC."""
    config = SimulationConfig(mode="awake", dt=2.0)
    engine = engine_factory(config=config, start=True)
    engine.set_airway_mode("ETT")
    engine.give_drug_bolus("roc", 70.0)
    engine.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    engine.set_vent_power(True)
    engine.set_fgf(2.0, 0.0, n2o_l_min=4.0)
    engine.set_vaporizer(1.0)

    advance_time(engine, 300.0, dt=2.0, monitors=False)

    fi_n2o = engine.state.fi_n2o
    mac_n2o = engine.state.mac_n2o

    assert fi_n2o > 30.0, f"FiN2O too low with N2O on: {fi_n2o:.2f}%"
    assert mac_n2o > 0.2, f"N2O MAC fraction too low: {mac_n2o:.2f}"

    disconnected = copy.deepcopy(engine)
    disconnected.set_airway_mode("None")
    advance_time(disconnected, 0.5, dt=0.5, monitors=False)
    assert disconnected.state.et_sevo == disconnected.state.et_n2o == disconnected.state.et_mac == 0.0
    assert disconnected.state.mac > 0.2

    engine.set_vaporizer(0.0)
    engine.set_fgf(6.0, 0.0, n2o_l_min=0.0)
    advance_time(engine, 300.0, dt=2.0, monitors=False)

    assert engine.state.fi_n2o < fi_n2o * 0.4, "FiN2O should decrease with washout/high FGF"
    assert engine.state.mac_n2o < mac_n2o * 0.5, "N2O MAC should decrease with washout/high FGF"


@pytest.mark.invariant
def test_fio2_blender_with_n2o(engine_factory):
    """FiO2 blender hits target with fixed N2O flow while respecting the >=25% O2 hypoxic guard."""
    config = SimulationConfig(mode="awake")
    engine = engine_factory(config=config, start=False)
    engine.set_fgf(1.0, 1.0, n2o_l_min=2.0)
    engine.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV", fio2=0.5)

    o2 = engine.circuit.fgf_o2
    air = engine.circuit.fgf_air
    n2o = engine.circuit.fgf_n2o
    total = o2 + air + n2o
    fio2 = (o2 + 0.21 * air) / total if total > 0 else 0.21
    assert abs(fio2 - 0.5) < 0.05

    engine.set_oxygen_supply_connected(False)
    engine.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV", fio2=0.3)
    configured_total = engine.circuit.fgf_o2 + engine.circuit.fgf_air + engine.circuit.fgf_n2o
    configured_fio2 = (engine.circuit.fgf_o2 + 0.21 * engine.circuit.fgf_air) / configured_total
    assert configured_total == pytest.approx(total)
    assert configured_fio2 == pytest.approx(0.3)

    engine.set_oxygen_supply_connected(True)
    engine.set_fgf(1.0, 1.0, 3.0)
    engine.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV", fio2=0.60)
    total_60 = engine.circuit.fgf_o2 + engine.circuit.fgf_air + engine.circuit.fgf_n2o
    assert total_60 == pytest.approx(5.0)
    assert (engine.circuit.fgf_o2 + 0.21 * engine.circuit.fgf_air) / total_60 == pytest.approx(0.60)

    engine.set_fgf(2.0, 3.0, 3.0)
    engine.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV", fio2=0.21)
    assert engine.circuit.fgf_o2 >= engine.circuit.fgf_n2o / 3.0 - 1e-9


@pytest.mark.invariant
def test_n2o_hypoxic_guard_and_circle_o2_dt_invariance():
    """Circle enforces >=25% O2 with N2O and conserves O2 mass identically across step sizes."""
    c_fine, c_coarse = CircleSystem(volume_l=6.0), CircleSystem(volume_l=6.0)
    c_fine.fgf_o2, c_fine.fgf_n2o = 0.0, 8.0
    assert c_fine.delivered_n2o_flow() == 0.0
    c_fine.fgf_o2 = 1.0
    assert c_fine.delivered_n2o_flow() == pytest.approx(3.0)

    for c in (c_fine, c_coarse):
        c.fgf_o2 = c.fgf_n2o = 0.0
        c.composition.fio2, c.composition.fin2 = 0.5, 0.5
    for _ in range(600):
        c_fine.step(0.1, uptake_o2=0.25, uptake_agent=0.0)
    for _ in range(12):
        c_coarse.step(5.0, uptake_o2=0.25, uptake_agent=0.0)
    assert c_fine.composition.fio2 == pytest.approx(c_coarse.composition.fio2, abs=1e-9)
    assert c_fine.composition.fio2 * (3.0 + c_fine.reservoir_volume) == pytest.approx(2.75, abs=1e-9)


def test_low_flow_nitrogen_accumulation_and_zero_fgf_vaporizer_state(engine_factory, advance_time):
    """Exhaled N2 accumulates at metabolic O2 flow and vaporizer_on persists across zero FGF."""
    low_flow = engine_factory(config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1), start=True)
    low_flow.circuit.composition.fio2, low_flow.circuit.composition.fin2 = 1.0, 0.0
    low_flow.set_airway_mode("ETT")
    low_flow.set_vent_power(True)
    low_flow.set_vaporizer(2.0)
    low_flow.set_fgf(0.0, 0.0)
    advance_time(low_flow, 1.0, dt=1.0, monitors=False)
    assert low_flow.circuit.vaporizer_on is True
    low_flow.set_vaporizer(0.0)
    low_flow.set_fgf(0.3, 0.0)
    advance_time(low_flow, 180.0, dt=2.0, monitors=False)
    assert low_flow.circuit.composition.fin2 > 0.15


@pytest.mark.invariant
def test_shrinking_reservoir_conserves_o2_mass():
    """Shrinking a half-full reservoir conserves O2 mass without phantom spill."""
    circuit = CircleSystem()
    circuit.reservoir_volume = 1.5
    circuit.fgf_o2 = 0.1
    circuit.composition.fio2, circuit.composition.fin2 = 0.6, 0.4
    fixed = circuit.volume - circuit.reservoir_capacity
    o2_initial = (fixed + circuit.reservoir_volume) * circuit.composition.fio2
    circuit.step(6.0, uptake_o2=0.3, uptake_agent=0.0)
    o2_final = (fixed + circuit.reservoir_volume) * circuit.composition.fio2
    assert o2_final == pytest.approx(o2_initial + (0.1 - 0.3) * 0.1, abs=1e-9)

    # Small circuits (<2 L total volume) also conserve N2 mass without an artificial 1 L floor.
    small = CircleSystem(volume_l=1.5)
    small.fgf_o2 = small.fgf_air = small.fgf_n2o = 0.0
    small.composition.fio2, small.composition.fin2 = 0.5, 0.5
    s_fixed = small.volume - small.reservoir_capacity
    n2_init = (s_fixed + small.reservoir_volume) * small.composition.fin2
    for _ in range(180):
        small.step(1.0, uptake_o2=0.25, uptake_agent=0.0)
    n2_final = (s_fixed + small.reservoir_volume) * small.composition.fin2
    assert n2_final == pytest.approx(n2_init, abs=1e-6)
    with pytest.raises(ValueError):
        CircleSystem(volume_l=0.0)
    with pytest.raises(ValueError):
        CircleSystem(volume_l=float("nan"))


@pytest.mark.invariant
def test_closed_circuit_inert_gas_stpd_conservation(engine_factory, advance_time):
    """Circle volatile/N2O uptake converts BTPS to STPD consistently with N2."""
    inert = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    inert.pk_n2o.lambda_b_g = 0.0
    inert.set_fgf(0.0, 0.0, 0.0)
    inert.circuit.reservoir_volume = 2.0
    inert.circuit.composition.fio2, inert.circuit.composition.fin2o, inert.circuit.composition.fin2 = 0.5, 0.5, 0.0
    inert.resp.equilibrate_oxygen(0.5, 1.0, inert.vent.settings.peep, fin2=0.5)
    inert._tracheal_fio2 = 0.5
    stpd = inert.resp._btps_to_stpd
    inert_0 = (
        (3.0 + inert.circuit.reservoir_volume) * (inert.circuit.composition.fin2 + inert.circuit.composition.fin2o)
        + inert.resp.frc * stpd * (inert.resp.alveolar_fn2 + inert.pk_n2o.state.p_alv)
    )
    advance_time(inert, 30.0, dt=2.0, monitors=False)
    inert_1 = (
        (3.0 + inert.circuit.reservoir_volume) * (inert.circuit.composition.fin2 + inert.circuit.composition.fin2o)
        + inert.resp.frc * stpd * (inert.resp.alveolar_fn2 + inert.pk_n2o.state.p_alv)
    )
    assert inert_1 == pytest.approx(inert_0, abs=0.02)


@pytest.mark.invariant
def test_apneic_deadspace_washin_conserves_o2_across_dt(engine_factory, advance_time):
    """Apneic oxygenation washes dead-space tracheal O2 upward across dt while conserving O2."""
    washin = []
    for dt in (0.2, 1.0):
        apneic = engine_factory(config=SimulationConfig(mode="awake", dt=dt, rng_seed=1), start=True)
        apneic.give_drug_bolus("roc", 90.0)
        advance_time(apneic, 60.0, dt=dt, monitors=False)
        apneic.set_airway_mode("ETT")
        apneic.set_fgf(0.0, 0.0, 0.0)
        apneic.circuit.reservoir_volume = 2.0
        apneic.circuit.composition.fio2, apneic.circuit.composition.fin2 = 1.0, 0.0
        assert apneic._tracheal_fio2 < 0.30
        o2_circuit_0 = (3.0 + apneic.circuit.reservoir_volume) * apneic.circuit.composition.fio2
        o2_resp_0 = apneic.resp.gas_transport.oxygen_from_air_l
        advance_time(apneic, 90.0, dt=dt, monitors=False)
        assert apneic._tracheal_fio2 > 0.65
        o2_circuit_lost = o2_circuit_0 - (3.0 + apneic.circuit.reservoir_volume) * apneic.circuit.composition.fio2
        o2_resp_gained = apneic.resp.gas_transport.oxygen_from_air_l - o2_resp_0
        assert o2_circuit_lost == pytest.approx(o2_resp_gained, abs=0.04)
        washin.append(apneic._tracheal_fio2)
    assert abs(washin[0] - washin[1]) < 0.015


@pytest.mark.invariant
def test_closed_circuit_multigas_transport_is_dt_invariant(engine_factory, advance_time):
    """Closed-circuit volatile, N2O, and N2 transport agrees across dt=0.1 and 1.0 s."""
    endpoints = []
    for dt in (0.1, 1.0):
        e = engine_factory(config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=1), start=True)
        e.give_drug_bolus("roc", 70.0)
        e.set_fgf(0.25, 0.0, 0.0)
        e.circuit.composition.fio2 = 0.50
        e.circuit.composition.fin2o = 0.30
        e.circuit.composition.fin2 = 0.18
        e.circuit.composition.fi_agent = 0.02
        advance_time(e, 60.0, dt=dt, monitors=False)
        endpoints.append((
            e.circuit.composition.fi_agent,
            e.circuit.composition.fin2o,
            e.pk_sevo.state.p_alv,
            e.pk_n2o.state.p_alv,
        ))
    assert endpoints[0][0] < 0.018 and endpoints[0][1] < 0.28
    assert endpoints[0][2] > 0.004 and endpoints[0][3] > 0.05
    assert endpoints[1][0] == pytest.approx(endpoints[0][0], abs=5e-4)
    assert endpoints[1][1:] == pytest.approx(endpoints[0][1:], abs=0.004)


@pytest.mark.invariant
def test_mixed_gas_apneic_inflow_and_copd_exchangeable_frc_conserve_gas(engine_factory, advance_time):
    """Circuit, dead space, and lung share one gas balance during mixed-gas apneic FRC expansion,
    and severe COPD uses the same exchangeable FRC change for inhaled agents and respiratory gases."""
    mixed = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True)
    mixed.set_airway_mode("ETT")
    mixed.give_drug_bolus("roc", 90.0)
    mixed.set_fgf(0.0, 0.0, 0.0)
    advance_time(mixed, 90.0, dt=1.0, monitors=False)
    assert mixed.resp.state.apnea and mixed.state.va == 0.0
    mixed.circuit.reservoir_volume = 2.0
    mixed.circuit.composition.fio2 = 0.5
    mixed.circuit.composition.fin2 = 0.5
    mixed._tracheal_fio2 = 0.21
    o2_circ_0 = (3.0 + mixed.circuit.reservoir_volume) * mixed.circuit.composition.fio2
    o2_lung_0 = mixed.resp.gas_transport.oxygen_from_air_l
    o2_ds_0 = DEADSPACE_APNEIC_STPD_L * mixed._tracheal_fio2
    mixed.aeration.frc = mixed.resp.frc + 0.5
    advance_time(mixed, 1.0, dt=1.0, monitors=False)
    o2_circ_lost = o2_circ_0 - (3.0 + mixed.circuit.reservoir_volume) * mixed.circuit.composition.fio2
    o2_lung_gained = mixed.resp.gas_transport.oxygen_from_air_l - o2_lung_0
    o2_ds_gained = DEADSPACE_APNEIC_STPD_L * mixed._tracheal_fio2 - o2_ds_0
    assert o2_circ_lost > 0.15
    assert o2_circ_lost == pytest.approx(o2_lung_gained + o2_ds_gained, abs=1e-3)

    copd = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True, copd_severity=1.0,
    )
    copd.set_airway_mode("ETT")
    copd.give_drug_bolus("roc", 90.0)
    copd.set_fgf(0.0, 0.0, 0.0)
    advance_time(copd, 90.0, dt=1.0, monitors=False)
    copd.pk_n2o.lambda_b_g = 0.0
    copd.pk_sevo.lambda_b_g = 0.0
    copd.circuit.reservoir_volume = 2.0
    copd.circuit.composition.fio2 = 0.75
    copd.circuit.composition.fin2o = 0.25
    copd.circuit.composition.fin2 = 0.0
    copd.circuit.composition.fi_agent = 0.0
    copd._tracheal_gas = (0.75, 0.0, 0.25, 0.0)
    stpd = copd.resp._btps_to_stpd
    n2o_circ_0 = (3.0 + copd.circuit.reservoir_volume) * copd.circuit.composition.fin2o
    n2o_lung_0 = copd.resp.gas_volume_l * stpd * copd.pk_n2o.state.p_alv
    n2o_ds_0 = DEADSPACE_APNEIC_STPD_L * copd._tracheal_gas[2]
    copd.aeration.frc = copd.resp.frc + 0.5
    advance_time(copd, 1.0, dt=1.0, monitors=False)
    n2o_circ_lost = n2o_circ_0 - (3.0 + copd.circuit.reservoir_volume) * copd.circuit.composition.fin2o
    n2o_lung_gained = copd.resp.gas_volume_l * stpd * copd.pk_n2o.state.p_alv - n2o_lung_0
    n2o_ds_gained = DEADSPACE_APNEIC_STPD_L * copd._tracheal_gas[2] - n2o_ds_0
    assert n2o_circ_lost > 0.03
    assert n2o_circ_lost == pytest.approx(n2o_lung_gained + n2o_ds_gained, abs=1e-3)


@pytest.mark.invariant
def test_loose_mask_low_va_preserves_inspired_agents(engine_factory):
    """Loose mask with shallow spontaneous breathing flushes dead space smoothly and preserves circuit agents."""
    eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    eng.set_airway_mode("Mask")
    eng.set_mask_seal(0.5)
    eng.circuit.composition.fio2 = 0.45
    eng.circuit.composition.fi_agent = 0.05
    eng.circuit.composition.fin2o = 0.50
    eng.circuit.composition.fin2 = 0.0
    eng._tracheal_gas = (0.95, 0.0, 0.0, 0.05)
    eng.state.va = 0.05
    eng.resp.state.apnea = False
    fi_sevo_0, fi_n2o_0 = step_machine(eng, 0.05)
    # Single 0.05 s step at VA=0.05 L/min moves ~0.04 mL into 30 mL dead space (positive, no teleport).
    assert 0.0 < fi_sevo_0 < 0.005
    assert 0.0 < fi_n2o_0 < 0.05
    # Holding circuit composition fixed, continued shallow breathing flushes dead space to 50% of circuit agent.
    fi_sevo = fi_sevo_0
    fi_n2o = fi_n2o_0
    for _ in range(300):
        eng.circuit.composition.fio2 = 0.45
        eng.circuit.composition.fi_agent = 0.05
        eng.circuit.composition.fin2o = 0.50
        eng.circuit.composition.fin2 = 0.0
        fi_sevo, fi_n2o = step_machine(eng, 1.0)
    assert fi_sevo == pytest.approx(0.025, abs=1e-3)
    assert fi_n2o == pytest.approx(0.25, abs=1e-2)

    # Dead-space washout is continuous across va = 1e-4 without draining circuit volatile into room air.
    c_base = engine_factory(config=SimulationConfig(mode="awake", rng_seed=2), start=True)
    c_base.set_airway_mode("Mask")
    c_base.set_mask_seal(0.5)
    c_base.set_fgf(0.5, 0.5, 0.0)
    c_base.circuit.composition.fio2 = 0.50
    c_base.circuit.composition.fi_agent = 0.04
    c_base.circuit.composition.fin2o = 0.0
    c_base.circuit.composition.fin2 = 0.46
    c_base._tracheal_gas = (0.21, 0.0, 0.0, 0.79)
    c_base.resp.state.apnea = False
    va_pair = []
    for va in (9.9e-5, 1.01e-4):
        c_eng = copy.deepcopy(c_base)
        c_eng.state.va = va
        f_s, _ = step_machine(c_eng, 0.5)
        va_pair.append((f_s, c_eng.circuit.composition.fi_agent))
    assert abs(va_pair[0][0] - va_pair[1][0]) < 1e-5
    assert abs(va_pair[0][1] - va_pair[1][1]) < 1e-5


def test_room_air_spontaneous_breathing_flushes_tracheal_fio2(engine_factory, advance_time):
    """Room-air spontaneous breathing on AirwayType.NONE flushes high tracheal FiO2 promptly."""
    flush = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    flush._tracheal_fio2 = 0.95
    flush.set_airway_mode("None")
    advance_time(flush, 15.0, dt=0.5, monitors=False)
    assert flush._tracheal_fio2 < 0.35


@pytest.mark.clinical
def test_szpisjak_2008_ventilator_drive_gas_demand_and_bellows_depletion(engine_factory, advance_time):
    """Szpisjak 2008: pneumatic bellows drive gas scales with VT and compliance, draining the
    O2 E-cylinder faster under O2 drive than under Air drive."""
    gs = GasSupplySystem()
    # Szpisjak 2008 bench check: RR 10, I:E 1:2 (t_I = 2 s), FGF 1 L/min, VT 500/1000 mL.
    dg_hc_500 = gs.ventilator_drive_gas_demand_l_min(
        vent_is_on=True, mode="VCV", rr=10.0, vt_l=0.5, ie_ratio=0.5, t_insp=2.0, pip_cmh2o=6.0, fgf_l_min=1.0,
    )
    dg_lc_1000 = gs.ventilator_drive_gas_demand_l_min(
        vent_is_on=True, mode="VCV", rr=10.0, vt_l=1.0, ie_ratio=0.5, t_insp=2.0, pip_cmh2o=50.0, fgf_l_min=1.0,
    )
    assert 4.4 <= dg_hc_500 <= 5.2
    assert 11.2 <= dg_lc_1000 <= 12.6

    # Integrated engine: O2-driven bellows drains the O2 E-cylinder much faster than Air-driven bellows.
    vent_o2 = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    vent_o2.set_fgf(2.0, 0.0, 0.0)
    vent_o2.set_pipeline_connected("o2", False)
    vent_o2.set_cylinder_valve("o2", True)
    vent_air = copy.deepcopy(vent_o2)
    vent_air.set_ventilator_drive_gas("air")
    advance_time(vent_o2, 600.0, dt=1.0, monitors=False)
    advance_time(vent_air, 600.0, dt=1.0, monitors=False)
    o2_used_bellows = O2_CYLINDER_CAPACITY_L - vent_o2.state.o2_cylinder_l
    o2_used_air_drive = O2_CYLINDER_CAPACITY_L - vent_air.state.o2_cylinder_l
    assert o2_used_air_drive == pytest.approx(20.0, abs=1.0)
    assert o2_used_bellows > o2_used_air_drive + 45.0
    assert vent_o2.state.o2_cylinder_psig < vent_air.state.o2_cylinder_psig - 100.0


@pytest.mark.invariant
def test_gas_supply_regulator_switchover_and_n2o_vapor_plateau():
    """Pipeline pressure above 45 psig keeps an open backup cylinder idle, drops below 45 psig
    switch to cylinder, and liquefied N2O holds 745 psig until liquid exhausts (~400 L)."""
    gs = GasSupplySystem()
    gs.o2.set_cylinder_valve(True)
    assert gs.o2.active_source == "pipeline"
    gs.step(60.0, o2_fgf=4.0, o2_flush=0.0, air_fgf=0.0, n2o_fgf=0.0, drive_demand_l_min=6.0)
    assert gs.o2.cylinder_volume_l == pytest.approx(O2_CYLINDER_CAPACITY_L)

    gs.o2.set_pipeline_pressure(30.0)
    assert gs.o2.active_source == "cylinder"
    gs.step(60.0, o2_fgf=4.0, o2_flush=0.0, air_fgf=0.0, n2o_fgf=0.0, drive_demand_l_min=6.0)
    assert gs.o2.cylinder_volume_l == pytest.approx(O2_CYLINDER_CAPACITY_L - 10.0)

    gs.n2o.set_pipeline(False)
    gs.n2o.set_cylinder_valve(True)
    gs.n2o.cylinder_volume_l = 800.0
    assert gs.n2o.cylinder_pressure_psig == pytest.approx(N2O_CYLINDER_FULL_PSIG)
    gs.n2o.cylinder_volume_l = 0.5 * N2O_LIQUID_EXHAUSTION_L
    assert gs.n2o.cylinder_pressure_psig == pytest.approx(0.5 * N2O_CYLINDER_FULL_PSIG)


def test_strict_o2_drive_stalls_bellows_while_manual_bagging_ventilates(engine_factory, advance_time):
    """Strict O2-only pneumatic bellows stalls when O2 fails, while manual bagging still ventilates."""
    strict = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    strict.set_ventilator_drive_gas("o2_only")
    strict.set_oxygen_supply_connected(False)
    advance_time(strict, 20.0, dt=0.5, monitors=False)
    assert strict.state.alarms["VentDrive"]["low"] is True
    assert strict.state.mv < 0.5
    strict.set_bag_mask_ventilation(True, rr=12.0, vt=0.5, p_max=20.0)
    advance_time(strict, 15.0, dt=0.5, monitors=False)
    assert strict.state.mv > 4.0


@pytest.mark.invariant
def test_gas_supply_failsafe_cutoff_pipeline_restore_and_low_pressure_flush():
    """cylinder_minutes_remaining hits 0 at failsafe cutoff, set_pipeline(True) restores 50 psig,
    O2 flush degrades smoothly below 25 psig, and drive gas cuts off below failsafe pressure."""
    gs = GasSupplySystem()
    gs.o2.set_pipeline(False)
    gs.o2.set_cylinder_valve(True)
    gs.o2.last_flow_l_min = 6.0
    # Near cutoff (26 psig) usable minutes are tiny; below cutoff (<25 psig) returns 0.0.
    gs.o2.cylinder_volume_l = O2_CYLINDER_CAPACITY_L * (26.0 / O2_CYLINDER_FULL_PSIG)
    rem_above = gs.o2.cylinder_minutes_remaining
    assert rem_above is not None and 0.0 < rem_above < 0.2
    gs.o2.cylinder_volume_l = O2_CYLINDER_CAPACITY_L * ((FAILSAFE_CUTOFF_PSIG - 1.0) / O2_CYLINDER_FULL_PSIG)
    assert gs.o2.cylinder_minutes_remaining == 0.0

    # Reconnecting pipeline after partial sag (<25 psig) restores nominal 50 psig.
    gs.o2.set_pipeline_pressure(20.0)
    assert gs.o2.pipeline_pressure_psig == pytest.approx(20.0)
    gs.o2.set_pipeline(True)
    assert gs.o2.pipeline_pressure_psig == pytest.approx(50.0)

    # O2 flush degrades smoothly below 25 psig rather than dropping 45 -> 0 L/min.
    gs_flush = GasSupplySystem()
    gs_flush.o2.set_pipeline_pressure(15.0)
    _, deliv_flush, _, _ = gs_flush.step(0.5, o2_fgf=0.0, o2_flush=45.0, air_fgf=0.0, n2o_fgf=0.0)
    assert 5.0 < deliv_flush < 45.0

    # Below 25 psig drive-gas pressure, pneumatic ventilator drive cuts off.
    gs_low = GasSupplySystem()
    gs_low.o2.set_pipeline_pressure(20.0)
    gs_low.set_drive_gas_mode("o2_only")
    assert gs_low.vent_drive_available is False

    # Cylinder sitting at failsafe cutoff still bleeds under ventilator drive demand.
    gs_cut = GasSupplySystem()
    gs_cut.o2.set_pipeline(False)
    gs_cut.o2.set_cylinder_valve(True)
    gs_cut.o2.cylinder_volume_l = O2_CYLINDER_CAPACITY_L * (FAILSAFE_CUTOFF_PSIG / O2_CYLINDER_FULL_PSIG) + 1e-4
    gs_cut.step(1.0, o2_fgf=0.0, o2_flush=0.0, air_fgf=0.0, n2o_fgf=0.0, drive_demand_l_min=6.0)
    assert gs_cut.o2.cylinder_pressure_psig < FAILSAFE_CUTOFF_PSIG


@pytest.mark.invariant
def test_gas_supply_switchover_and_drive_failover_dt_invariance():
    """Pipeline-to-cylinder switchover and O2-to-Air ventilator drive failover are dt-invariant."""
    vols = []
    init_vol = O2_CYLINDER_CAPACITY_L * (44.0 / O2_CYLINDER_FULL_PSIG)
    for dt in (0.5, 20.0):
        g = GasSupplySystem()
        g.o2.set_pipeline(True, pressure_psig=42.0)
        g.o2.set_cylinder_valve(True)
        g.o2.cylinder_volume_l = init_vol
        for _ in range(round(20.0 / dt)):
            g.step(dt, o2_fgf=6.0, o2_flush=0.0, air_fgf=0.0, n2o_fgf=0.0)
        vols.append(g.o2.cylinder_volume_l)
    assert vols[0] < init_vol - 0.5
    assert vols[0] == pytest.approx(vols[1], abs=1e-3)

    # Mid-step ventilator drive-gas failover (O2 cylinder exhausting -> Air cylinder) is dt-invariant.
    air_vols = []
    for dt in (0.5, 20.0):
        g = GasSupplySystem()
        g.set_drive_gas_mode("o2")
        g.o2.set_pipeline(False)
        g.o2.set_cylinder_valve(True)
        g.o2.cylinder_volume_l = O2_CYLINDER_CAPACITY_L * (FAILSAFE_CUTOFF_PSIG / O2_CYLINDER_FULL_PSIG) + 1.0
        g.air.set_pipeline(False)
        g.air.set_cylinder_valve(True)
        for _ in range(round(20.0 / dt)):
            g.step(dt, o2_fgf=0.0, o2_flush=0.0, air_fgf=0.0, n2o_fgf=0.0, drive_demand_l_min=6.0)
        air_vols.append(g.air.cylinder_volume_l)
    assert air_vols[0] < AIR_CYLINDER_CAPACITY_L - 0.5
    assert air_vols[0] == pytest.approx(air_vols[1], abs=0.05)


@pytest.mark.invariant
def test_ventilator_drive_gas_demand_under_obstruction_psv_simv_and_paused_fgf(engine_factory, advance_time):
    """Zero-VT obstructed VCV draws compression-only drive gas, PSV/SIMV spontaneous breaths consume
    drive gas, and paused set_fgf updates projected drive demand immediately."""
    gs = GasSupplySystem()
    dg_zero = gs.ventilator_drive_gas_demand_l_min(
        vent_is_on=True, mode="VCV", rr=12.0, vt_l=0.5, ie_ratio=0.5, t_insp=1.0,
        pip_cmh2o=40.0, fgf_l_min=1.0, mv_supported_l_min=0.0,
    )
    dg_full = gs.ventilator_drive_gas_demand_l_min(
        vent_is_on=True, mode="VCV", rr=12.0, vt_l=0.5, ie_ratio=0.5, t_insp=1.0,
        pip_cmh2o=40.0, fgf_l_min=1.0, mv_supported_l_min=6.0,
    )
    assert 0.2 < dg_zero < dg_full * 0.45

    base_drive = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    base_drive.set_airway_mode("ETT")
    base_drive.set_ventilator_drive_gas("o2")
    base_drive.set_vent_power(True)

    psv = copy.deepcopy(base_drive)
    psv.set_vent_settings(rr=0, vt=0.5, peep=5.0, ie="1:2", mode="PSV")
    advance_time(psv, 20.0, dt=0.5, monitors=False)
    assert psv.circuit.gas_supply.last_drive_gas_l_min > 1.0

    simv = copy.deepcopy(base_drive)
    simv.set_vent_settings(rr=6, vt=0.5, peep=5.0, ie="1:2", mode="SIMV-VC")
    advance_time(simv, 20.0, dt=0.5, monitors=False)
    assert simv.circuit.gas_supply.last_drive_gas_l_min > 1.5

    paused_fgf = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=2), start=False)
    paused_fgf.set_fgf(2.0, 0.0, 0.0)
    d_hi = paused_fgf.state.vent_drive_gas_l_min
    paused_fgf.set_fgf(0.0, 0.0, 0.0)
    assert paused_fgf.state.vent_drive_gas_l_min > d_hi + 0.5


@pytest.mark.invariant
def test_open_y_and_zero_seal_drain_bellows_monotonically(engine_factory, advance_time):
    """Open Y-piece disconnect and zero mask seal drain bellows rapidly across VCV and manual bagging."""
    base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=11), start=True)
    base.set_airway_mode("Mask")
    base.set_fgf(0.5, 0.0, 0.0)
    base.circuit.reservoir_volume = 1.5
    open_y = copy.deepcopy(base)
    open_y.set_airway_mode("None")
    open_y.set_vent_settings(mode="VCV", rr=12.0, vt=0.50, peep=5.0, ie="1:2")
    open_y.set_vent_power(True)
    advance_time(open_y, 15.0, dt=0.5, monitors=False)
    assert open_y.circuit.reservoir_volume < 0.6

    for vent_on in (True, False):
        res_by_seal = {}
        for seal in (1.0, 0.5, 0.0):
            eng = copy.deepcopy(base)
            eng.set_mask_seal(seal)
            if vent_on:
                eng.set_vent_settings(mode="VCV", rr=12.0, vt=0.50, peep=5.0, ie="1:2")
                eng.set_vent_power(True)
            else:
                eng.set_vent_power(False)
                eng.set_bag_mask_ventilation(True, rr=12.0, vt=0.50, p_max=20.0)
            advance_time(eng, 15.0, dt=0.5, monitors=False)
            res_by_seal[seal] = eng.circuit.reservoir_volume
        assert res_by_seal[0.0] <= res_by_seal[0.5] + 0.05
        assert res_by_seal[0.0] < res_by_seal[1.0] - 0.8
        assert res_by_seal[0.0] < 0.6


@pytest.mark.invariant
def test_circle_system_zero_dt_is_idempotent():
    """CircleSystem.step(0.0) leaves reservoir volume and gas composition unchanged."""
    circ = CircleSystem()
    circ.fgf_o2 = 10.0
    circ.vaporizer_setting = 2.0
    circ.vaporizer_on = True
    circ.equilibrate(0.25, fi_agent=0.02)
    snap = (circ.reservoir_volume, circ.composition.fio2, circ.composition.fi_agent)
    circ.step(0.0, uptake_o2=0.25, uptake_agent=0.02, uptake_n2o=0.0)
    assert (circ.reservoir_volume, circ.composition.fio2, circ.composition.fi_agent) == snap


def test_o2_flush_refills_bag_dilutes_agent_pressurizes_closed_apl_and_needs_o2_supply(
    engine_factory, advance_time
):
    """O2 flush bypasses the vaporizer to refill a collapsed reservoir, boosts FiO2 while diluting
    sevoflurane, spikes circuit pressure against a closed APL, and delivers nothing without O2 supply."""
    engine = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=0.2, rng_seed=1),
        start=True,
    )
    engine.set_vent_power(False)
    engine.set_airway_mode("ETT")
    engine.set_fgf(0.5, 4.5, 0.0)
    engine.set_vaporizer(4.0)
    advance_time(engine, 60.0, dt=0.2, monitors=False)
    engine.circuit.reservoir_volume = 0.2
    fio2_before = engine.circuit.composition.fio2
    sevo_before = engine.circuit.composition.fi_agent

    engine.trigger_o2_flush(1.5)
    advance_time(engine, 1.6, dt=0.2, monitors=False)
    assert engine.circuit.reservoir_volume > 1.1
    assert engine.circuit.composition.fio2 > fio2_before + 0.08
    assert engine.circuit.composition.fi_agent < sevo_before * 0.90

    # Flushing against a closed APL spikes baseline circuit pressure rapidly.
    engine.circuit.reservoir_volume = engine.circuit.reservoir_capacity
    engine.set_apl_valve(60.0)
    engine._apl_pressure = 0.0
    engine.trigger_o2_flush(2.0)
    advance_time(engine, 2.0, dt=0.2, monitors=False)
    assert engine._apl_pressure > 10.0

    # Without an O2 supply, O2 flush adds no gas to an empty bag.
    engine.set_apl_valve(0.0)
    engine.set_fgf(0.0, 0.0, 0.0)
    advance_time(engine, 10.0, dt=0.2, monitors=False)
    engine.set_oxygen_supply_connected(False)
    engine.circuit.reservoir_volume = 0.1
    res_before = engine.circuit.reservoir_volume
    engine.trigger_o2_flush(1.5)
    advance_time(engine, 1.6, dt=0.2, monitors=False)
    assert engine.circuit.delivered_o2_flush_flow() == 0.0
    assert engine.circuit.reservoir_volume < res_before + 0.05


@pytest.mark.invariant
def test_vaporizer_sub_epsilon_snaps_to_zero(engine_factory):
    """set_vaporizer(5e-7) snaps cleanly to 0.0 so sub-epsilon settings leave no residual volatile dial state."""
    vap = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=75), start=True)
    vap.set_vaporizer(5e-7)
    assert vap.vaporizer.state.setting == 0.0
    assert vap.circuit.vaporizer_setting == 0.0
    assert vap.circuit.vaporizer_on is False
    vap.set_vaporizer(2.0)
    assert vap.vaporizer.state.setting == pytest.approx(2.0)
    assert vap.circuit.vaporizer_on is True


@pytest.mark.invariant
def test_o2_flush_circuit_enrichment_is_dt_invariant(engine_factory, advance_time):
    """Triggering a 1.3 s O2 flush enriches FiO2 identically across fine (0.1 s) and coarse (1.0 s) steps."""
    fl_base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=86), start=True)
    fl_base.set_fgf(0.5, 2.0, 0.0)
    advance_time(fl_base, 30.0, dt=0.5, monitors=False)
    pre_flush_fio2 = fl_base.circuit.composition.fio2
    fl_fine = copy.deepcopy(fl_base)
    fl_coarse = copy.deepcopy(fl_base)
    fl_fine.config.dt = 0.1
    fl_coarse.config.dt = 1.0
    fl_fine.trigger_o2_flush(1.3)
    fl_coarse.trigger_o2_flush(1.3)
    advance_time(fl_fine, 3.0, dt=0.1, monitors=False)
    advance_time(fl_coarse, 3.0, dt=1.0, monitors=False)
    assert fl_fine.circuit.composition.fio2 > pre_flush_fio2 + 0.04
    assert fl_coarse.circuit.composition.fio2 == pytest.approx(fl_fine.circuit.composition.fio2, abs=0.015)
