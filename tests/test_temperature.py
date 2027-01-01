import copy
import math

import pytest

from anasim.core.projection import thermal_hypnotic_ce
from anasim.core.runtime import step_temperature
from anasim.core.state import SimulationConfig
from anasim.patient.patient import Patient
from anasim.physiology.thermal import ThermalModel


def test_anesthetized_patient_cools_and_forced_air_rewarms(engine_factory, advance_time):
    engine = engine_factory(config=SimulationConfig(mode="steady_state"), start=True)
    # Redistribution belongs to the hidden settle, not visible time.
    advance_time(engine, 0.1, dt=0.1, monitors=False)
    assert engine.state.temp_c == pytest.approx(37.0, abs=0.005)

    advance_time(engine, 5 * 60, dt=10.0, monitors=False)
    cooled = engine.state.temp_c
    assert cooled < 37.0

    engine.set_bair_hugger(43.0)
    advance_time(engine, 5 * 60, dt=10.0, monitors=False)
    assert engine.state.temp_c > cooled


def test_hypothermia_lowers_paco2_and_slows_apneic_co2_rise(engine_factory, advance_time):
    starts, rises = [], []
    for temperature in (30.0, 37.0):
        engine = engine_factory(start=True, baseline_temp=temperature)
        engine.set_airway_mode("ETT")
        engine.set_fgf(10.0, 0.0)
        engine.set_vent_power(True)
        engine.give_drug_bolus("roc", engine.patient.weight)
        advance_time(engine, 180, dt=2.0, monitors=False)
        # Apneic oxygenation keeps SaO2 up. Prior shivering and tissue stores
        # also affect the transient, so it need not scale directly with VCO2.
        start = engine.state.pa_co2
        starts.append(start)
        engine.set_vent_power(False)
        advance_time(engine, 120, dt=2.0, monitors=False)
        rises.append(engine.state.pa_co2 - start)
    assert starts[0] < starts[1]
    assert rises[0] < 0.9 * rises[1]


@pytest.mark.clinical
def test_core_drop_after_induction(patient):
    """Matsukawa 1995a: core temperature fell 1.6 ± 0.3 °C in the first hour and 2.8 ± 0.5 °C by 3 h."""
    thermal = ThermalModel(patient)
    temp_c = 37.0
    # Awake thermoregulation holds core temperature before induction.
    for _ in range(30):
        thermal.update_depth(temp_c, 0.0, 0.0)
        temp_c = thermal.step_temperature(60.0, temp_c, 0.0)
    assert temp_c == pytest.approx(37.0, abs=0.02)
    for _ in range(60):
        thermal.update_depth(temp_c, 3.5, 0.0)
        temp_c = thermal.step_temperature(60.0, temp_c, 0.0)
    assert 37.0 - temp_c == pytest.approx(1.6, abs=0.3)
    for _ in range(120):
        thermal.update_depth(temp_c, 3.5, 0.0)
        temp_c = thermal.step_temperature(60.0, temp_c, 0.0)
    assert 37.0 - temp_c == pytest.approx(2.8, abs=0.5)


@pytest.mark.clinical
def test_obese_redistribution_cooling():
    """Kurz 1995a: obesity blunts first-hour redistribution cooling (~0.4-0.6 °C vs 1.4-1.6 °C)."""
    obese = ThermalModel(Patient(age=40, weight=150.0, height=165.0, sex="female"))
    temp_ob = 37.0
    for _ in range(60):
        obese.update_depth(temp_ob, 3.5, 0.0)
        temp_ob = obese.step_temperature(60.0, temp_ob, 0.0)
    assert 0.30 < 37.0 - temp_ob < 0.80


@pytest.mark.invariant
def test_balanced_steady_state_mac_parity_and_hypothermic_abg_warming(engine_factory):
    """Balanced steady-state starts at uniform MAC across baseline temperatures, and
    draw_blood_gas() anaerobically warms hypothermic samples to 37 °C without double-warming."""
    engines = [
        engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=1),
            start=True,
            baseline_temp=temp,
        )
        for temp in (32.0, 37.0, 39.0)
    ]
    macs = [eng.state.mac for eng in engines]
    assert macs[0] == pytest.approx(macs[1], abs=0.02)
    assert macs[2] == pytest.approx(macs[1], abs=0.02)

    hypo = engines[0]
    assert hypo.hemo._shiver_level == pytest.approx(hypo.thermal.shiver_level, abs=1e-6)
    abg = hypo.draw_blood_gas()
    assert abg.pa_co2 == pytest.approx(hypo.resp._blood_pressures[1], rel=1e-6)
    assert abg.ph == pytest.approx(hypo.resp._blood_ph[1], abs=1e-6)
    assert abg.pa_co2 > hypo.state.pa_co2 + 3.0
    assert abg.pao2 > hypo.state.pao2
    assert abg.ph < hypo.state.ph - 0.04


@pytest.mark.invariant
def test_awake_febrile_baseline_holds_setpoint():
    """Awake febrile baseline_temp holds its setpoint without cooling toward 37 °C."""
    febrile = ThermalModel(Patient(baseline_temp=38.5))
    temp_f = 38.5
    for _ in range(30):
        febrile.update_depth(temp_f, 0.0, 0.0)
        temp_f = febrile.step_temperature(60.0, temp_f, 0.0)
    assert temp_f == pytest.approx(38.5, abs=0.03)


@pytest.mark.invariant
def test_zero_flow_arrest_accelerates_passive_core_cooling(engine_factory, advance_time):
    """Core cooling continues faster during zero-flow arrest than perfused normothermia."""
    perfused = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    arrested = copy.deepcopy(perfused)
    arrested.set_rhythm("VFIB")
    advance_time(perfused, 600, dt=10.0, monitors=False)
    advance_time(arrested, 600, dt=10.0, monitors=False)
    assert arrested.state.temp_c < perfused.state.temp_c - 0.05


@pytest.mark.clinical
@pytest.mark.invariant
def test_thermal_etomidate_age_invariance(engine_factory):
    """Etomidate thermal redistribution equivalent does not double-scale with BIS age_factor,
    steady-state TIVA normalizes propofol thermal depth across age while preserving the
    downward elderly vasoconstriction shift (Ozaki 1997), balanced anesthesia matches TIVA
    metabolic suppression (Jakobsson 2019), and age-40 conductance ratio is sex-invariant
    (Kurz 1995a; Ozaki 1997)."""
    young = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), age=25)
    elderly = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), age=80)
    young.state.etomidate_ce = elderly.state.etomidate_ce = 0.4
    assert thermal_hypnotic_ce(young) == pytest.approx(thermal_hypnotic_ce(elderly), rel=1e-9)

    # Steady-state TIVA keeps age-invariant depth_index/metabolic_factor and lower elderly VC threshold.
    tiva_25 = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1), start=True, age=25,
    )
    tiva_75 = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1), start=True, age=75,
    )
    assert tiva_75.thermal.depth_index == pytest.approx(tiva_25.thermal.depth_index, abs=0.02)
    assert tiva_75.thermal.metabolic_factor == pytest.approx(tiva_25.thermal.metabolic_factor, abs=0.01)
    assert tiva_75.thermal.vasoconstriction_threshold() < tiva_25.thermal.vasoconstriction_threshold() - 0.25

    # Steady-state propofol TIVA and balanced sevoflurane reach similar metabolic suppression (Jakobsson 2019).
    bal_40 = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=1), start=True, age=40,
    )
    tiva_40 = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1), start=True, age=40,
    )
    assert tiva_40.thermal.metabolic_factor == pytest.approx(bal_40.thermal.metabolic_factor, abs=0.015)

    # Anesthetized-to-awake conductance ratio is sex-invariant at age 40 (Kurz 1995a; Ozaki 1997),
    # while aging above 60 lowers heat production without adding skin insulation (Ozaki 1997).
    tm_40m = ThermalModel(Patient(age=40, weight=70, height=170, sex="male"))
    tm_40f = ThermalModel(Patient(age=40, weight=58, height=160, sex="female"))
    tm_75m = ThermalModel(Patient(age=75, weight=70, height=170, sex="male"))
    assert (tm_40f._anesthetized_conductance / tm_40f.awake_conductance) == pytest.approx(
        tm_40m._anesthetized_conductance / tm_40m.awake_conductance, rel=1e-9,
    )
    assert tm_75m._anesthetized_conductance == pytest.approx(tm_40m._anesthetized_conductance, rel=1e-9)


@pytest.mark.invariant
def test_hypothermia_preserves_etco2_gradient_and_alpha_stat_ionized_calcium(engine_factory, advance_time):
    """During hypothermia, published EtCO2 stays at or below in-vivo PaCO2 and ionized calcium
    tracks 37 C alpha-stat pH rather than shifting artificially with in-vivo pH."""
    engine = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    ica_37 = engine.state.ionized_calcium
    ph_37 = engine.state.ph
    engine.state.temp_c = 30.0
    advance_time(engine, 10, dt=1.0, monitors=False)
    assert engine.state.ph > ph_37 + 0.05
    assert engine.state.etco2 <= engine.state.pa_co2
    assert engine.state.ionized_calcium == pytest.approx(ica_37, abs=0.05)


def test_severe_hypothermia_bradycardia_narcosis_bradypnea_and_no_shivering(engine_factory, advance_time):
    """Severe hypothermia (27.5 C) depresses sinus HR, abolishes shivering, and induces cold narcosis and bradypnea."""
    cold = engine_factory(
        config=SimulationConfig(mode="awake", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True,
        baseline_temp=27.5,
    )
    assert cold.state.hr < 55.0
    assert cold.state.shivering == 0.0
    advance_time(cold, 120.0, dt=1.0, monitors=False)
    assert cold.state.hr < 55.0
    assert cold.state.shivering == 0.0
    assert cold.state.loc > 0.85
    assert cold.state.bis < 65.0
    assert cold.state.rr < 9.0
    assert cold.state.pa_co2 > 28.0


def test_iv_fluid_and_prbc_thermal_load_and_fluid_warmer(engine_factory, advance_time):
    """Unwarmed crystalloid and cold PRBC cool core temperature; enabling the fluid warmer prevents cooling;
    fluid thermal load stays queued during zero perfusion and washes in smoothly on ROSC."""
    unwarmed = engine_factory(
        config=SimulationConfig(mode="steady_state", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True,
    )
    warmed = copy.deepcopy(unwarmed)
    warmed.set_fluid_warmer(True)
    for eng in (unwarmed, warmed):
        eng.fluid_infusion_rate_ml_min = 250.0
        eng.blood_infusion_rate_ml_min = 250.0
        eng.give_fluid(2000.0)
        eng.give_blood(600.0)
    advance_time(unwarmed, 600.0, dt=10.0, monitors=False)
    advance_time(warmed, 600.0, dt=10.0, monitors=False)
    assert unwarmed.state.temp_c < warmed.state.temp_c - 0.55

    # Fluid thermal heat stays queued during zero perfusion and washes in smoothly on ROSC.
    th = ThermalModel(Patient())
    th.add_fluid_heat_j(1000.0, 6.0, 37.0, is_blood=True)
    queued_j = th._pending_fluid_heat_j
    assert queued_j < -1e4
    th.step_temperature(1.0, 37.0, 0.0, perfusing=False, circulation=0.0)
    assert th._pending_fluid_heat_j == pytest.approx(queued_j, rel=1e-9)
    t_rosc = th.step_temperature(1.0, 37.0, 0.0, perfusing=True, circulation=1.0)
    assert queued_j < th._pending_fluid_heat_j < 0.0
    assert 37.0 - t_rosc < 0.08
    for _ in range(120):
        t_rosc = th.step_temperature(1.0, t_rosc, 0.0, perfusing=True, circulation=1.0)
    assert abs(th._pending_fluid_heat_j) < 100.0


@pytest.mark.clinical
def test_hypothermia_slows_propofol_pk_and_rocuronium_recovery(engine_factory, advance_time):
    """Mild hypothermia (33 C vs 37 C) raises propofol Cp (Leslie 1995) and prolongs rocuronium (extrapolated from vecuronium in Caldwell 2000 and hypothermic CPB in Smeulers 1995)."""
    warm = engine_factory(
        config=SimulationConfig(mode="awake", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True,
        baseline_temp=37.0,
    )
    cold = engine_factory(
        config=SimulationConfig(mode="awake", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True,
        baseline_temp=33.0,
    )
    for eng in (warm, cold):
        eng.set_airway_mode("ETT")
        eng.set_vent_settings(rr=12, vt=0.5, peep=5, ie="1:2", mode="VCV")
        eng.set_vent_power(True)
        eng.set_drug_rate("propofol", 100.0)
        eng.set_drug_rate("remi", 0.25)
        eng.give_drug_bolus("roc", 0.6 * eng.patient.weight)

    # Verify 10 min full-engine hypothermic PK/NMBA wiring, then step PK/TOF directly to 45 min.
    for _ in range(60):
        warm.state.temp_c = 37.0
        cold.state.temp_c = 33.0
        advance_time(warm, 10.0, dt=10.0, monitors=False)
        advance_time(cold, 10.0, dt=10.0, monitors=False)
    for eng, t_fixed in ((warm, 37.0), (cold, 33.0)):
        p_pk = eng.pk["propofol"]
        r_pk = eng.pk["roc"]
        p_rate = eng.infusion_rates["propofol"]
        for _ in range(210):
            p_pk.step(10.0, p_rate)
            r_pk.step(10.0, 0.0)
            eng.tof_pd.step_recovery(10.0, r_pk)
        eng.state.temp_c = t_fixed
        advance_time(eng, 10.0, dt=10.0, monitors=False)
    assert cold.state.propofol_cp > warm.state.propofol_cp * 1.15
    assert cold.state.tof < warm.state.tof - 15.0


def test_awake_sepsis_fever_plateaus_with_active_sweating(engine_factory, advance_time):
    """Active sweating and cutaneous vasodilation regulate awake sepsis fever within 38.0-39.8 C."""
    sepsis = engine_factory(
        config=SimulationConfig(mode="awake", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True,
    )
    sepsis.start_sepsis()
    advance_time(sepsis, 1200.0, dt=10.0, monitors=False)
    assert sepsis.state.temp_c > 37.12
    # Continue thermal equilibrium directly for the remaining 5h40m at full sepsis severity.
    temp_c = sepsis.state.temp_c
    for _ in range(340):
        temp_c = sepsis.thermal.step_temperature(
            60.0,
            temp_c,
            0.0,
            sepsis_severity=sepsis.sepsis.severity,
        )
    assert 38.0 < temp_c < 39.8


@pytest.mark.clinical
def test_ketamine_spares_redistribution_hypothermia_vs_propofol(engine_factory, advance_time):
    """Ketamine preserves vasoconstriction and loses less core heat than propofol (Ikeda 2001)."""
    ket = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    ket.set_airway_mode("ETT")
    ket.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    ket.set_vent_power(True)
    ket.give_drug_bolus("roc", 0.6 * ket.patient.weight)
    ket.set_drug_rate("roc", 10.0)
    prop = copy.deepcopy(ket)
    ket.give_drug_bolus("ketamine", 140.0)
    ket.set_drug_rate("ketamine", 30.0)
    prop.give_drug_bolus("propofol", 140.0)
    prop.set_drug_rate("propofol", 120.0)
    # Verify 10 min full-engine induction wiring, then continue ThermalModel directly to 60 min.
    advance_time(ket, 600.0, dt=10.0, monitors=False)
    advance_time(prop, 600.0, dt=10.0, monitors=False)
    for eng in (ket, prop):
        hyp = thermal_hypnotic_ce(eng)
        temp_c = eng.state.temp_c
        for _ in range(50):
            eng.thermal.update_depth(temp_c, hyp, 0.0)
            temp_c = eng.thermal.step_temperature(60.0, temp_c, 0.0)
        eng.state.temp_c = temp_c
    assert ket.state.temp_c > prop.state.temp_c + 0.25


def test_awake_hypothermia_vasoconstricts_and_shivers_while_36_1c_stays_quiet(engine_factory, advance_time):
    """Normothermic 36.1 C stays quiet while cold 35.0 C awake startup retains vasoconstriction and shivering."""
    normo = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True, baseline_temp=36.1)
    advance_time(normo, 60.0, dt=2.0, monitors=False)
    assert normo.state.shivering == 0.0

    cold = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True, baseline_temp=35.0)
    assert cold.state.shivering > 0.35
    assert cold.state.mv > 8.5
    assert cold.state.pa_co2 < 46.0
    # Starting hypothermic awake (35.0 C) still vasoconstricts relative to a 37.0 C threshold anchor.
    cold_t = cold.thermal.step_temperature(600.0, 35.0, 0.0)
    assert cold_t > 35.0


def test_vfib_with_cpr_abolishes_shivering_and_suppresses_sweating(engine_factory, advance_time):
    """VFIB with CPR halts cold shivering and suppresses hypothalamic sweating during hyperthermia."""
    cold = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True, baseline_temp=35.0)
    cold.set_rhythm("VFIB")
    cold.set_chest_compressions(True)
    advance_time(cold, 60.0, dt=1.0, monitors=False)
    assert cold.state.shivering == 0.0
    assert cold.thermal.shiver_level == 0.0

    hot = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True, baseline_temp=37.0)
    hot.state.temp_c = 39.5
    perfusing = copy.deepcopy(hot)
    hot.set_rhythm("VFIB")
    hot.set_chest_compressions(True)
    t_hot_0 = hot.state.temp_c
    advance_time(hot, 120.0, dt=1.0, monitors=False)
    advance_time(perfusing, 120.0, dt=1.0, monitors=False)
    assert t_hot_0 - hot.state.temp_c < 0.05
    assert perfusing.state.temp_c < hot.state.temp_c - 0.05


@pytest.mark.invariant
def test_vasoconstriction_threshold_stays_above_shivering_across_ages_and_depth():
    """Vasoconstriction threshold stays >= shivering threshold + 0.50 C across adult ages and anesthetic states."""
    for age in (25.0, 45.0, 60.0, 75.0, 82.0):
        thermal = ThermalModel(Patient(age=age))
        for depth in (0.0, 0.5, 1.0):
            for op in (0.0, 0.8):
                for nx_vc, nx_sh in ((0.0, 0.0), (0.45, 0.55)):
                    vc = thermal.vasoconstriction_threshold(op, nx_vc, depth_index=depth)
                    sh = thermal.shivering_threshold(op, nx_sh, depth_index=depth)
                    assert vc >= sh + 0.50


def test_paralysis_stops_shivering_and_reduces_co2_production(engine_factory, advance_time):
    engine = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=123), start=True, baseline_temp=35.0, baseline_rr=0.0
    )
    # Hold ventilation constant to distinguish metabolism from respiratory compensation.
    engine.set_airway_mode("ETT")
    engine.set_vent_settings(mode="VCV", rr=12, vt=0.5, peep=5, ie="1:2")
    engine.set_vent_power(True)
    advance_time(engine, 1.0, dt=1.0, monitors=False)
    assert engine.state.shivering > 0.02
    advance_time(engine, 299.0, dt=2.0, monitors=False)
    assert engine.state.shivering > 0.4
    shivering_co2, ventilation = engine.state.pa_co2, engine.state.mv
    shivering_metabolism = engine.thermal.metabolic_factor

    engine.give_drug_bolus("roc", 0.8 * engine.patient.weight)
    advance_time(engine, 360.0, dt=2.0, monitors=False)
    assert engine.state.tof < 5.0
    assert engine.state.shivering < 0.1
    assert engine.state.temp_c < 36.0
    assert engine.state.mv == pytest.approx(ventilation, rel=0.02)
    assert engine.thermal.metabolic_factor < 0.7 * shivering_metabolism
    # Stored CO2 continues returning after metabolic production falls.
    assert engine.state.pa_co2 < shivering_co2


@pytest.mark.clinical
def test_shivering_recruits_hr_and_co_without_severe_lactic_acidosis(engine_factory, advance_time):
    """Ralley 1988: Healthy shivering patients recruit HR and CO aerobically instead of severe lactic acidosis."""
    healthy = engine_factory(
        config=SimulationConfig(mode="awake", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True,
        baseline_temp=34.8,
    )
    normo = engine_factory(
        config=SimulationConfig(mode="awake", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True,
        baseline_temp=37.0,
    )
    assert healthy.state.shivering > 0.4
    advance_time(healthy, 600.0, dt=2.0, monitors=False)
    advance_time(normo, 600.0, dt=2.0, monitors=False)
    assert healthy.state.hr > normo.state.hr + 15.0
    assert healthy.state.co > normo.state.co * 1.25
    assert healthy.state.lactate < 2.5


@pytest.mark.invariant
def test_normothermic_va_ecmo_holds_37c_and_stop_resumes_ga_cooling(engine_factory, advance_time):
    """Normothermic VA ECMO holds 37.0 C without drift, and stopping brief normothermic ECMO
    disengages extracorporeal thermal mode so GA cooling resumes."""
    normo = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    normo.start_va_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    advance_time(normo, 300.0, dt=15.0, monitors=False)
    for _ in range(50):
        step_temperature(normo, 30.0)
    assert abs(normo.state.temp_c - 37.0) < 0.05

    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=2.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    eng.start_va_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=3.0, water_target_c=37.0, prime_volume_ml=0.0)
    advance_time(eng, 60.0, dt=2.0, monitors=False)
    eng.stop_extracorporeal(reinfuse=False)
    t_after_stop = eng.state.temp_c
    advance_time(eng, 300.0, dt=15.0, monitors=False)
    for _ in range(50):
        step_temperature(eng, 30.0)
    assert eng.state.temp_c < t_after_stop - 0.15


def test_dhca_18c_cpb_cooling_reaches_below_22c(engine_factory, advance_time):
    """Deep hypothermic CPB (18 C target) cools core temperature below 22 C."""
    dhca = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=2.0, rng_seed=2, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    dhca.give_drug_bolus("heparin", 300.0 * dhca.patient.weight)
    dhca.start_cpb(blood_flow_l_min=4.5, water_target_c=18.0)
    dhca.set_vent_power(False)
    advance_time(dhca, 300.0, dt=15.0, monitors=False)
    for _ in range(60):
        step_temperature(dhca, 30.0, cpb_mean_flow_l_min=4.5)
    assert dhca.state.temp_c < 22.0


@pytest.mark.invariant
def test_surface_cooling_floor_and_two_compartment_peripheral_seeding():
    """Surface cooling respects temp_min_c floor and two-compartment seeding reflects active warming or cooling."""
    tm = ThermalModel(Patient())
    t_floor = tm.step_temperature(60.0, tm.tuning.temp_min_c, 0.0, surface_cooling=True)
    assert t_floor >= tm.tuning.temp_min_c
    t_cool = tm.step_temperature(60.0, 37.0, 0.0, surface_cooling=True)
    t_none = tm.step_temperature(60.0, 37.0, 0.0, surface_cooling=False)
    assert t_cool < t_none

    tm_base, tm_cool, tm_warm = ThermalModel(Patient()), ThermalModel(Patient()), ThermalModel(Patient())
    tm_base.step_temperature(1.0, 37.0, 0.0, surface_cooling=False, extracorporeal_active=True)
    tm_cool.step_temperature(1.0, 37.0, 0.0, surface_cooling=True, extracorporeal_active=True)
    tm_warm.step_temperature(1.0, 37.0, 43.0, surface_cooling=False, extracorporeal_active=True)
    assert tm_cool.peripheral_temp_c < tm_base.peripheral_temp_c < tm_warm.peripheral_temp_c


@pytest.mark.invariant
def test_tiva_startup_lowers_propofol_infusion_rate_in_hypothermia(engine_factory):
    """TIVA steady-state startup uses a lower propofol infusion rate in hypothermia while
    slowed clearance yields higher settled propofol Ce and deeper BIS."""
    tiva_37 = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1),
        baseline_temp=37.0,
    )
    tiva_33 = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1),
        baseline_temp=33.0,
    )
    assert tiva_33.infusion_rates["propofol"] < tiva_37.infusion_rates["propofol"]
    assert tiva_33.state.propofol_ce > tiva_37.state.propofol_ce + 0.1
    assert tiva_33.state.bis < tiva_37.state.bis - 2.0


@pytest.mark.invariant
def test_zero_flow_arrest_cools_core_and_low_flow_rates_stay_continuous():
    """Zero-flow arrest cools core despite forced-air warming and core/peripheral rates stay continuous across 0.30 L/min."""
    tm = ThermalModel(Patient(baseline_temp=34.0))
    t_core = 34.0
    for _ in range(60):
        t_core = tm.step_temperature(
            10.0, t_core, 43.0, oxygen_supply_fraction=0.0, circulation=0.0, perfusing=False,
        )
    assert t_core < 34.0

    deltas = []
    for co in (0.299, 0.301):
        m = ThermalModel(Patient(baseline_temp=34.0))
        circ = co / 5.0
        m.step_temperature(1.0, 34.0, 43.0, circulation=circ, perfusing=co >= 0.30, extracorporeal_active=True)
        t0, p0 = 34.0, m.peripheral_temp_c
        t1 = m.step_temperature(
            10.0, t0, 43.0, circulation=circ, perfusing=co >= 0.30, extracorporeal_active=True,
        )
        deltas.append((t1 - t0, m.peripheral_temp_c - p0))
    assert abs(deltas[0][0] - deltas[1][0]) < 0.01
    assert abs(deltas[0][1] - deltas[1][1]) < 0.02


@pytest.mark.clinical
def test_sepsis_raises_thermoregulatory_thresholds_lenhardt_1999():
    """Lenhardt 1999 (IL-2 pyrogen under desflurane, extrapolated to sepsis and volatile depth):
    pyrogen shifts vasoconstriction and shivering thresholds upward synchronously and offsets
    moderate volatile anesthetic threshold depression."""
    tm = ThermalModel(Patient())
    vc_awake = tm.vasoconstriction_threshold(0.0, 0.0, depth_index=0.0)
    vc_sepsis = tm.vasoconstriction_threshold(0.0, 0.0, depth_index=0.0, sepsis_severity=1.0)
    vc_sevo = tm.vasoconstriction_threshold(0.0, 0.0, depth_index=0.6)
    vc_sevo_sepsis = tm.vasoconstriction_threshold(0.0, 0.0, depth_index=0.6, sepsis_severity=1.0)
    assert 1.0 <= vc_sepsis - vc_awake <= 2.0
    assert vc_sevo_sepsis > vc_sevo + 0.8

    # Shivering triggers at a higher core temperature during sepsis than normothermia.
    tm_ctrl, tm_sep = ThermalModel(Patient()), ThermalModel(Patient())
    for _ in range(60):
        tm_ctrl.step_shivering(5.0, 36.6, 98.0, 0.0, 1.0, 0.0, sepsis_severity=0.0)
        tm_sep.step_shivering(5.0, 36.6, 98.0, 0.0, 1.0, 0.0, sepsis_severity=1.0)
    assert tm_sep.shiver_level > tm_ctrl.shiver_level + 0.2


@pytest.mark.invariant
def test_zero_flow_hx_off_va_ecmo_matches_baseline_cooling(engine_factory, advance_time):
    """Zero-flow, zero-prime, HX-off VA-ECMO matches non-ECMO thermal evolution."""
    base = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=5),
        start=True,
    )
    ecmo = copy.deepcopy(base)
    ecmo.start_va_ecmo(
        blood_flow_l_min=0.0, sweep_gas_l_min=0.0, prime_volume_ml=0.0, heater_cooler_on=False,
    )
    advance_time(base, 300.0, dt=10.0, monitors=False)
    advance_time(ecmo, 300.0, dt=10.0, monitors=False)
    assert abs(ecmo.state.temp_c - base.state.temp_c) < 0.02


@pytest.mark.invariant
def test_two_compartment_afterdrop_is_dt_invariant():
    """Two-compartment extracorporeal cooling and post-bypass afterdrop are dt-invariant."""
    temps = []
    for dt in (0.5, 5.0):
        tm = ThermalModel(Patient())
        t_c = 37.0
        for _ in range(round(300.0 / dt)):
            t_c = tm.step_temperature(
                dt, t_c, 0.0, extracorporeal_active=True,
                extracorporeal_heat_w=-250.0, circulation=0.9,
            )
        for _ in range(round(300.0 / dt)):
            t_c = tm.step_temperature(
                dt, t_c, 0.0, extracorporeal_active=False, circulation=0.9,
            )
        temps.append((t_c, tm.peripheral_temp_c))
    assert abs(temps[0][0] - temps[1][0]) < 0.03
    assert abs(temps[0][1] - temps[1][1]) < 0.05


@pytest.mark.invariant
def test_zero_flow_surface_cooling_cools_shell_and_aligns_compartment_models():
    """Zero-flow surface cooling cools the peripheral shell without a core jump and keeps 1-cpt/2-cpt shells aligned."""
    tm1, tm2 = ThermalModel(Patient(baseline_temp=37.0)), ThermalModel(Patient(baseline_temp=37.0))
    t1 = tm1.step_temperature(60.0, 37.0, 0.0, surface_cooling=True, circulation=0.0, perfusing=False)
    t2 = tm2.step_temperature(60.0, 37.0, 0.0, surface_cooling=False, circulation=0.0, perfusing=False)
    assert tm1.peripheral_temp_c < tm2.peripheral_temp_c - 0.05
    assert abs(t1 - t2) < 0.05

    p_1cpt, p_2cpt = ThermalModel(Patient(baseline_temp=37.0)), ThermalModel(Patient(baseline_temp=37.0))
    p_1cpt.add_fluid_heat_j(1000.0, 18.0, 37.0)
    p_2cpt.add_fluid_heat_j(1000.0, 18.0, 37.0)
    p_1cpt.step_temperature(60.0, 37.0, 0.0, surface_cooling=True, circulation=0.0, perfusing=False)
    p_2cpt.step_temperature(
        60.0, 37.0, 0.0, surface_cooling=True, circulation=0.0, perfusing=False, extracorporeal_active=1.0,
    )
    assert abs(p_1cpt.peripheral_temp_c - p_2cpt.peripheral_temp_c) < 0.05


@pytest.mark.clinical
def test_ozaki_1997_elderly_vasoconstriction_threshold_shift(engine_factory, advance_time):
    """Ozaki 1997 (n=25, 60-80 vs 30-50 yr under 50% N2O / 1% sevoflurane): elderly vasoconstriction threshold shifts ~0.8 °C lower."""
    young = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=1.0, rng_seed=1),
        start=True,
        age=45.0,
    )
    elderly = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=1.0, rng_seed=1),
        start=True,
        age=73.0,
    )
    advance_time(young, 10.0, dt=1.0, monitors=False)
    advance_time(elderly, 10.0, dt=1.0, monitors=False)
    y_thresh = young.thermal.vasoconstriction_threshold()
    e_thresh = elderly.thermal.vasoconstriction_threshold()
    assert 0.35 <= y_thresh - e_thresh <= 0.85
    y_loss = young.thermal.step_temperature(60.0, 34.4, 0.0, perfusing=True)
    e_loss = elderly.thermal.step_temperature(60.0, 34.4, 0.0, perfusing=True)
    assert e_loss < y_loss


@pytest.mark.clinical
def test_stecker_2001_deep_hypothermia_bis_suppression():
    """Stecker 2001 (n=47 DHCA): EEG silence occurs at 17.8 +/- 4 °C NP (20.6 +/- 5 °C central)."""
    from anasim.patient.pd.anesthesia import BISModel

    p = Patient(age=55, weight=75, height=175, sex="male")
    bis = BISModel(p)
    assert 15.0 <= bis.compute_bis(2.5, temp_c=25.0) <= 35.0
    assert bis.compute_bis(2.5, temp_c=21.0) < bis.compute_bis(2.5, temp_c=25.0)
    assert bis.compute_bis(2.5, temp_c=18.0) < 1.0


@pytest.mark.invariant
def test_one_compartment_conserves_extracorporeal_heat_and_blends_smoothly_across_hx_power(
    engine_factory, advance_time,
):
    """One-compartment ThermalModel conserves extracorporeal_heat_w and blends smoothly into the
    two-compartment shell across low heat-exchanger power."""
    tm = ThermalModel(Patient())
    t_cool = tm.step_temperature(60.0, 37.0, 0.0, extracorporeal_heat_w=-500.0, extracorporeal_active=False)
    assert t_cool < 36.92

    e_lo = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=19), start=True)
    e_hi = copy.deepcopy(e_lo)
    e_lo.start_va_ecmo(blood_flow_l_min=0.0179, prime_volume_ml=0.0, heater_cooler_on=True, water_target_c=30.0)
    e_hi.start_va_ecmo(blood_flow_l_min=0.0180, prime_volume_ml=0.0, heater_cooler_on=True, water_target_c=30.0)
    t0 = e_lo.state.temp_c
    advance_time(e_lo, 60.0, dt=1.0, monitors=False)
    advance_time(e_hi, 60.0, dt=1.0, monitors=False)
    dt_lo = e_lo.state.temp_c - t0
    dt_hi = e_hi.state.temp_c - t0
    assert abs(dt_hi - dt_lo) < 0.0005


@pytest.mark.invariant
def test_one_and_two_compartment_zero_hx_continuity():
    """At zero heat-exchanger power, 1-cpt and 2-cpt agree on cold IV enthalpy, arrest cooling, and DHCA warming."""
    tm1 = ThermalModel(Patient())
    tm2 = ThermalModel(Patient())
    tm1.add_fluid_heat_j(1000.0, 6.0, 37.0, is_blood=True)
    tm2.add_fluid_heat_j(1000.0, 6.0, 37.0, is_blood=True)
    dt_iv1 = tm1.step_temperature(60.0, 37.0, 0.0, extracorporeal_active=0.0) - 37.0
    dt_iv2 = tm2.step_temperature(60.0, 37.0, 0.0, extracorporeal_active=1.0) - 37.0
    assert dt_iv2 == pytest.approx(dt_iv1, rel=0.02)

    tm_arr = ThermalModel(Patient())
    t_arr_cool = tm_arr.step_temperature(
        60.0, 38.0, 0.0, surface_cooling=True, circulation=0.0, extracorporeal_active=1.0, extracorporeal_heat_w=0.0,
    )
    assert t_arr_cool < 38.0

    tm_dhca1 = ThermalModel(Patient(baseline_temp=25.0))
    tm_dhca2 = ThermalModel(Patient(baseline_temp=25.0))
    t_d1 = tm_dhca1.step_temperature(600.0, 25.0, 43.0, extracorporeal_active=0.0, extracorporeal_heat_w=0.0)
    t_d2 = tm_dhca2.step_temperature(600.0, 25.0, 43.0, extracorporeal_active=1.0, extracorporeal_heat_w=0.0)
    assert t_d1 > 25.0 and t_d2 > 25.0
    assert (t_d2 - 25.0) < 2.0 * max(0.05, t_d1 - 25.0)


@pytest.mark.invariant
def test_discarding_cpb_clears_pending_cardioplegia_heat(engine_factory, advance_time):
    """Discarding CPB (reinfuse=False) clears pending flushed cardioplegia and extracorporeal heat."""
    cpb = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=23), start=True)
    cpb.start_cpb(blood_flow_l_min=4.5, prime_volume_ml=1200.0, heater_cooler_on=False)
    cpb.set_ecmo_flow(0.0)
    cpb.set_cpb_cross_clamp(True)
    cpb.give_cardioplegia("del_nido", volume_ml=500.0, flow_ml_min=300.0, temp_c=8.0)
    advance_time(cpb, 30.0, dt=1.0, monitors=False)
    assert cpb._pending_cpg_heat_j < 0.0
    cpb.stop_extracorporeal(reinfuse=False, reinfuse_reservoir=False)
    assert cpb._pending_cpg_heat_j == 0.0
    assert cpb.thermal._pending_ec_heat_j == 0.0


@pytest.mark.invariant
def test_rapid_cooling_syncs_in_vivo_blood_gases_same_step(engine_factory, advance_time):
    """Rapid CPB cooling updates in-vivo temperature-corrected PaCO2 and PaO2 before projection."""
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=20), start=True)
    temp0, po0 = eng.state.temp_c, eng.state.pao2
    eng.start_cpb(blood_flow_l_min=4.5, prime_volume_ml=0.0)
    eng.set_ecmo_heater_cooler(True, 20.0)
    advance_time(eng, 2.0, dt=2.0, monitors=False)
    assert eng.state.temp_c < temp0 - 0.01
    assert abs(eng.state.pao2 - po0) > 5.0
    pco1, po1 = eng.state.pa_co2, eng.state.pao2
    advance_time(eng, 0.01, dt=0.01, monitors=False)
    assert abs(eng.state.pa_co2 - pco1) < 0.03
    assert abs(eng.state.pao2 - po1) < 0.15


@pytest.mark.invariant
def test_zero_flow_sync_temperature_and_hypothermic_1cpt_hx_continuity(engine_factory):
    """Zero-flow sync_temperature updates anaerobic pool-1 PaO2, and hypothermic 1-cpt stays continuous at Q_hx=0."""
    vf = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=21), start=True)
    vf.set_rhythm("VFIB")
    po2_37 = vf.resp.state.p_arterial_o2
    vf.resp.sync_temperature(30.0, circulation=0.0)
    assert vf.resp.state.p_arterial_o2 < po2_37 - 20.0

    t_neg = ThermalModel(Patient()).step_temperature(
        1.0, 22.0, 0.0, False, extracorporeal_heat_w=-5.0, extracorporeal_active=0.2,
    )
    t_pos = ThermalModel(Patient()).step_temperature(
        1.0, 22.0, 0.0, False, extracorporeal_heat_w=0.5, extracorporeal_active=0.02,
    )
    assert abs(t_pos - t_neg) < 0.1


@pytest.mark.invariant
def test_hypothermic_startup_rewarming_is_path_independent_for_thermal_and_respiratory_baselines(
    engine_factory, advance_time,
):
    """Starting hypothermic (25-30 C) and rewarming to 37 C does not permanently inflate thermal
    conductance or shift the respiratory apneic/resting PaCO2 threshold."""
    # Thermal conductance anchored at normothermia rather than inflated by 25 C baseline.
    tm_cold = ThermalModel(Patient(baseline_temp=25.0))
    tm_norm = ThermalModel(Patient(baseline_temp=37.0))
    assert tm_cold.awake_conductance == pytest.approx(tm_norm.awake_conductance, rel=0.05)

    # Respiratory resting PaCO2 under propofol after rewarming from 30 C matches normothermic control.
    cold = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=22), start=True, baseline_temp=30.0)
    norm = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=22), start=True, baseline_temp=37.0)
    cold.state.temp_c = 37.0
    cold.resp.sync_temperature(37.0)
    for eng in (cold, norm):
        eng.pk["propofol"].state.ce = eng.pk["propofol"].state.ce_response = 2.0
    advance_time(cold, 60.0, dt=1.0, monitors=False)
    advance_time(norm, 60.0, dt=1.0, monitors=False)
    assert abs(cold.resp._resting_pco2 - norm.resp._resting_pco2) < 0.5


@pytest.mark.clinical
def test_kurz_1993_neuraxial_blocks_lower_body_vasoconstriction(engine_factory, advance_time):
    """Kurz 1993 (spinal) / Matsukawa 1995b (epidural): neuraxial sympathectomy attenuates
    lower-body vasoconstriction and accelerates core cooling in mildly hypothermic awake patients."""
    eng_ctrl = engine_factory(
        config=SimulationConfig(mode="awake", dt=0.5, rng_seed=11),
        start=True,
        age=40, weight=70, height=170, sex="male", baseline_temp=35.4,
    )
    eng_sp = copy.deepcopy(eng_ctrl)
    eng_sp.give_spinal("bupivacaine", 12.5)
    advance_time(eng_ctrl, 600.0, dt=5.0, monitors=False)
    advance_time(eng_sp, 600.0, dt=5.0, monitors=False)

    assert eng_sp.neuraxial.blocked_vasoconst_fraction > 0.3
    assert eng_sp.state.temp_c < eng_ctrl.state.temp_c - 0.15


@pytest.mark.clinical
def test_bair_hugger_43c_maintains_normothermia_without_3h_overheating(engine_factory, advance_time):
    """Hynson and Sessler 1992 / Just 1993: active 43 °C forced-air warming during GA allows early redistribution
    cooling then maintains normothermia (~36.2-37.3 °C at 3 h) without overheating above 37.6 °C."""
    eng = engine_factory(
        config=SimulationConfig(mode="awake", tci_enabled=False, rng_seed=1, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    eng.set_airway_mode("ETT")
    eng.set_vent_power(True)
    eng.set_fgf(2.0, 2.0, 0.0)
    eng.give_drug_bolus("propofol", 140.0)
    eng.set_drug_rate("propofol", 100.0)
    eng.set_bair_hugger(43.0)
    # Verify full-engine warming wiring for 15 min, then continue ThermalModel directly to 1 h and 3 h.
    advance_time(eng, 900.0, dt=10.0, monitors=False)
    assert 36.2 <= eng.state.temp_c <= 36.9
    t_cur = eng.state.temp_c
    for m in range(16, 181):
        eng.thermal.update_depth(t_cur, 3.5, 0.0)
        t_cur = eng.thermal.step_temperature(60.0, t_cur, 43.0)
        if m == 60:
            t_1h = t_cur
    t_3h = t_cur
    assert 35.8 <= t_1h <= 36.6
    assert 36.2 <= t_3h <= 37.4

    # 2-compartment model at zero HX power also saturates forced-air warming across 38 vs 43 °C
    # and stays at or below settled 1-cpt temperature over 3 h.
    def _settled_3h(ec_active: float, warmer_c: float) -> float:
        tm = ThermalModel(Patient())
        tm.update_depth(37.0, 3.5, 0.0)
        tm.settle_at_depth()
        t_c = 37.0
        for _ in range(180):
            tm.update_depth(t_c, 3.5, 0.0)
            t_c = tm.step_temperature(
                60.0, t_c, warmer_c, extracorporeal_active=ec_active, extracorporeal_heat_w=0.0,
            )
        return t_c

    t_1cpt_43 = _settled_3h(0.0, 43.0)
    t_2cpt_38 = _settled_3h(1.0, 38.0)
    t_2cpt_43 = _settled_3h(1.0, 43.0)
    assert t_2cpt_43 <= t_1cpt_43 + 0.1
    assert 0.1 < t_2cpt_43 - t_2cpt_38 < 0.8


@pytest.mark.invariant
def test_thermal_extreme_fluid_heat_depth_caps_settle_shell_and_huge_dt():
    """add_fluid_heat_j rejects overflowing heat loads, depth_and_metabolism caps finite inputs,
    settle_at_depth equilibrates peripheral_temp_c for GA depth, and huge dt stays bounded."""
    tm = ThermalModel(Patient())
    tm.add_fluid_heat_j(1e308, 21.0, 37.0)
    tm.add_fluid_heat_j(1e308, 21.0, 37.0, extracorporeal=True)
    tm.add_fluid_heat_j(1e307, 21.0, 37.0)
    tm.add_fluid_heat_j(1e307, 21.0, 37.0)
    assert math.isfinite(tm._pending_fluid_heat_j)
    assert math.isfinite(tm._pending_ec_heat_j)
    t_after = tm.step_temperature(10.0, 37.0, 0.0)
    assert math.isfinite(t_after) and math.isfinite(tm.peripheral_temp_c)

    # Finite fast-path and non-finite fallback both cap extreme propofol/MAC inputs at 1e6.
    tm_cap = ThermalModel(Patient())
    d_ref, m_ref = tm_cap.depth_and_metabolism(37.0, 1e6, 1e6)
    d_fin, m_fin = tm_cap.depth_and_metabolism(37.0, 1e307, 1e307)
    d_inf, m_inf = tm_cap.depth_and_metabolism(37.0, 1e308, 1e308)
    assert d_fin == pytest.approx(d_ref, rel=1e-12)
    assert m_fin == pytest.approx(m_ref, rel=1e-12)
    assert d_inf == pytest.approx(d_ref, rel=1e-12)
    assert m_inf == pytest.approx(m_ref, rel=1e-12)

    # settle_at_depth moves peripheral_temp_c from the awake vasoconstricted shell to the
    # vasodilated anesthetized 2-compartment shell equilibrium (warmer than awake, below core).
    tm_settle = ThermalModel(Patient())
    awake_periph = tm_settle.peripheral_temp_c
    tm_settle.update_depth(37.0, 3.5, 0.0)
    tm_settle.settle_at_depth()
    assert awake_periph + 0.5 < tm_settle.peripheral_temp_c < 37.0
    tm_eq = copy.deepcopy(tm_settle)
    for _ in range(120):
        tm_eq.step_temperature(30.0, 37.0, 0.0, extracorporeal_active=1.0, extracorporeal_heat_w=0.0)
    assert tm_settle.peripheral_temp_c == pytest.approx(tm_eq.peripheral_temp_c, abs=0.02)

    # Huge standalone dt is capped at 3600 s in both 1-cpt and 2-cpt paths.
    for ec_active in (False, True):
        tm_huge, tm_cap_dt = ThermalModel(Patient()), ThermalModel(Patient())
        t_huge = tm_huge.step_temperature(1e10, 37.0, 0.0, extracorporeal_active=ec_active)
        t_cap_dt = tm_cap_dt.step_temperature(3600.0, 37.0, 0.0, extracorporeal_active=ec_active)
        assert math.isfinite(t_huge) and math.isfinite(tm_huge.peripheral_temp_c)
        assert t_huge == pytest.approx(t_cap_dt, abs=1e-12)
        assert tm_huge.peripheral_temp_c == pytest.approx(tm_cap_dt.peripheral_temp_c, abs=1e-12)

    # Large standalone dt=300 s in 1-cpt path substeps instead of Euler-overshooting.
    tm_1cpt_fine = ThermalModel(Patient())
    tm_1cpt_coarse = ThermalModel(Patient())
    tf, tc = 37.0, 37.0
    for _ in range(30):
        tf = tm_1cpt_fine.step_temperature(10.0, tf, 43.0)
    tc = tm_1cpt_coarse.step_temperature(300.0, tc, 43.0)
    assert abs(tc - tf) < 0.05


@pytest.mark.invariant
def test_thermal_warmer_threshold_passive_floor_continuity_and_pure_depth():
    """warmer_target_c=0.1 matches 0.0 (no discontinuity below 32 °C), passive cooling across
    25.0 °C vs 24.99 °C stays continuous, and depth_and_metabolism() does not mutate state."""
    # 1. warmer_target_c=0.1 matches 0.0 exactly (warmer only shields/heats at >= 32 °C).
    tm_off = ThermalModel(Patient())
    tm_low = ThermalModel(Patient())
    t_off = tm_off.step_temperature(60.0, 36.0, warmer_target_c=0.0)
    t_low = tm_low.step_temperature(60.0, 36.0, warmer_target_c=0.1)
    assert t_low == pytest.approx(t_off, abs=1e-12)
    assert tm_low.peripheral_temp_c == pytest.approx(tm_off.peripheral_temp_c, abs=1e-12)

    # 2. Passive cooling (extracorporeal_heat_w=0.0) stays continuous across 25.0 vs 24.99 °C.
    tm_hi = ThermalModel(Patient())
    tm_lo = ThermalModel(Patient())
    tm_hi.update_depth(25.0, 3.5, 0.0)
    tm_lo.update_depth(24.99, 3.5, 0.0)
    t_25 = tm_hi.step_temperature(60.0, 25.0, warmer_target_c=0.0, surface_cooling=True)
    t_2499 = tm_lo.step_temperature(60.0, 24.99, warmer_target_c=0.0, surface_cooling=True)
    assert abs(t_25 - t_2499) < 0.02

    # 3. depth_and_metabolism() is pure and does not mutate metabolic_depth_index.
    tm_pure = ThermalModel(Patient())
    before = tm_pure.metabolic_depth_index
    depth_val, met_val = tm_pure.depth_and_metabolism(37.0, 4.0, 1.0)
    assert depth_val > 0.0 and 0.12 <= met_val < 1.0
    assert tm_pure.metabolic_depth_index == before
    tm_pure.update_depth(37.0, 4.0, 1.0)
    assert tm_pure.metabolic_depth_index > before
