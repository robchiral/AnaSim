"""Volatile anesthetic and nitrous oxide pharmacokinetics, gas-exchange interactions, and PD endpoints."""

import copy
import math

import pytest

from anasim.core.state import SimulationConfig
from anasim.patient.patient import Patient
from anasim.patient.pd.anesthesia import ClinicalResponseModel
from anasim.patient.pd.nmba import TOFModel
from anasim.patient.volatile_pk import VolatilePK


def _sevo(patient_factory):
    return VolatilePK(patient_factory(), name="Sevoflurane", lambda_b_g=0.65, mac_40=2.0)


def _breathe(pk, seconds, fi, va=5.0, co=5.0):
    for _ in range(seconds):
        pk.step(1.0, fi, va, co)


@pytest.mark.clinical
def test_volatile_washin_and_washout_compartment_ordering(patient_factory):
    """Brain equilibrates and washes out in minutes while fat lags in both directions (Carpenter 1986; Yasuda 1991)."""
    washin = _sevo(patient_factory)
    _breathe(washin, 600, 0.04)
    assert washin.state.p_vrg > 0.4 * 0.04
    assert washin.state.p_fat < 0.3 * washin.state.p_vrg
    _breathe(washin, 1200, 0.04)
    assert 1.5 < washin.state.mac < 2.5

    washout = _sevo(patient_factory)
    _breathe(washout, 3600, 0.02)
    vrg_start, fat_start = washout.state.p_vrg, washout.state.p_fat
    _breathe(washout, 600, 0.0)
    assert washout.state.p_vrg < 0.6 * vrg_start
    _breathe(washout, 1200, 0.0)
    assert washout.state.p_fat / fat_start > washout.state.p_vrg / vrg_start


@pytest.mark.invariant
@pytest.mark.parametrize("shunt", [0.0, 0.3])
def test_apnea_redistributes_volatile_without_losing_agent(patient_factory, shunt):
    pk = _sevo(patient_factory)
    pk.state.p_alv = pk.state.p_art = 0.02
    initial_amount = pk.frc * pk.state.p_alv
    for _ in range(10):
        pk.step(60.0, fi_agent=0.0, alveolar_vent_l=0.0, cardiac_output_l=5.0, shunt_fraction=shunt)
        state = pk.state
        pressures = (state.p_alv, state.p_vrg, state.p_mus, state.p_fat, state.p_pvf)
        assert all(0.0 <= value <= 0.02 for value in pressures)
        amount = pk.frc * state.p_alv + pk.lambda_b_g * (
            pk.v_vrg * pk.lambda_t_b_vrg * state.p_vrg
            + pk.v_mus * pk.lambda_t_b_mus * state.p_mus
            + pk.v_fat * pk.lambda_t_b_fat * state.p_fat
            + pk.v_pvf * pk.lambda_t_b_fat * state.p_pvf
        )
        assert amount == pytest.approx(initial_amount, abs=1e-12)
    assert pk.state.p_vrg > 0.0


def test_gas_monitor_mac_follows_end_tidal_during_washin(engine_factory, advance_time):
    engine = engine_factory(start=True)
    engine.set_airway_mode("Mask")
    engine.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    engine.set_vent_power(True)
    engine.set_fgf(6.0, 0.0)
    engine.set_vaporizer(6.0)
    advance_time(engine, 60.0, dt=1.0, monitors=False)
    assert engine.state.et_mac > engine.state.mac > 0.0


@pytest.mark.invariant
def test_high_ventilation_and_flow_substepping_preserves_volatile_uptake(patient):
    """VolatilePK substeps large dt under high VA and CO to match fine integration."""
    fine = VolatilePK(patient, name="N2O", lambda_b_g=0.47, mac_40=104.0)
    coarse = VolatilePK(patient, name="N2O", lambda_b_g=0.47, mac_40=104.0)
    for _ in range(1200):
        fine.step(0.05, 0.70, alveolar_vent_l=18.0, cardiac_output_l=12.0)
    for _ in range(60):
        coarse.step(1.0, 0.70, alveolar_vent_l=18.0, cardiac_output_l=12.0)
    assert coarse.state.p_alv == pytest.approx(fine.state.p_alv, rel=0.005)
    assert coarse.state.p_vrg == pytest.approx(fine.state.p_vrg, rel=0.005)


@pytest.mark.invariant
def test_volatile_pk_sex_ffm_scaling(patient_factory):
    """Male fat-free mass yields larger vessel-rich volume and smaller fat volume than a matched female."""
    male = VolatilePK(patient_factory(age=40, weight=70, height=170, sex="male"), name="Sevo", lambda_b_g=0.65, mac_40=2.0)
    female = VolatilePK(patient_factory(age=40, weight=70, height=170, sex="female"), name="Sevo", lambda_b_g=0.65, mac_40=2.0)
    assert male.v_vrg > female.v_vrg * 1.15
    assert female.v_fat > male.v_fat


@pytest.mark.invariant
def test_volatile_pk_zero_lung_volume_guard(patient_factory):
    """Zero lung_volume_l integrates without ZeroDivisionError and leaves alveolar pressure at zero."""
    pk = VolatilePK(patient_factory(age=40, weight=70, height=170, sex="male"), name="Sevo", lambda_b_g=0.65, mac_40=2.0)
    pk.step(0.1, 0.02, alveolar_vent_l=4.0, cardiac_output_l=5.0, lung_volume_l=0.0)
    assert math.isfinite(pk.state.p_alv) and pk.state.p_alv == 0.0 and pk.state.mac == 0.0


def test_low_cardiac_output_accelerates_brain_volatile_equilibration(engine_factory, advance_time):
    """Low cardiac output / hemorrhagic shock accelerates alveolar wash-in and brain MAC equilibration."""
    p = Patient()
    pk_norm = VolatilePK(p, "Sevoflurane", 0.65, mac_40=2.0)
    pk_low = VolatilePK(p, "Sevoflurane", 0.65, mac_40=2.0)
    for _ in range(300):
        pk_norm.step(1.0, 0.02, 4.0, 5.0)
        pk_low.step(1.0, 0.02, 4.0, 2.0)
    assert pk_low.state.p_alv > pk_norm.state.p_alv
    assert pk_low.state.mac > pk_norm.state.mac + 0.05

    healthy = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    shocked = copy.deepcopy(healthy)
    shocked.hemo.add_volume(-1800.0)
    for eng in (healthy, shocked):
        eng.set_airway_mode("ETT")
        eng.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
        eng.set_vent_power(True)
        eng.set_fgf(6.0, 0.0)
        eng.set_vaporizer(6.0)
    advance_time(healthy, 180.0, dt=1.0, monitors=False)
    advance_time(shocked, 180.0, dt=1.0, monitors=False)
    assert shocked.state.co < healthy.state.co * 0.65
    assert shocked.state.mac_sevo > healthy.state.mac_sevo


@pytest.mark.invariant
def test_fat_partition_temperature_cycle_conserves_volatile_mass():
    """Cooling lowers tissue partial pressure while cooling and rewarming in a closed system conserve dissolved volatile mass."""
    vpk = VolatilePK(Patient(), "Sevoflurane", lambda_b_g=0.65, mac_40=1.80)
    for _ in range(180):
        vpk.step(10.0, 0.02, 4.5, 5.0, temp_c=37.0)
    s0 = vpk.state
    p_vrg_37 = s0.p_vrg

    def total_mass(temp_c: float) -> float:
        l_bg = vpk.lambda_b_g_at_temp(temp_c)
        fat_scale = (l_bg / vpk.lambda_b_g) ** 0.5
        s = vpk.state
        return (
            vpk.frc * s.p_alv
            + vpk.v_vrg * vpk.lambda_t_b_vrg * l_bg * s.p_vrg
            + vpk.v_mus * vpk.lambda_t_b_mus * l_bg * s.p_mus
            + vpk.v_fat * vpk.lambda_t_b_fat * vpk.lambda_b_g * fat_scale * s.p_fat
            + vpk.v_pvf * vpk.lambda_t_b_fat * vpk.lambda_b_g * fat_scale * s.p_pvf
        )

    m0 = total_mass(37.0)
    assert s0.p_fat > 0.0
    for _ in range(60):
        vpk.step(5.0, 0.0, 0.0, 5.0, temp_c=30.0)
    assert 0.50 * p_vrg_37 < vpk.state.p_vrg < p_vrg_37
    m_cold = total_mass(30.0)
    for _ in range(60):
        vpk.step(5.0, 0.0, 0.0, 5.0, temp_c=37.0)
    m_rewarm = total_mass(37.0)
    assert m_cold == pytest.approx(m0, rel=1e-3)
    assert m_rewarm == pytest.approx(m0, rel=1e-3)


@pytest.mark.invariant
def test_vv_ecmo_volatile_exchange_keeps_pressures_bounded():
    """High-flow VV ECMO sweep exchange clears volatile relative to no-ECMO control and stays bounded."""
    vpk = VolatilePK(Patient(), "Sevoflurane", lambda_b_g=0.65)
    ctrl = VolatilePK(Patient(), "Sevoflurane", lambda_b_g=0.65)
    vpk.state.p_alv = ctrl.state.p_alv = 0.015
    vpk.state.p_vrg = ctrl.state.p_vrg = 0.010
    for _ in range(20):
        vpk.step(
            0.5, 0.02, 4.0, 1.0,
            ecmo_blood_flow_l=4.0, ecmo_sweep_l=3.0, ecmo_permeability=1.0, ecmo_is_arterial=False,
        )
        ctrl.step(0.5, 0.02, 4.0, 1.0)
    assert 0.0 < vpk.state.p_alv < ctrl.state.p_alv <= 0.02
    assert 0.0 < vpk.state.p_vrg < ctrl.state.p_vrg <= 0.02


@pytest.mark.clinical
def test_n2o_washin_deepens_hypnosis_and_neuromuscular_block(engine_factory, advance_time):
    """N2O wash-in deepens hypnosis and potentiates partial nondepolarizing block less strongly than equipotent sevoflurane (calibrated from vecuronium in Fiset 1991)."""
    base = engine_factory(config=SimulationConfig(mode="awake", rng_seed=123), start=True)
    base.set_airway_mode("Mask")
    base.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    base.set_vent_power(True)
    advance_time(base, 30.0, dt=1.0, monitors=False)

    endpoints = []
    for n2o_flow in (0.0, 8.0):
        engine = copy.deepcopy(base)
        engine.give_drug_bolus("roc", 0.15 * engine.patient.weight)
        engine.set_fgf(2.0, 0.0, n2o_l_min=n2o_flow)
        advance_time(engine, 300.0, dt=1.0, monitors=False)
        endpoints.append((engine.state.mac_n2o, engine.state.loc, engine.state.tof))

    control, with_n2o = endpoints
    assert with_n2o[0] > 0.2
    assert with_n2o[1] > control[1] + 0.05
    assert 10.0 < control[2] < 90.0
    assert with_n2o[2] < control[2] - 10.0

    tof = TOFModel(Patient())
    tof_ctrl = tof.compute_tof_from_ce(0.85, mac_sevo=0.0, mac_n2o=0.0)
    tof_n2o = tof.compute_tof_from_ce(0.85, mac_sevo=0.0, mac_n2o=1.0)
    tof_sevo = tof.compute_tof_from_ce(0.85, mac_sevo=1.0, mac_n2o=0.0)
    assert tof_sevo < tof_n2o < tof_ctrl


@pytest.mark.clinical
def test_n2o_and_sevoflurane_interaction_by_endpoint():
    """Katoh 1997: 45% N2O halves sevoflurane MAC-awake, less than additively.
    For noxious stimulation, MAC fractions of the two agents add.
    """
    model = ClinicalResponseModel(age=40.0)
    sevo_awake = 0.90 / model.mac_reference  # Sevoflurane MAC-awake in MAC

    def awake_loss(sevo_fraction, n2o_percent):
        return model.loss_of_response(0.0, 0.0, mac_sevo=sevo_fraction * sevo_awake, mac_n2o=n2o_percent / 104.0)

    assert awake_loss(0.5, 45.0) == pytest.approx(0.5, abs=0.05)
    # Half of each agent's MAC-awake falls short of the additive 50%.
    assert awake_loss(0.5, 0.61 * 104.0 / 2.0) < 0.4
    # The interaction fades with residual sevoflurane instead of switching off.
    assert awake_loss(1e-6, 60.0) == pytest.approx(awake_loss(0.0, 60.0), abs=1e-4)

    for n2o_mac in (0.3, 0.6):
        assert model.tolerance(0.0, 1.0, mac_sevo=0.8, mac_n2o=n2o_mac) == pytest.approx(
            model.tolerance(0.0, 1.0, mac_sevo=0.8 + n2o_mac)
        )


def test_n2o_second_gas_concentrating_effect(engine_factory, advance_time):
    """High-flow N2O accelerates early sevoflurane wash-in, while complete obstruction blocks uptake."""
    sevo_air = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    sevo_n2o = copy.deepcopy(sevo_air)
    blocked = copy.deepcopy(sevo_air)
    blocked.set_airway_mode("ETT")
    blocked.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    blocked.set_vent_power(True)
    blocked.set_fgf(2.0, 0.0, n2o_l_min=6.0)
    blocked.set_airway_obstruction(1.0)
    advance_time(blocked, 30.0, dt=1.0, monitors=False)
    assert blocked.pk_n2o.state.p_alv == 0.0
    for model, fgf in ((sevo_air, (2.0, 6.0, 0.0)), (sevo_n2o, (2.0, 0.0, 6.0))):
        model.set_airway_mode("ETT")
        model.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
        model.set_vent_power(True)
        model.set_fgf(fgf[0], fgf[1], n2o_l_min=fgf[2])
        model.set_vaporizer(2.0)
        advance_time(model, 90.0, dt=1.0, monitors=False)
    assert sevo_n2o.state.et_sevo > sevo_air.state.et_sevo + 0.08


def test_n2o_diffusion_hypoxia_and_washout_guards(engine_factory, advance_time):
    """Switching from 75% N2O to room air transiently dilutes alveolar O2 unless O2 is given,
    while obstruction blocks washout and apnea does not raise alveolar N2."""
    ctrl_air = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    wash_air = copy.deepcopy(ctrl_air)
    for model, fgf, warmup_s in ((wash_air, (2.0, 0.0, 6.0), 600.0), (ctrl_air, (0.5, 7.5, 0.0), 60.0)):
        model.set_airway_mode("ETT")
        model.set_vent_settings(rr=10, vt=0.45, peep=5.0, ie="1:2", mode="VCV")
        model.set_vent_power(True)
        model.set_fgf(fgf[0], fgf[1], n2o_l_min=fgf[2])
        advance_time(model, warmup_s, dt=5.0, monitors=False)
    wash_o2 = copy.deepcopy(wash_air)
    apneic = copy.deepcopy(wash_air)
    blocked_wash = copy.deepcopy(wash_air)
    blocked_wash.set_fgf(10.0, 0.0, n2o_l_min=0.0)
    blocked_wash.set_airway_obstruction(1.0)
    advance_time(blocked_wash, 30.0, dt=1.0, monitors=False)
    assert blocked_wash.pk_n2o.state.p_alv > 0.55

    fn2_before = apneic.resp.alveolar_fn2
    apneic.give_drug_bolus("roc", 70.0)
    apneic.set_vent_power(False)
    apneic.set_fgf(10.0, 0.0, n2o_l_min=0.0)
    advance_time(apneic, 15.0, dt=0.5, monitors=False)
    assert apneic.resp.alveolar_fn2 <= fn2_before + 1e-3

    for model in (wash_air, ctrl_air):
        model.set_auto_laryngospasm(False)
        model.set_airway_mode("None")
    wash_o2.set_fgf(10.0, 0.0, n2o_l_min=0.0)
    for model in (wash_air, ctrl_air, wash_o2):
        advance_time(model, 120.0, dt=1.0, monitors=False)
    assert wash_air.state.pao2 < ctrl_air.state.pao2 - 3.0 and wash_air.state.pao2 < 90.0
    assert wash_o2.state.pao2 > 220.0


@pytest.mark.clinical
@pytest.mark.invariant
def test_sevoflurane_uptake_and_hepatic_biotransformation_match_yasuda_and_shiraishi():
    """Strum and Eger 1987, Yasuda 1989/1991, and Shiraishi and Ikeda 1990: human adult sevoflurane
    blood/tissue partition coefficients (0.686; 1.70, 3.13, 47.5) and ~3.3% hepatic
    biotransformation reproduce clinical 30-60 min uptake, washout, and mass conservation."""
    # Exact mass balance including cumulative hepatic metabolism under closed apnea.
    closed = VolatilePK(
        Patient(), "Sevoflurane", lambda_b_g=0.686, lambda_t_b_vrg=1.70,
        mac_40=1.80, lambda_t_b_mus=3.13, lambda_t_b_fat=47.5, hepatic_clearance_l_min=0.055,
    )
    closed.state.p_alv = closed.state.p_art = 0.02
    initial_mass = closed.frc * closed.state.p_alv
    for _ in range(10):
        closed.step(60.0, fi_agent=0.0, alveolar_vent_l=0.0, cardiac_output_l=5.0)
    s = closed.state
    body_mass = closed.frc * s.p_alv + closed.lambda_b_g * (
        closed.v_vrg * closed.lambda_t_b_vrg * s.p_vrg
        + closed.v_mus * closed.lambda_t_b_mus * s.p_mus
        + closed.v_fat * closed.lambda_t_b_fat * s.p_fat
        + closed.v_pvf * closed.lambda_t_b_fat * s.p_pvf
    )
    assert closed.cumulative_metabolized_l > 0.0
    assert body_mass + closed.cumulative_metabolized_l == pytest.approx(initial_mass, abs=1e-12)
    # Zero cardiac output halts hepatic metabolism.
    met_before = closed.cumulative_metabolized_l
    closed.step(60.0, fi_agent=0.0, alveolar_vent_l=0.0, cardiac_output_l=0.0)
    assert closed.cumulative_metabolized_l == met_before

    # Shiraishi and Ikeda 1990 (n=8 ASA I, 35.4 yr, 56.4 kg, 159.5 cm, Fi=1.88% for 60 min):
    # 1-h uptake 702.9 ± 130.1 mL, FA/FI 84.5 ± 3.0%, 1-h washout elim 40.2 ± 12.8%, degradation 3.3 ± 1.7%.
    p_s90 = Patient(age=35.4, weight=56.4, height=159.5, sex="female")
    pk = VolatilePK(
        p_s90, "Sevoflurane", lambda_b_g=0.686, lambda_t_b_vrg=1.70,
        mac_40=1.80, lambda_t_b_mus=3.13, lambda_t_b_fat=47.5, hepatic_clearance_l_min=0.055,
    )
    uptake_l = 0.0
    for _ in range(3600):
        pk.step(1.0, 0.0188, alveolar_vent_l=3.6, cardiac_output_l=4.13)
        uptake_l += pk.last_blood_uptake_l_min / 60.0
    fafi_60 = pk.state.p_alv / 0.0188
    met_pct = 100.0 * pk.cumulative_metabolized_l / uptake_l
    elim_l = 0.0
    for _ in range(3600):
        pk.step(1.0, 0.0, alveolar_vent_l=3.6, cardiac_output_l=4.13)
        elim_l += -pk.last_blood_uptake_l_min / 60.0
    assert 0.785 <= fafi_60 <= 0.905  # 84.5 ± 3.0% (within 2 SD)
    assert 570.0 <= uptake_l * 1000.0 <= 835.0  # 702.9 ± 130.1 mL (within 1 SD)
    assert 27.4 <= 100.0 * elim_l / uptake_l <= 53.0  # 40.2 ± 12.8% (within 1 SD)
    assert 2.0 <= met_pct <= 4.8  # 3.3 ± 1.7% (within 1 SD)

    # Reduced hepatic function lowers hepatic clearance proportionally.
    p_cirr = Patient(age=35.4, weight=56.4, height=159.5, sex="female", hepatic_function=0.5)
    pk_cirr = VolatilePK(
        p_cirr, "Sevoflurane", lambda_b_g=0.686, lambda_t_b_vrg=1.70,
        mac_40=1.80, lambda_t_b_mus=3.13, lambda_t_b_fat=47.5, hepatic_clearance_l_min=0.055,
    )
    for _ in range(3600):
        pk_cirr.step(1.0, 0.0188, alveolar_vent_l=3.6, cardiac_output_l=4.13)
    assert pk_cirr.cumulative_metabolized_l < 0.60 * pk.cumulative_metabolized_l

    # Yasuda 1991 (n=7 males, 23 yr, 72 kg, 182 cm, Fi=1.0% for 30 min): uptake 235 ± 45 mL.
    p_y91 = Patient(age=23.0, weight=72.0, height=182.0, sex="male")
    pk_y = VolatilePK(
        p_y91, "Sevoflurane", lambda_b_g=0.686, lambda_t_b_vrg=1.70,
        mac_40=1.80, lambda_t_b_mus=3.13, lambda_t_b_fat=47.5, hepatic_clearance_l_min=0.055,
    )
    up_y = 0.0
    for _ in range(1800):
        pk_y.step(1.0, 0.01, alveolar_vent_l=3.6, cardiac_output_l=5.5)
        up_y += pk_y.last_blood_uptake_l_min / 60.0
    fa0 = pk_y.state.p_alv
    assert 190.0 <= up_y * 1000.0 <= 280.0
    for _ in range(300):
        pk_y.step(1.0, 0.0, alveolar_vent_l=3.6, cardiac_output_l=5.5)
    assert pk_y.state.p_alv / fa0 < 0.25


@pytest.mark.invariant
def test_alveolar_deadspace_mixes_end_tidal_volatile_without_altering_uptake(engine_factory, advance_time):
    """Unperfused alveolar dead space pulls EtSevo toward FiSevo during wash-in and toward zero
    during washout without altering perfused alveolar/arterial uptake, stays invariant across dt,
    and does not leak during complete airway obstruction."""
    p = Patient(age=65.0, weight=70.0, height=170.0, sex="male")
    pk_0 = VolatilePK(p, "Sevoflurane", lambda_b_g=0.686, mac_40=1.80)
    pk_ds = VolatilePK(p, "Sevoflurane", lambda_b_g=0.686, mac_40=1.80)
    pk_fine = VolatilePK(p, "Sevoflurane", lambda_b_g=0.686, mac_40=1.80)
    for _ in range(180):
        pk_0.step(1.0, 0.04, alveolar_vent_l=3.8, cardiac_output_l=5.0, alveolar_deadspace=0.0)
        pk_ds.step(1.0, 0.04, alveolar_vent_l=3.8, cardiac_output_l=5.0, alveolar_deadspace=0.16)
    for _ in range(900):
        pk_fine.step(0.2, 0.04, alveolar_vent_l=3.8, cardiac_output_l=5.0, alveolar_deadspace=0.16)
    assert pk_0.state.p_et == pytest.approx(pk_0.state.p_alv, abs=1e-12)
    assert pk_ds.state.p_alv == pytest.approx(pk_0.state.p_alv, abs=1e-12)
    assert pk_ds.state.p_art == pytest.approx(pk_0.state.p_art, abs=1e-12)
    assert pk_ds.state.mac == pytest.approx(pk_0.state.mac, abs=1e-12)
    assert pk_ds.state.p_et > pk_ds.state.p_alv + 0.0020
    assert pk_ds.state.p_et == pytest.approx(pk_fine.state.p_et, abs=1e-4)

    for _ in range(120):
        pk_ds.step(1.0, 0.0, alveolar_vent_l=3.8, cardiac_output_l=5.0, alveolar_deadspace=0.16)
    assert pk_ds.state.p_et < pk_ds.state.p_alv

    # Complete obstruction (VA = 0) does not leak inspired gas into dead-space p_ds.
    pk_obs = VolatilePK(p, "Sevoflurane", lambda_b_g=0.686, mac_40=1.80)
    for _ in range(30):
        pk_obs.step(1.0, 0.06, alveolar_vent_l=0.0, cardiac_output_l=5.0, alveolar_deadspace=0.20)
    assert pk_obs.state.p_ds == 0.0 and pk_obs.state.p_et == 0.0

    # In the full engine under PPV, wash-in EtSevo exceeds perfused p_alv, and PE widens the gap.
    ctrl = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True, age=65.0)
    pe = copy.deepcopy(ctrl)
    pe.start_pulmonary_embolism(0.65)
    for eng in (ctrl, pe):
        eng.set_airway_mode("ETT")
        eng.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
        eng.set_vent_power(True)
        eng.set_fgf(6.0, 0.0)
        eng.set_vaporizer(4.0)
        eng.give_drug_bolus("propofol", 140.0)
    advance_time(ctrl, 120.0, dt=1.0, monitors=False)
    advance_time(pe, 120.0, dt=1.0, monitors=False)
    ctrl_gap = ctrl.state.et_sevo - ctrl.pk_sevo.state.p_alv * 100.0
    pe_gap = pe.state.et_sevo - pe.pk_sevo.state.p_alv * 100.0
    assert ctrl_gap > 0.10
    assert pe_gap > ctrl_gap + 0.15


@pytest.mark.clinical
def test_malan_1995_sevoflurane_lowers_co_before_steep_svr_drop(engine_factory, advance_time):
    """Malan 1995 (n=7 sevoflurane-only volunteers): at unstimulated ~1 MAC sevoflurane,
    CO falls while SVR stays near baseline."""
    eng = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
        start=True,
        age=26.0,
        weight=75.0,
        height=178.0,
        sex="male",
    )
    advance_time(eng, 30.0, dt=1.0, monitors=False)
    co0, svr0 = eng.state.co, eng.state.svr
    eng.set_airway_mode("ETT")
    eng.set_vent_settings(rr=12, vt=0.5, peep=0.0, ie="1:2", mode="VCV")
    eng.set_vent_power(True)
    eng.set_fgf(6.0, 0.0)
    eng.set_vaporizer(2.5)
    advance_time(eng, 900.0, dt=2.0, monitors=False)
    co_ratio_1mac = eng.state.co / co0
    svr_ratio_1mac = eng.state.svr / svr0
    assert 0.65 <= co_ratio_1mac <= 0.90
    assert svr_ratio_1mac > 0.85


@pytest.mark.clinical
def test_vitez_1974_hypothermia_lowers_volatile_mac():
    """Vitez 1974 (rat halothane and isoflurane, n=5/agent, extrapolated to sevoflurane):
    volatile MAC falls monotonically on cooling (~5%/°C, calibrated in AnaSim at ~6%/°C
    down to 18 °C)."""
    p = Patient(age=55, weight=75, height=175, sex="male")
    sevo = VolatilePK(p, "Sevoflurane", 0.65, 1.7, 1.80)
    assert sevo.mac_at_temp(18.0) < sevo.mac_at_temp(22.0) < sevo.mac_at_temp(28.0) < sevo.mac_at_temp(37.0)
    assert 0.50 <= sevo.mac_at_temp(28.0) / sevo.mac_at_temp(37.0) <= 0.65
    assert 0.28 <= sevo.mac_at_temp(18.0) / sevo.mac_at_temp(37.0) <= 0.36


@pytest.mark.invariant
def test_arterial_ecmo_volatile_conserves_mass_at_partial_pump_flow():
    """Arterial ECMO/CPB volatile mixing weights post-oxygenator blood by q_ecmo_eff / q_co
    and conserves mass when 0 < q_ecmo < q_co - q_pulm."""
    vpk = VolatilePK(Patient(), "Sevo", 0.65, mac_40=2.0)
    delivered = 0.0
    for _ in range(300):
        vpk.step(
            1.0, 0.0, 0.0, 5.0,
            pulmonary_flow_l=1.0, ecmo_blood_flow_l=2.0, ecmo_sweep_l=4.0,
            ecmo_fi_agent=0.03, ecmo_permeability=1.0, ecmo_is_arterial=True,
        )
        delivered += (0.03 - vpk.last_exhaust_fraction) * 4.0 / 60.0
    body_vol = vpk.frc * vpk.state.p_alv + vpk.lambda_b_g * (
        vpk.v_vrg * vpk.lambda_t_b_vrg * vpk.state.p_vrg
        + vpk.v_mus * vpk.lambda_t_b_mus * vpk.state.p_mus
        + vpk.v_fat * vpk.lambda_t_b_fat * vpk.state.p_fat
        + vpk.v_pvf * vpk.lambda_t_b_fat * vpk.state.p_pvf
    )
    assert body_vol == pytest.approx(delivered, rel=0.02)


@pytest.mark.clinical
def test_volatile_pk_peripheral_flow_adipose_scaling_and_intertissue_diffusion():
    """Rat muscle-perfusion data in Conzen 1992, plus Summers 1996, Frayn and Karpe 2014,
    Yasuda 1991, Eger 1997, and Eger and Saidman 2005: routine anesthetic CO reduction
    preserves peripheral CO share, obesity expands adipose blood flow sublinearly while
    lowering per-100mL perfusion, and VRG-to-perivisceral-fat intertissue diffusion
    reproduces multi-hour sevoflurane FI/FA maintenance."""
    lean = Patient(age=40.0, weight=70.0, height=175.0, sex="male")
    obese = Patient(age=40.0, weight=120.0, height=175.0, sex="male")
    pk_lean = VolatilePK(lean, "Sevoflurane", 0.686, 1.70, 1.80, 3.13, 47.5, hepatic_clearance_l_min=0.055)
    pk_obese = VolatilePK(obese, "Sevoflurane", 0.686, 1.70, 1.80, 3.13, 47.5, hepatic_clearance_l_min=0.055)

    # Routine anesthesia CO (~80% of resting) preserves peripheral flow shares; shock (<70%) shifts flow to VRG.
    f_rest = pk_lean.flow_fractions(pk_lean._base_co)
    f_anesth = pk_lean.flow_fractions(0.80 * pk_lean._base_co)
    f_shock = pk_lean.flow_fractions(0.45 * pk_lean._base_co)
    assert f_anesth == pytest.approx(f_rest, abs=1e-12)
    assert f_shock[0] > f_rest[0] + 0.08
    assert f_shock[1] < f_rest[1] * 0.70

    # Obesity raises total adipose CO share while lowering specific perfusion per 100 mL of bulk fat.
    assert pk_obese.v_fat > pk_lean.v_fat * 2.0
    assert pk_obese.f_fat_frac > pk_lean.f_fat_frac * 1.25
    spec_lean = pk_lean._base_co * pk_lean.f_fat_frac / pk_lean.v_fat
    spec_obese = pk_obese._base_co * pk_obese.f_fat_frac / pk_obese.v_fat
    assert spec_obese < spec_lean * 0.85

    # Perivisceral intertissue diffusion fills faster than bulk fat and reproduces Eger and Saidman 2005
    # FI/FA overpressure at 50 and 200 min (target ~1.21 and ~1.11 at constant FA and VA=4 L/min, CO=5 L/min).
    fi_fa: dict[int, float] = {}
    for minute in range(1, 201):
        fi_use = 0.02 + 5.0 * pk_lean.lambda_b_g * (0.02 - pk_lean.state.p_ven) / 4.0
        pk_lean.step(60.0, fi_use, alveolar_vent_l=4.0, cardiac_output_l=5.0)
        if minute in (50, 200):
            fi_fa[minute] = fi_use / pk_lean.state.p_alv
    assert pk_lean.state.p_pvf > pk_lean.state.p_fat * 2.5
    assert 1.17 <= fi_fa[50] <= 1.24
    assert 1.09 <= fi_fa[200] <= 1.14

    # Cerebral equilibration rate is decoupled from VRG volume/BMI (~2.2 min half-time at rest)
    # and preserved by autoregulation during moderate low-CO shock.
    k_lean = pk_lean.brain_equilibration_rate_min()
    k_obese = pk_obese.brain_equilibration_rate_min()
    assert k_lean == pytest.approx(k_obese, rel=1e-9)
    assert 2.1 <= math.log(2.0) / k_lean <= 2.3
    assert pk_lean.brain_equilibration_rate_min(0.45 * pk_lean._base_co) == pytest.approx(k_lean, rel=1e-9)
    assert pk_lean.brain_equilibration_rate_min(0.20 * pk_lean._base_co) < k_lean * 0.80
    assert pk_lean.brain_equilibration_rate_min(0.0) == 0.0


@pytest.mark.clinical
def test_nitrous_oxide_preserves_map_with_sevoflurane_and_unmasks_depression_with_high_opioid(
    engine_factory, advance_time,
):
    """65% N2O raises SVR and preserves MAP when added to sevoflurane anesthesia
    (Malan 1995; Ebert and Kampine 1989; Ebert 1990), while high-dose fentanyl,
    high spinal sympathectomy, and sepsis attenuate N2O sympathetic activation."""
    def _n2o_delta(high_fent: bool) -> tuple[float, float]:
        eng = engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="balanced", maintenance_fluid_ml_hr=0.0, rng_seed=1),
            start=True, age=40, weight=70.0, height=170.0, sex="male",
        )
        if high_fent:
            eng.give_drug_bolus("fentanyl", 1500.0)
        advance_time(eng, 300.0, dt=5.0, monitors=False)
        ctrl = copy.deepcopy(eng)
        air_flow = 2.8 / 0.79
        ctrl.set_fgf(4.3 - air_flow, air_flow, 0.0)
        eng.set_fgf(1.5, 0.0, 2.8)
        advance_time(eng, 600.0, dt=5.0, monitors=False)
        advance_time(ctrl, 600.0, dt=5.0, monitors=False)
        return eng.state.map - ctrl.state.map, eng.state.svr - ctrl.state.svr

    bal_dmap, bal_dsvr = _n2o_delta(high_fent=False)
    fent_dmap, fent_dsvr = _n2o_delta(high_fent=True)
    assert bal_dmap > -0.8
    assert bal_dsvr > 0.4
    assert fent_dmap < bal_dmap - 0.6
    assert fent_dsvr < bal_dsvr - 0.3

    # High spinal and sepsis also blunt N2O sympathetic SVR activation.
    from anasim.physiology.hemodynamics import HemodynamicModel

    pt = Patient(age=40, weight=70.0, height=170.0, sex="male")
    def _n2o_svr_gain(*, sepsis: float = 0.0, **extra) -> float:
        m0, m1 = HemodynamicModel(pt), HemodynamicModel(pt)
        m0.sepsis_severity = m1.sepsis_severity = sepsis
        for _ in range(180):
            s0 = m0.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, mac_sevo=0.8, mac_n2o=0.0, **extra)
            s1 = m1.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, mac_sevo=0.8, mac_n2o=0.62, **extra)
        return s1.svr - s0.svr

    g_intact = _n2o_svr_gain()
    g_spinal = _n2o_svr_gain(neuraxial_symp_vasc_block=0.9, neuraxial_vasomotor_frac=0.9)
    g_sepsis = _n2o_svr_gain(sepsis=0.85)
    assert g_intact > 0.5
    assert g_spinal < g_intact - 0.5
    assert g_sepsis < g_intact - 0.5


@pytest.mark.invariant
def test_volatile_pk_stays_stable_and_bounded_at_tiny_lung_volume():
    """Exponential alveolar integration prevents overshoot/NaN when lung_volume_l is tiny and dt is large."""
    from anasim.patient.volatile_pk import VolatilePK

    pk = VolatilePK(Patient(), "Sevoflurane", 0.686, 1.70, 1.80)
    for _ in range(20):
        pk.step(5.0, 0.08, 8.0, 5.0, lung_volume_l=0.15)
        st = pk.state
        assert math.isfinite(st.p_alv) and 0.0 <= st.p_alv <= 0.08 + 1e-9
        assert math.isfinite(st.p_art) and 0.0 <= st.p_art <= 0.08 + 1e-9
        assert math.isfinite(st.p_vrg) and 0.0 <= st.p_vrg <= 0.08 + 1e-9

    # Concentrating-inflow step average in exponential branch never exceeds 1.0 into arterial/tissue pools.
    pk_n2o = VolatilePK(Patient(), "Nitrous Oxide", 0.47, 1.1, 104.0)
    pk_n2o.step(300.0, 0.70, 6.0, 5.0, lung_volume_l=1e-5, companion_uptake_l_min=6.0)
    assert 0.0 <= pk_n2o.state.p_alv <= 1.0
    assert 0.0 <= pk_n2o.state.p_art <= 1.0
    assert 0.0 <= pk_n2o.state.p_vrg <= 1.0 and 0.0 <= pk_n2o.state.p_brain <= 1.0
