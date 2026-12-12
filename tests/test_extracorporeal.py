"""Tests for extracorporeal support: membrane oxygenator, VV ECMO, VA ECMO, and CPB."""

import copy
import math

import pytest

from anasim.core.engine import SimulationEngine
from anasim.core.enums import RhythmType
from anasim.core.state import SimulationConfig
from anasim.extracorporeal import (
    CannulationType,
    MembraneOxygenator,
    MembraneType,
    recirculation_fraction,
)
from anasim.extracorporeal.cardioplegia import CardioplegiaController
from anasim.physiology.blood_chemistry import BloodChemistry
from anasim.physiology.blood_gas_math import oxygen_content


def _vent_engine(
    engine_factory,
    *,
    patient_kw: dict | None = None,
    mode: str = "steady_state",
    dt: float = 0.25,
    seed: int = 42,
    sevo: bool = False,
    arterial_line: bool = False,
    rr: float = 12.0,
    vt: float = 0.50,
    peep: float = 5.0,
    fio2: float = 0.50,
    ards_shunt: float = 0.0,
) -> SimulationEngine:
    p_kw = patient_kw if patient_kw is not None else {"age": 50, "weight": 75, "height": 175, "sex": "male"}
    config = SimulationConfig(
        mode=mode, dt=dt, rng_seed=seed,
        sevoflurane_enabled=sevo, arterial_line_enabled=arterial_line,
    )
    engine = engine_factory(config=config, start=True, **p_kw)
    engine.set_airway_mode("ETT")
    engine.set_vent_power(True)
    engine.set_vent_settings(rr=rr, vt=vt, peep=peep, ie="1:2", mode="VCV", fio2=fio2)
    if ards_shunt > 0.0:
        engine.set_ards_shunt(ards_shunt)
    return engine


def _ards_engine(engine_factory, *, dt: float = 0.25) -> SimulationEngine:
    return _vent_engine(
        engine_factory,
        patient_kw={"age": 45, "weight": 75, "height": 175, "sex": "male", "baseline_hb": 10.5},
        dt=dt, seed=42, rr=10.0, vt=0.28, peep=10.0, fio2=0.50, ards_shunt=0.65,
    )


def _cardiogenic_shock_engine(engine_factory, *, dt: float = 0.25) -> SimulationEngine:
    return _vent_engine(
        engine_factory,
        patient_kw={"age": 65, "weight": 75, "height": 175, "sex": "male", "heart_failure": "hfref", "baseline_hb": 11.0},
        dt=dt, seed=21, arterial_line=True, rr=12.0, vt=0.45, peep=5.0, fio2=0.50,
    )


def _cpb_engine(engine_factory, *, dt: float = 0.5, sevo: bool = False) -> SimulationEngine:
    return _vent_engine(
        engine_factory,
        patient_kw={"age": 60, "weight": 75, "height": 175, "sex": "male", "baseline_hb": 13.5},
        dt=dt, seed=51, sevo=sevo, arterial_line=True, rr=12.0, vt=0.50, peep=5.0, fio2=0.50,
    )


# ---------------------------------------------------------------------------
# Oxygenator and VV ECMO
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["vv_ecmo", "va_ecmo"])
def test_ecmo_gas_conservation_and_vv_step_invariance(engine_factory, advance_time, mode: str):
    """Exact O2, CO2, and buffer-base conservation during VV and VA ECMO, plus VV dt-invariance."""
    if mode == "vv_ecmo":
        eng = _ards_engine(engine_factory, dt=0.25)
        eng.start_vv_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=5.0, sweep_fio2=1.0, prime_volume_ml=0.0)
    else:
        eng = _vent_engine(
            engine_factory,
            patient_kw={"age": 55, "weight": 75, "height": 175, "sex": "male"},
            dt=0.25, seed=19, rr=10.0, vt=0.40, peep=5.0, fio2=0.50,
        )
        eng.start_va_ecmo(blood_flow_l_min=3.5, sweep_gas_l_min=4.0, sweep_fio2=1.0, prime_volume_ml=0.0)

    eng.set_continuous_fluid_rate(0.0)
    resp = eng.resp
    tr = resp.gas_transport

    def _totals() -> tuple[float, float, float]:
        cap = resp.gas_volume_l * resp._gas_capacity_per_l
        lung_co2 = cap * resp.state.p_alveolar_co2
        lung_o2 = cap * resp.state.p_alveolar_o2
        co2_tot = tr.co2_l + lung_co2 + tr.exhaled_l + tr.co2_removed_ecmo_l - tr.produced_l
        o2_tot = tr.oxygen_l + lung_o2 + tr.consumed_o2_l - tr.oxygen_from_air_l - tr.oxygen_from_ecmo_l
        return co2_tot, o2_tot, tr.base_meq

    advance_time(eng, 15.0, dt=0.25, monitors=False)
    co2_0, o2_0, base_0 = _totals()
    advance_time(eng, 120.0, dt=0.25, monitors=False)
    co2_1, o2_1, base_1 = _totals()
    assert tr.oxygen_from_ecmo_l > 0.15
    assert tr.co2_removed_ecmo_l > 0.15
    assert abs(co2_1 - co2_0) < 0.015
    assert abs(o2_1 - o2_0) < 0.005
    assert abs(base_1 - base_0) < 1.0

    if mode == "vv_ecmo":
        eng_a = _ards_engine(engine_factory, dt=0.05)
        eng_b = _ards_engine(engine_factory, dt=0.25)
        for e in (eng_a, eng_b):
            e.start_vv_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=4.5, sweep_fio2=1.0, prime_volume_ml=600.0)
        advance_time(eng_a, 60.0, dt=0.05, monitors=False)
        advance_time(eng_b, 60.0, dt=0.25, monitors=False)
        assert eng_a.state.pao2 == pytest.approx(eng_b.state.pao2, abs=1.5)
        assert eng_a.state.sao2 == pytest.approx(eng_b.state.sao2, abs=0.5)
        assert eng_a.state.pa_co2 == pytest.approx(eng_b.state.pa_co2, abs=0.8)
        assert eng_a.state.ecmo_co2_removal == pytest.approx(eng_b.state.ecmo_co2_removal, rel=0.04)


@pytest.mark.clinical
def test_schmidt_2013_vv_ecmo_determinants(engine_factory, advance_time):
    """Schmidt 2013: Qb and FiO2_ecmo govern PaO2/SaO2; sweep governs PaCO2."""
    base = _ards_engine(engine_factory)
    advance_time(base, 200.0, dt=0.25, monitors=False)
    assert base.state.sao2 < 88.0
    assert base.state.pao2 < 58.0
    assert base.state.pa_co2 > 48.0

    # Full VV ECMO rescues oxygenation and ventilation.
    base.start_vv_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=5.0, sweep_fio2=1.0, cannulation="fem_jug")
    advance_time(base, 240.0, dt=0.25, monitors=False)
    s_high = base.get_latest_state()
    assert s_high.sao2 > 93.0
    assert s_high.pao2 > 68.0
    assert 30.0 <= s_high.pa_co2 <= 45.0
    assert s_high.ecmo_o2_transfer > 100.0
    assert s_high.ecmo_co2_removal > 120.0

    # Drop blood flow (4.5 -> 2.0 L/min): PaO2/SaO2 fall sharply, PaCO2 changes little.
    base.set_ecmo_flow(2.0)
    advance_time(base, 180.0, dt=0.25, monitors=False)
    s_low_qb = base.get_latest_state()
    assert s_low_qb.sao2 < s_high.sao2 - 5.0
    assert s_low_qb.pao2 < s_high.pao2 - 15.0
    assert abs(s_low_qb.pa_co2 - s_high.pa_co2) < 8.0

    # Restore Qb, drop circuit FiO2 (1.0 -> 0.40): PaO2 drops, PaCO2 virtually unchanged.
    base.set_ecmo_flow(4.5)
    advance_time(base, 120.0, dt=0.25, monitors=False)
    s_ref = base.get_latest_state()
    base.set_ecmo_fio2(0.40)
    advance_time(base, 180.0, dt=0.25, monitors=False)
    s_low_fio2 = base.get_latest_state()
    assert s_low_fio2.pao2 < s_ref.pao2 - 10.0
    assert abs(s_low_fio2.pa_co2 - s_ref.pa_co2) < 3.0

    # Restore FiO2, drop sweep gas (5.0 -> 1.0 L/min): PaCO2 rises strongly, SaO2 barely changes.
    base.set_ecmo_fio2(1.0)
    advance_time(base, 120.0, dt=0.25, monitors=False)
    s_ref2 = base.get_latest_state()
    base.set_ecmo_sweep(1.0)
    advance_time(base, 300.0, dt=0.25, monitors=False)
    s_low_sweep = base.get_latest_state()
    assert s_low_sweep.pa_co2 > s_ref2.pa_co2 + 8.0
    assert abs(s_low_sweep.sao2 - s_ref2.sao2) < 5.0


@pytest.mark.clinical
def test_karagiannidis_2017_membrane_area_co2_ceilings():
    """Karagiannidis 2017 (porcine): 0.4 m^2 (~72 mL/min) vs 1.3 m^2 (~151 mL/min) at Qb=1.0, PvCO2=85, sweep=10."""
    hb = 10.0
    chem = BloodChemistry(hb / 1.61145, 0.30)
    base_bb = chem.evaluate(7.40, 40.0, 0.98).buffer_base - 8.0
    ven = chem.solve(85.0, 0.70, base_bb)
    o2_in = oxygen_content(40.0, hb, 27.0)[0]

    vco2_small = MembraneOxygenator(0.4).solve_pass(1.0, 10.0, 1.0, ven.total_co2, o2_in, base_bb, hb, 37.0, chem).co2_removal_l_min * 1000.0
    vco2_mid = MembraneOxygenator(1.3).solve_pass(1.0, 10.0, 1.0, ven.total_co2, o2_in, base_bb, hb, 37.0, chem).co2_removal_l_min * 1000.0
    vco2_large = MembraneOxygenator(1.8).solve_pass(1.0, 10.0, 1.0, ven.total_co2, o2_in, base_bb, hb, 37.0, chem).co2_removal_l_min * 1000.0
    assert 55.0 <= vco2_small <= 90.0
    assert 130.0 <= vco2_mid <= 175.0
    assert vco2_mid > vco2_small * 1.6
    assert vco2_large - vco2_mid < 25.0


def test_oxygenator_methb_scaling_and_hypercapnic_low_sweep_ceiling(engine_factory):
    """MembraneOxygenator scales O2 content proportionally with MetHb fraction and preserves
    high post-oxygenator PCO2 under severe hypercapnia at low sweep flow."""
    ref_eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True)
    chem = ref_eng.resp.chemistry
    oxy = MembraneOxygenator(area_m2=1.8)

    p_norm = oxy.solve_pass(
        4.0, 4.0, 1.0, 22.0, 0.12, 48.0, 12.0, 37.0, chem, methb_fraction=0.0,
    )
    p_methb = oxy.solve_pass(
        4.0, 4.0, 1.0, 22.0, 0.12, 48.0, 12.0, 37.0, chem, methb_fraction=0.35,
    )
    assert p_methb.post_so2 < p_norm.post_so2 - 25.0
    assert p_methb.o2_out_l_l < p_norm.o2_out_l_l - 0.04

    base_in = ref_eng.resp.buffer_base
    b_in = chem.solve(220.0, 0.70, base_in, 7.0)
    res = oxy.solve_pass(
        blood_flow_l_min=4.0,
        sweep_gas_l_min=0.05,
        sweep_fio2=1.0,
        co2_in_mmol_l=b_in.total_co2,
        o2_in_l_l=0.14,
        base_in_meq_l=base_in,
        hb_g_dl=ref_eng.hemo.hb_conc,
        temp_c=37.0,
        chemistry=chem,
        pco2_in_guess=220.0,
        ph_in_guess=b_in.ph,
        po2_in_guess=40.0,
    )
    assert res.pco2_out_37 > 160.0


def test_palmer_2016_recirculation_and_arrest_zero_delivery(engine_factory, advance_time):
    """Palmér 2016: dual_lumen < fem_jug (~18-20%) < fem_fem; R -> 1 in arrest."""
    r_dl = recirculation_fraction(3.5, 5.0, CannulationType.DUAL_LUMEN)
    r_fj = recirculation_fraction(3.5, 5.0, CannulationType.FEM_JUG)
    r_ff = recirculation_fraction(3.5, 5.0, CannulationType.FEM_FEM)
    assert r_dl < r_fj < r_ff
    assert 0.12 <= r_fj <= 0.25
    assert recirculation_fraction(5.5, 5.0, CannulationType.FEM_JUG) > r_fj
    assert recirculation_fraction(4.0, 0.0, CannulationType.FEM_JUG) == pytest.approx(1.0)

    e_dl = _ards_engine(engine_factory)
    e_ff = _ards_engine(engine_factory)
    e_dl.start_vv_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=4.0, sweep_fio2=1.0, cannulation="dual_lumen")
    e_ff.start_vv_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=4.0, sweep_fio2=1.0, cannulation="fem_fem")
    advance_time(e_dl, 180.0, dt=0.25, monitors=False)
    advance_time(e_ff, 180.0, dt=0.25, monitors=False)
    assert e_ff.state.ecmo_recirculation > e_dl.state.ecmo_recirculation + 0.12
    assert e_dl.state.pao2 > e_ff.state.pao2 + 8.0

    # Cardiac arrest (CO=0): VV ECMO delivers zero net systemic O2.
    e_dl.set_rhythm("ASYSTOLE")
    advance_time(e_dl, 5.0, dt=0.25, monitors=False)
    assert e_dl.state.ecmo_recirculation == pytest.approx(1.0)
    assert e_dl.state.ecmo_o2_transfer == pytest.approx(0.0, abs=1e-6)


@pytest.mark.clinical
def test_mauri_2016_respiratory_drive_unloading(engine_factory, advance_time):
    """Mauri 2016: raising VV ECMO sweep lowers PaCO2 and reduces spontaneous RR/MV."""
    engine = _vent_engine(
        engine_factory,
        patient_kw={"age": 50, "weight": 70, "height": 175, "sex": "male"},
        mode="awake", dt=0.25, seed=7, ards_shunt=0.45,
    )
    engine.set_vent_settings(rr=6.0, vt=0.45, peep=8.0, ie="1:2", mode="PSV", p_support=8.0, fio2=0.60)
    engine.start_vv_ecmo(blood_flow_l_min=3.5, sweep_gas_l_min=0.5, sweep_fio2=1.0)
    advance_time(engine, 180.0, dt=0.25, monitors=False)
    paco2_low = engine.state.pa_co2
    rr_low = engine.resp.state.neural_rr
    mv_low = engine.resp.state.rr * engine.resp.state.vt / 1000.0

    engine.set_ecmo_sweep(7.0)
    advance_time(engine, 240.0, dt=0.25, monitors=False)
    mv_high = engine.resp.state.rr * engine.resp.state.vt / 1000.0
    assert engine.state.pa_co2 < paco2_low - 3.0
    assert mv_high < mv_low * 0.75
    assert engine.resp.state.neural_rr <= rr_low


@pytest.mark.clinical
def test_shekar_morales_drug_sequestration(engine_factory, advance_time):
    """Shekar 2012 (ex vivo); Morales Castro 2025: lipophilic drugs sequester; morphine spared; passivates."""
    base = _vent_engine(
        engine_factory,
        patient_kw={"age": 40, "weight": 70, "height": 170, "sex": "male"},
        mode="awake", dt=0.5, seed=9,
    )

    def _make(ecmo: bool, age_s: float = 0.0) -> SimulationEngine:
        eng = copy.deepcopy(base)
        if ecmo:
            eng.start_vv_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=4.0, prime_volume_ml=0.0)
            if age_s > 0.0:
                eng.extracorporeal.sequestration.circuit_age_s = age_s
        eng.give_drug_bolus("fentanyl", 200.0)
        eng.give_drug_bolus("propofol", 100.0)
        eng.give_drug_bolus("midazolam", 5.0)
        eng.give_drug_bolus("morphine", 10.0)
        advance_time(eng, 1200.0, dt=5.0, monitors=False)
        return eng

    ctrl = _make(ecmo=False)
    fresh = _make(ecmo=True, age_s=0.0)
    aged = _make(ecmo=True, age_s=8.0 * 3600.0)

    assert fresh.state.fentanyl_cp < ctrl.state.fentanyl_cp * 0.80
    assert fresh.state.propofol_cp < ctrl.state.propofol_cp * 0.85
    assert fresh.pk["midazolam"].state.c1 < ctrl.pk["midazolam"].state.c1 * 0.85
    assert fresh.state.midazolam_ce < ctrl.state.midazolam_ce * 0.90
    assert fresh.state.morphine_cp == pytest.approx(ctrl.state.morphine_cp, rel=0.03)
    assert aged.state.fentanyl_cp > fresh.state.fentanyl_cp
    assert aged.state.propofol_cp > fresh.state.propofol_cp


@pytest.mark.clinical
def test_prasser_2008_pmp_vs_microporous_sevoflurane_washout(engine_factory, advance_time):
    """Prasser 2008: microporous PPL oxygenator clears sevoflurane far faster than plasma-tight PMP."""
    base = _vent_engine(engine_factory, dt=0.5, seed=11, sevo=True)
    base.set_fgf(2.0, 2.0)
    base.set_vaporizer(2.5)
    advance_time(base, 600.0, dt=2.0, monitors=False)
    base.set_vaporizer(0.0)
    base.set_vent_power(False)

    def _washout(membrane: MembraneType) -> tuple[float, float]:
        eng = copy.deepcopy(base)
        eng.start_vv_ecmo(
            blood_flow_l_min=4.5, sweep_gas_l_min=4.0, sweep_fio2=1.0,
            membrane_type=membrane, prime_volume_ml=0.0,
        )
        advance_time(eng, 30.0, dt=0.5, monitors=False)
        early_exhaust = eng.extracorporeal.state.exhaust_sevo_percent
        advance_time(eng, 1770.0, dt=10.0, monitors=False)
        return eng.pk_sevo.state.p_art * 100.0, early_exhaust

    art_pmp, exh_pmp = _washout(MembraneType.PMP)
    art_ppl, exh_ppl = _washout(MembraneType.MICROPOROUS)
    assert exh_ppl > exh_pmp * 3.0
    assert art_ppl < art_pmp * 0.65


def test_prime_hemodilution_without_preload_surge(engine_factory, advance_time):
    """Priming an ECMO circuit dilutes Hb/Hct while keeping patient vascular volume steady."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.25, rng_seed=5),
        start=True,
        age=45,
        weight=70,
        height=170,
        sex="male",
    )
    advance_time(eng, 10.0, dt=0.25, monitors=False)
    hb_before = eng.state.hb_g_dl
    pat_bv_before = eng.hemo.patient_blood_volume
    map_before = eng.state.map

    eng.start_vv_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=4.0, prime_volume_ml=600.0)
    assert eng.hemo.hb_conc < hb_before - 1.0
    assert eng.hemo.patient_blood_volume == pytest.approx(pat_bv_before, abs=1.0)
    advance_time(eng, 15.0, dt=0.25, monitors=False)
    assert abs(eng.state.map - map_before) < 10.0

    pat_bv_on = eng.hemo.patient_blood_volume
    eng.stop_extracorporeal(reinfuse=False)
    assert eng.state.ecmo_mode == "none"
    assert eng.hemo.extracorporeal_volume_ml == 0.0
    assert eng.hemo.patient_blood_volume == pytest.approx(pat_bv_on, abs=1.0)


# ---------------------------------------------------------------------------
# VA ECMO hemodynamics, Harlequin syndrome, and nonpulsatile monitoring
# ---------------------------------------------------------------------------


@pytest.mark.clinical
def test_ostadal_donker_va_ecmo_flow_step_and_lv_unloading(engine_factory, advance_time):
    """Ostadal 2015 (porcine); Donker 2019 (simulation); Aissaoui 2012:
    Raising VA ECMO flow increases MAP while reducing native LV SV/CO and raising LAP;
    LV venting, inotropes, and volume unloading reduce LAP and relieve LV distension.
    """
    eng = _cardiogenic_shock_engine(engine_factory)
    advance_time(eng, 30.0, dt=0.25, monitors=False)
    base_map = eng.state.map
    base_sv = eng.state.sv

    eng.start_va_ecmo(blood_flow_l_min=1.5, sweep_gas_l_min=3.0, sweep_fio2=1.0, prime_volume_ml=0.0)
    advance_time(eng, 90.0, dt=0.25, monitors=False)
    s_low = eng.get_latest_state()

    eng.set_ecmo_flow(4.5)
    advance_time(eng, 180.0, dt=0.25, monitors=False)
    s_high = eng.get_latest_state()
    assert s_high.map > s_low.map + 12.0
    assert s_high.map > base_map + 10.0
    assert s_high.co == pytest.approx(s_high.intrinsic_co + s_high.pump_flow, abs=0.05)
    assert s_high.pulmonary_flow == pytest.approx(s_high.intrinsic_co, abs=0.05)
    assert s_high.sv < s_low.sv - 4.0
    assert s_high.sv < base_sv
    assert s_high.intrinsic_co < s_low.intrinsic_co
    assert s_high.lap > s_low.lap + 2.0

    # Weaning ramp down (Aissaoui 2012): stepping flow back to 1.5 L/min increases native SV.
    eng_wean = _cardiogenic_shock_engine(engine_factory)
    eng_wean.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, sweep_fio2=1.0, prime_volume_ml=0.0)
    advance_time(eng_wean, 150.0, dt=0.25, monitors=False)
    sv_at_45 = eng_wean.state.sv
    eng_wean.set_ecmo_flow(1.5)
    advance_time(eng_wean, 120.0, dt=0.25, monitors=False)
    assert eng_wean.state.sv > sv_at_45 + 4.0

    # LV venting (Donker 2019) directly unloads LAP at constant VA flow.
    lap_before_vent = eng.state.lap
    eng.set_ecmo_lv_vent(1.5)
    advance_time(eng, 120.0, dt=0.25, monitors=False)
    assert eng.state.lap < lap_before_vent - 3.0

    # Inotrope unloading (dobutamine) improves native SV and lowers LAP at high VA flow.
    eng_ino = _cardiogenic_shock_engine(engine_factory)
    eng_ino.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, sweep_fio2=1.0, prime_volume_ml=0.0)
    advance_time(eng_ino, 180.0, dt=0.25, monitors=False)
    lap_pre_ino, sv_pre_ino = eng_ino.state.lap, eng_ino.state.sv
    eng_ino.set_drug_rate("dobu", 10.0)
    advance_time(eng_ino, 240.0, dt=0.25, monitors=False)
    assert eng_ino.state.sv > sv_pre_ino + 3.0
    assert eng_ino.state.lap < lap_pre_ino - 1.5

    # Volume unloading (-700 mL) lowers LAP (Donker 2019).
    eng_vol = _cardiogenic_shock_engine(engine_factory)
    eng_vol.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, sweep_fio2=1.0, prime_volume_ml=0.0)
    advance_time(eng_vol, 180.0, dt=0.25, monitors=False)
    lap_pre_vol = eng_vol.state.lap
    eng_vol.hemo.add_volume(-700.0)
    advance_time(eng_vol, 120.0, dt=0.25, monitors=False)
    assert eng_vol.state.lap < lap_pre_vol - 2.0


@pytest.mark.clinical
def test_stevens_2017_harlequin_differential_oxygenation(engine_factory, advance_time):
    """Stevens 2017 (CFD simulation): peripheral femoral VA ECMO with recovering LV and hypoxic lungs
    causes right-radial, cerebral, and coronary desaturation while femoral blood stays hyperoxic;
    central VA ECMO eliminates the upper-lower gradient.
    """
    def _run(cannulation: str) -> SimulationEngine:
        eng = _vent_engine(
            engine_factory,
            patient_kw={"age": 50, "weight": 75, "height": 175, "sex": "male", "baseline_hb": 11.0},
            dt=0.25, seed=33, arterial_line=True, rr=10.0, vt=0.35, peep=5.0, fio2=0.25, ards_shunt=0.75,
        )
        eng.start_va_ecmo(
            blood_flow_l_min=3.2, sweep_gas_l_min=4.0, sweep_fio2=1.0,
            cannulation=cannulation, prime_volume_ml=0.0,
        )
        advance_time(eng, 180.0, dt=0.25, monitors=False)
        return eng

    periph = _run("peripheral_fem")
    central = _run("central")

    assert periph.state.lower_sao2 > 98.0
    assert periph.state.upper_sao2 < periph.state.lower_sao2 - 12.0
    assert periph.extracorporeal.state.coronary_sao2 < periph.state.lower_sao2 - 15.0

    abg_radial = periph.draw_blood_gas("right_radial")
    abg_femoral = periph.draw_blood_gas("femoral")
    abg_post = periph.draw_blood_gas("post_oxy")
    assert abg_radial.site == "right_radial"
    assert abg_femoral.site == "femoral"
    assert abg_femoral.pao2 > abg_radial.pao2 + 80.0
    assert abg_femoral.sao2 > abg_radial.sao2 + 12.0
    assert abg_post.pao2 > 250.0
    assert abs(central.state.upper_sao2 - central.state.lower_sao2) < 1e-6


@pytest.mark.invariant
def test_peripheral_va_ecmo_harlequin_step_size_invariance(engine_factory, advance_time):
    """Peripheral VA ECMO differential oxygenation agrees closely between dt=0.1 s and dt=2.0 s."""
    results = []
    for dt in (0.1, 2.0):
        eng = engine_factory(
            config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=19, arterial_line_enabled=True),
            start=True,
        )
        eng.set_vent_settings(rr=10.0, vt=0.36, peep=5.0, ie="1:2", mode="VCV", fio2=0.25)
        eng.set_ards_shunt(0.65)
        eng.start_va_ecmo(
            blood_flow_l_min=3.2, sweep_gas_l_min=4.0, sweep_fio2=1.0,
            cannulation="peripheral_fem", prime_volume_ml=0.0,
        )
        advance_time(eng, 120.0, dt=dt, monitors=False)
        results.append(eng)

    fine, coarse = results
    assert abs(coarse.extracorporeal.state.upper_body_pao2 - fine.extracorporeal.state.upper_body_pao2) < 2.5
    assert abs(coarse.state.upper_sao2 - fine.state.upper_sao2) < 1.5
    assert abs(coarse.state.map - fine.state.map) < 2.0


def test_va_ecmo_nonpulsatile_vfib_perfusion_coronary_and_monitors(engine_factory, advance_time):
    """VA ECMO maintains systemic and coronary perfusion during VF without false cardiac arrest,
    renders a flat arterial line at pump MAP, fails NIBP, drops SpO2 pleth, and lowers EtCO2.
    """
    eng = _vent_engine(
        engine_factory,
        patient_kw={"age": 55, "weight": 75, "height": 175, "sex": "male"},
        dt=0.25, seed=17, arterial_line=True,
    )
    advance_time(eng, 15.0, dt=0.25)
    etco2_baseline = eng.state.etco2

    eng.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, sweep_fio2=1.0, prime_volume_ml=0.0)
    eng.set_rhythm(RhythmType.VFIB)
    advance_time(eng, 45.0, dt=0.25)

    s = eng.get_latest_state()
    assert not s.cardiac_arrest
    assert s.pump_flow == pytest.approx(4.5, abs=0.05)
    assert s.intrinsic_co == pytest.approx(0.0, abs=1e-6)
    assert s.co == pytest.approx(4.5, abs=0.05)
    assert s.map > 50.0
    assert s.art_map == pytest.approx(s.map, abs=4.0)
    assert math.isnan(s.art_sbp) and math.isnan(s.art_dbp)
    assert not s.spo2_signal_valid
    assert eng.hemo.coronary.energy_reserve > 0.85
    assert eng.cerebral.cortical_function > 0.90
    assert s.etco2 < etco2_baseline * 0.45

    eng.measure_nibp()
    advance_time(eng, 35.0, dt=0.25)
    assert eng.state.nibp_measurement_failed

    eng.charge_defibrillator()
    advance_time(eng, 6.0, dt=0.25)
    eng.defibrillate(synchronized=False)
    advance_time(eng, 15.0, dt=0.25)
    assert eng.state.rhythm_type == RhythmType.SINUS
    assert eng.state.intrinsic_co > 0.5
    assert eng.state.etco2 > s.etco2 + 3.0


# ---------------------------------------------------------------------------
# Cardiopulmonary bypass
# ---------------------------------------------------------------------------


@pytest.mark.clinical
def test_magder_1998_cpb_venous_drainage_cross_clamp_alarms_and_weaning(engine_factory, advance_time):
    """Magder and De Varennes 1998 passive stressed-volume drainage, cardioplegia cross-clamp,
    bypass alarm suppression, low-reservoir safety, and weaning off CPB.
    """
    eng = _cpb_engine(engine_factory, dt=0.25)
    eng.set_continuous_fluid_rate(0.0)
    advance_time(eng, 10.0, dt=0.25)
    pat_bv_pre = eng.hemo.patient_blood_volume
    rbc_pre = eng.hemo.red_cell_volume_ml

    eng.start_cpb(
        blood_flow_l_min=4.5, sweep_gas_l_min=3.0, sweep_fio2=0.80,
        prime_volume_ml=1400.0, initial_reservoir_ml=800.0,
        venous_clamp_open=1.0, bypass_alarm_mode=True,
    )
    eng.set_vent_power(False)
    advance_time(eng, 90.0, dt=0.25)

    drained_ml = pat_bv_pre - eng.hemo.patient_blood_volume
    assert 800.0 <= drained_ml <= 2000.0
    assert eng.state.cpb_reservoir_ml > 1500.0
    assert eng.hemo.red_cell_volume_ml == pytest.approx(rbc_pre, rel=1e-4)
    assert eng.hemo.patient_blood_volume + eng.extracorporeal.total_circuit_mixing_volume_ml == pytest.approx(
        eng.hemo.blood_volume, abs=1e-6,
    )

    eng.set_cpb_cardioplegia(True)
    eng.set_ecmo_heater_cooler(True, 28.0)
    advance_time(eng, 60.0, dt=0.25)
    s_clamp = eng.get_latest_state()
    assert s_clamp.cpb_cross_clamp
    assert s_clamp.hr == 0.0 and s_clamp.sv == 0.0 and s_clamp.intrinsic_co == 0.0
    assert s_clamp.pump_flow == pytest.approx(4.5, abs=0.1)
    assert s_clamp.map > 45.0
    assert math.isnan(s_clamp.art_sbp) and math.isnan(s_clamp.art_dbp)
    assert not s_clamp.cardiac_arrest
    for silenced in ("Asystole", "EtCO2", "SpO2", "HR"):
        assert silenced not in s_clamp.alarms
    assert eng.hemo.coronary.energy_reserve > 0.85

    # Weaning: release cross-clamp, restart ventilation, clamp venous line to refill patient.
    eng.set_cpb_cross_clamp(False)
    eng.set_rhythm(RhythmType.SINUS)
    eng.set_ecmo_heater_cooler(True, 37.0)
    eng.set_vent_power(True)
    eng.set_cpb_venous_clamp(0.0)
    eng.set_ecmo_flow(2.0)
    advance_time(eng, 45.0, dt=0.25)
    assert eng.hemo.patient_blood_volume > pat_bv_pre - 500.0
    assert eng.state.cpb_reservoir_ml < 1100.0
    assert eng.state.intrinsic_co > 1.5

    # Low-reservoir safety alarm and reservoir fluid replenishment.
    advance_time(eng, 45.0, dt=0.25)
    assert eng.extracorporeal.state.reservoir_low_alarm
    assert "ReservoirLow" in eng.state.alarms
    eng.add_cpb_reservoir_fluid(600.0, kind="crystalloid")
    advance_time(eng, 2.0, dt=0.25)
    assert eng.state.cpb_reservoir_ml > 450.0
    assert not eng.extracorporeal.state.reservoir_low_alarm

    eng.set_bypass_alarm_mode(False)
    eng.stop_extracorporeal(reinfuse=False)
    advance_time(eng, 20.0, dt=0.25)
    assert eng.state.ecmo_mode == "none"
    assert eng.state.pump_flow == 0.0
    assert eng.state.co > 2.5 and eng.state.map > 50.0


@pytest.mark.clinical
def test_gordon_1975_and_eckmann_2000_hemodilution_and_hypothermic_viscosity(engine_factory, advance_time):
    """Gordon 1975: crystalloid CPB prime drops Hct, blood viscosity, and MAP vs blood prime;
    Eckmann 2000 (in vitro): cooling at fixed Hct increases blood viscosity and SVR.
    """
    cryst = _cpb_engine(engine_factory, dt=0.5)
    blood = _cpb_engine(engine_factory, dt=0.5)
    cryst.start_cpb(blood_flow_l_min=4.5, prime_volume_ml=1600.0, prime_hematocrit=0.0, water_target_c=37.0)
    blood.start_cpb(blood_flow_l_min=4.5, prime_volume_ml=1600.0, prime_hematocrit=0.42, prime_label="blood", water_target_c=37.0)
    cryst.set_cpb_cardioplegia(True)
    blood.set_cpb_cardioplegia(True)
    advance_time(cryst, 30.0, dt=0.5, monitors=False)
    advance_time(blood, 30.0, dt=0.5, monitors=False)

    assert cryst.state.hct < blood.state.hct - 0.07
    assert cryst.hemo._hct_viscosity_tpr < blood.hemo._hct_viscosity_tpr - 0.12
    assert cryst.state.map < blood.state.map - 6.0

    visc_warm = cryst.hemo._hct_viscosity_tpr
    svr_warm = cryst.state.svr
    cryst.set_ecmo_heater_cooler(True, 18.0)
    advance_time(cryst, 1200.0, dt=1.0, monitors=False)
    assert cryst.state.temp_c < 26.0
    assert cryst.hemo._hct_viscosity_tpr > visc_warm * 1.25
    assert cryst.state.svr > svr_warm * 1.15


@pytest.mark.clinical
def test_rajek_2000_cpb_cooling_rewarming_and_postbypass_afterdrop(engine_factory, advance_time):
    """Rajek 2000: cooling and rewarming on CPB leaves a core-to-periphery gradient
    causing post-bypass core afterdrop (~1.0-1.5 °C passive vs much smaller with Bair Hugger).
    """
    cooled_base = _cpb_engine(engine_factory, dt=1.0)
    cooled_base.set_continuous_fluid_rate(0.0)
    cooled_base.start_cpb(
        blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=1400.0,
        heater_cooler_on=True, water_target_c=28.0,
    )
    cooled_base.set_vent_power(False)
    cooled_base.set_cpb_cardioplegia(True)
    advance_time(cooled_base, 1200.0, dt=15.0, monitors=False)
    t_cooled = cooled_base.state.temp_c

    def _run_cpb_thermal(use_bair_hugger: bool) -> tuple[float, float, float]:
        eng = copy.deepcopy(cooled_base)
        if use_bair_hugger:
            eng.set_bair_hugger(43.0)
        eng.set_ecmo_heater_cooler(True, 38.0)
        for _ in range(140):
            advance_time(eng, 15.0, dt=15.0, monitors=False)
            if eng.state.temp_c >= 37.0:
                break
        t_wean = eng.state.temp_c
        grad_wean = t_wean - eng.thermal.peripheral_temp_c
        eng.set_cpb_cross_clamp(False)
        eng.set_rhythm(RhythmType.SINUS)
        eng.set_vent_power(True)
        eng.stop_extracorporeal(reinfuse=True)
        t_nadir = t_wean
        for _ in range(200):
            advance_time(eng, 15.0, dt=15.0, monitors=False)
            t_nadir = min(t_nadir, eng.state.temp_c)
        return t_cooled, grad_wean, t_wean - t_nadir

    cooled_p, grad_p, drop_passive = _run_cpb_thermal(use_bair_hugger=False)
    _, grad_w, drop_warmed = _run_cpb_thermal(use_bair_hugger=True)
    assert cooled_p < 32.5
    assert grad_p > 1.0
    assert 0.6 <= drop_passive <= 2.2
    assert grad_w < grad_p
    assert drop_warmed < drop_passive * 0.70


@pytest.mark.clinical
def test_murkin_1987_alpha_stat_vs_ph_stat_cerebral_blood_flow(engine_factory, advance_time):
    """Murkin 1987: at ~26-27 °C hypothermic CPB, alpha-stat preserves low CMRO2-coupled,
    pressure-autoregulated CBF, whereas pH-stat raises CBF (~1.5-2.2x) and makes CBF pressure-passive.
    """
    def _run_strategy(strategy: str, sweep_fco2: float) -> tuple[float, float]:
        eng = _cpb_engine(engine_factory, dt=0.5)
        eng.start_cpb(
            blood_flow_l_min=4.2, sweep_gas_l_min=2.5, sweep_fio2=0.80,
            sweep_fco2=sweep_fco2, blood_gas_strategy=strategy,
            heater_cooler_on=True, water_target_c=27.0,
        )
        eng.set_cpb_cardioplegia(True)
        eng.set_vent_power(False)
        eng.state.temp_c = 27.0
        eng.thermal.peripheral_temp_c = 27.0
        advance_time(eng, 180.0, dt=0.5, monitors=False)
        eng.set_ecmo_flow(3.5)
        advance_time(eng, 30.0, dt=0.5, monitors=False)
        cbf_low_map = eng.cerebral.last_cbf_ratio
        eng.set_ecmo_flow(5.5)
        advance_time(eng, 30.0, dt=0.5, monitors=False)
        return cbf_low_map, eng.cerebral.last_cbf_ratio

    cbf_alpha_low, cbf_alpha_high = _run_strategy("alpha_stat", sweep_fco2=0.0)
    cbf_ph_low, cbf_ph_high = _run_strategy("ph_stat", sweep_fco2=0.055)
    assert abs(cbf_alpha_high - cbf_alpha_low) < 0.05
    assert cbf_ph_high > cbf_alpha_high * 1.55
    assert cbf_ph_high > cbf_ph_low + 0.12


@pytest.mark.clinical
def test_cpb_pk_pd_and_sweep_sevoflurane(engine_factory, advance_time):
    """Hiraoka 2004 (propofol unbound fraction), Michelsen 2001 (remifentanil hypothermia),
    Mathew 2001 (hypothermic BIS drop), and microporous CPB sweep-gas sevoflurane delivery.
    """
    warm = _cpb_engine(engine_factory, dt=0.5, sevo=False)
    cold = _cpb_engine(engine_factory, dt=0.5, sevo=False)
    for eng in (warm, cold):
        eng.set_drug_rate("propofol", 100.0)
        eng.set_drug_rate("remi", 0.15)
        eng.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=1600.0, water_target_c=37.0)
        eng.set_cpb_cardioplegia(True)
    warm.state.temp_c = 37.0
    cold.state.temp_c = 28.0
    cold.set_ecmo_heater_cooler(True, 28.0)
    advance_time(warm, 600.0, dt=0.5)
    advance_time(cold, 600.0, dt=0.5)

    assert warm.state.albumin_g_l < 36.0
    assert warm.pk["propofol"].effect_input_fraction > 1.15
    assert cold.state.remi_cp > warm.state.remi_cp * 1.35
    assert cold.state.bis < warm.state.bis - 6.0

    # Separation from normothermic CPB preserves central propofol concentration
    # without discontinuities and lowers unbound effect_input_fraction when
    # albumin is restored (Hiraoka 2004; Dawson 1997 constant-infusion context).
    warm.set_cpb_cardioplegia(False)
    advance_time(warm, 60.0, dt=0.5, monitors=False)
    cp_before = warm.state.propofol_cp
    fu_before = warm.pk["propofol"].effect_input_fraction
    warm.stop_extracorporeal(reinfuse_reservoir=True)
    advance_time(warm, 1.0, dt=0.5, monitors=False)
    assert warm.state.propofol_cp == pytest.approx(cp_before, rel=0.05)
    assert abs(warm.pk["propofol"].effect_input_fraction - fu_before) < 0.05
    warm.give_albumin(500.0)
    advance_time(warm, 300.0, dt=0.5, monitors=False)
    assert warm.pk["propofol"].effect_input_fraction < fu_before - 0.05

    sevo_eng = engine_factory(
        config=SimulationConfig(mode="awake", dt=0.5, rng_seed=61, sevoflurane_enabled=True, arterial_line_enabled=True),
        start=True,
        age=60,
        weight=75,
        height=175,
        sex="male",
    )
    sevo_eng.set_airway_mode("ETT")
    sevo_eng.set_vent_power(False)
    sevo_eng.set_vaporizer(0.0)
    sevo_eng.start_cpb(
        blood_flow_l_min=4.5, sweep_gas_l_min=4.0, sweep_fio2=0.80,
        sweep_sevo_percent=2.2, membrane_type="microporous",
    )
    sevo_eng.set_cpb_cardioplegia(True)
    advance_time(sevo_eng, 600.0, dt=0.5)
    assert sevo_eng.state.mac_sevo > 0.65
    assert sevo_eng.state.bis < 60.0
    assert sevo_eng.extracorporeal.state.exhaust_sevo_percent > 0.5


@pytest.mark.clinical
def test_extracorporeal_cannula_sizing_pressure_drop_and_venous_drainage(engine_factory, advance_time):
    """Arterial line pressure follows Sinard 1991 M-number scaling and undersized cannulas alarm >300 mmHg;
    smaller venous cannulas reduce passive CPB gravity drainage conductance and immediately cap
    closed-circuit VA ECMO flow (including on paused start)."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=71, arterial_line_enabled=True),
        start=True,
        age=60,
        weight=75,
        height=175,
        sex="male",
    )
    eng.start_cpb(blood_flow_l_min=4.5, arterial_cannula_fr=22, venous_cannula_fr=32)
    advance_time(eng, 10.0, dt=0.5)
    p_22fr = eng.state.cpb_arterial_line_pressure
    assert 100.0 < p_22fr < 230.0
    assert "ArtLinePressure" not in eng.state.alarms

    eng.set_ecmo_cannulas(arterial_fr=15)
    advance_time(eng, 5.0, dt=0.5)
    p_15fr = eng.state.cpb_arterial_line_pressure
    assert p_15fr > 300.0
    assert p_15fr > p_22fr + 150.0
    assert "ArtLinePressure" in eng.state.alarms

    # Reducing pump flow brings line pressure back into safe range.
    eng.set_ecmo_flow(2.8)
    advance_time(eng, 5.0, dt=0.5)
    assert eng.state.cpb_arterial_line_pressure < 300.0
    assert "ArtLinePressure" not in eng.state.alarms

    # Venous cannula size limits passive CPB venous drainage.
    v_large = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=72),
        start=True, age=60, weight=75, height=175, sex="male",
    )
    v_small = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=72),
        start=True, age=60, weight=75, height=175, sex="male",
    )
    v_large.start_cpb(blood_flow_l_min=5.5, initial_reservoir_ml=800.0, venous_cannula_fr=36)
    v_small.start_cpb(blood_flow_l_min=5.5, initial_reservoir_ml=800.0, venous_cannula_fr=20)
    advance_time(v_large, 8.0, dt=0.5, monitors=False)
    advance_time(v_small, 8.0, dt=0.5, monitors=False)
    assert v_small.extracorporeal.state.venous_drainage_l_min < v_large.extracorporeal.state.venous_drainage_l_min * 0.75

    # Closed-circuit VA ECMO 20 Fr venous cannula caps flow immediately on paused start and during stepping,
    # below a 28 Fr cannula at high target flow, while keeping post-oxygenator ABG valid.
    e20 = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=False)
    e28 = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    e20.start_va_ecmo(blood_flow_l_min=6.5, sweep_gas_l_min=3.0, venous_cannula_fr=20, prime_volume_ml=0.0)
    assert e20.extracorporeal.state.blood_flow_l_min < 4.5
    post_abg = e20.draw_blood_gas(site="post_oxy")
    assert post_abg.pao2 > 60.0 and post_abg.ph > 7.30

    e20.start()
    e20.set_ecmo_flow(5.5)
    e28.start_va_ecmo(blood_flow_l_min=5.5, sweep_gas_l_min=3.0, venous_cannula_fr=28, prime_volume_ml=0.0)
    advance_time(e20, 2.0, dt=0.5, monitors=False)
    advance_time(e28, 2.0, dt=0.5, monitors=False)
    assert e20.extracorporeal.state.blood_flow_l_min < 4.5
    assert e28.extracorporeal.state.blood_flow_l_min > 5.0


def test_cpb_cardioplegia_buckberg_vs_del_nido(engine_factory, advance_time):
    """Buckberg 4:1 blood vs del Nido 1:4 differ in redose duration, crystalloid hemodilution,
    K+/Mg2+/lidocaine load, and hot-shot energy recovery."""
    buck = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=81, arterial_line_enabled=True),
        start=True, age=62, weight=75, height=175, sex="male",
    )
    buck.start_cpb(blood_flow_l_min=4.5, water_target_c=32.0)
    dn = copy.deepcopy(buck)
    k0 = buck.state.potassium
    hct0 = buck.state.hct
    mg0 = dn.state.magnesium

    buck.give_cardioplegia("buckberg", route="antegrade", phase="induction")
    dn.give_cardioplegia("del_nido", route="antegrade", phase="induction")
    advance_time(buck, 260.0, dt=2.0, monitors=False)
    advance_time(dn, 260.0, dt=2.0, monitors=False)

    # Both achieve rapid cold cardioplegic arrest and raise serum K+ during induction washout.
    assert buck.extracorporeal.state.cardioplegia_arrest
    assert dn.extracorporeal.state.cardioplegia_arrest
    assert buck.state.cpb_myocardial_temp_c < 20.0
    assert buck.state.potassium > k0 + 0.6
    # del Nido 1:4 (80% crystalloid) produces greater hemodilution and systemic lidocaine/Mg2+ than Buckberg 4:1.
    assert dn.extracorporeal.state.cardioplegia_crystalloid_ml > buck.extracorporeal.state.cardioplegia_crystalloid_ml * 3.0
    assert dn.state.hct < buck.state.hct - 0.015
    assert dn.state.hct < hct0 - 0.019
    assert dn.state.magnesium > mg0 + 0.15
    assert dn.state.lidocaine_ce > 0.25 and buck.state.lidocaine_ce < 0.01

    # Without redosing over 35 min, Buckberg loses arrest protection (breakthrough) while del Nido stays arrested.
    advance_time(buck, 2100.0, dt=5.0, monitors=False)
    advance_time(dn, 2100.0, dt=5.0, monitors=False)
    assert buck.extracorporeal.state.cardioplegia_breakthrough
    assert not buck.extracorporeal.state.cardioplegia_arrest
    assert dn.extracorporeal.state.cardioplegia_arrest and not dn.extracorporeal.state.cardioplegia_breakthrough

    # Warm terminal hot-shot restores myocardial energy reserve prior to unclamping.
    e_before = buck.hemo.coronary.energy_reserve
    buck.give_cardioplegia("buckberg", route="antegrade", phase="hot_shot")
    advance_time(buck, 160.0, dt=2.0, monitors=False)
    assert buck.hemo.coronary.energy_reserve > e_before + 0.05
    assert buck.state.cpb_myocardial_temp_c > 25.0


def test_cpb_retrograde_cardioplegia_cs_alarm_and_cad_protection(engine_factory, advance_time):
    """Retrograde coronary sinus pressure >40 mmHg alarms at excessive flow and protects severe CAD better than antegrade."""
    cad_ant = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=82),
        start=True, age=65, weight=75, height=175, sex="male", coronary_flow_reserve=1.1,
    )
    cad_ant.start_cpb(blood_flow_l_min=4.5, water_target_c=32.0)
    cad_ret = copy.deepcopy(cad_ant)
    cad_ant.give_cardioplegia("del_nido", route="antegrade", phase="induction")
    cad_ret.give_cardioplegia("del_nido", route="retrograde", phase="induction", flow_ml_min=450.0)
    advance_time(cad_ret, 10.0, dt=1.0)
    assert cad_ret.state.cpb_cs_pressure > 40.0
    assert "CSPressure" in cad_ret.state.alarms
    advance_time(cad_ant, 240.0, dt=2.0, monitors=False)
    advance_time(cad_ret, 230.0, dt=2.0, monitors=False)
    assert cad_ret.state.cpb_cardioplegia_protection > cad_ant.state.cpb_cardioplegia_protection + 0.15
    advance_time(cad_ant, 1800.0, dt=5.0, monitors=False)
    advance_time(cad_ret, 1800.0, dt=5.0, monitors=False)
    assert cad_ret.hemo.coronary.energy_reserve > cad_ant.hemo.coronary.energy_reserve + 0.03


def test_cpb_buckberg_maintenance_ca_free_and_alarm_cleanup(engine_factory, advance_time):
    """Buckberg 20-min redose maintains arrest, cardioplegia crystalloid avoids LR Ca load,
    and stopping extracorporeal support clears stale CPB/ECMO alarms."""
    cpb = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=85),
        start=True, age=60, weight=75, height=175, sex="male",
    )
    cpb.start_cpb(blood_flow_l_min=4.5, water_target_c=32.0)
    buck = copy.deepcopy(cpb)
    ca_before = cpb.state.ionized_calcium
    cpb.give_cardioplegia("del_nido", route="antegrade", phase="induction")
    advance_time(cpb, 260.0, dt=2.0, monitors=False)
    # Ca-free cardioplegia crystalloid dilutes ionized calcium rather than injecting LR Ca.
    assert cpb.state.ionized_calcium < ca_before

    # Buckberg 20-min maintenance redose maintains arrest through 40 min.
    buck.give_cardioplegia("buckberg", route="antegrade", phase="induction")
    advance_time(buck, 260.0, dt=2.0, monitors=False)
    advance_time(buck, 1200.0, dt=5.0, monitors=False)
    assert buck.extracorporeal.state.cardioplegia_arrest
    buck.give_cardioplegia("buckberg", route="antegrade", phase="maintenance")
    advance_time(buck, 1200.0, dt=5.0, monitors=False)
    assert buck.extracorporeal.state.cardioplegia_arrest

    # Stopping CPB clears stale ReservoirLow / ArtLinePressure / CSPressure alarms.
    cpb.extracorporeal.state.reservoir_low_alarm = True
    cpb.extracorporeal.state.arterial_line_high_alarm = True
    cpb.extracorporeal.state.coronary_sinus_high_alarm = True
    cpb.stop_extracorporeal(reinfuse=False)
    advance_time(cpb, 2.0, dt=1.0)
    assert "ReservoirLow" not in cpb.state.alarms
    assert "ArtLinePressure" not in cpb.state.alarms
    assert "CSPressure" not in cpb.state.alarms


def test_retrograde_cardioplegia_high_cs_pressure_attenuates_coverage():
    """Excessive cold retrograde coronary sinus pressure (>60 mmHg) attenuates myocardial
    protection via venous shunting (combined antegrade+retrograde and warm retrograde flow
    floor are verified in test_allen_1995_ikonomidis_1994_retrograde_cardioplegia_dynamics)."""
    c_safe = CardioplegiaController()
    c_high = CardioplegiaController()
    c_safe.start_dose("buckberg", route="retrograde", phase="induction", volume_ml=1000.0, flow_ml_min=250.0, temp_c=8.0)
    c_high.start_dose("buckberg", route="retrograde", phase="induction", volume_ml=1000.0, flow_ml_min=500.0, temp_c=8.0)
    cs_high = 0.0
    for _ in range(300):
        c_safe.step(1.0, cross_clamped=True, core_temp_c=32.0, patient_k_meq_l=4.0, patient_mg_mmol_l=0.9)
        out_h = c_high.step(1.0, cross_clamped=True, core_temp_c=32.0, patient_k_meq_l=4.0, patient_mg_mmol_l=0.9)
        cs_high = max(cs_high, out_h.coronary_sinus_pressure_mmhg)
    assert cs_high > 60.0
    assert c_safe.protection > c_high.protection + 0.03


def test_cpb_cardioplegia_protection_ph_stat_reporting_and_paused_act_sync(engine_factory, advance_time):
    """Protected/infusing cardioplegia avoids pinning ischemia to 1.0, extinguishes pre-clamp VF,
    preserves protection on zero-flow unclamp until arterial flow washes it out and restores sinus rhythm,
    reports pH-stat temperature-corrected ABG, and immediately syncs ACT on paused prime dilution."""
    cpb = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=91),
        start=True, age=60, weight=75, height=175, sex="male",
    )
    cpb.give_drug_bolus("heparin", 25000.0)
    advance_time(cpb, 10.0, dt=1.0, monitors=False)
    act_pre = cpb.state.act_s
    cpb.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, water_target_c=28.0, blood_gas_strategy="ph_stat")
    # Prime hemodilution immediately updates state.act_s while paused (before stepping).
    assert cpb.state.act_s < act_pre
    cpb.set_rhythm("VFIB")
    cpb.give_cardioplegia("del_nido", route="antegrade", phase="induction")
    advance_time(cpb, 180.0, dt=1.0, monitors=False)
    assert cpb.hemo.coronary.ischemia < 0.85
    assert cpb.extracorporeal.state.cardioplegia_arrest
    # Cross-clamped CPB ABG uses sweep_fio2 and pH-stat temperature correction when hypothermic.
    cpb.set_ecmo_fio2(0.75)
    cpb.set_ecmo_fco2(0.05)
    advance_time(cpb, 300.0, dt=2.0, monitors=False)
    abg = cpb.draw_blood_gas()
    assert abg.fio2 == pytest.approx(0.75)
    assert abg.report_temp_c == pytest.approx(cpb.state.temp_c, abs=0.05)
    assert abg.report_temp_c < 35.0
    # Unclamp with pump flow stopped (0.0 L/min, e.g., DHCA) preserves cardioplegia protection
    # and does NOT generate spontaneous reperfusion rhythm until arterial flow resumes.
    cpb.set_ecmo_flow(0.0)
    assert cpb.extracorporeal.state.blood_flow_l_min == 0.0
    cpb.set_cpb_cross_clamp(False)
    assert cpb.extracorporeal.cardioplegia.protection > 0.5
    assert cpb.extracorporeal.state.cardioplegia_arrest
    assert cpb.hemo.rhythm_type == RhythmType.VFIB

    # Resuming arterial flow washes out unclamped cardioplegia protection smoothly (and
    # stopping flow after washout cannot trigger phantom re-arrest); re-clamping +
    # del Nido + unclamping WITH pump flow extinguishes VF to organized sinus.
    cpb.set_ecmo_flow(4.5)
    advance_time(cpb, 180.0, dt=1.0, monitors=False)
    assert cpb.extracorporeal.cardioplegia.protection < 0.25
    assert not cpb.extracorporeal.state.cardioplegia_arrest
    cpb.set_ecmo_flow(0.0)
    advance_time(cpb, 1.0, dt=0.5, monitors=False)
    assert not cpb.extracorporeal.state.cardioplegia_arrest
    cpb.set_ecmo_flow(4.5)
    cpb.give_cardioplegia("del_nido", route="antegrade", phase="induction")
    advance_time(cpb, 260.0, dt=1.0, monitors=False)
    cpb.set_cpb_cross_clamp(False)
    assert cpb.hemo.rhythm_type == RhythmType.SINUS
    advance_time(cpb, 30.0, dt=1.0, monitors=False)
    assert cpb.extracorporeal.cardioplegia.protection < 0.25
    assert not cpb.extracorporeal.state.cardioplegia_arrest


@pytest.mark.invariant
def test_cpb_cardioplegia_step_size_invariance(engine_factory, advance_time):
    """CPB cardioplegia total crystalloid and reservoir floor are dt-invariant and never negative."""
    cpg_vols = []
    for dt in (0.5, 2.0):
        ce = engine_factory(config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=1), start=True)
        ce.start_cpb(blood_flow_l_min=4.5, initial_reservoir_ml=200.0)
        ce.give_cardioplegia("buckberg", route="antegrade", phase="induction")
        advance_time(ce, 260.0, dt=dt, monitors=False)
        assert ce.extracorporeal.state.reservoir_volume_ml >= 0.0
        cpg_vols.append(ce.extracorporeal.state.cardioplegia_crystalloid_ml)
    assert abs(cpg_vols[0] - cpg_vols[1]) < 5.0


# ---------------------------------------------------------------------------
# Mode switching, guards, ABG parity, prime validation, and eCPR invariants
# ---------------------------------------------------------------------------


@pytest.mark.invariant
def test_extracorporeal_mode_switching_and_colloid_prime_conservation(engine_factory, advance_time):
    """Cross-mode switching cleans up prior prime/flags without double-priming,
    and colloid/albumin priming plus reservoir fluid conserve 100% circuit volume."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=3, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    advance_time(eng, 5.0, dt=0.5, monitors=False)
    pat_bv0 = eng.hemo.patient_blood_volume

    # Colloid/albumin prime stays 100% intravascular (no instant third-space loss).
    eng.start_cpb(blood_flow_l_min=4.5, prime_volume_ml=1400.0, prime_label="albumin", initial_reservoir_ml=800.0)
    assert eng.hemo.patient_blood_volume == pytest.approx(pat_bv0, abs=1.0)
    assert eng.hemo.extracorporeal_volume_ml == pytest.approx(1400.0, abs=1e-6)
    added = eng.add_cpb_reservoir_fluid(500.0, kind="albumin")
    assert added == pytest.approx(500.0, abs=1e-6)
    assert eng.hemo.extracorporeal_volume_ml == pytest.approx(1900.0, abs=1e-6)

    # Apply CPB-specific controls, then switch directly to VV ECMO -> CPB flags clear and volume is not double-primed.
    eng.set_cpb_cardioplegia(True)
    eng.set_bypass_alarm_mode(True)
    advance_time(eng, 10.0, dt=0.5, monitors=False)
    pat_before_vv = eng.hemo.patient_blood_volume
    res_before_vv = eng.extracorporeal.state.reservoir_volume_ml
    eng.start_vv_ecmo(blood_flow_l_min=4.0, prime_volume_ml=600.0)
    assert eng.state.ecmo_mode == "vv_ecmo"
    assert eng.hemo.extracorporeal_volume_ml == pytest.approx(600.0, abs=1e-6)
    assert eng.hemo.patient_blood_volume == pytest.approx(pat_before_vv + res_before_vv, abs=1.0)
    assert eng.hemo._aortic_cross_clamp is False
    assert eng.hemo._cardioplegia_arrest is False
    assert eng.hemo._cpb_open_drainage is False
    assert eng.hemo._ecmo_arterial_flow_l_min == 0.0
    assert eng.extracorporeal.state.bypass_alarm_mode is False

    # Switch VV -> VA -> zero-prime CPB -> paused stop clears flags and telemetry immediately.
    eng.start_va_ecmo(blood_flow_l_min=3.5, prime_volume_ml=650.0)
    eng.set_ecmo_lv_vent(1.0)
    assert eng.hemo.extracorporeal_volume_ml == pytest.approx(650.0, abs=1e-6)
    bv_before_zero_cpb = eng.hemo.patient_blood_volume
    eng.start_cpb(blood_flow_l_min=4.5, prime_volume_ml=0.0, initial_reservoir_ml=800.0)
    assert eng.extracorporeal.state.lv_vent_l_min == 0.0
    assert eng.extracorporeal.state.reservoir_volume_ml == 0.0
    assert eng.hemo.extracorporeal_volume_ml == 0.0
    assert eng.hemo.blood_volume == pytest.approx(bv_before_zero_cpb, abs=1.0)
    eng.set_cpb_cardioplegia(True)
    eng.stop()
    eng.stop_extracorporeal(reinfuse=False)
    assert eng.state.ecmo_mode == "none"
    assert eng.state.pump_flow == 0.0
    assert eng.hemo.extracorporeal_volume_ml == 0.0
    assert eng.hemo._aortic_cross_clamp is False
    assert eng.hemo._cardioplegia_arrest is False
    assert eng.hemo._cpb_open_drainage is False
    assert eng.state.blood_volume == pytest.approx(eng.hemo.blood_volume, abs=1e-6)


def test_extracorporeal_mode_guards_and_vv_arrest_alarms(engine_factory, advance_time):
    """Mode-specific extracorporeal setters reject invalid modes and VV ECMO never silences VFIB alarms."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=5, arterial_line_enabled=True),
        start=True,
    )
    eng.start_vv_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=4.0, prime_volume_ml=0.0)
    with pytest.raises(ValueError, match="VA ECMO or CPB"):
        eng.set_bypass_alarm_mode(True)
    with pytest.raises(ValueError, match="VA ECMO or CPB"):
        eng.set_ecmo_lv_vent(1.5)
    with pytest.raises(ValueError, match="CPB"):
        eng.set_cpb_cross_clamp(True)
    with pytest.raises(ValueError, match="CPB"):
        eng.set_cpb_cardioplegia(True)
    with pytest.raises(ValueError, match="CPB"):
        eng.set_cpb_venous_clamp(0.0)
    with pytest.raises(ValueError, match="CPB"):
        eng.set_cpb_blood_gas_strategy("ph_stat")
    assert eng.extracorporeal.state.bypass_alarm_mode is False
    assert eng.extracorporeal.state.lv_vent_l_min == 0.0
    assert eng.extracorporeal.state.aortic_cross_clamp is False
    assert eng.extracorporeal.state.cardioplegia_arrest is False
    assert eng.extracorporeal.state.blood_gas_strategy.value == "alpha_stat"

    # Even if bypass_alarm_mode were forced directly, VV ECMO must still alarm on VFIB.
    eng.extracorporeal.state.bypass_alarm_mode = True
    eng.set_rhythm("VFIB")
    advance_time(eng, 20.0, dt=0.5)
    assert eng.state.cardiac_arrest is True
    assert "VFIB" in eng.state.alarms


def test_extracorporeal_abg_sites_and_temperature_parity(engine_factory, advance_time):
    """Pre/post-oxygenator ABGs require active support, fresh starts seed real patient gases,
    and hypothermic warming shifts both PaO2 and SaO2 consistently."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=7), start=True)
    with pytest.raises(ValueError, match="active"):
        eng.draw_blood_gas("pre_oxy")
    with pytest.raises(ValueError, match="active"):
        eng.draw_blood_gas("post_oxy")

    # Freshly started circuit before stepping should seed real patient gases (not default placeholders).
    eng.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, sweep_fio2=0.80, prime_volume_ml=0.0)
    eng.set_vent_power(False)
    pre0 = eng.draw_blood_gas("pre_oxy")
    post0 = eng.draw_blood_gas("post_oxy")
    assert 20.0 <= pre0.pao2 <= 70.0
    assert post0.pao2 > 200.0

    # At 28 °C, warming blood anaerobically to 37 °C shifts P50 upward so warmed SaO2 aligns with warmed PaO2.
    eng.set_cpb_cardioplegia(True)
    eng.set_ecmo_heater_cooler(True, 28.0)
    eng.state.temp_c = 28.0
    eng.thermal.peripheral_temp_c = 28.0
    advance_time(eng, 20.0, dt=0.5, monitors=False)
    pre_cold = eng.draw_blood_gas("pre_oxy")
    assert pre_cold.pao2 > eng.extracorporeal.state.pre_oxy_po2 + 5.0
    assert pre_cold.sao2 <= eng.extracorporeal.state.pre_oxy_so2 + 1.5


def test_extracorporeal_prime_validation_ecpr_bypass_alarm_gate_and_hypovolemic_drainage(
    engine_factory, advance_time
):
    """Verify prime hematocrit validation, eCPR monitor continuity, bypass-alarm pump gate,
    and closed-circuit drainage throttling during severe hypovolemia."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=5, arterial_line_enabled=True),
        start=True,
    )
    with pytest.raises(ValueError, match="hematocrit"):
        eng.start_va_ecmo(prime_label="blood", prime_hematocrit=0.0)
    with pytest.raises(ValueError, match="hematocrit"):
        eng.start_va_ecmo(prime_label="crystalloid", prime_hematocrit=0.35)

    # Blood prime defaults to Hct 0.55 and does not drop Hb precipitously.
    hb0 = eng.hemo.hb_conc
    eng.start_va_ecmo(
        blood_flow_l_min=4.0, sweep_gas_l_min=4.0, prime_volume_ml=600.0,
        prime_label="blood", bypass_alarm_mode=True,
    )
    assert eng.hemo.hb_conc >= hb0 - 0.3

    # eCPR (VA ECMO + chest compressions) preserves VA ECMO arterial perfusion instead of CPR collapse.
    eng.set_rhythm(RhythmType.VFIB)
    eng.set_chest_compressions(True)
    advance_time(eng, 10.0, dt=0.5)
    assert eng.state.map >= 45.0
    assert eng.state.art_map >= 45.0
    assert not eng.state.cardiac_arrest

    # Bypass alarm silence disables when pump flow drops to zero.
    eng.set_ecmo_flow(0.0)
    advance_time(eng, 10.0, dt=0.5)
    assert "Asystole" in eng.state.alarms or "VFIB" in eng.state.alarms or "Arrest" in eng.state.alarms

    # Closed-circuit ECMO throttles delivered blood flow during severe hypovolemia.
    eng.set_chest_compressions(False)
    eng.set_rhythm(RhythmType.SINUS)
    eng.set_ecmo_flow(5.0)
    eng.hemo.add_volume(-2200.0)
    advance_time(eng, 5.0, dt=0.5)
    assert eng.extracorporeal.state.blood_flow_l_min < 4.5
    eng.stop_extracorporeal(reinfuse=False)


@pytest.mark.clinical
def test_oxygenator_volatile_permeability_and_va_ecmo_watershed(engine_factory, advance_time):
    """Microporous PPL transfers sevoflurane ~10x faster than plasma-tight PMP (Prasser 2008; ex vivo
    sevoflurane in Morales Castro 2026; isoflurane in Wiesenack 2002, Philipp 2002); inhaled volatile
    via lungs maintains anesthesia on PMP VV-ECMO (extrapolated from isoflurane in Rand 2018, Scherer
    2020); peripheral VA-ECMO partitions upper/brain vs lower-body volatile tension across the aortic
    watershed (extending the flow-mixing CFD simulation of Stevens 2017)."""
    from anasim.core.clinical_actions import check_ecmo_volatile
    from anasim.extracorporeal import volatile_membrane_conductance

    # Conductance scales with membrane type and sweep flow and guards non-finite inputs.
    d_ppl = volatile_membrane_conductance(MembraneType.MICROPOROUS, 1.8, 3.0)
    d_pmp_lo = volatile_membrane_conductance(MembraneType.PMP, 1.8, 1.0)
    d_pmp_hi = volatile_membrane_conductance(MembraneType.PMP, 1.8, 10.0)
    assert d_ppl > 50.0 * d_pmp_lo
    assert d_pmp_hi > d_pmp_lo > 0.0
    assert math.isfinite(volatile_membrane_conductance(MembraneType.MICROPOROUS, math.inf, math.inf))
    assert volatile_membrane_conductance(MembraneType.PMP, math.nan, math.nan) == 0.0

    # 1. 2% sweep sevoflurane on CPB (PPL) vs central VA-ECMO (PMP) (Prasser 2008; isoflurane in Wiesenack 2002 / Philipp 2002).
    cpb_ppl = _cpb_engine(engine_factory, dt=0.5, sevo=True)
    cpb_ppl.set_vaporizer(0.0)
    cpb_ppl.set_vent_power(False)
    cpb_ppl.give_drug_bolus("heparin", 21000.0)
    advance_time(cpb_ppl, 30.0, dt=0.5, monitors=False)
    cpb_ppl.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, prime_volume_ml=0.0, sweep_sevo_percent=2.0)
    advance_time(cpb_ppl, 900.0, dt=1.0, monitors=False)

    ecmo_pmp = _cpb_engine(engine_factory, dt=0.5, sevo=True)
    ecmo_pmp.set_vaporizer(0.0)
    ecmo_pmp.set_vent_power(False)
    ecmo_pmp.start_va_ecmo(
        blood_flow_l_min=4.5, sweep_gas_l_min=4.0, prime_volume_ml=0.0,
        cannulation="central", sweep_sevo_percent=2.0,
    )
    fb_pmp = check_ecmo_volatile(ecmo_pmp, 2.0)
    assert fb_pmp is not None and fb_pmp.code == "pmp_volatile_delivery" and not fb_pmp.blocked
    advance_time(ecmo_pmp, 900.0, dt=1.0, monitors=False)

    assert cpb_ppl.pk_sevo.state.p_art > 0.012
    assert 0.0005 < ecmo_pmp.pk_sevo.state.p_art < cpb_ppl.pk_sevo.state.p_art * 0.30

    # 2. Pulmonary volatile delivery maintains anesthesia during PMP VV-ECMO (isoflurane in Rand 2018 / Scherer 2020).
    vv = _vent_engine(
        engine_factory,
        patient_kw={"age": 45, "weight": 75, "height": 175, "sex": "male", "baseline_hb": 10.5},
        dt=0.5, seed=42, sevo=True, rr=10.0, vt=0.32, peep=10.0, fio2=0.50, ards_shunt=0.50,
    )
    vv.start_vv_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=5.0, sweep_fio2=1.0, prime_volume_ml=0.0)
    vv.set_fgf(4.0, 0.0, 0.0)
    vv.set_vaporizer(2.5)
    advance_time(vv, 900.0, dt=1.0, monitors=False)
    assert vv.state.mac_sevo > 0.55

    # 3. Peripheral VA-ECMO volatile Harlequin watershed: lungs ventilating 0% sevo while femoral
    # return carries PPL-like oxygenator sevo -> lower-body arterial sevo >> upper-body/brain sevo.
    va_ws = _vent_engine(
        engine_factory,
        patient_kw={"age": 55, "weight": 75, "height": 175, "sex": "male"},
        dt=0.5, seed=31, sevo=True, rr=12.0, vt=0.50, peep=5.0, fio2=0.50,
    )
    va_ws.set_vaporizer(0.0)
    va_ws.start_va_ecmo(
        blood_flow_l_min=3.0, sweep_gas_l_min=4.0, prime_volume_ml=0.0,
        cannulation="peripheral_fem", membrane_type=MembraneType.MICROPOROUS, sweep_sevo_percent=2.5,
    )
    advance_time(va_ws, 600.0, dt=1.0, monitors=False)
    assert va_ws.pk_sevo.state.p_art_lower > va_ws.pk_sevo.state.p_art_upper + 0.004
    assert va_ws.pk_sevo.state.p_brain < va_ws.pk_sevo.state.p_art_lower - 0.003

    # Preserves legitimate p_art_upper == 0.0 when p_art_lower > 0.0 across zero-CO steps.
    va_ws.pk_sevo.state.p_art_upper = 0.0
    va_ws.pk_sevo.state.p_art_lower = 0.015
    va_ws.pk_sevo.state.p_art = 0.010
    va_ws.pk_sevo.step(1.0, 0.0, 0.0, 0.0, ecmo_is_arterial=True, ecmo_upper_share=0.2)
    assert va_ws.pk_sevo.state.p_art_upper == 0.0
    va_ws.pk_sevo.step(1.0, 0.0, 0.0, 0.0)
    assert va_ws.pk_sevo.state.p_art_upper == 0.0


@pytest.mark.invariant
def test_cardioplegia_stall_decay_zero_supply_and_cpb_line_pressures(engine_factory):
    """Stalled cardioplegia decays protection, zero blood supply does not count a dose,
    and CPB LV vent / arterial line pressures ramp smoothly to zero at zero flow."""
    cpg = CardioplegiaController()
    cpg.start_dose("buckberg", route="antegrade", phase="induction", volume_ml=1000.0, flow_ml_min=300.0, temp_c=8.0)
    for _ in range(120):
        cpg.step(1.0, cross_clamped=True, core_temp_c=32.0, patient_k_meq_l=4.0, patient_mg_mmol_l=0.9)
    prot_peak = cpg.protection
    cpg.flow_ml_min = 0.0
    for _ in range(1800):
        cpg.step(1.0, cross_clamped=True, core_temp_c=36.0, patient_k_meq_l=4.0, patient_mg_mmol_l=0.9)
    assert cpg.protection < prot_peak - 0.15

    cpg2 = CardioplegiaController()
    cpg2.start_dose("del_nido", route="antegrade", phase="induction", volume_ml=1000.0, flow_ml_min=300.0, temp_c=8.0)
    cpg2.step(
        1.0, cross_clamped=True, core_temp_c=32.0, patient_k_meq_l=4.0, patient_mg_mmol_l=0.9,
        blood_supply_available=False,
    )
    assert cpg2.doses_this_clamp == 0
    cpg2.step(
        1.0, cross_clamped=True, core_temp_c=32.0, patient_k_meq_l=4.0, patient_mg_mmol_l=0.9,
        blood_supply_available=True,
    )
    assert cpg2.doses_this_clamp == 1
    cpg2.stop_infusion()

    cpb_lv = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=3), start=True)
    cpb_lv.give_drug_bolus("heparin", 25000.0)
    cpb_lv.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, lv_vent_l_min=2.5)
    assert cpb_lv.extracorporeal.state.lv_vent_l_min == pytest.approx(2.5)
    p_low = cpb_lv.extracorporeal.update_line_pressures(70.0, 1.0)
    cpb_lv.extracorporeal.state.blood_flow_l_min = 0.002
    p_tiny = cpb_lv.extracorporeal.update_line_pressures(70.0, 1.0)
    cpb_lv.extracorporeal.state.blood_flow_l_min = 0.0
    p_zero = cpb_lv.extracorporeal.update_line_pressures(70.0, 1.0)
    assert p_zero == 0.0 and 0.0 < p_tiny < 15.0 < p_low


@pytest.mark.invariant
def test_extracorporeal_sweep_dalton_cap_atomic_switch_and_sevo_gate(engine_factory, advance_time):
    """Dalton sweep cap, arrested peripheral VA ABG FiO2, paused CPB/sweep sync,
    atomic mode-switch rejection, and sevoflurane_enabled gating."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=19), start=True)
    eng.give_drug_bolus("heparin", 25000.0)
    eng.set_vent_power(False)
    eng.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, sweep_fio2=1.0, sweep_fco2=0.05, prime_volume_ml=0.0)
    abg_cpb = eng.draw_blood_gas("arterial")
    assert abg_cpb.fio2 <= 0.95 + 1e-6

    # Paused CPB start with empty reservoir gates flow to 0 and cardioplegia previews pressure immediately.
    eng.stop()
    eng.start_cpb(
        blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0, initial_reservoir_ml=0.0,
    )
    assert eng.extracorporeal.state.blood_flow_l_min == 0.0
    eng.give_cardioplegia("buckberg", route="retrograde", phase="induction", flow_ml_min=300.0)
    assert eng.extracorporeal.cardioplegia.last_cs_pressure_mmhg > 0.0
    eng.stop_extracorporeal(reinfuse=False)

    # Arrested peripheral VA ECMO ABG reports sweep FiO2 when pulmonary flow == 0.
    eng.start()
    eng.set_fgf(0.5, 4.5, 0.0)
    eng.start_va_ecmo(
        blood_flow_l_min=4.5, sweep_gas_l_min=4.0, sweep_fio2=0.85, cannulation="peripheral_fem", prime_volume_ml=0.0,
    )
    eng.set_rhythm("ASYSTOLE")
    advance_time(eng, 10.0, dt=0.5, monitors=False)
    assert eng.draw_blood_gas("arterial").fio2 == pytest.approx(0.85, abs=0.01)

    # Atomic mode-switch rejection preserves active VA ECMO blood/state on invalid CPB parameters.
    bv_before = eng.hemo.blood_volume
    with pytest.raises(ValueError):
        eng.start_cpb(blood_flow_l_min=99.0)
    assert eng.extracorporeal.is_va
    assert eng.hemo.blood_volume == pytest.approx(bv_before, abs=1e-6)

    # sevoflurane_enabled=False prevents oxygenator volatile transfer.
    no_sevo = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=2, sevoflurane_enabled=False),
        start=True,
    )
    no_sevo.give_drug_bolus("heparin", 25000.0)
    no_sevo.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, prime_volume_ml=0.0, sweep_sevo_percent=4.0)
    advance_time(no_sevo, 60.0, dt=0.5, monitors=False)
    assert no_sevo.pk_sevo.state.p_art == 0.0

    # First paused set_ecmo_sweep call after sweep=0 updates coronary_supply_demand_ratio immediately.
    va_sw = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=7), start=True)
    va_sw.set_ards_shunt(0.85)
    advance_time(va_sw, 20.0, dt=0.5, monitors=False)
    va_sw.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, sweep_fio2=1.0, cannulation="peripheral_fem", prime_volume_ml=0.0)
    va_sw.set_rhythm("VFIB")
    advance_time(va_sw, 5.0, dt=0.5, monitors=False)
    va_sw.stop()
    va_sw.set_ecmo_sweep(0.0)
    va_sw.set_ecmo_sweep(4.0)
    sdr_first = va_sw.state.coronary_supply_demand_ratio
    va_sw.set_ecmo_sweep(4.0)
    assert sdr_first == pytest.approx(va_sw.state.coronary_supply_demand_ratio, rel=1e-6)


@pytest.mark.invariant
def test_vv_recirculation_alkalemia_convergence_and_ecpr_flow_continuity(engine_factory, advance_time):
    """High-flow VV recirculation lowers effective flow and stays finite in alkalemia/low-CPR;
    ECPR is continuous at pump_flow -> 0+ and obeys CO == pulmonary_flow + pump_flow."""
    vv_lo = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=8), start=True)
    vv_hi = copy.deepcopy(vv_lo)
    vv_lo.start_vv_ecmo(blood_flow_l_min=3.0, sweep_gas_l_min=3.0, prime_volume_ml=0.0, heater_cooler_on=True, water_target_c=30.0)
    vv_hi.start_vv_ecmo(blood_flow_l_min=6.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0, heater_cooler_on=True, water_target_c=30.0)
    advance_time(vv_lo, 5.0, dt=1.0, monitors=False)
    advance_time(vv_hi, 5.0, dt=1.0, monitors=False)
    assert vv_hi.extracorporeal.state.recirculation_fraction > vv_lo.extracorporeal.state.recirculation_fraction
    assert vv_hi.extracorporeal.state.effective_blood_flow_l_min < vv_hi.extracorporeal.state.blood_flow_l_min

    vv_hi.set_ecmo_flow(7.5)
    advance_time(vv_hi, 10.0, dt=1.0, monitors=False)
    assert math.isfinite(vv_hi.extracorporeal.state.post_oxy_po2)
    assert vv_hi.extracorporeal.state.post_oxy_po2 >= vv_hi.extracorporeal.state.pre_oxy_po2

    vv_alk = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=9), start=True)
    vv_alk.give_sodium_bicarbonate(500.0)
    advance_time(vv_alk, 360.0, dt=1.0, monitors=False)
    vv_alk.start_vv_ecmo(blood_flow_l_min=6.0, sweep_gas_l_min=15.0, prime_volume_ml=0.0)
    vv_alk.set_rhythm("VFIB")
    vv_alk.set_chest_compressions(True)
    vv_alk.set_cpr_quality(rate=60.0, depth_cm=2.0, recoil=0.4)
    advance_time(vv_alk, 5.0, dt=1.0, monitors=False)
    assert math.isfinite(vv_alk.state.ph) and math.isfinite(vv_alk.state.pa_co2)

    ecpr_base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=9), start=True)
    ecpr_base.set_rhythm("SINUS_BRADY")
    ecpr_base.set_chest_compressions(True)
    advance_time(ecpr_base, 2.0, dt=0.5, monitors=False)
    ecpr_tiny = copy.deepcopy(ecpr_base)
    ecpr_tiny.start_va_ecmo(blood_flow_l_min=0.001, sweep_gas_l_min=2.0, prime_volume_ml=0.0)
    ecpr_base.step(0.5)
    ecpr_tiny.step(0.5)
    assert abs(ecpr_tiny.state.co - ecpr_base.state.co) < 0.05
    assert abs(ecpr_tiny.state.map - ecpr_base.state.map) < 2.0
    assert ecpr_tiny.state.co == pytest.approx(
        ecpr_tiny.state.pulmonary_flow + ecpr_tiny.state.pump_flow, abs=1e-6,
    )


@pytest.mark.invariant
def test_cpb_dhca_drain_clamp_and_myocardial_rewarming(engine_factory, advance_time):
    """Cold CPB initializes myocardial_temp_c to core temp, clamps reservoir drain <= 4000 mL,
    preserves DHCA protection across unclamping/re-clamping, and passively rewarms after arrest off."""
    dhca = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=2),
        start=True, baseline_temp=28.0,
    )
    dhca.give_drug_bolus("heparin", 25000.0)
    dhca.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=1400.0)
    assert dhca.extracorporeal.cardioplegia.myocardial_temp_c == pytest.approx(28.0, abs=0.5)
    assert dhca.extracorporeal.state.venous_drainage_l_min > 0.5
    assert dhca.extracorporeal.state.post_oxy_po2 > 200.0
    dhca.extracorporeal.state.reservoir_volume_ml = 3800.0
    dhca.extracorporeal.state.blood_flow_l_min = 0.0
    net_delta_ml, _ = dhca.extracorporeal.compute_cpb_reservoir_step(
        30.0,
        patient_stressed_vol_ml=1200.0,
        patient_mcfp_mmhg=10.0,
        patient_blood_volume_ml=5000.0,
        min_patient_blood_volume_ml=1500.0,
    )
    assert dhca.extracorporeal.state.reservoir_volume_ml <= 4000.0 + 1e-6
    assert net_delta_ml >= -200.0 - 1e-6
    dhca.extracorporeal.state.reservoir_volume_ml = 1400.0
    dhca.extracorporeal.state.blood_flow_l_min = 4.5
    dhca.set_cpb_cross_clamp(True)
    dhca.give_cardioplegia("del_nido", volume_ml=1000.0, flow_ml_min=300.0, temp_c=8.0)
    advance_time(dhca, 240.0, dt=1.0, monitors=False)
    dhca.set_ecmo_flow(0.0)
    dhca.set_cpb_cross_clamp(False)
    advance_time(dhca, 600.0, dt=2.0, monitors=False)
    assert dhca.hemo.coronary.injury < 0.05
    prot_before = dhca.extracorporeal.cardioplegia.protection
    dhca.set_cpb_cross_clamp(True)
    advance_time(dhca, 2.0, dt=1.0, monitors=False)
    assert dhca.extracorporeal.cardioplegia.protection <= prot_before + 0.02

    dhca.set_cpb_cardioplegia(False)
    myo_t0 = dhca.extracorporeal.cardioplegia.myocardial_temp_c
    dhca.state.temp_c = 36.5
    advance_time(dhca, 180.0, dt=1.0, monitors=False)
    assert dhca.extracorporeal.cardioplegia.myocardial_temp_c > myo_t0 + 1.0


@pytest.mark.invariant
def test_ecpr_volatile_watershed_cpr_override_and_paused_sweep_zero_sync(engine_factory, advance_time):
    """ECPR volatile watershed uses pulmonary_flow, full VA-ECMO overrides raw compressions,
    and paused set_ecmo_flow at sweep=0 does not jump post-oxy PO2 upward."""
    ecpr = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=0.5, rng_seed=5),
        start=True,
    )
    ecpr.set_rhythm("VFIB")
    ecpr.set_chest_compressions(True)
    ecpr.start_va_ecmo(
        blood_flow_l_min=1.5, sweep_gas_l_min=2.0, sweep_fio2=1.0,
        cannulation="peripheral_fem", prime_volume_ml=0.0,
    )
    advance_time(ecpr, 30.0, dt=0.5, monitors=False)
    assert ecpr.state.pulmonary_flow > 0.2
    assert ecpr.pk_sevo.state.p_art > 0.002

    va_cpr = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=6), start=True)
    va_nocpr = copy.deepcopy(va_cpr)
    for eng, cpr_on in ((va_cpr, True), (va_nocpr, False)):
        eng.set_rhythm("VFIB")
        eng.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
        eng.set_chest_compressions(cpr_on)
        eng.give_drug_bolus("epi", 500.0)
        advance_time(eng, 45.0, dt=0.5, monitors=False)
    assert abs(va_cpr.state.map - va_nocpr.state.map) < 2.0

    sw0 = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=7), start=True)
    sw0.start_va_ecmo(
        blood_flow_l_min=3.5, sweep_gas_l_min=0.0, sweep_fio2=1.0,
        cannulation="peripheral_fem", prime_volume_ml=0.0,
    )
    advance_time(sw0, 5.0, dt=0.5, monitors=False)
    sw0.stop()
    po2_pre = sw0.extracorporeal.state.post_oxy_po2
    sw0.set_ecmo_flow(4.0)
    assert sw0.extracorporeal.state.post_oxy_po2 < po2_pre + 25.0


@pytest.mark.invariant
def test_cpb_and_va_ecmo_flow_transients_preserve_pao2_dt_invariance(engine_factory, advance_time):
    """Syncing updated CPB/VA-ECMO pump flow into co_now before respiration keeps PaO2 physical and dt-invariant."""
    # CPB empty-reservoir startup across dt = 0.1, 1.0, 2.0 s.
    cpb_peaks = []
    for dt in (0.1, 1.0, 2.0):
        eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=1), start=True)
        eng.give_drug_bolus("heparin", 25000.0)
        advance_time(eng, 15.0, dt=dt, monitors=False)
        eng.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, initial_reservoir_ml=0.0, prime_volume_ml=0.0)
        eng.set_cpb_cross_clamp(True)
        peak = 0.0
        for _ in range(round(10.0 / dt)):
            advance_time(eng, dt, dt=dt, monitors=False)
            peak = max(peak, eng.state.pao2)
        cpb_peaks.append(peak)
    assert max(cpb_peaks) < 700.0
    assert max(cpb_peaks) - min(cpb_peaks) < 30.0

    # VA-ECMO acute hypovolemic drainage throttle across dt = 0.1, 1.0, 2.0 s.
    va_vals = []
    for dt in (0.1, 1.0, 2.0):
        eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=2), start=True)
        eng.set_rhythm("VFIB")
        eng.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
        advance_time(eng, 10.0, dt=dt, monitors=False)
        eng.hemo.add_volume(-2200.0)
        advance_time(eng, 2.0, dt=dt, monitors=False)
        va_vals.append(eng.state.pao2)
    assert min(va_vals) > 350.0 and max(va_vals) < 700.0
    assert max(va_vals) - min(va_vals) < 30.0


@pytest.mark.invariant
def test_va_ecmo_and_cpb_low_flow_map_and_prime_continuity(engine_factory, advance_time):
    """VA-ECMO low-flow MAP and art_map rise monotonically, Q=0 vs 1e-6 CPB prime and ECPR
    nonpulsatile_map stay continuous, and zero-flow VA-ECMO keeps post-oxy equal to pre-oxy."""
    from itertools import pairwise

    maps, art_maps = [], []
    for q in (0.0, 0.05, 0.10, 0.15, 0.25, 0.50):
        e = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=3), start=True)
        e.set_rhythm("VFIB")
        if q > 0.0:
            e.start_va_ecmo(blood_flow_l_min=q, sweep_gas_l_min=1.0, prime_volume_ml=0.0)
        advance_time(e, 10.0, dt=0.5, monitors=True)
        maps.append(e.state.map)
        art_maps.append(e.state.art_map)
    for lo, hi in pairwise(maps):
        assert hi >= lo - 0.05
    for lo, hi in pairwise(art_maps):
        assert hi >= lo - 0.05
    assert maps[-1] > maps[0] + 3.0
    assert art_maps[-1] > art_maps[0] + 3.0

    res_q = []
    for q in (0.0, 1e-6):
        e = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=4), start=True)
        e.set_rhythm("ASYSTOLE")
        advance_time(e, 2.0, dt=0.5, monitors=False)
        e.give_drug_bolus("heparin", 25000.0)
        e.start_cpb(blood_flow_l_min=q, sweep_gas_l_min=2.0, prime_volume_ml=1400.0)
        e.step(0.5)
        res_q.append((e.state.pao2, e.state.pa_co2, e.state.hb_g_dl, e.state.fibrinogen_g_l, e.state.map))
    assert abs(res_q[0][0] - res_q[1][0]) < 2.0
    assert abs(res_q[0][1] - res_q[1][1]) < 0.5
    assert abs(res_q[0][2] - res_q[1][2]) < 0.2
    assert abs(res_q[0][3] - res_q[1][3]) < 0.1
    assert abs(res_q[0][4] - res_q[1][4]) < 0.05

    zf = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=7), start=True)
    zf.start_va_ecmo(blood_flow_l_min=0.0, sweep_gas_l_min=2.0, sweep_fio2=1.0, prime_volume_ml=0.0)
    assert abs(zf.extracorporeal.state.post_oxy_po2 - zf.extracorporeal.state.pre_oxy_po2) < 1.0

    np_pair = []
    for q in (0.0, 1e-6):
        ec = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=8), start=True)
        ec.set_rhythm("VFIB")
        ec.set_chest_compressions(True)
        if q > 0.0:
            ec.start_va_ecmo(blood_flow_l_min=q, sweep_gas_l_min=2.0, prime_volume_ml=0.0)
        ec.step(0.5)
        np_pair.append(ec.hemo.state.nonpulsatile_map)
    assert abs(np_pair[1] - np_pair[0]) < 1e-3


@pytest.mark.invariant
def test_peripheral_va_ecmo_regional_sao2_matches_right_radial_abg_during_methb(engine_factory, advance_time):
    """Peripheral VA-ECMO regional SaO2 matches right_radial ABG during MetHb transient and is smooth at 37.0 C."""
    va = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=5), start=True)
    va.set_rhythm("ASYSTOLE")
    va.trigger_methemoglobinemia(initial_fraction=0.45)
    va.start_va_ecmo(
        blood_flow_l_min=3.0, sweep_gas_l_min=3.0, sweep_fio2=1.0,
        cannulation="peripheral_fem", prime_volume_ml=0.0,
    )
    advance_time(va, 2.0, dt=0.5, monitors=False)
    abg_rr = va.draw_blood_gas("right_radial")
    assert abs(va.extracorporeal.state.upper_body_sao2 - abg_rr.sao2) < 1.5
    sao2_temps = []
    for tc in (36.999, 37.0, 37.001):
        va.state.temp_c = tc
        sao2_temps.append(va.draw_blood_gas("right_radial").sao2)
    assert abs(sao2_temps[0] - sao2_temps[1]) < 0.05 and abs(sao2_temps[1] - sao2_temps[2]) < 0.05


@pytest.mark.clinical
def test_allen_1995_ikonomidis_1994_retrograde_cardioplegia_dynamics():
    """Allen 1995, Ikonomidis 1994, and canine Partington 1989: retrograde cardioplegia RV coverage,
    warm flow floor (<40 mmHg CS pressure), combined antegrade+retrograde protection, and hot-shot boost."""
    from anasim.extracorporeal.cardioplegia import CardioplegiaController

    def _run_cpg(route: str, *, temp_c: float, flow: float, phase: str = "induction", pre_ante: bool = False):
        ctrl = CardioplegiaController()
        if pre_ante:
            ctrl.start_dose("buckberg", route="antegrade", phase="induction", volume_ml=500.0, flow_ml_min=250.0, temp_c=8.0)
            for _ in range(120):
                ctrl.step(1.0, cross_clamped=True, core_temp_c=32.0, patient_k_meq_l=4.2, patient_mg_mmol_l=0.9)
        ctrl.start_dose("buckberg", route=route, phase=phase, volume_ml=1000.0, flow_ml_min=flow, temp_c=temp_c)
        peak_cs = 0.0
        hot_boost = 0.0
        for _ in range(600):
            out = ctrl.step(1.0, cross_clamped=True, core_temp_c=32.0, patient_k_meq_l=4.2, patient_mg_mmol_l=0.9)
            peak_cs = max(peak_cs, out.coronary_sinus_pressure_mmhg)
            hot_boost += out.hot_shot_energy_boost
            if not ctrl.active_infusion:
                break
        return ctrl.protection, peak_cs, hot_boost

    prot_ret_only, cs_cold_250, _ = _run_cpg("retrograde", temp_c=8.0, flow=250.0)
    prot_combined, _, _ = _run_cpg("retrograde", temp_c=8.0, flow=250.0, pre_ante=True)
    prot_warm_low, cs_warm_low, _ = _run_cpg("retrograde", temp_c=37.0, flow=75.0)
    prot_warm_250, cs_warm_250, _ = _run_cpg("retrograde", temp_c=37.0, flow=250.0)
    _, _, boost_ant = _run_cpg("antegrade", temp_c=37.0, flow=200.0, phase="hot_shot")
    _, _, boost_ret = _run_cpg("retrograde", temp_c=37.0, flow=200.0, phase="hot_shot")
    assert cs_cold_250 <= 40.0
    assert cs_warm_low < cs_warm_250 < 35.0
    assert prot_combined > prot_ret_only + 0.05
    assert prot_warm_250 > prot_warm_low + 0.12
    assert boost_ant > boost_ret + 0.05


@pytest.mark.invariant
def test_cpb_hemostasis_conservation_and_clamped_zero_flow_parity(engine_factory, advance_time):
    """CPB initiation and separation conserve fibrinogen/platelet mass and clamped zero-flow CPB
    matches non-CPB coagulation consumption, glucose stress, and venous-return behavior."""
    base = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=11),
        start=True,
    )
    base.give_drug_bolus("heparin", 25000.0)
    advance_time(base, 30.0, dt=1.0, monitors=False)

    # 1. Initiation + immediate separation without reinfusion preserves concentration without artificial jump.
    sep = copy.deepcopy(base)
    fib_before = sep.coagulation.state.fibrinogen_g_l
    plt_before = sep.coagulation.state.platelets_10e9_l
    sep.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=2.5, prime_volume_ml=1400.0)
    fib_on = sep.coagulation.state.fibrinogen_g_l
    plt_on = sep.coagulation.state.platelets_10e9_l
    assert fib_on < fib_before and plt_on < plt_before
    sep.stop_extracorporeal(reinfuse=False, reinfuse_reservoir=False)
    assert sep.coagulation.state.fibrinogen_g_l == pytest.approx(fib_on, rel=1e-3)
    assert sep.coagulation.state.platelets_10e9_l == pytest.approx(plt_on, rel=1e-3)

    # 2. Clamped zero-flow, zero-prime CPB matches non-CPB coagulation, glucose, and MAP.
    clamped = copy.deepcopy(base)
    clamped.start_cpb(
        blood_flow_l_min=0.0, sweep_gas_l_min=0.0, prime_volume_ml=0.0,
        initial_reservoir_ml=0.0, venous_clamp_open=0.0, heater_cooler_on=False,
    )
    advance_time(base, 300.0, dt=1.0, monitors=False)
    advance_time(clamped, 300.0, dt=1.0, monitors=False)
    assert abs(clamped.state.fibrinogen_g_l - base.state.fibrinogen_g_l) < 0.05
    assert abs(clamped.state.platelets_10e9_l - base.state.platelets_10e9_l) < 5.0
    assert abs(clamped.state.glucose - base.state.glucose) < 3.0
    assert abs(clamped.state.map - base.state.map) < 1.5


@pytest.mark.invariant
def test_va_ecmo_watershed_transit_lag_and_lv_vent_flow_cap(engine_factory, advance_time):
    """Zero-native-CO peripheral VA-ECMO oxygenates all zones smoothly with arterial transit lag,
    and LV vent unloading is capped by arterial return flow."""
    from anasim.extracorporeal.system import watershed_ecmo_fractions
    from anasim.extracorporeal.types import CannulationType

    # 1. Watershed fractions reach 1.0 at q_lv = 0 and vary smoothly across low native CO.
    f0 = watershed_ecmo_fractions(4.0, 0.0, CannulationType.PERIPHERAL_FEM)
    f_tiny = watershed_ecmo_fractions(4.0, 1e-4, CannulationType.PERIPHERAL_FEM)
    assert all(x == pytest.approx(1.0, abs=1e-6) for x in f0)
    assert all(abs(a - b) < 1e-2 for a, b in zip(f0, f_tiny, strict=True))

    # 2. Desaturate upper-body blood on room air first so VA-ECMO reoxygenation exercises real transit lag.
    va = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=12), start=True)
    va.resp.equilibrate_oxygen(0.21, fin2=0.79)
    va.set_vent_power(False)
    va.set_airway_obstruction(1.0)
    advance_time(va, 150.0, dt=0.5, monitors=False)
    assert va.state.sao2 < 85.0
    va.set_rhythm("ASYSTOLE")
    advance_time(va, 5.0, dt=0.5, monitors=False)
    va.start_va_ecmo(
        blood_flow_l_min=4.0, sweep_gas_l_min=3.0, sweep_fio2=1.0,
        cannulation="peripheral_fem", prime_volume_ml=0.0,
    )
    advance_time(va, 0.5, dt=0.5, monitors=False)
    sao2_early = va.state.upper_sao2
    assert sao2_early < 90.0
    advance_time(va, 40.0, dt=0.5, monitors=False)
    assert va.state.upper_sao2 > 96.0
    assert va.state.upper_sao2 > sao2_early + 6.0

    # 3. LV vent cannot unload more blood than arterial return flow (2.5 L/min caps to 0.5 L/min).
    va_cap = copy.deepcopy(va)
    va.set_ecmo_flow(0.5)
    va.set_ecmo_lv_vent(0.5)
    va_cap.set_ecmo_flow(0.5)
    va_cap.set_ecmo_lv_vent(2.5)
    advance_time(va, 10.0, dt=0.5, monitors=False)
    advance_time(va_cap, 10.0, dt=0.5, monitors=False)
    assert va_cap.hemo.state.lap == pytest.approx(va.hemo.state.lap, abs=1e-3)
    assert va_cap.hemo.state.lap >= 0.0 and math.isfinite(va_cap.state.map)


@pytest.mark.invariant
def test_cardioplegia_stoichiometry_and_reclamp_route_reset():
    """Cardioplegia delivers fixed crystalloid K+/Mg2+ independent of serum levels and clears
    route history after unclamping."""
    from anasim.extracorporeal.cardioplegia import CardioplegiaController

    c_norm, c_high = CardioplegiaController(), CardioplegiaController()
    c_norm.start_dose("buckberg", route="antegrade", phase="induction", volume_ml=1000.0, flow_ml_min=300.0)
    c_high.start_dose("buckberg", route="antegrade", phase="induction", volume_ml=1000.0, flow_ml_min=300.0)
    k_norm, k_high, mg_norm, mg_high = 0.0, 0.0, 0.0, 0.0
    for _ in range(240):
        out_n = c_norm.step(1.0, cross_clamped=True, core_temp_c=32.0, patient_k_meq_l=4.0, patient_mg_mmol_l=0.85)
        out_h = c_high.step(1.0, cross_clamped=True, core_temp_c=32.0, patient_k_meq_l=7.5, patient_mg_mmol_l=2.5)
        k_norm += out_n.net_k_meq
        k_high += out_h.net_k_meq
        mg_norm += out_n.net_mg_mmol
        mg_high += out_h.net_mg_mmol
    assert abs(k_norm - k_high) < 0.05 and k_norm > 10.0
    assert abs(mg_norm - mg_high) < 0.05 and mg_norm > 0.5

    c_norm.step(600.0, cross_clamped=False, core_temp_c=37.0, patient_k_meq_l=4.0, patient_mg_mmol_l=0.85)
    assert c_norm.protection < 0.25
    assert not c_norm.had_antegrade_this_clamp and not c_norm.had_retrograde_this_clamp


@pytest.mark.invariant
def test_draining_va_ecmo_volatile_transfer_dt_invariance(engine_factory, advance_time):
    """Draining VA-ECMO volatile transfer stays dt-invariant across dt = 0.2 s vs 2.0 s."""
    sevos = []
    for dt in (0.2, 2.0):
        eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=14), start=True)
        eng.set_rhythm("VFIB")
        eng.start_va_ecmo(
            blood_flow_l_min=4.5, sweep_gas_l_min=3.0, sweep_sevo_percent=2.0,
            membrane_type="microporous", prime_volume_ml=0.0,
        )
        advance_time(eng, 10.0, dt=dt, monitors=False)
        eng.hemo.add_volume(-2200.0)
        advance_time(eng, 20.0, dt=dt, monitors=False)
        sevos.append(eng.pk_sevo.state.p_art)
    assert min(sevos) > 0.01
    assert abs(sevos[0] - sevos[1]) < 0.05


@pytest.mark.invariant
def test_cpb_clamped_blood_conservation_and_reservoir_fluid_deferral(engine_factory, advance_time):
    """Parked CPB at zero flow with clamped venous line conserves blood O2/CO2 mass and defers
    reservoir fluid chemistry/dilution until bypass flow resumes."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=21, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    eng.start_cpb(
        blood_flow_l_min=0.0, sweep_gas_l_min=0.0, prime_volume_ml=0.0,
        initial_reservoir_ml=200.0, venous_clamp_open=0.0, heater_cooler_on=False,
    )
    advance_time(eng, 10.0, dt=0.5, monitors=False)
    o2_before = eng.resp.gas_transport.blood_amount(eng.resp.gas_transport.oxygen)
    hb_before = eng.hemo.hb_conc
    cl_before = eng.state.chloride
    eng.add_cpb_reservoir_fluid(1000.0, kind="saline")
    advance_time(eng, 15.0, dt=0.5, monitors=False)
    assert eng.hemo.hb_conc == pytest.approx(hb_before, abs=0.05)
    assert eng.state.chloride == pytest.approx(cl_before, abs=0.2)
    assert abs(eng.resp.gas_transport.blood_amount(eng.resp.gas_transport.oxygen) - o2_before) < 0.05

    # Resuming bypass flow mixes the pending reservoir fluid into the patient circulation.
    eng.set_cpb_venous_clamp(1.0)
    eng.set_ecmo_flow(4.0)
    advance_time(eng, 30.0, dt=0.5, monitors=False)
    assert eng.hemo.hb_conc < hb_before - 0.5
    assert eng.state.chloride > cl_before + 1.0


@pytest.mark.invariant
def test_oxygenator_co2_balance_and_sequestration_flow_cap():
    """Oxygenator CO2 removal obeys blood-gas mass balance with O2 contraction, and circuit
    sequestration clearance never exceeds blood flow at low pump rates."""
    from anasim.extracorporeal.oxygenator import MembraneOxygenator
    from anasim.extracorporeal.sequestration import CircuitSequestration
    from anasim.physiology.blood_chemistry import BloodChemistry

    chem = BloodChemistry(hemoglobin_mmol_l=12.0 / 1.6114, hematocrit=0.36)
    oxy = MembraneOxygenator()
    eq_in = chem.evaluate(7.36, 50.0, 0.70)
    co2_in = eq_in.total_co2
    o2_in = 0.12
    out = oxy.solve_pass(
        blood_flow_l_min=4.0,
        sweep_gas_l_min=0.5,
        sweep_fio2=1.0,
        co2_in_mmol_l=co2_in,
        o2_in_l_l=o2_in,
        base_in_meq_l=eq_in.buffer_base,
        hb_g_dl=12.0,
        temp_c=37.0,
        chemistry=chem,
    )
    out_hi = oxy.solve_pass(
        blood_flow_l_min=4.0,
        sweep_gas_l_min=4.0,
        sweep_fio2=1.0,
        co2_in_mmol_l=co2_in,
        o2_in_l_l=o2_in,
        base_in_meq_l=eq_in.buffer_base,
        hb_g_dl=12.0,
        temp_c=37.0,
        chemistry=chem,
    )
    # Blood-side CO2 mass conservation holds across O2 gas contraction and Haldane oxygenation,
    # and higher sweep gas lowers outlet PCO2 substantially.
    assert out.co2_removal_l_min > 0.0
    assert out.co2_out_mmol_l < co2_in
    assert out.co2_removal_l_min == pytest.approx((co2_in - out.co2_out_mmol_l) * 4.0 * 0.02226, rel=0.02)
    assert out_hi.co2_removal_l_min > out.co2_removal_l_min * 3.0
    assert out_hi.pco2_out_37 < out.pco2_out_37 - 5.0

    from anasim.patient.patient import Patient
    from anasim.patient.pk_models import FentanylPK

    seq = CircuitSequestration()
    pk_zero = FentanylPK(Patient())
    pk_zero.state.c1 = 10.0
    seq.step(1.0, 0.0, {"fentanyl": pk_zero})
    assert pk_zero.state.c1 == pytest.approx(10.0, abs=1e-12)

    pk_low = FentanylPK(Patient())
    pk_low.state.c1 = 10.0
    mass_before = pk_low.state.c1 * pk_low.v1
    seq.step(1.0, 0.05, {"fentanyl": pk_low})
    removed = mass_before - pk_low.state.c1 * pk_low.v1
    assert 0.0 < removed <= 10.0 * (0.05 / 60.0) + 1e-9


@pytest.mark.clinical
def test_va_ecmo_severe_hypovolemia_caps_venous_return(engine_factory, advance_time):
    """Severe hypovolemia caps VA-ECMO total systemic venous return (Q_RV + Q_ECMO; Dickstein 2018)."""
    va = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=22, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    va.start_va_ecmo(
        blood_flow_l_min=4.5, sweep_gas_l_min=3.0, sweep_fio2=1.0,
        cannulation="peripheral_fem", prime_volume_ml=0.0,
    )
    va_hypo = copy.deepcopy(va)
    va_hypo.hemo.add_volume(-2400.0)
    advance_time(va, 30.0, dt=1.0, monitors=False)
    advance_time(va_hypo, 30.0, dt=1.0, monitors=False)
    assert va_hypo.extracorporeal.state.blood_flow_l_min < va.extracorporeal.state.blood_flow_l_min - 1.0


@pytest.mark.clinical
def test_cpb_oxygenator_sevoflurane_triggers_malignant_hyperthermia(engine_factory, advance_time):
    """MH responds to oxygenator sevoflurane on CPB even when the anesthesia vaporizer is off."""
    mh_cpb = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=23), start=True)
    mh_cpb.set_vaporizer(0.0)
    mh_cpb.start_cpb(
        blood_flow_l_min=4.5, sweep_gas_l_min=3.0, sweep_sevo_percent=2.5,
        membrane_type="microporous", prime_volume_ml=0.0,
    )
    advance_time(mh_cpb, 60.0, dt=1.0, monitors=False)
    mh_cpb.start_malignant_hyperthermia()
    advance_time(mh_cpb, 180.0, dt=1.0, monitors=False)
    assert mh_cpb.malignant_hyperthermia.severity > 0.25


@pytest.mark.clinical
def test_cpb_pre_clamp_afib_restoration_and_cold_myocardial_defib_resistance(engine_factory, advance_time):
    """Unclamping warm after cardioplegia preserves pre-clamp AFib instead of overwriting to SINUS,
    while deep myocardial hypothermia (<26 C) resists defibrillation until the myocardium rewarms."""
    cpb = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=24), start=True)
    cpb.set_rhythm("AFIB")
    advance_time(cpb, 5.0, dt=1.0, monitors=False)
    assert cpb.hemo.rhythm_type == RhythmType.AFIB
    cpb.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, water_target_c=34.0, prime_volume_ml=0.0)
    cpb.give_cardioplegia("del_nido", route="antegrade", phase="induction")
    advance_time(cpb, 260.0, dt=1.0, monitors=False)
    assert cpb.state.cpb_myocardial_temp_c < 22.0

    # Cold myocardial shock test: even if core is normothermic, a cold myocardium resists defibrillation.
    cold = copy.deepcopy(cpb)
    cold.state.temp_c = 36.5
    cold.thermal.core_temp_c = 36.5
    cold.set_cpb_cross_clamp(False)
    cold.set_cpb_cardioplegia(False)
    cold.set_rhythm("VFIB")
    cold.charge_defibrillator()
    advance_time(cold, 4.0, dt=0.5, monitors=False)
    cold.defibrillate(synchronized=False)
    assert cold.hemo.rhythm_type == RhythmType.VFIB

    # Warm reperfused myocardium restores pre-clamp AFib on unclamping.
    cpb.set_ecmo_heater_cooler(True, 37.0)
    cpb.state.temp_c = 36.5
    cpb.thermal.core_temp_c = 36.5
    cpb.extracorporeal.cardioplegia.myocardial_temp_c = 36.5
    cpb.extracorporeal.state.myocardial_temp_c = 36.5
    cpb.set_cpb_cross_clamp(False)
    assert cpb.hemo.rhythm_type == RhythmType.AFIB


@pytest.mark.invariant
def test_paused_extracorporeal_start_avoids_first_step_pressure_spike(engine_factory):
    """Starting VA-ECMO or primed CPB while paused settles pulmonary transit so step 1 has no MAP spike."""
    for start_fn, prime_ml in (("start_va_ecmo", 600.0), ("start_cpb", 1400.0)):
        eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=25), start=False)
        getattr(eng, start_fn)(blood_flow_l_min=4.0, sweep_gas_l_min=3.0, prime_volume_ml=prime_ml)
        map_paused = eng.state.map
        assert map_paused > 40.0
        eng.start()
        eng.step(0.5)
        assert abs(eng.state.map - map_paused) < 6.0


@pytest.mark.invariant
def test_cpb_discard_removes_circuit_drug_mass_and_small_cardioplegia_dose_registers(
    engine_factory, advance_time,
):
    """Stopping CPB without reinfusion discards drug mass in the circuit rather than keeping it
    in plasma, and brief (>= 1 mL) cardioplegia delivery registers protection cleanly."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=26), start=True)
    eng.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=1400.0, initial_reservoir_ml=800.0)
    eng.give_drug_bolus("heparin", 25000.0)
    advance_time(eng, 60.0, dt=1.0, monitors=False)
    eng_reinf = copy.deepcopy(eng)
    hep_before = eng.pk["heparin"].state.c1
    mass_before = hep_before * eng.pk["heparin"].v1

    eng.stop_extracorporeal(reinfuse=False)
    eng_reinf.stop_extracorporeal(reinfuse=True)
    # Discarding circuit blood preserves plasma concentration while removing circuit drug mass.
    assert eng.pk["heparin"].state.c1 == pytest.approx(hep_before, rel=0.02)
    mass_discard = eng.pk["heparin"].state.c1 * eng.pk["heparin"].v1
    mass_reinf = eng_reinf.pk["heparin"].state.c1 * eng_reinf.pk["heparin"].v1
    assert mass_discard < mass_reinf * 0.85
    assert mass_discard < mass_before * 0.85
    assert eng.hemo.blood_volume < eng_reinf.hemo.blood_volume - 500.0

    # Brief 1 s cardioplegia delivery (5 mL at 300 mL/min) registers dose and protection cleanly.
    cpg = CardioplegiaController()
    cpg.start_dose("del_nido", route="antegrade", phase="induction", volume_ml=1000.0, flow_ml_min=300.0, temp_c=8.0)
    out = cpg.step(1.0, cross_clamped=True, core_temp_c=32.0, patient_k_meq_l=4.0, patient_mg_mmol_l=0.9)
    assert out.delivered_total_ml >= 4.5
    assert cpg.dose_count == 1
    assert cpg.protection > 0.0

    # Isolated CPB prime stopped with reinfuse_reservoir=True does not flush unmixed prime or bleed patient blood.
    iso = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=27), start=False)
    bv0, hb0 = iso.hemo.blood_volume, iso.hemo.hb_conc
    iso.start_cpb(blood_flow_l_min=0.0, venous_clamp_open=0.0, prime_volume_ml=1500.0, initial_reservoir_ml=800.0)
    iso.stop_extracorporeal(reinfuse=False, reinfuse_reservoir=True)
    assert iso.hemo.blood_volume == pytest.approx(bv0, abs=1e-6)
    assert iso.hemo.hb_conc == pytest.approx(hb0, abs=1e-6)


@pytest.mark.invariant
def test_va_ecmo_restart_preserves_harlequin_regional_blood_gases():
    """Stopping and restarting peripheral VA ECMO with zero prime preserves regional arterial gases
    and differential hypoxemia rather than snapping upper-body blood to systemic arterial gas."""
    from anasim.web import WebSession

    sess = WebSession({"scenario_id": "va_ecmo_harlequin", "practice_mode": "independent"})
    eng = sess.engine
    assert sess.scenario is not None and sess.case_run is not None
    upper_before = eng.state.upper_sao2
    radial_before = eng.draw_blood_gas(site="right_radial").pao2
    assert upper_before < 90.0 and radial_before < 65.0

    flow = eng.extracorporeal.state.blood_flow_l_min
    sweep = eng.extracorporeal.state.sweep_gas_l_min
    fio2 = eng.extracorporeal.state.sweep_fio2
    eng.stop_extracorporeal(reinfuse=False)
    assert eng.resp.has_regional_arterial_pools
    assert eng.state.upper_sao2 == pytest.approx(upper_before, abs=0.5)
    eng.start_va_ecmo(
        blood_flow_l_min=flow,
        sweep_gas_l_min=sweep,
        sweep_fio2=fio2,
        prime_volume_ml=0.0,
    )
    radial_after = eng.draw_blood_gas(site="right_radial").pao2
    assert eng.state.upper_sao2 == pytest.approx(upper_before, abs=0.5)
    assert radial_after == pytest.approx(radial_before, abs=2.0)
    sess.case_run.observe(0.0, force=True)
    outcomes = {o.id: o.check(eng) for o in sess.scenario.outcomes}
    assert outcomes["upper_sao2"] is False
    assert outcomes["stability"] is False


@pytest.mark.invariant
def test_isolated_cpb_circuit_does_not_absorb_patient_transfusion(engine_factory, advance_time):
    """With CPB flow stopped and venous line clamped, PRBC transfusion stays strictly in the patient
    so discarding the circuit before vs after transfusion leaves identical patient RBC mass."""
    base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=28), start=True)
    base.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=1400.0, initial_reservoir_ml=800.0)
    advance_time(base, 15.0, dt=0.5, monitors=False)
    base.set_ecmo_flow(0.0)
    base.set_cpb_venous_clamp(0.0)
    base.step(0.5)
    assert base.hemo.cpb_blood_isolated

    discard_before = copy.deepcopy(base)
    discard_after = copy.deepcopy(base)

    discard_before.stop_extracorporeal(reinfuse=False, reinfuse_reservoir=False)
    rbc_before_tx = discard_before.hemo.red_cell_volume_ml
    discard_before.hemo.add_volume(600.0, hematocrit=0.55, label="blood")

    discard_after.hemo.add_volume(600.0, hematocrit=0.55, label="blood")
    discard_after.stop_extracorporeal(reinfuse=False, reinfuse_reservoir=False)

    assert discard_before.hemo.red_cell_volume_ml - rbc_before_tx == pytest.approx(330.0, abs=0.5)
    assert discard_after.hemo.red_cell_volume_ml == pytest.approx(
        discard_before.hemo.red_cell_volume_ml, abs=1e-6,
    )
    assert discard_after.hemo.get_hematocrit() == pytest.approx(
        discard_before.hemo.get_hematocrit(), abs=1e-6,
    )
    assert discard_after.hemo.fluids.plasma_albumin_g_l == pytest.approx(
        discard_before.hemo.fluids.plasma_albumin_g_l, abs=1e-6,
    )


def test_stopping_cpb_while_clamped_keeps_asystole_and_denies_weaning_credit():
    """Stopping CPB while cross-clamped and cardioplegia-arrested does not restore sinus rhythm
    or credit separation/stability in cpb_weaning."""
    from anasim.web import WebSession

    sess = WebSession({"scenario_id": "cpb_weaning", "practice_mode": "guided"})
    assert sess.case_run is not None
    sess.engine.start()
    res = sess.apply_command("extracorporeal_stop", {"reinfuse": False})
    assert res is not None and res["feedback"]["code"] == "cpb_stop_while_clamped"
    assert sess.engine.hemo.rhythm_type == RhythmType.ASYSTOLE
    assert sess.engine.state.rhythm_type == RhythmType.ASYSTOLE

    for _ in range(12):
        sess.case_run.before_step()
        sess.engine.step(0.5)
        sess.case_run.observe(0.5)
    debrief = sess.apply_command("case_finish", {})["debrief"]
    assert [o["id"] for o in debrief["outcomes"] if o["achieved"]] == []
    assert any(ev["code"] == "cpb_stop_while_clamped" for ev in debrief["safety_events"])
