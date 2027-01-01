"""Tests for extracorporeal support: membrane oxygenator, VV ECMO, VA ECMO, and CPB."""

import copy
import math
from itertools import pairwise

import pytest

from anasim.core.engine import SimulationEngine
from anasim.core.enums import RhythmType
from anasim.core.runtime import step_temperature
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
from anasim.physiology.gas_transport import CO2_L_PER_MMOL
from anasim.physiology.resuscitation import ShockResult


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


@pytest.mark.invariant
@pytest.mark.parametrize("mode", ["vv_ecmo", "va_ecmo"])
def test_ecmo_gas_conservation(engine_factory, advance_time, mode: str):
    """Exact O2, CO2, and buffer-base conservation during VV and VA ECMO."""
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


@pytest.mark.invariant
def test_vv_ecmo_step_size_invariance(engine_factory, advance_time):
    """VV ECMO gas exchange is invariant between dt=0.05 s and dt=0.25 s."""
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
    advance_time(base, 200.0, dt=1.0, monitors=False)
    pre_paco2 = base.state.pa_co2
    assert base.state.sao2 < 88.0
    assert base.state.pao2 < 58.0
    assert pre_paco2 > 45.0

    # Full VV ECMO rescues oxygenation and ventilation.
    base.start_vv_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=5.0, sweep_fio2=1.0, cannulation="fem_jug")
    advance_time(base, 240.0, dt=1.0, monitors=False)
    s_high = base.get_latest_state()
    assert s_high.sao2 > 93.0
    assert s_high.pao2 > 68.0
    assert 30.0 <= s_high.pa_co2 <= 45.0
    assert s_high.pa_co2 < pre_paco2 - 5.0
    assert s_high.ecmo_o2_transfer > 100.0
    assert s_high.ecmo_co2_removal > 120.0

    # Drop blood flow (4.5 -> 2.0 L/min): PaO2/SaO2 fall sharply, PaCO2 changes little.
    e_qb = copy.deepcopy(base)
    e_qb.set_ecmo_flow(2.0)
    advance_time(e_qb, 180.0, dt=1.0, monitors=False)
    s_low_qb = e_qb.get_latest_state()
    assert s_low_qb.sao2 < s_high.sao2 - 5.0
    assert s_low_qb.pao2 < s_high.pao2 - 15.0
    assert abs(s_low_qb.pa_co2 - s_high.pa_co2) < 8.0

    # Drop circuit FiO2 (1.0 -> 0.40): PaO2 drops, PaCO2 virtually unchanged.
    e_fio2 = copy.deepcopy(base)
    e_fio2.set_ecmo_fio2(0.40)
    advance_time(e_fio2, 180.0, dt=1.0, monitors=False)
    s_low_fio2 = e_fio2.get_latest_state()
    assert s_low_fio2.pao2 < s_high.pao2 - 10.0
    assert abs(s_low_fio2.pa_co2 - s_high.pa_co2) < 3.0

    # Drop sweep gas (5.0 -> 1.0 L/min): PaCO2 rises strongly, SaO2 barely changes.
    base.set_ecmo_sweep(1.0)
    advance_time(base, 300.0, dt=1.0, monitors=False)
    s_low_sweep = base.get_latest_state()
    assert s_low_sweep.pa_co2 > s_high.pa_co2 + 8.0
    assert abs(s_low_sweep.sao2 - s_high.sao2) < 5.0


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


@pytest.mark.invariant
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


@pytest.mark.clinical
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
    e_ff = copy.deepcopy(e_dl)
    e_dl.start_vv_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=4.0, sweep_fio2=1.0, cannulation="dual_lumen")
    e_ff.start_vv_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=4.0, sweep_fio2=1.0, cannulation="fem_fem")
    advance_time(e_dl, 180.0, dt=1.0, monitors=False)
    advance_time(e_ff, 180.0, dt=1.0, monitors=False)
    assert e_ff.state.ecmo_recirculation > e_dl.state.ecmo_recirculation + 0.12
    assert e_dl.state.pao2 > e_ff.state.pao2 + 8.0

    # Cardiac arrest (CO=0): VV ECMO delivers zero net systemic O2 while equilibrating post-oxy gas.
    e_dl.set_rhythm("ASYSTOLE")
    advance_time(e_dl, 5.0, dt=1.0, monitors=False)
    assert e_dl.state.ecmo_recirculation == pytest.approx(1.0)
    assert e_dl.state.ecmo_o2_transfer == pytest.approx(0.0, abs=1e-6)
    assert e_dl.extracorporeal.state.post_oxy_po2 > 600.0
    assert e_dl.draw_blood_gas("post_oxy").pao2 > 600.0


@pytest.mark.clinical
def test_mauri_2016_respiratory_drive_unloading(engine_factory, advance_time):
    """Mauri 2016: raising VV ECMO sweep lowers PaCO2 and reduces spontaneous RR/MV."""
    engine = _vent_engine(
        engine_factory,
        patient_kw={"age": 50, "weight": 70, "height": 175, "sex": "male"},
        mode="awake", dt=1.0, seed=7, ards_shunt=0.45,
    )
    engine.set_vent_settings(rr=6.0, vt=0.45, peep=8.0, ie="1:2", mode="PSV", p_support=8.0, fio2=0.60)
    engine.start_vv_ecmo(blood_flow_l_min=3.5, sweep_gas_l_min=0.5, sweep_fio2=1.0)
    advance_time(engine, 180.0, dt=1.0, monitors=False)
    paco2_low = engine.state.pa_co2
    rr_low = engine.resp.state.neural_rr
    mv_low = engine.resp.state.rr * engine.resp.state.vt / 1000.0

    engine.set_ecmo_sweep(7.0)
    advance_time(engine, 240.0, dt=1.0, monitors=False)
    mv_high = engine.resp.state.rr * engine.resp.state.vt / 1000.0
    assert engine.state.pa_co2 < paco2_low - 3.0
    assert mv_high < mv_low * 0.75
    assert engine.resp.state.neural_rr <= rr_low + 0.05


@pytest.mark.clinical
def test_shekar_morales_drug_sequestration(engine_factory, advance_time):
    """Shekar 2012 (ex vivo); Morales Castro 2025: lipophilic drugs sequester; morphine spared; passivates."""
    base = _vent_engine(
        engine_factory,
        patient_kw={"age": 40, "weight": 70, "height": 170, "sex": "male"},
        mode="awake", dt=0.5, seed=9,
    )

    def _run_sequestration(ecmo: bool, age_s: float = 0.0):
        eng = copy.deepcopy(base)
        if ecmo:
            eng.start_vv_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=4.0, prime_volume_ml=0.0)
            if age_s > 0.0:
                eng.extracorporeal.sequestration.circuit_age_s = age_s
        eng.give_drug_bolus("fentanyl", 200.0)
        eng.give_drug_bolus("propofol", 100.0)
        eng.give_drug_bolus("midazolam", 5.0)
        eng.give_drug_bolus("morphine", 10.0)
        # Verify full-engine sequestration wiring over 60 s, then step PK + CircuitSequestration to 1200 s.
        advance_time(eng, 60.0, dt=5.0, monitors=False)
        pks = {k: eng.pk[k] for k in ("fentanyl", "propofol", "midazolam", "morphine")}
        for _ in range(1140):
            for pk in pks.values():
                pk.step(1.0, 0.0)
            if ecmo:
                eng.extracorporeal.sequestration.step(1.0, 4.0, pks)
        return pks

    ctrl = _run_sequestration(ecmo=False)
    fresh = _run_sequestration(ecmo=True, age_s=0.0)
    aged = _run_sequestration(ecmo=True, age_s=8.0 * 3600.0)

    assert fresh["fentanyl"].state.c1 < ctrl["fentanyl"].state.c1 * 0.80
    assert fresh["propofol"].state.c1 < ctrl["propofol"].state.c1 * 0.85
    assert fresh["midazolam"].state.c1 < ctrl["midazolam"].state.c1 * 0.85
    assert fresh["midazolam"].state.ce < ctrl["midazolam"].state.ce * 0.90
    assert fresh["morphine"].state.c1 == pytest.approx(ctrl["morphine"].state.c1, rel=0.03)
    assert aged["fentanyl"].state.c1 > fresh["fentanyl"].state.c1
    assert aged["propofol"].state.c1 > fresh["propofol"].state.c1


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
        advance_time(eng, 30.0, dt=1.0, monitors=False)
        early_exhaust = eng.extracorporeal.state.exhaust_sevo_percent
        advance_time(eng, 600.0, dt=10.0, monitors=False)
        return eng.pk_sevo.state.p_art * 100.0, early_exhaust

    art_pmp, exh_pmp = _washout(MembraneType.PMP)
    art_ppl, exh_ppl = _washout(MembraneType.MICROPOROUS)
    assert exh_ppl > exh_pmp * 3.0
    assert art_ppl < art_pmp * 0.65


@pytest.mark.invariant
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
    advance_time(eng, 30.0, dt=1.0, monitors=False)
    base_map = eng.state.map
    base_sv = eng.state.sv

    eng.start_va_ecmo(blood_flow_l_min=1.5, sweep_gas_l_min=3.0, sweep_fio2=1.0, prime_volume_ml=0.0)
    advance_time(eng, 90.0, dt=1.0, monitors=False)
    s_low = eng.get_latest_state()

    eng.set_ecmo_flow(4.5)
    advance_time(eng, 180.0, dt=1.0, monitors=False)
    s_high = eng.get_latest_state()
    assert s_high.map > s_low.map + 12.0
    assert s_high.map > base_map + 10.0
    assert s_high.co == pytest.approx(s_high.intrinsic_co + s_high.pump_flow, abs=0.05)
    assert s_high.pulmonary_flow == pytest.approx(s_high.intrinsic_co, abs=0.05)
    assert s_high.sv < s_low.sv - 4.0
    assert s_high.sv < base_sv
    assert s_high.intrinsic_co < s_low.intrinsic_co
    assert s_high.lap > s_low.lap + 2.0

    high_base = copy.deepcopy(eng)

    # Weaning ramp down (Aissaoui 2012): stepping flow back to 1.5 L/min increases native SV.
    eng_wean = copy.deepcopy(high_base)
    sv_at_45 = eng_wean.state.sv
    eng_wean.set_ecmo_flow(1.5)
    advance_time(eng_wean, 120.0, dt=1.0, monitors=False)
    assert eng_wean.state.sv > sv_at_45 + 4.0

    # LV venting (Donker 2019) directly unloads LAP at constant VA flow.
    lap_before_vent = eng.state.lap
    eng.set_ecmo_lv_vent(1.5)
    advance_time(eng, 120.0, dt=1.0, monitors=False)
    assert eng.state.lap < lap_before_vent - 3.0

    # Inotrope unloading (dobutamine) improves native SV and lowers LAP at high VA flow.
    eng_ino = copy.deepcopy(high_base)
    lap_pre_ino, sv_pre_ino = eng_ino.state.lap, eng_ino.state.sv
    eng_ino.set_drug_rate("dobu", 10.0)
    advance_time(eng_ino, 240.0, dt=1.0, monitors=False)
    assert eng_ino.state.sv > sv_pre_ino + 3.0
    assert eng_ino.state.lap < lap_pre_ino - 1.5

    # Volume unloading (-700 mL) lowers LAP (Donker 2019).
    eng_vol = high_base
    lap_pre_vol = eng_vol.state.lap
    eng_vol.hemo.add_volume(-700.0)
    advance_time(eng_vol, 120.0, dt=1.0, monitors=False)
    assert eng_vol.state.lap < lap_pre_vol - 2.0


@pytest.mark.clinical
def test_stevens_2017_harlequin_differential_oxygenation(engine_factory, advance_time):
    """Stevens 2017 (CFD simulation): peripheral femoral VA ECMO with recovering LV and hypoxic lungs
    causes right-radial, cerebral, and coronary desaturation while femoral blood stays hyperoxic;
    central VA ECMO eliminates the upper-lower gradient.
    """
    base_harl = _vent_engine(
        engine_factory,
        patient_kw={"age": 50, "weight": 75, "height": 175, "sex": "male", "baseline_hb": 11.0},
        dt=1.0, seed=33, arterial_line=True, rr=10.0, vt=0.35, peep=5.0, fio2=0.25, ards_shunt=0.75,
    )

    def _run(cannulation: str) -> SimulationEngine:
        eng = copy.deepcopy(base_harl)
        eng.start_va_ecmo(
            blood_flow_l_min=3.2, sweep_gas_l_min=4.0, sweep_fio2=1.0,
            cannulation=cannulation, prime_volume_ml=0.0,
        )
        advance_time(eng, 180.0, dt=1.0, monitors=False)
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


def test_va_ecmo_nonpulsatile_vfib_perfusion_coronary_and_monitors(
    engine_factory, advance_time, shock_succeeds,
):
    """VA ECMO maintains systemic and coronary perfusion during VF without false cardiac arrest,
    renders a flat arterial line at pump MAP, fails NIBP, drops SpO2 pleth, and lowers EtCO2.
    """
    eng = _vent_engine(
        engine_factory,
        patient_kw={"age": 55, "weight": 75, "height": 175, "sex": "male"},
        dt=0.25, seed=17, arterial_line=True,
    )
    eng._shock_rng = shock_succeeds
    advance_time(eng, 15.0, dt=1.0, monitors=False)
    etco2_baseline = eng.state.etco2

    eng.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, sweep_fio2=1.0, prime_volume_ml=0.0)
    eng.set_rhythm(RhythmType.VFIB)
    advance_time(eng, 35.0, dt=1.0, monitors=False)
    advance_time(eng, 10.0, dt=0.25, monitors=True)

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
    advance_time(eng, 6.0, dt=1.0, monitors=False)
    eng.defibrillate(synchronized=False)
    advance_time(eng, 15.0, dt=1.0, monitors=False)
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
    eng = _cpb_engine(engine_factory, dt=1.0)
    eng.set_continuous_fluid_rate(0.0)
    advance_time(eng, 10.0, dt=1.0, monitors=False)
    pat_bv_pre = eng.hemo.patient_blood_volume
    rbc_pre = eng.hemo.red_cell_volume_ml

    eng.start_cpb(
        blood_flow_l_min=4.5, sweep_gas_l_min=3.0, sweep_fio2=0.80,
        prime_volume_ml=1400.0, initial_reservoir_ml=800.0,
        venous_clamp_open=1.0, bypass_alarm_mode=True,
    )
    eng.set_vent_power(False)
    advance_time(eng, 90.0, dt=1.0, monitors=False)

    drained_ml = pat_bv_pre - eng.hemo.patient_blood_volume
    assert 800.0 <= drained_ml <= 2000.0
    assert eng.state.cpb_reservoir_ml > 1500.0
    assert eng.hemo.red_cell_volume_ml == pytest.approx(rbc_pre, rel=1e-4)
    assert eng.hemo.patient_blood_volume + eng.extracorporeal.total_circuit_mixing_volume_ml == pytest.approx(
        eng.hemo.blood_volume, abs=1e-6,
    )

    eng.set_cpb_cardioplegia(True)
    eng.set_ecmo_heater_cooler(True, 28.0)
    advance_time(eng, 55.0, dt=1.0, monitors=False)
    advance_time(eng, 5.0, dt=0.5, monitors=True)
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
    advance_time(eng, 45.0, dt=1.0, monitors=False)
    assert eng.hemo.patient_blood_volume > pat_bv_pre - 500.0
    assert eng.state.cpb_reservoir_ml < 1100.0
    assert eng.state.intrinsic_co > 1.5

    # Low-reservoir safety alarm and reservoir fluid replenishment.
    advance_time(eng, 40.0, dt=1.0, monitors=False)
    advance_time(eng, 5.0, dt=0.5, monitors=True)
    assert eng.extracorporeal.state.reservoir_low_alarm
    assert "ReservoirLow" in eng.state.alarms
    eng.add_cpb_reservoir_fluid(600.0, kind="crystalloid")
    advance_time(eng, 2.0, dt=0.5, monitors=True)
    assert eng.state.cpb_reservoir_ml > 450.0
    assert not eng.extracorporeal.state.reservoir_low_alarm

    eng.set_bypass_alarm_mode(False)
    eng.stop_extracorporeal(reinfuse=False)
    advance_time(eng, 20.0, dt=1.0, monitors=False)
    assert eng.state.ecmo_mode == "none"
    assert eng.state.pump_flow == 0.0
    assert eng.state.co > 2.5 and eng.state.map > 50.0


@pytest.mark.clinical
def test_gordon_1975_and_eckmann_2000_hemodilution_and_hypothermic_viscosity(engine_factory, advance_time):
    """Gordon 1975: crystalloid CPB prime drops Hct, blood viscosity, and MAP vs blood prime;
    Eckmann 2000 (in vitro): cooling at fixed Hct increases blood viscosity and SVR.
    """
    cryst = _cpb_engine(engine_factory, dt=0.5)
    cryst.give_drug_bolus("heparin", 300.0 * cryst.patient.weight)
    blood = copy.deepcopy(cryst)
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
    advance_time(cryst, 1050.0, dt=10.0, monitors=False)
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
    cooled_base.give_drug_bolus("roc", 70.0)
    cooled_base.set_drug_rate("roc", 10.0)
    cooled_base.give_drug_bolus("heparin", 300.0 * cooled_base.patient.weight)
    cooled_base.start_cpb(
        blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=1400.0,
        heater_cooler_on=True, water_target_c=28.0,
    )
    cooled_base.set_vent_power(False)
    cooled_base.set_cpb_cardioplegia(True)
    # Verify full-engine CPB cooling wiring over 180 s, then advance ThermalModel/HX to 1200 s.
    advance_time(cooled_base, 180.0, dt=15.0, monitors=False)
    for _ in range(68):
        cooled_base.thermal.update_depth(
            cooled_base.state.temp_c, cooled_base.state.propofol_ce, cooled_base.state.mac_sevo,
        )
        step_temperature(cooled_base, 15.0)
    t_cooled = cooled_base.state.temp_c

    def _run_cpb_thermal(use_bair_hugger: bool) -> tuple[float, float, float]:
        eng = copy.deepcopy(cooled_base)
        if use_bair_hugger:
            eng.set_bair_hugger(43.0)
        eng.set_ecmo_heater_cooler(True, 38.0)
        # Verify full-engine rewarming wiring over 120 s, then advance ThermalModel/HX to 37 °C.
        advance_time(eng, 120.0, dt=15.0, monitors=False)
        for _ in range(132):
            if eng.state.temp_c >= 37.0:
                break
            eng.thermal.update_depth(eng.state.temp_c, eng.state.propofol_ce, eng.state.mac_sevo)
            step_temperature(eng, 15.0)
        t_wean = eng.state.temp_c
        grad_wean = t_wean - eng.thermal.peripheral_temp_c
        eng.set_cpb_cardioplegia(False)
        eng.set_cpb_cross_clamp(False)
        eng.set_rhythm(RhythmType.SINUS)
        eng.set_vent_power(True)
        eng.stop_extracorporeal(reinfuse=True)
        # Verify post-bypass separation over 60 s, then track passive vs warmed afterdrop to 30 min.
        advance_time(eng, 60.0, dt=15.0, monitors=False)
        assert not eng.state.cardiac_arrest
        assert eng.state.co > 2.5
        t_nadir = min(t_wean, eng.state.temp_c)
        for _ in range(116):
            eng.thermal.update_depth(eng.state.temp_c, eng.state.propofol_ce, eng.state.mac_sevo)
            step_temperature(eng, 15.0)
            if eng.state.temp_c < t_nadir:
                t_nadir = eng.state.temp_c
            elif eng.state.temp_c > t_nadir + 0.05:
                break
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
    base_cpb = _cpb_engine(engine_factory, dt=2.0)

    def _run_strategy(strategy: str, sweep_fco2: float) -> tuple[float, float]:
        eng = copy.deepcopy(base_cpb)
        eng.start_cpb(
            blood_flow_l_min=4.2, sweep_gas_l_min=2.5, sweep_fio2=0.80,
            sweep_fco2=sweep_fco2, blood_gas_strategy=strategy,
            heater_cooler_on=True, water_target_c=27.0,
        )
        eng.set_cpb_cardioplegia(True)
        eng.set_vent_power(False)
        eng.state.temp_c = 27.0
        eng.thermal.peripheral_temp_c = 27.0
        advance_time(eng, 180.0, dt=2.0, monitors=False)
        eng.set_ecmo_flow(3.5)
        advance_time(eng, 30.0, dt=2.0, monitors=False)
        cbf_low_map = eng.cerebral.last_cbf_ratio
        eng.set_ecmo_flow(5.5)
        advance_time(eng, 30.0, dt=2.0, monitors=False)
        return cbf_low_map, eng.cerebral.last_cbf_ratio

    cbf_alpha_low, cbf_alpha_high = _run_strategy("alpha_stat", sweep_fco2=0.0)
    cbf_ph_low, cbf_ph_high = _run_strategy("ph_stat", sweep_fco2=0.055)
    assert abs(cbf_alpha_high - cbf_alpha_low) < 0.05
    assert cbf_ph_high > cbf_alpha_high * 1.55
    assert cbf_ph_high > cbf_ph_low + 0.12


@pytest.mark.clinical
def test_cpb_pk_pd_and_albumin_restoration(engine_factory, advance_time):
    """Hiraoka 2004 / Dawson 1997 (propofol unbound fraction and post-CPB albumin restoration),
    Michelsen 2001 (remifentanil hypothermia), and Mathew 2001 (hypothermic BIS drop).
    """
    warm = _cpb_engine(engine_factory, dt=2.0, sevo=False)
    warm.set_drug_rate("propofol", 100.0)
    warm.set_drug_rate("remi", 0.15)
    warm.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=1600.0, water_target_c=37.0)
    warm.set_cpb_cardioplegia(True)
    cold = copy.deepcopy(warm)
    warm.state.temp_c = 37.0
    cold.state.temp_c = 28.0
    cold.set_ecmo_heater_cooler(True, 28.0)
    advance_time(warm, 600.0, dt=5.0, monitors=False)
    advance_time(cold, 600.0, dt=5.0, monitors=False)

    assert warm.state.albumin_g_l < 36.0
    assert warm.pk["propofol"].effect_input_fraction > 1.15
    assert cold.state.remi_cp > warm.state.remi_cp * 1.35
    assert cold.state.bis < warm.state.bis - 6.0

    # Separation from normothermic CPB preserves central propofol concentration
    # without discontinuities and lowers unbound effect_input_fraction when
    # albumin is restored (Hiraoka 2004; Dawson 1997 constant-infusion context).
    warm.set_cpb_cardioplegia(False)
    advance_time(warm, 60.0, dt=5.0, monitors=False)
    cp_before = warm.state.propofol_cp
    fu_before = warm.pk["propofol"].effect_input_fraction
    warm.stop_extracorporeal(reinfuse_reservoir=True)
    advance_time(warm, 1.0, dt=1.0, monitors=False)
    assert warm.state.propofol_cp == pytest.approx(cp_before, rel=0.05)
    assert abs(warm.pk["propofol"].effect_input_fraction - fu_before) < 0.05
    warm.give_albumin(500.0)
    advance_time(warm, 300.0, dt=5.0, monitors=False)
    assert warm.pk["propofol"].effect_input_fraction < fu_before - 0.05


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
    for eng in (buck, dn):
        cpg = eng.extracorporeal.cardioplegia
        for _ in range(68):
            cpg.step(
                30.0, cross_clamped=True, core_temp_c=eng.state.temp_c,
                patient_k_meq_l=eng.state.potassium, patient_mg_mmol_l=eng.state.magnesium,
                coronary_flow_reserve=eng.patient.coronary_flow_reserve,
            )
            eng.hemo.coronary.step(
                30.0, hr=0.0, sbp=eng.state.map, dbp=eng.state.map, lap=eng.state.lap,
                hb=eng.hemo.hb_conc, saturation=eng.state.sao2,
                aortic_cross_clamp=True, cardioplegia_arrest=cpg.arrest_maintained,
                cardioplegia_protection=cpg.protection, cardioplegia_infusing=False,
                temp_c=cpg.myocardial_temp_c, po2=eng.state.pao2,
            )
        advance_time(eng, 60.0, dt=5.0, monitors=False)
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
    for eng in (cad_ant, cad_ret):
        cpg = eng.extracorporeal.cardioplegia
        for _ in range(58):
            cpg.step(
                30.0, cross_clamped=True, core_temp_c=eng.state.temp_c,
                patient_k_meq_l=eng.state.potassium, patient_mg_mmol_l=eng.state.magnesium,
                coronary_flow_reserve=eng.patient.coronary_flow_reserve,
            )
            eng.hemo.coronary.step(
                30.0, hr=0.0, sbp=eng.state.map, dbp=eng.state.map, lap=eng.state.lap,
                hb=eng.hemo.hb_conc, saturation=eng.state.sao2,
                aortic_cross_clamp=True, cardioplegia_arrest=cpg.arrest_maintained,
                cardioplegia_protection=cpg.protection, cardioplegia_infusing=False,
                temp_c=cpg.myocardial_temp_c, po2=eng.state.pao2,
            )
        advance_time(eng, 60.0, dt=5.0, monitors=False)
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
    cpg_b = buck.extracorporeal.cardioplegia
    for _ in range(38):
        cpg_b.step(
            30.0, cross_clamped=True, core_temp_c=buck.state.temp_c,
            patient_k_meq_l=buck.state.potassium, patient_mg_mmol_l=buck.state.magnesium,
            coronary_flow_reserve=buck.patient.coronary_flow_reserve,
        )
    advance_time(buck, 60.0, dt=5.0, monitors=False)
    assert buck.extracorporeal.state.cardioplegia_arrest
    buck.give_cardioplegia("buckberg", route="antegrade", phase="maintenance")
    advance_time(buck, 160.0, dt=2.0, monitors=False)
    for _ in range(34):
        cpg_b.step(
            30.0, cross_clamped=True, core_temp_c=buck.state.temp_c,
            patient_k_meq_l=buck.state.potassium, patient_mg_mmol_l=buck.state.magnesium,
            coronary_flow_reserve=buck.patient.coronary_flow_reserve,
        )
    advance_time(buck, 60.0, dt=5.0, monitors=False)
    assert buck.extracorporeal.state.cardioplegia_arrest

    # Stopping CPB clears stale ReservoirLow / CSPressure alarms.
    cpb.extracorporeal.state.reservoir_low_alarm = True
    cpb.extracorporeal.state.coronary_sinus_high_alarm = True
    cpb.stop_extracorporeal(reinfuse=False)
    advance_time(cpb, 2.0, dt=1.0)
    assert "ReservoirLow" not in cpb.state.alarms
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


@pytest.mark.invariant
def test_cpb_prime_hemodilution_syncs_act_while_paused(engine_factory, advance_time):
    """CPB prime hemodilution immediately updates state.act_s before stepping."""
    cpb = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=91),
        start=True, age=60, weight=75, height=175, sex="male",
    )
    cpb.give_drug_bolus("heparin", 25000.0)
    advance_time(cpb, 10.0, dt=1.0, monitors=False)
    cpb.stop()
    act_pre = cpb.state.act_s
    cpb.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, water_target_c=28.0, blood_gas_strategy="ph_stat")
    assert cpb.state.act_s < act_pre


@pytest.mark.invariant
def test_cpb_cardioplegia_ph_stat_abg_and_zero_flow_unclamp_washout(engine_factory, advance_time):
    """Protected cardioplegia limits ischemia, reports pH-stat temperature-corrected ABG,
    preserves protection on zero-flow unclamp, and washes out to sinus when pump flow resumes."""
    cpb = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=91),
        start=True, age=60, weight=75, height=175, sex="male",
    )
    cpb.give_drug_bolus("heparin", 25000.0)
    cpb.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, water_target_c=28.0, blood_gas_strategy="ph_stat")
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

    # Unclamp with pump flow stopped (0.0 L/min, e.g. DHCA) preserves cardioplegia protection
    # and does not generate spontaneous reperfusion rhythm until arterial flow resumes.
    cpb.set_ecmo_flow(0.0)
    assert cpb.extracorporeal.state.blood_flow_l_min == 0.0
    cpb.set_cpb_cross_clamp(False)
    assert cpb.extracorporeal.cardioplegia.protection > 0.5
    assert cpb.extracorporeal.state.cardioplegia_arrest
    assert cpb.hemo.rhythm_type == RhythmType.VFIB

    # Resuming arterial flow washes out unclamped cardioplegia protection smoothly (and
    # stopping flow after washout cannot trigger phantom re-arrest); re-clamping +
    # del Nido + unclamping with pump flow extinguishes VF to organized sinus.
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
    advance_time(cpb, 30.0, dt=1.0, monitors=False)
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
    # Cardioplegic CPB left the heart asystolic (pulmonary_flow == 0, 100% VV recirculation),
    # so VV prime defers cleanly until native circulation resumes, then mixes without double-priming.
    assert eng.hemo.extracorporeal_volume_ml == pytest.approx(0.0, abs=1e-6)
    assert eng.hemo.patient_blood_volume == pytest.approx(pat_before_vv + res_before_vv, abs=1.0)
    assert eng.hemo._aortic_cross_clamp is False
    assert eng.hemo._cardioplegia_arrest is False
    assert eng.hemo._cpb_open_drainage is False
    assert eng.hemo._ecmo_arterial_flow_l_min == 0.0
    assert eng.extracorporeal.state.bypass_alarm_mode is False
    eng.set_rhythm("SINUS")
    advance_time(eng, 15.0, dt=0.5, monitors=False)
    assert eng.hemo.extracorporeal_volume_ml == pytest.approx(600.0, abs=1.0)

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


@pytest.mark.invariant
def test_extracorporeal_mode_guards_and_vv_arrest_alarms(engine_factory, advance_time):
    """Inactive and mode-specific extracorporeal setters reject invalid calls without orphan
    ActionLog entries, and VV ECMO never silences VFIB alarms."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=5, arterial_line_enabled=True),
        start=True,
    )
    n0 = len(eng.actions.records)
    for fn, args in (
        (eng.set_cpb_cross_clamp, (False,)),
        (eng.set_cpb_cardioplegia, (False,)),
        (eng.stop_cardioplegia, ()),
        (eng.set_bypass_alarm_mode, (False,)),
    ):
        with pytest.raises(ValueError):
            fn(*args)
    assert len(eng.actions.records) == n0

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


@pytest.mark.invariant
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


@pytest.mark.invariant
def test_extracorporeal_prime_hematocrit_validation_and_blood_prime_default(engine_factory):
    """Prime label/hematocrit mismatches raise ValueError and blood prime defaults to Hct 0.55."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=5, arterial_line_enabled=True),
        start=True,
    )
    with pytest.raises(ValueError, match="hematocrit"):
        eng.start_va_ecmo(prime_label="blood", prime_hematocrit=0.0)
    with pytest.raises(ValueError, match="hematocrit"):
        eng.start_va_ecmo(prime_label="crystalloid", prime_hematocrit=0.35)

    hb0 = eng.hemo.hb_conc
    eng.start_va_ecmo(
        blood_flow_l_min=4.0, sweep_gas_l_min=4.0, prime_volume_ml=600.0,
        prime_label="blood", bypass_alarm_mode=True,
    )
    assert eng.hemo.hb_conc >= hb0 - 0.3


def test_ecpr_preserves_perfusion_and_zero_pump_flow_re_enables_arrest_alarms(
    engine_factory, advance_time
):
    """eCPR maintains VA ECMO perfusion during VF compressions, and zero pump flow re-enables arrest alarms."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=5, arterial_line_enabled=True),
        start=True,
    )
    eng.start_va_ecmo(
        blood_flow_l_min=4.0, sweep_gas_l_min=4.0, prime_volume_ml=600.0,
        prime_label="blood", bypass_alarm_mode=True,
    )

    eng.set_rhythm(RhythmType.VFIB)
    eng.set_chest_compressions(True)
    advance_time(eng, 10.0, dt=0.5)
    assert eng.state.map >= 45.0
    assert eng.state.art_map >= 45.0
    assert not eng.state.cardiac_arrest

    eng.set_ecmo_flow(0.0)
    advance_time(eng, 10.0, dt=0.5)
    assert "Asystole" in eng.state.alarms or "VFIB" in eng.state.alarms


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
    pre_bypass = _cpb_engine(engine_factory, dt=1.0, sevo=True)
    pre_bypass.set_vaporizer(0.0)
    pre_bypass.set_vent_power(False)
    cpb_ppl = copy.deepcopy(pre_bypass)
    cpb_ppl.give_drug_bolus("heparin", 21000.0)
    cpb_ppl.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, prime_volume_ml=0.0, sweep_sevo_percent=2.0)
    advance_time(cpb_ppl, 450.0, dt=5.0, monitors=False)

    ecmo_pmp = pre_bypass
    ecmo_pmp.start_va_ecmo(
        blood_flow_l_min=4.5, sweep_gas_l_min=4.0, prime_volume_ml=0.0,
        cannulation="central", sweep_sevo_percent=2.0,
    )
    fb_pmp = check_ecmo_volatile(ecmo_pmp, 2.0)
    assert fb_pmp is not None and fb_pmp.code == "pmp_volatile_delivery" and not fb_pmp.blocked
    advance_time(ecmo_pmp, 450.0, dt=5.0, monitors=False)

    assert cpb_ppl.pk_sevo.state.p_art > 0.012
    assert cpb_ppl.state.mac_sevo > 0.65
    assert cpb_ppl.state.bis < 60.0
    assert cpb_ppl.extracorporeal.state.exhaust_sevo_percent > 0.5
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
    advance_time(vv, 900.0, dt=5.0, monitors=False)
    assert vv.state.mac_sevo > 0.50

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
    advance_time(va_ws, 600.0, dt=5.0, monitors=False)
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
def test_cardioplegia_stall_hold_reclamp_and_zero_blood_supply_guards():
    """Stalled cardioplegia decays protection, zero blood supply skips dose counting,
    clearing manual hold clears pending reperfusion, and reclamping with residual
    protection in (0.20, 0.25) avoids false immediate breakthrough."""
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

    cpg_hold = CardioplegiaController()
    cpg_hold.set_manual_hold(True)
    cpg_hold.reperfusion_pending = True
    cpg_hold.set_manual_hold(False)
    assert not cpg_hold.arrest_maintained
    assert not cpg_hold.reperfusion_pending

    cpg_rc = CardioplegiaController()
    cpg_rc.start_dose("del_nido", route="antegrade", phase="induction", volume_ml=1000.0, flow_ml_min=300.0)
    cpg_rc.step(200.0, cross_clamped=True, core_temp_c=32.0)
    cpg_rc.protection = 0.22
    cpg_rc.step(1.0, cross_clamped=False, core_temp_c=36.0)
    cpg_rc.step(1.0, cross_clamped=True, core_temp_c=36.0)
    assert cpg_rc.breakthrough is False


@pytest.mark.invariant
def test_extracorporeal_sweep_dalton_cap_lv_vent_and_arrested_va_abg_fio2(engine_factory, advance_time):
    """CPB honors LV vent setting and sweep Dalton cap, and arrested peripheral VA ECMO ABG reports sweep FiO2."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=19), start=True)
    eng.give_drug_bolus("heparin", 25000.0)
    eng.set_vent_power(False)
    eng.start_cpb(
        blood_flow_l_min=4.5, sweep_gas_l_min=4.0, sweep_fio2=1.0, sweep_fco2=0.05,
        lv_vent_l_min=2.5, prime_volume_ml=0.0,
    )
    assert eng.extracorporeal.state.lv_vent_l_min == pytest.approx(2.5)
    abg_cpb = eng.draw_blood_gas("arterial")
    assert abg_cpb.fio2 <= 0.95 + 1e-6

    eng.stop_extracorporeal(reinfuse=False)
    eng.set_fgf(0.5, 4.5, 0.0)
    eng.start_va_ecmo(
        blood_flow_l_min=4.5, sweep_gas_l_min=4.0, sweep_fio2=0.85, cannulation="peripheral_fem", prime_volume_ml=0.0,
    )
    eng.set_rhythm("ASYSTOLE")
    advance_time(eng, 10.0, dt=0.5, monitors=False)
    assert eng.draw_blood_gas("arterial").fio2 == pytest.approx(0.85, abs=0.01)


@pytest.mark.invariant
def test_paused_cpb_empty_reservoir_and_retrograde_cs_pressure_sync(engine_factory, advance_time):
    """Paused CPB start with empty reservoir gates flow to zero and previews retrograde CS pressure,
    and paused flow, clamp, and reservoir-fluid changes immediately refresh retrograde CS pressure."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=19), start=False)
    eng.give_drug_bolus("heparin", 25000.0)
    eng.start_cpb(
        blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0, initial_reservoir_ml=0.0,
    )
    assert eng.extracorporeal.state.blood_flow_l_min == 0.0
    eng.give_cardioplegia("buckberg", route="retrograde", phase="induction", flow_ml_min=300.0)
    assert eng.extracorporeal.cardioplegia.last_cs_pressure_mmhg > 0.0

    cpb = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=73), start=True)
    cpb.start_cpb(blood_flow_l_min=4.5, prime_volume_ml=1200.0, initial_reservoir_ml=400.0, venous_clamp_open=1.0)
    cpb.set_cpb_cross_clamp(True)
    cpb.give_cardioplegia("buckberg", route="retrograde", phase="induction", flow_ml_min=250.0)
    advance_time(cpb, 5.0, dt=0.5, monitors=False)
    assert cpb.extracorporeal.state.coronary_sinus_pressure_mmhg > 15.0
    cpb.stop()
    cpb.extracorporeal.state.reservoir_volume_ml = 0.0
    cpb.set_cpb_venous_clamp(0.0)
    cpb.set_ecmo_flow(0.0)
    assert cpb.extracorporeal.state.coronary_sinus_pressure_mmhg == 0.0
    assert not cpb.extracorporeal.state.cardioplegia_active_infusion
    cpb.set_cpb_venous_clamp(1.0)
    cpb.add_cpb_reservoir_fluid(500.0, kind="saline")
    assert cpb.extracorporeal.state.coronary_sinus_pressure_mmhg > 15.0


@pytest.mark.invariant
def test_extracorporeal_atomic_validation_guards(engine_factory):
    """Invalid CPB mode-switch arguments preserve active VA ECMO atomically, and
    ExtracorporealSystem rejects non-bool boolean flag arguments."""
    from anasim.extracorporeal.system import ExtracorporealSystem

    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=19), start=True)
    eng.start_va_ecmo(
        blood_flow_l_min=4.5, sweep_gas_l_min=4.0, sweep_fio2=0.85, cannulation="peripheral_fem", prime_volume_ml=0.0,
    )
    bv_before = eng.hemo.blood_volume
    with pytest.raises(ValueError):
        eng.start_cpb(blood_flow_l_min=99.0)
    assert eng.extracorporeal.is_va
    assert eng.hemo.blood_volume == pytest.approx(bv_before, abs=1e-6)

    ec = ExtracorporealSystem()
    with pytest.raises(ValueError):
        ec.start_cpb(blood_flow_l_min=4.0, heater_cooler_on="false")  # type: ignore[arg-type]
    ec.start_cpb(blood_flow_l_min=4.0)
    for fn in (ec.set_heater_cooler, ec.set_aortic_cross_clamp, ec.set_cardioplegia_arrest, ec.set_bypass_alarm_mode):
        with pytest.raises(ValueError):
            fn("false")  # type: ignore[arg-type]


@pytest.mark.invariant
def test_extracorporeal_zero_flow_and_gating_invariants(engine_factory, advance_time):
    """sevoflurane_enabled=False gates CPB volatile transfer, Q=0 VA-ECMO keeps post_oxy == pre_oxy,
    and VV-ECMO prime mixing never writes flow into arterial pump_flow."""
    base = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=2, sevoflurane_enabled=False),
        start=True,
    )
    no_sevo = copy.deepcopy(base)
    no_sevo.give_drug_bolus("heparin", 25000.0)
    no_sevo.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, prime_volume_ml=0.0, sweep_sevo_percent=4.0)
    advance_time(no_sevo, 60.0, dt=0.5, monitors=False)
    assert no_sevo.pk_sevo.state.p_art == 0.0

    zf = copy.deepcopy(base)
    zf.start_va_ecmo(blood_flow_l_min=0.0, sweep_gas_l_min=2.0, sweep_fio2=1.0, prime_volume_ml=0.0)
    assert abs(zf.extracorporeal.state.post_oxy_po2 - zf.extracorporeal.state.pre_oxy_po2) < 1.0

    vv_pm = base
    vv_pm.start_vv_ecmo(blood_flow_l_min=0.0, sweep_gas_l_min=2.0)
    vv_pm.set_rhythm("VFIB")
    vv_pm.set_ecmo_flow(4.0)
    vv_pm.step(0.5)
    assert vv_pm.hemo._ecmo_arterial_flow_l_min == 0.0
    assert vv_pm.hemo.state.pump_flow == 0.0


@pytest.mark.invariant
def test_paused_ecmo_sweep_restore_syncs_coronary_supply_demand_immediately(engine_factory, advance_time):
    """First paused set_ecmo_sweep call after sweep=0 updates coronary_supply_demand_ratio immediately."""
    va_sw = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=7), start=True)
    va_sw.set_ards_shunt(0.85)
    advance_time(va_sw, 20.0, dt=0.5, monitors=False)
    va_sw.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, sweep_fio2=1.0, cannulation="peripheral_fem", prime_volume_ml=0.0)
    va_sw.set_rhythm("VFIB")
    advance_time(va_sw, 5.0, dt=0.5, monitors=False)
    va_sw.stop()
    va_sw.set_ecmo_sweep(0.0)
    assert va_sw.extracorporeal.state.post_oxy_so2 < 80.0
    va_sw.set_ecmo_sweep(4.0)
    assert va_sw.extracorporeal.state.post_oxy_so2 > 98.0
    sdr_first = va_sw.state.coronary_supply_demand_ratio
    va_sw.set_ecmo_sweep(4.0)
    assert sdr_first == pytest.approx(va_sw.state.coronary_supply_demand_ratio, rel=1e-6)


@pytest.mark.invariant
def test_vv_ecmo_high_flow_recirculation_and_alkalemia_cpr_convergence(engine_factory, advance_time):
    """High-flow VV recirculation lowers effective flow and gas exchange stays finite in alkalemia/low-CPR."""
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
    advance_time(vv_alk, 360.0, dt=5.0, monitors=False)
    vv_alk.start_vv_ecmo(blood_flow_l_min=6.0, sweep_gas_l_min=15.0, prime_volume_ml=0.0)
    vv_alk.set_rhythm("VFIB")
    vv_alk.set_chest_compressions(True)
    vv_alk.set_cpr_quality(rate=60.0, depth_cm=2.0, recoil=0.4)
    advance_time(vv_alk, 5.0, dt=1.0, monitors=False)
    assert math.isfinite(vv_alk.state.ph) and math.isfinite(vv_alk.state.pa_co2)


@pytest.mark.invariant
def test_ecpr_low_flow_continuity_and_co_conservation(engine_factory, advance_time):
    """ECPR is continuous as pump_flow approaches 0+ and obeys CO == pulmonary_flow + pump_flow."""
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
    advance_time(dhca, 240.0, dt=5.0, monitors=False)
    dhca.set_ecmo_flow(0.0)
    dhca.set_cpb_cross_clamp(False)
    advance_time(dhca, 600.0, dt=5.0, monitors=False)
    assert dhca.hemo.coronary.injury < 0.05
    prot_before = dhca.extracorporeal.cardioplegia.protection
    dhca.set_cpb_cross_clamp(True)
    advance_time(dhca, 2.0, dt=1.0, monitors=False)
    assert dhca.extracorporeal.cardioplegia.protection <= prot_before + 0.02

    dhca.set_cpb_cardioplegia(False)
    myo_t0 = dhca.extracorporeal.cardioplegia.myocardial_temp_c
    dhca.state.temp_c = 36.5
    advance_time(dhca, 180.0, dt=5.0, monitors=False)
    assert dhca.extracorporeal.cardioplegia.myocardial_temp_c > myo_t0 + 1.0


@pytest.mark.invariant
def test_ecpr_volatile_watershed_uses_pulmonary_flow(engine_factory, advance_time):
    """ECPR volatile watershed delivers inhaled sevoflurane using pulmonary flow."""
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


@pytest.mark.invariant
def test_full_va_ecmo_overrides_cpr_compressions_on_map(engine_factory, advance_time):
    """Full VA-ECMO arterial perfusion overrides chest compressions on MAP."""
    va_cpr = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=6), start=True)
    va_nocpr = copy.deepcopy(va_cpr)
    for eng, cpr_on in ((va_cpr, True), (va_nocpr, False)):
        eng.set_rhythm("VFIB")
        eng.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
        eng.set_chest_compressions(cpr_on)
        eng.give_drug_bolus("epi", 500.0)
        advance_time(eng, 45.0, dt=0.5, monitors=False)
    assert abs(va_cpr.state.map - va_nocpr.state.map) < 2.0


@pytest.mark.invariant
def test_paused_va_ecmo_flow_change_at_zero_sweep_keeps_post_oxy_po2(engine_factory, advance_time):
    """Paused set_ecmo_flow at sweep=0 does not jump post-oxygenator PO2 upward."""
    sw0 = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=7), start=True)
    sw0.start_va_ecmo(
        blood_flow_l_min=3.5, sweep_gas_l_min=0.0, sweep_fio2=1.0,
        cannulation="peripheral_fem", prime_volume_ml=0.0,
    )
    advance_time(sw0, 5.0, dt=0.5, monitors=False)
    sw0.stop()
    po2_pre = sw0.extracorporeal.state.post_oxy_po2
    sw0.set_ecmo_flow(4.0)
    assert abs(sw0.extracorporeal.state.post_oxy_po2 - po2_pre) < 25.0


@pytest.mark.invariant
def test_cpb_and_va_ecmo_flow_transients_preserve_pao2_dt_invariance(engine_factory, advance_time):
    """Syncing updated CPB/VA-ECMO pump flow into co_now before respiration keeps PaO2 physical and dt-invariant."""
    # CPB empty-reservoir startup across dt = 0.1, 1.0, 2.0 s.
    cpb_base = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    cpb_base.give_drug_bolus("heparin", 25000.0)
    cpb_peaks = []
    for dt in (0.1, 1.0, 2.0):
        eng = copy.deepcopy(cpb_base)
        eng.config.dt = dt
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
    va_base = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=2), start=True)
    va_base.set_rhythm("VFIB")
    va_base.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    va_vals = []
    for dt in (0.1, 1.0, 2.0):
        eng = copy.deepcopy(va_base)
        eng.config.dt = dt
        advance_time(eng, 10.0, dt=dt, monitors=False)
        eng.hemo.add_volume(-2200.0)
        advance_time(eng, 2.0, dt=dt, monitors=False)
        va_vals.append(eng.state.pao2)
    assert min(va_vals) > 350.0 and max(va_vals) < 700.0
    assert max(va_vals) - min(va_vals) < 30.0


@pytest.mark.invariant
def test_va_ecmo_low_flow_map_and_art_map_rise_monotonically(engine_factory, advance_time):
    """VA-ECMO low-flow MAP and arterial-line MAP rise monotonically across 0 to 0.5 L/min."""
    base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=3), start=True)
    base.set_rhythm("VFIB")
    maps, art_maps = [], []
    for q in (0.0, 0.05, 0.10, 0.15, 0.25, 0.50):
        e = copy.deepcopy(base)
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


@pytest.mark.invariant
def test_cpb_zero_flow_prime_and_ecpr_nonpulsatile_map_continuity(engine_factory, advance_time):
    """Q=0 vs 1e-6 CPB prime and ECPR nonpulsatile_map are continuous across zero pump flow."""
    cpb_base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=4), start=True)
    cpb_base.set_rhythm("ASYSTOLE")
    advance_time(cpb_base, 2.0, dt=0.5, monitors=False)
    cpb_base.give_drug_bolus("heparin", 25000.0)
    res_q = []
    for q in (0.0, 1e-6):
        e = copy.deepcopy(cpb_base)
        e.start_cpb(blood_flow_l_min=q, sweep_gas_l_min=2.0, prime_volume_ml=1400.0)
        e.step(0.5)
        res_q.append((e.state.pao2, e.state.pa_co2, e.state.hb_g_dl, e.state.fibrinogen_g_l, e.state.map))
    assert abs(res_q[0][0] - res_q[1][0]) < 2.0
    assert abs(res_q[0][1] - res_q[1][1]) < 0.5
    assert abs(res_q[0][2] - res_q[1][2]) < 0.2
    assert abs(res_q[0][3] - res_q[1][3]) < 0.1
    assert abs(res_q[0][4] - res_q[1][4]) < 0.05

    ec_base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=8), start=True)
    ec_base.set_rhythm("VFIB")
    ec_base.set_chest_compressions(True)
    np_pair = []
    for q in (0.0, 1e-6):
        ec = copy.deepcopy(ec_base)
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
    assert abs(sevos[0] - sevos[1]) < 0.001


@pytest.mark.invariant
def test_cpb_clamped_blood_conservation_and_reservoir_fluid_deferral(engine_factory, advance_time):
    """Parked CPB at zero flow with clamped venous line conserves blood O2/CO2 mass and defers
    reservoir fluid chemistry/dilution until bypass flow resumes."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=21, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    open_cpb = copy.deepcopy(eng)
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

    # Open-drainage zero-flow CPB: adding reservoir fluid must not inflate circulating blood volume.
    open_cpb.start_cpb(
        blood_flow_l_min=0.0, sweep_gas_l_min=0.0, prime_volume_ml=1400.0,
        initial_reservoir_ml=800.0, venous_clamp_open=1.0, heater_cooler_on=False,
    )
    advance_time(open_cpb, 5.0, dt=0.5, monitors=False)
    cbv_before = open_cpb.hemo._circulating_blood_volume
    open_cpb.add_cpb_reservoir_fluid(1000.0, kind="saline")
    advance_time(open_cpb, 5.0, dt=0.5, monitors=False)
    assert open_cpb.hemo._circulating_blood_volume <= cbv_before + 10.0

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
    # higher sweep gas lowers outlet PCO2 substantially, and zero-gradient sweep removes ~0 CO2.
    assert out.co2_removal_l_min > 0.0
    assert out.co2_out_mmol_l < co2_in
    assert out.co2_removal_l_min == pytest.approx((co2_in - out.co2_out_mmol_l) * 4.0 * CO2_L_PER_MMOL, rel=0.02)
    assert out_hi.co2_removal_l_min > out.co2_removal_l_min * 3.0
    assert out_hi.pco2_out_37 < out.pco2_out_37 - 5.0

    out_eq = oxy.solve_pass(
        blood_flow_l_min=4.0,
        sweep_gas_l_min=4.0,
        sweep_fio2=0.5,
        co2_in_mmol_l=co2_in,
        o2_in_l_l=o2_in,
        base_in_meq_l=eq_in.buffer_base,
        hb_g_dl=12.0,
        temp_c=37.0,
        chemistry=chem,
        sweep_fco2=50.0 / 713.0,
    )
    assert abs(out_eq.co2_removal_l_min) < 0.02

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
@pytest.mark.invariant
def test_va_ecmo_severe_hypovolemia_caps_venous_return(engine_factory, advance_time):
    """Severe hypovolemia caps VA-ECMO delivered blood flow to Guyton venous return (Dickstein 2018)."""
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
    hem_vr = max(0.0, va_hypo.hemo.state.mcfp) / max(1e-6, va_hypo.hemo.venous_return_resistance)
    assert va_hypo.extracorporeal.state.blood_flow_l_min < va.extracorporeal.state.blood_flow_l_min - 1.0
    assert va_hypo.extracorporeal.state.blood_flow_l_min < 3.0
    assert va_hypo.extracorporeal.state.blood_flow_l_min <= hem_vr + 0.35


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


def test_cpb_cold_myocardial_defibrillation_resistance(engine_factory, advance_time):
    """Deep myocardial hypothermia (<26 C) resists defibrillation even when core temperature is normothermic,
    whereas rewarming the myocardium restores defibrillation efficacy."""
    class _MidRng:
        def random(self) -> float:
            return 0.50

    cpb = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=24), start=True)
    cpb.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, water_target_c=34.0, prime_volume_ml=0.0)
    cpb.give_cardioplegia("del_nido", route="antegrade", phase="induction")
    advance_time(cpb, 260.0, dt=1.0, monitors=False)
    assert cpb.state.cpb_myocardial_temp_c < 22.0

    # Cold myocardium with normothermic core resists a fully charged shock.
    cold = copy.deepcopy(cpb)
    cold._shock_rng = _MidRng()
    cold.state.temp_c = 36.5
    cold.thermal.peripheral_temp_c = 36.5
    cold.set_cpb_cross_clamp(False)
    cold.set_cpb_cardioplegia(False)
    cold.set_rhythm("VFIB")
    cold.charge_defibrillator()
    advance_time(cold, 5.5, dt=0.5, monitors=False)
    cold_res = cold.defibrillate(synchronized=False)
    assert cold_res == ShockResult.DELIVERED
    assert cold.hemo.rhythm_type == RhythmType.VFIB

    # Rewarming the myocardium to 36.5 C allows the same shock draw to terminate VF.
    warm = copy.deepcopy(cpb)
    warm._shock_rng = _MidRng()
    warm.set_ecmo_heater_cooler(True, 37.0)
    warm.state.temp_c = 36.5
    warm.thermal.peripheral_temp_c = 36.5
    warm.extracorporeal.cardioplegia.myocardial_temp_c = 36.5
    warm.extracorporeal.state.myocardial_temp_c = 36.5
    warm.set_cpb_cross_clamp(False)
    warm.set_cpb_cardioplegia(False)
    warm.set_rhythm("VFIB")
    warm.charge_defibrillator()
    advance_time(warm, 5.5, dt=0.5, monitors=False)
    warm_res = warm.defibrillate(synchronized=False)
    assert warm_res == ShockResult.DELIVERED
    assert warm.hemo.rhythm_type != RhythmType.VFIB


@pytest.mark.invariant
def test_cpb_warm_unclamping_restores_pre_clamp_afib(engine_factory, advance_time):
    """Warm unclamping after cardioplegia restores pre-clamp AFib instead of overwriting to SINUS."""
    cpb = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=24), start=True)
    cpb.set_rhythm("AFIB")
    advance_time(cpb, 5.0, dt=1.0, monitors=False)
    assert cpb.hemo.rhythm_type == RhythmType.AFIB
    cpb.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, water_target_c=34.0, prime_volume_ml=0.0)
    cpb.give_cardioplegia("del_nido", route="antegrade", phase="induction")
    advance_time(cpb, 260.0, dt=1.0, monitors=False)

    cpb.set_ecmo_heater_cooler(True, 37.0)
    cpb.state.temp_c = 36.5
    cpb.thermal.peripheral_temp_c = 36.5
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
def test_cpb_discard_removes_circuit_drug_mass_and_isolated_stop_skips_unmixed_prime(
    engine_factory, advance_time,
):
    """Stopping CPB without reinfusion discards drug mass in the circuit while preserving plasma concentration,
    and stopping an unmixed isolated CPB prime does not flush prime or bleed patient blood."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=26), start=True)
    eng.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=1400.0, initial_reservoir_ml=800.0)
    eng.give_drug_bolus("heparin", 25000.0)
    advance_time(eng, 60.0, dt=1.0, monitors=False)
    eng_reinf = copy.deepcopy(eng)
    hep_before = eng.pk["heparin"].state.c1
    mass_before = hep_before * eng.pk["heparin"].v1

    eng.stop_extracorporeal(reinfuse=False)
    eng_reinf.stop_extracorporeal(reinfuse=True)
    assert eng.pk["heparin"].state.c1 == pytest.approx(hep_before, rel=0.02)
    mass_discard = eng.pk["heparin"].state.c1 * eng.pk["heparin"].v1
    mass_reinf = eng_reinf.pk["heparin"].state.c1 * eng_reinf.pk["heparin"].v1
    assert mass_discard < mass_reinf * 0.85
    assert mass_discard < mass_before * 0.85
    assert eng.hemo.blood_volume < eng_reinf.hemo.blood_volume - 500.0

    iso = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=27), start=False)
    bv0, hb0 = iso.hemo.blood_volume, iso.hemo.hb_conc
    iso.start_cpb(blood_flow_l_min=0.0, venous_clamp_open=0.0, prime_volume_ml=1500.0, initial_reservoir_ml=800.0)
    iso.stop_extracorporeal(reinfuse=False, reinfuse_reservoir=True)
    assert iso.hemo.blood_volume == pytest.approx(bv0, abs=1e-6)
    assert iso.hemo.hb_conc == pytest.approx(hb0, abs=1e-6)


@pytest.mark.invariant
def test_brief_cardioplegia_delivery_registers_dose_and_protection():
    """Brief 1 s cardioplegia delivery registers dose count and protection, while a micro-dose
    (< 50 mL) during breakthrough cannot clear breakthrough, reset redose timers, or switch protocol."""
    cpg = CardioplegiaController()
    cpg.start_dose("del_nido", route="antegrade", phase="induction", volume_ml=1000.0, flow_ml_min=300.0, temp_c=8.0)
    out = cpg.step(1.0, cross_clamped=True, core_temp_c=32.0, patient_k_meq_l=4.0, patient_mg_mmol_l=0.9)
    assert out.delivered_total_ml >= 4.5
    assert cpg.dose_count == 1
    assert cpg.protection > 0.0

    # Micro-dose (1.25 mL retrograde del Nido over 0.3 s) during Buckberg breakthrough must not reset timers/protocol.
    bt = CardioplegiaController()
    bt.start_dose("buckberg", route="antegrade", phase="induction", volume_ml=1000.0, flow_ml_min=300.0, temp_c=8.0)
    for _ in range(200):
        bt.step(1.0, cross_clamped=True, core_temp_c=32.0)
    for _ in range(3600):
        bt.step(1.0, cross_clamped=True, core_temp_c=35.0)
    assert bt.breakthrough is True
    assert bt.last_protocol_used == "buckberg"
    bt.start_dose("del_nido", route="retrograde", phase="maintenance", volume_ml=500.0, flow_ml_min=250.0, temp_c=8.0)
    bt.step(0.3, cross_clamped=True, core_temp_c=35.0)
    bt.stop_infusion()
    assert bt.breakthrough is True
    assert bt.last_protocol_used == "buckberg"
    assert bt.had_retrograde_this_clamp is False
    assert bt.redose_due_s == 0.0


@pytest.mark.invariant
@pytest.mark.parametrize("mode", ["discard", "reservoir", "full"])
def test_cpb_stop_modes_conserve_volume_hct_and_hemostasis(engine_factory, advance_time, mode):
    """Stopping CPB with full discard, reservoir reinfusion, or full reinfusion removes the
    expected circuit volume while preserving hematocrit, fibrinogen, platelets, and heparin."""
    config = SimulationConfig(mode="steady_state", dt=0.5, rng_seed=28, maintenance_fluid_ml_hr=0.0)
    eng = engine_factory(config=config, start=True)
    eng.give_drug_bolus("heparin", 25000.0)
    eng.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=1400.0, initial_reservoir_ml=800.0)
    advance_time(eng, 15.0, dt=0.5, monitors=False)
    eng.set_ecmo_flow(0.0)
    eng.set_cpb_venous_clamp(0.0)
    eng.step(0.5)

    bv0 = eng.hemo.blood_volume
    hct0 = eng.hemo.get_hematocrit()
    fib0 = eng.coagulation.state.fibrinogen_g_l
    plt0 = eng.coagulation.state.platelets_10e9_l
    hep0 = eng.pk["heparin"].state.c1
    expected_discard = {
        "discard": eng.hemo.extracorporeal_volume_ml,
        "reservoir": min(eng.hemo.extracorporeal_volume_ml, eng.extracorporeal.state.primed_volume_ml),
        "full": 0.0,
    }[mode]

    eng.stop_extracorporeal(reinfuse=mode == "full", reinfuse_reservoir=mode == "reservoir")
    assert eng.hemo.blood_volume == pytest.approx(bv0 - expected_discard, abs=2.0)
    assert eng.hemo.get_hematocrit() == pytest.approx(hct0, abs=1e-4)
    assert eng.coagulation.state.fibrinogen_g_l == pytest.approx(fib0, rel=1e-3)
    assert eng.coagulation.state.platelets_10e9_l == pytest.approx(plt0, rel=1e-3)
    assert eng.pk["heparin"].state.c1 == pytest.approx(hep0, rel=0.02)


@pytest.mark.invariant
def test_va_ecmo_sepsis_inotrope_flow_conservation(engine_factory, advance_time):
    """Closed-circuit VA-ECMO preserves Q_LV <= Q_RV and total CO <= VR_max under sepsis and inotropes."""
    sep = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=11), start=True)
    sep.start_sepsis()
    sep.start_va_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    sep.set_drug_rate("epi", 12.0)
    advance_time(sep, 80.0, dt=0.5, monitors=False)
    hs = sep.hemo.state
    vr_max = max(0.0, hs.mcfp) / max(1e-6, sep.hemo.venous_return_resistance)
    assert hs.intrinsic_co <= hs.rv_co + 0.05 * hs.pump_flow + 0.08
    assert hs.co <= vr_max + 0.25


@pytest.mark.invariant
def test_va_ecmo_lv_vent_baroreflex_sensing(engine_factory, advance_time):
    """Baroreflex sensing responds to VA-ECMO LV-vent inflow capping when MAP falls below baseline."""
    lvv = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=21), start=True)
    lvv.start_va_ecmo(blood_flow_l_min=2.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    lvv.set_ecmo_lv_vent(1.8)
    advance_time(lvv, 90.0, dt=1.0, monitors=False)
    assert lvv.hemo.state.map < 85.0 and lvv.hemo._rmap_fb > 1.0


@pytest.mark.invariant
def test_peripheral_va_ecmo_transitions_preserve_regional_ph_and_vv_rescue(engine_factory, advance_time):
    """Peripheral VA-ECMO hemodilution and VA-to-CPB/VV switches preserve regional Stewart buffers
    without phantom alkalosis and converge cleanly during VV-ECMO conversion."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=13), start=True)
    eng.set_ards_shunt(0.65)
    eng.start_va_ecmo(
        blood_flow_l_min=3.5, sweep_gas_l_min=3.0, sweep_fio2=1.0,
        cannulation="peripheral_fem", prime_volume_ml=0.0,
    )
    advance_time(eng, 30.0, dt=0.5, monitors=False)

    cpb = copy.deepcopy(eng)
    cpb.stop_extracorporeal(reinfuse=False)
    cpb.give_drug_bolus("heparin", 25000.0)
    cpb.start_cpb(blood_flow_l_min=4.0, sweep_gas_l_min=3.0, prime_volume_ml=1300.0, prime_label="saline")
    advance_time(cpb, 5.0, dt=0.5, monitors=False)
    bg_cpb = cpb.draw_blood_gas("right_radial")
    assert bg_cpb.ph < 7.50
    assert abs(bg_cpb.ph - cpb.resp.state.ph_37) < 0.08

    vv = eng
    vv.stop_extracorporeal(reinfuse=False)
    vv.start_vv_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, sweep_fio2=1.0, prime_volume_ml=0.0)
    advance_time(vv, 180.0, dt=1.0, monitors=False)
    assert not vv.resp.has_regional_arterial_pools
    assert vv.state.sao2 > 95.0
    assert abs(vv.draw_blood_gas("right_radial").sao2 - vv.state.sao2) < 1.5


@pytest.mark.invariant
def test_clamped_cpb_reservoir_reinfusion_preserves_patient_solutes(engine_factory, advance_time):
    """Clamped-CPB reservoir-only stop conserves circulating drug/solute concentrations without reinfusing tubing prime."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=14), start=True)
    eng.give_drug_bolus("heparin", 25000.0)
    eng.give_drug_bolus("morphine", 10.0)
    eng.give_lipid_emulsion(100.0)
    eng.trigger_methemoglobinemia("benzocaine", severity=0.5)
    advance_time(eng, 20.0, dt=0.5, monitors=False)
    eng.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=1400.0, initial_reservoir_ml=400.0)
    advance_time(eng, 15.0, dt=0.5, monitors=False)

    eng.set_cpb_venous_clamp(0.0)
    eng.set_ecmo_flow(0.0)
    advance_time(eng, 1.0, dt=0.5, monitors=False)
    hep_before = eng.pk["heparin"].state.c1
    lac_before = eng.lactate.arterial_concentration
    glu_before = eng.glucose.state.arterial_glucose_mg_dl
    eng.add_cpb_reservoir_fluid(500.0, kind="crystalloid")
    eng.stop_extracorporeal(reinfuse=False, reinfuse_reservoir=True)
    assert 0.5 * hep_before <= eng.pk["heparin"].state.c1 < hep_before
    assert abs(eng.lactate.arterial_concentration - lac_before) < 0.25
    assert abs(eng.glucose.state.arterial_glucose_mg_dl - glu_before) < 12.0


@pytest.mark.invariant
def test_blood_cardioplegia_drains_autologous_cpb_reservoir(engine_factory, advance_time):
    """Blood cardioplegia (Buckberg 80% blood) drains autologous blood from the open reservoir when clamped."""
    cpg = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=15), start=True)
    cpg.give_drug_bolus("heparin", 25000.0)
    cpg.start_cpb(blood_flow_l_min=0.1, sweep_gas_l_min=1.0, prime_volume_ml=1200.0, initial_reservoir_ml=120.0)
    cpg.set_cpb_cross_clamp(True)
    cpg.set_cpb_venous_clamp(0.0)
    cpg.give_cardioplegia("buckberg", volume_ml=500.0, flow_ml_min=300.0)
    advance_time(cpg, 60.0, dt=0.5, monitors=False)
    assert cpg.extracorporeal.state.reservoir_volume_ml < 10.0


@pytest.mark.invariant
def test_low_flow_va_ecmo_cerebral_unconsciousness_and_arrest_threshold(engine_factory, advance_time):
    """Low-flow VA-ECMO during VFIB keeps CBF low, preserves unconsciousness under CPR, and stays in cardiac arrest."""
    ecpr = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=16), start=True)
    ecpr.set_rhythm("VFIB")
    ecpr.set_chest_compressions(True)
    advance_time(ecpr, 30.0, dt=0.5, monitors=False)
    ecpr.start_va_ecmo(blood_flow_l_min=0.25, sweep_gas_l_min=2.0, prime_volume_ml=0.0)
    advance_time(ecpr, 30.0, dt=0.5, monitors=False)
    assert ecpr.cerebral.last_cbf_ratio < 0.45
    assert ecpr.state.loc > 0.85

    low_va = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=17), start=True)
    low_va.set_rhythm("VFIB")
    low_va.start_va_ecmo(blood_flow_l_min=0.31, sweep_gas_l_min=2.0, prime_volume_ml=0.0)
    advance_time(low_va, 30.0, dt=0.5, monitors=False)
    assert low_va.state.cardiac_arrest


@pytest.mark.invariant
def test_ecpr_moderate_flow_preserves_myocardial_energy_reserve(engine_factory, advance_time):
    """ECPR at 2.5 L/min maintains coronary supply-demand ratio and preserves myocardial energy reserve."""
    ecpr_mid = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=23), start=True)
    ecpr_mid.set_rhythm("VFIB")
    ecpr_mid.set_chest_compressions(True)
    ecpr_mid.start_va_ecmo(blood_flow_l_min=2.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    advance_time(ecpr_mid, 120.0, dt=0.5, monitors=False)
    assert ecpr_mid.hemo.coronary.supply_demand_ratio > 0.45
    assert ecpr_mid.hemo.coronary.energy_reserve >= 0.95


@pytest.mark.invariant
def test_saline_cpb_prime_preserves_corrected_anion_gap(engine_factory, advance_time):
    """Pure 0.9% NaCl CPB prime produces hyperchloremic dilutional acidosis without a phantom SIG spike."""
    sal = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=18), start=True)
    bg0 = sal.draw_blood_gas()
    alb0 = sal.hemo.fluids.arterial_plasma_albumin_g_l
    ag_corr0 = (bg0.sodium - bg0.chloride - bg0.hco3) + 0.25 * (42.0 - alb0)
    sal.give_drug_bolus("heparin", 25000.0)
    sal.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=1400.0, prime_label="saline")
    advance_time(sal, 5.0, dt=0.5, monitors=False)
    bg1 = sal.draw_blood_gas()
    alb1 = sal.hemo.fluids.arterial_plasma_albumin_g_l
    ag_corr1 = (bg1.sodium - bg1.chloride - bg1.hco3) + 0.25 * (42.0 - alb1)
    assert bg1.chloride > bg0.chloride + 4.0
    assert bg1.hco3 < bg0.hco3 - 2.0
    assert alb1 < alb0 - 5.0
    assert abs(ag_corr1 - ag_corr0) < 2.5


@pytest.mark.invariant
def test_repeated_cpb_cross_clamp_toggling_does_not_cardiovert_vfib(engine_factory, advance_time):
    """Repeated CPB cross-clamp toggling without defibrillation does not cardiovert VFIB to SINUS."""
    cc = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=19), start=True)
    cc.give_drug_bolus("heparin", 25000.0)
    cc.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=1200.0)
    cc.set_cpb_cross_clamp(True)
    cc.give_cardioplegia("buckberg")
    advance_time(cc, 40.0, dt=0.5, monitors=False)
    cc.set_cpb_cross_clamp(False)
    cc.set_rhythm("VFIB")
    for _ in range(5):
        cc.set_cpb_cross_clamp(True)
        cc.set_cpb_cross_clamp(False)
    assert cc.hemo.rhythm_type == RhythmType.VFIB


@pytest.mark.invariant
def test_clamped_cpb_stop_methemoglobinemia_clears_state(engine_factory, advance_time):
    """Stopping methemoglobinemia while CPB is clamped off clears MetHb cleanly across restart."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=24), start=True)
    eng.give_drug_bolus("heparin", 25000.0)
    eng.trigger_methemoglobinemia("benzocaine", severity=0.45)
    advance_time(eng, 180.0, dt=1.0, monitors=False)
    eng.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=1200.0, initial_reservoir_ml=400.0)
    advance_time(eng, 15.0, dt=0.5, monitors=False)
    eng.set_cpb_venous_clamp(0.0)
    eng.set_ecmo_flow(0.0)
    advance_time(eng, 1.0, dt=0.5, monitors=False)
    assert eng.methemoglobin.methb_fraction > 0.05

    eng.stop_methemoglobinemia()
    assert eng.methemoglobin.methb_fraction == 0.0
    eng.set_cpb_venous_clamp(1.0)
    eng.set_ecmo_flow(4.5)
    advance_time(eng, 10.0, dt=0.5, monitors=False)
    assert eng.methemoglobin.methb_fraction < 0.01


@pytest.mark.clinical
def test_nissinen_2009_al_sarraf_2011_hypothermic_cardioplegia_protection(engine_factory, advance_time):
    """Nissinen 2009 (n=3,280) and Al-Sarraf 2011 (n=3,799) (hypothermic cardioplegic cross-clamp
    outcomes): 60 min of hypothermic cardioplegic arrest preserves myocardial viability and weaning,
    whereas 60 min of warm unprotected cross-clamp produces severe ischemic necrosis."""
    base = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=4, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    base.give_drug_bolus("heparin", 25000.0)
    protected = copy.deepcopy(base)
    unprotected = base

    protected.start_cpb(
        blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=1200.0,
        heater_cooler_on=True, water_target_c=28.0,
    )
    protected.set_vent_power(False)
    protected.state.temp_c = 28.0
    protected.thermal.peripheral_temp_c = 28.0
    protected.set_cpb_cardioplegia(True)

    unprotected.start_cpb(
        blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=1200.0,
        heater_cooler_on=True, water_target_c=37.0,
    )
    unprotected.set_vent_power(False)
    unprotected.set_cpb_cross_clamp(True)

    # Verify full-engine cross-clamp wiring over 60 s, then advance direct cardioplegia + coronary hold to 60 min.
    advance_time(protected, 60.0, dt=10.0, monitors=False)
    advance_time(unprotected, 60.0, dt=10.0, monitors=False)
    for eng, cpg_arrest in ((protected, True), (unprotected, False)):
        cpg = eng.extracorporeal.cardioplegia
        for _ in range(118):
            if not cpg_arrest and eng.hemo.coronary.injury > 0.90:
                break
            cpg.step(
                30.0, cross_clamped=True, core_temp_c=eng.state.temp_c,
                patient_k_meq_l=eng.state.potassium, patient_mg_mmol_l=eng.state.magnesium,
                coronary_flow_reserve=eng.patient.coronary_flow_reserve,
            )
            eng.hemo.coronary.step(
                30.0, hr=0.0 if cpg_arrest else eng.state.hr,
                sbp=eng.state.map, dbp=eng.state.map, lap=eng.state.lap,
                hb=eng.hemo.hb_conc, saturation=eng.state.sao2,
                aortic_cross_clamp=True, cardioplegia_arrest=cpg.arrest_maintained,
                cardioplegia_protection=cpg.protection, cardioplegia_infusing=False,
                temp_c=cpg.myocardial_temp_c if cpg_arrest else eng.state.temp_c, po2=eng.state.pao2,
            )

    assert protected.hemo.coronary.injury < 0.05
    assert unprotected.hemo.coronary.injury > 0.50
    protected.set_vent_power(True)
    protected.set_cpb_cardioplegia(False)
    protected.set_cpb_cross_clamp(False)
    protected.set_rhythm(RhythmType.SINUS)
    protected.state.temp_c = 36.5
    protected.thermal.peripheral_temp_c = 36.0
    protected.stop_extracorporeal(reinfuse=True)
    advance_time(protected, 30.0, dt=1.0, monitors=False)
    assert protected.state.co > 2.5 and not protected.state.cardiac_arrest


@pytest.mark.invariant
def test_cpb_cardioplegia_light_to_full_monitor_transition_is_nonpulsatile(engine_factory, advance_time):
    """Light-to-full monitor transition after CPB cardioplegia arrest shows non-pulsatile art_sbp=nan."""
    cpb = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=43), start=True)
    cpb.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0)
    cpb.set_cpb_cross_clamp(True)
    cpb.give_cardioplegia("buckberg")
    advance_time(cpb, 30.0, dt=0.5, monitors=False)
    cpb.step(0.05)
    assert math.isnan(cpb.state.art_sbp)
    assert math.isnan(cpb.state.art_dbp)
    assert math.isfinite(cpb.state.art_map) and cpb.state.art_map > 30.0


@pytest.mark.invariant
def test_va_ecmo_pump_onset_and_nonpulsatile_coronary_hr_continuity():
    """VA-ECMO pump onset (Q = 0 vs 1e-6 L/min) preserves MAP/LAP/pulmonary-congestion continuity,
    and non-pulsatile CPB coronary supply/demand stays continuous across HR = 0 -> 0.1 bpm."""
    from anasim.patient.patient import Patient
    from anasim.physiology.coronary import CoronaryModel
    from anasim.physiology.hemodynamics import HemodynamicModel

    pt = Patient(age=65.0, weight=75.0, height=172.0, sex="male", heart_failure="hfref")
    h0 = HemodynamicModel(pt)
    for _ in range(30):
        h0.step(1.0, 2.0, 0.0, 0.0, -2.0, 40.0, 95.0)
    he = copy.deepcopy(h0)
    s0 = h0.step(1.0, 2.0, 0.0, 0.0, -2.0, 40.0, 95.0, ecmo_arterial_flow_l_min=0.0)
    se = he.step(1.0, 2.0, 0.0, 0.0, -2.0, 40.0, 95.0, ecmo_arterial_flow_l_min=1e-6)
    assert se.pump_flow == pytest.approx(1e-6)
    assert abs(se.map - s0.map) < 0.05
    assert abs(se.lap - s0.lap) < 0.05
    assert abs(he._pulmonary_congestion_ml - h0._pulmonary_congestion_ml) < 0.05

    c0 = CoronaryModel(3.5, 70.0, 90.0, 8.0)
    c1 = CoronaryModel(3.5, 70.0, 90.0, 8.0)
    c0.step(1.0, 0.0, 60.0, 60.0, 10.0, 12.0, 98.0, venous_pressure=6.0, nonpulsatile_perfusion=True)
    c1.step(1.0, 0.1, 60.0, 60.0, 10.0, 12.0, 98.0, venous_pressure=6.0, nonpulsatile_perfusion=True)
    assert c0.supply_demand_ratio > 0.5 and c1.supply_demand_ratio > 0.5
    assert abs(c1.supply_demand_ratio - c0.supply_demand_ratio) < 0.05


@pytest.mark.invariant
def test_oxygenator_low_sweep_and_full_recirculation_equilibrium():
    """Low-sweep and anoxic oxygenator solves respect sweep O2 supply on call 1, high-recirculation
    VV-ECMO converges on call 1, and 100% recirculation equilibrates with sweep gas (FiO2 <= 1 - FCO2)."""
    oxy = MembraneOxygenator(area_m2=1.8)
    chem = BloodChemistry(13.5 / 1.6114, 0.405)
    r_lo = oxy.solve_pass(5.0, 0.05, 0.6, 22.0, 0.05, 48.0, 13.5, 37.0, chem, po2_in_guess=15.0)
    r_anox = oxy.solve_pass(5.0, 0.05, 0.0, 22.0, 0.05, 48.0, 13.5, 37.0, chem, po2_in_guess=15.0)
    assert r_lo.o2_transfer_l_min * 1000.0 <= 28.5
    assert r_anox.o2_transfer_l_min <= 1e-6

    oxy_vv = MembraneOxygenator(area_m2=1.8)
    r1, rec1 = oxy_vv.solve_vv_exchange(
        5.5, 0.20, 0.2, 1.0, 24.0, 0.14, 48.0, 13.5, 37.0, chem, cannulation=CannulationType.FEM_JUG,
    )
    r2, _ = oxy_vv.solve_vv_exchange(
        5.5, 0.20, 0.2, 1.0, 24.0, 0.14, 48.0, 13.5, 37.0, chem, cannulation=CannulationType.FEM_JUG,
    )
    assert rec1 >= 0.99
    assert r1.pco2_out_37 == pytest.approx(r2.pco2_out_37, abs=0.05)

    res_full, rec_full = MembraneOxygenator(area_m2=1.8).solve_vv_exchange(
        blood_flow_l_min=4.0,
        native_co_l_min=0.0,
        sweep_gas_l_min=4.0,
        sweep_fio2=1.0,
        venous_co2_mmol_l=24.0,
        venous_o2_l_l=0.14,
        base_meq_l=48.0,
        hb_g_dl=13.5,
        temp_c=37.0,
        chemistry=chem,
        cannulation=CannulationType.FEM_JUG,
        sweep_fco2=0.10,
    )
    assert rec_full == pytest.approx(1.0)
    assert res_full.o2_transfer_l_min == pytest.approx(0.0, abs=1e-9)
    assert res_full.co2_removal_l_min == pytest.approx(0.0, abs=1e-9)
    assert res_full.pre_po2 == pytest.approx(res_full.post_po2, abs=1e-6)
    assert res_full.post_po2 <= (1.0 - 0.10) * 713.0 + 1.0


@pytest.mark.invariant
def test_cpb_unmixed_prime_and_low_flow_mixing_continuity(engine_factory, advance_time):
    """Unmixed CPB prime preserves drained RBCs on stop/switch and low-flow mixing stays smooth across 0.25 L/min."""
    base = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=52),
        start=True,
    )
    rbc0, bv0 = base.hemo.red_cell_volume_ml, base.hemo.blood_volume
    base.start_cpb(blood_flow_l_min=0.0, venous_clamp_open=1.0, prime_volume_ml=1400.0, initial_reservoir_ml=800.0)
    advance_time(base, 10.0, dt=1.0, monitors=False)
    sw = copy.deepcopy(base)
    prbc = copy.deepcopy(base)
    base.stop_extracorporeal(reinfuse=False, reinfuse_reservoir=True)
    assert base.hemo.red_cell_volume_ml == pytest.approx(rbc0, abs=1e-3)
    assert base.hemo.blood_volume == pytest.approx(bv0, abs=1.0)
    sw.start_va_ecmo(blood_flow_l_min=3.0, prime_volume_ml=0.0)
    assert sw.hemo.red_cell_volume_ml == pytest.approx(rbc0, abs=1e-3)
    prbc.add_cpb_reservoir_fluid(300.0, kind="blood", hematocrit=0.55)
    prbc.stop_extracorporeal(reinfuse=False, reinfuse_reservoir=True)
    assert prbc.hemo.red_cell_volume_ml == pytest.approx(rbc0 + 165.0, abs=2.0)

    e24 = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=54), start=True)
    e25 = copy.deepcopy(e24)
    e24.start_cpb(blood_flow_l_min=0.24, prime_volume_ml=1200.0)
    e25.start_cpb(blood_flow_l_min=0.25, prime_volume_ml=1200.0)
    advance_time(e24, 1.0, dt=1.0, monitors=False)
    advance_time(e25, 1.0, dt=1.0, monitors=False)
    assert abs(e25.hemo.blood_volume - e24.hemo.blood_volume) < 30.0
    assert abs(e25.state.hb_g_dl - e24.state.hb_g_dl) < 0.1


@pytest.mark.invariant
def test_dhca_cardioplegia_deferral_and_pending_reperfusion(engine_factory, advance_time):
    """DHCA cardioplegia defers crystalloid K+/hemodilution changes during zero-flow arrest,
    clears pending K+ on circuit discard, and preserves pending reperfusion across zero-flow steps."""
    cpb_base = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=53),
        start=True,
    )
    cpb_base.give_drug_bolus("heparin", 25000.0)
    cpb_base.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=1200.0)

    dh = copy.deepcopy(cpb_base)
    advance_time(dh, 10.0, dt=1.0, monitors=False)
    dh.set_ecmo_flow(0.0)
    dh.set_cpb_cross_clamp(True)
    dh.set_rhythm("ASYSTOLE")
    advance_time(dh, 5.0, dt=1.0, monitors=False)
    k0, hb0, fib0 = dh.state.potassium, dh.state.hb_g_dl, dh.state.fibrinogen_g_l
    dh.give_cardioplegia("del_nido", volume_ml=1000.0, flow_ml_min=300.0)
    advance_time(dh, 210.0, dt=1.0, monitors=False)
    assert dh.state.potassium == pytest.approx(k0, abs=0.05)
    assert dh.state.hb_g_dl == pytest.approx(hb0, abs=0.1)
    assert dh.state.fibrinogen_g_l == pytest.approx(fib0, abs=0.05)
    dh.stop_extracorporeal(reinfuse=False, reinfuse_reservoir=False)
    assert dh.state.potassium == pytest.approx(k0, abs=0.05)
    assert dh._pending_cpg_k_meq == 0.0

    rep = cpb_base
    rep.give_cardioplegia("del_nido", volume_ml=1000.0, flow_ml_min=300.0)
    advance_time(rep, 210.0, dt=1.0, monitors=False)
    uni = copy.deepcopy(rep)

    rep.set_ecmo_flow(0.0)
    rep.set_cpb_cross_clamp(False)
    assert rep._pending_cpb_reperfusion is not None
    rep.extracorporeal.cardioplegia.protection = 0.02
    advance_time(rep, 2.0, dt=1.0, monitors=False)
    assert rep._pending_cpb_reperfusion is not None
    rep.set_ecmo_flow(1.0)
    advance_time(rep, 1.0, dt=1.0, monitors=False)
    assert rep._pending_cpb_reperfusion is None

    # Uniform reperfusion: low flow <= 0.20 L/min does not prematurely roll, and washout crossing
    # 0.25 rolls directly without logging a 1-step PEA arrest.
    uni.set_ecmo_flow(0.15)
    uni.set_cpb_cross_clamp(False)
    advance_time(uni, 5.0, dt=1.0, monitors=False)
    assert uni._pending_cpb_reperfusion is not None
    uni.set_ecmo_flow(4.5)
    uni.extracorporeal.cardioplegia.protection = 0.26
    n_pre = len(uni.actions.records)
    uni.step(1.0)
    assert uni._pending_cpb_reperfusion is None
    new_labels = [r.label for r in uni.actions.records[n_pre:]]
    assert not any("Pulseless electrical activity" in lbl for lbl in new_labels)


@pytest.mark.invariant
def test_cpb_albuterol_hemodilution_and_reinfuse_precedence(engine_factory, advance_time):
    """Albuterol participates in CPB hemodilution, and stop_extracorporeal(reinfuse=True, reinfuse_reservoir=False)
    returns full circuit volume."""
    alb = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=72, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    alb.give_albuterol(8.0)
    advance_time(alb, 60.0, dt=0.5, monitors=False)
    c_pre = alb.pk_albuterol.systemic_ce
    assert c_pre > 0.0
    alb.start_cpb(blood_flow_l_min=4.5, prime_volume_ml=1400.0, initial_reservoir_ml=600.0)
    assert alb.pk_albuterol.systemic_ce < c_pre * 0.88
    alb.set_ecmo_flow(0.0)
    alb.set_cpb_venous_clamp(0.0)
    alb.step(0.5)

    pat_bv_pre = alb.hemo.patient_blood_volume
    ec_total_ml = alb.hemo.extracorporeal_volume_ml
    alb.stop_extracorporeal(reinfuse=True, reinfuse_reservoir=False)
    assert alb.hemo.patient_blood_volume == pytest.approx(pat_bv_pre + ec_total_ml, abs=25.0)


@pytest.mark.invariant
def test_va_ecmo_low_flow_oxygenator_and_abg_continuity(engine_factory):
    """VA-ECMO post_oxy_po2 and VFIB arterial ABG fio2 transition smoothly across ultra-low flow."""
    va = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=74), start=True)
    va.set_rhythm("VFIB")
    va.start_va_ecmo(blood_flow_l_min=1e-6, sweep_gas_l_min=3.0, sweep_fio2=1.0, prime_volume_ml=0.0)
    va.step(0.5)
    po2_lo = va.extracorporeal.state.post_oxy_po2
    fio2_lo = va.draw_blood_gas().fio2
    va.set_ecmo_flow(2e-4)
    va.step(0.5)
    po2_hi = va.extracorporeal.state.post_oxy_po2
    fio2_hi = va.draw_blood_gas().fio2
    assert abs(po2_hi - po2_lo) < 15.0
    assert abs(fio2_hi - fio2_lo) < 0.05


@pytest.mark.invariant
def test_cpb_cardioplegia_low_reservoir_delivery_limits(engine_factory):
    """Zero/low-reservoir cardioplegia delivery limits stay continuous across 0.05 L/min and 1e-6 mL."""
    cpb = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=73), start=True)
    cpb.start_cpb(blood_flow_l_min=4.5, prime_volume_ml=1200.0, initial_reservoir_ml=400.0, venous_clamp_open=1.0)
    cpg_sys = cpb.extracorporeal
    cpg_sys.state.reservoir_volume_ml = 0.0
    cpg_sys.state.venous_drainage_l_min = 0.0
    _, lim_005 = cpg_sys.cardioplegia_delivery_limits(0.8, mean_pump_flow_l_min=0.05, dt_s=1.0)
    _, lim_006 = cpg_sys.cardioplegia_delivery_limits(0.8, mean_pump_flow_l_min=0.06, dt_s=1.0)
    assert lim_005 is not None and lim_006 is not None
    assert lim_006 < 5.0 and abs(lim_006 - lim_005) < 1.0
    res_lims = []
    for res_v in (0.0, 2e-6, 10.0):
        cpg_sys.state.reservoir_volume_ml = res_v
        _, lim = cpg_sys.cardioplegia_delivery_limits(0.8, mean_pump_flow_l_min=0.0, dt_s=1.0)
        res_lims.append(lim)
    assert res_lims[0] == 0.0
    assert res_lims[1] is not None and res_lims[1] < 1e-4
    assert res_lims[2] is not None and 1.0 < res_lims[2] < 10.0


@pytest.mark.invariant
def test_extracorporeal_same_step_pk_gas_and_del_nido_sync(engine_factory):
    """CPB gas-transport blood volume, del Nido lidocaine Ce, and VV/VA deferred-prime PK
    covariates stay coherent within the same simulation step."""
    cpb = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=61),
        start=True,
    )
    cpb.start_cpb(blood_flow_l_min=4.5)
    cpb.step(2.0)
    assert cpb.resp.gas_transport.blood_volume * 1000.0 == pytest.approx(cpb.hemo.blood_volume, abs=0.05)
    cpb.set_cpb_cross_clamp(True)
    cpb.give_cardioplegia("del_nido")
    cpb.step(2.0)
    assert cpb.pk["lidocaine"].state.c1 > 0.0
    assert cpb.state.lidocaine_ce > 0.0 and cpb.pk["lidocaine"].state.ce_cv > 0.0

    for start_fn in ("start_vv_ecmo", "start_va_ecmo"):
        eng = engine_factory(
            config=SimulationConfig(mode="awake", dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=62),
            start=True,
        )
        eng.give_drug_bolus("propofol", 100.0)
        eng.step(1.0)
        if start_fn == "start_va_ecmo":
            eng.set_rhythm("VFIB")
        getattr(eng, start_fn)(blood_flow_l_min=3.0)
        eng.step(2.0)
        v1_after = eng.pk["propofol"].v1
        eng.step(0.01)
        assert abs(eng.pk["propofol"].v1 - v1_after) < 0.02


@pytest.mark.invariant
def test_hypothermic_perfusion_threshold_and_cross_clamp_rhythm_reset(engine_factory, advance_time):
    """Hypothermia lowers arterial mechanical perfusion thresholds smoothly across 25 C so
    marginal flow perfuses at 22-25 C but not 37 C, and CPB cross-clamp clears stale pre-clamp
    rhythm snapshots on unclamp and non-perfusing re-clamp."""
    from anasim.core.projection import is_arterial_mechanical_perfusing
    from anasim.core.runtime import _thermal_perfusion_weight

    va = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=63), start=True)
    va.set_rhythm("ASYSTOLE")
    va.start_va_ecmo(blood_flow_l_min=1.0, prime_volume_ml=0.0)
    advance_time(va, 5.0, dt=1.0, monitors=False)
    va.state.temp_c = 24.99
    w_lo = _thermal_perfusion_weight(va)
    va.state.temp_c = 25.00
    w_hi = _thermal_perfusion_weight(va)
    va.state.temp_c = 37.0
    w_warm = _thermal_perfusion_weight(va)
    assert abs(w_hi - w_lo) < 0.01
    assert w_lo > w_warm + 0.20

    va.set_ecmo_flow(1.1)
    advance_time(va, 2.0, dt=1.0, monitors=False)
    va.state.temp_c = 24.99
    p_cold = is_arterial_mechanical_perfusing(va)
    va.state.temp_c = 37.0
    p_warm = is_arterial_mechanical_perfusing(va)
    assert p_cold is True
    assert p_warm is False

    cl = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=64), start=True)
    cl.set_rhythm("AFIB")
    cl.start_cpb(blood_flow_l_min=4.5, prime_volume_ml=0.0)
    cl.set_cpb_cross_clamp(True)
    cl.set_cpb_cross_clamp(False)
    assert cl._pre_clamp_rhythm is None
    cl.set_rhythm("VFIB")
    cl.set_cpb_cross_clamp(True)
    assert cl._pre_clamp_rhythm is None


@pytest.mark.invariant
def test_zero_flow_cpb_exhaust_sevo_tracks_sweep_paused_and_running(engine_factory, advance_time):
    """At Q=0 with sweep>0, CPB exhaust_sevo_percent tracks sweep_sevo_percent while paused and running."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=65, sevoflurane_enabled=True),
        start=False,
    )
    eng.start_cpb(blood_flow_l_min=0.0, sweep_gas_l_min=3.0, sweep_sevo_percent=2.0, prime_volume_ml=0.0)
    assert eng.extracorporeal.state.exhaust_sevo_percent == pytest.approx(2.0)
    eng.set_ecmo_sevo(3.5)
    assert eng.extracorporeal.state.exhaust_sevo_percent == pytest.approx(3.5)
    eng.set_ecmo_sweep(0.0)
    assert eng.extracorporeal.state.exhaust_sevo_percent == pytest.approx(0.0)
    eng.set_ecmo_sweep(3.0)
    assert eng.extracorporeal.state.exhaust_sevo_percent == pytest.approx(3.5)
    eng.start()
    advance_time(eng, 2.0, dt=0.5, monitors=False)
    assert eng.extracorporeal.state.exhaust_sevo_percent == pytest.approx(3.5, abs=0.05)


@pytest.mark.invariant
def test_femoral_abg_fio2_during_cpb_washout_and_low_flow_va_ecmo(engine_factory, advance_time):
    """Femoral ABG uses abg_fio2 during central CPB washout and stays smooth across Q=1e-4 in peripheral VA."""
    wash = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=66), start=True)
    wash.set_fgf(0.0, 6.0)
    wash.start_va_ecmo(
        blood_flow_l_min=3.5, sweep_gas_l_min=3.0, sweep_fio2=0.80, cannulation="peripheral_fem", prime_volume_ml=0.0,
    )
    advance_time(wash, 20.0, dt=0.5, monitors=False)
    wash.give_drug_bolus("heparin", 25000.0)
    wash.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, sweep_fio2=0.80, prime_volume_ml=0.0)
    advance_time(wash, 2.0, dt=0.5, monitors=False)
    assert wash.draw_blood_gas("femoral").fio2 == pytest.approx(wash.draw_blood_gas("arterial").fio2, abs=0.02)

    va_lo = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=67), start=True)
    va_lo.set_fgf(0.0, 6.0)
    va_lo.start_va_ecmo(
        blood_flow_l_min=1.0e-4, sweep_gas_l_min=3.0, sweep_fio2=1.0, cannulation="peripheral_fem", prime_volume_ml=0.0,
    )
    advance_time(va_lo, 5.0, dt=0.5, monitors=False)
    fio2_a = va_lo.draw_blood_gas("femoral").fio2
    va_lo.set_ecmo_flow(1.1e-4)
    advance_time(va_lo, 1.0, dt=0.5, monitors=False)
    fio2_b = va_lo.draw_blood_gas("femoral").fio2
    assert abs(fio2_b - fio2_a) < 0.05


@pytest.mark.invariant
def test_ecpr_compression_waveforms_and_envelope_continuity(engine_factory, advance_time):
    """ECPR chest compressions produce arterial and CVP pulses even when cpr_weight == 0 and stay
    continuous across cpr_weight -> 0+ without arterial or CVP cliffs."""
    from dataclasses import replace as _replace

    from anasim.core.projection import physical_compression_pressures

    ecpr = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.1, central_line_enabled=True, rng_seed=68),
        start=True,
    )
    ecpr.set_rhythm("VFIB")
    ecpr.start_va_ecmo(blood_flow_l_min=3.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    ecpr.set_chest_compressions(True)
    ecpr.output_buffer.clear()
    advance_time(ecpr, 3.0, dt=0.1)
    assert ecpr.hemo.state.cpr_weight == 0.0
    arts = [s.art_pressure for s in ecpr.output_buffer]
    cvps = [s.cvp for s in ecpr.output_buffer]
    assert max(arts) - min(arts) > 10.0
    assert max(cvps) - min(cvps) > 10.0
    assert math.isfinite(ecpr.state.art_sbp) and math.isfinite(ecpr.state.art_dbp)

    s_zero = ecpr.hemo.state
    s_eps = _replace(s_zero, cpr_weight=1e-4, cpr_sbp=s_zero.map + 0.01, cpr_dbp=s_zero.map - 0.01)
    p_zero = physical_compression_pressures(ecpr, s_zero)
    p_eps = physical_compression_pressures(ecpr, s_eps)
    assert p_zero is not None and p_eps is not None
    assert abs(p_zero[0] - p_eps[0]) < 0.2 and abs(p_zero[1] - p_eps[1]) < 0.2
    assert abs(p_zero[2] - p_eps[2]) < 0.2 and p_zero[3] is True and p_eps[3] is True


@pytest.mark.invariant
def test_vv_ecmo_reverse_o2_transfer_preserves_capillary_po2_floor(engine_factory, advance_time):
    """VV-ECMO lung rest allows negative pulmonary O2 uptake without PcapO2 dropping below min(PAO2, PvO2)."""
    vv = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=69), start=True)
    vv.set_fgf(0.0, 6.0)
    vv.circuit.equilibrate(0.25, 0.0)
    vv.resp.equilibrate_oxygen(vv.circuit.composition.fio2, 1.0, vv.vent.settings.peep, fin2=vv.circuit.composition.fin2)
    vv.start_vv_ecmo(blood_flow_l_min=6.5, sweep_gas_l_min=4.0, sweep_fio2=1.0, prime_volume_ml=0.0)
    advance_time(vv, 40.0, dt=0.5, monitors=False)
    assert vv.resp._pulmonary_o2_uptake < 0.0
    assert vv.resp._blood_po2[0] >= min(vv.resp.state.p_alveolar_o2, vv.extracorporeal.state.post_oxy_po2) - 1.0


@pytest.mark.clinical
def test_mick_2015_del_nido_cardioplegia_k_peak(engine_factory, advance_time):
    """CPB del Nido induction keeps arterial K+ within clinical bounds (Mick 2015)."""
    cpb = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=70), start=True)
    cpb.give_drug_bolus("heparin", 300.0 * cpb.patient.weight)
    cpb.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=1400.0)
    cpb.set_cpb_cross_clamp(True)
    cpb.give_cardioplegia("del_nido", route="antegrade", phase="induction")
    peak_k = cpb.state.potassium
    for _ in range(120):
        advance_time(cpb, 2.0, dt=1.0, monitors=False)
        peak_k = max(peak_k, cpb.state.potassium)
    assert 4.2 < peak_k < 6.0


@pytest.mark.invariant
def test_cardioplegia_throttled_pressure_and_acellular_atp():
    """Throttled cardioplegia scales delivery pressure to actual flow and hyperoxic acellular
    cardioplegia preserves coronary ATP."""
    from anasim.extracorporeal.cardioplegia import CardioplegiaController
    from anasim.physiology.coronary import CoronaryModel

    cpg_ctrl = CardioplegiaController()
    cpg_ctrl.start_dose("buckberg", route="antegrade", phase="induction", volume_ml=50.0, flow_ml_min=250.0)
    cpg_ctrl.step(9.6, cross_clamped=True, core_temp_c=37.0, patient_k_meq_l=4.0, patient_mg_mmol_l=0.8)
    cpg_out = cpg_ctrl.step(
        10.0, cross_clamped=True, core_temp_c=37.0, patient_k_meq_l=4.0, patient_mg_mmol_l=0.8, max_delivered_ml=5.0,
    )
    assert cpg_out.delivery_pressure_mmhg < 25.0

    cor = CoronaryModel(reserve=3.0, hr=70.0, map_mmhg=85.0, lap=10.0)
    cor.step(
        60.0, hr=0.0, sbp=0.0, dbp=0.0, lap=0.0, hb=0.0, saturation=0.0,
        aortic_cross_clamp=True, cardioplegia_arrest=True, cardioplegia_infusing=True,
        cardioplegia_protection=1.0, temp_c=15.0, po2=500.0,
    )
    assert cor.energy_reserve > 0.99


@pytest.mark.clinical
def test_engelman_2015_cpb_rewarming_gradient_alarm(engine_factory, advance_time):
    """Engelman 2015: cooling does not trigger RewarmGradient, rewarming with arterial outlet >37 C
    or >4 C outlet-to-venous gradient triggers RewarmGradient, and moderating water temp clears it."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=15), start=True)
    eng.give_drug_bolus("heparin", 25000.0)
    advance_time(eng, 20.0, dt=2.0, monitors=False)
    # Active cooling (37 -> 20 C) must not fire a rewarming gradient alarm.
    eng.start_cpb(blood_flow_l_min=4.5, water_target_c=20.0)
    advance_time(eng, 30.0, dt=2.0, monitors=True)
    assert eng.extracorporeal.state.rewarming_gradient_alarm is False
    assert "RewarmGradient" not in eng.state.alarms
    advance_time(eng, 480.0, dt=5.0, monitors=False)
    assert eng.state.temp_c < 31.0

    # 1) Gradient >4 C even while arterial outlet remains <=37 C triggers RewarmGradient.
    eng.set_ecmo_heater_cooler(True, 37.5)
    advance_time(eng, 10.0, dt=1.0, monitors=True)
    assert eng.extracorporeal.state.arterial_outlet_temp_c <= 37.0
    assert eng.extracorporeal.state.rewarming_gradient_alarm is True
    assert "RewarmGradient" in eng.state.alarms

    # 2) Moderating water target within 3 C of venous temp clears the alarm.
    eng.set_ecmo_heater_cooler(True, eng.state.temp_c + 2.0)
    advance_time(eng, 15.0, dt=1.0, monitors=True)
    assert eng.extracorporeal.state.rewarming_gradient_alarm is False
    assert "RewarmGradient" not in eng.state.alarms

    # 3) Arterial outlet >37 C triggers RewarmGradient even with <4 C gradient.
    eng.state.temp_c = 35.5
    eng.thermal.peripheral_temp_c = 35.5
    eng.set_ecmo_heater_cooler(True, 38.5)
    advance_time(eng, 30.0, dt=2.0, monitors=True)
    assert eng.extracorporeal.state.arterial_outlet_temp_c > 37.05
    assert eng.extracorporeal.state.arterial_outlet_temp_c - eng.state.temp_c < 4.0
    assert eng.extracorporeal.state.rewarming_gradient_alarm is True
    assert "RewarmGradient" in eng.state.alarms


@pytest.mark.clinical
def test_leyh_2003_methylene_blue_post_cpb_vasoplegia_svr_rescue(engine_factory, advance_time):
    """Leyh 2003: post-CPB vasoplegia blunts norepinephrine MAP gain while IV methylene blue
    restores systemic vascular resistance and MAP in the live engine."""
    from anasim.physiology.methemoglobin import methylene_blue_vasoplegia_svr_factor

    assert 1.25 <= methylene_blue_vasoplegia_svr_factor(methylene_blue_ce=1.5, vasoplegia_severity=1.0) <= 1.55

    base = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=16), start=True)
    advance_time(base, 60.0, dt=2.0, monitors=False)
    vaso = copy.deepcopy(base)
    vaso.extracorporeal.state.post_cpb_vasoplegia = 0.80
    advance_time(vaso, 60.0, dt=2.0, monitors=False)

    # Norepinephrine pressor response is blunted in post-CPB vasoplegia vs non-vasoplegic control.
    ne_ctrl = copy.deepcopy(base)
    ne_vaso = copy.deepcopy(vaso)
    ne_ctrl.set_drug_rate("nore", 14.0)
    ne_vaso.set_drug_rate("nore", 14.0)
    advance_time(ne_ctrl, 180.0, dt=2.0, monitors=False)
    advance_time(ne_vaso, 180.0, dt=2.0, monitors=False)
    assert (ne_vaso.state.map - vaso.state.map) < 0.70 * (ne_ctrl.state.map - base.state.map)

    # Methylene blue (2 mg/kg) rescues vasoplegic SVR and MAP.
    mb_vaso = copy.deepcopy(vaso)
    mb_vaso.give_drug_bolus("methylene_blue", 2.0 * mb_vaso.patient.weight)
    advance_time(mb_vaso, 240.0, dt=2.0, monitors=False)
    assert mb_vaso.state.svr > vaso.state.svr * 1.25
    assert mb_vaso.state.map > vaso.state.map + 12.0


@pytest.mark.invariant
def test_va_ecmo_abg_watershed_fio2_continuous_across_zero_sweep(engine_factory, advance_time):
    """draw_blood_gas reports watershed-weighted FiO2/PF ratio continuously across sweep -> 0."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=64), start=True)
    eng.set_fgf(0.4, 1.6, 0.0)
    advance_time(eng, 20.0, dt=1.0, monitors=False)
    eng.start_va_ecmo(
        blood_flow_l_min=4.0, sweep_gas_l_min=3.0, sweep_fio2=1.0,
        cannulation="peripheral_fem", prime_volume_ml=0.0,
    )
    advance_time(eng, 15.0, dt=0.5, monitors=False)
    bg_hi = eng.draw_blood_gas("femoral")
    bg_up = eng.draw_blood_gas("right_radial")
    assert bg_hi.fio2 > bg_up.fio2
    assert bg_hi.fio2 > 0.50 and bg_hi.pao2 / bg_hi.fio2 > 100.0

    eng0 = copy.deepcopy(eng)
    eng0.set_ecmo_sweep(0.0)
    eng_tiny = copy.deepcopy(eng)
    eng_tiny.set_ecmo_sweep(1e-4)
    assert abs(eng_tiny.draw_blood_gas("femoral").fio2 - eng0.draw_blood_gas("femoral").fio2) < 0.01


@pytest.mark.invariant
def test_ecpr_perfusion_pressure_and_co_rise_smoothly_across_va_ecmo_flow(engine_factory, advance_time):
    """ECPR perfusion pressure and total CO rise smoothly without a cliff as VA-ECMO flow crosses cpr_co."""
    base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=5), start=True)
    base.set_rhythm("VFIB")
    base.set_chest_compressions(True)

    ecpr_rows = []
    for flow in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.5):
        e = copy.deepcopy(base)
        if flow > 0.0:
            e.start_va_ecmo(blood_flow_l_min=flow, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
        advance_time(e, 5.0, dt=0.5, monitors=False)
        hs = e.hemo.state
        perf_map = hs.cpr_perfusion_map if hs.cpr_weight > 0.0 else e.state.map
        ecpr_rows.append((e.state.co, perf_map, e.state.map))
    for (co0, p0, m0), (co1, p1, m1) in pairwise(ecpr_rows):
        assert co1 >= co0 - 0.05
        assert p1 >= p0 - 0.5
        assert m1 >= m0 - 2.5
    assert ecpr_rows[-1][0] > ecpr_rows[0][0] + 1.5
    assert ecpr_rows[-1][1] > ecpr_rows[0][1] + 5.0
    assert ecpr_rows[-1][2] > ecpr_rows[0][2] + 5.0


@pytest.mark.invariant
def test_va_ecmo_cpr_motion_artifact_and_pseudo_pea_ecpr_continuity(engine_factory, advance_time):
    """Beating-heart compressions under VA-ECMO cause reversible NIBP/SpO2 motion artifact with
    continuous DBP across pump_flow -> 0+, and pseudo-PEA ECPR stays continuous across 1e-4 L/min."""
    from anasim.core.projection import reference_arterial_pressures

    va_cpr = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.2, arterial_line_enabled=False, rng_seed=51),
        start=True,
    )
    va_cpr.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    advance_time(va_cpr, 10.0, dt=1.0, monitors=False)
    va_cpr.set_chest_compressions(True)
    va_cpr.measure_nibp()
    advance_time(va_cpr, 25.0, dt=0.5, monitors=True)
    assert va_cpr.hemo.state.cpr_weight == 0.0
    assert va_cpr.state.nibp_measurement_failed
    assert not va_cpr.state.spo2_signal_valid
    va_cpr.set_chest_compressions(False)
    advance_time(va_cpr, 20.0, dt=1.0, monitors=False)
    advance_time(va_cpr, 5.0, dt=0.5, monitors=True)
    va_cpr.measure_nibp()
    advance_time(va_cpr, 25.0, dt=0.5, monitors=True)
    assert not va_cpr.state.nibp_measurement_failed

    bh = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=52), start=True)
    bh.start_va_ecmo(blood_flow_l_min=0.0, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    bh.set_chest_compressions(True)
    bh.step(0.5)
    dbp_0 = reference_arterial_pressures(bh, bh.hemo.state)[1]
    bh.set_ecmo_flow(1e-6)
    bh.step(0.5)
    dbp_tiny = reference_arterial_pressures(bh, bh.hemo.state)[1]
    assert abs(dbp_tiny - dbp_0) < 1.0

    pea = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=53), start=True)
    pea.set_chest_compressions(True)
    pea_ecpr = copy.deepcopy(pea)
    s0 = pea.hemo.step(0.5, 0.0, 0.0, 0.25, -2.0, 40.0, 95.0, toxic_contractility_loss=0.55)
    assert 0.0 < s0.cpr_weight < 1.0
    s1 = pea_ecpr.hemo.step(
        0.5, 0.0, 0.0, 0.25, -2.0, 40.0, 95.0,
        toxic_contractility_loss=0.55,
        ecmo_arterial_flow_l_min=1e-4,
        ecmo_venous_drain_l_min=1e-4,
    )
    assert s1.pump_flow == pytest.approx(1e-4)
    assert abs(s1.cpr_sbp - s0.cpr_sbp) < 1.5
    assert abs(s1.cpr_dbp - s0.cpr_dbp) < 1.5


@pytest.mark.invariant
def test_cpb_pending_reservoir_fifo_cardioplegia_rbc_conservation_and_zero_res_stop(
    engine_factory, advance_time,
):
    """CPB pending FIFO drains reservoir fluids ahead of tubing prime, conserves RBCs during
    Buckberg 4:1 blood cardioplegia draw, and never creates phantom blood on 0 mL reservoir stop."""
    eng = _cpb_engine(engine_factory, dt=0.5)
    eng.set_continuous_fluid_rate(0.0)
    eng.give_drug_bolus("heparin", 25000.0)
    eng.start_cpb(
        blood_flow_l_min=0.0,
        sweep_gas_l_min=0.0,
        prime_volume_ml=800.0,
        initial_reservoir_ml=50.0,
        venous_clamp_open=0.0,
    )
    assert [item[4] for item in eng._pending_cpb_reservoir_fluids] == ["reservoir_prime", "tubing_prime"]

    eng.add_cpb_reservoir_fluid(100.0, kind="blood", hematocrit=0.60)
    assert eng.extracorporeal.state.reservoir_volume_ml == pytest.approx(150.0, abs=1e-6)
    assert [item[4] for item in eng._pending_cpb_reservoir_fluids] == [
        "reservoir_prime", "tubing_prime", "reservoir_added",
    ]
    total_rbc_0 = eng.hemo.red_cell_volume_ml + sum(
        vol * hct for vol, _, hct, _, _ in eng._pending_cpb_reservoir_fluids
    )

    eng.set_cpb_cross_clamp(True)
    eng.set_ecmo_flow(0.02)
    eng.give_cardioplegia("buckberg", route="antegrade", phase="induction", volume_ml=220.0, flow_ml_min=300.0)
    advance_time(eng, 45.0, dt=0.5, monitors=False)

    # Reservoir prime and added PRBCs drained ahead of the 750 mL fixed tubing prime.
    tubing_rem = sum(vol for vol, _, _, _, src in eng._pending_cpb_reservoir_fluids if src == "tubing_prime")
    res_rem = eng.extracorporeal.state.reservoir_volume_ml
    assert tubing_rem == pytest.approx(750.0, abs=1e-6)
    assert res_rem < 0.05
    total_rbc_1 = eng.hemo.red_cell_volume_ml + sum(
        vol * hct for vol, _, hct, _, _ in eng._pending_cpb_reservoir_fluids
    )
    assert total_rbc_1 == pytest.approx(total_rbc_0, abs=1e-6)

    # Stopping with reinfuse_reservoir=True caps returned volume to actual reservoir volume (no phantom blood).
    eng.extracorporeal.state.reservoir_volume_ml = 0.0
    bv_before = eng.hemo.blood_volume
    rbc_before = eng.hemo.red_cell_volume_ml
    eng.stop_extracorporeal(reinfuse=False, reinfuse_reservoir=True)
    assert eng.hemo.blood_volume == pytest.approx(bv_before, abs=1e-6)
    assert eng.hemo.red_cell_volume_ml == pytest.approx(rbc_before, abs=1e-6)

    # Even with a large queued reservoir_added PRBC entry at 0 mL reservoir, stop creates no phantom blood.
    stale = _cpb_engine(engine_factory, dt=0.5)
    stale.start_cpb(
        blood_flow_l_min=0.0,
        sweep_gas_l_min=0.0,
        prime_volume_ml=800.0,
        initial_reservoir_ml=0.0,
        venous_clamp_open=0.0,
    )
    stale._pending_cpb_reservoir_fluids.append((250.0, "blood", 0.60, 37.0, "reservoir_added"))
    bv_stale = stale.hemo.blood_volume
    rbc_stale = stale.hemo.red_cell_volume_ml
    stale.stop_extracorporeal(reinfuse=False, reinfuse_reservoir=True)
    assert stale.hemo.blood_volume == pytest.approx(bv_stale, abs=1e-6)
    assert stale.hemo.red_cell_volume_ml == pytest.approx(rbc_stale, abs=1e-6)


@pytest.mark.invariant
def test_va_ecmo_draw_blood_gas_watershed_unpacking_and_ecpr_pulmonary_flow(
    engine_factory, advance_time,
):
    """draw_blood_gas unpacks (f_upper, _, f_lower) for right-radial FiO2 and uses pulmonary_flow
    rather than intrinsic_co during eCPR with active chest compressions."""
    from anasim.extracorporeal.system import watershed_ecmo_fractions

    va = _vent_engine(
        engine_factory,
        patient_kw={"age": 55, "weight": 75, "height": 175, "sex": "male"},
        dt=0.5, seed=43, rr=12.0, vt=0.50, peep=5.0, fio2=0.21,
    )
    va.set_fgf(0.0, 6.0)
    va.start_va_ecmo(
        blood_flow_l_min=4.5, sweep_gas_l_min=3.0, sweep_fio2=1.0,
        cannulation="peripheral_fem", prime_volume_ml=0.0,
    )
    advance_time(va, 10.0, dt=0.5, monitors=False)
    q_art = float(va.extracorporeal.state.blood_flow_l_min)
    pulm_q = float(va.hemo.state.pulmonary_flow)
    f_upper, f_coronary, _ = watershed_ecmo_fractions(q_art, pulm_q, CannulationType.PERIPHERAL_FEM)
    assert abs(f_upper - f_coronary) > 0.20
    expected_upper_fio2 = (1.0 - f_upper) * float(va.state.fio2) + f_upper * 1.0
    expected_coronary_fio2 = (1.0 - f_coronary) * float(va.state.fio2) + f_coronary * 1.0
    rr_fio2 = va.draw_blood_gas("right_radial").fio2
    assert rr_fio2 == pytest.approx(expected_upper_fio2, abs=1e-3)
    assert abs(rr_fio2 - expected_coronary_fio2) > 0.10

    ecpr = _vent_engine(
        engine_factory,
        patient_kw={"age": 55, "weight": 75, "height": 175, "sex": "male"},
        dt=0.5, seed=44, rr=12.0, vt=0.50, peep=5.0, fio2=0.21,
    )
    ecpr.set_fgf(0.0, 6.0)
    ecpr.set_rhythm("VFIB")
    ecpr.start_va_ecmo(
        blood_flow_l_min=0.6, sweep_gas_l_min=3.0, sweep_fio2=1.0,
        cannulation="peripheral_fem", prime_volume_ml=0.0,
    )
    ecpr.set_chest_compressions(True)
    advance_time(ecpr, 5.0, dt=0.5, monitors=False)
    assert ecpr.hemo.state.intrinsic_co == 0.0
    assert ecpr.hemo.state.pulmonary_flow > 0.4
    f_up_ecpr, _, _ = watershed_ecmo_fractions(
        ecpr.extracorporeal.state.blood_flow_l_min,
        ecpr.hemo.state.pulmonary_flow,
        CannulationType.PERIPHERAL_FEM,
    )
    expected_ecpr_fio2 = (1.0 - f_up_ecpr) * float(ecpr.state.fio2) + f_up_ecpr * 1.0
    assert f_up_ecpr < 0.25
    assert ecpr.draw_blood_gas("right_radial").fio2 == pytest.approx(expected_ecpr_fio2, abs=1e-3)
    assert ecpr.draw_blood_gas("right_radial").fio2 < 0.70


@pytest.mark.invariant
def test_cpb_epsilon_snapping_same_mode_start_and_atomic_heater_cooler_validation(engine_factory):
    """Sub-epsilon clamp and sevo values snap to 0.0, same-mode start_cpb avoids duplicate logs and
    preserves cross-clamp accounting, and _begin_session validates heater_cooler_on atomically."""
    from anasim.core.action_log import ACTION_EXTRACORPOREAL
    from anasim.core.projection import is_cpb_isolated
    from anasim.extracorporeal.system import ExtracorporealSystem
    from anasim.scenarios.extracorporeal import _cpb_unclamped_before_stop

    eng = _cpb_engine(engine_factory, dt=0.5, sevo=True)
    eng.start_cpb(
        blood_flow_l_min=0.0,
        sweep_gas_l_min=2.0,
        sweep_sevo_percent=5e-7,
        venous_clamp_open=0.0,
        prime_volume_ml=0.0,
    )
    assert eng.extracorporeal.state.sweep_sevo_percent == 0.0
    assert is_cpb_isolated(eng) is True

    for tiny_clamp in (1e-9, 1e-12):
        eng.set_cpb_venous_clamp(tiny_clamp)
        assert eng.extracorporeal.state.venous_clamp_open == 0.0
        assert is_cpb_isolated(eng) is True

    eng.set_ecmo_sevo(5e-7)
    assert eng.extracorporeal.state.sweep_sevo_percent == 0.0
    eng.set_ecmo_sevo(1.2)
    assert eng.extracorporeal.state.sweep_sevo_percent == pytest.approx(1.2)
    eng.set_ecmo_sevo(5e-7)
    assert eng.extracorporeal.state.sweep_sevo_percent == 0.0

    # Same-mode start_cpb while clamped must not log a duplicate start_cpb or clear clamp status.
    eng.set_cpb_venous_clamp(1.0)
    eng.set_ecmo_flow(4.5)
    eng.set_cpb_cross_clamp(True)
    eng.start_cpb(blood_flow_l_min=4.0, sweep_gas_l_min=2.5, prime_volume_ml=0.0)
    start_logs = [r for r in eng.actions.since_case(ACTION_EXTRACORPOREAL) if r.label == "start_cpb"]
    assert len(start_logs) == 1
    eng.stop_extracorporeal()
    assert _cpb_unclamped_before_stop(eng) is False

    # Clean unclamp before stopping records clean separation.
    eng.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    eng.set_cpb_cross_clamp(True)
    eng.set_cpb_cross_clamp(False)
    eng.stop_extracorporeal()
    assert _cpb_unclamped_before_stop(eng) is True

    # Atomic heater_cooler_on validation in ExtracorporealSystem._begin_session leaves active state untouched.
    ec = ExtracorporealSystem()
    ec.start_va_ecmo(blood_flow_l_min=3.5, sweep_gas_l_min=3.0, water_target_c=36.0, prime_volume_ml=0.0)
    before = copy.deepcopy(ec.state)
    with pytest.raises(ValueError):
        ec.start_va_ecmo(
            blood_flow_l_min=5.5,
            sweep_gas_l_min=6.0,
            water_target_c=33.0,
            heater_cooler_on="false",  # type: ignore[arg-type]
            prime_volume_ml=0.0,
        )
    assert ec.state == before


@pytest.mark.invariant
def test_buckberg_100ml_redose_dt_accumulation_and_oxygenator_nonfinite_inputs():
    """Buckberg 100 mL redose at dt=0.5 s clears breakthrough despite float accumulation, and
    oxygenator solve_pass / solve_vv_exchange handle extreme non-finite inputs cleanly."""
    cpg = CardioplegiaController()
    cpg.start_dose("buckberg", route="antegrade", phase="induction", volume_ml=500.0, flow_ml_min=250.0)
    cpg.step(120.0, cross_clamped=True, core_temp_c=32.0)
    cpg.step(1500.0, cross_clamped=True, core_temp_c=36.0)
    assert cpg.breakthrough is True
    assert cpg.time_since_dose_s > 0.0

    # 48 * (250 * 0.5 / 60) accumulates to 99.99999999999994 mL in binary floating point.
    cpg.start_dose("buckberg", route="antegrade", phase="maintenance", volume_ml=100.0, flow_ml_min=250.0)
    for _ in range(48):
        cpg.step(0.5, cross_clamped=True, core_temp_c=32.0)
    assert cpg.active_infusion is False
    assert cpg.remaining_ml == 0.0
    assert cpg.breakthrough is False
    assert cpg.time_since_dose_s == 0.0

    oxy = MembraneOxygenator()
    chem = BloodChemistry(12.0 / 1.6114, 0.36)
    for co2_in, base_in, qs in (
        (23.0, math.inf, 4.0),
        (23.0, -math.inf, 4.0),
        (math.inf, 48.0, 4.0),
        (23.0, 48.0, math.inf),
    ):
        res = oxy.solve_pass(4.0, qs, 1.0, co2_in, 0.14, base_in, 12.0, 37.0, chem)
        assert math.isfinite(res.pco2_out_37) and math.isfinite(res.ph_out_37)
        assert math.isfinite(res.post_po2) and math.isfinite(res.post_so2)
        assert 5.0 <= res.ph_out_37 <= 10.0

    # Non-finite qs=+inf in solve_vv_exchange clamps to ceiling without bypassing VV recirculation.
    res_inf, recirc_inf = MembraneOxygenator().solve_vv_exchange(
        4.0, 5.0, math.inf, 1.0, 23.0, 0.12, 48.0, 12.0, 37.0, chem,
    )
    res_cap, recirc_cap = MembraneOxygenator().solve_vv_exchange(
        4.0, 5.0, 100.0, 1.0, 23.0, 0.12, 48.0, 12.0, 37.0, chem,
    )
    res_pass = MembraneOxygenator().solve_pass(4.0, 100.0, 1.0, 23.0, 0.12, 48.0, 12.0, 37.0, chem)
    assert recirc_inf > 0.10 and recirc_inf == pytest.approx(recirc_cap, abs=1e-12)
    assert res_inf.pre_po2 == pytest.approx(res_cap.pre_po2, abs=1e-6)
    assert res_inf.post_po2 == pytest.approx(res_cap.post_po2, abs=1e-6)
    assert res_inf.pre_po2 > res_pass.pre_po2 + 5.0


@pytest.mark.invariant
def test_cardioplegia_keeps_existing_protection_window_until_new_dose_delivered():
    """Canceled, stalled, or partial del Nido doses do not extend an existing Buckberg redose window."""
    base = CardioplegiaController()
    base.start_dose("buckberg", route="antegrade", phase="induction", volume_ml=1000.0, flow_ml_min=250.0)
    base.step(240.0, cross_clamped=True, core_temp_c=32.0)
    assert base.protection_window_s == pytest.approx(1200.0)
    base_due = base.redose_due_s

    canceled = copy.deepcopy(base)
    canceled.start_dose("del_nido", route="antegrade", phase="induction")
    canceled.stop_infusion()
    assert canceled.protection_window_s == pytest.approx(1200.0)
    assert canceled.redose_due_s == pytest.approx(base_due, abs=1e-9)

    stalled = copy.deepcopy(base)
    stalled.start_dose("del_nido", route="antegrade", phase="induction", can_infuse=False)
    stalled.step(60.0, cross_clamped=True, core_temp_c=32.0, blood_supply_available=False)
    stalled.stop_infusion()
    assert stalled.protection_window_s == pytest.approx(1200.0)

    partial = copy.deepcopy(base)
    partial.start_dose("del_nido", route="antegrade", phase="induction", volume_ml=1000.0, flow_ml_min=250.0)
    partial.step(12.0, cross_clamped=True, core_temp_c=32.0)  # 50 mL < 100 mL adequate threshold
    partial.stop_infusion()
    assert partial.protection_window_s == pytest.approx(1200.0)

    # Canceled and stalled controls follow the unchanged Buckberg curve through breakthrough.
    for _ in range(150):
        base.step(15.0, cross_clamped=True, core_temp_c=32.0)
        canceled.step(15.0, cross_clamped=True, core_temp_c=32.0)
        stalled.step(15.0, cross_clamped=True, core_temp_c=32.0)
        partial.step(15.0, cross_clamped=True, core_temp_c=32.0)
    assert base.breakthrough is True
    assert canceled.breakthrough is True and canceled.protection == pytest.approx(base.protection, abs=1e-9)
    assert stalled.breakthrough is True
    assert partial.breakthrough is True


@pytest.mark.invariant
def test_cardioplegia_hot_shot_no_redose_surge_low_flow_blend_and_high_ph_oxy():
    """Warm hot-shot does not surge redose_due_s, sub-100 mL initial del Nido arrest retains its
    4500 s protection window, low-flow pass blend preserves base excess and PO2/SO2 consistency,
    and oxygenator CO2 removal stays >= 0 at high pH with 0% FCO2."""
    # 1. Warm hot-shot after Buckberg induction does not extend redose_due_s, and partial hot-shot
    # window blending stays dt-invariant across dt = 12.0 vs 0.1 s.
    cpg = CardioplegiaController()
    cpg.start_dose("buckberg", route="antegrade", phase="induction", volume_ml=1000.0, flow_ml_min=250.0)
    cpg.step(240.0, cross_clamped=True, core_temp_c=32.0)
    cpg.step(600.0, cross_clamped=True, core_temp_c=32.0)
    due_before = cpg.redose_due_s
    cpg.start_dose("buckberg", route="antegrade", phase="hot_shot", volume_ml=300.0, flow_ml_min=250.0)
    cpg.step(36.0, cross_clamped=True, core_temp_c=36.0)
    assert cpg.redose_due_s <= due_before + 1.0

    hs_wins = []
    for dt in (12.0, 0.1):
        c_hs = CardioplegiaController()
        c_hs.start_dose("del_nido", route="antegrade", phase="induction")
        c_hs.step(240.0, cross_clamped=True, core_temp_c=32.0)
        c_hs.start_dose("buckberg", route="antegrade", phase="hot_shot", volume_ml=50.0, flow_ml_min=250.0)
        for _ in range(round(12.0 / dt)):
            c_hs.step(dt, cross_clamped=True, core_temp_c=32.0)
        hs_wins.append(c_hs.protection_window_s)
    assert hs_wins[0] == pytest.approx(hs_wins[1], abs=1e-6)

    # 2. Sub-100 mL initial del Nido dose achieving arrest does not leak Buckberg 1200 s window.
    dn = CardioplegiaController()
    dn.start_dose("del_nido", route="antegrade", phase="induction", volume_ml=1000.0, flow_ml_min=250.0)
    dn.step(18.0, cross_clamped=True, core_temp_c=32.0)  # 75 mL < 100 mL, protection >= 0.25
    assert dn.protection_window_s == pytest.approx(4500.0)

    # 3. Conserved-content low-flow pass blend keeps post_po2/post_so2 and base excess consistent.
    from anasim.extracorporeal.system import ExtracorporealSystem

    chem = BloodChemistry(13.5 / 1.6114, 0.405)
    ec = ExtracorporealSystem()
    raw = ec.oxygenator.solve_pass(4.0, 4.0, 1.0, 23.0, 0.12, 48.0, 13.5, 37.0, chem)
    ec._last_pass = raw
    ec.blend_last_pass_for_low_flow(0.10, 23.0, 0.12, 48.0, 13.5, 37.0, chem)
    blended = ec._last_pass
    assert blended is not None
    assert abs(blended.ph_out_37 - raw.pre_ph_37) < 0.20
    assert raw.pre_so2 <= blended.post_so2 <= raw.post_so2 + 1e-6

    # 4. Oxygenator with 0% FCO2 never reports negative co2_removal_l_min even at alkaline pH > 10.
    r_alk = ec.oxygenator.solve_pass(4.0, 4.0, 1.0, 10.0, 0.14, 80.0, 13.5, 37.0, chem)
    assert r_alk.co2_removal_l_min >= 0.0


@pytest.mark.invariant
def test_cpb_cross_clamp_gates_adenosine_bronchospasm_and_av_block(engine_factory, advance_time):
    """Total cross-clamped CPB bypasses pulmonary adenosine bronchospasm and coronary AV block
    even while systemic adenosine peaks above 0.1 mcg/mL."""
    cpb = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=73),
        start=True, copd_severity=0.7,
    )
    cpb.give_drug_bolus("heparin", 25000.0)
    advance_time(cpb, 10.0, dt=0.5, monitors=False)
    cpb.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    cpb.set_cpb_cross_clamp(True)
    advance_time(cpb, 10.0, dt=0.5, monitors=False)
    cpb.give_drug_bolus("adenosine", 12.0)
    peak_ce = peak_bronch = peak_av = 0.0
    for _ in range(40):
        advance_time(cpb, 0.5, dt=0.5, monitors=False)
        peak_ce = max(peak_ce, cpb.state.adenosine_ce)
        peak_bronch = max(peak_bronch, cpb._adenosine_bronch)
        peak_av = max(peak_av, cpb.hemo.adenosine_av_block)
    assert peak_ce > 0.1
    assert peak_bronch < 0.05
    assert peak_av < 0.05


@pytest.mark.invariant
def test_ecmo_oxygenator_co2_arrest_prime_low_flow_abg_and_cardioplegia_invariants(
    engine_factory, advance_time,
):
    """Adult oxygenator sweep-dependent CO2 clearance, VV-ECMO VFIB arrest prime deferral,
    stalled VA-ECMO ABG FiO2 fallback, low VA-ECMO flow MAP continuity, and unclamped
    cardioplegic arrest ischemia monotonicity across low aortic-root MAP."""
    import itertools

    from anasim.patient.patient import Patient
    from anasim.physiology.blood_chemistry import BloodChemistry
    from anasim.physiology.coronary import CoronaryModel
    from anasim.physiology.hemodynamics import HemodynamicModel

    # 1. Adult 1.8 m2 oxygenator clears clinically realistic CO2 across Qb and sweep.
    oxy = MembraneOxygenator(area_m2=1.8)
    chem = BloodChemistry(10.0 / 1.6114, 0.30)
    r_lo = oxy.solve_pass(4.0, 3.5, 0.8, 23.0, 0.14, 0.0, 10.0, 37.0, chem)
    r_hi = oxy.solve_pass(4.0, 10.0, 0.8, 23.0, 0.14, 0.0, 10.0, 37.0, chem)
    assert r_hi.co2_removal_l_min > r_lo.co2_removal_l_min + 0.06

    # 2. Starting VV-ECMO during VFIB arrest defers prime mixing until pulmonary flow returns.
    vv = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=31), start=True)
    rbc_before = vv.hemo.active_red_cell_volume_ml
    vv.set_rhythm("VFIB")
    vv.start_vv_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=4.0, prime_volume_ml=600.0)
    advance_time(vv, 5.0, dt=0.5, monitors=False)
    vv.stop_extracorporeal(reinfuse=False)
    assert vv.hemo.active_red_cell_volume_ml == pytest.approx(rbc_before, abs=1.0)

    # 3. Stalled VA-ECMO arterial ABG falls back to ventilator FiO2 when pump flow is zero.
    stalled = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=57), start=True)
    stalled.set_fgf(1.0, 2.0, 0.0)
    advance_time(stalled, 20.0, dt=0.5, monitors=False)
    stalled.start_va_ecmo(blood_flow_l_min=4.0, sweep_fio2=1.0)
    stalled.extracorporeal.state.blood_flow_l_min = 0.0
    stalled.extracorporeal.clear_last_pass()
    assert stalled.draw_blood_gas("arterial").fio2 == pytest.approx(stalled.state.fio2, abs=0.02)

    # 4. Low VA-ECMO flow (0 < pf < 0.15 L/min) stays continuous without dipping below perfusion_map.
    base = HemodynamicModel(Patient())
    base.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
    maps = []
    for pf in (0.0, 0.01, 0.05, 0.10, 0.14, 0.15):
        m = copy.deepcopy(base)
        st = m.step(0.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ecmo_arterial_flow_l_min=pf)
        assert st.map >= st.perfusion_map - 1e-9
        maps.append(st.map)
    for a, b in itertools.pairwise(maps):
        assert 0.0 <= b - a < 1.0

    # 5. Unclamped cardioplegic arrest ischemia is monotonic across low aortic-root MAP.
    c_low = CoronaryModel(1.0, hr=70.0, map_mmhg=80.0, lap=8.0)
    c_mid = CoronaryModel(1.0, hr=70.0, map_mmhg=80.0, lap=8.0)
    for c_mod, map_val in ((c_low, 20.0), (c_mid, 22.0)):
        for _ in range(120):
            c_mod.step(
                1.0, hr=0.0, sbp=map_val, dbp=map_val, lap=5.0,
                hb=10.0, saturation=0.98,
                nonpulsatile_perfusion=True, cardioplegia_arrest=True, cardioplegia_protection=1.0,
            )
    assert c_mid.ischemia <= c_low.ischemia + 1e-6


@pytest.mark.invariant
def test_regional_blood_composition_propagation_and_scalar_batch_settings_parity(engine_factory, advance_time):
    """regional_arterial_blood propagates coronary pool Hb/MetHb, CPB blood cardioplegia uses live
    circuit Hb/MetHb, pulse_ox_target_spo2 uses upper MetHb, and scalar setters match batch updates."""
    from anasim.core.projection import pulse_ox_target_spo2, regional_arterial_blood

    # 1. Coronary and upper regional pool composition propagate cleanly to consumers.
    va = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=76), start=True)
    va.start_va_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    advance_time(va, 5.0, dt=0.5, monitors=False)
    assert va.resp.has_regional_arterial_pools
    # Perturb coronary and upper regional pools directly to verify consumer propagation.
    pools = va.resp._va_regional_pools
    assert pools is not None
    pools[0][4] = 0.20  # upper MetHb 20%
    pools[0][3] = 10.0 * (1.0 - 0.20)  # upper Hb 10 g/dL
    pools[2][4] = 0.05  # coronary MetHb 5%
    pools[2][3] = 8.0 * (1.0 - 0.05)  # coronary Hb 8 g/dL
    upper_b = regional_arterial_blood(va, "upper")
    cor_b = regional_arterial_blood(va, "coronary")
    assert upper_b.hb_g_dl == pytest.approx(10.0, abs=1e-6)
    assert upper_b.methb_fraction == pytest.approx(0.20, abs=1e-6)
    assert cor_b.hb_g_dl == pytest.approx(8.0, abs=1e-6)
    assert cor_b.methb_fraction == pytest.approx(0.05, abs=1e-6)
    # Pulse oximeter uses upper regional MetHb even when systemic arterial MetHb is zero.
    assert va.methemoglobin.arterial_methb_fraction == 0.0
    spo2_reg = pulse_ox_target_spo2(va)
    assert spo2_reg < upper_b.sao2_pct + 15.0 and abs(spo2_reg - upper_b.sao2_pct) > 1.0

    # 2. Blood cardioplegia uses live CPB Hb diluted by recipe crystalloid fraction.
    cpb = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=77), start=True)
    cpb.give_drug_bolus("heparin", 25000.0)
    cpb.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=1200.0)
    cpb.set_cpb_cross_clamp(True)
    cpb.give_cardioplegia("buckberg")
    cpb.resp._arterial_hb = 14.0  # stale delayed systemic arterial Hb
    cpg_b = regional_arterial_blood(cpb, "coronary", include_cardioplegia=True)
    rec = cpb.extracorporeal.cardioplegia.recipe("buckberg", "induction")
    assert cpg_b.is_cardioplegia is True
    assert cpg_b.hb_g_dl == pytest.approx(cpb.hemo.hb_conc * (1.0 - rec.crystalloid_fraction), abs=1e-6)

    # 3. Scalar setters and batch apply_extracorporeal_settings yield identical state and actions.
    s_scalar = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=78), start=True)
    s_scalar.give_drug_bolus("heparin", 25000.0)
    s_scalar.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    s_batch = copy.deepcopy(s_scalar)
    s_scalar.set_ecmo_flow(3.8)
    s_scalar.set_ecmo_sweep(2.4)
    s_scalar.set_ecmo_fio2(0.75)
    s_scalar.set_ecmo_fco2(0.02)
    s_scalar.set_ecmo_heater_cooler(True, 32.0)
    s_scalar.set_cpb_blood_gas_strategy("ph_stat")
    s_batch.apply_extracorporeal_settings(
        blood_flow=3.8, sweep_gas=2.4, sweep_fio2=0.75, sweep_fco2=0.02,
        heater_cooler=(True, 32.0), blood_gas_strategy="ph_stat",
    )
    assert s_batch.extracorporeal.state.target_blood_flow_l_min == pytest.approx(
        s_scalar.extracorporeal.state.target_blood_flow_l_min
    )
    assert s_batch.extracorporeal.state.sweep_gas_l_min == pytest.approx(
        s_scalar.extracorporeal.state.sweep_gas_l_min
    )
    assert s_batch.extracorporeal.state.water_target_c == pytest.approx(
        s_scalar.extracorporeal.state.water_target_c
    )
    assert s_batch.extracorporeal.state.blood_gas_strategy is s_scalar.extracorporeal.state.blood_gas_strategy
    assert [(r.label, r.amount) for r in s_batch.actions.records] == [
        (r.label, r.amount) for r in s_scalar.actions.records
    ]


@pytest.mark.invariant
def test_del_nido_last_violation_low_flow_blend_scaling_and_oxygenator_warm_start_reset(
    engine_factory, advance_time,
):
    """Immediate del Nido cardioplegia lidocaine flags _last_contraindicated_violation during last_crisis,
    blend_last_pass_for_low_flow scales O2/CO2 transfer by w, and stop()/_begin_session() reset warm starts."""
    # 1. Immediate del Nido cardioplegia lidocaine during last_crisis sets _last_contraindicated_violation.
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=81), start=True)
    eng.give_drug_bolus("heparin", 25000.0)
    eng.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    eng.set_cpb_cross_clamp(True)
    eng.trigger_last_crisis("bupivacaine", 80.0)
    advance_time(eng, 15.0, dt=0.5, monitors=False)
    assert eng._last_contraindicated_violation is False
    eng.give_cardioplegia("del_nido")
    advance_time(eng, 10.0, dt=0.5, monitors=False)
    assert eng._last_contraindicated_violation is True

    # 2. blend_last_pass_for_low_flow scales o2_transfer_l_min/co2_removal_l_min and state.*_ml_min by w.
    ecmo_eng = _vent_engine(engine_factory, seed=82)
    ecmo_eng.start_va_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    advance_time(ecmo_eng, 5.0, dt=0.5, monitors=False)
    ecmo = ecmo_eng.extracorporeal
    lp_before = ecmo._last_pass
    assert lp_before is not None
    orig_o2 = lp_before.o2_transfer_l_min
    orig_co2 = lp_before.co2_removal_l_min
    assert orig_o2 > 0.0 and orig_co2 > 0.0
    w = 0.35
    ecmo.blend_last_pass_for_low_flow(
        w,
        pre_co2_mmol_l=24.0,
        pre_o2_l_l=0.14,
        base_meq_l=0.0,
        hb_g_dl=13.0,
        temp_c=37.0,
        chemistry=ecmo_eng.resp.chemistry,
    )
    lp_after = ecmo._last_pass
    assert lp_after is not None
    assert lp_after.o2_transfer_l_min == pytest.approx(orig_o2 * w, rel=1e-12)
    assert lp_after.co2_removal_l_min == pytest.approx(orig_co2 * w, rel=1e-12)
    assert ecmo.state.o2_transfer_ml_min == pytest.approx(orig_o2 * w * 1000.0, rel=1e-12)
    assert ecmo.state.co2_removal_ml_min == pytest.approx(orig_co2 * w * 1000.0, rel=1e-12)

    # 3. stop() and _begin_session() clear all oxygenator warm-start caches.
    oxy = ecmo.oxygenator
    default_stage = (35.0, 7.42, 400.0, 0.98, 0.0)
    oxy._last_out_pco2 = 62.0
    oxy._stage_warm = [(55.0, 7.20, 120.0, 0.85, 1.0) for _ in range(oxy.STAGES)]
    oxy._vv_warm_start = (22.0, 0.15)
    oxy._last_vv_pre = (24.0, 0.14, 0.20)
    ecmo.stop()
    assert oxy._last_out_pco2 == 35.0
    assert oxy._stage_warm == [default_stage for _ in range(oxy.STAGES)]
    assert oxy._vv_warm_start is None
    assert oxy._last_vv_pre is None

    oxy._last_out_pco2 = 58.0
    oxy._stage_warm = [(50.0, 7.25, 150.0, 0.90, 0.5) for _ in range(oxy.STAGES)]
    oxy._vv_warm_start = (20.0, 0.16)
    oxy._last_vv_pre = (23.0, 0.13, 0.15)
    ecmo.start_va_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=3.0)
    assert oxy._last_out_pco2 == 35.0
    assert oxy._stage_warm == [default_stage for _ in range(oxy.STAGES)]
    assert oxy._vv_warm_start is None
    assert oxy._last_vv_pre is None
