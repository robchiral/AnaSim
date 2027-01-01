"""Fluid-loading protocols, transfusion, and renal compensation."""

import copy
import math
from dataclasses import replace

import pytest

from anasim.core.projection import nmba_twitch_fraction
from anasim.core.runtime import sync_neuromuscular_state
from anasim.core.state import SimulationConfig
from anasim.patient.patient import Patient
from anasim.physiology.fluid_balance import FluidBalance
from anasim.physiology.fluids import CrystalloidKinetics
from anasim.physiology.hemodynamics import HemodynamicConfig, HemodynamicModel
from anasim.physiology.lactate import LactateModel
from anasim.physiology.plasma_buffers import PlasmaBuffers, buffer_coefficients
from anasim.physiology.respiration import RespiratoryModel


def _step_engine_fluid_coupled(
    eng,
    dt_s: float,
    *,
    mech_rr: float,
    mech_vt_l: float,
    cp_prop: float,
    cp_remi: float,
    fio2: float = 0.5,
    pit: float = -1.4,
    peep: float = 5.0,
):
    hemo = eng.hemo
    resp = eng.resp
    lac = eng.lactate
    resp.update_fluid_balance(hemo.hb_conc, hemo.get_hematocrit(), hemo.blood_volume)
    rs = resp.step(
        dt_s, cp_prop, cp_remi, ce_roc=10.0, fio2=fio2,
        mech_rr=mech_rr, mech_vt_l=mech_vt_l, measured_breaths=True,
        unconscious=1.0, cardiac_output=hemo.state.co,
        hb_g_dl=hemo.hb_conc, blood_volume_ml=hemo.blood_volume,
    )
    lac.update_fluid_volume(hemo.fluids.lactate_volume_l, hemo.fluids.consume_lactate_loss_l())
    base_removed = lac.step(
        dt_s, resp.oxygen_deficit_l, resp.oxygen_supply_fraction,
        infused_lactate_mmol=hemo.fluids.infused_l_lactate_mmol,
        temp_c=eng.state.temp_c,
    )
    resp.oxygen_deficit_l = 0.0
    if base_removed != 0.0:
        resp.remove_buffer_base(base_removed)
    hemo.step(
        dt_s, cp_prop, cp_remi, 0.0, pit, rs.pa_co2, rs.p_arterial_o2,
        peep_cmH2O=peep, ph=rs.ph,
    )
    hemo.fluids.step(
        dt_s, ph=rs.ph, paco2=rs.pa_co2, resting_paco2=resp.paco2_setpoint,
        renal_function=eng.patient.renal_function,
        renal_clearance_factor=eng.patient.renal_clearance_factor,
        renal_perfusion=hemo.renal_perfusion,
        hepatic_function=eng.patient.hepatic_function,
        oxygen_supply=resp.oxygen_supply_fraction, epinephrine=0.0,
        lactate_acid_meq_l=lac.total_organic_lactate_meq_l,
        temp_c=eng.state.temp_c,
    )
    return rs


def _step_engine_fluid_normocapnic(
    eng, dt_s: float, *, cp_prop: float, cp_remi: float, peep: float = 5.0, pit: float = -1.4
) -> None:
    hemo = eng.hemo
    fb = hemo.fluids
    lac = eng.lactate
    ph = fb.ph
    lac.update_fluid_volume(fb.lactate_volume_l, fb.consume_lactate_loss_l())
    base_removed = lac.step(
        dt_s, 0.0, 1.0, infused_lactate_mmol=fb.infused_l_lactate_mmol, temp_c=eng.state.temp_c,
    )
    if base_removed != 0.0:
        eng.resp.remove_buffer_base(base_removed)
    hemo.step(dt_s, cp_prop, cp_remi, 0.0, pit, 40.0, 95.0, peep_cmH2O=peep, ph=ph)
    fb.step(
        dt_s, ph=ph, paco2=40.0, resting_paco2=eng.resp.paco2_setpoint,
        renal_function=eng.patient.renal_function,
        renal_clearance_factor=eng.patient.renal_clearance_factor,
        renal_perfusion=hemo.renal_perfusion,
        hepatic_function=eng.patient.hepatic_function,
        oxygen_supply=1.0, epinephrine=0.0,
        lactate_acid_meq_l=lac.total_organic_lactate_meq_l,
        temp_c=eng.state.temp_c,
    )


@pytest.mark.clinical
def test_figge_albumin_phosphate_charge_and_analytic_derivatives():
    """Figge 2018 Tables A1-A2 agree with the clinical linearization near pH 7.4."""
    for ph in (6.9, 7.1, 7.4, 7.7, 7.9):
        albumin, albumin_ph, phosphate, phosphate_ph = buffer_coefficients(ph)
        before = buffer_coefficients(ph - 1e-5)
        after = buffer_coefficients(ph + 1e-5)
        assert albumin_ph == pytest.approx((after[0] - before[0]) / 2e-5, rel=1e-7)
        assert phosphate_ph == pytest.approx((after[2] - before[2]) / 2e-5, rel=1e-7)
        assert albumin == pytest.approx(0.123 * ph - 0.631, abs=0.012)
        assert phosphate == pytest.approx(0.309 * ph - 0.469, abs=0.06)
    assert PlasmaBuffers(42.0, 1.0).contents(7.4)[0] == pytest.approx(13.55, abs=0.1)


@pytest.mark.clinical
def test_saline_and_ringers_follow_scheingraber_loading_protocol(engine_factory, advance_time):
    """Scheingraber 1999, with ventilation adjusted to keep PaCO2 near 40.

    The study gave 71 mL/kg by 120 min with about 900 mL of blood loss. Here
    60 mL/kg without blood loss gives the study's dilution (chloride 104 to 115,
    SID 9 mmol/L lower, Hb 12 to 9 g/dL), as model urine is below the 717 mL
    reported. Table 2: Stewart bicarbonate (SID - Prot-) fell from 23.9 to 19.3
    with saline and from 23.8 to 23.2 with Ringer's. Measured bicarbonate fell
    to 18.4 (pH 7.28) because unmeasured anions rose by 1 mmol/L in both groups
    during surgery, which the model omits.
    """
    def strong_ion_difference(state):
        return state.sodium + state.potassium - state.chloride - state.lactate

    changes = {}
    results = {}
    base = engine_factory(
        config=SimulationConfig(mode="steady_state", maintenance_fluid_ml_hr=0.0),
        sex="female", weight=65.0, height=165.0, age=58.0, start=True,
    )
    base.give_drug_bolus("rocuronium", 65.0)
    base.set_drug_rate("roc", 10.0)
    for fluid in ("saline", "crystalloid"):
        engine = copy.deepcopy(base)
        state = engine.state
        initial = state.albumin_g_l, state.hco3, strong_ion_difference(state), engine.hemo.hb_conc
        # Verify 10 min full-engine loading and ventilator wiring, then continue coupled subsystems to 120 min.
        for step_idx in range(60):
            engine.hemo.add_volume(10.0 * 30.0 * 65.0 / 3600.0, label=fluid)
            if step_idx % 3 == 0:
                settings = engine.vent.settings
                deadspace = engine.resp.vd_deadspace
                vt = deadspace + (settings.tv / 1000.0 - deadspace) * state.pa_co2 / 40.0
                engine.set_vent_settings(rr=settings.rr, vt=vt, peep=settings.peep, ie="1:2", mode="VCV")
            advance_time(engine, 10.0, dt=10.0, monitors=False)
        rr = engine.vent.settings.rr
        vt = engine.vent.settings.tv / 1000.0
        rs = engine.resp.state
        for step_idx in range(660):
            engine.hemo.add_volume(10.0 * 30.0 * 65.0 / 3600.0, label=fluid)
            rs = _step_engine_fluid_coupled(
                engine, 10.0, mech_rr=rr, mech_vt_l=vt,
                cp_prop=state.propofol_ce, cp_remi=state.remi_ce,
            )
            if step_idx % 3 == 0:
                deadspace = engine.resp.vd_deadspace
                vt = deadspace + (vt - deadspace) * rs.pa_co2 / 40.0
        albumin, hco3, sid, hb = initial
        na = engine.hemo.fluids.concentration("sodium")
        k = engine.hemo.fluids.arterial_potassium
        cl = engine.hemo.fluids.concentration("chloride")
        lac = engine.lactate.arterial_concentration
        end_sid = na + k - cl - lac
        assert rs.pa_co2 == pytest.approx(40.0, abs=0.5)
        assert 0.55 * albumin < engine.hemo.fluids.plasma_albumin_g_l < 0.8 * albumin
        assert engine.hemo.hb_conc / hb == pytest.approx(0.75, abs=0.04)
        changes[fluid] = rs.hco3 - hco3, end_sid - sid
        results[fluid] = (na, cl, rs.hco3, lac)
    s_na, s_cl, s_hco3, s_lac = results["saline"]
    _, r_cl, _, r_lac = results["crystalloid"]
    assert s_cl == pytest.approx(115.0, abs=2.0)
    assert changes["saline"][1] == pytest.approx(-9.0, abs=1.0)
    assert changes["saline"][0] == pytest.approx(19.3 - 23.9, abs=1.0)
    assert changes["crystalloid"][0] == pytest.approx(23.2 - 23.8, abs=1.0)
    assert s_na - s_cl - s_hco3 < 9.0
    assert r_lac == pytest.approx(2.0, abs=0.6)
    assert r_lac > s_lac + 0.5
    assert r_cl < s_cl - 7.0


@pytest.mark.invariant
def test_protein_and_water_follow_bleeding_leak_and_albumin_replacement(engine_factory):
    engine = engine_factory(start=True)
    hemo = engine.hemo
    fluids = hemo.fluids
    initial_protein = fluids.plasma_albumin_g + fluids.interstitial_albumin_g
    initial_water = fluids.ecf_l + fluids.icf_l + fluids.red_cells_l
    plasma_lost = 0.5 * (1.0 - hemo.get_hematocrit())
    hemo.add_volume(-500.0)
    assert fluids.plasma_albumin_g + fluids.interstitial_albumin_g == pytest.approx(
        initial_protein - 42.0 * plasma_lost,
    )
    remaining_protein = fluids.plasma_albumin_g + fluids.interstitial_albumin_g
    fluids.shift_water(-250.0, protein_fraction=1.0)
    fluids.shift_water(100.0)
    assert fluids.plasma_albumin_g + fluids.interstitial_albumin_g == pytest.approx(remaining_protein)
    fluids.infuse(250.0, 200.0, 0.0, "colloid")
    assert fluids.plasma_albumin_g + fluids.interstitial_albumin_g == pytest.approx(remaining_protein + 12.5)
    assert fluids.ecf_l + fluids.icf_l + fluids.red_cells_l == pytest.approx(initial_water - 0.5 + 0.25)


@pytest.mark.clinical
def test_rapid_transfusion_of_stored_blood_calcium_replacement_and_alkalosis(engine_factory, advance_time):
    """Ten 3-week-old units in 5 min carry potassium, citrate, acid, and CO2
    (Rabcuka 2025: pH 6.5 and CO2 13.0 kPa, supernatant potassium 38 mmol/L),
    followed by post-transfusion alkalosis as citrate is metabolized (Kahn 1979).
    """
    engine = engine_factory(
        config=SimulationConfig(mode="steady_state", maintenance_fluid_ml_hr=0.0, rng_seed=1), start=True,
    )
    engine.give_drug_bolus("rocuronium", 70.0)
    engine.set_drug_rate("roc", 10.0)
    initial = engine.draw_blood_gas()
    for _ in range(60):
        engine.hemo.add_volume(50.0, hematocrit=0.55, label="blood")
        advance_time(engine, 5.0, dt=5.0, monitors=False)
    transfused = engine.draw_blood_gas()
    assert transfused.potassium > initial.potassium + 0.5
    assert transfused.ionized_calcium < initial.ionized_calcium - 0.15
    assert transfused.base_excess < initial.base_excess - 2.0
    assert transfused.pa_co2 > initial.pa_co2 + 3.0

    # Branch before CaCl2 to verify 2.5 h post-transfusion metabolic alkalosis as citrate metabolizes.
    alkalosis = copy.deepcopy(engine)
    for _ in range(150):
        alkalosis.lactate.update_fluid_volume(
            alkalosis.hemo.fluids.lactate_volume_l, alkalosis.hemo.fluids.consume_lactate_loss_l(),
        )
        base_removed = alkalosis.lactate.step(
            60.0, 0.0, 1.0,
            infused_lactate_mmol=alkalosis.hemo.fluids.infused_l_lactate_mmol,
            temp_c=alkalosis.state.temp_c,
        )
        if base_removed != 0.0:
            alkalosis.resp.remove_buffer_base(base_removed)
        alkalosis.hemo.fluids.step(
            60.0, ph=alkalosis.state.ph, paco2=alkalosis.state.pa_co2,
            resting_paco2=alkalosis.resp.paco2_setpoint,
            renal_function=alkalosis.patient.renal_function,
            renal_perfusion=alkalosis.hemo.renal_perfusion,
            hepatic_function=alkalosis.patient.hepatic_function,
            oxygen_supply=1.0, epinephrine=0.0,
            lactate_acid_meq_l=alkalosis.lactate.total_organic_lactate_meq_l,
            temp_c=alkalosis.state.temp_c,
        )
    alkalosis.resp.sync_fluid_balance_now(
        alkalosis.hemo.hb_conc, alkalosis.hemo.get_hematocrit(), alkalosis.hemo.blood_volume,
    )
    advance_time(alkalosis, 240.0, dt=10.0, monitors=False)
    late = alkalosis.draw_blood_gas()
    assert late.base_excess > initial.base_excess + 1.5
    assert alkalosis.hemo.fluids.stored_rbc_acid_mmol < 2.0

    engine.give_calcium_chloride(1000.0)
    treated = engine.draw_blood_gas()
    assert treated.ionized_calcium > transfused.ionized_calcium + 0.2
    for dose in (0.0, -1.0, math.nan, math.inf, 10001.0):
        with pytest.raises(ValueError):
            engine.give_calcium_chloride(dose)


@pytest.mark.invariant
def test_renal_response_is_slow_and_requires_function_and_urine():
    outcomes = []
    for renal_function in (0.0, 1.0):
        fluids = FluidBalance(70.0, 4900.0, 1984.5)
        fluids.seed_base(700.0, 72.0, 50.0)
        for minute in range(360):
            if renal_function:
                volume = 70.0 * 0.5 / 60.0
                fluids.lose_urine(volume)
                fluids.shift_water(volume)
            fluids.step(
                60.0, ph=7.26, paco2=60.0, resting_paco2=40.0,
                renal_function=renal_function, renal_perfusion=1.0, hepatic_function=1.0,
                oxygen_supply=1.0, epinephrine=0.0,
            )
            if minute == 14:
                assert fluids.renal_base_meq / fluids.ecf_l < 0.1
        assert fluids.base_meq - 700.0 == pytest.approx(
            fluids.net_acid_excretion_mmol - fluids.fixed_acid_mmol, abs=1e-8,
        )
        outcomes.append(fluids)
    anuric, normal = outcomes
    assert anuric.net_acid_excretion_mmol == 0.0
    assert anuric.base_meq < 700.0
    assert 1.0 < normal.renal_base_meq / normal.ecf_l < 3.0
    assert normal.base_meq > 700.0
    # Compensation for hypercapnia lowers chloride as bicarbonate rises; urine alone does not.
    assert anuric.concentration("chloride") == pytest.approx(104.0)
    assert 104.0 - normal.concentration("chloride") == pytest.approx(
        normal.renal_base_meq / normal.ecf_l, rel=0.20,
    )


@pytest.mark.clinical
@pytest.mark.parametrize("target", [20.0, 80.0])
def test_engine_respiratory_buffering_keeps_base_excess_within_human_bands(engine_factory, advance_time, target):
    """Brackett 1965 and Arbus 1969 H+ bands, with the fluid and renal models active."""
    engine = engine_factory(
        config=SimulationConfig(mode="steady_state", maintenance_fluid_ml_hr=0.0), start=True,
    )
    engine.give_drug_bolus("rocuronium", 70.0)
    engine.set_drug_rate("roc", 10.0)
    state = engine.state
    initial_base_excess = state.base_excess
    settings = engine.vent.settings
    deadspace = engine.resp.vd_deadspace
    vt = deadspace + (settings.tv / 1000.0 - deadspace) * state.pa_co2 / target
    engine.set_vent_settings(rr=settings.rr, vt=vt, peep=settings.peep, ie="1:2", mode="VCV")
    # Verify 10 min full-engine ventilator buffering, then step coupled resp + hemo + fluids to 60 min.
    advance_time(engine, 600.0, dt=10.0, monitors=False)
    rs = engine.resp.state
    for _ in range(300):
        rs = _step_engine_fluid_coupled(
            engine, 10.0, mech_rr=settings.rr, mech_vt_l=vt,
            cp_prop=state.propofol_ce, cp_remi=state.remi_ce,
        )
    expected_hydrogen = 0.77 * rs.pa_co2 + 8.0 if target > 40.0 else 0.74 * rs.pa_co2 + 10.4
    assert 10.0**(9.0 - rs.ph) == pytest.approx(expected_hydrogen, abs=3.5 if target > 40.0 else 3.0)
    assert rs.base_excess == pytest.approx(initial_base_excess, abs=0.7)


@pytest.mark.clinical
def test_calcium_binding_follows_ph_and_citrate_and_deficits_persist():
    """Thode 1983 (pH-dependent ionized calcium log10 slope) and Bolan 2001 (citrate chelation
    during plateletpheresis): ionized calcium shifts with pH and citrate without rapid PTH replacement."""
    fluids = FluidBalance(70.0, 4900.0, 1984.5)
    acidemic = FluidBalance(70.0, 4900.0, 1984.5)
    ca0 = acidemic.amounts["calcium"]
    acidemic.step(
        1800.0, ph=7.10, paco2=80.0, resting_paco2=40.0, renal_function=1.0,
        renal_perfusion=1.0, hepatic_function=1.0, oxygen_supply=1.0, epinephrine=0.0,
    )
    assert acidemic.amounts["calcium"] == pytest.approx(ca0, abs=1e-9)
    baseline = fluids.ionized_calcium(7.4)
    alkalotic = fluids.ionized_calcium(7.6)
    assert baseline == pytest.approx(1.2, abs=1e-9)
    # Thode 1983 in vivo and in vitro log10 slopes were -0.17 and -0.22 per pH.
    slope = math.log10(alkalotic / baseline) / 0.2
    assert -0.26 < slope < -0.12
    assert fluids.ionized_calcium(7.2) > baseline > alkalotic
    # Bolan 2001 Fig. 2A: ionized calcium 1.272 - 0.251 x serum citrate during
    # plateletpheresis, while 90-min total calcium fell 3% (highest group mean citrate 1.9 mmol/L).
    total = fluids.amounts["calcium"]
    for citrate in (0.5, 1.0, 1.5, 2.0):
        fluids.citrate_mmol = citrate * fluids.citrate_volume_l
        fluids.amounts["calcium"] = total * (1.0 - 0.03 * citrate / 1.9)
        assert fluids.ionized_calcium(7.4) / baseline == pytest.approx(
            (1.272 - 0.251 * citrate) / 1.272, abs=0.03,
        )
    # Raised PTH did not restore total calcium within 90 min, so deficits are not replaced.
    depleted = fluids.amounts["calcium"]
    fluids.step(5400.0, ph=7.4, paco2=40.0, resting_paco2=40.0, renal_function=0.0, renal_perfusion=1.0,
                hepatic_function=1.0, oxygen_supply=1.0, epinephrine=0.0)
    assert fluids.amounts["calcium"] == depleted
    assert fluids.ionized_calcium(7.4) < baseline


@pytest.mark.clinical
def test_calcium_chloride_peaks_and_halves_as_in_parturients():
    """Ansari 2025: 1 g CaCl2 over 10 min after cesarean delivery raised ionized
    calcium by 0.39 mmol/L (0.38-0.42) at the end of infusion. Half the rise
    remained 29 min (23-40) after the start and 40% at 60 min in their model.
    """
    parturient = Patient(sex="female", weight=80.0, height=165.0, age=34.0, gestational_age_weeks=39.0)
    fluids = HemodynamicModel(parturient).fluids
    ph, paco2 = parturient.pregnancy.ph, parturient.pregnancy.paco2
    baseline = fluids.ionized_calcium(ph)
    rise = []
    for second in range(3600):
        if second < 600 and second % 10 == 0:
            fluids.give_calcium_chloride(1000.0 / 60.0 * 0.0068)
        fluids.step(
            1.0, ph=ph, paco2=paco2, resting_paco2=paco2, renal_function=1.0,
            renal_perfusion=1.0, hepatic_function=1.0, oxygen_supply=1.0, epinephrine=0.0,
        )
        rise.append(fluids.ionized_calcium(ph) - baseline)
    peak = max(rise)
    assert 585 <= rise.index(peak) < 600
    assert 0.38 <= peak <= 0.42
    half_minutes = next(t for t in range(600, 3600) if rise[t] <= peak / 2) / 60.0
    assert 23.0 < half_minutes < 40.0
    assert rise[-1] / peak == pytest.approx(0.40, abs=0.05)


@pytest.mark.invariant
def test_prolonged_capillary_leak_and_bleeding_preserve_plasma_volume(patient):
    model = HemodynamicModel(patient)
    model.anaphylaxis_severity = 1.0
    for _ in range(3600):
        model.step(1.0, 0.0, 0.0, 0.0, pit=-2.0, paco2=40.0, pao2=95.0)
    assert model.red_cell_volume_ml / model.blood_volume <= 0.7
    model.add_volume(-200.0)
    assert model.fluids.plasma_l > 0.0
    assert model.fluids.plasma_l == pytest.approx(
        (model.blood_volume - model.red_cell_volume_ml) / 1000.0, abs=1e-11,
    )


@pytest.mark.invariant
def test_same_packed_cell_unit_carries_same_base_into_different_recipients(engine_factory):
    gains = []
    for hb, hct in ((13.5, 0.405), (10.0, 0.4)):
        engine = engine_factory(baseline_hb=hb, baseline_hct=hct)
        before = engine.hemo.fluids.base_meq
        engine.hemo.add_volume(300.0, hematocrit=0.55, label="blood")
        gains.append(engine.hemo.fluids.base_meq - before)
    assert gains[0] == pytest.approx(gains[1], abs=1e-10)


@pytest.mark.invariant
def test_saline_loading_and_bleeding_preserve_carbon_and_charge(engine_factory):
    engine = engine_factory()
    model = engine.resp
    transport = model.gas_transport
    carbon, base = transport.co2_l, transport.base_meq
    engine.hemo.add_volume(1000.0, label="saline")
    model.update_fluid_balance(engine.hemo.hb_conc, engine.hemo.get_hematocrit(), engine.hemo.blood_volume)
    assert transport.co2_l == pytest.approx(carbon, abs=1e-10)
    assert transport.base_meq == pytest.approx(base, abs=1e-10)
    blood_carbon = sum(v * c for v, c in zip(transport.volumes, transport.co2, strict=True))
    lost_fraction = 0.4 / sum(transport.volumes)
    engine.hemo.add_volume(-400.0)
    model.update_fluid_balance(engine.hemo.hb_conc, engine.hemo.get_hematocrit(), engine.hemo.blood_volume)
    assert transport.co2_l == pytest.approx(carbon - lost_fraction * blood_carbon * 0.022414, abs=1e-10)
    assert transport.base_meq == pytest.approx(engine.hemo.fluids.base_meq, abs=1e-10)

    batched = engine_factory()
    flushed = copy.deepcopy(batched)
    batched.hemo.add_volume(2000.0, label="saline")
    batched.hemo.add_volume(-1500.0)
    batched.resp.update_fluid_balance(batched.hemo.hb_conc, batched.hemo.get_hematocrit(), batched.hemo.blood_volume)
    flushed.hemo.add_volume(2000.0, label="saline")
    flushed.resp.update_fluid_balance(flushed.hemo.hb_conc, flushed.hemo.get_hematocrit(), flushed.hemo.blood_volume)
    flushed.hemo.add_volume(-1500.0)
    flushed.resp.update_fluid_balance(flushed.hemo.hb_conc, flushed.hemo.get_hematocrit(), flushed.hemo.blood_volume)
    assert batched.resp.gas_transport.oxygen_l == pytest.approx(flushed.resp.gas_transport.oxygen_l, abs=1e-10)
    assert batched.resp.gas_transport.co2_l == pytest.approx(flushed.resp.gas_transport.co2_l, abs=1e-10)
    assert batched.resp.gas_transport.base_meq == pytest.approx(flushed.resp.gas_transport.base_meq, abs=1e-10)


@pytest.mark.clinical
def test_calcium_inotropy_and_citrate_hypotension_reversal(engine_factory, advance_time):
    """CaCl2 raises SV and CO without vasoconstriction (normocalcemic halothane volunteers
    in Denlinger 1975; dialysis patients varying ionized calcium in Lang 1988) and reverses
    citrate-induced hypocalcemic hypotension.
    """
    ca = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    citrate = copy.deepcopy(ca)
    co0, sv0, svr0 = ca.state.co, ca.state.sv, ca.state.svr
    ca.give_calcium_chloride(500.0)
    advance_time(ca, 60.0, dt=1.0, monitors=False)
    assert ca.state.co > 1.09 * co0 and ca.state.sv > 1.12 * sv0
    assert ca.state.svr <= 1.02 * svr0

    base_map = citrate.state.map
    citrate.hemo.fluids.citrate_mmol = 3.5 * citrate.hemo.fluids.citrate_volume_l
    advance_time(citrate, 60.0, dt=1.0, monitors=False)
    hypoca_map = citrate.state.map
    assert citrate.state.ionized_calcium < 0.75 and hypoca_map < 0.75 * base_map
    citrate.give_calcium_chloride(1500.0)
    advance_time(citrate, 60.0, dt=1.0, monitors=False)
    assert citrate.state.ionized_calcium > 1.10 and citrate.state.map > hypoca_map + 20.0


def test_calcium_antagonizes_hyperkalemic_conduction_block(engine_factory, advance_time):
    """IV CaCl2 antagonizes hyperkalemic myocardial conduction block and restores HR."""
    hyperk = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    hyperk.hemo.fluids.amounts["potassium"] = 7.4 * hyperk.hemo.fluids.ecf_l
    advance_time(hyperk, 1.0, dt=1.0, monitors=False)
    slowed_hr = hyperk.state.hr
    assert hyperk.hemo.hyperkalemia_block > 0.25
    hyperk.give_calcium_chloride(2000.0)
    advance_time(hyperk, 30.0, dt=1.0, monitors=False)
    assert hyperk.hemo.hyperkalemia_block < 0.05 and hyperk.state.hr > slowed_hr + 8.0


def test_unresuscitated_hemorrhage_recruits_transcapillary_refill_with_hemodilution(patient):
    """Unresuscitated hemorrhage recruits transcapillary interstitial refill and dilutes Hb."""
    base = HemodynamicModel(patient)
    bleed = HemodynamicModel(patient, replace(base.config, uop_ml_kg_hr=0.0))
    bleed.initialize_steady_state(3.5, 3.6, 0.0)
    bleed.add_volume(-1000.0)
    bv_after, hb_after = bleed.blood_volume, bleed.hb_conc
    for _ in range(360):
        bleed.step(5.0, 3.5, 3.6, 0.0, -1.4, 40.0, 95.0)
    assert bleed.blood_volume > bv_after + 60.0
    assert bleed.hb_conc < hb_after - 0.15


@pytest.mark.invariant
def test_reversible_protein_free_water_shift_and_calcium_chloride_acid_load(patient):
    """Reversing a protein-free water shift restores baseline plasma albumin,
    and exogenous CaCl2 clearance lowers strong-ion base_meq.
    """
    hemo = HemodynamicModel(patient)
    fluids = hemo.fluids
    RespiratoryModel(patient).attach_fluid_balance(fluids, hemo.config.donor_mchc_g_dl)
    albumin_0 = fluids.plasma_buffers.albumin_g_l
    fluids.shift_water(-1000.0, protein_fraction=0.0)
    fluids.shift_water(1000.0, protein_fraction=0.0)
    assert fluids.plasma_buffers.albumin_g_l == pytest.approx(albumin_0, abs=1e-9)

    base_0 = fluids.base_meq
    fluids.give_calcium_chloride(2000.0 * 0.0068)
    unmixed_0 = fluids.calcium_unmixed_mmol
    exo_0 = fluids.exogenous_calcium_mmol
    fluids.bleed(1000.0, hematocrit=0.40)
    assert fluids.calcium_unmixed_mmol < unmixed_0 * 0.92
    assert fluids.exogenous_calcium_mmol < exo_0
    for _ in range(60):
        fluids.lose_urine(0.2)
        fluids.step(
            10.0, ph=7.4, paco2=40.0, resting_paco2=40.0, renal_function=1.0,
            renal_perfusion=1.0, hepatic_function=1.0, oxygen_supply=1.0, epinephrine=0.0,
        )
    assert fluids.base_meq < base_0 - 1.0


@pytest.mark.invariant
def test_rapid_saline_resuscitation_lowers_ph_monotonically(engine_factory, advance_time):
    """Rapid 0.9% saline lowers pH monotonically without transient alkalemia."""
    saline = engine_factory(
        config=SimulationConfig(mode="steady_state", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True,
    )
    bleed = copy.deepcopy(saline)
    ph_0 = saline.state.ph
    saline.hemo.add_volume(2000.0, label="saline")
    advance_time(saline, 1.0, dt=1.0, monitors=False)
    ph_step1 = saline.state.ph
    advance_time(saline, 60.0, dt=1.0, monitors=False)
    assert saline.state.ph < ph_0 - 0.02
    assert saline.state.ph <= ph_step1 <= ph_0

    bleed.hemo.add_volume(-2200.0)
    bleed.hemo.add_volume(2500.0, label="saline")
    advance_time(bleed, 60.0, dt=1.0, monitors=False)
    assert math.isfinite(bleed.state.ph) and 7.05 < bleed.state.ph < ph_0


@pytest.mark.invariant
def test_lipid_emulsion_free_water_distributes_across_tbw(engine_factory, advance_time):
    """20% lipid emulsion distributes its free water across total body water without severe hyponatremia or excess third-spacing."""
    lipid = engine_factory(
        config=SimulationConfig(mode="steady_state", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True,
    )
    na_0 = lipid.state.sodium
    lipid.give_lipid_emulsion(105.0)
    lipid.set_lipid_infusion(17.5)
    advance_time(lipid, 180.0, dt=2.0, monitors=False)
    assert lipid.state.fluid_in_ml > 140.0
    assert lipid.state.sodium == pytest.approx(na_0, abs=0.7)
    assert lipid.hemo.total_third_space_ml < 30.0


@pytest.mark.invariant
def test_crystalloid_third_space_refill_protein_free_and_zero_flow_k21_halt(patient):
    """Crystalloid third-space refill remains protein-free and k21 return halts at zero circulation."""
    cryst_hemo = HemodynamicModel(patient)
    alb_total_0 = cryst_hemo.fluids.plasma_albumin_g + cryst_hemo.fluids.interstitial_albumin_g
    cryst_hemo.add_volume(2000.0, label="crystalloid")
    for _ in range(60):
        cryst_hemo.step(10.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
    assert cryst_hemo.fluids.plasma_albumin_g + cryst_hemo.fluids.interstitial_albumin_g == pytest.approx(
        alb_total_0, abs=1e-6
    )

    ck = CrystalloidKinetics(central_ml=0.0, interstitial_ml=500.0)
    ck.step(60.0, 0.0, 40.0, 1.0, 1000.0, circulation=0.0)
    assert ck.central_ml == 0.0 and ck.interstitial_ml == pytest.approx(500.0)


@pytest.mark.clinical
def test_citrate_clearance_and_massive_transfusion_calcium_and_acid_base_rebound(engine_factory, advance_time):
    """Kramer 2003 and Kahn 1979: hepatic impairment slows citrate clearance (~48% of control),
    and during normovolemic massive transfusion ionized calcium reaches its nadir at peak
    transfusion rate and rebounds partially as transfusion slows and citrate yields bicarbonate.
    """
    outcomes = {}
    for label, hep in (("control", 1.0), ("cirrhotic", 0.31)):
        fine = FluidBalance(72.0, 5040.0, 2000.0)
        coarse = FluidBalance(72.0, 5040.0, 2000.0)
        infused_mmol = 0.5 * 72.0 * 2.0
        for fb, dt_s, n_steps in ((fine, 2.0, 3600), (coarse, 60.0, 120)):
            cit_per_step = (0.5 * 72.0 / 3600.0) * dt_s
            for _ in range(n_steps):
                fb.citrate_mmol += cit_per_step
                fb.step(
                    dt_s, ph=7.42, paco2=40.0, resting_paco2=40.0, renal_function=1.0,
                    renal_perfusion=1.0, hepatic_function=hep, oxygen_supply=1.0, epinephrine=0.0,
                )
        cmax_fine = fine.citrate_mmol / fine.citrate_volume_l
        cmax_coarse = coarse.citrate_mmol / coarse.citrate_volume_l
        assert cmax_fine == pytest.approx(cmax_coarse, abs=0.015)
        outcomes[label] = (cmax_fine, fine.citrate_mmol / infused_mmol, fine.base_meq)
    assert 0.70 < outcomes["control"][0] < 1.05
    assert outcomes["cirrhotic"][0] > 1.5 * outcomes["control"][0]
    assert outcomes["cirrhotic"][1] > 1.5 * outcomes["control"][1]
    assert outcomes["control"][2] > outcomes["cirrhotic"][2] + 30.0

    # Kahn 1979 pattern: rapid normovolemic replacement (60 mL/kg/h for 45 min, ~3.15 L)
    # followed by 45 min after transfusion ends at controlled normocapnia without CaCl2.
    engine = engine_factory(
        config=SimulationConfig(mode="steady_state", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        age=52.0, weight=70.0, height=170.0, sex="male", baseline_hb=12.5, start=True,
    )
    base_ica = engine.state.ionized_calcium
    rate_ml_step = 10.0 * 60.0 * 70.0 / 3600.0
    # 5 min full-engine transfusion wiring, 38 min direct tail, then 2 min full-engine equilibration.
    for _ in range(30):
        engine.hemo.add_volume(-rate_ml_step)
        engine.hemo.add_volume(rate_ml_step, hematocrit=0.55, label="blood")
        advance_time(engine, 10.0, dt=10.0, monitors=False)
    for _ in range(228):
        engine.hemo.add_volume(-rate_ml_step)
        engine.hemo.add_volume(rate_ml_step, hematocrit=0.55, label="blood")
        _step_engine_fluid_normocapnic(
            engine, 10.0, cp_prop=engine.state.propofol_ce, cp_remi=engine.state.remi_ce,
        )
    engine.resp.sync_fluid_balance_now(engine.hemo.hb_conc, engine.hemo.get_hematocrit(), engine.hemo.blood_volume)
    for idx in range(12):
        engine.hemo.add_volume(-rate_ml_step)
        engine.hemo.add_volume(rate_ml_step, hematocrit=0.55, label="blood")
        if idx % 2 == 0:
            settings = engine.vent.settings
            deadspace = engine.resp.vd_deadspace
            vt = deadspace + (settings.tv / 1000.0 - deadspace) * engine.state.pa_co2 / 40.0
            engine.set_vent_settings(rr=settings.rr, vt=vt, peep=settings.peep, ie="1:2", mode="VCV")
        advance_time(engine, 10.0, dt=10.0, monitors=False)
    peak_cit = engine.hemo.fluids.citrate_mmol / engine.hemo.fluids.citrate_volume_l
    peak_ica = engine.state.ionized_calcium
    peak_be = engine.state.base_excess

    # 43 min direct post-transfusion clearance, then 2 min full-engine equilibration.
    for _ in range(258):
        _step_engine_fluid_normocapnic(
            engine, 10.0, cp_prop=engine.state.propofol_ce, cp_remi=engine.state.remi_ce,
        )
    engine.resp.sync_fluid_balance_now(engine.hemo.hb_conc, engine.hemo.get_hematocrit(), engine.hemo.blood_volume)
    for idx in range(12):
        if idx % 2 == 0:
            settings = engine.vent.settings
            deadspace = engine.resp.vd_deadspace
            vt = deadspace + (settings.tv / 1000.0 - deadspace) * engine.state.pa_co2 / 40.0
            engine.set_vent_settings(rr=settings.rr, vt=vt, peep=settings.peep, ie="1:2", mode="VCV")
        advance_time(engine, 10.0, dt=10.0, monitors=False)
    end_cit = engine.hemo.fluids.citrate_mmol / engine.hemo.fluids.citrate_volume_l
    assert 0.25 < peak_cit < 0.55 and end_cit < 0.30 * peak_cit
    assert peak_ica < base_ica - 0.15
    assert peak_ica + 0.02 < engine.state.ionized_calcium < base_ica - 0.05
    assert engine.state.base_excess > peak_be + 0.6


@pytest.mark.clinical
def test_intraoperative_crystalloid_loading_matches_ewaldsson_hahn_dilution_and_urine():
    """Ewaldsson and Hahn 2005: 25 mL/kg acetated Ringer's over 30 min under isoflurane or propofol
    (replayed with balanced crystalloid and sevoflurane/propofol) expands plasma ~30% at 30 min
    and ~15-20% at 150 min, with ~7-11% urinary excretion and similar extravascular retention across anesthetics.
    """
    results = {}
    for mode, age, weight in (("volatile", 50.0, 68.5), ("propofol", 57.0, 68.7)):
        patient = Patient(sex="female", age=age, weight=weight, height=167.4, baseline_hb=12.8)
        hemo = HemodynamicModel(patient)
        resp = RespiratoryModel(patient)
        resp.attach_fluid_balance(hemo.fluids, hemo.config.donor_mchc_g_dl)
        resp.baseline_co_l_min = hemo.base_co_l_min
        lactate = LactateModel(patient.weight, patient.hepatic_function)
        cp_prop = 0.0 if mode == "volatile" else 3.2
        mac_sevo = 0.95 if mode == "volatile" else 0.0
        hemo.initialize_steady_state(
            cp_prop, 2.0, 0.0, mac_sevo=mac_sevo, remifentanil_cp=0.0, pit=-1.4, peep_cmH2O=0.0
        )

        def step_coupled(dt_s: float, cp_opioid: float, *, hemo=hemo, resp=resp, lactate=lactate,
                         cp_prop=cp_prop, mac_sevo=mac_sevo) -> None:
            resp_state = resp.step(
                dt_s, cp_prop, cp_opioid, ce_roc=10.0, fio2=0.55,
                mech_rr=12.0, mech_vt_l=0.45, measured_breaths=True,
                unconscious=1.0, cardiac_output=hemo.state.co,
                hb_g_dl=hemo.hb_conc, blood_volume_ml=hemo.blood_volume,
            )
            lactate.update_fluid_volume(hemo.fluids.lactate_volume_l, hemo.fluids.consume_lactate_loss_l())
            base_removed = lactate.step(
                dt_s, resp.oxygen_deficit_l, resp.oxygen_supply_fraction,
                infused_lactate_mmol=hemo.fluids.infused_l_lactate_mmol,
            )
            resp.oxygen_deficit_l = 0.0
            if base_removed != 0.0:
                resp.remove_buffer_base(base_removed)
            hemo.step(
                dt_s, cp_prop, cp_opioid, 0.0, -1.4, resp_state.pa_co2, resp_state.p_arterial_o2,
                mac_sevo=mac_sevo, remifentanil_cp=0.0, peep_cmH2O=0.0, ph=resp_state.ph,
            )
            hemo.fluids.step(
                dt_s, ph=resp_state.ph, paco2=resp_state.pa_co2, resting_paco2=resp.paco2_setpoint,
                renal_function=1.0, renal_perfusion=hemo.renal_perfusion, hepatic_function=1.0,
                oxygen_supply=resp.oxygen_supply_fraction, epinephrine=0.0,
            )

        for _ in range(60):
            step_coupled(10.0, 2.0)
        uop_0 = hemo.total_urine_out_ml
        pv_0 = hemo.fluids.plasma_l
        seq_0 = hemo.total_third_space_ml
        na_0 = hemo.fluids.concentration("sodium")
        infused = 25.0 * weight
        dil_30 = 0.0
        dt = 10.0
        for step_idx in range(round(9000 / dt)):
            cp_opioid = 2.5 if step_idx * dt in range(1800, 3600) or step_idx * dt in range(4500, 6300) else 1.5
            if step_idx * dt < 1800:
                hemo.add_volume(dt * infused / 1800.0, label="crystalloid")
            hemo.add_volume(-dt * 100.0 / 9000.0)
            step_coupled(dt, cp_opioid)
            if (step_idx + 1) * dt == 1800:
                dil_30 = (hemo.fluids.plasma_l - pv_0) / pv_0
        dil_150 = (hemo.fluids.plasma_l - pv_0) / pv_0
        uop_150 = hemo.total_urine_out_ml - uop_0
        seq_150 = hemo.total_third_space_ml - seq_0
        assert 0.25 < dil_30 < 0.38
        assert 0.12 < dil_150 < 0.22
        assert 0.06 * infused < uop_150 < 0.13 * infused
        assert hemo.fluids.concentration("sodium") == pytest.approx(na_0, abs=1.5)
        results[mode] = (uop_150, seq_150)
    assert results["volatile"][0] == pytest.approx(results["propofol"][0], abs=40.0)
    assert results["volatile"][1] == pytest.approx(results["propofol"][1], abs=45.0)


@pytest.mark.invariant
def test_severe_acidosis_base_partition_and_transfusion_compartment_electroneutrality(engine_factory, advance_time):
    """Severe metabolic base loss partitions across blood and interstitial ECF without
    pH bracket clipping, and packed RBC arrival keeps blood base electroneutral before redistribution.
    """
    acid = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    prbc = copy.deepcopy(acid)
    transport = acid.resp.gas_transport
    blood_base_0 = transport.base_meq
    interstitial_base_0 = transport.extracellular_base
    acid.resp.remove_buffer_base(450.0)
    acid.set_fgf(10.0, 0.0)
    advance_time(acid, 30.0, dt=1.0, monitors=False)
    assert 6.5 < acid.state.ph < 7.05
    assert transport.base_meq < blood_base_0 - 50.0
    assert transport.extracellular_base < interstitial_base_0 - 200.0

    ph_before = prbc.state.ph
    prbc.hemo.add_volume(600.0, hematocrit=0.60, label="blood")
    advance_time(prbc, 0.1, dt=0.1, monitors=False)
    assert ph_before - 0.25 < prbc.state.ph < ph_before - 0.02

    acid.set_vent_settings(rr=24, vt=0.65, peep=5.0, ie="1:2", mode="VCV")
    for _ in range(40):
        acid.resp.remove_buffer_base(40.0)
        advance_time(acid, 1.0, dt=1.0, monitors=False)
    assert 5.0 <= acid.state.ph < 5.5
    debt_before = acid.resp._unbuffered_acid_meq
    assert debt_before > 50.0
    acid.resp.remove_buffer_base(-50.0)
    assert acid.resp._unbuffered_acid_meq == pytest.approx(debt_before - 50.0, abs=1e-6)


@pytest.mark.invariant
def test_arrest_gates_calcium_delivery_and_aerobic_anion_clearance():
    """Zero circulation buffers IV calcium until flow returns, and zero O2 halts citrate and D-lactate clearance."""
    fb = FluidBalance(70.0, 5000.0, 2000.0)
    fb.citrate_mmol = 10.0
    fb.d_lactate_mmol = 10.0
    ca_0 = fb.ionized_calcium(7.4)
    fb.give_calcium_chloride(6.8, circulation=0.0)
    fb.step(
        30.0, ph=7.4, paco2=40.0, resting_paco2=40.0, renal_function=1.0,
        renal_perfusion=0.0, hepatic_function=1.0, oxygen_supply=0.0,
        epinephrine=0.0, circulation=0.0,
    )
    assert fb.ionized_calcium(7.4) == pytest.approx(ca_0, abs=1e-6)
    assert fb.pending_calcium_mmol == pytest.approx(6.8)
    assert fb.citrate_mmol == pytest.approx(10.0) and fb.d_lactate_mmol == pytest.approx(10.0)

    fb.step(
        30.0, ph=7.4, paco2=40.0, resting_paco2=40.0, renal_function=1.0,
        renal_perfusion=0.5, hepatic_function=1.0, oxygen_supply=0.5,
        epinephrine=0.0, circulation=0.5,
    )
    assert fb.ionized_calcium(7.4) > ca_0 + 0.1 and fb.pending_calcium_mmol < 1.0
    assert fb.citrate_mmol < 10.0 and fb.d_lactate_mmol < 10.0


@pytest.mark.clinical
@pytest.mark.invariant
def test_severe_hypertension_caps_crystalloid_k10_urine_rate():
    """Severe hypertension caps Hahn 2017 crystalloid k10 urinary elimination rate."""
    ck = CrystalloidKinetics(central_ml=1000.0, interstitial_ml=0.0)
    _, urine_220, _ = ck.step(60.0, 220.0, 40.0, 1.0, 1000.0)
    ck_105 = CrystalloidKinetics(central_ml=1000.0, interstitial_ml=0.0)
    _, urine_105, _ = ck_105.step(60.0, 105.0, 40.0, 1.0, 1000.0)
    ck_high_scale = CrystalloidKinetics(central_ml=1000.0, interstitial_ml=0.0)
    _, urine_high_scale, _ = ck_high_scale.step(60.0, 220.0, 40.0, 5.0, 1000.0)
    assert ck.central_ml > 50.0
    assert urine_220 > 0.0
    assert urine_220 == pytest.approx(urine_105, rel=1e-9)
    assert urine_220 < 30.0
    assert urine_220 <= urine_high_scale < 30.0


@pytest.mark.invariant
def test_acidemia_does_not_mask_hyperkalemia_membrane_block(engine_factory):
    """Acidemia dissociates calcium without stabilizing membranes against K+, and low-flow
    arterial_ionized_calcium stays pH-consistent without inflating the resting-pH membrane threshold."""
    base = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    acidemic = copy.deepcopy(base)

    for eng in (base, acidemic):
        eng.hemo.fluids.amounts["potassium"] = 7.4 * eng.hemo.fluids.ecf_l

    base.hemo.step(1.0, 0.0, 0.0, 0.0, pit=-1.4, paco2=40.0, pao2=95.0, ph=7.40, ph_37=7.40)
    acidemic.hemo.step(1.0, 0.0, 0.0, 0.0, pit=-1.4, paco2=95.0, pao2=95.0, ph=6.95, ph_37=6.95)
    assert acidemic.hemo.fluids.ionized_calcium(6.95) > base.hemo.fluids.ionized_calcium(7.40) + 0.15
    assert base.hemo.hyperkalemia_block > 0.15
    assert acidemic.hemo.hyperkalemia_block >= base.hemo.hyperkalemia_block - 1e-6

    # Low-flow acidemia does not inflate resting-pH arterial iCa used for hyperkalemia membrane threshold.
    fb_low = FluidBalance(70.0, 4900.0, 1984.5)
    fb_low.sync_circulation(0.15, ph=7.05)
    assert fb_low.arterial_ionized_calcium(7.05) > fb_low.arterial_ionized_calcium(fb_low.resting_ph) + 0.10
    assert fb_low.arterial_ionized_calcium(fb_low.resting_ph) == pytest.approx(fb_low.calcium_set_point, abs=0.05)

    fb_step = FluidBalance(70.0, 4900.0, 1984.5)
    fb_step.sync_circulation(0.25, ph=7.40)
    fb_step.step(
        1.0, ph=7.10, paco2=40.0, resting_paco2=40.0,
        renal_function=1.0, renal_perfusion=1.0, hepatic_function=1.0,
        oxygen_supply=1.0, epinephrine=0.0,
    )
    assert fb_step.arterial_ionized_calcium(7.35) == pytest.approx(fb_step.ionized_calcium(7.35), abs=0.02)


def test_low_flow_high_mcfp_crystalloid_extravasation_and_prbc_supernatant(patient):
    """Elevated venous hydrostatic pressure extravasates crystalloid in low flow; PRBC supernatant equilibrates."""
    kinetics = CrystalloidKinetics()
    kinetics.infuse(1000.0, saline=False)
    dv, urine, seq = kinetics.step(
        60.0, map_mmHg=15.0, age=40.0, elimination_scale=1.0,
        available_ml=500.0, circulation=0.0, mcfp_mmHg=16.0,
    )
    assert dv < -5.0 and kinetics.interstitial_ml > 5.0 and urine == 0.0 and seq == 0.0

    hemo = HemodynamicModel(patient)
    hemo.initialize_steady_state(0.0, 0.0, 0.0)
    rbc0 = hemo.red_cell_volume_ml
    hemo.add_volume(1000.0, hematocrit=0.55, label="blood")
    assert hemo.red_cell_volume_ml == rbc0 + 550.0
    assert hemo.crystalloid.central_ml > 400.0
    for _ in range(300):
        hemo.step(1.0, 0.0, 0.0, 0.0, pit=-1.4, paco2=40.0, pao2=95.0)
    assert hemo.red_cell_volume_ml == rbc0 + 550.0
    assert hemo.crystalloid.interstitial_ml > 50.0


def test_calcium_chloride_standard_iv_pushes_peak_smoothly(engine_factory, advance_time):
    """Standard 1 g and 2 g CaCl2 IV pushes peak within physiological ionized calcium bands."""
    e1 = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    e2 = copy.deepcopy(e1)
    ica0 = e1.state.ionized_calcium
    e1.give_calcium_chloride(1000.0)
    e2.give_calcium_chloride(2000.0)
    peak1 = ica0
    peak2 = ica0
    for _ in range(300):
        advance_time(e1, 1.0, dt=1.0, monitors=False)
        advance_time(e2, 1.0, dt=1.0, monitors=False)
        peak1 = max(peak1, e1.state.ionized_calcium)
        peak2 = max(peak2, e2.state.ionized_calcium)
    assert 0.35 < peak1 - ica0 < 0.70
    assert 0.75 < peak2 - ica0 < 1.30
    assert peak2 > peak1 + 0.35


def test_mh_rhabdomyolysis_potassium_elevation_persists_after_resolution():
    """MH rhabdomyolysis elevates plasma K+ and persists after MH activity resolves."""
    mh = FluidBalance(70.0, 4900.0, 1984.5)
    k0 = mh.concentration("potassium")
    for _ in range(30):
        mh.step(
            60.0, ph=7.4, paco2=40.0, resting_paco2=40.0, renal_function=1.0,
            renal_perfusion=1.0, hepatic_function=1.0, oxygen_supply=1.0,
            epinephrine=0.0, mh_severity=0.9,
        )
    assert mh.concentration("potassium") > k0 + 1.0
    for _ in range(10):
        mh.step(
            60.0, ph=7.4, paco2=40.0, resting_paco2=40.0, renal_function=1.0,
            renal_perfusion=1.0, hepatic_function=1.0, oxygen_supply=1.0,
            epinephrine=0.0, mh_severity=0.0,
        )
    assert mh.concentration("potassium") > k0 + 0.8


@pytest.mark.parametrize(
    ("ph", "oxygen_supply", "direction", "min_delta"),
    [
        pytest.param(7.20, 1.0, 1, 0.25, id="acidemia"),
        pytest.param(7.60, 1.0, -1, 0.20, id="alkalemia"),
        pytest.param(7.40, 0.15, 1, 0.40, id="hypoxia"),
    ],
)
def test_acid_base_and_hypoxia_potassium_shifts(ph, oxygen_supply, direction, min_delta):
    """Acidemia and hypoxia shift K+ out of cells while alkalemia drives K+ intracellularly."""
    fb = FluidBalance(70.0, 4900.0, 1984.5)
    k0 = fb.concentration("potassium")
    fb.step(
        1800.0, ph=ph, paco2=40.0, resting_paco2=40.0, renal_function=0.0,
        renal_perfusion=1.0, hepatic_function=1.0, oxygen_supply=oxygen_supply, epinephrine=0.0,
    )
    assert direction * (fb.concentration("potassium") - k0) > min_delta


def test_labetalol_blunts_epinephrine_hypokalemia_and_lactate(engine_factory, advance_time):
    """Non-selective beta-2 blockade (labetalol) should attenuate epinephrine K+ and lactate shifts."""
    ctrl = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    blocked = copy.deepcopy(ctrl)

    blocked.give_drug_bolus("labetalol", 40.0)
    advance_time(ctrl, 60.0, dt=5.0, monitors=False)
    advance_time(blocked, 60.0, dt=5.0, monitors=False)

    k0_ctrl, lac0_ctrl = ctrl.state.potassium, ctrl.state.lactate
    k0_blk, lac0_blk = blocked.state.potassium, blocked.state.lactate

    ctrl.set_drug_rate("epi", 10.0)
    blocked.set_drug_rate("epi", 10.0)
    advance_time(ctrl, 600.0, dt=5.0, monitors=False)
    advance_time(blocked, 600.0, dt=5.0, monitors=False)

    ctrl_k_drop = k0_ctrl - ctrl.state.potassium
    blk_k_drop = k0_blk - blocked.state.potassium
    ctrl_lac_rise = ctrl.state.lactate - lac0_ctrl
    blk_lac_rise = blocked.state.lactate - lac0_blk

    assert ctrl_k_drop > 0.25
    assert blk_k_drop < 0.55 * ctrl_k_drop
    assert ctrl_lac_rise > 0.6
    assert blk_lac_rise < 0.55 * ctrl_lac_rise


def test_lactated_ringers_oxidation_preserves_paco2_vs_saline(engine_factory, advance_time):
    """Exogenous lactate oxidation adds metabolic CO2 rather than scavenging endogenous CO2."""
    lr = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    lr.give_drug_bolus("rocuronium", 70.0)
    lr.set_drug_rate("roc", 10.0)
    lr.fluid_infusion_rate_ml_min = 150.0
    ns = copy.deepcopy(lr)
    lr.give_fluid(3000.0)
    ns.give_saline(3000.0)
    advance_time(lr, 1800.0, dt=10.0, monitors=False)
    advance_time(ns, 1800.0, dt=10.0, monitors=False)
    assert lr.state.pa_co2 > ns.state.pa_co2 + 0.3


@pytest.mark.clinical
def test_volume_expansion_drives_natriuresis_while_hyponatremia_suppresses_it(patient):
    """Crystalloid volume expansion increases urinary sodium excretion (Reid 2003; Chowdhury 2012),
    while hyponatremia (Na < 138 mEq/L) suppresses natriuresis to excrete dilute free water."""
    rest = HemodynamicModel(patient)
    expanded = copy.deepcopy(rest)
    na0_rest = rest.fluids.amounts["sodium"]
    na0_exp = expanded.fluids.amounts["sodium"]
    expanded.add_volume(2000.0, label="crystalloid")
    for _ in range(10800):
        for hm in (rest, expanded):
            hm.step(1.0, 0.0, 0.0, 0.0, -1.4, 40.0, 95.0)
            hm.fluids.step(
                1.0, ph=7.40, paco2=40.0, resting_paco2=40.0,
                renal_function=1.0, renal_perfusion=hm.renal_perfusion, hepatic_function=1.0,
                oxygen_supply=1.0, epinephrine=0.0,
            )
    na_excr_rest = na0_rest - rest.fluids.amounts["sodium"]
    na_excr_exp = na0_exp + 2.0 * 130.0 - expanded.fluids.amounts["sodium"]
    assert na_excr_exp > na_excr_rest + 35.0

    # Hyponatremic free-water load (Na < 138) suppresses natriuresis vs normonatremic expansion.
    hypona = FluidBalance(70.0, 4900.0, 1984.5)
    hypona.amounts["sodium"] = 128.0 * hypona.ecf_l
    na_before = hypona.amounts["sodium"]
    hypona.lose_urine(500.0)
    hypona.step(
        60.0, ph=7.40, paco2=40.0, resting_paco2=40.0,
        renal_function=1.0, renal_perfusion=1.0, hepatic_function=1.0,
        oxygen_supply=1.0, epinephrine=0.0,
    )
    na_lost = na_before - hypona.amounts["sodium"]
    assert na_lost / 0.5 < 45.0  # Dilute free-water urine (< 45 mEq/L Na)


@pytest.mark.clinical
def test_succinylcholine_potassium_efflux_peaks_within_five_minutes(engine_factory, advance_time):
    """Succinylcholine produces a potassium rise peaking in 2-5 min (typically ~0.5 mEq/L in Martyn and Richtsfeld 2006; bounded to +0.3 to +0.85 mEq/L here)."""
    sux = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    k0 = sux.state.potassium
    sux.give_drug_bolus("succinylcholine", 105.0)
    peak_k, peak_t = k0, 0.0
    for _ in range(210):
        advance_time(sux, 2.0, dt=2.0, monitors=False)
        if sux.state.potassium > peak_k:
            peak_k, peak_t = sux.state.potassium, sux.state.time
    assert 0.30 < peak_k - k0 < 0.85
    assert 90.0 <= peak_t <= 330.0


def test_lactic_acidosis_keeps_direct_potassium_shift_minimal(engine_factory, advance_time):
    """Pure lactic acidosis keeps direct potassium shift minimal."""
    lac = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    k0 = lac.state.potassium
    lac_add = 12.0 * lac.lactate.volume_l
    lac.lactate.endogenous_mmol += lac_add
    lac.resp.remove_buffer_base(lac_add)
    advance_time(lac, 120.0, dt=1.0, monitors=False)
    assert lac.state.ph < 7.25
    assert abs(lac.state.potassium - k0) < 0.25


@pytest.mark.invariant
def test_obesity_scales_lactate_and_citrate_pools_by_lean_mass(engine_factory):
    """Obesity scales lactate and citrate distribution volumes by lean body mass rather than total weight."""
    lean = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), weight=70.0, height=185.0)
    obese = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), weight=200.0, height=185.0)
    assert lean.lactate.volume_l * 1.2 < obese.lactate.volume_l < lean.lactate.volume_l * 2.3
    assert lean.hemo.fluids.citrate_volume_l * 1.2 < obese.hemo.fluids.citrate_volume_l < lean.hemo.fluids.citrate_volume_l * 2.3


@pytest.mark.clinical
def test_ffp_and_platelets_deliver_greater_citrate_hypocalcemia_than_prbc(engine_factory, advance_time):
    """Ewalenko 1986 / Dzik and Kirkley 1988: FFP and platelets carry substantially more citrate
    per mL than SAGM PRBCs and drop ionized calcium deeper at matched infusion volume.
    """
    base = engine_factory(
        config=SimulationConfig(mode="steady_state", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True, weight=70.0, height=170.0, sex="male", baseline_hb=10.5,
    )
    ica_drop = {}
    for product, vol in (("blood", 750.0), ("ffp", 750.0), ("platelets", 750.0), ("cryoprecipitate", 100.0)):
        eng = copy.deepcopy(base)
        eng.blood_infusion_rate_ml_min = 250.0
        ica0 = eng.state.ionized_calcium
        if product == "blood":
            eng.give_blood(vol)
        elif product == "ffp":
            eng.give_ffp(vol)
        elif product == "platelets":
            eng.give_platelets(vol)
        else:
            eng.give_cryoprecipitate(vol)
        min_ica = ica0
        for _ in range(150):
            advance_time(eng, 2.0, dt=2.0, monitors=False)
            min_ica = min(min_ica, eng.state.ionized_calcium)
        ica_drop[product] = ica0 - min_ica

    assert ica_drop["ffp"] > ica_drop["blood"] * 1.8
    assert ica_drop["platelets"] > ica_drop["blood"] * 1.8
    assert ica_drop["ffp"] > 0.15
    assert ica_drop["cryoprecipitate"] < ica_drop["ffp"] * 0.35


def test_awake_metabolic_acidosis_develops_respiratory_compensation(awake_engine, advance_time):
    """Severe metabolic acidosis drives respiratory compensation following Winter's rule."""
    engine = awake_engine
    # Deliver the acid over two minutes so blood can distribute it, then equilibrate for 8 min.
    for _ in range(240):
        engine.resp.remove_buffer_base(250.0 / 240.0)
        advance_time(engine, 0.5, dt=0.5, monitors=False)
    advance_time(engine, 480.0, dt=2.0, monitors=False)
    state = engine.state
    assert state.hco3 < 12
    # Winter's rule; compensation does not normalize pH.
    assert state.pa_co2 == pytest.approx(1.5 * state.hco3 + 8, abs=3)
    assert 7.1 < state.ph < 7.3
    assert state.rr > 15


@pytest.mark.clinical
def test_severe_acidemia_blunts_co_and_catecholamines_while_vasopressin_remains_potent(
    engine_factory, advance_time, patient
):
    """Severe acidemia depresses cardiac output and catecholamine vascular Emax without inverting
    epinephrine, while vasopressin shows only modest attenuation at pH 7.0 (Bauer 2022) and retains
    pressor potency in severe septic acidemia."""
    outputs: dict[float, tuple[float, ...]] = {}
    for ph in (7.4, 7.0):
        model = HemodynamicModel(patient)
        for _ in range(60):
            state = model.step(1.0, 0, 0, 0, pit=-2, paco2=40, pao2=95, ph=ph)
        outputs[ph] = state.co, state.map
        for _ in range(60):
            state = model.step(1.0, 0, 0, 25, pit=-2, paco2=40, pao2=95, ph=ph)
        outputs[ph] += (state.map - outputs[ph][1],)
    assert outputs[7.0][0] < 0.8 * outputs[7.4][0]
    assert outputs[7.0][2] < outputs[7.4][2]

    # Mild vasopressin SVR attenuation at pH 7.0 vs 7.4 (Bauer 2022).
    m_norm, m_acid = HemodynamicModel(patient), HemodynamicModel(patient)
    for m, ph in ((m_norm, 7.40), (m_acid, 7.00)):
        m.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ph=ph, ce_vaso=0.0)
    v0_norm, v0_acid = m_norm.delta_tpr_vasopressors, m_acid.delta_tpr_vasopressors
    m_norm.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ph=7.40, ce_vaso=40.0)
    m_acid.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ph=7.00, ce_vaso=40.0)
    d_norm = m_norm.delta_tpr_vasopressors - v0_norm
    d_acid = m_acid.delta_tpr_vasopressors - v0_acid
    assert 0.85 * d_norm <= d_acid < 0.97 * d_norm

    def svr_increment(ph: float, *, ce_nore: float = 0.0, ce_vaso: float = 0.0) -> float:
        base = HemodynamicModel(patient)
        treated = HemodynamicModel(patient)
        for _ in range(30):
            s_base = base.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ph=ph)
            s_treated = treated.step(1.0, 0.0, 0.0, ce_nore, -2.0, 40.0, 95.0, ph=ph, ce_vaso=ce_vaso)
        return s_treated.svr - s_base.svr

    assert svr_increment(6.85, ce_nore=200.0) < 0.70 * svr_increment(7.40, ce_nore=200.0)
    assert svr_increment(6.85, ce_vaso=40.0) > 0.85 * svr_increment(7.40, ce_vaso=40.0)

    epi_base, epi_acid = HemodynamicModel(patient), HemodynamicModel(patient)
    for _ in range(30):
        s0 = epi_base.step(1.0, 3.0, 3.0, 0.0, -2.0, 40.0, 95.0, ph=6.85)
        s1 = epi_acid.step(1.0, 3.0, 3.0, 0.0, -2.0, 40.0, 95.0, ph=6.85, ce_epi=15.0)
    assert s1.map > s0.map + 2.0

    vaso_eng = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    vaso_eng.start_sepsis()
    vaso_eng.resp.remove_buffer_base(220.0)
    advance_time(vaso_eng, 300.0, dt=5.0, monitors=False)
    assert vaso_eng.state.ph < 7.15
    map_pre = vaso_eng.state.map
    vaso_eng.set_drug_rate("vaso", 0.04)
    advance_time(vaso_eng, 600.0, dt=5.0, monitors=False)
    assert vaso_eng.state.map > map_pre + 10.0


@pytest.mark.clinical
def test_plasmalyte_cpb_prime_acetate_gluconate_davies_2011(engine_factory, advance_time):
    """Davies 2011 / Weinberg 2018: 2 L Plasma-Lyte CPB prime clears acetate rapidly by 60 min
    while gluconate persists (t1/2 ~2 h) with a mild reversible ionized Ca2+ dip."""
    cpb = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=2),
        start=True,
    )
    ica0 = cpb.state.ionized_calcium
    cpb.give_drug_bolus("heparin", 21000.0)
    advance_time(cpb, 60.0, dt=1.0, monitors=False)
    cpb.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=2000.0, prime_label="plasmalyte")
    advance_time(cpb, 120.0, dt=1.0, monitors=False)
    ac_2m, gl_2m, ica_2m = (
        cpb.hemo.fluids.plasma_acetate,
        cpb.hemo.fluids.plasma_gluconate,
        cpb.state.ionized_calcium,
    )
    assert 2.5 <= ac_2m <= 6.5
    assert 3.5 <= gl_2m <= 9.5
    assert ica_2m < ica0 - 0.06
    # Advance the 58-min clearance tail directly on FluidBalance with matched urinary clearance, then resync.
    uop_ml_min = cpb.hemo.config.uop_ml_kg_hr * cpb.hemo.fluids.lean_mass_kg / 60.0 * cpb.hemo.renal_perfusion
    for _ in range(58):
        cpb.hemo.fluids.lose_urine(uop_ml_min)
        cpb.hemo.fluids.step(
            60.0, ph=cpb.state.ph, paco2=cpb.state.pa_co2,
            resting_paco2=cpb.resp.paco2_setpoint,
            renal_function=cpb.patient.renal_function,
            renal_perfusion=cpb.hemo.renal_perfusion,
            hepatic_function=cpb.patient.hepatic_function,
            oxygen_supply=1.0, epinephrine=0.0,
            temp_c=cpb.state.temp_c,
        )
    cpb.resp.sync_fluid_balance_now(cpb.hemo.hb_conc, cpb.hemo.get_hematocrit(), cpb.hemo.blood_volume)
    advance_time(cpb, 10.0, dt=5.0, monitors=False)
    assert cpb.hemo.fluids.plasma_acetate < 0.35
    assert 1.0 <= cpb.hemo.fluids.plasma_gluconate < gl_2m * 0.70
    assert cpb.state.ionized_calcium > ica_2m + 0.02


@pytest.mark.clinical
def test_plasmalyte_vs_saline_and_lr_hadimioglu_2008(engine_factory, advance_time):
    """Hadimioglu 2008: Plasma-Lyte avoids saline hyperchloremic acidosis and LR lactate rise in renal impairment."""
    esrd_base = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=2.0, maintenance_fluid_ml_hr=0.0, rng_seed=5),
        start=True,
        renal_function=0.4,
    )
    esrd_base.give_drug_bolus("rocuronium", 70.0)
    esrd_base.set_drug_rate("roc", 10.0)
    outcomes = {}
    for fluid in ("plasmalyte", "saline", "crystalloid"):
        eng = copy.deepcopy(esrd_base)
        # Verify 10 min full-engine wiring on the first 300 mL bolus, then step the remaining 8 boluses directly.
        if fluid == "plasmalyte":
            eng.give_plasmalyte(300.0)
        elif fluid == "saline":
            eng.give_saline(300.0)
        else:
            eng.give_fluid(300.0)
        advance_time(eng, 600.0, dt=10.0, monitors=False)
        for _ in range(8):
            for s in range(60):
                if s < 6:
                    eng.hemo.add_volume(50.0, label=fluid)
                _step_engine_fluid_normocapnic(
                    eng, 10.0, cp_prop=eng.state.propofol_ce, cp_remi=eng.state.remi_ce,
                )
        eng.resp.sync_fluid_balance_now(eng.hemo.hb_conc, eng.hemo.get_hematocrit(), eng.hemo.blood_volume)
        advance_time(eng, 120.0, dt=10.0, monitors=False)
        outcomes[fluid] = (eng.state.base_excess, eng.state.chloride, eng.state.lactate)
    assert outcomes["plasmalyte"][0] > -2.0
    assert outcomes["plasmalyte"][0] > outcomes["saline"][0] + 2.5
    assert outcomes["plasmalyte"][1] < outcomes["saline"][1] - 6.0
    assert outcomes["plasmalyte"][2] < outcomes["crystalloid"][2] - 0.3


@pytest.mark.clinical
def test_extrahepatic_acetate_clearance_in_cirrhosis_weinberg_2015(engine_factory, advance_time):
    """Weinberg 2015 showed preserved acid-base balance with Plasma-Lyte during open major liver
    resection (excluding baseline hepatic insufficiency); AnaSim models extrahepatic acetate clearance
    in hepatic impairment (hepatic_function=0.5)."""
    cirr = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=2.0, maintenance_fluid_ml_hr=0.0, rng_seed=6),
        start=True,
        hepatic_function=0.5,
    )
    cirr.give_plasmalyte(1500.0)
    advance_time(cirr, 120.0, dt=2.0, monitors=False)
    assert cirr.hemo.fluids.plasma_acetate > 0.7
    advance_time(cirr, 1680.0, dt=10.0, monitors=False)
    assert cirr.hemo.fluids.plasma_acetate < 0.4

    # Severe hypoperfusion slows acetate conversion to bicarbonate (canine exogenous acetate in Kveim and Nesbakken 1979).
    norm_fb = FluidBalance(70.0, 5000.0, 2050.0)
    shock_fb = FluidBalance(70.0, 5000.0, 2050.0)
    norm_fb.acetate_mmol = shock_fb.acetate_mmol = 27.0
    for _ in range(300):
        norm_fb.step(
            1.0, ph=7.40, paco2=40.0, resting_paco2=40.0, renal_function=1.0,
            renal_perfusion=1.0, hepatic_function=1.0, oxygen_supply=1.0, epinephrine=0.0, circulation=1.0,
        )
        shock_fb.step(
            1.0, ph=7.30, paco2=40.0, resting_paco2=40.0, renal_function=1.0,
            renal_perfusion=0.20, hepatic_function=1.0, oxygen_supply=0.25, epinephrine=0.0, circulation=0.20,
        )
    assert shock_fb.acetate_mmol > norm_fb.acetate_mmol + 5.0


@pytest.mark.invariant
def test_stewart_strong_ion_charge_conservation_across_mgso4_and_fluids():
    """Exact Stewart strong-ion conservation across MgSO4, saline dilution, Plasma-Lyte, and hemorrhage."""
    def _charge_residual(fb: FluidBalance) -> float:
        mg_net = fb.amounts["magnesium"] - fb._mgso4_ecf_mmol
        return (
            fb.amounts["sodium"] + fb.amounts["potassium"]
            + 2.0 * fb.amounts["calcium"] + 2.0 * mg_net
            - fb.amounts["chloride"] - fb.acetate_mmol - fb.gluconate_mmol
            - fb.fixed_acid_mmol - fb.base_meq
        )

    fb = FluidBalance(70.0, 5000.0, 2000.0)
    r0 = _charge_residual(fb)
    fb.give_magnesium_sulfate(16.228, bolus_push_s=0.0)
    fb.infuse(2000.0, 2000.0, 0.0, "saline")
    fb.infuse(2000.0, 2000.0, 0.0, "plasmalyte")
    for _ in range(36):
        fb.step(
            600.0, ph=7.4, paco2=40.0, resting_paco2=40.0,
            renal_function=1.0, renal_perfusion=1.0, hepatic_function=1.0,
            oxygen_supply=1.0, epinephrine=0.0,
        )
    assert _charge_residual(fb) == pytest.approx(r0, abs=1e-6)

    fb_bleed = FluidBalance(70.0, 5000.0, 2000.0)
    fb_bleed.give_magnesium_sulfate(16.228, bolus_push_s=0.0)
    for _ in range(12):
        fb_bleed.step(
            300.0, ph=7.4, paco2=40.0, resting_paco2=40.0,
            renal_function=0.0, renal_perfusion=0.0, hepatic_function=1.0,
            oxygen_supply=1.0, epinephrine=0.0,
        )
    peri_so4 = fb_bleed.magnesium_peripheral_mmol
    assert peri_so4 > 3.0
    fb_bleed.bleed(1500.0, 0.40)
    assert fb_bleed.magnesium_peripheral_mmol == pytest.approx(peri_so4)
    cl_before = fb_bleed.amounts["chloride"]
    for _ in range(48):
        fb_bleed.step(
            600.0, ph=7.4, paco2=40.0, resting_paco2=40.0,
            renal_function=1.0, renal_perfusion=1.0, hepatic_function=1.0,
            oxygen_supply=1.0, epinephrine=0.0,
        )
    assert fb_bleed.amounts["chloride"] == pytest.approx(cl_before, abs=1e-6)


@pytest.mark.invariant
def test_transfusion_o2_conservation_and_rbc_base_deficit(engine_factory):
    """Saline dilution preserves total vascular O2 mass and PRBC infusion adds stored-blood O2 and fixed SAGM base deficit."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", maintenance_fluid_ml_hr=0.0, rng_seed=2),
        start=True, baseline_hb=10.0,
    )
    t = eng.resp.gas_transport
    # 1. Pure crystalloid dilution conserves total blood O2 (volumes * oxygen concentration) exactly.
    o2_total_0 = t.blood_amount(t.oxygen)
    eng.hemo.add_volume(1000.0, hematocrit=0.0, label="saline")
    eng.resp.update_fluid_balance(
        eng.hemo.hb_conc, eng.hemo.get_hematocrit(), eng.hemo.blood_volume, circulation=1.0,
    )
    assert t.blood_amount(t.oxygen) == pytest.approx(o2_total_0, abs=1e-6)
    # 2. PRBC infusion adds donor stored-blood O2 (~60% SO2 at Hct 55% -> ~0.148 L/L PRBC)
    # and fixed SAGM base deficit (stored_rbc_acid_mmol).
    o2_total_1 = t.blood_amount(t.oxygen)
    hb_before = eng.hemo.hb_mass
    rbc_acid_before = eng.hemo.fluids.stored_rbc_acid_mmol
    eng.hemo.add_volume(1000.0, hematocrit=0.55, label="blood")
    eng.resp.update_fluid_balance(
        eng.hemo.hb_conc, eng.hemo.get_hematocrit(), eng.hemo.blood_volume, circulation=1.0,
    )
    added_o2 = t.blood_amount(t.oxygen) - o2_total_1
    added_hb_g = eng.hemo.hb_mass - hb_before
    assert added_o2 == pytest.approx(added_hb_g * 1.34 * 0.60 / 1000.0, rel=0.02)
    assert added_o2 == pytest.approx(0.148, abs=0.015)
    assert eng.hemo.fluids.stored_rbc_acid_mmol > rbc_acid_before + 10.0


@pytest.mark.clinical
def test_esrd_potassium_disposal_and_epinephrine_attenuation_allon_1991_1993():
    """Allon 1993: ESRD shows a larger serum K+ rise to K+ loading with preserved insulin
    K+ lowering. Allon and Shanklin 1991: epinephrine K+ lowering is blunted in ESRD."""
    def _run_k_protocol(renal_fn: float, *, k_load_meq: float = 0.0, epi_ng_ml: float = 0.0, insulin_k_uptake: float = 0.0):
        fb = FluidBalance(70.0, 5000.0, 2000.0)
        k0 = fb.concentration("potassium")
        if k_load_meq > 0.0:
            fb.add_kcl(k_load_meq)
        for _ in range(60):
            fb.step(
                60.0, ph=7.4, paco2=40.0, resting_paco2=40.0,
                renal_function=renal_fn, renal_perfusion=1.0, hepatic_function=1.0,
                oxygen_supply=1.0, epinephrine=epi_ng_ml,
                insulin_k_uptake=insulin_k_uptake,
            )
        return fb.concentration("potassium") - k0

    # K+ load (17.5 mEq = 0.25 mmol/kg): larger rise in ESRD than normal renal function.
    dk_norm = _run_k_protocol(1.0, k_load_meq=17.5)
    dk_esrd = _run_k_protocol(0.05, k_load_meq=17.5)
    assert dk_esrd > dk_norm + 0.15

    # Epinephrine infusion (~0.04 mcg/kg/min -> ~0.8 ng/mL): strongly attenuated K+ drop in ESRD.
    depi_norm = _run_k_protocol(1.0, epi_ng_ml=0.8)
    depi_esrd = _run_k_protocol(0.05, epi_ng_ml=0.8)
    assert depi_norm < -0.25
    assert depi_esrd > depi_norm + 0.15

    # Exogenous insulin K+ uptake stays active in ESRD.
    dins_esrd = _run_k_protocol(0.05, insulin_k_uptake=0.8)
    assert dins_esrd < -0.20


@pytest.mark.invariant
def test_massive_citrate_calcium_binding_and_replacement_stays_bounded():
    """Nonlinear citrate mass-action scaling keeps ionized Ca2+ bounded and responsive to clinical CaCl2 dosing."""
    fb_cit = FluidBalance(70.0, 5000.0, 2000.0)
    ica_0 = fb_cit.ionized_calcium(7.4)
    for _ in range(10):
        fb_cit.infuse(300.0, 300.0, 0.55, "blood")
    ica_low = fb_cit.ionized_calcium(7.4)
    assert 0.3 < ica_low < ica_0 - 0.10
    # 2000 mg CaCl2 dihydrate = 13.6 mmol elemental Ca2+.
    fb_cit.give_calcium_chloride(2000.0 * 0.0068)
    ica_after = fb_cit.ionized_calcium(7.4)
    assert ica_low + 0.15 < ica_after < 3.0


@pytest.mark.invariant
def test_renal_perfusion_gates_exogenous_calcium_clearance():
    """Exogenous Ca2+ clearance reduces to the non-renal floor when renal perfusion is zero."""
    fb_norm = FluidBalance(70.0, 5000.0, 2000.0)
    fb_anuric = FluidBalance(70.0, 5000.0, 2000.0)
    for model in (fb_norm, fb_anuric):
        model.give_calcium_chloride(10.0)
    for _ in range(30):
        fb_norm.step(
            60.0, ph=7.4, paco2=40.0, resting_paco2=40.0,
            renal_function=1.0, renal_perfusion=1.0, hepatic_function=1.0,
            oxygen_supply=1.0, epinephrine=0.0,
        )
        fb_anuric.step(
            60.0, ph=7.4, paco2=40.0, resting_paco2=40.0,
            renal_function=1.0, renal_perfusion=0.0, hepatic_function=1.0,
            oxygen_supply=1.0, epinephrine=0.0,
        )
    assert fb_norm.exogenous_calcium_mmol < fb_anuric.exogenous_calcium_mmol - 0.5


@pytest.mark.clinical
def test_mixed_mineral_organic_acidosis_potassium_shift_oster_1978():
    """Oster 1978 (canine) and Adrogué and Madias 1981: mineral (HCl) acidemia raises serum K+,
    coexisting lactic acid does not cancel that mineral K+ shift, and pure compensated lactic
    acidosis (low PaCO2) causes negligible mineral K+ elevation."""
    def _run(ph: float, paco2: float, lac_meq_l: float) -> float:
        fb = FluidBalance(70.0, 5000.0, 2000.0)
        k0 = fb.concentration("potassium")
        for _ in range(180):
            fb.step(
                60.0, ph=ph, paco2=paco2, resting_paco2=40.0,
                renal_function=0.0, renal_perfusion=0.0, hepatic_function=1.0,
                oxygen_supply=1.0, epinephrine=0.0,
                lactate_acid_meq_l=lac_meq_l,
            )
        return fb.concentration("potassium") - k0

    # Pure mineral acidosis (SBE deficit ~12 mEq/L at pH 7.20, PaCO2 40): substantial K+ rise.
    dk_hcl = _run(ph=7.20, paco2=40.0, lac_meq_l=0.0)
    # Mixed mineral + lactic acidosis (total SBE deficit ~22 mEq/L, half lactic at pH 7.05, PaCO2 40):
    # preserves mineral hyperkalemia rather than canceling it.
    dk_mixed = _run(ph=7.05, paco2=40.0, lac_meq_l=10.0)
    # Pure compensated lactic acidosis (pH 7.25, PaCO2 25 -> HCO3 ~10.7, SBE ~-14.5, lactate 15 mEq/L):
    # negligible K+ shift despite hypocapnic compensation.
    dk_lactic_comp = _run(ph=7.25, paco2=25.0, lac_meq_l=15.0)
    assert dk_hcl > 0.55
    assert dk_mixed > 0.55
    assert abs(dk_lactic_comp) < 0.12


@pytest.mark.clinical
def test_ludbrook_1958_hypothermic_citrate_clearance(engine_factory, advance_time):
    """Ludbrook and Wynn 1958 (28 °C hypothermia kept human plasma citrate clearance at 65-70% of normal
    in Cases 2-3, and at 28.5 °C in a dog lowered metabolic destruction 42% with a 65% higher plasma
    citrate rise; AnaSim's Q10 scaling yields ~64% clearance at 28.5 °C)."""
    warm = engine_factory(config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1), start=True, baseline_temp=37.0)
    cold = engine_factory(config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1), start=True, baseline_temp=28.5)
    warm.hemo.fluids.citrate_mmol = 10.0
    cold.hemo.fluids.citrate_mmol = 10.0
    for _ in range(120):
        warm.state.temp_c = 37.0
        cold.state.temp_c = 28.5
        advance_time(warm, 5.0, dt=5.0, monitors=False)
        advance_time(cold, 5.0, dt=5.0, monitors=False)
    warm_cleared = 10.0 - warm.hemo.fluids.citrate_mmol
    cold_cleared = 10.0 - cold.hemo.fluids.citrate_mmol
    ratio = cold_cleared / warm_cleared
    assert 0.50 <= ratio <= 0.78


@pytest.mark.clinical
def test_lu_2000_brookfield_2016_and_du_2019_magnesium_loading_and_pregnancy_clearance(engine_factory, advance_time):
    """Lu and Nightingale 2000: 4 g IV MgSO4 load reaches therapeutic 1.7-2.6 mmol/L without respiratory paralysis;
    Brookfield 2016 and Du 2019: 4 g load + 2 g/h MgSO4 achieves lower serum levels in healthy term
    pregnancy (hyperfiltration, rf=1.0) than preeclampsia (rf=0.65) or PE+AKI (rf=0.35)."""
    # Lu and Nightingale 2000: 4 g IV loading dose in an awake adult preserves twitch and respiration.
    awake_eng = engine_factory(config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1), start=True)
    awake_eng.give_magnesium_sulfate(4.0)
    advance_time(awake_eng, 300.0, dt=5.0, monitors=False)
    assert 1.5 <= awake_eng.state.magnesium <= 2.8
    assert awake_eng.state.twitch > 95.0 and awake_eng.state.rr >= 10.0

    # Brookfield 2016 and Du 2019: verify full-engine bolus + infusion wiring over 10 min, then
    # integrate FluidBalance directly to 3 h and 18 h steady state across renal function tiers.
    mg_3h: dict[float, float] = {}
    mg_18h: dict[float, float] = {}
    rate_mmol_min = (2.0 * 4.05729) / 60.0
    for rf in (1.0, 0.65, 0.35):
        eng = engine_factory(
            config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
            start=True, age=29.0, weight=72.0, height=161.0, sex="female",
            gestational_age_weeks=38.0, renal_function=rf,
        )
        eng.give_magnesium_sulfate(4.0)
        eng.set_magnesium_infusion(2.0)
        advance_time(eng, 600.0, dt=5.0, monitors=False)
        assert eng.state.magnesium > 1.5
        fb = eng.hemo.fluids
        for _ in range(170):  # Remaining 170 min to reach 3 h
            fb.give_magnesium_sulfate(rate_mmol_min, circulation=1.0, bolus_push_s=0.0)
            fb.step(
                60.0,
                ph=7.40,
                paco2=32.0,
                resting_paco2=32.0,
                renal_function=eng.patient.renal_function,
                renal_clearance_factor=eng.patient.renal_clearance_factor,
                renal_perfusion=1.0,
                hepatic_function=1.0,
                oxygen_supply=1.0,
                epinephrine=0.0,
            )
        mg_3h[rf] = fb.serum_magnesium()
        for _ in range(15 * 60):  # Additional 15 h to reach 18 h near steady state
            fb.give_magnesium_sulfate(rate_mmol_min, circulation=1.0, bolus_push_s=0.0)
            fb.step(
                60.0,
                ph=7.40,
                paco2=32.0,
                resting_paco2=32.0,
                renal_function=eng.patient.renal_function,
                renal_clearance_factor=eng.patient.renal_clearance_factor,
                renal_perfusion=1.0,
                hepatic_function=1.0,
                oxygen_supply=1.0,
                epinephrine=0.0,
            )
        mg_18h[rf] = fb.serum_magnesium()
    assert 1.70 <= mg_3h[1.0] <= 1.95
    assert mg_3h[0.65] > mg_3h[1.0] + 0.15
    assert mg_3h[0.35] > mg_3h[0.65] + 0.15
    assert 2.00 <= mg_18h[1.0] <= 2.30
    assert 2.60 <= mg_18h[0.65] <= 3.10
    assert mg_18h[0.35] >= 3.55


@pytest.mark.clinical
@pytest.mark.parametrize(("fluid", "urine_ml", "tolerance_ml"), [("crystalloid", 1000.0, 150.0), ("saline", 450.0, 100.0)])
def test_awake_saline_is_excreted_more_slowly_than_ringers(fluid, urine_ml, tolerance_ml):
    """Reid 2003: 2 L over 1 h gave median 6 h urine of 1000 mL after Hartmann's
    and 450 mL after saline, which kept chloride above 105 mmol/L for over 6 h.
    """
    patient = Patient(age=25, weight=75, height=178)
    hemo = HemodynamicModel(patient)
    resp = RespiratoryModel(patient)
    resp.attach_fluid_balance(hemo.fluids, hemo.config.donor_mchc_g_dl)
    resp.baseline_co_l_min = hemo.base_co_l_min
    lactate = LactateModel(patient.weight, patient.hepatic_function)
    # 1 h full coupled infusion at dt=10 s, followed by 5 h normocapnic post-infusion excretion at dt=10 s.
    rs = resp.state
    for _ in range(360):
        hemo.add_volume(2000.0 / 3600.0 * 10.0, label=fluid)
        rs = resp.step(
            10.0, 0.0, 0.0, cardiac_output=hemo.state.co,
            hb_g_dl=hemo.hb_conc, blood_volume_ml=hemo.blood_volume,
        )
        lactate.update_fluid_volume(hemo.fluids.lactate_volume_l, hemo.fluids.consume_lactate_loss_l())
        base_removed = lactate.step(
            10.0, resp.oxygen_deficit_l, resp.oxygen_supply_fraction,
            infused_lactate_mmol=hemo.fluids.infused_l_lactate_mmol,
        )
        resp.oxygen_deficit_l = 0.0
        if base_removed != 0.0:
            resp.remove_buffer_base(base_removed)
        hemo.step(10.0, 0.0, 0.0, 0.0, -2.0, rs.pa_co2, rs.p_arterial_o2, ph=rs.ph)
        hemo.fluids.step(
            10.0, ph=rs.ph, paco2=rs.pa_co2, resting_paco2=resp.paco2_setpoint,
            renal_function=1.0, renal_perfusion=hemo.renal_perfusion, hepatic_function=1.0,
            oxygen_supply=resp.oxygen_supply_fraction, epinephrine=0.0,
        )
    paco2_t, pao2_t, ph_t = rs.pa_co2, rs.p_arterial_o2, rs.ph
    for _ in range(5 * 360):
        lactate.update_fluid_volume(hemo.fluids.lactate_volume_l, hemo.fluids.consume_lactate_loss_l())
        base_removed = lactate.step(
            10.0, 0.0, 1.0, infused_lactate_mmol=hemo.fluids.infused_l_lactate_mmol,
        )
        if base_removed != 0.0:
            resp.remove_buffer_base(base_removed)
        hemo.step(10.0, 0.0, 0.0, 0.0, -2.0, paco2_t, pao2_t, ph=ph_t)
        hemo.fluids.step(
            10.0, ph=ph_t, paco2=paco2_t, resting_paco2=resp.paco2_setpoint,
            renal_function=1.0, renal_perfusion=hemo.renal_perfusion, hepatic_function=1.0,
            oxygen_supply=1.0, epinephrine=0.0,
        )
    assert hemo.total_urine_out_ml == pytest.approx(urine_ml, abs=tolerance_ml)
    assert hemo.lung_water_ml_kg == 0.0
    if fluid == "saline":
        assert hemo.fluids.concentration("chloride") > 105.0


@pytest.mark.invariant
def test_cacl2_bleed_conserves_calcium_and_chloride():
    """Homogeneous bleed after IV CaCl2 conserves ionized calcium and chloride concentrations."""
    fb = FluidBalance(70.0, 5000.0, 2000.0)
    fb.give_calcium_chloride(6.8)
    ica0 = fb.ionized_calcium(7.4)
    cl0 = fb.concentration("chloride")
    fb.bleed(2000.0, 0.30)
    assert fb.ionized_calcium(7.4) == pytest.approx(ica0, abs=0.03)
    assert fb.concentration("chloride") == pytest.approx(cl0, abs=1e-4)


@pytest.mark.invariant
@pytest.mark.parametrize(
    "path",
    ["shift_water", "washed_rbc", "osmotic_shift", "cell_water_eq", "lose_urine"],
)
def test_strong_ion_unmixed_scales_consistently_across_volume_paths(path):
    """Strong-ion unmixed concentrations stay consistent across fluid redistribution and excretion paths."""
    if path == "lose_urine":
        fb_ns = FluidBalance(70.0, 5000.0, 2000.0)
        fb_ns.infuse(2000.0, 2000.0, 0.0, "saline")
        u_before_conc = fb_ns._strong_ion_unmixed["sodium"] / fb_ns._central_strong_ion_vol_l
        fb_ns.lose_urine(1500.0)
        u_after_conc = fb_ns._strong_ion_unmixed["sodium"] / fb_ns._central_strong_ion_vol_l
        assert u_after_conc == pytest.approx(u_before_conc, abs=1e-6)
        return

    fb = FluidBalance(70.0, 5000.0, 2000.0)
    fb.infuse(2000.0, 2000.0, 0.0, "d5w")
    na_d5 = fb.concentration("sodium")
    if path == "shift_water":
        fb.shift_water(-1500.0)
        assert fb.concentration("sodium") == pytest.approx(na_d5, abs=1e-6)
    elif path == "washed_rbc":
        fb.infuse(1000.0, 1000.0, 1.0, "blood")
        assert fb.concentration("sodium") == pytest.approx(na_d5, abs=1e-6)
    elif path == "osmotic_shift":
        fb.shift_osmotic_plasma_water(-200.0)
        assert fb.concentration("sodium") == pytest.approx(na_d5, abs=1e-6)
    else:
        e_before = fb.active_ecf_l
        fb._equilibrate_cell_water(0.5)
        assert fb.concentration("sodium") == pytest.approx(na_d5 * (e_before / fb.active_ecf_l), abs=1e-4)


@pytest.mark.invariant
def test_massive_bleed_clears_acetate_and_gluconate_buffers():
    """Repeated massive bleed replaces Plasma-Lyte acetate and gluconate cleanly to zero."""
    fb_empty = FluidBalance(70.0, 5000.0, 2000.0)
    fb_empty.infuse(200.0, 200.0, 0.0, "plasmalyte")
    for _ in range(4):
        fb_empty.bleed(2500.0, 0.0)
        fb_empty.infuse(2500.0, 2500.0, 0.0, "saline")
    assert fb_empty.acetate_mmol == 0.0
    assert fb_empty.acetate_unmixed_mmol == 0.0
    assert fb_empty.gluconate_mmol == 0.0
    assert fb_empty.gluconate_unmixed_mmol == 0.0


@pytest.mark.invariant
def test_plasma_buffers_and_fluid_balance_reject_invalid_inputs():
    """PlasmaBuffers and FluidBalance constructors reject negative or non-finite parameters."""
    with pytest.raises(ValueError):
        PlasmaBuffers(-10.0, 1.0, 0.0)
    for bad in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError):
            FluidBalance(bad, 5000.0, 2000.0)


@pytest.mark.invariant
def test_brain_death_diabetes_insipidus_respects_esrd_anuria():
    """Brain-death central diabetes insipidus produces hypotonic polyuria with intact kidneys,
    scales down in ESRD (renal_function=0.05), and scales linearly with renal perfusion."""
    hm_norm = HemodynamicModel(Patient(age=40, weight=70, height=170, sex="male", renal_function=1.0))
    hm_esrd = HemodynamicModel(Patient(age=40, weight=70, height=170, sex="male", renal_function=0.05))
    na_norm0 = hm_norm.fluids.concentration("sodium")
    for _ in range(120):
        hm_norm.step(30.0, 0.0, 0.0, 0.0, -1.4, 40.0, 95.0, brainstem_viability=0.0)
        hm_esrd.step(30.0, 0.0, 0.0, 0.0, -1.4, 40.0, 95.0, brainstem_viability=0.0)
    assert hm_norm.total_urine_out_ml > 150.0
    assert hm_norm.fluids.concentration("sodium") > na_norm0 + 0.5
    assert hm_esrd.total_urine_out_ml < 0.10 * hm_norm.total_urine_out_ml
    assert hm_esrd.fluids.concentration("sodium") < hm_norm.fluids.concentration("sodium") - 0.5

    # Central DI excess scales linearly (not quadratically) with renal perfusion during hypotension.
    from anasim.physiology.hemo_volume import step_intravascular_volume

    cdi_rates: dict[float, tuple[float, float]] = {}
    for map_v in (85.0, 52.0):
        hm_ok = HemodynamicModel(Patient(age=40, weight=70, height=170, sex="male"))
        hm_bd = HemodynamicModel(Patient(age=40, weight=70, height=170, sex="male"))
        hm_ok._brainstem_viability = 1.0
        hm_bd._brainstem_viability = 0.0
        step_intravascular_volume(hm_ok, 60.0, 1.0, map_v, 5.0, 1.0, 0.0, 0.0, 0.0, 5.0)
        step_intravascular_volume(hm_bd, 60.0, 1.0, map_v, 5.0, 1.0, 0.0, 0.0, 0.0, 5.0)
        cdi_rates[map_v] = (hm_bd.total_urine_out_ml - hm_ok.total_urine_out_ml, hm_bd.renal_perfusion)
    assert cdi_rates[52.0][0] / cdi_rates[85.0][0] == pytest.approx(
        cdi_rates[52.0][1] / cdi_rates[85.0][1], abs=0.02,
    )


@pytest.mark.clinical
def test_magnesium_potentiates_rocuronium_onset_duration_and_recurarization(engine_factory, advance_time):
    """Czarnetzki 2010 / Fuchs-Buder 1995 / Fuchs-Buder and Tassonyi 1996 (vecuronium extended to
    rocuronium): MgSO4 60 mg/kg accelerates rocuronium 0.6 mg/kg onset and prolongs Dur25;
    MgSO4 40 mg/kg after recovery to TOF ~78% induces acute recurarization."""
    ctrl = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1, maintenance_fluid_ml_hr=0.0), start=True,
    )
    mg = copy.deepcopy(ctrl)
    mg.give_magnesium_sulfate(4.2)
    # Verify MgSO4 engine bolus wiring, then finish 10 min distribution directly (settled ctrl drifts ~0).
    advance_time(mg, 60.0, dt=2.0, monitors=False)
    for _ in range(54):
        mg.hemo.fluids.step(
            10.0, ph=mg.state.ph, paco2=mg.state.pa_co2, resting_paco2=mg.resp.paco2_setpoint,
            renal_function=1.0, renal_perfusion=mg.hemo.renal_perfusion, hepatic_function=1.0,
            oxygen_supply=1.0, epinephrine=0.0,
        )
    advance_time(mg, 2.0, dt=2.0, monitors=False)
    ctrl.give_drug_bolus("roc", 42.0)
    mg.give_drug_bolus("roc", 42.0)

    on_c = on_m = d25_c = d25_m = None
    elapsed = 0.0
    # Full engine through onset of both arms.
    while elapsed < 300.0 and (on_c is None or on_m is None):
        advance_time(ctrl, 1.0, dt=1.0, monitors=False)
        advance_time(mg, 1.0, dt=1.0, monitors=False)
        elapsed += 1.0
        if on_c is None and 100.0 * nmba_twitch_fraction(ctrl) < 5.0:
            on_c = elapsed
        if on_m is None and 100.0 * nmba_twitch_fraction(mg) < 5.0:
            on_m = elapsed

    def _step_roc_tail(eng, dt_s: float) -> None:
        eng.hemo.fluids.step(
            dt_s, ph=eng.state.ph, paco2=eng.state.pa_co2, resting_paco2=eng.resp.paco2_setpoint,
            renal_function=1.0, renal_perfusion=eng.hemo.renal_perfusion, hepatic_function=1.0,
            oxygen_supply=1.0, epinephrine=0.0,
        )
        eng.hemo.invalidate_state_cache()
        sync_neuromuscular_state(eng)
        eng.pk["roc"].step(dt_s, 0.0)
        eng.tof_pd.step_recovery(
            dt_s, eng.pk["roc"], mac_sevo=eng.tof_pd.nmj_mac_sevo, mac_n2o=eng.tof_pd.nmj_mac_n2o,
        )
        sync_neuromuscular_state(eng)

    # Step PK, FluidBalance, and TOF PD directly across the long recovery tail to Dur25.
    while elapsed < 3600.0 and (d25_c is None or d25_m is None):
        if d25_c is None:
            _step_roc_tail(ctrl, 5.0)
        if d25_m is None:
            _step_roc_tail(mg, 5.0)
        elapsed += 5.0
        if on_c and d25_c is None and elapsed > on_c + 60.0 and 100.0 * nmba_twitch_fraction(ctrl) >= 25.0:
            d25_c = elapsed / 60.0
        if on_m and d25_m is None and elapsed > on_m + 60.0 and 100.0 * nmba_twitch_fraction(mg) >= 25.0:
            d25_m = elapsed / 60.0
    assert on_c is not None and on_m is not None and on_m < 0.75 * on_c
    assert d25_c is not None and d25_m is not None and d25_m > d25_c + 6.0

    # Continue the untreated rocuronium arm directly to spontaneous TOF >= 78%, then verify recurarization on engine.
    for _ in range(720):
        live_tof = ctrl.tof_pd.compute_tof_from_ce(
            ctrl.tof_pd.ce, ctrl.tof_pd.nmj_mac_sevo, ctrl.tof_pd.nmj_mac_n2o,
        )
        if live_tof >= 78.0:
            break
        _step_roc_tail(ctrl, 5.0)
    advance_time(ctrl, 2.0, dt=2.0, monitors=False)
    assert ctrl.state.tof >= 78.0
    tof_pre = ctrl.state.tof
    ctrl.give_magnesium_sulfate(2.8)
    nadir = tof_pre
    for _ in range(210):
        advance_time(ctrl, 2.0, dt=2.0, monitors=False)
        nadir = min(nadir, ctrl.state.tof)
    assert nadir < tof_pre - 20.0
    ctrl.give_calcium_chloride(1000.0)
    advance_time(ctrl, 120.0, dt=2.0, monitors=False)
    assert ctrl.state.tof > nadir + 15.0


@pytest.mark.invariant
def test_fluid_balance_finite_fast_path_clamps_na_floor_and_fine_dt_exo_k():
    """FluidBalance.step finite fast-path clamps extreme finite inputs, _exchange_potassium
    never drives ECF sodium negative, and _exo_k_load_mmol preserves slow K+ at dt=0.01 s."""
    fb = FluidBalance(70.0, 5000.0, 2000.0)
    fb.step(
        1.0, ph=-100.0, paco2=40.0, resting_paco2=40.0,
        renal_function=1.0, renal_perfusion=1.0, hepatic_function=1.0,
        oxygen_supply=1.0, epinephrine=0.0,
    )
    assert fb.ph == pytest.approx(5.0)
    for ion in ("sodium", "potassium", "chloride"):
        conc = fb.concentration(ion)
        assert math.isfinite(conc) and conc > 0.0

    fb_ext, fb_ref = FluidBalance(70.0, 5000.0, 2000.0), FluidBalance(70.0, 5000.0, 2000.0)
    fb_ext.step(
        10.0, ph=7.2, paco2=1e6, resting_paco2=40.0,
        renal_function=1.0, renal_perfusion=1.0, hepatic_function=1.0,
        oxygen_supply=1.0, epinephrine=1e12, succinylcholine_ce=1e12,
        lactate_acid_meq_l=1e12, temp_c=100.0, insulin_k_uptake=100.0,
    )
    fb_ref.step(
        10.0, ph=7.2, paco2=500.0, resting_paco2=40.0,
        renal_function=1.0, renal_perfusion=1.0, hepatic_function=1.0,
        oxygen_supply=1.0, epinephrine=1e6, succinylcholine_ce=1e6,
        lactate_acid_meq_l=1e6, temp_c=44.0, insulin_k_uptake=5.0,
    )
    assert math.isfinite(fb_ext.concentration("potassium"))
    assert fb_ext.concentration("potassium") == pytest.approx(fb_ref.concentration("potassium"), abs=1e-12)

    # Near-depleted ECF sodium stays non-negative under strong K+ efflux while conserving Na+ and K+.
    fb_na = FluidBalance(70.0, 5000.0, 2000.0)
    fb_na.amounts["sodium"] = 0.5
    tot_na = fb_na.amounts["sodium"] + fb_na.cell_na_mmol
    tot_k = fb_na.amounts["potassium"] + fb_na.cell_k_mmol
    fb_na.step(
        60.0, ph=6.5, paco2=40.0, resting_paco2=40.0,
        renal_function=0.0, renal_perfusion=0.0, hepatic_function=1.0,
        oxygen_supply=1.0, epinephrine=0.0, succinylcholine_ce=50.0, mh_severity=1.0,
    )
    assert fb_na.amounts["sodium"] >= 0.0
    assert fb_na.amounts["potassium"] >= 0.0
    assert fb_na.amounts["sodium"] + fb_na.cell_na_mmol == pytest.approx(tot_na, abs=1e-9)
    assert fb_na.amounts["potassium"] + fb_na.cell_k_mmol == pytest.approx(tot_k, abs=1e-9)

    # Slow K+ infusion (< 1e-6 mmol per dt=0.01 s step) accumulates across sub-steps without precision loss.
    fb_fine, fb_coarse = FluidBalance(70.0, 5000.0, 2000.0), FluidBalance(70.0, 5000.0, 2000.0)
    for _ in range(200):
        fb_fine.add_kcl(5e-7)
        fb_fine.step(
            0.01, ph=7.4, paco2=40.0, resting_paco2=40.0,
            renal_function=0.0, renal_perfusion=0.0, hepatic_function=1.0,
            oxygen_supply=1.0, epinephrine=0.0,
        )
    for _ in range(2):
        fb_coarse.add_kcl(5e-5)
        fb_coarse.step(
            1.0, ph=7.4, paco2=40.0, resting_paco2=40.0,
            renal_function=0.0, renal_perfusion=0.0, hepatic_function=1.0,
            oxygen_supply=1.0, epinephrine=0.0,
        )
    assert fb_fine._exo_k_load_mmol > 9e-5
    assert fb_fine._exo_k_load_mmol == pytest.approx(fb_coarse._exo_k_load_mmol, rel=1e-3)


@pytest.mark.invariant
def test_esrd_saline_acidosis_plasmalyte_does_not_paradoxically_lower_potassium():
    """ESRD with saline hyperchloremic acidosis plus 2 L Plasma-Lyte (5 mM K+) does not
    paradoxically lower plasma K+ under Stewart mineral-vs-organic acidemia partitioning."""
    fb = FluidBalance(70.0, 5000.0, 2000.0)
    fb.infuse(4000.0, 4000.0, 0.0, "saline")
    for _ in range(30):
        fb.step(
            60.0, ph=7.22, paco2=40.0, resting_paco2=40.0,
            renal_function=0.05, renal_perfusion=1.0, hepatic_function=1.0,
            oxygen_supply=1.0, epinephrine=0.0,
        )
    assert fb.concentration("chloride") > 112.0
    k_pre = fb.concentration("potassium")
    assert k_pre < 5.0

    fb.infuse(2000.0, 2000.0, 0.0, "plasmalyte")
    for _ in range(15):
        fb.step(
            60.0, ph=7.22, paco2=40.0, resting_paco2=40.0,
            renal_function=0.05, renal_perfusion=1.0, hepatic_function=1.0,
            oxygen_supply=1.0, epinephrine=0.0,
        )
        assert fb.concentration("potassium") >= k_pre
    assert fb.concentration("potassium") > k_pre


@pytest.mark.invariant
def test_fluids_decay_and_integral_exact_at_tiny_rate_when_rm_exceeds_one():
    """fluids._decay_and_integral stays exact and mass-conserving at rate <= 1e-12 when rm > 1."""
    from anasim.physiology.fluids import _decay_and_integral

    rate = 1e-13
    minutes = 2e13
    decay, integral = _decay_and_integral(rate, minutes)
    expected_decay = math.exp(-2.0)
    assert decay == pytest.approx(expected_decay, rel=1e-12)
    assert integral == pytest.approx((1.0 - expected_decay) / rate, rel=1e-12)
    assert decay + rate * integral == pytest.approx(1.0, rel=1e-12)

    decay_small, int_small = _decay_and_integral(1e-15, 10.0)
    assert decay_small == pytest.approx(1.0, abs=1e-12)
    assert int_small == pytest.approx(10.0, rel=1e-12)

    ck = CrystalloidKinetics(central_ml=1000.0)
    dv, urine, seq = ck.step(1e14, map_mmHg=80.0, age=40.0, elimination_scale=1e-12, available_ml=5000.0)
    assert math.isfinite(dv) and math.isfinite(urine) and math.isfinite(seq)
    assert ck.central_ml + ck.interstitial_ml + urine + seq == pytest.approx(1000.0, rel=1e-9)


@pytest.mark.invariant
def test_furosemide_dt_invariance_stewart_charge_and_hepatic_pk(engine_factory, advance_time):
    """Furosemide diuresis and electrolytes are dt-invariant across peak excretion, conserve Stewart
    strong-ion charge, and keep renal tubular clearance invariant to hepatic impairment and temperature."""
    dt_outcomes = {}
    for dt in (0.5, 2.0):
        eng = engine_factory(
            config=SimulationConfig(mode="awake", maintenance_fluid_ml_hr=0.0, rng_seed=1), start=True,
        )
        eng.give_drug_bolus("furosemide", 40.0)
        advance_time(eng, 900.0, dt=dt, monitors=False)
        dt_outcomes[dt] = (
            eng.state.urine_out_ml,
            eng.state.potassium,
            eng.state.chloride,
            eng.state.base_excess,
        )
    assert dt_outcomes[0.5][0] > 250.0
    assert dt_outcomes[0.5][0] == pytest.approx(dt_outcomes[2.0][0], rel=0.01)
    assert dt_outcomes[0.5][1] == pytest.approx(dt_outcomes[2.0][1], abs=0.01)
    assert dt_outcomes[0.5][2] == pytest.approx(dt_outcomes[2.0][2], abs=0.05)
    assert dt_outcomes[0.5][3] == pytest.approx(dt_outcomes[2.0][3], abs=0.05)

    # Stewart strong-ion conservation during loop-diuretic urine loss (accounting for
    # excreted basal endogenous fixed acid leaving with its own unmeasured anions).
    fb = FluidBalance(70.0, 5000.0, 2000.0)
    def _charge(f: FluidBalance) -> float:
        retained_fixed_acid = f.fixed_acid_mmol - (f.net_acid_excretion_mmol - f.renal_base_meq)
        return (
            f.amounts["sodium"] + f.amounts["potassium"]
            + 2.0 * f.amounts["calcium"] + 2.0 * f.amounts["magnesium"]
            - f.amounts["chloride"] - retained_fixed_acid - f.base_meq
        )
    c0 = _charge(fb)
    for _ in range(60):
        fb.lose_loop_diuretic_urine(20.0)
        fb.step(
            60.0, ph=7.44, paco2=40.0, resting_paco2=40.0,
            renal_function=1.0, renal_perfusion=1.0, hepatic_function=1.0,
            oxygen_supply=1.0, epinephrine=0.0,
        )
    assert fb.net_acid_excretion_mmol > fb.renal_base_meq
    assert _charge(fb) == pytest.approx(c0, abs=1e-6)

    # Isolated hepatic impairment and core temperature leave renal furosemide tubular clearance unchanged;
    # elderly tubular clearance tracks creatinine clearance with age-invariant nonrenal clearance
    # (Andreasen 1983; Kerremans 1983; Mühlberg 1986; Van Wart 2014).
    from anasim.patient.pk_models import FurosemidePK

    f_norm = FurosemidePK(Patient(hepatic_function=1.0, renal_function=1.0))
    f_hep = FurosemidePK(Patient(hepatic_function=0.5, renal_function=1.0))
    assert f_hep.renal_clearance_l_min == pytest.approx(f_norm.renal_clearance_l_min, rel=1e-9)
    f_norm.update_hemodynamics(1.0, 1.0, temp_c=39.0)
    assert f_norm.renal_clearance_l_min == pytest.approx(f_hep.renal_clearance_l_min, rel=1e-9)

    f_young = FurosemidePK(Patient(age=27.0, weight=71.0, creatinine_clearance_ml_min=135.0))
    f_old = FurosemidePK(Patient(age=64.0, weight=76.0, creatinine_clearance_ml_min=95.0))
    f_same_crcl_40 = FurosemidePK(Patient(age=40.0, weight=70.0, creatinine_clearance_ml_min=58.0))
    f_same_crcl_80 = FurosemidePK(Patient(age=80.0, weight=70.0, creatinine_clearance_ml_min=58.0))
    assert f_old.renal_clearance_l_min == pytest.approx(f_young.renal_clearance_l_min * (95.0 / 135.0), rel=1e-6)
    assert f_same_crcl_40.renal_clearance_l_min == pytest.approx(f_same_crcl_80.renal_clearance_l_min, rel=1e-9)
    assert f_old.cl1_base * (1.0 - f_old.renal_fraction) == pytest.approx(
        f_young.cl1_base * (1.0 - f_young.renal_fraction) * ((76.0 / 71.0) ** 0.75), rel=0.08,
    )


def _step_furo_hemo_direct(
    eng,
    seconds: float,
    *,
    pit: float = -2.0,
    ce_prop: float = 0.0,
    ce_remi: float = 0.0,
) -> None:
    """Integrate FurosemidePK + HemodynamicModel + FluidBalance at dt=10.0 s."""
    furo_pk = eng._pk_furosemide
    hemo = eng.hemo
    fb = hemo.fluids
    p = eng.patient
    remaining = float(seconds)
    while remaining > 1e-9:
        step_dt = min(10.0, remaining)
        furo_pk.step(step_dt, 0.0)
        hemo.step(
            step_dt, ce_prop, ce_remi, 0.0, pit, 40.0, 95.0, ph=7.40,
            ce_furosemide_veno=furo_pk.state.ce_cv,
            furosemide_er_mcg_min=furo_pk.urinary_excretion_rate_mcg_min,
        )
        fb.step(
            step_dt, ph=7.40, paco2=40.0, resting_paco2=40.0,
            renal_function=p.renal_function,
            renal_clearance_factor=p.renal_clearance_factor,
            renal_perfusion=hemo.renal_perfusion,
            hepatic_function=p.hepatic_function,
            oxygen_supply=1.0, epinephrine=0.0,
        )
        remaining -= step_dt


@pytest.mark.clinical
def test_furosemide_diuresis_starling_refill_ckd_and_evlw(engine_factory, advance_time):
    """IV furosemide produces luminal-excretion-driven diuresis with hypokalemia,
    hypochloremic contraction alkalosis (Hammarlund 1985), and plasma-oncotic Starling refill
    (Baylis and De Beer 1981; Perhonen 2001; Zdolsek 2012; Ogawa 2013; Noddeland 2025),
    blunted in CKD (Brater 1986), with early pre-diuretic LAP unloading in HFrEF (Dikshit 1973)
    and accelerated EVLW clearance in pulmonary edema (human Biddle and Yu 1979; canine Wickerts 1991)."""
    eng = engine_factory(
        config=SimulationConfig(mode="awake", maintenance_fluid_ml_hr=0.0, rng_seed=1), start=True,
    )
    fb = eng.hemo.fluids
    k0, cl0, be0 = eng.state.potassium, eng.state.chloride, eng.state.base_excess
    pv0 = fb.active_plasma_l * 1000.0
    isf0 = fb.interstitial_l * 1000.0
    tbw0 = (fb.ecf_l + fb.icf_l) * 1000.0
    eng.give_drug_bolus("furosemide", 40.0)
    # 5 min full-engine to verify wiring, then direct PK+hemo+fluids integration through 1 h, 2 h, and 4 h.
    advance_time(eng, 300.0, dt=5.0, monitors=False)
    _step_furo_hemo_direct(eng, 3299.0)
    eng.resp.sync_fluid_balance_now(eng.hemo.hb_conc, eng.hemo.get_hematocrit(), eng.hemo.blood_volume)
    advance_time(eng, 1.0, dt=1.0, monitors=False)
    norm_urine = eng.hemo.total_urine_out_ml
    dpv_1h = (fb.active_plasma_l * 1000.0 - pv0) / pv0
    alb_1h = fb.plasma_albumin_g_l
    assert 750.0 < norm_urine < 1400.0
    assert eng.state.potassium < k0 - 0.25
    assert eng.state.chloride < cl0 - 2.0
    assert eng.state.base_excess > be0 + 1.2
    assert -0.15 < dpv_1h < -0.09
    assert 46.0 < alb_1h < 51.0

    _step_furo_hemo_direct(eng, 3600.0)
    uop_2h = eng.hemo.total_urine_out_ml
    pv_share_2h = (pv0 - fb.active_plasma_l * 1000.0) / uop_2h
    isf_share_2h = (isf0 - fb.interstitial_l * 1000.0) / uop_2h
    assert pv_share_2h < 0.35 and isf_share_2h > 0.62

    _step_furo_hemo_direct(eng, 7200.0)
    uop_4h = eng.hemo.total_urine_out_ml
    dpv_4h = (fb.active_plasma_l * 1000.0 - pv0) / pv0
    isf_share_4h = (isf0 - fb.interstitial_l * 1000.0) / uop_4h
    tbw_4h = (fb.ecf_l + fb.icf_l) * 1000.0
    assert dpv_4h > dpv_1h + 0.015 and isf_share_4h > 0.68
    assert tbw_4h + uop_4h == pytest.approx(tbw0, abs=1e-4)

    # CKD (renal_function=0.25) markedly blunts diuretic response.
    ckd = engine_factory(
        config=SimulationConfig(mode="awake", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True, renal_function=0.25,
    )
    ckd.give_drug_bolus("furosemide", 40.0)
    advance_time(ckd, 300.0, dt=5.0, monitors=False)
    _step_furo_hemo_direct(ckd, 3300.0)
    assert ckd.hemo.total_urine_out_ml < 0.35 * norm_urine

    # HFrEF hypervolemic pulmonary edema: early LAP unloading and accelerated EVLW clearance.
    hf_base = engine_factory(
        config=SimulationConfig(mode="steady_state", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True, heart_failure="hfref",
    )
    hf_base.hemo.add_volume(2000.0, label="crystalloid")
    hf_base.hemo.lung_water_ml = 600.0
    advance_time(hf_base, 120.0, dt=5.0, monitors=False)
    hf_ctrl = copy.deepcopy(hf_base)
    hf_furo = copy.deepcopy(hf_base)
    lap_pre = hf_furo.hemo.state.lap
    hf_furo.give_drug_bolus("furosemide", 80.0)
    advance_time(hf_furo, 480.0, dt=5.0, monitors=False)
    advance_time(hf_ctrl, 480.0, dt=5.0, monitors=False)
    assert hf_furo.hemo.state.lap < lap_pre - 2.0
    assert hf_furo.hemo.state.lap < hf_ctrl.hemo.state.lap - 0.5
    for m in (hf_furo, hf_ctrl):
        _step_furo_hemo_direct(
            m, 3090.0,
            pit=m.state.pit, ce_prop=m.state.propofol_ce, ce_remi=m.state.remi_ce,
        )
        m.resp.sync_fluid_balance_now(m.hemo.hb_conc, m.hemo.get_hematocrit(), m.hemo.blood_volume)
        advance_time(m, 30.0, dt=5.0, monitors=False)
    assert hf_furo.hemo.lung_water_ml < hf_ctrl.hemo.lung_water_ml - 120.0
    assert hf_furo.state.sao2 > hf_ctrl.state.sao2 + 0.5


def _congested_hfref(engine_factory, rf: float):
    e = engine_factory(
        config=SimulationConfig(mode="awake", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True, heart_failure="hfref", renal_function=rf,
    )
    f = e.hemo.fluids
    f.ecf_l += 2.0
    f.amounts["sodium"] += 280.0
    f.amounts["potassium"] += 8.0
    f.amounts["chloride"] += 208.0
    f.base_meq += 80.0
    e.hemo.lung_water_ml = 400.0
    return e


@pytest.mark.clinical
def test_furosemide_congested_hfref_preserves_pv_and_clears_evlw(engine_factory, advance_time):
    """Congested HFrEF loop diuresis draws >80% of urine from ISF with near-preserved plasma volume
    and clears extravascular lung water well beyond untreated drift (Schuster 1984; Miller and
    Mullan 2014; Miller 2021)."""
    hf_ctrl = _congested_hfref(engine_factory, 1.0)
    hf_diur = copy.deepcopy(hf_ctrl)
    pv_d0 = hf_diur.hemo.fluids.active_plasma_l * 1000.0
    isf_d0 = hf_diur.hemo.fluids.interstitial_l * 1000.0
    hf_diur.give_drug_bolus("furosemide", 60.0)
    advance_time(hf_diur, 300.0, dt=5.0, monitors=False)
    advance_time(hf_ctrl, 300.0, dt=5.0, monitors=False)
    _step_furo_hemo_direct(hf_diur, 14100.0)
    _step_furo_hemo_direct(hf_ctrl, 14100.0)
    dpv_d = (hf_diur.hemo.fluids.active_plasma_l * 1000.0 - pv_d0) / pv_d0
    uop_d = hf_diur.hemo.total_urine_out_ml
    isf_share_d = (isf_d0 - hf_diur.hemo.fluids.interstitial_l * 1000.0) / uop_d
    assert uop_d > hf_ctrl.hemo.total_urine_out_ml + 1000.0
    assert abs(dpv_d) < 0.05 and isf_share_d > 0.80
    assert hf_diur.hemo.lung_water_ml < 100.0
    assert hf_diur.hemo.lung_water_ml < hf_ctrl.hemo.lung_water_ml - 100.0


@pytest.mark.clinical
def test_furosemide_nondiuretic_ckd_hfref_hemodilutes_and_clears_evlw(engine_factory, advance_time):
    """Nondiuretic CKD HFrEF hemodilutes and clears EVLW beyond untreated baseline drift via
    extrarenal venodilation and Starling refill (Schuster 1984; Miller and Mullan 2014; Miller 2021)."""
    hf_ctrl = _congested_hfref(engine_factory, 0.15)
    hf_ckd = copy.deepcopy(hf_ctrl)
    pv_c0 = hf_ckd.hemo.fluids.active_plasma_l * 1000.0
    hf_ckd.give_drug_bolus("furosemide", 40.0)
    advance_time(hf_ckd, 300.0, dt=5.0, monitors=False)
    advance_time(hf_ctrl, 300.0, dt=5.0, monitors=False)
    _step_furo_hemo_direct(hf_ckd, 14100.0)
    _step_furo_hemo_direct(hf_ctrl, 14100.0)
    dpv_c = (hf_ckd.hemo.fluids.active_plasma_l * 1000.0 - pv_c0) / pv_c0
    dpv_ctrl = (hf_ctrl.hemo.fluids.active_plasma_l * 1000.0 - pv_c0) / pv_c0
    assert 0.02 < dpv_c < 0.10 and dpv_c > dpv_ctrl + 0.015
    assert hf_ckd.hemo.lung_water_ml < 280.0
    assert hf_ckd.hemo.lung_water_ml < hf_ctrl.hemo.lung_water_ml - 30.0


@pytest.mark.clinical
def test_vasodilatory_plasma_refill_dilutes_hb_and_albumin_under_ga_only():
    """GA-induced hypotension recruits protein-free interstitial water into plasma,
    diluting Hb and albumin; supporting MAP with norepinephrine attenuates refill
    (Damén 2016; Damén 2021; Hahn 1992)."""
    pat = Patient(age=68.0, sex="male", weight=78.0, height=176.0, baseline_map=95.0, baseline_hr=68.0, baseline_hb=14.0)
    ctrl = HemodynamicModel(pat)
    ne = HemodynamicModel(pat)
    ctrl.initialize_steady_state(0.0, 0.0, 0.0)
    ne.initialize_steady_state(0.0, 0.0, 0.0)
    pv0 = ctrl.fluids.active_plasma_l
    hb0 = ctrl.hb_conc
    alb0 = ctrl.fluids.plasma_albumin_g_l
    for _ in range(180):  # 30 min GA without fluids
        ctrl.step(10.0, 3.5, 2.0, 0.0, -1.4, 40.0, 150.0)
        ne.step(10.0, 3.5, 2.0, 2.2, -1.4, 40.0, 150.0)
    dpv_ctrl = (ctrl.fluids.active_plasma_l - pv0) / pv0
    dpv_ne = (ne.fluids.active_plasma_l - pv0) / pv0
    dhb_ctrl = ctrl.hb_conc - hb0
    dalb_ctrl = ctrl.fluids.plasma_albumin_g_l - alb0
    assert 0.05 < dpv_ctrl < 0.13
    assert -1.1 < dhb_ctrl < -0.45
    assert dalb_ctrl < -2.0  # Protein-free transcapillary refill lowers plasma albumin
    assert dpv_ne < 0.55 * dpv_ctrl


@pytest.mark.clinical
@pytest.mark.invariant
def test_vasodilatory_plasma_refill_inactive_during_awake_neuraxial_hypotension():
    """GA-gated vasodilatory plasma refill stays zero during awake neuraxial hypotension
    (Hahn 1992 Group 1; Reid 2003)."""
    pat = Patient(age=45.0, sex="male", weight=75.0, height=175.0, baseline_map=90.0, baseline_hr=70.0)
    hemo = HemodynamicModel(pat)
    hemo.initialize_steady_state(0.0, 0.0, 0.0)
    for _ in range(180):
        hemo.step(
            10.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0,
            neuraxial_svr_factor=0.72,
            neuraxial_venous_pool_frac=0.06,
            neuraxial_symp_vasc_block=0.80,
        )
    assert hemo.state.map < pat.baseline_map - 10.0
    assert hemo._vasodil_refill_ml == 0.0


@pytest.mark.invariant
def test_vasodilatory_plasma_refill_reverses_on_emergence():
    """Vasodilatory plasma refill returns toward baseline after discontinuing general anesthesia."""
    pat = Patient(age=45.0, sex="male", weight=75.0, height=175.0, baseline_map=90.0, baseline_hr=70.0)
    hemo = HemodynamicModel(pat)
    hemo.initialize_steady_state(0.0, 0.0, 0.0)
    for _ in range(360):  # 60 min at propofol 4 ug/mL
        hemo.step(10.0, 4.0, 0.0, 0.0, -2.0, 40.0, 150.0)
    peak_refill = hemo._vasodil_refill_ml
    assert peak_refill > 120.0
    for _ in range(360):  # 60 min awake emergence
        hemo.step(10.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
    assert hemo._vasodil_refill_ml < 0.10 * peak_refill


@pytest.mark.invariant
def test_vasodilatory_plasma_refill_steady_state_idempotent_and_continuous():
    """Repeated initialize_steady_state calls are idempotent and continuous into step(1.0)."""
    pat = Patient(age=55.0, sex="male", weight=75.0, height=175.0, baseline_map=92.0, baseline_hr=70.0)
    hemo = HemodynamicModel(pat)
    st1 = hemo.initialize_steady_state(3.5, 2.0, 0.0, pit=-1.4)
    refill1 = hemo._vasodil_refill_ml
    bv1 = hemo.blood_volume
    st2 = hemo.initialize_steady_state(3.5, 2.0, 0.0, pit=-1.4)
    assert refill1 > 100.0
    assert hemo._vasodil_refill_ml == pytest.approx(refill1, abs=1e-6)
    assert hemo.blood_volume == pytest.approx(bv1, abs=1e-6)
    assert st2.map == pytest.approx(st1.map, abs=1e-6)
    assert st2.co == pytest.approx(st1.co, abs=1e-6)
    st_next = hemo.step(1.0, 3.5, 2.0, 0.0, -1.4, 40.0, 95.0)
    assert st_next.co == pytest.approx(st2.co, abs=0.005)
    assert st_next.map == pytest.approx(st2.map, abs=0.05)


@pytest.mark.invariant
def test_vasodilatory_refill_hemorrhage_handoff_tamponade_and_conservation():
    """Hemorrhage under GA hands off to Starling refill without sign inversion or hypovolemic
    plasma dumping on pressor rescue/emergence, open CPB drainage freezes refill, repeated
    hemorrhage/transfusion cycles do not pump ISF into BV, high-RAP tamponade blocks refill,
    and plasma/RBC volume accounting and initialize_steady_state stay consistent."""
    pat = Patient(age=45.0, sex="male", weight=75.0, height=175.0, baseline_map=92.0, baseline_hr=70.0)
    m_ga = HemodynamicModel(pat)
    m_ga.initialize_steady_state(3.5, 2.0, 0.0, pit=-1.4)
    m_on = copy.deepcopy(m_ga)
    m_off = HemodynamicModel(pat, replace(HemodynamicConfig(), vasodil_refill_pv_per_mmhg=0.0))
    m_off.initialize_steady_state(3.5, 2.0, 0.0, pit=-1.4)
    vr0 = m_on._vasodil_refill_ml
    assert vr0 > 150.0
    m_on.add_volume(-1000.0)
    m_off.add_volume(-1000.0)
    assert m_on._vasodil_refill_ml == pytest.approx(vr0, abs=1e-6)
    for _ in range(15):  # 15 min unreplaced hemorrhage under GA
        st_on = m_on.step(60.0, 3.5, 2.0, 0.0, -1.4, 40.0, 150.0)
        st_off = m_off.step(60.0, 3.5, 2.0, 0.0, -1.4, 40.0, 150.0)
    # Hypovolemia freezes inward recruitment while preserving exact 1:1 preload deficit.
    assert m_on._vasodil_refill_ml == pytest.approx(vr0, abs=1.0)
    assert st_on.map >= st_off.map - 0.5
    # Norepinephrine rescue during hypovolemia must not dump plasma back into ISF.
    bv_before_ne = m_on.blood_volume
    for _ in range(10):
        m_on.step(60.0, 3.5, 2.0, 4.0, -1.4, 40.0, 150.0)
    assert m_on.blood_volume >= bv_before_ne - 15.0
    # Resuscitate and emerge (90 min allows ce_prop_cv washout + tau_out reversal);
    # verify BV matches FluidBalance mass accounting.
    m_on.add_volume(1000.0, hematocrit=0.38, label="blood")
    for _ in range(90):
        m_on.step(60.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
    assert m_on._vasodil_refill_ml < 15.0
    fb_bv = (m_on.fluids.plasma_l + m_on.fluids.red_cells_l) * 1000.0
    assert m_on.blood_volume == pytest.approx(fb_bv, abs=1e-3)

    # Open CPB drainage freezes refill tag (no second recruitment on weaning or emergence hypertension).
    m_cpb = copy.deepcopy(m_ga)
    vr_pre_cpb = m_cpb._vasodil_refill_ml
    for _ in range(60):
        m_cpb.step(60.0, 3.5, 2.0, 0.0, -1.4, 40.0, 150.0, cpb_open_drainage=True)
    assert m_cpb._vasodil_refill_ml == pytest.approx(vr_pre_cpb, abs=1e-6)
    for _ in range(30):
        m_cpb.step(60.0, 3.5, 2.0, 0.0, -1.4, 40.0, 150.0, cpb_open_drainage=False)
    assert m_cpb._vasodil_refill_ml <= vr_pre_cpb + 15.0
    for _ in range(70):
        st_em = m_cpb.step(60.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
    assert abs(st_em.map - pat.baseline_map) < 4.0
    assert m_cpb.blood_volume <= m_cpb.blood_volume_0 + 25.0

    # Repeated hemorrhage/transfusion cycles under GA must not pump ISF infinitely into BV.
    m_cyc = copy.deepcopy(m_ga)
    bv_cyc0 = m_cyc.blood_volume
    for _ in range(3):
        m_cyc.add_volume(-600.0)
        for _ in range(30):
            m_cyc.step(60.0, 3.5, 2.0, 0.0, -1.4, 40.0, 150.0)
        m_cyc.add_volume(600.0, hematocrit=0.40, label="blood")
        for _ in range(30):
            m_cyc.step(60.0, 3.5, 2.0, 0.0, -1.4, 40.0, 150.0)
    assert m_cyc.blood_volume <= bv_cyc0 + 30.0

    # High-RAP obstructive shock (tamponade) blocks inward vasodilatory refill.
    m_tamp = HemodynamicModel(pat)
    m_tamp.initialize_steady_state(0.0, 0.0, 0.0)
    for _ in range(30):
        m_tamp.step(60.0, 3.5, 2.0, 0.0, -1.4, 40.0, 150.0, tamponade_p_peri_mmhg=16.0)
    assert m_tamp._last_rap > 12.0
    assert m_tamp._vasodil_refill_ml < 1.0

    # Floor-clamped initialize_steady_state keeps HemodynamicModel and FluidBalance synced.
    m_low = HemodynamicModel(pat)
    m_low.initialize_steady_state(3.5, 2.0, 0.0)
    m_low.add_volume(-(m_low.blood_volume - 600.0))
    m_low.initialize_steady_state(0.0, 0.0, 0.0)
    assert m_low.blood_volume == pytest.approx((m_low.fluids.plasma_l + m_low.fluids.red_cells_l) * 1000.0, abs=1e-3)
    assert m_low.red_cell_volume_ml / m_low.blood_volume <= 0.70 + 1e-6

    # Changing stressed-volume partition changes venous preload without altering coag volume exclusion.
    m_s0 = HemodynamicModel(pat, replace(HemodynamicConfig(), vasodil_refill_stressed_fraction=0.0))
    m_s30 = HemodynamicModel(pat, replace(HemodynamicConfig(), vasodil_refill_stressed_fraction=0.30))
    m_s0.initialize_steady_state(3.5, 2.0, 0.0, pit=-1.4)
    m_s30.initialize_steady_state(3.5, 2.0, 0.0, pit=-1.4)
    assert m_s30._vasodil_unstressed_ml < m_s0._vasodil_unstressed_ml
    assert m_s30.coag_blood_volume_ml == pytest.approx(m_s0.coag_blood_volume_ml, abs=2.0)
    assert m_s30.coag_plasma_volume_ml == pytest.approx(m_s0.coag_plasma_volume_ml, abs=2.0)

    # Low-dose initialize_steady_state is idempotent and GA -> awake clears refill tag even when hypovolemic.
    m_id = HemodynamicModel(pat)
    m_id.initialize_steady_state(0.5, 0.0, 0.0, pit=-1.4)
    vr_first = m_id._vasodil_refill_ml
    m_id.initialize_steady_state(0.5, 0.0, 0.0, pit=-1.4)
    assert m_id._vasodil_refill_ml == pytest.approx(vr_first, abs=1e-6)
    m_aw = HemodynamicModel(pat)
    m_aw.initialize_steady_state(3.5, 2.0, 0.0, pit=-1.4)
    m_aw.add_volume(-1500.0)
    m_aw.initialize_steady_state(0.0, 0.0, 0.0, pit=4.0)
    assert m_aw._vasodil_refill_ml == 0.0
    assert m_aw._vasodil_ga_gate == 0.0


@pytest.mark.invariant
def test_stored_blood_k_disequilibrium_and_hypothermic_k_shift():
    """Stored-blood rapid K+ disequilibrium and reversible hypothermic K+ shift/rebound."""
    # 1. Rapid stored-blood transfusion produces transient central hyperkalemic disequilibrium.
    fb = FluidBalance(70.0, 4900.0, 2000.0)
    fb.infuse(1000.0, 1000.0, 0.55, "blood")
    assert fb.arterial_potassium > fb.amounts["potassium"] / fb.ecf_l + 0.30

    # 2. Hypothermia sequesters K+ intracellularly and rebounds on rewarming.
    fb_t = FluidBalance(70.0, 4900.0, 2000.0)
    k0 = fb_t.concentration("potassium")
    for _ in range(90):
        fb_t.step(
            60.0, temp_c=29.0, ph=7.4, paco2=40.0, resting_paco2=40.0,
            renal_function=1.0, renal_perfusion=1.0, hepatic_function=1.0,
            oxygen_supply=1.0, epinephrine=0.0,
        )
    k_cold = fb_t.concentration("potassium")
    for _ in range(120):
        fb_t.step(
            60.0, temp_c=37.0, ph=7.4, paco2=40.0, resting_paco2=40.0,
            renal_function=1.0, renal_perfusion=1.0, hepatic_function=1.0,
            oxygen_supply=1.0, epinephrine=0.0,
        )
    assert k_cold < k0 - 0.50
    assert abs(fb_t.concentration("potassium") - k0) < 0.25


@pytest.mark.clinical
def test_drobin_1999_hemorrhage_suppresses_crystalloid_diuresis():
    """Drobin and Hahn 1999 (n=10 crossover men, 25 mL/kg Ringer's acetate over 30 min after 0/450/900 mL bleed;
    modeled with balanced crystalloid): renal elimination k_r fell -59% at 450 mL and -68% at 900 mL despite modest MAP reduction."""
    patient = Patient(age=28.0, weight=76.0, height=178.0, sex="male")
    uops = []
    for bleed_ml in (0.0, 450.0, 900.0):
        hemo = HemodynamicModel(patient)
        hemo.step(0.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
        if bleed_ml > 0.0:
            hemo.add_volume(-bleed_ml)
            for _ in range(6):
                hemo.step(10.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
        u0 = hemo.total_urine_out_ml
        bolus_ml = 25.0 * 76.0
        for _ in range(30):
            hemo.add_volume(bolus_ml / 30.0, label="crystalloid")
            for _ in range(6):
                hemo.step(10.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
        for _ in range(150 * 6):
            hemo.step(10.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
        uops.append(hemo.total_urine_out_ml - u0)
    assert uops[0] > uops[1] > uops[2]
    assert uops[2] < 0.68 * uops[0]


@pytest.mark.invariant
def test_furosemide_pk_scales_clearance_and_crcl_by_lean_body_size():
    """FurosemidePK clearance scales with lean body size and fixed CrCl implies higher renal_function in smaller patients."""
    from anasim.patient.pk_models import FurosemidePK

    f_small = FurosemidePK(Patient(sex="female", weight=50.0, height=155.0))
    f_large = FurosemidePK(Patient(sex="male", weight=100.0, height=185.0))
    assert f_small.cl1 < f_large.cl1
    small_85 = Patient(sex="female", weight=50.0, height=155.0, creatinine_clearance_ml_min=85.0)
    large_85 = Patient(sex="male", weight=100.0, height=185.0, creatinine_clearance_ml_min=85.0)
    assert small_85.renal_function > large_85.renal_function + 0.15


@pytest.mark.invariant
def test_third_space_refill_respects_isf_floor_and_furosemide_crcl_bit_identity():
    """Third-space refill respects the 1 mL ISF floor while conserving blood volume exactly,
    and FurosemidePK is bit-identical between imputed and explicit creatinine_clearance."""
    from anasim.patient.pk_models import FurosemidePK

    # 1. Third-space refill clamped at 1 mL ISF floor preserves BV == (plasma_l + red_cells_l) * 1000.
    hm = HemodynamicModel(Patient())
    hm.initialize_steady_state(0.0, 0.0, 0.0)
    hm.add_volume(-1000.0)
    hm.total_third_space_ml = 1500.0
    hm._protein_third_space_ml = 500.0
    hm.fluids.ecf_l = hm.fluids.plasma_l + 0.002  # 2 mL ISF (1 mL above the 1e-3 L floor)
    bv_before = hm.blood_volume
    hm.step(60.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
    assert hm.fluids.interstitial_l >= 1e-3 - 1e-9
    assert hm.blood_volume - bv_before <= 1.0 + 1e-6
    assert hm.blood_volume == pytest.approx(
        (hm.fluids.plasma_l + hm.fluids.red_cells_l) * 1000.0, abs=1e-6,
    )

    # 2. FurosemidePK imputed vs explicit CrCl bit-identity across body sizes.
    for age, weight, height, sex in (
        (35.0, 50.0, 160.0, "female"),
        (50.0, 110.0, 182.0, "male"),
        (55.0, 150.0, 175.0, "male"),
    ):
        p_imp = Patient(age=age, weight=weight, height=height, sex=sex)
        p_exp = Patient(
            age=age, weight=weight, height=height, sex=sex,
            creatinine_clearance_ml_min=p_imp.creatinine_clearance(),
        )
        f_imp, f_exp = FurosemidePK(p_imp), FurosemidePK(p_exp)
        assert f_imp.cl1 == pytest.approx(f_exp.cl1, rel=1e-12, abs=1e-12)
        assert f_imp.v1 == pytest.approx(f_exp.v1, rel=1e-12, abs=1e-12)
        assert f_imp.v2 == pytest.approx(f_exp.v2, rel=1e-12, abs=1e-12)
        assert f_imp.cl2 == pytest.approx(f_exp.cl2, rel=1e-12, abs=1e-12)
        assert f_imp.renal_fraction == pytest.approx(f_exp.renal_fraction, rel=1e-12, abs=1e-12)
        assert f_imp.renal_clearance_l_min == pytest.approx(f_exp.renal_clearance_l_min, rel=1e-12, abs=1e-12)
