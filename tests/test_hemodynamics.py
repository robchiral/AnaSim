import copy
import math
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from anasim.core.enums import RhythmType
from anasim.core.projection import stimulus_tolerance
from anasim.core.runtime import step_disturbances
from anasim.core.state import SimulationConfig
from anasim.monitors.arterial import ArterialWaveformRenderer
from anasim.monitors.cardiac_cycle import CardiacCycle
from anasim.patient.patient import Patient
from anasim.patient.pd.anesthesia import opioid_equivalent
from anasim.patient.pk_models import (
    AmiodaronePK,
    NorepinephrinePK,
    PhenylephrinePK,
    PropofolPKEleveld,
)
from anasim.physiology.disturbances import Disturbances
from anasim.physiology.hemo_config import HemodynamicConfig
from anasim.physiology.hemodynamics import HemodynamicModel
from anasim.physiology.thermal import ThermalModel
from tests.intubation_replays import (
    BILLARD_CASES,
    POTERMAN_ARMS,
    SAWANO_CASES,
    SJOEN_2023_ARMS,
    SJOEN_ARMS,
    replay_billard,
    replay_poterman,
    replay_sawano,
    replay_sjoen,
)


def _model(sepsis_severity: float = 0.0) -> HemodynamicModel:
    model = HemodynamicModel(Patient(age=40, weight=70, sex="male"))
    model.sepsis_severity = sepsis_severity
    return model


def _steady_exposure(**ce: Any):
    model = _model()
    base = model.step(1.0, 0, 0, 0, -2, 40, 95)
    for _ in range(60):
        state = model.step(1.0, 0, 0, 0, -2, 40, 95, **ce)
    return base, state


def _intubation_peaks(age: float, propofol: float = 3.4, sevo: float = 0.0) -> tuple[float, float]:
    """Peak HR and MAP rises over an unstimulated control at fixed exposure."""
    models = [HemodynamicModel(Patient(age=age)) for _ in range(2)]
    for model in models:
        model.initialize_steady_state(propofol, 0.0, 0.0, mac_sevo=sevo)
    stimulus = Disturbances("stim_intubation_pulse")
    hr_rise = map_rise = 0.0
    for index in range(600):
        effects = stimulus.compute_average(index * 0.2, (index + 1) * 0.2)
        stimulated = models[0].step(
            0.2, propofol, 0.0, 0.0, -2.0, 40.0, 95.0,
            dist_hr=effects.hr, dist_sv=effects.sv, dist_svr=effects.svr, mac_sevo=sevo,
        )
        control = models[1].step(0.2, propofol, 0.0, 0.0, -2.0, 40.0, 95.0, mac_sevo=sevo)
        hr_rise = max(hr_rise, stimulated.hr - control.hr)
        map_rise = max(map_rise, stimulated.map - control.map)
    return hr_rise, map_rise


@pytest.mark.clinical
def test_age_blunts_intubation_tachycardia_with_a_retained_pressor_response():
    """Bullington 1989: less tachycardia with age, with a retained BP response.

    The study used thiopental, so only direction is checked.
    """
    younger, older = _intubation_peaks(30), _intubation_peaks(65)
    assert 0.0 < older[0] < younger[0]
    assert younger[1] > 10.0 and older[1] > 10.0


@pytest.mark.clinical
@pytest.mark.parametrize("age,propofol,sevo,hr_peak,map_peak", [
    (39, 3.4, 0.0, 36.0, 35.0),
    (28, 0.0, 1.0, 38.0, 40.0),
])
def test_intubation_retains_ebert_peak_response(age, propofol, sevo, hr_peak, map_peak):
    """Ebert 1992 Fig. 7 and 1995 Fig. 3: no-opioid peak rises at fixed
    exposures. The 8 bpm/mmHg bounds allow for reading values from the figures.
    """
    hr_rise, map_rise = _intubation_peaks(age, propofol, sevo)
    assert hr_rise == pytest.approx(hr_peak, abs=8.0)
    assert map_rise == pytest.approx(map_peak, abs=8.0)


@pytest.mark.invariant
@pytest.mark.parametrize("renal_function", [1.0, 0.4])
def test_urine_output_tapers_with_pressure_and_preserves_fluid_balance(renal_function):
    patient = Patient(renal_function=renal_function)
    rates = []
    for pressure in (20.0, 40.0, 60.0, 65.0, 90.0):
        model = HemodynamicModel(patient)
        model._prev_map = pressure
        before = model.blood_volume
        model.step(0.5, 0, 0, 0, -2, 40, 95)
        urine = model.total_urine_out_ml
        assert before - model.blood_volume == pytest.approx(urine)
        rates.append(urine * 7200 / patient.weight)
    assert rates[0] == 0.0
    assert rates[0] < rates[1] < rates[2] < rates[3]
    assert 0.4 * renal_function < rates[2] < 0.5 * renal_function
    assert rates[3] == rates[4] == pytest.approx(0.5 * renal_function)


@pytest.mark.clinical
@pytest.mark.invariant
def test_crystalloid_distribution_pressure_age_and_component_conservation():
    """Hahn 2017: Ringer's distributes over time; low MAP and age slow urine.
    Hahn 2021: low MAP also slows distribution, so more stays intravascular.
    Blood loss removes mixed cells and Hb, while water exchange preserves them.
    """
    outcomes = {}
    for age, pressure, dt in ((30, 50, 0.5), (30, 100, 0.5), (70, 100, 0.5), (30, 100, 0.2)):
        model = HemodynamicModel(Patient(age=age), HemodynamicConfig(uop_ml_kg_hr=0.0, third_space_refill_tau_hr=0.0))
        baseline = model.blood_volume
        hemoglobin, cells = model.hb_mass, model.red_cell_volume_ml
        for _ in range(round(1800 / dt)):
            model.add_volume(1000 / 1800 * dt)
            model._prev_map = pressure  # Match the pressure-conditioned volume-kinetic experiment.
            model.step(dt, 0, 0, 0, -2, 40, 95)
        blood_gain = model.blood_volume - baseline
        assert 300.0 < blood_gain < (950.0 if pressure < 81.3 else 600.0)
        assert blood_gain + model.crystalloid.interstitial_ml + model.total_third_space_ml + model.lung_water_ml + model.total_urine_out_ml == pytest.approx(1000, abs=1e-7)
        assert model.hb_conc * model.blood_volume / 100 == pytest.approx(hemoglobin)
        assert model.get_hematocrit() * model.blood_volume == pytest.approx(cells)
        outcomes[age, pressure, dt] = blood_gain, model.total_urine_out_ml
        # Redistribution persists after the infusion stops.
        if dt == 0.5:
            for _ in range(3600):
                model._prev_map = pressure
                model.step(0.5, 0, 0, 0, -2, 40, 95)
            assert model.blood_volume - baseline < blood_gain
    assert outcomes[30, 50, 0.5][1] < 0.1 * outcomes[30, 100, 0.5][1]
    assert outcomes[30, 50, 0.5][0] > outcomes[30, 100, 0.5][0] + 100.0
    assert outcomes[70, 100, 0.5][1] < 0.4 * outcomes[30, 100, 0.5][1]
    # Infusion enters at the start of each step, giving a half-step timing error.
    assert outcomes[30, 100, 0.2] == pytest.approx(outcomes[30, 100, 0.5], abs=0.3)


@pytest.mark.invariant
@pytest.mark.parametrize(("hematocrit", "dt"), [(0.24, 1.0), (0.32, 2.0)])
def test_transfusion_preserves_donor_cells_and_hemoglobin(
    engine_factory, advance_time, hematocrit, dt,
):
    """The same PRBC unit adds the same Hb to normochromic and hypochromic anemia.

    Hemorrhage removes both red cells and Hb; crystalloid and urine change
    their concentrations without changing their amounts.
    """
    engine = engine_factory(start=True, baseline_hb=8.0, baseline_hct=hematocrit)
    engine.set_continuous_fluid_rate(0.0)
    model = engine.hemo
    remaining_volume = model.blood_volume - 1000.0
    expected_hb_g = 8.0 * remaining_volume / 100.0
    expected_cells_ml = hematocrit * remaining_volume
    model.add_volume(-1000.0)

    engine.give_blood(300.0, hematocrit=0.55)
    engine.give_fluid(500.0)
    advance_time(engine, 300.0, dt=dt, monitors=False)
    expected_hb_g += 55.0  # 300 mL at Hct 0.55 and donor MCHC 33.33 g/dL.
    expected_cells_ml += 165.0
    assert model.total_blood_in_ml == pytest.approx(300.0)
    assert engine.state.hb_g_dl * engine.state.blood_volume / 100.0 == pytest.approx(expected_hb_g)
    assert engine.state.hct * engine.state.blood_volume == pytest.approx(expected_cells_ml)
    assert model.total_urine_out_ml > 0.0

    # Subsequent bleeding removes the mixed donor and recipient cells.
    remaining_fraction = 1.0 - 300.0 / model.blood_volume
    model.add_volume(-300.0)
    advance_time(engine, 10.0, dt=dt, monitors=False)
    assert engine.state.hb_g_dl * engine.state.blood_volume / 100.0 == pytest.approx(expected_hb_g * remaining_fraction)
    assert engine.state.hct * engine.state.blood_volume == pytest.approx(expected_cells_ml * remaining_fraction)


@pytest.mark.clinical
def test_sjoen_remifentanil_doses_give_the_same_induction_fall():
    """Sjøen 2024: remifentanil doses giving peak effect-site concentrations of 2,
    4, and 8 ng/mL with propofol 1.8 mg/kg lowered invasive SAP 30-32% (SD 6-7%),
    with no dose effect and no paradoxical SVR elevation across opioid doses.
    Uses wide regression guards (±2 between-patient SD) for fast CI checks; the
    statistical benchmark (SE + study discrepancy tau, with empirical arterial
    noise) lives in validation/calibration/literature_runner.py.
    """
    results = [replay_sjoen(arm, dt=1.0) for arm in SJOEN_ARMS]
    falls = [res["sap"] for res in results]
    svr_nadir = [res["svr_at_sap_nadir"] for res in results]
    svr_peaks = [res["svr_max"] for res in results]
    for fall, arm in zip(falls, SJOEN_ARMS, strict=True):
        assert fall == pytest.approx(arm.sap_change, abs=2 * 6.6)
    assert abs(falls[2] - falls[0]) < 6.0
    assert all(val < 1.0 for val in svr_nadir)
    assert all(peak < 2.0 for peak in svr_peaks)
    assert abs(svr_nadir[2] - svr_nadir[0]) < 5.0


@pytest.mark.clinical
def test_sjoen_doubled_propofol_deepens_the_induction_fall():
    """Sjøen 2023: propofol 1.4 or 2.7 mg/kg with remifentanil near 2 mcg/kg
    lowered invasive SAP 31 ± 6.6% and 36 ± 7.3%. Uses wide ±2 SD regression
    guards here; formal z-score evaluation lives in literature_runner.py.
    """
    low, high = (replay_sjoen(arm, dt=1.0)["sap"] for arm in SJOEN_2023_ARMS)
    assert low == pytest.approx(SJOEN_2023_ARMS[0].sap_change, abs=2 * 6.6)
    assert high == pytest.approx(SJOEN_2023_ARMS[1].sap_change, abs=2 * 7.3)
    assert high < low


def _pressures(model, renderer, cycle, state, seed=False):
    sample = cycle.seed(state.hr, RhythmType.SINUS) if seed else cycle.step(1.0, state.hr, state.rhythm_type)
    return renderer.step(sample, state.map, state.sv)


@pytest.mark.clinical
def test_ebert_propofol_induction_without_opioid():
    """Ebert 1992, unpremedicated patients aged about 37: propofol 2.5 mg/kg
    then 200 mcg/kg/min lowered SBP 27 and DBP 7-8 mmHg (MAP 16%) by 3-4 min;
    replayed here to confirm MAP fall within 10-30% and SBP falling more steeply than DBP.
    """
    patient = Patient(age=37, weight=81, height=176, sex="male", baseline_map=88.4, baseline_hr=61.5)
    model = HemodynamicModel(patient)
    pk = PropofolPKEleveld(patient, concomitant_opioids=False)
    renderer, cycle = ArterialWaveformRenderer(age=37), CardiacCycle(np.random.default_rng(0))
    awake = model.step(0.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
    baseline = _pressures(model, renderer, cycle, awake, seed=True)
    for second in range(240):
        rate = 2.5 * 81 / 20.0 if second < 20 else 0.2 * 81 / 60.0
        state = model.step(1.0, pk.step(1.0, rate).c1, 0.0, 0.0, -2.0, 40.0, 95.0, remifentanil_cp=0.0)
        pressure = _pressures(model, renderer, cycle, state)
    sbp_fall, dbp_fall = baseline.systolic - pressure.systolic, baseline.diastolic - pressure.diastolic
    assert 10.0 < 100.0 * (1.0 - state.map / awake.map) < 30.0
    assert sbp_fall > 1.5 * dbp_fall


@pytest.mark.clinical
def test_morley_propofol_fall_grows_with_preinduction_pressure():
    """Morley 2010, non-hypertensive adults aged about 38 without opioid: propofol
    40 mg/kg/h until BIS 50 (mean 2.0 mg/kg, so 3 min), then 8 mg/kg/h. The
    largest of 15 one-minute MAP readings fell 25.6% (SD 7.3), 0.44 points more
    per mmHg of baseline, about 0.33 after regression to the mean from a single
    baseline reading.
    """
    falls = {}
    for baseline_map in (80.0, 97.0, 115.0):
        patient = Patient(age=38, weight=72, height=165, sex="female", baseline_map=baseline_map, baseline_hr=75)
        model = HemodynamicModel(patient)
        pk = PropofolPKEleveld(patient, concomitant_opioids=False)
        awake = model.step(0.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0).map
        pressures = []
        for second in range(900):
            rate = (40.0 if second < 180 else 8.0) * 72 / 3600.0
            pressures.append(model.step(1.0, pk.step(1.0, rate).c1, 0.0, 0.0, -2.0, 40.0, 95.0).map)
        readings = [np.mean(pressures[minute * 60 - 40:minute * 60]) for minute in range(1, 16)]
        falls[baseline_map] = 100.0 * (1.0 - min(readings) / awake)
    assert falls[97.0] == pytest.approx(25.6, abs=2 * 7.3)
    assert 0.2 < (falls[115.0] - falls[80.0]) / 35.0 < 0.45


@pytest.mark.clinical
def test_poterman_high_dose_remifentanil_with_and_without_atropine():
    """Poterman 2017 Table 2: propofol Ce 2.5 mcg/mL and remifentanil Ce 8 ng/mL
    lowered MAP by a median 37 mmHg (IQR 31-41) and HR by 19 ± 11 bpm at 10 min.
    Methylatropine at induction (replayed with atropine) kept HR unchanged
    (0 ± 13 bpm) and limited the MAP fall to 24 mmHg (IQR 21-40). Uses wide
    ±2 SD regression guards here (taking MAP SD ≈ IQR / 1.35); formal z-score
    evaluation lives in validation/calibration/literature_runner.py.
    """
    results = {name: replay_poterman(arm) for name, arm in POTERMAN_ARMS.items()}
    for name, arm in POTERMAN_ARMS.items():
        map_change, hr_change = results[name]
        spread = (arm.map_change[2] - arm.map_change[1]) / 1.35
        assert map_change == pytest.approx(arm.map_change[0], abs=2 * spread)
        assert hr_change == pytest.approx(arm.hr_change[0], abs=2 * arm.hr_change[1])
    assert results["atropine"][0] > results["saline"][0]
    assert results["atropine"][1] > results["saline"][1]


def _kazama_sbp(age, target, ic50, gamma):
    """Model SBP fall (%) after 25 min at constant plasma propofol, and the fall
    the Kazama 1999 curve predicts as a share of the fall from baseline to 80 mmHg."""
    patient = Patient(age=age, weight=70, height=170, sex="male", baseline_map=(130.0 + 2.0 * 80.0) / 3.0)
    hemo = HemodynamicModel(patient)
    nore = NorepinephrinePK(patient)
    nore.equilibrate_endogenous()
    hemo.initialize_steady_state(0.0, 0.0, nore.state.ce)
    renderer = ArterialWaveformRenderer(age=age)
    cycle = CardiacCycle(np.random.default_rng(0))
    s0 = hemo.state
    baseline = renderer.step(
        cycle.seed(s0.hr, RhythmType.SINUS), s0.map, s0.sv, pulse_pressure_factor=s0.pulse_pressure_factor,
    ).systolic
    nore.update_propofol(target)
    for _ in range(1500):
        nore.step(1.0, 0.0)
        state = hemo.step(1.0, target, 0.0, nore.state.ce, -2.0, 40.0, 95.0, remifentanil_cp=0.0)
    sbp = renderer.step(
        cycle.seed(state.hr, state.rhythm_type), state.map, state.sv,
        pulse_pressure_factor=state.pulse_pressure_factor,
    ).systolic
    expected = 100.0 * (1.0 - 80.0 / baseline) * target**gamma / (ic50**gamma + target**gamma)
    return 100.0 * (1.0 - sbp / baseline), expected


@pytest.mark.clinical
@pytest.mark.parametrize("age,ic50,gamma", [(30, 4.61, 1.75), (50, 4.13, 2.12), (65, 3.96, 1.64)])
def test_kazama_equilibrated_propofol_sbp_by_age(age, ic50, gamma):
    """Kazama 1999 Table 2: SBP after 22-28 min at constant plasma propofol, with
    these IC50s and slopes."""
    for target in (4.0, 6.0):
        fall, expected = _kazama_sbp(age, target, ic50, gamma)
        assert fall == pytest.approx(expected, abs=8.0)


@pytest.mark.clinical
def test_kazama_oldest_group_falls_further():
    """Kazama 1999: at 70-85 years (mean 79) the SBP IC50 was 2.09 mcg/mL (SE
    0.19, n=10), below the 3.96 at 60-69. At 4 mcg/mL the fall exceeds the curve
    at IC50 plus 2 SD."""
    fall, bound = _kazama_sbp(79, 4.0, 2.09 + 2.0 * 0.19 * 10**0.5, 1.98)
    younger, _ = _kazama_sbp(65, 4.0, 3.96, 1.64)
    assert fall > bound
    assert fall > younger


def test_pressors_raise_svr_without_beta_effects():
    base, phenyl = _steady_exposure(ce_phenyl=100.0)
    assert phenyl.map > base.map + 10.0
    assert phenyl.svr > base.svr + 4.0
    # Reflex slowing can raise output SV through filling, without beta inotropy.
    assert phenyl.sv_star < base.sv_star
    assert phenyl.hr < base.hr
    assert phenyl.co < base.co

    base, vaso = _steady_exposure(ce_vaso=40.0)
    assert vaso.map > base.map + 5.0
    assert vaso.svr > base.svr * 1.1
    assert vaso.hr <= base.hr + 0.5


@pytest.mark.clinical
def test_propofol_changes_venous_pressure_and_resistance_without_losing_blood():
    """de Wit 2016, Table 1: relative MSFP and Rvr at Cp 3 and 6.5 mcg/mL."""
    observations = []
    for propofol in (3.0, 6.5):
        model = HemodynamicModel(Patient(age=62), replace(HemodynamicConfig(), vol_clearance=0.0))
        volume, hemoglobin = model.blood_volume, model.hb_mass
        model.initialize_steady_state(propofol, 0.0, 0.0)
        for _ in range(600):
            state = model.step(1.0, propofol, 0.0, 0.0, -2.0, 40.0, 95.0)
        assert model.blood_volume == pytest.approx(volume)
        assert model.hb_mass == pytest.approx(hemoglobin)
        observations.append((state.mcfp, model.venous_return_resistance))
    low, high = observations
    assert high[0] / low[0] == pytest.approx(21.4 / 27.9, rel=0.05)
    assert high[1] / low[1] == pytest.approx(2.6 / 3.7, rel=0.05)


@pytest.mark.clinical
def test_phenylephrine_output_response_depends_on_preload():
    """Rebet 2016: 1.4 mcg/kg (99 mcg) phenylephrine lowers CO at normal preload
    and preserves it at low preload."""
    responses = []
    for deficit in (0.0, 0.15):
        patient = Patient(age=64, weight=71, height=170, sex="male")
        model = HemodynamicModel(patient, replace(HemodynamicConfig(), vol_clearance=0.0))
        model.initialize_steady_state(3.5, 3.6, 0.0)
        model.add_volume(-deficit * model.blood_volume)
        volume, hemoglobin = model.blood_volume, model.hb_mass
        for _ in range(600):
            before = model.step(1.0, 3.5, 3.6, 0.0, -2.0, 40.0, 95.0)
        pk = PhenylephrinePK(patient)
        pk.state.c1 += 99.0 / pk.v1
        after = before
        for _ in range(120):
            pk.step(1.0, 0.0)
            st = model.step(1.0, 3.5, 3.6, 0.0, -2.0, 40.0, 95.0, ce_phenyl=pk.state.ce)
            if st.map > after.map:
                after = st
        assert after.map > before.map + 10.0
        assert after.mcfp > before.mcfp
        assert after.hr < before.hr
        assert model.blood_volume == pytest.approx(volume)
        assert model.hb_mass == pytest.approx(hemoglobin)
        responses.append((after.co / before.co, after.sv / before.sv))
    normal, low = responses
    assert 0.7 < normal[0] < 0.9 and normal[1] < 0.95
    assert 0.9 < low[0] < 1.1 and low[1] > 1.0


@pytest.mark.invariant
@pytest.mark.parametrize("propofol,sevo,nore", [
    (0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (4.0, 0.0, 0.0),
    (0.0, 1.0, 0.0), (3.53, 0.0, 10.0),
])
def test_steady_state_initialization_keeps_fast_and_slow_drug_effects(patient, propofol, sevo, nore):
    model = HemodynamicModel(patient, replace(HemodynamicConfig(), vol_clearance=0.0))
    initialized = model.initialize_steady_state(propofol, 3.6, nore, mac_sevo=sevo)
    if nore:
        assert initialized.map > patient.baseline_map
    initial_values = (initialized.map, initialized.hr, initialized.co)
    assert (model.state.map, model.state.hr, model.state.co) == pytest.approx(initial_values)
    for second in range(1, 901):
        state = model.step(1.0, propofol, 3.6, nore, -2.0, 40.0, 95.0, mac_sevo=sevo)
        if second in (60, 300, 900):
            assert (state.map, state.hr, state.co) == pytest.approx(initial_values, rel=0.01)


@pytest.mark.clinical
def test_ebert_sevoflurane_induction_and_steady_state():
    """Ebert 1995, volunteers aged 19-32 without stimulation: propofol 2 mg/kg
    lowered MAP 14% before mask sevoflurane began, and the fall reached 24-25%
    by 4.5-9.5 minutes as end-tidal rose to 2.1% (Fig. 1). After intubation,
    pixel-digitized Fig. 4 sevoflurane MAP was 21.2%, 27.2%, and 38.6% below
    awake (92.5 mmHg) after 10 min at 1, 2, and 3% ET. Uses wide regression
    guards here; formal z-score evaluation lives in literature_runner.py.
    """
    patient = Patient(age=25, weight=75, height=178, sex="male", baseline_map=92, baseline_hr=60)
    model = HemodynamicModel(patient)
    pk = PropofolPKEleveld(patient, concomitant_opioids=False)
    mac = 1.80 * 10 ** (-0.00269 * (25 - 40))
    awake = model.step(0.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0).map
    ramp = (0.2, 0.5, 1.0, 1.4, 1.5, 1.8, 2.0, 2.1, 2.1, 2.1)  # End-tidal % by minute
    intubation = Disturbances("stim_intubation_pulse")
    falls = {}
    for second in range(4560):
        if second < 120:
            end_tidal = 0.0
        elif second < 720:
            end_tidal = ramp[(second - 120) // 60]
        else:
            # Vaporizer 1% for 20 min, then end-tidal steps to 2 and 3% every 18 min.
            step = min(2, max(0, (second - 1920) // 1080 + 1))
            start = 720 if step == 0 else 1920 + (step - 1) * 1080
            previous, target = ((2.1, 1.0), (1.0, 2.0), (2.0, 3.0))[step]
            end_tidal = target + (previous - target) * math.exp(-(second - start) / 180.0)
        effects = intubation.compute_average(second - 720.0, second - 719.0)
        state = model.step(1.0, pk.step(1.0, 7.5 if second < 20 else 0.0).c1, 0.0, 0.0, -2.0, 40.0, 95.0,
                           mac_sevo=end_tidal / mac, dist_hr=effects.hr, dist_sv=effects.sv, dist_svr=effects.svr)
        falls[second + 1] = 100.0 * (1.0 - state.map / awake)
    # Fig. 1 falls by second: before the vaporizer started, then 0.5-9.5 min after.
    figure1 = {110: 14, 150: 16, 210: 18, 270: 20, 330: 22, 390: 24, 570: 24, 630: 25, 690: 25}
    for second, fall in figure1.items():
        assert falls[second] == pytest.approx(fall, abs=2 * 9.0)
    fig1_rmse = float(np.sqrt(np.mean([(falls[s] - target) ** 2 for s, target in figure1.items()])))
    assert fig1_rmse < 8.0
    # Qualitative trajectory progression: late sevoflurane plateau (7.5-9.5 min) exceeds pre-vaporizer
    # propofol-only fall (110 s), and MAP continues declining from mid-ramp (390 s) to end of ramp (690 s).
    late_mean = float(np.mean([falls[570], falls[630], falls[690]]))
    assert late_mean > falls[110]
    assert falls[690] > falls[390]
    for second, target_fall in ((1920, 21.2), (3000, 27.2), (4080, 38.6)):
        assert falls[second] == pytest.approx(target_fall, abs=2 * 9.0)
    assert falls[1920] < falls[3000] < falls[4080]


@pytest.mark.invariant
def test_sevo_effect_site_kinetics_do_not_depend_on_step_size(patient):
    results: dict[float, tuple[float, float]] = {}
    for dt in (1.0, 300.0):
        model = HemodynamicModel(patient, replace(HemodynamicConfig(), vol_clearance=0.0))
        for _ in range(round(300.0 / dt)):
            peak = model.step(dt, 0, 0, 0, -2, 40, 95, mac_sevo=1.0).ce_sevo
        for _ in range(round(300.0 / dt)):
            washout = model.step(dt, 0, 0, 0, -2, 40, 95).ce_sevo
        results[dt] = (peak, washout)
    assert 0.2 < results[1.0][0] < 1.0
    assert 0.0 < results[1.0][1] < results[1.0][0]
    assert results[1.0][0] == pytest.approx(results[300.0][0], rel=1e-9)
    assert results[1.0][1] == pytest.approx(results[300.0][1], rel=1e-9)


def test_thoracic_pressure_tracks_breathing_effort_and_applied_cpap(awake_engine, advance_time):
    engine = awake_engine
    pressure = []
    for _ in range(150):
        advance_time(engine, 0.1, dt=0.1, monitors=False)
        pressure.append(engine.state.pit)
    assert max(pressure) == pytest.approx(engine.hemo.config.pit_0, abs=0.01)
    assert min(pressure) < engine.hemo.config.pit_0 - 2.0

    engine.set_airway_mode("ETT")
    engine.set_fgf(6.0, 0.0)
    engine.give_drug_bolus("roc", 0.8 * engine.patient.weight)
    advance_time(engine, 120.0, dt=1.0, monitors=False)
    assert engine.resp_mech.effort.amplitude == 0.0
    assert engine.state.pit == pytest.approx(engine.hemo.config.pit_0, abs=0.1)

    engine.set_vent_settings(rr=0, vt=0, peep=5, ie="1:2", mode="CPAP")
    engine.set_vent_power(True)
    advance_time(engine, 20.0, dt=0.5, monitors=False)
    assert engine.state.pit > engine.hemo.config.pit_0 + 1.8


@pytest.mark.clinical
@pytest.mark.parametrize(("drug", "min_co_ratio"), [("ce_dobu", 1.1), ("ce_mil", 1.05)])
def test_inodilators_raise_output_and_lower_svr(drug, min_co_ratio):
    """Magnani 1977 (dobutamine); Baim 1983 (milrinone)."""
    base, state = _steady_exposure(**{drug: 200.0})
    assert state.co > base.co * min_co_ratio
    assert state.svr < base.svr * 0.9


def test_dobutamine_inotropy_raises_sv_without_altering_sv_star():
    """Inotropy scales output SV once without altering underlying SV production (sv_star)."""
    config = replace(HemodynamicConfig(), fb=0.0, baro_gain_brady=0.0, baro_gain_tachy=0.0, vol_clearance=0.0)
    model = HemodynamicModel(Patient(), config)
    base = model.step(0.0, 0, 0, 0, -2, 40, 95)
    for _ in range(180):
        state = model.step(1.0, 0, 0, 0, -2, 40, 95, ce_dobu=100.0)
    assert state.sv > base.sv * 1.1
    assert state.sv_star == pytest.approx(base.sv_star, rel=0.001)


@pytest.mark.clinical
def test_hypoxia_and_peep_raise_pvr():
    """Carlsson 1985 (hypoxic vasoconstriction); Koganov 1997 (PEEP)."""
    for pao2, peep in ((50, 5.0), (95, 15.0)):
        model = _model()
        base = model.step(1.0, 0, 0, 0, -2, 40, 95, peep_cmH2O=5.0)
        for _ in range(30):
            state = model.step(1.0, 0, 0, 0, -2, 40, pao2, peep_cmH2O=peep)
        assert state.pvr > base.pvr * 1.2


@pytest.mark.invariant
def test_pulmonary_transit_delays_lv_inflow(patient):
    for dt in (0.1, 1.0, 6.8):
        model = HemodynamicModel(patient, replace(HemodynamicConfig(), vol_clearance=0.0))
        base = model.step(0.0, 0, 0, 0, -2, 40, 95, peep_cmH2O=5.0)
        # Acute hypoxia and high PEEP drop RV output; LV inflow follows after transit.
        elapsed = 0.0
        while elapsed < model.config.pulmonary_transit_time_s - 1e-10:
            interval = min(dt, model.config.pulmonary_transit_time_s - elapsed)
            state = model.step(interval, 0, 0, 0, -2, 40, 30, peep_cmH2O=20.0)
            elapsed += interval
        assert state.rv_co < state.lv_inflow < base.lv_inflow
        expected = state.rv_co + (base.lv_inflow - state.rv_co) * math.exp(-1.0)
        assert state.lv_inflow == pytest.approx(expected)


@pytest.mark.clinical
def test_acute_amiodarone_hemodynamics_follow_rate_and_lv_function(patient_factory):
    """Munoz 1988 and Kosinski 1984: rapid IV boluses briefly lower pressure
    with reflex HR support and maintained output, HR and output fall modestly by
    15-30 min in preserved LV function (Munoz 1988; acute CI rose 12.5% in
    Kosinski's 4 normal-EF patients), while HFrEF loses ~19% cardiac output (Kosinski 1984).
    """
    def run_infusion(hf: str, dose_mg: float, duration_s: int, total_s: int) -> dict[int, tuple[float, float, float]]:
        p = patient_factory(age=60, weight=75, height=175, heart_failure=hf)
        hemo = HemodynamicModel(p)
        nore = NorepinephrinePK(p)
        nore.equilibrate_endogenous()
        hemo.initialize_steady_state(0.0, 0.0, nore.state.ce)
        pk = AmiodaronePK(p)
        base_bv = hemo.blood_volume_0
        base_co = hemo.base_co_l_min / hemo.failure.output_factor
        hr0, map0, co0 = hemo.state.hr, hemo.state.map, hemo.state.co
        rate = dose_mg / duration_s
        snapshots: dict[int, tuple[float, float, float]] = {}
        for s in range(1, total_s + 1):
            pk.update_hemodynamics(
                hemo.blood_volume / base_bv, hemo.state.co / base_co,
                hemo.renal_perfusion, blood_volume_l=base_bv / 1000.0,
            )
            pk.step(1.0, rate if s <= duration_s else 0.0)
            nore.step(1.0, 0.0)
            st = hemo.step(
                1.0, 0.0, 0.0, nore.state.ce, -2.0, 40.0, 95.0,
                ce_amiodarone=pk.state.ce, ce_amiodarone_vasc=pk.state.ce_cv,
                ce_amiodarone_hr=pk.state.ce_hr,
            )
            if s in (180, 300, 360, 600, 1800):
                snapshots[s] = (1.0 - st.hr / hr0, 1.0 - st.map / map0, 1.0 - st.co / co0)
        return snapshots

    slow_normal = run_infusion("none", 150.0, 600, 600)
    munoz_normal = run_infusion("none", 375.0, 180, 1800)
    kosinski_normal = run_infusion("none", 300.0, 300, 600)
    kosinski_hfref = run_infusion("hfref", 300.0, 300, 600)

    assert slow_normal[600][1] <= 0.06

    assert munoz_normal[180][0] < 0.0
    assert 0.12 <= munoz_normal[180][1] <= 0.22
    assert -0.06 <= munoz_normal[180][2] <= 0.03
    assert munoz_normal[360][1] <= 0.06
    assert 0.04 <= munoz_normal[1800][0] <= 0.09
    assert munoz_normal[1800][1] <= 0.06
    assert 0.04 <= munoz_normal[1800][2] <= 0.09

    assert 0.08 <= kosinski_normal[300][1] <= 0.14
    assert -0.04 <= kosinski_normal[300][2] <= 0.03
    assert kosinski_normal[600][1] <= 0.06
    assert 0.03 <= kosinski_normal[600][2] <= 0.08

    assert 0.13 <= kosinski_hfref[600][2] <= 0.22
    assert 0.05 <= kosinski_hfref[600][1] <= 0.15


def test_sinus_bradycardia_chronotropy_and_extreme_tachycardia_co_drop(engine_factory, advance_time):
    """Extreme tachycardia reduces diastolic filling and CO, and SINUS_BRADY responds to epinephrine."""
    brady = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    assert brady.hemo._compute_state(hr_base=210.0).co < brady.hemo._compute_state(hr_base=120.0).co
    brady.hemo.rhythm_type = RhythmType.SINUS_BRADY
    advance_time(brady, 1.0, dt=1.0, monitors=False)
    brady_hr = brady.hemo.state.hr
    assert brady_hr < 52.0
    brady.give_drug_bolus("epi", 50.0)
    advance_time(brady, 30.0, dt=0.5, monitors=False)
    assert brady.hemo.state.hr > brady_hr + 12.0


@pytest.mark.clinical
def test_afib_rvr_rate_control_and_av_nodal_ceiling(engine_factory, advance_time, patient):
    """Esmolol and amiodarone slow AFib with RVR (Clark 1997; Hardman 1998), while high-dose
    epinephrine in AFib stays below 205 bpm with forward CO."""
    afib = engine_factory(
        config=SimulationConfig(mode="steady_state", disturbance_profile="stim_sustained_surgery", rng_seed=1),
        start=True,
    )
    afib.set_drug_rate("remi", 0.0)
    afib.give_drug_bolus("epi", 25.0)
    afib.set_drug_rate("epi", 8.0)
    advance_time(afib, 120.0, dt=1.0, monitors=False)
    afib.set_rhythm("AFIB")
    advance_time(afib, 60.0, dt=1.0, monitors=False)
    rvr_hr, rvr_co = afib.state.hr, afib.state.co
    assert rvr_hr > 135.0
    ctrl = copy.deepcopy(afib)
    afib.give_drug_bolus("esmolol", 70.0)
    afib.set_drug_rate("esmolol", 180.0)
    advance_time(afib, 90.0, dt=1.0, monitors=False)
    advance_time(ctrl, 90.0, dt=1.0, monitors=False)
    assert afib.state.hr < ctrl.state.hr - 25.0
    assert afib.state.sv > ctrl.state.sv * 1.25
    assert afib.state.co >= ctrl.state.co * 0.95 and afib.state.co > rvr_co * 0.98

    # Amiodarone AV-nodal slowing lowers AFib ventricular rate below the 110 bpm untreated floor.
    af_model = HemodynamicModel(patient)
    af_model.rhythm_type = RhythmType.AFIB
    for _ in range(30):
        af_base = af_model.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
    for _ in range(30):
        af_amio = af_model.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_amiodarone_hr=8.0)
    assert af_base.hr >= 109.0
    assert af_amio.hr < 95.0

    # AFib + high-dose epinephrine stays below the 205 bpm AV-nodal ceiling with forward CO.
    afib_epi = _model()
    afib_epi.rhythm_type = RhythmType.AFIB
    for _ in range(30):
        s_af = afib_epi.step(1.0, 0, 0, 0, -2, 40, 95, ce_epi=25.0)
    assert 140.0 < s_af.hr <= 205.0 and s_af.co > 1.5


class TestSepsis:
    def test_capillary_leak_reduces_volume(self):
        model = _model(sepsis_severity=1.0)
        base_volume = model.blood_volume
        for _ in range(3600):
            model.step(1.0, 0, 0, 0, -2, 40, 95)
        assert model.blood_volume < base_volume - 120.0

    @pytest.mark.clinical
    def test_sepsis_blunts_norepinephrine_vasoconstriction(self):
        """Compare SVR rather than MAP, which also includes reflex HR (Bellissant and Annane 2000)."""

        def svr_response(sepsis_severity: float) -> float:
            model = _model(sepsis_severity)
            for _ in range(300):
                base = model.step(1.0, 0, 0, 0, -2, 40, 95)
            for _ in range(60):
                treated = model.step(1.0, 0, 0, 10.0, -2, 40, 95)
            return treated.svr - base.svr

        control = svr_response(0.0)
        septic = svr_response(1.0)
        assert control > 5.0
        assert septic < control * 0.8

    def test_sepsis_blunts_dobutamine_vasodilation_and_scales_svr_drop_with_baseline(self):
        """Sepsis blunts dobutamine vasodilation and scales distributive TPR drops with baseline TPR."""
        normal_d, septic_d = _model(), _model()
        septic_d.sepsis_severity = 1.0
        s_n0 = normal_d.step(1.0, 0, 0, 0, -2, 40, 95)
        s_s0 = septic_d.step(1.0, 0, 0, 0, -2, 40, 95)
        for _ in range(60):
            s_n1 = normal_d.step(1.0, 0, 0, 0, -2, 40, 95, ce_dobu=100.0)
            s_s1 = septic_d.step(1.0, 0, 0, 0, -2, 40, 95, ce_dobu=100.0)
        norm_drop = (s_n0.svr - s_n1.svr) / s_n0.svr
        sep_drop = (s_s0.svr - s_s1.svr) / s_s0.svr
        assert norm_drop > 0.05
        assert 0.0 <= sep_drop < norm_drop

        normo = HemodynamicModel(Patient(baseline_map=85.0))
        htn = HemodynamicModel(Patient(baseline_map=130.0))
        normo_svr0, htn_svr0 = normo.state.svr, htn.state.svr
        normo.sepsis_severity = htn.sepsis_severity = 1.0
        for _ in range(30):
            sn = normo.step(1.0, 0, 0, 0, -2, 40, 95)
            sh = htn.step(1.0, 0, 0, 0, -2, 40, 95)
        assert sn.svr / normo_svr0 < 0.85
        assert sn.svr / normo_svr0 == pytest.approx(sh.svr / htn_svr0, abs=0.05)

    def test_sepsis_and_hypoalbuminemia_promote_lung_water(self, patient):
        """Low plasma albumin and septic permeability both promote extravascular lung water."""
        models = [HemodynamicModel(patient) for _ in range(3)]
        for model in models:
            model.initialize_steady_state(0.0, 0.0, 0.0)
            model.add_volume(1100.0, label="colloid")
        normal_lw, hypoalb, septic = models
        hypoalb.fluids.plasma_albumin_g *= 0.45
        septic.sepsis_severity = 0.8
        for _ in range(600):
            for model in models:
                model.step(1.0, 0.0, 0.0, 0.0, pit=-1.4, paco2=40.0, pao2=95.0)
        assert hypoalb.lung_water_ml > normal_lw.lung_water_ml + 5.0
        assert septic.lung_water_ml > normal_lw.lung_water_ml + 5.0


class TestReflexesAndHypoxia:
    """Fast baroreflex and myocardial hypoxia in the integrated engine."""

    @staticmethod
    def _step_until_sao2_below(engine, advance_time, sao2, max_seconds=600.0):
        for _ in range(int(max_seconds / 0.5)):
            if engine.state.sao2 <= sao2:
                return True
            advance_time(engine, 0.5, dt=0.5, monitors=False)
        return False

    def test_severe_hypoxemia_slows_the_heart_and_oxygen_rescues(self, engine_factory, advance_time):
        engine = engine_factory(config=SimulationConfig(dt=0.5, rng_seed=1), start=True)
        engine.give_drug_bolus("propofol", 140.0)
        engine.give_drug_bolus("roc", 42.0)
        assert self._step_until_sao2_below(engine, advance_time, 60.0)
        hr_at_60 = engine.state.hr
        assert self._step_until_sao2_below(engine, advance_time, 35.0)
        assert engine.state.hr < hr_at_60 - 10.0
        advance_time(engine, 15.0, dt=0.5, monitors=True)
        assert engine.state.spo2_signal_valid
        assert engine.state.display_spo2 < 40.0
        assert engine.state.alarms["SpO2"]["low"]

        engine.set_airway_mode("Mask")
        engine.set_fgf(10.0, 0.0)
        engine.set_bag_mask_ventilation(True, 12.0, 0.5, p_max=20.0)
        depressed_map = engine.state.map
        advance_time(engine, 165.0, dt=0.5, monitors=False)
        advance_time(engine, 15.0, dt=0.5, monitors=True)
        assert engine.state.sao2 > 97.0
        assert engine.state.display_spo2 > 94.0
        assert "SpO2" not in engine.state.alarms
        assert engine.state.map > depressed_map + 15.0

    @pytest.mark.invariant
    def test_tachyarrhythmia_and_bradycardia_baroreflex_bounds(self, engine_factory, advance_time):
        """Ectopic tachyarrhythmias and sinus bradycardia keep baroreflex vascular and rate channels bounded."""
        base_awake = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
        base_awake.set_airway_mode("Mask")
        base_awake.set_fgf(8.0, 0.0)
        advance_time(base_awake, 30, monitors=False)
        sinus_co = base_awake.state.co
        for rhythm in ("AFIB", "SVT", "VTACH"):
            e = copy.deepcopy(base_awake)
            e.set_rhythm(rhythm)
            advance_time(e, 5, monitors=False)
            assert e.state.co < sinus_co
            assert e.hemo._unstim_rate == 0.0 and e.hemo._unstim_rate_unloaded == 0.0

        brady = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
        brady.set_rhythm("SINUS_BRADY")
        advance_time(brady, 60, monitors=False)
        brady.give_drug_bolus("phenyl", 100.0)
        for _ in range(60):
            advance_time(brady, 1.0, dt=1.0, monitors=False)
            assert brady.hemo.smoothed_baro_vasc == 0.0
        brady.give_drug_bolus("atropine", 0.5)
        advance_time(brady, 180, monitors=False)
        assert brady.state.hr < brady.hemo.base_hr
        assert brady.hemo._unstim_rate == 0.0 and brady.hemo._unstim_rate_unloaded == 0.0

    @pytest.mark.invariant
    def test_vfib_arrest_bounds_baroreflex_channels_and_svr(self, engine_factory, advance_time):
        """VFIB arrest keeps baroreflex vascular/rate channels at zero and omits baroreflex SVR boost."""
        arrest = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=7), start=True)
        arrest.set_rhythm("VFIB")
        advance_time(arrest, 120, monitors=False)
        arrest.set_chest_compressions(True)
        arrest.give_drug_bolus("atropine", 1.0)
        arrest.give_drug_bolus("epi", 2000.0)
        for _ in range(120):
            advance_time(arrest, 1.0, dt=1.0, monitors=False)
            assert arrest.hemo.smoothed_baro_vasc == 0.0
            assert arrest.hemo._unstim_rate == 0.0 and arrest.hemo._unstim_rate_unloaded == 0.0

        vf = _model()
        vf.rhythm_type = RhythmType.VFIB
        for _ in range(60):
            s_vf = vf.step(1.0, 0, 0, 0, -2, 40, 95)
        assert s_vf.co == 0.0 and s_vf.svr == 0.0
        assert vf.state.tpr <= vf.base_tpr * 1.15

    @pytest.mark.invariant
    def test_afib_baroreflex_bounds_under_hemorrhage_and_hypertension(self, engine_factory, advance_time):
        """Hemorrhagic shock in AFib does not invert vascular baroreflex, and hypertensive AFib
        above the 110 bpm RVR floor does not engage ectopic baro_vasc."""
        afib_shock = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
        afib_shock.set_rhythm("AFIB")
        afib_shock.hemo.add_volume(-1500.0)
        advance_time(afib_shock, 60.0, dt=1.0, monitors=False)
        assert afib_shock.hemo.smoothed_baro_vasc >= 0.0

        afib_htn = _model()
        afib_htn.rhythm_type = RhythmType.AFIB
        afib_htn.smoothed_epi_hr = 35.0
        for _ in range(5):
            afib_htn.step(1.0, 0, 0, 0, -2, 40, 95, ce_epi=3.0, ce_phenyl=25.0)
        assert afib_htn.state.map > 105.0
        assert afib_htn.state.hr > 115.0
        assert afib_htn.smoothed_baro_vasc == 0.0

    @pytest.mark.invariant
    def test_severe_hypothermia_blunts_hemorrhage_tachycardia(self):
        """Severe hypothermia blunts compensatory tachycardia during acute hemorrhage."""
        hypo_ctrl, hypo_bleed = _model(), _model()
        normo_ctrl, normo_bleed = _model(), _model()
        hypo_bleed.add_volume(-1200.0)
        normo_bleed.add_volume(-1200.0)
        for _ in range(60):
            sh_c = hypo_ctrl.step(1.0, 0, 0, 0, -2, 40, 95, temp_c=26.0)
            sh_b = hypo_bleed.step(1.0, 0, 0, 0, -2, 40, 95, temp_c=26.0)
            sn_c = normo_ctrl.step(1.0, 0, 0, 0, -2, 40, 95, temp_c=37.0)
            sn_b = normo_bleed.step(1.0, 0, 0, 0, -2, 40, 95, temp_c=37.0)
        normo_delta = sn_b.hr - sn_c.hr
        hypo_delta = sh_b.hr - sh_c.hr
        assert normo_delta > 10.0
        assert hypo_delta < normo_delta * 0.55 and sh_b.hr < 55.0

    def test_atropine_preserves_ppv_sv_oscillation_bounds(self, engine_factory, advance_time):
        """Atropine preserves positive-pressure ventilation SV oscillation bounds."""
        vent = engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=1), start=True,
        )
        base_sv = []
        for _ in range(40):
            advance_time(vent, 0.5, dt=0.5, monitors=False)
            base_sv.append(vent.state.sv)
        base_osc = max(base_sv[-20:]) - min(base_sv[-20:])
        hr_pre = vent.state.hr
        assert base_osc > 0.5
        vent.give_drug_bolus("atropine", 1.0)
        atro_sv = []
        for _ in range(240):
            advance_time(vent, 0.5, dt=0.5, monitors=False)
            atro_sv.append(vent.state.sv)
        assert vent.state.hr > hr_pre + 8.0
        assert max(atro_sv[-20:]) - min(atro_sv[-20:]) < 1.25 * base_osc

    def test_atropine_lowers_hfref_stroke_volume(self, engine_factory, advance_time):
        """Atropine tachycardia lowers stroke volume in HFrEF."""
        hfref = engine_factory(
            config=SimulationConfig(mode="awake", rng_seed=1), start=True, heart_failure="hfref",
        )
        hfref.set_airway_mode("Mask")
        hfref.set_fgf(8.0, 0.0)
        advance_time(hfref, 60, monitors=False)
        hf_hr0, hf_sv0 = hfref.state.hr, hfref.state.sv
        hfref.give_drug_bolus("atropine", 1.0)
        advance_time(hfref, 120, monitors=False)
        assert hfref.state.hr > hf_hr0 + 8.0
        assert hfref.state.sv < hf_sv0 - 2.0

    @pytest.mark.invariant
    def test_temporary_high_rate_pacing_recovers_baseline_sv(self, monkeypatch):
        """Temporary high-rate pacing recovers back to baseline SV once pacing ends."""
        paced = _model()
        base_paced = paced.step(1.0, 0, 0, 0, -2, 40, 95)
        with monkeypatch.context() as mp:
            mp.setattr(paced, "_rhythm_rate", lambda _: 120.0)
            for _ in range(240):
                paced.step(1.0, 0, 0, 0, -2, 40, 95)
        for _ in range(15):
            recovered = paced.step(1.0, 0, 0, 0, -2, 40, 95)
        assert recovered.sv == pytest.approx(base_paced.sv, rel=0.03)


@pytest.mark.invariant
def test_matched_hemorrhage_and_transfusion_preserves_sv_adaptation(engine_factory, advance_time):
    """Matched hemorrhage and PRBC replacement keeps slow SV adaptation near zero."""
    matched = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    base_co = matched.state.co
    matched.give_calcium_chloride(1000.0)
    for _ in range(240):
        matched.hemo.add_volume(-10.0)
        matched.hemo.add_volume(10.0, hematocrit=0.38, label="blood")
        advance_time(matched, 1.0, dt=1.0, monitors=False)
    assert abs(matched.hemo.tde_sv) < 1.0
    assert matched.state.co == pytest.approx(base_co, rel=0.10)


def test_high_peep_and_intrathoracic_pressure_preload_limits(engine_factory, advance_time):
    """Volume loading with high PEEP raises RAP and clamps preload coupling, and
    intrathoracic pressure above MCFP collapses venous return."""
    overload = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    overload.give_fluid(2500.0)
    overload.set_vent_settings(rr=12, vt=0.5, peep=25.0, ie="1:2", mode="VCV")
    advance_time(overload, 60.0, dt=1.0, monitors=False)
    assert overload.hemo.state.rap > 7.0
    overload.hemo.step(1.0, 0.0, 0.0, 0.0, pit=50.0, paco2=40.0, pao2=95.0, peep_cmH2O=45.0)
    assert overload.hemo.f_preload_pit < 0.35

    tamponade = _model()
    for _ in range(60):
        s_coll = tamponade.step(1.0, 0, 0, 0, pit=25.0, paco2=40.0, pao2=95.0)
    assert s_coll.rap >= 25.0 and s_coll.co < 0.05


def test_beta_blockade_suppresses_shock_contractility_compensation(engine_factory, advance_time):
    """Beta blockade suppresses catecholamine SV compensation during hemorrhagic shock."""
    unblocked = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    tone0 = unblocked.hemo.sv_tone
    blocked = copy.deepcopy(unblocked)
    blocked.give_drug_bolus("esmolol", 150.0)
    blocked.set_drug_rate("esmolol", 300.0)
    for model in (unblocked, blocked):
        model.hemo.add_volume(-1500.0)
        advance_time(model, 180.0, dt=1.0, monitors=False)
    assert unblocked.hemo.sv_tone > tone0 + 0.05
    assert blocked.hemo.sv_tone < unblocked.hemo.sv_tone - 0.05
    assert blocked.state.sv < unblocked.state.sv - 1.0


@pytest.mark.invariant
def test_stim_map_bounds_and_evaluate_state_purity(engine_factory, advance_time):
    """_stim_map stays bounded by realized pressure in sinus bradycardia, and
    evaluate_state() does not mutate _stim_map."""
    brady = engine_factory(
        config=SimulationConfig(
            mode="steady_state", disturbance_profile="stim_sustained_surgery", rng_seed=1
        ),
        start=True,
    )
    brady.set_rhythm("SINUS_BRADY")
    advance_time(brady, 30.0, dt=1.0, monitors=False)
    assert 0.0 <= brady.hemo._stim_map <= brady.hemo.state.intrinsic_map

    eval_hemo = _model()
    eval_hemo.step(1.0, 0, 0, 0, -2, 40, 95, dist_svr=3.0)
    stim_before = eval_hemo._stim_map
    assert stim_before > 1.0
    eval_hemo.dist_svr = 0.0
    for _ in range(10):
        eval_hemo.evaluate_state(include_stim=True)
    assert eval_hemo._stim_map == stim_before


def test_elderly_low_cfr_baseline_has_no_resting_ischemia(engine_factory, advance_time):
    """Awake elderly low-CFR baseline has no resting ischemia or ST depression."""
    elderly = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1),
        start=True,
        age=85,
        coronary_flow_reserve=1.2,
    )
    advance_time(elderly, 1.0, dt=1.0, monitors=False)
    assert elderly.hemo.coronary.supply_demand_ratio >= 1.0
    assert elderly.hemo.coronary.st_depression_mv == 0.0


@pytest.mark.invariant
@pytest.mark.parametrize(
    ("case", "config_kw", "patient_kw", "duration_s", "dt", "map_tol", "extra"),
    [
        ("awake_high_map_hr", {"mode": "awake", "rng_seed": 1}, {"baseline_map": 105.0, "baseline_hr": 95.0}, 0.1, 0.1, 0.2, "hr_95"),
        ("gravid_term", {"mode": "awake", "rng_seed": 1}, {"sex": "female", "gestational_age_weeks": 39.0}, 60.0, 1.0, 2.5, None),
        ("hypothermic_28", {"mode": "awake", "rng_seed": 1}, {"baseline_temp": 28.0}, 180.0, 1.0, 2.5, "lactate"),
        ("hypothermic_32_ne", {"mode": "awake", "dt": 1.0, "rng_seed": 1}, {"baseline_temp": 32.0}, 60.0, 1.0, 2.5, "nore_eq"),
        ("hypothermic_34_step1", {"mode": "awake", "dt": 0.5, "rng_seed": 34, "maintenance_fluid_ml_hr": 0.0}, {"baseline_temp": 34.0}, 0.5, 0.5, 1.0, "step1_vt_cbf"),
        ("hypothermic_26_step1", {"mode": "awake", "dt": 0.5, "rng_seed": 34, "maintenance_fluid_ml_hr": 0.0}, {"baseline_temp": 26.0}, 0.5, 0.5, 1.0, "step1_vt_cbf"),
        ("hfref_balanced", {"mode": "steady_state", "maint_type": "balanced", "rng_seed": 1}, {"heart_failure": "hfref"}, 10.0, 0.5, 2.5, None),
        ("hfref_steady_state", {"mode": "steady_state", "maintenance_fluid_ml_hr": 0.0, "rng_seed": 4}, {"heart_failure": "hfref"}, 120.0, 2.0, 4.5, "co_045"),
    ],
)
def test_startup_equilibration_across_baseline_states(
    engine_factory, advance_time, case, config_kw, patient_kw, duration_s, dt, map_tol, extra,
):
    """Startup initialization settles near equilibrium across awake, gravid, hypothermic, and HFrEF baselines."""
    eng = engine_factory(config=SimulationConfig(**config_kw), start=True, **patient_kw)
    if extra == "step1_vt_cbf":
        assert all(math.isfinite(v) for v in eng.arrhythmias._remaining.values())
    map_0 = eng.state.map
    co_0 = eng.state.co
    vt_0 = eng.state.vt
    cbf_0 = eng.cerebral.last_cbf_ratio
    ne_0 = eng.pk["nore"].state.c1

    advance_time(eng, duration_s, dt=dt, monitors=False)

    assert eng.state.map == pytest.approx(map_0, abs=map_tol)
    if extra == "hr_95":
        assert eng.state.hr == pytest.approx(95.0, abs=0.2)
    elif extra == "lactate":
        assert eng.state.lactate < 1.05
    elif extra == "nore_eq":
        assert eng.pk["nore"].state.c1 == pytest.approx(ne_0, rel=0.02)
    elif extra == "step1_vt_cbf":
        assert abs(eng.state.vt - vt_0) < 20.0
        assert abs(eng.cerebral.last_cbf_ratio - cbf_0) < 0.05
    elif extra == "co_045":
        assert abs(eng.state.co - co_0) < 0.45


@pytest.mark.invariant
def test_hypothermic_steady_state_and_high_pvr_initialization(engine_factory):
    """Hypothermic steady_state initializes finite arrhythmia timers and high-PVR steady state stays settled."""
    hypo_ss = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=34),
        start=False, baseline_temp=28.0,
    )
    assert all(math.isfinite(v) for v in hypo_ss.arrhythmias._remaining.values())

    pvr_model = HemodynamicModel(Patient(age=65, weight=75, height=175, sex="male", copd_severity=1.0))
    pvr_model.initialize_steady_state(0.0, 0.0, 0.0, pao2=45.0, paco2=50.0, ph=7.32, peep_cmH2O=15.0, temp_c=37.0)
    co0, map0 = pvr_model.state.co, pvr_model.state.map
    st1 = pvr_model.step(1.0, 0.0, 0.0, 0.0, -2.0, 50.0, 45.0, ph=7.32, peep_cmH2O=15.0, temp_c=37.0)
    assert abs(st1.co - co0) < 0.35
    assert abs(st1.map - map0) < 3.0


@pytest.mark.invariant
def test_spontaneous_high_drive_map_step_size_invariance(engine_factory, advance_time):
    """Spontaneous high-drive MAP under lidocaine and lipid emulsion is invariant across dt=0.1 s and dt=1.0 s."""
    dt_maps = []
    for dt in (0.10, 1.00):
        e = engine_factory(config=SimulationConfig(mode="awake", dt=dt, rng_seed=1), start=True)
        e.give_drug_bolus("lidocaine", 500.0)
        e.give_lipid_emulsion(105.0)
        advance_time(e, 120.0, dt=dt, monitors=False)
        dt_maps.append(e.state.map)
    assert max(dt_maps) - min(dt_maps) < 1.5


def test_positive_pressure_inspiration_augments_lv_stroke_volume(engine_factory, advance_time):
    """Positive-pressure inspiration augments LV stroke volume compared with expiration."""
    ppv = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.1, rng_seed=1), start=True)
    advance_time(ppv, 10.0, dt=0.2, monitors=False)
    insp_sv, exp_sv = [], []
    for _ in range(150):
        advance_time(ppv, 0.1, dt=0.1, monitors=False)
        if ppv.vent.flow > 0.05:
            insp_sv.append(ppv.state.sv)
        elif ppv.state.paw <= ppv.vent.settings.peep + 0.5:
            exp_sv.append(ppv.state.sv)
    assert sum(insp_sv) / len(insp_sv) > sum(exp_sv) / len(exp_sv)


def test_alpha_blockade_blunts_hypothermic_vasoconstrictor_tone():
    """Alpha blockade (labetalol) blunts hypothermic vasoconstrictor tone."""
    cold_unblocked, cold_blocked = _model(), _model()
    for model, labetalol in ((cold_unblocked, 0.0), (cold_blocked, 1000.0)):
        model.initialize_steady_state(2.5, 3.6, 0.0)
        for _ in range(60):
            model.step(5.0, 2.5, 3.6, 0.0, -1.4, 40.0, 95.0, temp_c=33.0, ce_labetalol=labetalol)
    assert cold_blocked.tpr_tone < cold_unblocked.tpr_tone - 0.0005


@pytest.mark.invariant
def test_alpha_blockade_preserves_vasopressin_svr_and_ephedrine_tolerance():
    """Alpha blockade does not attenuate V1 vasopressin SVR rise or ephedrine tolerance accumulation."""
    unblocked, blocked = _model(), _model()
    unblocked.step(1.0, 0, 0, 0, -2, 40, 95, ce_labetalol=0.0, ce_vaso=0.0)
    u0_delta = unblocked.delta_tpr_vasopressors
    unblocked.step(1.0, 0, 0, 0, -2, 40, 95, ce_labetalol=0.0, ce_vaso=40.0)
    u1_delta = unblocked.delta_tpr_vasopressors
    blocked.step(1.0, 0, 0, 0, -2, 40, 95, ce_labetalol=500.0, ce_vaso=0.0)
    b0_delta = blocked.delta_tpr_vasopressors
    blocked.step(1.0, 0, 0, 0, -2, 40, 95, ce_labetalol=500.0, ce_vaso=40.0)
    b1_delta = blocked.delta_tpr_vasopressors
    assert (u1_delta - u0_delta) > 0.005
    assert (u1_delta - u0_delta) == pytest.approx(b1_delta - b0_delta, rel=1e-9)

    eph_a, eph_b = _model(), _model()
    for _ in range(60):
        eph_a.step(1.0, 0, 0, 0, -2, 40, 95, ce_ephedrine=80.0)
        eph_b.step(1.0, 0, 0, 0, -2, 40, 95, ce_ephedrine=80.0, ce_labetalol=300.0)
    assert eph_a._ephedrine_tolerance_ce > 1.0
    assert eph_a._ephedrine_tolerance_ce == pytest.approx(eph_b._ephedrine_tolerance_ce, rel=1e-9)


@pytest.mark.invariant
def test_volume_hematocrit_validation_and_osmotic_shift_floor(engine_factory):
    """Invalid hematocrit inputs raise ValueError, and negative osmotic plasma shifts
    never reverse sign when blood volume sits below min_bv."""
    hemo = _model()
    for bad_hct in (-0.1, 1.2, float("nan")):
        with pytest.raises(ValueError, match="hematocrit"):
            hemo.add_volume(100.0, hematocrit=bad_hct)
    eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    with pytest.raises(ValueError, match="hematocrit"):
        eng.give_blood(300.0, hematocrit=0.0)

    hemo.blood_volume = 1200.0
    bv_low = hemo.blood_volume
    hemo.apply_osmotic_plasma_shift(-50.0)
    assert hemo.blood_volume <= bv_low


@pytest.mark.invariant
def test_venous_compliance_body_size_and_recruitment_floor(patient):
    """Venous compliance scales with baseline blood volume across body sizes, and >50%
    blood loss cannot be reversed to normotensive CO/MAP by pressors without volume."""
    small_hemo = HemodynamicModel(Patient(weight=50, height=155, sex="female"))
    large_hemo = HemodynamicModel(Patient(weight=160, height=185, sex="male"))
    assert small_hemo.mcfp_0 == pytest.approx(large_hemo.mcfp_0, rel=1e-6)

    hemo = HemodynamicModel(patient)
    hemo.add_volume(-0.60 * hemo.blood_volume_0)
    for _ in range(30):
        st = hemo.step(
            1.0, 0.0, 0.0, 200.0, -2.0, 40.0, 95.0,
            ce_phenyl=200.0, ce_epi=50.0,
        )
    assert st.mcfp < 0.5
    assert st.co < 0.3
    assert st.map < 15.0


def test_shock_stunning_stacks_with_hypoxic_myocardial_depression():
    """Shock stunning stacks multiplicatively with hypoxic myocardial depression."""
    baseline, normoxic, hypoxic_only, hypoxic = _model(), _model(), _model(), _model()
    normoxic.coronary.shock_stunning = hypoxic.coronary.shock_stunning = 0.25
    hypoxic_only.myocardial_hypoxia = hypoxic.myocardial_hypoxia = 0.85
    s_base = baseline.step(1.0, 0, 0, 0, -2, 40, 95)
    s_norm = normoxic.step(1.0, 0, 0, 0, -2, 40, 95)
    s_hyp_only = hypoxic_only.step(1.0, 0, 0, 0, -2, 40, 30)
    s_hyp = hypoxic.step(1.0, 0, 0, 0, -2, 40, 30)
    assert s_norm.sv < s_base.sv * 0.90
    assert s_hyp.sv < s_hyp_only.sv * 0.85
    assert s_hyp.sv < 0.65 * s_norm.sv


@pytest.mark.invariant
def test_pulmonary_congestion_balances_rv_and_lv_output(engine_factory, advance_time):
    """Both HFrEF afterload/volume loading and reversible LV depression engage
    pulmonary-congestion RV backpressure so RV output tracks LV output."""
    hfref_eng = engine_factory(
        heart_failure="hfref",
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1),
        start=True,
    )
    hfref_eng.set_drug_rate("phenyl", 100.0 / 60.0)
    hfref_eng.give_fluid(1000.0)
    advance_time(hfref_eng, 300.0, dt=5.0, monitors=False)
    hs_hfref = hfref_eng.hemo.state
    assert hfref_eng.hemo._pulmonary_congestion_ml > 20.0
    assert hs_hfref.rv_co == pytest.approx(hs_hfref.intrinsic_co, abs=0.25)

    last_lv = _model()
    for _ in range(360):
        s_lv = last_lv.step(1.0, 0, 0, 0, -2, 40, 95, toxic_contractility_loss=0.65)
    assert last_lv._pulmonary_congestion_ml > 20.0
    assert s_lv.rv_co == pytest.approx(s_lv.intrinsic_co, abs=0.30)


def test_acute_normovolemic_anemia_raises_cardiac_output(engine_factory, advance_time):
    """Acute normovolemic anemia lowers hemoglobin and increases cardiac output."""
    anem = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    co0 = anem.state.co
    anem.hemo.add_volume(-2200.0)
    anem.hemo.add_volume(2200.0, label="colloid", retention_fraction=1.0)
    advance_time(anem, 180.0, dt=1.0, monitors=False)
    assert anem.state.hb_g_dl < 8.0
    assert anem.state.co > 1.25 * co0


def test_renal_perfusion_and_urine_output_scale_with_volume_status(patient):
    """Hypovolemia lowers renal perfusion and urine output, while hypervolemia increases urine output."""
    def steady_model() -> HemodynamicModel:
        model = HemodynamicModel(patient)
        model.initialize_steady_state(0.0, 0.0, 0.0)
        return model

    norm = steady_model()
    norm.step(60.0, 0.0, 0.0, 0.0, pit=-1.4, paco2=40.0, pao2=95.0)
    uop_norm = norm.total_urine_out_ml

    hypov = steady_model()
    hypov.add_volume(-1000.0)
    hypov.step(60.0, 0.0, 0.0, 0.0, pit=-1.4, paco2=40.0, pao2=95.0)
    assert hypov.renal_perfusion < norm.renal_perfusion * 0.75
    assert hypov.total_urine_out_ml < uop_norm * 0.75

    hyperv = steady_model()
    hyperv.add_volume(1500.0, label="colloid")
    hyperv.step(60.0, 0.0, 0.0, 0.0, pit=-1.4, paco2=40.0, pao2=95.0)
    assert hyperv.total_urine_out_ml > uop_norm * 1.15


@pytest.mark.clinical
def test_dalla_2019_unpreloaded_propofol_remifentanil_ppv_partition(engine_factory, advance_time):
    """Dalla 2019 (n=21, independent TTE, mean +/- SD; replayed on a typical 70 kg male
    approximating cohort baseline age, HR, and MAP): unpreloaded propofol (8.6 mg/kg/h) +
    remifentanil (0.11 mcg/kg/min) + PPV (PEEP 5 cmH2O, BIS 39 +/- 9) at 10-15 min lowered
    MAP -29% (91 -> 65 mmHg), CO/CI -22 to -23%, SVI -13%, and HR -8% with flat SVRI (-3% NS).
    """
    eng = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
        start=True, age=47, weight=70.0, height=170.0, sex="male",
        baseline_hr=72.0, baseline_map=91.0,
    )
    advance_time(eng, 60.0, dt=1.0, monitors=False)
    b_map, b_hr, b_sv, b_co, b_svr = eng.state.map, eng.state.hr, eng.state.sv, eng.state.co, eng.state.svr

    eng.give_drug_bolus("propofol", 120.0)
    eng.set_drug_rate("propofol", 8.6 * 1000.0 / 60.0)
    eng.set_drug_rate("remi", 0.11)
    eng.give_drug_bolus("roc", 42.0)
    advance_time(eng, 90.0, dt=1.0, monitors=False)
    eng.set_airway_mode("ETT")
    eng.set_fgf(0.6, 3.4)
    eng.set_vent_settings(mode="VCV", rr=13.0, vt=0.422, peep=5.0, ie="1:2")
    eng.set_vent_power(True)
    advance_time(eng, 630.0, dt=1.0, monitors=False)  # 12 min total

    map_pct = eng.state.map / b_map - 1.0
    co_pct = eng.state.co / b_co - 1.0
    sv_pct = eng.state.sv / b_sv - 1.0
    hr_pct = eng.state.hr / b_hr - 1.0
    svr_pct = eng.state.svr / b_svr - 1.0
    assert 30.0 <= eng.state.bis <= 50.0
    assert -0.36 <= map_pct <= -0.18
    assert -0.32 <= co_pct <= -0.15
    assert -0.24 <= sv_pct <= -0.07
    assert -0.18 <= hr_pct <= -0.02
    assert abs(svr_pct) <= 0.10


@pytest.mark.clinical
def test_hfpef_atrial_pacing_lowers_sv_and_preserves_co(engine_factory, advance_time):
    """HFpEF atrial pacing from ~70 to 120 bpm lowers SV 18-32% while preserving CO (Westermann 2008; Reddy 2023)."""
    hfpef = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=3),
        start=True, heart_failure="hfpef", baseline_hr=71.0,
    )
    advance_time(hfpef, 30.0, dt=1.0, monitors=False)
    sv0, co0 = hfpef.state.sv, hfpef.state.co
    hfpef.set_pacing(mode="aai", route="epicardial", rate_bpm=120.0, output_ma=15.0)
    advance_time(hfpef, 90.0, dt=1.0, monitors=False)
    sv_drop = 1.0 - hfpef.state.sv / sv0
    assert 0.15 <= sv_drop <= 0.38
    assert hfpef.state.co >= 0.95 * co0


@pytest.mark.clinical
def test_brain_death_abolishes_baroreflex_atropine_and_laryngoscopy_but_retains_spinal_pressor(
    engine_factory, advance_time,
):
    """Brain death abolishes vasopressin reflex bradycardia (Ebert 1986; Pennefather 1995),
    atropine HR rise in sinus and sinus bradycardia (Vaghadia 1986), and laryngoscopy reflex
    (Hüttemann 2000; Conci 2001) while retaining an attenuated somatic spinal pressor response
    to surgical incision (Wetzel 1985; Pennefather 1993)."""
    bd = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    bd.cerebral.anoxic_s = 700.0
    bd.cerebral.cortical_injury = 1.0
    bd.cerebral.brainstem_injury = 1.0
    advance_time(bd, 25.0, dt=0.5, monitors=False)

    hr_pre_vaso, map_pre_vaso = bd.state.hr, bd.state.map
    bd.give_drug_bolus("vaso", 2.0)
    advance_time(bd, 60.0, dt=0.5, monitors=False)
    assert bd.state.map > map_pre_vaso + 5.0
    assert abs(bd.state.hr - hr_pre_vaso) < 0.8

    hr_pre = bd.state.hr
    bd.give_drug_bolus("atropine", 2.0)
    advance_time(bd, 45.0, dt=0.5, monitors=False)
    assert abs(bd.state.hr - hr_pre) < 0.5

    bd.set_rhythm("SINUS_BRADY")
    advance_time(bd, 10.0, dt=0.5, monitors=False)
    hr_sb = bd.state.hr
    bd.give_drug_bolus("atropine", 2.0)
    advance_time(bd, 45.0, dt=0.5, monitors=False)
    assert abs(bd.state.hr - hr_sb) < 0.8

    bd.set_rhythm("SINUS")
    bd.start_disturbance("stim_sustained_surgery")
    advance_time(bd, 20.0, dt=0.5, monitors=False)
    assert bd.hemo.dist_svr > 0.0
    bd.stop_disturbance()
    bd.start_disturbance("stim_intubation_pulse")
    advance_time(bd, 5.0, dt=0.5, monitors=False)
    assert bd.hemo.dist_svr == pytest.approx(0.0, abs=1e-6)
    assert bd.hemo.dist_hr == pytest.approx(0.0, abs=1e-6)


@pytest.mark.invariant
def test_stop_disturbance_preserves_cardiac_cycle_phase(engine_factory, advance_time):
    """Stopping a disturbance while running preserves cardiac_cycle phase without a mid-beat reset."""
    live = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.1, rng_seed=2, arterial_line_enabled=True),
        start=True,
    )
    live.start_disturbance("stim_sustained_surgery")
    advance_time(live, 5.3, dt=0.1)
    phase_before = live.cardiac_cycle.current.phase
    assert phase_before > 0.05
    live.stop_disturbance()
    assert live.cardiac_cycle.current.phase == pytest.approx(phase_before, abs=1e-9)


@pytest.mark.invariant
def test_brain_death_decays_baroreflex_smoothers_and_removes_resting_blocker_tone(
    engine_factory, advance_time,
):
    """Brain death decays residual baroreflex smoothers during arrest and removes resting beta/alpha blocker tone."""
    bd_ctrl = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=8), start=True)
    bd_ctrl.cerebral.cortical_injury = 1.0
    bd_ctrl.cerebral.dysfunction = 1.0
    bd_ctrl.cerebral.brainstem_injury = 1.0
    advance_time(bd_ctrl, 20.0, dt=1.0, monitors=False)
    bd_bb = copy.deepcopy(bd_ctrl)
    bd_bb.give_drug_bolus("esmolol", 100.0)
    bd_bb.give_drug_bolus("labetalol", 40.0)
    advance_time(bd_ctrl, 120.0, dt=1.0, monitors=False)
    advance_time(bd_bb, 120.0, dt=1.0, monitors=False)
    assert bd_bb.state.hr == pytest.approx(bd_ctrl.state.hr, abs=0.2)
    assert bd_bb.state.map == pytest.approx(bd_ctrl.state.map, abs=0.5)

    bd_ctrl.hemo.smoothed_baro_hr = 20.0
    bd_ctrl.hemo.smoothed_baro_vasc = -0.3
    bd_ctrl.set_rhythm("VFIB")
    advance_time(bd_ctrl, 60.0, dt=1.0, monitors=False)
    assert abs(bd_ctrl.hemo.smoothed_baro_hr) < 2.0
    assert abs(bd_ctrl.hemo.smoothed_baro_vasc) < 0.05


@pytest.mark.clinical
def test_meyfroidt_2019_brain_death_vasoplegia_cdi_pupils_and_flat_bis(engine_factory, advance_time):
    """Meyfroidt 2019 / Jose and Collison 1970: ventilated brain death produces neurogenic vasoplegia,
    denervated intrinsic HR, vasopressin-reversible CDI hypernatremia, flat BIS, and fixed dilated pupils."""
    eng = engine_factory(
        config=SimulationConfig(mode="awake", dt=0.5, rng_seed=16),
        start=True,
        age=40, weight=70, height=170, sex="male",
    )
    advance_time(eng, 10.0, dt=1.0, monitors=True)
    map_awake = eng.state.map
    na_before = eng.state.sodium

    eng.set_airway_mode("ETT")
    eng.set_vent_settings(mode="VCV", rr=12.0, vt=0.5, peep=5.0, ie="1:2")
    eng.set_vent_power(True)
    eng.cerebral.cortical_injury = 1.0
    eng.cerebral.brainstem_injury = 1.0
    eng.give_drug_bolus("fentanyl", 500.0)
    advance_time(eng, 1800.0, dt=5.0, monitors=False)
    advance_time(eng, 10.0, dt=1.0, monitors=True)

    assert eng.state.map < map_awake - 10.0
    assert 82.0 <= eng.state.hr <= 108.0
    assert eng.state.sodium > na_before + 0.20
    assert eng.state.bis == pytest.approx(0.0, abs=0.1)
    assert eng.state.display_bis == pytest.approx(0.0, abs=0.1)
    neuro = eng.perform_exam("neuro").summary.lower()
    assert "dilated" in neuro
    assert "pinpoint" not in neuro

    uo_t0 = eng.hemo.total_urine_out_ml
    advance_time(eng, 300.0, dt=5.0, monitors=False)
    uo_rate_before = eng.hemo.total_urine_out_ml - uo_t0
    eng.set_drug_rate("vaso", 0.04)
    advance_time(eng, 300.0, dt=5.0, monitors=False)
    uo_t1 = eng.hemo.total_urine_out_ml
    advance_time(eng, 300.0, dt=5.0, monitors=False)
    uo_rate_after = eng.hemo.total_urine_out_ml - uo_t1
    assert uo_rate_after < uo_rate_before * 0.65


@pytest.mark.invariant
def test_last_pea_halts_slow_tone_windup(engine_factory, advance_time):
    """LAST PEA without CPR halts slow tone windup so ROSC avoids a large MAP overshoot."""
    pea = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=7), start=True)
    advance_time(pea, 10.0, dt=0.5, monitors=False)
    base_map = pea.state.map
    pea.trigger_last_crisis("bupivacaine", 120.0)
    advance_time(pea, 60.0, dt=0.5, monitors=False)
    tpr_60 = pea.hemo.tpr_tone
    advance_time(pea, 60.0, dt=0.5, monitors=False)
    assert pea.hemo.tpr_tone == pytest.approx(tpr_60, rel=0.02)
    pea.stop_last_crisis()
    pea.set_rhythm("SINUS")
    peak_map = 0.0
    for _ in range(120):
        advance_time(pea, 0.5, dt=0.5, monitors=False)
        peak_map = max(peak_map, pea.state.map)
    assert peak_map > base_map - 20.0
    assert peak_map < base_map + 25.0


@pytest.mark.invariant
def test_sync_unstim_rate_accounts_for_disturbance_hr():
    """Paused sync_unstim_rate accounts for active disturbance HR during pacing."""
    m = _model()
    m.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
    m_ctrl = copy.deepcopy(m)
    for hm, dist_hr in ((m, 25.0), (m_ctrl, 0.0)):
        hm.dist_hr = dist_hr
        hm._pacing_captured = True
        hm._pacing_rate_bpm = 95.0
        hm._unstim_rate = 0.5
        hm.sync_unstim_rate()
    assert m._unstim_rate < 0.15
    assert m_ctrl._unstim_rate > 0.25


@pytest.mark.invariant
def test_hemodynamic_substepping_preserves_ph37_ionized_calcium(engine_factory, advance_time):
    """HemodynamicModel.step() forwards ph_37 during dt > 0.5 substepping."""
    results = []
    for dt in (0.5, 2.0):
        engine = engine_factory(
            config=SimulationConfig(mode="awake", dt=dt, rng_seed=1),
            start=True,
            baseline_temp=30.0,
        )
        advance_time(engine, 60.0, dt=dt, monitors=False)
        results.append((engine.state.map, engine.hemo._ca_sv_factor))
    assert results[1][0] == pytest.approx(results[0][0], abs=0.15)
    assert results[1][1] == pytest.approx(results[0][1], abs=1e-4)


@pytest.mark.clinical
@pytest.mark.invariant
def test_su_2023_propofol_remifentanil_steady_map():
    """Su 2023 model response surface: stepped propofol 0 -> 1.5 -> 3.5 -> 6.0 mcg/mL monotonically
    lowers MAP, remifentanil deepens the drop at 1.5-3.5 mcg/mL, and age 60 drops more than 22 yr."""
    def _steady_map(age: float, prop: float, remi: float) -> float:
        hemo = HemodynamicModel(
            Patient(age=age, weight=72.0, height=174.0, sex="male", baseline_map=82.0, baseline_hr=65.0),
        )
        for _ in range(1800):
            hemo.step(1.0, prop, remi, 0.0, -2.0, 40.0, 98.0)
        return hemo.state.map

    m_alone = [_steady_map(35.0, c, 0.0) for c in (0.0, 1.5, 3.5, 6.0)]
    assert m_alone[0] > m_alone[1] > m_alone[2] > m_alone[3]
    assert _steady_map(35.0, 1.5, 4.0) < m_alone[1] - 3.0
    assert _steady_map(35.0, 3.5, 4.0) < m_alone[2] - 2.0
    assert _steady_map(60.0, 3.5, 2.0) < _steady_map(22.0, 3.5, 2.0)


@pytest.mark.clinical
def test_hypercapnia_hemodynamics_cullen_1974_and_ebert_muzi_1994():
    """Cullen and Eger 1974: awake +10 mmHg PaCO2 raises MAP, HR, SV, and CO while lowering TPR.
    Ebert and Muzi 1994: under propofol 200 mcg/kg/min, hypercarbia (EtCO2 50-55 mmHg;
    tested here at PaCO2 40.2 -> 52.5 mmHg) lowers MAP an additional ~6 +/- 2 mmHg with minimal HR change.
    """
    awake_p = Patient(age=24, weight=70.4, height=174, sex="male", baseline_map=88.2, baseline_hr=62.0)
    awake = HemodynamicModel(awake_p)
    for _ in range(600):
        st0 = awake.step(1.0, 0.0, 0.0, 0.0, -2.0, 38.7, 100.0, ph=7.40)
    for _ in range(600):
        st1 = awake.step(1.0, 0.0, 0.0, 0.0, -2.0, 48.7, 100.0, ph=7.32)
    assert 0.05 < st1.map / st0.map - 1.0 < 0.16
    assert 10.0 < st1.hr - st0.hr < 22.0
    assert st1.sv > st0.sv * 1.03
    assert 0.20 < st1.co / st0.co - 1.0 < 0.45
    assert -0.22 < st1.svr / st0.svr - 1.0 < -0.08

    prop_p = Patient(age=22, weight=75.0, height=178.0, sex="male", baseline_map=89.6, baseline_hr=59.0)
    prop_h = HemodynamicModel(prop_p)
    pk = PropofolPKEleveld(prop_p, concomitant_opioids=False)
    for sec in range(25 * 60):
        rate = (2.5 * 75.0 / 20.0 if sec < 20 else 0.0) + 0.2 * 75.0 / 60.0
        cp = pk.step(1.0, rate).c1
        st_norm = prop_h.step(1.0, cp, 0.0, 0.0, -2.0, 40.2, 130.0, ph=7.39)
    for _ in range(10 * 60):
        cp = pk.step(1.0, 0.2 * 75.0 / 60.0).c1
        st_hyp = prop_h.step(1.0, cp, 0.0, 0.0, -2.0, 52.5, 130.0, ph=7.30)
    assert -9.0 < st_hyp.map - st_norm.map < -2.5
    assert -2.0 < st_hyp.hr - st_norm.hr < 6.0

    # Cullen and Eger 1974 Table 3: 1 MAC volatile anesthesia preserves a substantial
    # fraction of awake hypercapnic cardiac-output drive (vs deep propofol), avoiding
    # deep hypotension during mild routine hypercapnia (PaCO2 40 -> 50 mmHg).
    sevo_h = HemodynamicModel(awake_p)
    for _ in range(600):
        ss0 = sevo_h.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 100.0, mac_sevo=1.0, ph=7.40)
    for _ in range(600):
        ss1 = sevo_h.step(1.0, 0.0, 0.0, 0.0, -2.0, 50.0, 100.0, mac_sevo=1.0, ph=7.32)
    assert ss1.co / ss0.co - 1.0 > 0.08
    assert ss1.map - ss0.map > -3.0

    # Unconscious etomidate blunts the awake hypercapnic sympathetic surge.
    etom_h = HemodynamicModel(awake_p)
    for _ in range(600):
        se0 = etom_h.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 100.0, ce_etomidate=0.8, ph=7.40)
    for _ in range(600):
        se1 = etom_h.step(1.0, 0.0, 0.0, 0.0, -2.0, 50.0, 100.0, ce_etomidate=0.8, ph=7.32)
    assert se1.hr - se0.hr < st1.hr - st0.hr - 3.0
    assert se1.map - se0.map < st1.map - st0.map - 2.0


@pytest.mark.clinical
def test_sevoflurane_vs_propofol_hemodynamic_partition_and_hypertensive_map_ratio():
    """Head-to-head sevoflurane vs propofol partition (Xu 2014; Beck 2001; van Limmen 2020)
    and steeper baseline-MAP sensitivity under propofol than sevoflurane (Morley 2010)."""
    def _steady(prop: float, sevo: float, remi: float = 0.0, baseline_map: float = 92.0):
        model = HemodynamicModel(
            Patient(age=60, weight=70.0, height=170.0, sex="male", baseline_map=baseline_map, baseline_hr=72.0)
        )
        for _ in range(1800):
            st = model.step(1.0, prop, remi, 0.0, -2.0, 40.0, 98.0, mac_sevo=sevo)
        return st

    # Equipotent maintenance (~1 MAC sevoflurane vs ~4 mcg/mL propofol, both with remi 3 ng/mL):
    # sevoflurane lowers SVR more while preserving higher CO and SV.
    st_prop = _steady(4.0, 0.0, remi=3.0)
    st_sevo = _steady(0.0, 1.0, remi=3.0)
    assert st_sevo.svr < st_prop.svr
    assert st_sevo.co > st_prop.co
    assert st_sevo.sv > st_prop.sv

    # Hypertensive vs normotensive MAP drop ratio rises less under sevoflurane than propofol.
    p_norm, p_htn = _steady(4.0, 0.0, baseline_map=85.0), _steady(4.0, 0.0, baseline_map=115.0)
    s_norm, s_htn = _steady(0.0, 1.0, baseline_map=85.0), _steady(0.0, 1.0, baseline_map=115.0)
    prop_ratio = (1.0 - p_htn.map / 115.0) / (1.0 - p_norm.map / 85.0)
    sevo_ratio = (1.0 - s_htn.map / 115.0) / (1.0 - s_norm.map / 85.0)
    assert sevo_ratio < prop_ratio


@pytest.mark.invariant
def test_propofol_sevoflurane_handoff_is_strictly_subadditive():
    """Propofol-sevoflurane combined anesthetic hemodynamic factors are strictly sub-additive."""
    from anasim.physiology.hemo_drugs import compute_anesthetic_factors

    cfg = HemodynamicConfig()
    f_prop = compute_anesthetic_factors(cfg, 3.0, 0.0, 0.0, 0.0, 1.0, -0.15)
    f_sevo = compute_anesthetic_factors(cfg, 0.0, 0.0, 1.0, 0.0, 1.0, -0.15)
    f_both = compute_anesthetic_factors(cfg, 3.0, 0.0, 1.0, 0.0, 1.0, -0.15)
    assert f_prop[0] * f_sevo[0] < f_both[0] < min(f_prop[0], f_sevo[0])
    assert f_prop[1] * f_sevo[1] < f_both[1] < min(f_prop[1], f_sevo[1])


@pytest.mark.invariant
def test_arteriolar_co2_washout_recovers_faster_than_hypercapnic_onset():
    """Arteriolar CO2 washout recovers faster on return to normocapnia than hypercapnic onset develops."""
    co2_m = _model()
    for _ in range(180):
        co2_m.step(2.0, 3.5, 0.0, 0.0, -2.0, 40.0, 98.0)
    base_co2_tpr = co2_m._co2_tpr_factor
    for _ in range(60):
        co2_m.step(1.0, 3.5, 0.0, 0.0, -2.0, 55.0, 98.0)
    onset_60 = abs(co2_m._co2_tpr_factor - base_co2_tpr)
    for _ in range(600):
        co2_m.step(1.0, 3.5, 0.0, 0.0, -2.0, 55.0, 98.0)
    peak_co2_tpr = co2_m._co2_tpr_factor
    for _ in range(60):
        co2_m.step(1.0, 3.5, 0.0, 0.0, -2.0, 40.0, 98.0)
    washout_frac = abs(peak_co2_tpr - co2_m._co2_tpr_factor) / max(1e-6, abs(peak_co2_tpr - base_co2_tpr))
    onset_frac = onset_60 / max(1e-6, abs(peak_co2_tpr - base_co2_tpr))
    assert washout_frac > onset_frac + 0.35


@pytest.mark.clinical
def test_hyperthermia_tachycardia_and_heat_vasodilation_karjalainen_1986_and_rowell_1969():
    """Karjalainen and Viitasalo 1986: fever raises HR ~8.5 bpm/°C across 37.2-39.4 °C.
    Rowell 1969 and Crandall and González-Alonso 2010: passive heat stress lowers
    TPR and raises CO while preserving MAP, without stacking additively with sepsis."""
    def _steady_temp(temp_c: float, sepsis: float = 0.0):
        model = HemodynamicModel(Patient(age=25, weight=72.0, height=176.0, sex="male", baseline_hr=68.0, baseline_map=92.0))
        model.sepsis_severity = sepsis
        for _ in range(1200):
            st = model.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 98.0, temp_c=temp_c)
        return st

    st_37 = _steady_temp(37.0)
    st_395 = _steady_temp(39.5)
    hr_slope = (st_395.hr - st_37.hr) / 2.5
    assert 5.5 < hr_slope < 11.5
    assert st_395.svr < st_37.svr * 0.90
    assert st_395.co > st_37.co * 1.15
    assert abs(st_395.map - st_37.map) < 8.0

    # Non-additive with sepsis: febrile tachycardia + vasodilation do not double-count septic shock.
    st_sep_37 = _steady_temp(37.0, sepsis=0.8)
    st_sep_395 = _steady_temp(39.5, sepsis=0.8)
    assert st_sep_395.hr - st_sep_37.hr < (st_395.hr - st_37.hr) * 0.75
    assert st_sep_395.svr >= st_sep_37.svr * 0.85


@pytest.mark.invariant
def test_midazolam_propofol_opioid_venous_pooling_floor():
    """Combined midazolam + propofol + opioid lowers MAP and CO from awake baseline while
    staying above the non-additive venous pooling floor."""
    htn = HemodynamicModel(Patient(age=65, weight=80.0, height=175.0, sex="male", baseline_map=112.0, baseline_hr=74.0))
    st_awake = htn.step(0.0, 0.0, 0.0, 0.0, -2.0, 40.0, 98.0)
    for _ in range(180):
        st_combo = htn.step(
            2.0, 4.5, 4.0, 0.0, -2.0, 40.0, 98.0, ce_midazolam=300.0,
        )
    assert 2.2 < st_combo.co < st_awake.co - 0.5
    assert 55.0 < st_combo.map < st_awake.map - 15.0


def test_propofol_induction_blunts_phenylephrine_reflex_bradycardia(engine_factory, advance_time):
    """Rapid baroreflex transit blunts reflex bradycardia shortly after propofol induction."""
    awake = engine_factory(
        config=SimulationConfig(mode="awake", maintenance_fluid_ml_hr=0.0, rng_seed=3),
        start=True,
    )
    prop = copy.deepcopy(awake)
    prop.give_drug_bolus("propofol", 140.0)
    advance_time(awake, 20.0, dt=0.5, monitors=False)
    advance_time(prop, 20.0, dt=0.5, monitors=False)
    hr_a0, hr_p0 = awake.state.hr, prop.state.hr
    map_a0, map_p0 = awake.state.map, prop.state.map
    awake.give_drug_bolus("phenyl", 100.0)
    prop.give_drug_bolus("phenyl", 100.0)
    min_a, min_p = hr_a0, hr_p0
    max_map_a, max_map_p = map_a0, map_p0
    for _ in range(80):
        advance_time(awake, 0.5, dt=0.5, monitors=False)
        advance_time(prop, 0.5, dt=0.5, monitors=False)
        min_a = min(min_a, awake.state.hr)
        min_p = min(min_p, prop.state.hr)
        max_map_a = max(max_map_a, awake.state.map)
        max_map_p = max(max_map_p, prop.state.map)
    assert max_map_a > map_a0 + 4.0 and max_map_p > map_p0 + 6.0
    assert (hr_a0 - min_a) > 3.0
    assert (hr_p0 - min_p) < (hr_a0 - min_a) - 1.5


@pytest.mark.clinical
def test_anesthesia_blunts_mild_hypoxic_tachycardia_while_preserving_severe_hypoxemic_breakthrough():
    """Extending anesthetic carotid-body HVR blunting (halothane in Knill and Gelb 1978;
    propofol in Blouin 1993) to the cardiac limb, propofol attenuates mild hypoxic
    tachycardia (PaO2 62 mmHg) while preserving calibrated breakthrough tachycardia at
    severe hypoxemia (PaO2 42 mmHg)."""
    pt = Patient(age=40, weight=70.0, height=170.0, sex="male", baseline_map=90.0, baseline_hr=72.0)
    awake_norm = HemodynamicModel(pt)
    awake_mild = HemodynamicModel(pt)
    prop_norm = HemodynamicModel(pt)
    prop_mild = HemodynamicModel(pt)
    prop_sev = HemodynamicModel(pt)
    for _ in range(180):
        st_an = awake_norm.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
        st_am = awake_mild.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 62.0)
        st_pn = prop_norm.step(1.0, 2.5, 0.0, 0.0, -2.0, 40.0, 95.0)
        st_pm = prop_mild.step(1.0, 2.5, 0.0, 0.0, -2.0, 40.0, 62.0)
        st_ps = prop_sev.step(1.0, 2.5, 0.0, 0.0, -2.0, 40.0, 42.0)
    awake_mild_rise = st_am.hr - st_an.hr
    prop_mild_rise = st_pm.hr - st_pn.hr
    prop_sev_rise = st_ps.hr - st_pn.hr
    assert awake_mild_rise > 1.5
    assert prop_mild_rise < 0.6 * awake_mild_rise
    assert prop_sev_rise > prop_mild_rise + 4.0


@pytest.mark.clinical
def test_peep_pleural_transmission_raises_intracavitary_lap_without_coronary_double_count(
    engine_factory, advance_time,
):
    """Positive PEEP transmits pleural pressure into intracavitary LAP (Bellemare 2007
    positive-pressure slope 0.94; Teboul 1989 PAOP tracking LVEDP across PEEP) while
    transmural filling pressure stays lower and does not trigger false coronary ischemia
    in a healthy heart."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=11), start=True)
    eng.set_vent_settings(mode="VCV", rr=12.0, vt=0.50, peep=0.0, ie="1:2")
    advance_time(eng, 45.0, dt=0.5, monitors=False)
    lap_0 = eng.hemo.state.lap
    lap_tm_0 = eng.hemo._effective_lap_tm()

    eng.set_vent_settings(mode="VCV", rr=12.0, vt=0.50, peep=15.0, ie="1:2")
    advance_time(eng, 45.0, dt=0.5, monitors=False)
    lap_15 = eng.hemo.state.lap
    lap_tm_15 = eng.hemo._effective_lap_tm()

    assert lap_15 > lap_0 + 2.5
    assert lap_15 - lap_tm_15 > 2.0
    assert lap_tm_15 <= lap_tm_0 + 1.0
    assert eng.hemo.coronary.ischemia < 0.05


@pytest.mark.invariant
def test_sepsis_does_not_raise_febrile_hemorrhagic_svr_and_vasodilators_stay_additive():
    """Sepsis does not pull febrile hemorrhagic vasodilation upward, and vasodilators remain
    additive under pressor saturation."""
    m_base = _model()
    m_sep = _model()
    m_sep.sepsis_severity = 0.4
    for m in (m_base, m_sep):
        m.add_volume(-1800.0)
        for _ in range(90):
            m.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, temp_c=40.5)
    assert m_sep.state.svr <= m_base.state.svr + 1.0

    m_press = _model()
    m_combo = _model()
    for _ in range(90):
        st_p = m_press.step(1.0, 3.0, 0.0, 20.0, -2.0, 40.0, 95.0, ce_phenyl=80.0, ce_vaso=120.0)
        st_c = m_combo.step(
            1.0, 3.0, 0.0, 20.0, -2.0, 40.0, 95.0,
            ce_phenyl=80.0, ce_vaso=120.0, ce_mil=300.0, ce_dobu=300.0,
        )
    assert st_c.svr < st_p.svr * 0.85


@pytest.mark.invariant
def test_brainstem_loss_gates_sympatholytics_and_thermal_redistribution(engine_factory, advance_time):
    """Zero brainstem viability eliminates central sympatholytic MAP drops (midazolam, high spinal)
    and neuraxial thermal redistribution."""
    base = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=11), start=True)
    base.cerebral.brainstem_injury = 1.0
    base.cerebral.cortical_injury = 1.0
    assert base.cerebral.brainstem_viability == 0.0
    base.set_airway_mode("ETT")
    base.set_vent_power(True)
    advance_time(base, 30.0, dt=1.0, monitors=False)
    map_bd0 = base.state.map

    # Midazolam causes no central sympatholytic MAP drop once brainstem viability is zero.
    base.give_drug_bolus("midazolam", 15.0)
    advance_time(base, 60.0, dt=1.0, monitors=False)
    assert abs(base.state.map - map_bd0) < 3.0

    # High spinal neuraxial block produces no further MAP drop when brainstem tone is already absent.
    map_pre_spinal = base.state.map
    base.trigger_high_spinal()
    advance_time(base, 60.0, dt=1.0, monitors=False)
    assert abs(base.state.map - map_pre_spinal) < 3.0

    # Neuraxial thermal redistribution is also gated off at zero brainstem viability.
    t_no_block = ThermalModel(Patient()).step_temperature(
        600.0, 37.0, 0.0, neuraxial_redistribution_depth=0.0, brainstem_viability=0.0,
    )
    t_block = ThermalModel(Patient()).step_temperature(
        600.0, 37.0, 0.0, neuraxial_redistribution_depth=0.9, brainstem_viability=0.0,
    )
    assert t_block == pytest.approx(t_no_block, abs=1e-9)


@pytest.mark.clinical
def test_appleton_1985_phenylephrine_venous_recruitment_in_sympatholytic_shock(engine_factory, advance_time):
    """Sympathetic blockade preserves exogenous phenylephrine venous recruitment (canine Appleton 1985)."""
    sp = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=12), start=True)
    sp.set_airway_mode("ETT")
    sp.set_vent_power(True)
    sp.trigger_high_spinal()
    advance_time(sp, 180.0, dt=1.0, monitors=False)
    mcfp_pre = sp.hemo.state.mcfp
    sp.give_drug_bolus("phenyl", 200.0)
    advance_time(sp, 45.0, dt=1.0, monitors=False)
    assert sp.hemo.state.mcfp > mcfp_pre + 0.3


@pytest.mark.invariant
def test_stressed_volume_continuity_and_dhca_baroreflex_hold():
    """Signed stressed volume stays continuous across vasopressor onset in hypovolemic vasoplegia,
    and DHCA holds the baroreflex setpoint constant."""
    m0 = _model()
    m0.sepsis_severity = 0.9
    m0.add_volume(-1500.0)
    for _ in range(30):
        m0.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
    m_eps = copy.deepcopy(m0)
    m_hi = copy.deepcopy(m0)
    st0 = m0.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_phenyl=0.0)
    st_eps = m_eps.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_phenyl=1e-6)
    st_hi = m_hi.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_phenyl=40.0)
    assert abs(m_eps._calc_stressed_volume() - m0._calc_stressed_volume()) < 0.05
    assert abs(st_eps.map - st0.map) < 0.05
    assert st_hi.map > st0.map + 3.0

    dhca = _model()
    dhca.step(0.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
    sp0 = dhca._baro_setpoint
    dhca.rhythm_type = RhythmType.ASYSTOLE
    for _ in range(120):
        dhca.step(
            5.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0,
            temp_c=18.0,
            ecmo_arterial_flow_l_min=0.0,
            aortic_cross_clamp=True,
            cardioplegia_arrest=True,
        )
    assert dhca._aortic_cross_clamp and dhca._cardioplegia_arrest
    assert dhca._baro_setpoint == pytest.approx(sp0, abs=1e-9)


@pytest.mark.invariant
def test_initialize_steady_state_acidosis_scaling_and_nonfinite_guards():
    """initialize_steady_state scales norepinephrine by acidosis pH and sanitizes non-finite inputs."""
    m_norm = _model()
    m_norm.initialize_steady_state(
        cp_prop=2.0, cp_remi=0.0, ce_nore=10.0, pit=-2.0, paco2=40.0, pao2=95.0, ph=7.4,
    )
    norm_map = m_norm.state.map

    m_acid = _model()
    m_acid.initialize_steady_state(
        cp_prop=2.0, cp_remi=0.0, ce_nore=10.0, pit=-2.0, paco2=40.0, pao2=95.0, ph=7.0,
    )
    map_init = m_acid.state.map
    st_next = m_acid.step(0.0, 2.0, 0.0, 10.0, -2.0, 40.0, 95.0, ph=7.0)
    assert map_init < norm_map - 15.0
    assert st_next.map == pytest.approx(map_init, abs=0.25)

    m_nan = _model()
    m_nan.initialize_steady_state(
        cp_prop=math.nan, cp_remi=math.inf, ce_nore=math.nan, mac_sevo=-math.inf,
        remifentanil_cp=math.nan, ce_slow_opioid=math.inf, pit=math.nan,
        peep_cmH2O=math.nan, shivering=math.inf, vasoconstriction_threshold_c=math.nan,
    )
    assert math.isfinite(m_nan.state.map) and math.isfinite(m_nan.state.hr) and math.isfinite(m_nan.state.co)


@pytest.mark.invariant
def test_post_fluid_electrolyte_and_osmotic_changes_refresh_hemo_and_pacing_same_step(engine_factory):
    """Calcium reversal of hyperkalemic pacing block and D50W osmotic shifts project fresh
    hemodynamics and pacemaker capture on the same step without a next-step jump."""
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=31), start=True)
    eng.hemo.fluids.add_kcl(22.0)
    eng.step(1.0)
    eng.set_pacing(mode="VVI", rate_bpm=80, output_ma=10.0, route="transcutaneous")
    thresh = eng.pacemaker.capture_threshold_ma(
        hyperkalemia_block=eng.hemo.hyperkalemia_block, temp_c=eng.state.temp_c,
    )
    eng.set_pacing(mode="VVI", rate_bpm=80, output_ma=round(thresh - 2.0, 2), route="transcutaneous")
    eng.step(1.0)
    assert eng.state.pacing_capture is False
    eng.give_calcium_chloride(1000.0)
    eng.step(2.0)
    hr1, map1, cap1 = eng.state.hr, eng.state.map, eng.state.pacing_capture
    assert cap1 is True
    eng.step(0.01)
    assert eng.state.pacing_capture is True
    assert abs(eng.state.hr - hr1) < 0.25
    assert abs(eng.state.map - map1) < 0.25

    d50 = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=32), start=True)
    g0, bv0 = d50.state.glucose, d50.hemo.blood_volume
    d50.give_d50w(50.0)
    d50.step(2.0)
    assert d50.state.glucose > g0 + 2.0 and d50.hemo.blood_volume > bv0 + 1.0
    m1 = d50.state.map
    d50.step(0.01)
    assert abs(d50.state.map - m1) < 0.15


@pytest.mark.invariant
def test_sepsis_and_anaphylaxis_tachycardia_attenuated_in_brain_death():
    """Brain death removes the central sympathetic component of septic and anaphylactic tachycardia
    while retaining direct inflammatory/H2 SA-node chronotropy."""
    pt = Patient(age=40, weight=70.0, height=175.0, sex="male")
    for attr in ("sepsis_severity", "anaphylaxis_severity"):
        intact_ctrl, intact_crisis = HemodynamicModel(pt), HemodynamicModel(pt)
        bd_ctrl, bd_crisis = HemodynamicModel(pt), HemodynamicModel(pt)
        setattr(intact_crisis, attr, 0.9)
        setattr(bd_crisis, attr, 0.9)
        for _ in range(180):
            s_ic = intact_ctrl.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, brainstem_viability=1.0)
            s_ix = intact_crisis.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, brainstem_viability=1.0)
            s_bc = bd_ctrl.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, brainstem_viability=0.0)
            s_bx = bd_crisis.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, brainstem_viability=0.0)
        intact_rise = s_ix.hr - s_ic.hr
        bd_rise = s_bx.hr - s_bc.hr
        assert 2.0 < bd_rise < 0.6 * intact_rise


@pytest.mark.invariant
def test_methylene_blue_rescues_svr_in_combined_vasoplegia_and_micro_volume_invalidates_cache():
    """Methylene blue lifts SVR above the floor even during combined distributive shock plus
    post-CPB vasoplegia, and cumulative sub-milliliter volume changes invalidate cached HemoState."""
    pt = Patient(age=40, weight=70.0, height=175.0, sex="male")
    hm_ctrl, hm_mb = HemodynamicModel(pt), HemodynamicModel(pt)
    for hm, mb_fac in ((hm_ctrl, 1.0), (hm_mb, 1.45)):
        hm.step(
            1.0, 0.0, 0.0, 0.0, 0.0, 40.0, 100.0,
            mac_sevo=0.5, crisis_svr=-6000.0, extra_vasoplegia_svr_factor=0.58,
            methylene_blue_svr_factor=mb_fac,
        )
    assert hm_mb.state.svr > hm_ctrl.state.svr + 2.0
    assert hm_mb.state.map > hm_ctrl.state.map + 10.0

    hm_vol = HemodynamicModel(pt)
    hm_vol.add_volume(500.0)
    _ = hm_vol.state
    for _ in range(500):
        hm_vol.add_volume(-0.4)
    st_cached = hm_vol.state
    hm_vol.invalidate_state_cache()
    assert st_cached.map == pytest.approx(hm_vol.state.map, abs=0.05)


@pytest.mark.clinical
def test_pvr_vasomotor_modifiers_and_vasopressin_rv_sparing():
    """Kiely 1996 / Balanos 2003 / Schulte-Sasse 1982 / Currigan 2014 (isolated human arteries):
    hypercapnia, N2O, and alpha-1 pressors raise PVR while vasopressin spares PVR;
    COPD/PH RVs lose output under vasomotor PVR load while healthy RVs preserve output."""
    healthy = HemodynamicModel(Patient())
    copd = HemodynamicModel(Patient(copd_severity=0.8))
    for hm in (healthy, copd):
        hm.initialize_steady_state(0.0, 0.0, 0.0)
        for _ in range(60):
            hm.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
    pvr0_h, co0_h = healthy.state.pvr, healthy.state.co
    pvr0_c, co0_c = copd.state.pvr, copd.state.co

    for _ in range(120):
        healthy.step(1.0, 0.0, 0.0, 0.0, -2.0, 55.0, 95.0, mac_n2o=0.67)
        copd.step(1.0, 0.0, 0.0, 0.0, -2.0, 55.0, 95.0, mac_n2o=0.67)
    assert healthy.state.pvr > pvr0_h * 1.35
    assert copd.state.pvr > pvr0_c * 1.55
    assert healthy.state.co >= co0_h * 0.95
    assert copd.state.co / co0_c < healthy.state.co / co0_h - 0.05

    hm_ne = HemodynamicModel(Patient())
    hm_va = HemodynamicModel(Patient())
    for hm in (hm_ne, hm_va):
        hm.initialize_steady_state(0.0, 0.0, 0.0)
        for _ in range(60):
            hm.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
    pvr_base = hm_ne.state.pvr
    for _ in range(120):
        hm_ne.step(1.0, 0.0, 0.0, 15.0, -2.0, 40.0, 95.0)
        hm_va.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_vaso=120.0)
    assert hm_ne.state.pvr > pvr_base * 1.10
    assert hm_va.state.pvr == pytest.approx(pvr_base, rel=0.02)


@pytest.mark.clinical
def test_normocapnic_hypoxia_chemoreflex_and_hypercapnia_synergy():
    """Kontos 1967 (humans and dogs) / Somers 1989 (extending ventilatory/MSNA synergy): awake
    normocapnic hypoxia raises HR and CO while lowering SVR; adding hypercapnia produces
    super-additive chemoreflex HR and pressor synergy."""
    base = HemodynamicModel(Patient())
    base.initialize_steady_state(0.0, 0.0, 0.0)
    for _ in range(60):
        s0 = base.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, sao2=98.0)

    hyp = copy.deepcopy(base)
    co2 = copy.deepcopy(base)
    both = copy.deepcopy(base)
    for _ in range(300):
        s_hyp = hyp.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 38.0, sao2=73.0)
        s_co2 = co2.step(1.0, 0.0, 0.0, 0.0, -2.0, 52.0, 95.0, sao2=98.0)
        s_both = both.step(1.0, 0.0, 0.0, 0.0, -2.0, 52.0, 38.0, sao2=73.0)
    assert s_hyp.hr - s0.hr >= 12.0
    assert s_hyp.co / s0.co >= 1.12
    assert s_hyp.svr < s0.svr * 0.94
    assert s_both.hr > max(s_hyp.hr, s_co2.hr) + 4.0
    assert s_both.map > max(s_hyp.map, s_co2.map) + 2.0


@pytest.mark.clinical
def test_crystalloid_redistribution_scales_with_baseline_map():
    """AnaSim anchors crystalloid redistribution to baseline MAP (volume kinetics in Ewaldsson and
    Hahn 2001 / Hahn 2021) so chronic hypertension does not artificially accelerate resting
    crystalloid extravasation compared with normotensive baseline MAP."""
    norm = HemodynamicModel(Patient(baseline_map=85.0))
    htn = HemodynamicModel(Patient(baseline_map=125.0))
    for hm in (norm, htn):
        hm.initialize_steady_state(0.0, 0.0, 0.0)
        hm.add_volume(500.0, label="crystalloid")
        for _ in range(900):
            hm.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
    assert norm.crystalloid.interstitial_ml > 50.0
    assert htn.crystalloid.interstitial_ml > 50.0
    assert htn.crystalloid.interstitial_ml <= norm.crystalloid.interstitial_ml * 1.15


@pytest.mark.invariant
def test_step_finite_fast_path_clamping_huge_dt_and_atomic_invalid_fluid_label():
    """HemodynamicModel.step clamps extreme finite inputs and huge dt, and add_volume rejects
    invalid fluid labels atomically without mutating blood volume."""
    m_ext = _model()
    m_cap = _model()
    st_ext = m_ext.step(
        1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0,
        ecmo_arterial_flow_l_min=1e308, osmotic_diuresis_ml_min=1e308,
    )
    st_cap = m_cap.step(
        1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0,
        ecmo_arterial_flow_l_min=20.0, osmotic_diuresis_ml_min=1e4,
    )
    assert m_ext._ecmo_arterial_flow_l_min == 20.0
    assert st_ext.map == pytest.approx(st_cap.map, abs=1e-9)
    assert m_ext.blood_volume == pytest.approx(m_cap.blood_volume, abs=1e-9)

    m_huge = _model()
    st_huge = m_huge.step(
        1e9, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0,
        ecmo_arterial_flow_l_min=1e308, osmotic_diuresis_ml_min=1e308,
    )
    assert math.isfinite(st_huge.map) and math.isfinite(st_huge.co) and math.isfinite(st_huge.hr)
    assert math.isfinite(m_huge.blood_volume) and m_huge.blood_volume >= 500.0

    m_vol = _model()
    m_vol.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
    bv0, hb0, rbc0 = m_vol.blood_volume, m_vol.hb_mass, m_vol.red_cell_volume_ml
    prev_co0, blood_in0, plasma0 = m_vol._prev_co, m_vol.total_blood_in_ml, m_vol.fluids.plasma_l
    for bad_label in ("unknown_fluid", 123):
        with pytest.raises((KeyError, ValueError)):
            m_vol.add_volume(250.0, label=bad_label)  # type: ignore[arg-type]
        assert m_vol.blood_volume == bv0
        assert m_vol.hb_mass == hb0
        assert m_vol.red_cell_volume_ml == rbc0
        assert m_vol._prev_co == prev_co0
        assert m_vol.total_blood_in_ml == blood_in0
        assert m_vol.fluids.plasma_l == plasma0


@pytest.mark.invariant
def test_combine_saturating_gains_overflow_and_inf_handling():
    """combine_saturating_gains saturates finitely on large finite values and propagates +inf."""
    from anasim.physiology.hemo_drugs import (
        combine_positive_gains,
        combine_saturating_factors,
        combine_saturating_gains,
    )

    val = combine_saturating_gains((1e308, 1e308), 2.0)
    assert math.isfinite(val)
    assert val == pytest.approx(1e308, rel=1e-12)
    assert combine_saturating_gains((1e308, 1e308), 1e-320) == pytest.approx(1e308, rel=1e-12)
    assert combine_saturating_gains((math.inf, 1.0), 2.0) == math.inf
    assert combine_positive_gains((math.inf, 1.0), 2.0) == math.inf
    assert combine_saturating_factors((math.inf, 0.5), 2.0) == math.inf
    assert combine_saturating_factors((math.inf, 0.0), 2.0) == 0.0


@pytest.mark.invariant
def test_catechol_gain_albuterol_brady_and_venous_recruitment_attenuation():
    """Albuterol obeys catechol_gain blunting and drives _adrenergic_chrono in SINUS_BRADY;
    epinephrine and dexmedetomidine venous recruitment attenuate in acidemia and sepsis."""
    pt = Patient(age=40, weight=70, height=175, sex="male")

    def _alb_response(ph: float, sepsis: float) -> tuple[float, float]:
        m0, m1 = HemodynamicModel(pt), HemodynamicModel(pt)
        m0.sepsis_severity = m1.sepsis_severity = sepsis
        for _ in range(90):
            s0 = m0.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ph=ph)
            s1 = m1.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ph=ph, ce_albuterol_sys=25.0)
        return s1.hr - s0.hr, (s0.svr - s1.svr) / s0.svr

    hr_norm, svr_norm = _alb_response(7.4, 0.0)
    hr_acid, svr_acid = _alb_response(7.0, 0.0)
    hr_sep, svr_sep = _alb_response(7.4, 0.7)
    assert 0.0 < hr_acid < hr_norm - 0.5
    assert 0.0 < hr_sep < hr_norm - 1.5
    assert 0.0 < svr_acid < svr_norm - 0.005
    assert 0.0 < svr_sep < svr_norm - 0.005

    brady_ctrl, brady_alb = HemodynamicModel(pt), HemodynamicModel(pt)
    brady_ctrl.rhythm_type = brady_alb.rhythm_type = RhythmType.SINUS_BRADY
    for _ in range(30):
        sb0 = brady_ctrl.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
        sb1 = brady_alb.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_albuterol_sys=25.0)
    assert brady_alb._adrenergic_chrono > 10.0
    assert sb1.hr > sb0.hr + 10.0

    # Epinephrine venous alpha recruitment (under propofol venodilation) attenuates in acidemia and sepsis.
    epi_vals: dict[str, tuple[float, float]] = {}
    for label, ph, sepsis in (("norm", 7.4, 0.0), ("acid", 7.0, 0.0), ("sepsis", 7.4, 0.7)):
        mc, me = HemodynamicModel(pt), HemodynamicModel(pt)
        mc.sepsis_severity = me.sepsis_severity = sepsis
        for _ in range(90):
            mc.step(1.0, 4.0, 0.0, 0.0, -2.0, 40.0, 95.0, ph=ph)
            me.step(1.0, 4.0, 0.0, 0.0, -2.0, 40.0, 95.0, ph=ph, ce_epi=20.0)
        epi_vals[label] = (me._epi_venous_alpha, me._calc_stressed_volume() - mc._calc_stressed_volume())
    assert 0.0 < epi_vals["acid"][0] < epi_vals["norm"][0] * 0.90
    assert 0.0 < epi_vals["sepsis"][0] < epi_vals["norm"][0] * 0.75
    assert 0.0 < epi_vals["acid"][1] < epi_vals["norm"][1] * 0.92
    assert 0.0 < epi_vals["sepsis"][1] < epi_vals["norm"][1] * 0.80

    # Dexmedetomidine venous recruitment attenuates in acidemia and sepsis.
    dex_dsv: dict[str, float] = {}
    for label, ph, sepsis in (("norm", 7.4, 0.0), ("acid", 7.0, 0.0), ("sepsis", 7.4, 0.7)):
        mc, md = HemodynamicModel(pt), HemodynamicModel(pt)
        mc.sepsis_severity = md.sepsis_severity = sepsis
        for _ in range(90):
            mc.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ph=ph)
            md.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ph=ph, ce_dex_vasc=10.0)
        dex_dsv[label] = md._calc_stressed_volume() - mc._calc_stressed_volume()
    assert 0.0 < dex_dsv["acid"] < dex_dsv["norm"] * 0.90
    assert 0.0 < dex_dsv["sepsis"] < dex_dsv["norm"] * 0.75


@pytest.mark.invariant
def test_post_shock_escape_vtach_degeneration_and_ddd_afib_symmetry():
    """Post-shock escape accounts for LAST/Mg, VTACH degeneration includes toxic_stress,
    and DDD AFib exit block matches VVI spikes."""
    from anasim.physiology.arrhythmia import ArrhythmiaModel
    from anasim.physiology.pacing import CardiacPacemaker

    # Post-shock asystole escape accounts for last_block and hypermagnesemia.
    escape_times: dict[str, int] = {}
    for label, last_blk, mg_mmol in (
        ("base", 0.0, 0.85),
        ("last", 0.95, 0.85),
        ("mg", 0.0, 12.0),
    ):
        arr = ArrhythmiaModel(np.random.default_rng(7))
        arr.after_shock(
            RhythmType.VFIB, RhythmType.ASYSTOLE,
            ischemia=0.0, hypoxia=0.0, energy_failure=0.0, energy_reserve=1.0, perfusing=True,
        )
        r = RhythmType.ASYSTOLE
        for t_s in range(1, 1000):
            r = arr.step(
                1.0, r, ischemia=0.0, hypoxia=0.0, energy_failure=0.0,
                electrically_silent=False, perfusing=True, lidocaine=0.0, amiodarone=0.0,
                last_block=last_blk, magnesium_mmol_l=mg_mmol,
            )
            if r != RhythmType.ASYSTOLE:
                escape_times[label] = t_s
                break
    assert escape_times["last"] > 3 * escape_times["base"]
    assert escape_times["mg"] > 3 * escape_times["base"]

    # VTACH degeneration includes toxic_stress even without ischemia, hypoxia, or electrolyte derangement.
    arr_clean = ArrhythmiaModel(np.random.default_rng(11))
    arr_toxic = ArrhythmiaModel(np.random.default_rng(11))
    r_clean = r_toxic = RhythmType.VTACH
    for _ in range(300):
        r_clean = arr_clean.step(
            1.0, r_clean, ischemia=0.0, hypoxia=0.0, energy_failure=0.0,
            electrically_silent=False, perfusing=True, lidocaine=0.0, amiodarone=0.0, toxic_stress=0.0,
        )
        if r_toxic == RhythmType.VTACH:
            r_toxic = arr_toxic.step(
                1.0, r_toxic, ischemia=0.0, hypoxia=0.0, energy_failure=0.0,
                electrically_silent=False, perfusing=True, lidocaine=0.0, amiodarone=0.0, toxic_stress=1.0,
            )
    assert r_clean == RhythmType.VTACH
    assert r_toxic == RhythmType.VFIB

    # DDD in AFib with hypothermic 2:1 exit block still emits non-captured spikes (symmetric with VVI).
    pm_ddd = CardiacPacemaker()
    pm_ddd.configure(mode="ddd", route="epicardial", rate_bpm=70.0, output_ma=15.0)
    pm_vvi = CardiacPacemaker()
    pm_vvi.configure(mode="vvi", route="epicardial", rate_bpm=130.0, output_ma=15.0)
    assert pm_ddd.max_one_to_one_rate_bpm(22.0) < pm_ddd.upper_tracking_rate_bpm
    st_ddd = pm_ddd.evaluate(intrinsic_hr=90.0, intrinsic_rhythm=RhythmType.AFIB, temp_c=22.0)
    st_vvi = pm_vvi.evaluate(intrinsic_hr=90.0, intrinsic_rhythm=RhythmType.AFIB, temp_c=22.0)
    assert st_ddd.delivering_spikes is True and st_ddd.captured is False and st_ddd.inhibited is False
    assert st_vvi.delivering_spikes is True and st_vvi.captured is False and st_vvi.inhibited is False


@pytest.mark.clinical
@pytest.mark.invariant
def test_trendelenburg_hemodynamics_respiratory_stacking_pregnancy_vae_and_symmetry(engine_factory, advance_time):
    """Trendelenburg gives a transient CO bump that fades over ~10 min and raises intracavitary
    CVP/LAP while preserving transmural filling (Terai 1995; Geerts 2012; Sibbald 1979), stacks
    with pneumoperitoneum to raise airway pressure with partial PEEP relief (Lestar 2011;
    Cinnella 2013), preserves late-pregnancy aortocaval compression vs left_lateral, reduces VAE
    entrainment, maintains startup parity and teardown symmetry, produces no CO during
    zero-volume arrest, and updates _last_lv_emptying under nicardipine and nitroglycerin."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    advance_time(eng, 60.0, dt=1.0, monitors=False)
    co0, cvp0, paw0 = eng.state.co, eng.state.cvp, eng.state.paw_peak
    assert eng.aeration.lung_elastance_add == 0.0
    assert eng.aeration.airway_opening_pressure_add == 0.0

    eng.set_position("trendelenburg")
    advance_time(eng, 60.0, dt=1.0, monitors=False)
    co_1m, cvp_1m, paw_1m = eng.state.co, eng.state.cvp, eng.state.paw_peak
    assert 0.04 < (co_1m / co0 - 1.0) < 0.14
    assert 3.0 < (cvp_1m - cvp0) < 6.0
    assert paw_1m > paw0 + 1.5
    # Isolated Trendelenburg raises EL more than Ecw (Fahy 1996) and increases AOP.
    assert eng.aeration.lung_elastance_add > eng.aeration.chest_wall_elastance_add > 0.5
    assert eng.aeration.airway_opening_pressure_add > 1.0

    advance_time(eng, 540.0, dt=2.0, monitors=False)
    co_10m = eng.state.co
    assert co_10m < co_1m - 0.08

    # Stacking with 15 mmHg pneumoperitoneum elevates peak pressure, Ecw, EL, and AOP further;
    # PEEP unloads both Ecw and EL (Shono 2020; Tharp 2020; Covotta 2024; Grieco 2019b, 2023).
    pp = copy.deepcopy(eng)
    pp.start_pneumoperitoneum(15.0)
    advance_time(pp, 120.0, dt=2.0, monitors=False)
    paw_pp_peep5 = pp.state.paw_peak
    assert paw_pp_peep5 > paw_1m + 3.0
    assert not pp.state.cardiac_arrest
    assert pp.aeration.airway_opening_pressure_add > eng.aeration.airway_opening_pressure_add + 1.5
    e_add_5 = pp.hemo.trend_elastance_add_for_peep(5.0)
    e_add_12 = pp.hemo.trend_elastance_add_for_peep(12.0)
    assert e_add_12 < e_add_5
    el_add_5 = pp.hemo.trend_lung_elastance_add_for_peep(5.0, pneumo_elastance=8.0)
    el_add_15 = pp.hemo.trend_lung_elastance_add_for_peep(15.0, pneumo_elastance=8.0)
    assert el_add_15 < 0.5 * el_add_5
    # Obese Trendelenburg + PnP raises AOP markedly above non-obese (Grieco 2019b, 2023; Tharp 2020).
    assert (
        pp.hemo.trend_airway_opening_pressure_add_cmh2o(15.0, bmi=42.0)
        > pp.hemo.trend_airway_opening_pressure_add_cmh2o(15.0, bmi=24.0) + 2.5
    )

    # Teardown symmetry: returning to supine restores baseline CVP, CO, airway pressure, and aeration adds.
    eng.set_position("supine")
    advance_time(eng, 600.0, dt=2.0, monitors=False)
    assert eng.state.co == pytest.approx(co0, abs=0.10)
    assert eng.state.cvp == pytest.approx(cvp0, abs=0.25)
    assert eng.state.paw_peak == pytest.approx(paw0, abs=0.3)
    assert eng.aeration.lung_elastance_add < 1e-4
    assert eng.aeration.airway_opening_pressure_add < 1e-4

    # Startup parity and step-1 continuity: steady_state and awake Trendelenburg start smoothly.
    hm_tr = HemodynamicModel(Patient(position="trendelenburg"))
    hm_tr.initialize_steady_state(3.5, 2.0, 0.0, pit=-1.4)
    co_hm0 = hm_tr.state.co
    hm_tr.step(1.0, 3.5, 2.0, 0.0, -1.4, 40.0, 95.0)
    assert hm_tr.state.co == pytest.approx(co_hm0, abs=0.005)

    start_tr = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True, position="trendelenburg",
    )
    el_tr0 = start_tr.aeration.lung_elastance_add
    advance_time(start_tr, 1.0, dt=1.0, monitors=False)
    assert start_tr.aeration.lung_elastance_add == pytest.approx(el_tr0, abs=1e-6)
    advance_time(start_tr, 9.0, dt=1.0, monitors=False)
    assert start_tr.state.cvp == pytest.approx(cvp_1m, abs=0.5)
    assert start_tr.state.paw_peak == pytest.approx(paw_1m, abs=0.5)

    awake_tr = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True, position="trendelenburg",
    )
    raw_aw0 = awake_tr.resp_mech.resistance
    advance_time(awake_tr, 1.0, dt=1.0, monitors=False)
    assert awake_tr.resp_mech.resistance == pytest.approx(raw_aw0, abs=0.05)

    # Late pregnancy retains aortocaval compression in Trendelenburg relative to left_lateral.
    preg_tr = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1),
        start=True, sex="female", gestational_age_weeks=38.0, position="trendelenburg",
    )
    preg_lat = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1),
        start=True, sex="female", gestational_age_weeks=38.0, position="left_lateral",
    )
    advance_time(preg_tr, 60.0, dt=1.0, monitors=False)
    advance_time(preg_lat, 60.0, dt=1.0, monitors=False)
    assert preg_tr.state.co < preg_lat.state.co - 0.5

    # Trendelenburg lowers VAE hydrostatic entrainment compared with supine.
    vae_sup = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True, position="supine",
    )
    vae_tr = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True, position="trendelenburg",
    )
    vae_sup.start_venous_air_embolism()
    vae_tr.start_venous_air_embolism()
    advance_time(vae_sup, 180.0, dt=2.0, monitors=False)
    advance_time(vae_tr, 180.0, dt=2.0, monitors=False)
    assert vae_tr.embolism.vae_air_ml < vae_sup.embolism.vae_air_ml - 10.0

    # Zero-volume / zero-mcfp arrest produces no phantom CO from Trendelenburg or pneumoperitoneum,
    # and _last_lv_emptying responds to nicardipine and nitroglycerin SVR reduction.
    hm_zero = HemodynamicModel(Patient(position="trendelenburg"))
    hm_zero.blood_volume = 1000.0
    hm_zero.add_volume(-999.0)
    for _ in range(120):
        st_zero = hm_zero.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, pneumo_mcfp_add=6.0)
    assert hm_zero._effective_mcfp(hm_zero._last_mcfp) == 0.0
    assert st_zero.co < 0.01 and st_zero.sv < 0.1

    hm_base, hm_nic, hm_ntg = (
        HemodynamicModel(Patient(heart_failure="hfref")),
        HemodynamicModel(Patient(heart_failure="hfref")),
        HemodynamicModel(Patient(heart_failure="hfref")),
    )
    for _ in range(60):
        st_base = hm_base.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
        st_nic = hm_nic.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_nicardipine=80.0)
        st_ntg = hm_ntg.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_ntg=40.0)
    assert hm_nic._last_lv_emptying > hm_base._last_lv_emptying
    assert hm_ntg._last_lv_emptying > hm_base._last_lv_emptying
    assert st_nic.lap < st_base.lap - 0.5 and st_ntg.lap < st_base.lap - 1.0


@pytest.mark.clinical
def test_kazama_fentanyl_cardiovascular_calibration(engine_factory):
    """Kazama 1997 Tables 2-3: absolute SBP rises at the motor Cp50 and Cp95,
    relative to the no-fentanyl rise. Infusions were held to equilibrium, so
    plasma concentrations stand for effect sites. SBP and HR have separate fits.
    """
    engine = engine_factory(start=True)
    engine.start_disturbance("stim_intubation_pulse")
    engine.state.time += 40.0
    for fentanyl, propofol, baseline_sbp, increase, reference, hr, hr_percent, hr_reference in (
        (1.2, 16.4, 92.8, 19.5, 92.3 * 0.245, 70.3, 8.5, 83.7 * 0.203),
        (1.2, 32.6, 79.6, 20.2, 70.3 * 0.287, 60.4, 13.2, 65.2 * 0.199),
        (2.6, 10.6, 95.5, 15.0, 92.3 * 0.245, 64.9, 7.7, 83.7 * 0.203),
        (2.6, 21.2, 86.4, 11.9, 70.3 * 0.287, 60.8, 4.8, 65.2 * 0.199),
        (4.1, 9.8, 90.6, 12.0, 92.3 * 0.245, 62.1, 4.8, 83.7 * 0.203),
        (4.1, 19.6, 78.0, 7.8, 70.3 * 0.287, 61.4, 3.3, 65.2 * 0.199),
        (5.5, 7.9, 88.7, 7.2, 92.3 * 0.245, 60.9, 3.3, 83.7 * 0.203),
        (5.5, 15.7, 74.8, 2.0, 70.3 * 0.287, 56.5, 1.8, 65.2 * 0.199),
    ):
        engine.state.hypnotic_response_ce = engine.state.hypnotic_ce = propofol
        engine.state.fentanyl_ce = 0.0
        engine.state.opioid_ce = 0.0
        engine._tol_current = stimulus_tolerance(engine)
        control = step_disturbances(engine, 0.1)
        engine.state.fentanyl_ce = fentanyl
        engine.state.opioid_ce = opioid_equivalent(0.0, fentanyl)
        engine._tol_current = stimulus_tolerance(engine)
        treated = step_disturbances(engine, 0.1)
        expected_fraction = baseline_sbp * increase / 100.0 / reference
        assert treated.svr / control.svr == pytest.approx(expected_fraction, abs=0.11)
        assert treated.sv / control.sv == pytest.approx(treated.svr / control.svr)
        expected_hr_fraction = hr * hr_percent / 100.0 / hr_reference
        assert treated.hr / control.hr == pytest.approx(expected_hr_fraction, abs=0.14)


@pytest.mark.clinical
def test_billard_bolus_pressure_and_hr_calibration():
    """Billard 1994 Tables 1-3: bolus transfer of the Kazama 1997 fentanyl fit, before
    and 1 min after intubation averaged over 10 s, for all four propofol doses."""
    pressure_rises, hr_rises = [], []
    errors = []
    for dose in (0.0, 2.0, 4.0):
        cohorts = [case for case in BILLARD_CASES if case.fentanyl == dose]
        readings = [replay_billard(case, dt=0.5) for case in cohorts]
        pressure_rises.append(float(np.mean([after.sbp - before.sbp for before, after in readings])))
        for case, (before, after) in zip(cohorts, readings, strict=True):
            errors.append((before.sbp - case.pre_sbp,
                           (after.sbp - before.sbp) - (case.post_sbp - case.pre_sbp),
                           (after.hr - before.hr) - (case.post_hr - case.pre_hr)))
        hr_rises.append(float(np.mean([after.hr - before.hr for before, after in readings])))
    assert 0.0 < pressure_rises[2] < pressure_rises[1] < pressure_rises[0]
    assert 0.0 < hr_rises[2] < hr_rises[1] < hr_rises[0]
    pre_sbp_rmse, sbp_rise_rmse, hr_rise_rmse = np.sqrt(np.mean(np.square(errors), axis=0))
    assert pre_sbp_rmse < 15.0
    assert sbp_rise_rmse < 25.0
    assert hr_rise_rmse < 8.0


@pytest.mark.clinical
@pytest.mark.parametrize("case,ci_sd,svi_sd", [
    (SAWANO_CASES[0], 1.4, 16.0),
    (SAWANO_CASES[1], 1.1, 7.0),
    (SAWANO_CASES[2], 0.9, 11.0),
], ids=["no_fentanyl", "fentanyl_2", "fentanyl_4"])
def test_sawano_normotensive_pressure_and_flow_calibration(case, ci_sd, svi_sd):
    """Sawano 2013 Table 2a: MAP before and 1-10 min after intubation, HR at 1 and 3-10 min,
    and CI/SVI at 1 min within reported SD bands."""
    predicted = replay_sawano(case, dt=1.0)
    map_sd = float(np.median(case.map_sd))
    for model, observed, pt_sd in zip(predicted[1:], case.observed[1:], case.map_sd[1:], strict=True):
        assert model.map == pytest.approx(observed.map, abs=2 * max(map_sd, float(pt_sd)))
    for index in (2, 4, 5, 6, 7):
        assert predicted[index].hr == pytest.approx(case.observed[index].hr, abs=2 * case.hr_sd[index])
    assert predicted[2].ci == pytest.approx(case.observed[2].ci, abs=2 * ci_sd)
    assert predicted[2].svi == pytest.approx(case.observed[2].svi, abs=2 * svi_sd)
    assert predicted[2].ci > predicted[1].ci
    assert predicted[2].svi > predicted[1].svi
    assert max(point.hr for point in predicted[5:]) <= predicted[4].hr + 1.0


@pytest.mark.clinical
def test_hayakawa_propofol_fentanyl_pressure_hr_and_flow(engine_factory, advance_time):
    """Hayakawa-Fujii 2001 Table 1: SBP, derived MAP, HR, and CO at 3 min post-induction and 3 min post-intubation (plus MAP and HR at 1 min post-intubation)."""
    base = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=4), start=True,
        age=52.5, weight=60, height=165, sex="male", baseline_hr=71,
        baseline_map=77.0 + (134.0 - 77.0) / 3.0,
    )
    base.set_airway_mode("ETT")
    base.set_vent_settings(rr=12, vt=0.6, peep=0.0, ie="1:2", mode="VCV")
    base.set_vent_power(True)
    base.set_fgf(6.0, 0.0)
    base.set_continuous_fluid_rate(10.0 * base.patient.weight)
    base.give_drug_bolus("fentanyl", 3.0 * base.patient.weight)

    def reading(eng):
        s = eng.state
        return SimpleNamespace(sbp=s.sbp, map=s.map, hr=s.hr, co=s.co)

    advance_time(base, 60.0, dt=1.0, monitors=False)
    base.give_drug_bolus("propofol", 2.0 * base.patient.weight)
    advance_time(base, 180.0, dt=1.0, monitors=False)
    induction = reading(base)
    advance_time(base, 60.0, dt=1.0, monitors=False)
    assert induction.sbp == pytest.approx(102.0, abs=13.0)
    assert induction.map == pytest.approx((102.0 + 2.0 * 57.0) / 3.0, abs=11.0)
    assert induction.hr == pytest.approx(67.0, abs=11.0)
    assert induction.co == pytest.approx(4.4, abs=1.2)

    for intubation_minutes in (4.0, 5.0):
        engine = copy.deepcopy(base) if intubation_minutes == 4.0 else base
        if intubation_minutes == 5.0:
            advance_time(engine, 60.0, dt=1.0, monitors=False)
        engine.start_disturbance("stim_intubation_pulse")
        engine.set_drug_rate("propofol", 100.0)
        engine.set_fgf(3.0, 0.0, n2o_l_min=3.0)
        advance_time(engine, 60.0, dt=1.0, monitors=False)
        intubation = reading(engine)
        advance_time(engine, 120.0, dt=1.0, monitors=False)
        after = reading(engine)
        assert intubation.map == pytest.approx(94.0, abs=20.0)
        assert intubation.hr == pytest.approx(72.0, abs=11.0)
        assert after.sbp == pytest.approx(110.0, abs=20.0)
        assert after.map == pytest.approx((110.0 + 2.0 * 61.0) / 3.0, abs=16.0)
        assert after.hr == pytest.approx(70.0, abs=11.0)
        assert after.co == pytest.approx(5.2, abs=1.3)


@pytest.mark.clinical
def test_lone_fentanyl_vagal_bradycardia_vettorello_stanley(
    engine_factory, advance_time,
):
    """Vettorello 2008 / Stanley and Webster 1978: lone fentanyl slows HR dose-dependently via
    antimuscarinic-reversible vagal tone."""
    base_fent = engine_factory(
        config=SimulationConfig(mode="awake", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True, age=42, weight=70.0, height=172.0, sex="male", baseline_map=89.0, baseline_hr=72.0,
    )
    base_fent.set_airway_mode("ETT")
    base_fent.set_vent_settings(rr=12.0, vt=0.5, peep=0.0, ie="1:2", mode="VCV")
    base_fent.set_vent_power(True)
    advance_time(base_fent, 60.0, dt=2.0, monitors=False)
    hr_drops = {}
    for dose in (1.0, 4.0):
        eng = copy.deepcopy(base_fent)
        h0, m0 = eng.state.hr, eng.state.map
        eng.give_drug_bolus("fentanyl", dose * 70.0)
        advance_time(eng, 300.0, dt=5.0, monitors=False)
        hr_drops[dose] = eng.state.hr - h0
        assert -12.0 < eng.state.map - m0 < 1.0
        if dose == 4.0:
            hr_pre_atr = eng.state.hr
            eng.give_drug_bolus("atropine", 0.6)
            advance_time(eng, 120.0, dt=2.0, monitors=False)
            assert eng.state.hr > hr_pre_atr + 5.0
    assert hr_drops[4.0] < hr_drops[1.0] < -0.8


@pytest.mark.clinical
def test_fentanyl_hr_propofol_depth_scaling_and_surgical_stimulation_partition(engine_factory):
    """Fentanyl HR attenuation scales with propofol depth (Kazama 1997), and sustained surgery
    partitions opioid-sensitive HR surges (Inada 1997; Jung 2012) from tonic SVR."""
    eng = engine_factory(start=True)
    resp = eng.response

    _, hr_light = resp.cardiovascular_response_fractions(2.5, 0.0, ce_fentanyl=2.0, intensity=1.64)
    _, hr_deep = resp.cardiovascular_response_fractions(10.0, 0.0, ce_fentanyl=2.0, intensity=1.64)
    _, hr_deep_hi = resp.cardiovascular_response_fractions(10.0, 0.0, ce_fentanyl=5.0, intensity=1.64)
    assert hr_light > hr_deep > hr_deep_hi > 0.0

    p_ket, _ = resp.cardiovascular_response_fractions(
        0.0, 0.0, ce_ketamine=1.5, intensity=1.0, ce_fentanyl=0.0,
    )
    p_kf, _ = resp.cardiovascular_response_fractions(
        0.0, 0.0, ce_ketamine=1.5, intensity=1.0, ce_fentanyl=6.7,
    )
    assert p_kf < 0.65 * p_ket

    eng.start_disturbance("stim_sustained_surgery")
    eng.state.time += 1200.0
    eng.hemo.ce_sevo = 1.0
    eng.pk_sevo.state.mac = 1.0
    eng.state.mac_sevo = 1.0
    eng.pk["remi"].state.ce = 0.0
    eng.state.opioid_ce = 0.0
    eng.state.fentanyl_ce = 0.0
    eng._tol_current = stimulus_tolerance(eng)
    light_surg = step_disturbances(eng, 0.1)

    eng.pk["remi"].state.ce = 6.0
    eng.state.opioid_ce = 6.0
    eng._tol_current = stimulus_tolerance(eng)
    opioid_surg = step_disturbances(eng, 0.1)

    assert light_surg.hr > 2.5
    assert opioid_surg.hr < 0.5
    assert opioid_surg.svr > 1.5
    assert light_surg.svr > opioid_surg.svr


@pytest.mark.clinical
def test_anaphylaxis_epinephrine_mast_dampening_and_beta_blocker_antagonism():
    """Therapeutic epinephrine attenuates anaphylactic vascular dysfunction and capillary leak
    via beta-2 cAMP signaling; chronic beta-blockade (partial beta-2 antagonism) and
    non-selective beta-blockade (labetalol) blunt this dampening, and ramping severity
    preserves active dampening while staying continuous across catechol_gain = 1.0."""
    normal = HemodynamicModel(Patient(age=40, weight=70.0, height=170.0, sex="male"))
    no_epi = HemodynamicModel(Patient(age=40, weight=70.0, height=170.0, sex="male"))
    bb = HemodynamicModel(Patient(age=40, weight=70.0, height=170.0, sex="male", chronic_beta_blocker=True))
    lab = HemodynamicModel(Patient(age=40, weight=70.0, height=170.0, sex="male"))
    for hm in (normal, no_epi, bb, lab):
        hm.anaphylaxis_severity = 0.8
    for _ in range(120):
        normal.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_epi=6.0)
        no_epi.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_epi=0.0)
        bb.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_epi=6.0)
        lab.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_epi=6.0, ce_labetalol=120.0)
    assert normal._anaph_vaso_sev < no_epi._anaph_vaso_sev - 0.04
    assert normal._anaphylaxis_leak_ml < no_epi._anaphylaxis_leak_ml * 0.93
    assert normal._anaph_vaso_sev < bb._anaph_vaso_sev < lab._anaph_vaso_sev

    # Incremental severity ramp preserves active epi_mast_damp rather than resetting it.
    damped_before = normal._anaph_vaso_sev
    normal.anaphylaxis_severity = 0.81
    assert normal._anaph_vaso_sev == pytest.approx(damped_before * (0.81 / 0.80), rel=1e-6)

    # Anaphylaxis beta-2 and beta-1 SV attenuation stay continuous at catechol_gain = 1.0.
    cfg_no_res = replace(normal.config, anaphylaxis_pressor_resistance=0.0)
    hi = HemodynamicModel(Patient(age=40, weight=70.0, height=170.0, sex="male"), config=cfg_no_res)
    lo = HemodynamicModel(Patient(age=40, weight=70.0, height=170.0, sex="male"), config=cfg_no_res)
    hi.anaphylaxis_severity = lo.anaphylaxis_severity = 0.8
    st_hi = hi.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_epi=1.5, ph=7.2000)
    st_lo = lo.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_epi=1.5, ph=7.1999)
    assert abs(st_hi.map - st_lo.map) < 0.2
    assert abs(st_hi.sv - st_lo.sv) < 0.2


@pytest.mark.clinical
@pytest.mark.invariant
def test_anaphylaxis_venous_capacitance_dual_phenotypes_and_epinephrine_benchmarks(
    engine_factory, advance_time,
):
    """Anaphylactic venous capacitance pooling reproduces both preload-depleted collapse
    (Nicolas 1984; Fisher 1986) and preload-supported high-CO vasodilation (Levy 1989;
    Moss 1981), while epinephrine recruits venous pooling, raises SVR, and bounds CO
    with relapse on bolus wear-off without fluid (canine Mink 2004; Bautista 2002)."""
    base = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1), start=True)
    base.anaphylaxis.onset_rate = 1.0 / 45.0
    mcfp0 = base.hemo._last_mcfp
    lap0 = base.hemo._last_lap_tm
    co0 = base.state.co

    # 1. Untreated anaphylaxis pools venous blood acutely, lowering MCFP and LAP at 60 s,
    #    and progressive plasma escape plus pooling drops CO below baseline by 180 s.
    untreated = copy.deepcopy(base)
    untreated.start_anaphylaxis()
    advance_time(untreated, 60.0, dt=1.0, monitors=False)
    assert untreated.hemo._last_mcfp < mcfp0 - 1.0
    assert untreated.hemo._last_lap_tm < lap0 - 1.8
    untreated_late = copy.deepcopy(untreated)
    advance_time(untreated_late, 120.0, dt=1.0, monitors=False)
    assert untreated_late.state.co < co0 - 0.5

    # 2. Preload-supported anaphylaxis unmasks high-CO vasodilation (Phenotype A), then
    #    collapses preload and CO once rapid fluid stops (Nicolas 1984 Phenotype A -> B).
    supported = copy.deepcopy(base)
    supported.fluid_infusion_rate_ml_min = 500.0
    supported.start_anaphylaxis()
    supported.give_fluid(1500.0)
    advance_time(supported, 120.0, dt=1.0, monitors=False)
    co_supported = supported.state.co
    lap_supported = supported.hemo._last_lap_tm
    assert co_supported > co0 * 1.35
    assert supported.state.svr * 80.0 < 650.0
    advance_time(supported, 360.0, dt=1.0, monitors=False)
    assert supported.hemo._last_lap_tm < lap_supported - 2.0
    assert supported.state.co < co_supported - 1.0

    # 3. 50 mcg epi + 1 L fluid + trigger stop recruits venous return, restores SVR,
    #    and keeps CO bounded (< 8.8 L/min) rather than doubling above 9.5 L/min.
    treated = copy.deepcopy(untreated)
    treated.fluid_infusion_rate_ml_min = 250.0
    treated.stop_anaphylaxis()
    treated.give_drug_bolus("epi", 50.0)
    treated.give_fluid(1000.0)
    treated.set_fgf(10.0, 0.0, 0.0)
    advance_time(treated, 60.0, dt=1.0, monitors=False)
    assert treated.state.map > 75.0
    assert treated.state.svr * 80.0 > 780.0
    assert treated.hemo._last_mcfp > untreated.hemo._last_mcfp + 2.0
    assert treated.state.co < 8.8

    # 4. Single 50 mcg epi bolus without fluid or trigger removal rescues transiently then relapses.
    bolus_only = copy.deepcopy(untreated)
    bolus_only.give_drug_bolus("epi", 50.0)
    advance_time(bolus_only, 60.0, dt=1.0, monitors=False)
    peak_map = bolus_only.state.map
    assert peak_map > untreated.state.map + 30.0
    advance_time(bolus_only, 240.0, dt=1.0, monitors=False)
    assert bolus_only.state.map < 35.0


@pytest.mark.clinical
@pytest.mark.invariant
def test_post_ischemic_stunning_and_smooth_congestion_recovery(engine_factory, advance_time):
    """Brief severe non-infarcting CAD ischemia produces reversible post-ischemic stunning
    that persists after rapid ST recovery (canine Heyndrickx 1975), surfaces on cardiac exam,
    transitions monotonically into permanent injury, invalidates cached hemodynamic state,
    and clears smoothly across partial and zero congestion caps."""
    from anasim.core import projection as projection_core
    from anasim.physiology.coronary import CoronaryModel

    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1),
        start=True,
        coronary_flow_reserve=1.3,
    )
    advance_time(eng, 10.0, dt=1.0, monitors=False)
    bv0 = eng.hemo.blood_volume_0
    eng.hemo.add_volume(-0.34 * bv0)
    advance_time(eng, 300.0, dt=1.0, monitors=False)
    cor = eng.hemo.coronary
    assert cor.ischemia > 0.45
    assert cor.ischemic_stunning > 0.09
    assert cor.injury == pytest.approx(0.0, abs=1e-4)

    # Restore volume: ST segment resolves within 2 min while myocardial stunning persists.
    eng.hemo.add_volume(0.34 * bv0, hematocrit=0.40, label="blood")
    advance_time(eng, 120.0, dt=1.0, monitors=False)
    assert cor.st_depression_mv < 0.01
    stun_2m = cor.ischemic_stunning
    assert stun_2m > 0.08
    assert "stunning" in eng.perform_exam("cardiac").summary.lower()

    # Direct step_coronary_from_state during pure stunning decay invalidates hemo._cached_state.
    sv_before = eng.hemo.state.sv
    projection_core.step_coronary_from_state(eng, 600.0, eng.hemo.state, 98.0)
    assert eng.hemo.state.sv > sv_before + 1.0

    advance_time(eng, 900.0, dt=2.0, monitors=False)
    assert 0.0 < cor.ischemic_stunning < stun_2m * 0.40

    # Cold cardioplegia suppresses stunning, and ischemia -> infarction stays monotonic in SV/MAP.
    c_cpg = CoronaryModel(1.5, 70.0, 85.0, 8.0)
    for _ in range(300):
        c_cpg.step(
            1.0, 0.0, 0.0, 0.0, 4.0, 13.5, 98.0,
            temp_c=28.0, aortic_cross_clamp=True, cardioplegia_arrest=True, cardioplegia_protection=1.0,
        )
    assert c_cpg.ischemic_stunning == 0.0

    for hf in ("none", "hfref"):
        hm = HemodynamicModel(Patient(heart_failure=hf, coronary_flow_reserve=1.3))
        prev_sv = float("inf")
        for _ in range(25):
            for _ in range(60):
                hm.coronary.step(1.0, 110.0, 85.0, 42.0, 18.0, 10.0, 98.0)
            snap = copy.deepcopy(hm)
            snap.coronary.ischemia = 0.0
            snap.invalidate_state_cache()
            sv_now = snap.state.sv
            assert sv_now <= prev_sv + 1e-6
            prev_sv = sv_now
        assert hm.coronary.injury > 0.3 and hm.coronary.ischemic_stunning == 0.0

    # Smooth cap relaxation above a positive congestion_cap (reverts to hard clamp if broken),
    # continuity across congestion_cap -> 0+, and dt-invariance during drainage.
    hm_pos = HemodynamicModel(Patient(heart_failure="hfref"))
    hm_pos._pulmonary_congestion_ml = 180.0
    hm_pos._last_lap_tm = 35.0
    hm_pos._last_venous_preload = 0.55
    hm_pos._last_rv_co = 3.6
    hm_pos._last_intrinsic_co = 3.5
    hm_pos._update_pulmonary_coupling(1.0, 95.0, 0.0, 1.0, 0.0, -2.0)
    # congestion_cap is positive (~87 mL) and below 180 mL: decays smoothly rather than hard-clamping.
    assert 165.0 < hm_pos._pulmonary_congestion_ml < 178.0

    hm_above = HemodynamicModel(Patient(heart_failure="hfref"))
    hm_zero = HemodynamicModel(Patient(heart_failure="hfref"))
    for hm_c, pre in ((hm_above, 0.45001), (hm_zero, 0.45000)):
        hm_c._pulmonary_congestion_ml = 180.0
        hm_c._last_lap_tm = 35.0
        hm_c._last_venous_preload = pre
        hm_c._last_rv_co = 1.0
        hm_c._last_intrinsic_co = 4.5
        hm_c._update_pulmonary_coupling(1.0, 95.0, 0.0, 1.0, 0.0, -2.0)
    assert abs(hm_above._pulmonary_congestion_ml - hm_zero._pulmonary_congestion_ml) < 1e-3

    hm_fine = HemodynamicModel(Patient(heart_failure="hfref"))
    hm_coarse = HemodynamicModel(Patient(heart_failure="hfref"))
    hm_fine._pulmonary_congestion_ml = hm_coarse._pulmonary_congestion_ml = 180.0
    for _ in range(120):
        hm_fine.step(0.25, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
    for _ in range(30):
        hm_coarse.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0)
    assert abs(hm_fine._pulmonary_congestion_ml - hm_coarse._pulmonary_congestion_ml) < 2.0


@pytest.mark.invariant
def test_pulmonary_vascular_obstructive_shock_and_evlw_invariants(engine_factory, advance_time):
    """Chronic PH inotropes/mPAP, massive PE mPAP>CVP, PVR cap order, SVR floor dead-zone,
    tamponade inflow cap, and EVLW systemic ISF isolation."""
    # 1. Chronic PH + milrinone + vasopressin raises CO; hypoxia+hypercapnia raises mPAP.
    ph = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=11),
        start=True, pulmonary_hypertension=True,
    )
    advance_time(ph, 20.0, dt=0.5, monitors=False)
    co0, mpap0 = ph.state.co, ph.hemo.estimated_mpap_mmhg
    ph_mil = copy.deepcopy(ph)
    ph_mil.give_drug_bolus("milri", 3500.0)
    ph_mil.set_drug_rate("milri", 0.5)
    ph_mil.set_drug_rate("vaso", 0.04)
    advance_time(ph_mil, 120.0, dt=1.0, monitors=False)
    assert ph_mil.state.co > co0 + 0.15

    ph_hyp = copy.deepcopy(ph)
    ph_hyp.set_fgf(0.4, 2.0, 0.0)
    ph_hyp.set_vent_settings(rr=6.0, vt=0.35, peep=5.0, ie="1:2", mode="VCV")
    advance_time(ph_hyp, 120.0, dt=1.0, monitors=False)
    assert ph_hyp.hemo.estimated_mpap_mmhg > mpap0 + 0.5

    # 2. Massive PE maintains mPAP > CVP.
    pe = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=12), start=True)
    pe.start_pulmonary_embolism(obstruction=0.75)
    advance_time(pe, 30.0, dt=0.5, monitors=False)
    assert pe.hemo.estimated_mpap_mmhg > pe.state.cvp + 3.0

    # 3. OLV + COPD + PEEP + phenylephrine + milrinone reduces PVR below non-PH cap.
    olv = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=13),
        start=True, copd_severity=1.0,
    )
    olv.set_lung_isolation("dlt_left", isolated_lung="right")
    olv.set_vent_settings(rr=12.0, vt=0.45, peep=12.0, ie="1:2", mode="VCV")
    olv.set_drug_rate("phenyl", 80.0)
    advance_time(olv, 120.0, dt=1.0, monitors=False)
    pvr_pre = olv.hemo._last_eff_pvr
    olv.give_drug_bolus("milri", 3500.0)
    olv.set_drug_rate("milri", 0.5)
    advance_time(olv, 90.0, dt=1.0, monitors=False)
    assert olv.hemo._last_eff_pvr < pvr_pre - 0.15

    # 4. Severe anesthetized anaphylaxis + ACEi/BB rescue phenylephrine raises SVR outside floor.
    anaph = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=14),
        start=True, chronic_acei_arb=True, chronic_beta_blocker=True,
    )
    anaph.anaphylaxis.active = True
    anaph.anaphylaxis.severity = 1.0
    advance_time(anaph, 30.0, dt=0.5, monitors=False)
    svr_floor = anaph.state.svr
    anaph.give_drug_bolus("phenyl", 200.0)
    advance_time(anaph, 20.0, dt=0.5, monitors=False)
    assert anaph.state.svr > svr_floor + 0.3

    # 5. Tamponade + high-dose epinephrine respects venous-return / inflow cap relative to control.
    tamp = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=15), start=True)
    tamp.start_tamponade(rate_ml_min=0.0, initial_volume_ml=205.0)
    advance_time(tamp, 20.0, dt=0.5, monitors=False)
    tamp_ctrl = copy.deepcopy(tamp)
    tamp.set_drug_rate("epi", 21.0)
    advance_time(tamp, 40.0, dt=0.5, monitors=False)
    advance_time(tamp_ctrl, 40.0, dt=0.5, monitors=False)
    assert tamp.state.co > tamp_ctrl.state.co
    assert tamp.state.co < 6.8

    # 6. Isolated pulmonary EVLW is excluded from systemic interstitial fluid refill.
    hm_evlw = HemodynamicModel(Patient())
    hm_ctrl = HemodynamicModel(Patient())
    hm_evlw.lung_water_ml = 800.0
    hm_evlw.fluids.ecf_l += 0.8
    assert hm_evlw.systemic_interstitial_l == pytest.approx(hm_ctrl.systemic_interstitial_l, abs=1e-6)


@pytest.mark.invariant
def test_hemo_substepping_antagonist_parity_and_large_dt_cap():
    """HemodynamicModel.step matches across dt=0.5, 0.51, and 1.0 s with active ce_atropine
    antagonist substepping, and caps substep count cleanly for dt > 1800 s."""
    traces = {}
    for dt in (0.5, 0.51, 1.0):
        hm = HemodynamicModel(Patient())
        hm.initialize_steady_state(0.0, 0.0, 0.0)
        elapsed = 0.0
        while elapsed < 30.0 - 1e-9:
            step_dt = min(dt, 30.0 - elapsed)
            st = hm.step(
                step_dt, 4.0, 2.0, 0.0, -1.4, 40.0, 95.0,
                mac_sevo=1.2, ce_atropine=10.0,
            )
            elapsed += step_dt
        traces[dt] = (st.map, st.hr, st.co, hm._vagal_block)
    for dt in (0.51, 1.0):
        assert traces[dt][0] == pytest.approx(traces[0.5][0], abs=0.05)
        assert traces[dt][1] == pytest.approx(traces[0.5][1], abs=0.05)
        assert traces[dt][2] == pytest.approx(traces[0.5][2], abs=0.005)
        assert traces[dt][3] == pytest.approx(traces[0.5][3], abs=1e-4)

    # dt > 1800 s hits the 3600-substep cap without hanging and matches 2 x 1800 s closely.
    hm_big = HemodynamicModel(Patient())
    hm_ref = HemodynamicModel(Patient())
    hm_big.initialize_steady_state(0.0, 0.0, 0.0)
    hm_ref.initialize_steady_state(0.0, 0.0, 0.0)
    st_big = hm_big.step(3600.0, 3.0, 1.0, 0.0, -1.4, 40.0, 95.0)
    hm_ref.step(1800.0, 3.0, 1.0, 0.0, -1.4, 40.0, 95.0)
    st_ref = hm_ref.step(1800.0, 3.0, 1.0, 0.0, -1.4, 40.0, 95.0)
    assert math.isfinite(st_big.map) and math.isfinite(st_big.co)
    assert st_big.map == pytest.approx(st_ref.map, abs=0.5)
    assert st_big.co == pytest.approx(st_ref.co, abs=0.05)


@pytest.mark.invariant
def test_initialize_steady_state_step_continuity_across_extreme_regimes():
    """initialize_steady_state transitions smoothly into step(0.5) across severe acidosis + propofol,
    HFrEF + high-dose NE, severe anemia + vasodilatory refill, and floor-clamped vasodilation + NE."""
    # (a) Severe acidosis + propofol
    hm_a = HemodynamicModel(Patient())
    sa0 = hm_a.initialize_steady_state(3.5, 2.0, 0.0, pit=-1.4, ph=6.95)
    sv_tone_a0 = hm_a.sv_tone
    sa1 = hm_a.step(0.5, 3.5, 2.0, 0.0, -1.4, 40.0, 95.0, ph=6.95)
    assert hm_a.sv_tone == pytest.approx(sv_tone_a0, abs=0.05)
    assert sa1.svr == pytest.approx(sa0.svr, abs=0.02)
    assert sa1.hr == pytest.approx(sa0.hr, abs=0.05)
    assert sa1.map == pytest.approx(sa0.map, abs=0.6)

    # (b) HFrEF + high-dose NE (150 ng/mL)
    hm_b = HemodynamicModel(Patient(heart_failure="hfref"))
    sb0 = hm_b.initialize_steady_state(3.5, 2.0, 150.0, pit=-1.4)
    sv_tone_b0 = hm_b.sv_tone
    sb1 = hm_b.step(0.5, 3.5, 2.0, 150.0, -1.4, 40.0, 95.0)
    assert hm_b.sv_tone == pytest.approx(sv_tone_b0, abs=0.05)
    assert sb1.svr == pytest.approx(sb0.svr, abs=0.02)
    assert sb1.hr == pytest.approx(sb0.hr, abs=0.05)
    assert sb1.map == pytest.approx(sb0.map, abs=1.2)

    # (c) Severe anemia (Hb 7.0) + vasodilatory refill
    hm_c = HemodynamicModel(Patient(baseline_hb=7.0, baseline_hct=0.21))
    sc0 = hm_c.initialize_steady_state(3.5, 2.0, 0.0, pit=-1.4)
    assert hm_c._vasodil_refill_ml > 100.0
    sc1 = hm_c.step(0.5, 3.5, 2.0, 0.0, -1.4, 40.0, 95.0)
    assert sc1.map == pytest.approx(sc0.map, abs=0.05)
    assert sc1.co == pytest.approx(sc0.co, abs=0.01)
    assert sc1.hr == pytest.approx(sc0.hr, abs=0.05)
    assert sc1.svr == pytest.approx(sc0.svr, abs=0.02)

    # (d) Floor-clamped vasodilation + active NE (vasc_pre_rescue_z path)
    hm_d = HemodynamicModel(
        Patient(age=75, weight=70, height=170, sex="male", chronic_acei_arb=True, baseline_hb=7.0, baseline_hct=0.21),
    )
    sd0 = hm_d.initialize_steady_state(10.0, 5.0, 40.0, pit=-1.4, paco2=95.0, mac_sevo=3.0, ph=6.85)
    endog_d = (
        hm_d.tpr_tone
        * hm_d._drug_tpr
        * hm_d._co2_tpr_factor
        * hm_d._hct_viscosity_tpr
        * hm_d._acidosis_vasodilation
        * hm_d._alkalosis_vasodilation
    )
    assert endog_d < hm_d._tpr_floor
    assert hm_d.delta_tpr_vasopressors > 0.0
    sd1 = hm_d.step(0.5, 10.0, 5.0, 40.0, -1.4, 95.0, 95.0, mac_sevo=3.0, ph=6.85)
    assert sd1.svr == pytest.approx(sd0.svr, abs=1e-4)
    assert sd1.map == pytest.approx(sd0.map, abs=0.1)
    assert sd1.hr == pytest.approx(sd0.hr, abs=0.05)
    assert sd1.co == pytest.approx(sd0.co, abs=0.01)


@pytest.mark.clinical
@pytest.mark.invariant
def test_v2701_prop_sevo_overlap_subadditivity_and_elderly_prop_cv_kinetics():
    """Default prop_sevo_overlap_p = 1.65 yields sub-additive propofol-sevoflurane vasodilation,
    and prop_cv_half_time_by_age slows elderly cardiovascular propofol equilibration."""
    from anasim.physiology.hemo_drugs import compute_anesthetic_factors

    cfg = HemodynamicConfig()
    assert cfg.prop_sevo_overlap_p == pytest.approx(1.65)
    tpr_prop, sv_prop, _ = compute_anesthetic_factors(cfg, 3.0, 0.0, 0.0, 0.0, 1.0, cfg.emax_prop_sv_typ)
    tpr_sevo, sv_sevo, _ = compute_anesthetic_factors(cfg, 0.0, 0.0, 1.0, 0.0, 1.0, cfg.emax_prop_sv_typ)
    tpr_both, sv_both, _ = compute_anesthetic_factors(cfg, 3.0, 0.0, 1.0, 0.0, 1.0, cfg.emax_prop_sv_typ)
    cfg_linear = replace(cfg, prop_sevo_overlap_p=1.0)
    tpr_lin, sv_lin, _ = compute_anesthetic_factors(cfg_linear, 3.0, 0.0, 1.0, 0.0, 1.0, cfg.emax_prop_sv_typ)
    # Deeper than either agent alone, yet strictly less deep than linear (p=1.0) stacking.
    assert tpr_lin < tpr_both < min(tpr_prop, tpr_sevo)
    assert sv_lin < sv_both < min(sv_prop, sv_sevo)

    # Elderly (78 yr) cardiovascular propofol half-time (~23.7 min) equilibrates slower than young (30 yr, ~13.2 min).
    hm_young = HemodynamicModel(Patient(age=30, weight=70, height=170, sex="male"))
    hm_elderly = HemodynamicModel(Patient(age=78, weight=70, height=170, sex="male"))
    assert hm_elderly._ke0_prop_cv < 0.65 * hm_young._ke0_prop_cv
    hm_young.initialize_steady_state(0.0, 0.0, 0.0)
    hm_elderly.initialize_steady_state(0.0, 0.0, 0.0)
    for _ in range(5):
        hm_young.step(60.0, 3.0, 0.0, 0.0, -1.4, 40.0, 95.0)
        hm_elderly.step(60.0, 3.0, 0.0, 0.0, -1.4, 40.0, 95.0)
    assert 0.0 < hm_elderly.ce_prop_cv < hm_young.ce_prop_cv - 0.20
