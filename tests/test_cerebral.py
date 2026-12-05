from itertools import pairwise

import pytest

from anasim.core.clinical_actions import check_intubation
from anasim.core.enums import RhythmType
from anasim.core.projection import (
    extubation_tolerance,
    stimulus_tolerance,
    sync_monitor_baselines,
)
from anasim.core.state import SimulationConfig
from anasim.physiology.cerebral import CerebralModel


def _run(engine, seconds):
    for _ in range(round(seconds * 10)):
        engine.step(0.1)


@pytest.mark.parametrize(("map_mmhg", "saturation"), [(0, 98), (90, 10)])
def test_severe_supply_failure_suppresses_responsiveness_bis_and_breathing_until_it_returns(
        awake_engine, monkeypatch, map_mmhg, saturation):
    brain = awake_engine.cerebral
    # Moderate hypotension and desaturation leave cerebral function intact.
    brain.step(600, 60, 13.5, 90, 40, 7.4)
    assert brain.dysfunction == 0
    step = CerebralModel.step
    monkeypatch.setattr(
        brain, "step", lambda dt, *_, **__: step(brain, dt, map_mmhg, brain.baseline_hb, saturation, 40, 7.4)
    )
    # Function starts to fail after a few seconds; BIS shows it after the monitor's processing delay.
    _run(awake_engine, 4)
    assert brain.dysfunction < 0.1
    _run(awake_engine, 8)
    assert brain.dysfunction > 0.85 and awake_engine.state.bis > 80
    _run(awake_engine, 28)
    assert awake_engine.state.bis < 5 and awake_engine.state.loc > 0.95
    assert awake_engine.resp.state.effort_rr < 5
    assert check_intubation(awake_engine) is None
    monkeypatch.undo()
    for _ in range(180):
        awake_engine.step(1.0)
    assert awake_engine.state.loc < 0.01 and awake_engine.state.bis > 80
    feedback = check_intubation(awake_engine)
    assert feedback is not None and feedback.blocked


def test_postanoxic_recovery_beyond_five_minutes_separates_cortex_brainstem_and_cpr_delay(awake_engine):
    """Postanoxic cortical impairment stays graded beyond 5 min rather than locking
    permanent coma (O'Keefe 2025; Astrup 1981; Hofmeijer 2015; Jørgensen and
    Malchow-Møller 1981): >5 min zero-flow produces acute post-ROSC cortical
    suppression while brainstem drive returns earlier, gradual cortical recovery
    remains possible with restored perfusion, earlier effective CPR reduces
    impairment, and prolonged (~11 min) anoxia suppresses both."""
    brain = awake_engine.cerebral
    # 330 s zero-flow at 1 s steps exceeds 300 equivalent anoxic seconds.
    for _ in range(330):
        brain.step(1.0, 0, 13.5, 98, 40, 7.4)
    assert brain.anoxic_s > 300.0
    assert 0.0 < brain.cortical_injury < 0.85

    # Immediately after reperfusion (2 min), cortex stays acutely suppressed while
    # brainstem respiratory drive recovers ahead of cortical function.
    for _ in range(120):
        brain.step(1.0, 90, 13.5, 98, 40, 7.4)
    early_cortical = brain.cortical_function
    early_drive = brain.respiratory_drive
    _run(awake_engine, 30)
    assert awake_engine.state.bis < 35 and awake_engine.state.loc > 0.75
    assert awake_engine.resp.state.effort_rr > 5
    assert early_drive > early_cortical + 0.35

    # Continued perfusion allows further cortical recovery after >5 min arrest.
    for _ in range(3600):
        brain.step(1.0, 90, 13.5, 98, 40, 7.4)
    assert brain.cortical_function > early_cortical + 0.30
    assert brain.unresponsiveness < 0.60
    _run(awake_engine, 30)
    assert awake_engine.state.bis > 50 and awake_engine.state.loc < 0.50

    # Earlier effective CPR reduces anoxic exposure and cortical/brainstem impairment.
    early_cpr, late_cpr = CerebralModel(13.5), CerebralModel(13.5)
    for _ in range(180):
        early_cpr.step(1.0, 0, 13.5, 98, 40, 7.4)
    for _ in range(240):
        early_cpr.step(1.0, 45, 13.5, 98, 40, 7.4, flow_ceiling=0.35)
    for _ in range(420):
        late_cpr.step(1.0, 0, 13.5, 98, 40, 7.4)
    assert early_cpr.anoxic_s < late_cpr.anoxic_s
    assert early_cpr.cortical_injury < late_cpr.cortical_injury - 0.30
    assert early_cpr.brainstem_injury < late_cpr.brainstem_injury

    # Prolonged (~11 min total) anoxia abolishes both cortical and brainstem function.
    for _ in range(360):
        brain.step(1.0, 0, 13.5, 98, 40, 7.4)
    for _ in range(600):
        brain.step(1.0, 90, 13.5, 98, 40, 7.4)
    assert brain.cortical_function == 0.0 and brain.respiratory_drive == 0.0


@pytest.mark.parametrize(("pa_co2", "ph", "low", "high"), [
    (40, 7.4, 0, 0.01), (40, 7.0, 0, 0.01),
    (60, 7.3, 0, 0.01), (80, 7.25, 0.1, 0.2),
    (100, 7.2, 0.45, 0.55), (100, 7.1, 0.99, 1.0),
    (100, 7.38, 0, 0.01), (140, 7.38, 0.99, 1.0),
])
def test_co2_response_depends_on_acidemia_and_retention_without_anoxic_injury(pa_co2, ph, low, high):
    brain = CerebralModel(13.5)
    brain.step(300, 90, 13.5, 98, pa_co2, ph)
    assert low <= brain.unresponsiveness <= high
    assert brain.cortical_function == 1 and brain.anoxic_s == 0


def test_co2_narcosis_is_delayed_and_reversible():
    brain = CerebralModel(13.5)
    brain.step(1.0, 90, 13.5, 98, 110, 7.1)
    assert 0 < brain.co2_narcosis < 0.1
    brain.step(179.0, 90, 13.5, 98, 110, 7.1)
    assert brain.unresponsiveness > 0.99 and brain.anoxic_s == 0
    brain.step(180.0, 90, 13.5, 98, 40, 7.4)
    assert brain.co2_narcosis < 0.01 and brain.unresponsiveness < 0.01


def test_oxygenated_hypoventilation_impairs_response_and_ventilation_reverses_it(awake_engine):
    engine = awake_engine
    engine.set_airway_mode("ETT")
    engine.set_fgf(10, 0)
    engine.give_drug_bolus("roc", 70)
    engine.set_drug_rate("roc", 8)
    engine.set_vent_settings(mode="VCV", rr=6, vt=0.2, peep=5, ie="1:2")
    engine.set_vent_power(True)
    for _ in range(600):
        engine.step(2.0)
    state = engine.state
    assert state.pa_co2 > 90 and state.ph < 7.15
    assert state.sao2 > 98 and state.map > 65 and state.twitch < 1
    assert state.loc > 0.6 and state.bis > 80
    assert engine.cerebral.anoxic_s == 0
    engine.set_vent_settings(mode="VCV", rr=15, vt=0.5, peep=5, ie="1:2")
    for _ in range(600):
        engine.step(2.0)
    assert state.pa_co2 < 50 and state.loc < 0.01


def test_elderly_arrest_bis_delay_and_anemic_hypotension_dysfunction(engine_factory):
    """Elderly BIS smoothing still reflects arrest ischemia promptly; severe anemia
    compounds cerebral oxygen delivery failure during moderate hypotension.
    """
    elderly = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True, age=85)
    elderly.set_rhythm("VFIB")
    for _ in range(70):
        elderly.step(0.5)
    assert elderly.state.bis < 10.0

    anemic, normal_hb = CerebralModel(6.0), CerebralModel(14.0)
    anemic.step(120.0, 34.0, 6.0, 95.0, 40.0, 7.4)
    normal_hb.step(120.0, 34.0, 14.0, 95.0, 40.0, 7.4)
    assert anemic.dysfunction > normal_hb.dysfunction + 0.15


@pytest.mark.clinical
def test_cerebrovascular_co2_reactivity_hypoxia_protection_and_csf_adaptation():
    """Brian 1998, Battisti-Charbonney 2011, and Willie 2015: hypercapnia augments
    hypoxic cerebral vasodilation up to ~2x baseline CBF to preserve O2 delivery
    (Willie 2015), while normotensive hypocapnia lowers CBF reserve without causing
    normoxic neuronal failure, yields to pressure-limited flow during severe hypotension,
    and adapts over hours (Brian 1998).
    """
    normoxic_hypocapnic = CerebralModel(13.5)
    normoxic_hypocapnic.step(120.0, 90.0, 13.5, 98.0, 18.0, 7.58)
    assert 0.60 < normoxic_hypocapnic.tissue_oxygen < 0.70
    assert normoxic_hypocapnic.dysfunction == 0.0 and normoxic_hypocapnic.anoxic_s == 0.0

    # Willie 2015 end-clamp blood gases (SaO2 ~48%, PaCO2 ~54 mmHg from pre-clamp ~37 mmHg)
    # preserve global cerebral O2 delivery, whereas hypocapnia at the same SaO2 causes dysfunction.
    hypercapnic_hypox = CerebralModel(14.5, baseline_paco2=37.0)
    hypocapnic_hypox = CerebralModel(14.5, baseline_paco2=40.0)
    hypercapnic_hypox.step(120.0, 111.0, 14.5, 48.3, 54.3, 7.35)
    hypocapnic_hypox.step(120.0, 90.0, 14.5, 48.3, 22.0, 7.54)
    assert hypercapnic_hypox.tissue_oxygen > 0.85 and hypercapnic_hypox.dysfunction == 0.0
    assert hypocapnic_hypox.dysfunction > 0.35

    # Severe hypotension makes flow pressure-limited despite hypocapnia (Brian 1998 Table 1).
    low_map_hypocap, low_map_normocap = CerebralModel(13.5), CerebralModel(13.5)
    low_map_hypocap.step(120.0, 34.0, 13.5, 98.0, 20.0, 7.55)
    low_map_normocap.step(120.0, 34.0, 13.5, 98.0, 40.0, 7.40)
    assert low_map_hypocap.dysfunction == pytest.approx(low_map_normocap.dysfunction, abs=1e-4)

    # Sustained hypocapnia adapts CSF bicarbonate over hours, and chronic retainers start adapted.
    adapted = CerebralModel(13.5)
    for _ in range(720):
        adapted.step(60.0, 90.0, 13.5, 98.0, 22.0, 7.48)
    assert adapted.tissue_oxygen > 0.90
    chronic_retainer = CerebralModel(14.0, baseline_paco2=55.0)
    chronic_retainer.step(120.0, 90.0, 14.0, 96.0, 55.0, 7.36)
    assert chronic_retainer.tissue_oxygen == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize(("hb", "saturation"), [(14.5, 98.0), (14.5, 48.3), (8.0, 98.0)])
@pytest.mark.parametrize("dt", [1.0, 10.0])
def test_pressure_recovery_during_hypocapnia_preserves_cerebral_function(hb, saturation, dt):
    outcomes = []
    for map_mmhg in (20.0, 30.0, 34.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 75.0, 90.0):
        brain = CerebralModel(14.5)
        for _ in range(round(120.0 / dt)):
            brain.step(dt, map_mmhg, hb, saturation, 22.0, 7.54)
        outcomes.append((brain.tissue_oxygen, brain.unresponsiveness))

    for lower, higher in pairwise(outcomes):
        assert higher[0] >= lower[0] - 1e-12
        assert higher[1] <= lower[1] + 1e-12


@pytest.mark.clinical
def test_extreme_hypercapnia_depresses_medullary_drive_and_prolonged_coma_lags_recovery(
    engine_factory, advance_time, monkeypatch
):
    """Westlake 1955 and Sieker and Hickam 1956: medullary respiratory depression sets in
    at deeper hypercapnic coma than drowsiness, and coma >1 h lags blood-gas normalization.
    """
    moderate, metabolic, compensated, alkali_extreme = (CerebralModel(13.5) for _ in range(4))
    moderate.step(300.0, 90.0, 13.5, 98.0, 80.0, 7.22)
    metabolic.step(300.0, 90.0, 13.5, 98.0, 35.0, 7.00)
    compensated.step(300.0, 90.0, 13.5, 98.0, 100.0, 7.34)
    alkali_extreme.step(300.0, 90.0, 13.5, 98.0, 145.0, 7.26)
    assert moderate.respiratory_drive == pytest.approx(1.0, abs=1e-3)
    assert metabolic.respiratory_drive == pytest.approx(1.0, abs=1e-3)
    assert compensated.respiratory_drive == pytest.approx(1.0, abs=1e-3)
    assert alkali_extreme.respiratory_drive < 0.10

    # Brief (<1 h) vs prolonged (2 h) hypercapnic coma recovery lag, checked across step sizes.
    brief = CerebralModel(13.5)
    brief.step(900.0, 90.0, 13.5, 98.0, 135.0, 7.05)
    brief.step(180.0, 90.0, 13.5, 98.0, 42.0, 7.39)
    assert brief.unresponsiveness < 0.01

    fine, coarse = CerebralModel(13.5), CerebralModel(13.5)
    for _ in range(7200):
        fine.step(1.0, 90.0, 13.5, 98.0, 135.0, 7.05)
    for _ in range(720):
        coarse.step(10.0, 90.0, 13.5, 98.0, 135.0, 7.05)
    for _ in range(300):
        fine.step(1.0, 90.0, 13.5, 98.0, 45.0, 7.38)
    assert fine.respiratory_drive < 0.5
    for _ in range(300):
        fine.step(1.0, 90.0, 13.5, 98.0, 45.0, 7.38)
    for _ in range(60):
        coarse.step(10.0, 90.0, 13.5, 98.0, 45.0, 7.38)
    assert fine.unresponsiveness == pytest.approx(coarse.unresponsiveness, abs=0.02)
    assert fine.unresponsiveness > 0.50 and fine.anoxic_s == 0.0
    for _ in range(180):
        fine.step(60.0, 90.0, 13.5, 98.0, 42.0, 7.40)
    assert fine.unresponsiveness < 0.01 and fine.respiratory_drive > 0.99

    # Engine check: with patent intubated airway on O2, extreme hypercapnic coma
    # depresses medullary effort and causes CO2 retention while BIS stays normal.
    engine = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    engine.set_airway_mode("ETT")
    engine.set_fgf(6.0, 0.0)
    step = CerebralModel.step
    monkeypatch.setattr(
        engine.cerebral, "step", lambda dt, *_, **__: step(engine.cerebral, dt, 90.0, 13.5, 99.0, 90.0, 7.22)
    )
    advance_time(engine, 180.0, dt=1.0, monitors=False)
    stim_mv, stim_paco2 = engine.resp.state.mv, engine.state.pa_co2
    monkeypatch.setattr(
        engine.cerebral, "step", lambda dt, *_, **__: step(engine.cerebral, dt, 90.0, 13.5, 99.0, 140.0, 7.04)
    )
    advance_time(engine, 240.0, dt=1.0, monitors=False)
    assert engine.state.loc > 0.95 and engine.state.bis > 80.0
    assert engine.resp.state.mv < 0.3 * stim_mv
    assert engine.state.pa_co2 > stim_paco2 + 12.0


def test_cpr_cerebral_perfusion_does_not_wake_vfib_patient_and_limits_anoxia(
    engine_factory, advance_time
):
    """CPR slows anoxic injury without inflating CPP by venous pressure or waking a VFIB patient."""
    engine = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    engine.set_airway_mode("ETT")
    engine.set_vent_settings(mode="VCV", rr=10, vt=0.5, peep=0.0, ie="1:2", fio2=1.0)
    engine.set_vent_power(True)
    engine.set_rhythm("VFIB")
    advance_time(engine, 15.0, dt=1.0)
    engine.set_chest_compressions(True)
    engine.give_drug_bolus("epi", 1000.0)
    advance_time(engine, 120.0, dt=1.0)
    assert engine.cerebral.tissue_oxygen <= 0.36
    assert engine.state.bis < 20.0
    assert engine.cerebral.respiratory_drive < 0.05
    assert engine.cerebral.anoxic_s < 40.0


@pytest.mark.clinical
def test_cerebral_cmro2_neuroprotection_and_chronic_htn_autoregulation(engine_factory, advance_time):
    """Hypothermia reduces anoxic exposure via CMRO2 Q10 while keeping hypothermic CPR
    apneic and isoelectric (canine CPR flow fraction from Michael 1984); chronic hypertension
    shifts autoregulation right."""
    normo = CerebralModel(13.5)
    hypo = CerebralModel(13.5)
    normo.step(300.0, 0.0, 13.5, 98.0, 40.0, 7.4, temp_c=37.0)
    hypo.step(300.0, 0.0, 13.5, 98.0, 40.0, 7.4, temp_c=26.0)
    assert hypo.anoxic_s < 0.65 * normo.anoxic_s
    assert hypo.cortical_injury < normo.cortical_injury

    cpr_norm = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True, baseline_temp=37.0)
    cpr_cold = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True, baseline_temp=28.0)
    for eng in (cpr_norm, cpr_cold):
        eng.set_rhythm(RhythmType.VFIB)
        eng.set_chest_compressions(True)
        advance_time(eng, 180.0, dt=2.0)
    assert cpr_cold.cerebral.anoxic_s < 0.7 * cpr_norm.cerebral.anoxic_s
    assert cpr_cold.cerebral.cortical_function < 0.05
    assert cpr_cold.cerebral.respiratory_drive < 1e-6

    normotensive = CerebralModel(13.5, baseline_map=90.0)
    hypertensive = CerebralModel(13.5, baseline_map=140.0)
    normotensive.step(120.0, 62.0, 13.5, 98.0, 40.0, 7.4)
    hypertensive.step(120.0, 62.0, 13.5, 98.0, 40.0, 7.4)
    assert normotensive.dysfunction == 0.0
    assert hypertensive.dysfunction > 0.10
    assert engine_factory(baseline_map=140.0).cerebral.baseline_map == 140.0


def test_normoxic_normotensive_hyperthermia_preserves_cortical_function_while_hypoxia_worsens():
    """Neurovascular flow-metabolism coupling preserves cerebral oxygenation during normoxic,
    normotensive hyperthermia/MH, while hypoxic or hypotensive fever still accelerates injury."""
    warm_normoxic = CerebralModel(13.5)
    warm_normoxic.step(300.0, 85.0, 13.5, 99.0, 40.0, 7.4, temp_c=40.5)
    assert warm_normoxic.cortical_function > 0.99
    assert warm_normoxic.unresponsiveness < 0.01

    normo_hypoxic = CerebralModel(13.5)
    warm_hypoxic = CerebralModel(13.5)
    normo_hypoxic.step(180.0, 22.0, 13.5, 50.0, 40.0, 7.35, temp_c=37.0)
    warm_hypoxic.step(180.0, 22.0, 13.5, 50.0, 40.0, 7.35, temp_c=40.5)
    assert warm_hypoxic.anoxic_s > normo_hypoxic.anoxic_s
    assert warm_hypoxic.tissue_oxygen < normo_hypoxic.tissue_oxygen


def test_non_drug_coma_raises_stimulus_and_extubation_tolerance(engine_factory):
    """Severe cerebral dysfunction suppresses laryngoscopy and extubation airway reflexes."""
    coma = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1))
    coma.cerebral.dysfunction = 0.95
    assert stimulus_tolerance(coma) >= 0.94
    assert extubation_tolerance(coma) >= 0.94


def test_sync_monitor_baselines_seeds_bis_from_cerebral_dysfunction(engine_factory):
    """sync_monitor_baselines initializes BIS cortical function from cerebral dysfunction."""
    eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), age=25)
    eng.cerebral.dysfunction = 0.8
    sync_monitor_baselines(eng)
    assert eng.cerebral.cortical_function < 0.3
    assert eng.bis.cortical_function == pytest.approx(eng.cerebral.cortical_function, rel=1e-9)


def test_late_brief_hypotension_does_not_inherit_resolved_arrest_stunning():
    """Decaying ischemic_stunning_s prevents a late brief hypotensive dip from triggering prolonged coma."""
    recovered = CerebralModel(baseline_hb=13.5, baseline_paco2=40.0)
    naive = CerebralModel(baseline_hb=13.5, baseline_paco2=40.0)
    # Prior 5-min arrest followed by 60 min of normotensive recovery.
    for _ in range(300):
        recovered.step(1.0, 10.0, 13.5, 98.0, 40.0, 7.4)
    for _ in range(1800):
        recovered.step(2.0, 85.0, 13.5, 98.0, 40.0, 7.4)
    assert recovered.dysfunction < 0.05
    assert recovered.ischemic_stunning_s < 50.0
    # Brief 20 s hypotensive dip followed by 5 min recovery.
    for model in (recovered, naive):
        for _ in range(20):
            model.step(1.0, 15.0, 13.5, 98.0, 40.0, 7.4)
        for _ in range(300):
            model.step(1.0, 85.0, 13.5, 98.0, 40.0, 7.4)
    assert recovered.dysfunction < 0.02
    assert recovered.dysfunction == pytest.approx(naive.dysfunction, abs=0.02)
