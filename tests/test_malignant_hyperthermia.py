"""Clinical courses for MH recognition, trigger withdrawal, and specific rescue."""

import copy

import pytest

from anasim.core.clinical_actions import check_airway_removal
from anasim.core.engine import SimulationEngine
from anasim.core.projection import (
    skeletal_muscle_compartment_sevo_mac,
    skeletal_muscle_sevo_mac,
)
from anasim.core.state import SimulationConfig
from anasim.physiology.malignant_hyperthermia import MalignantHyperthermia

_MH_WARMUP_CACHE: dict[tuple[float, float, int | None], SimulationEngine] = {}


def _warmed_mh_engine(
    engine_factory, advance_time, *, weight: float = 70.0, warmup_s: float = 180.0, rng_seed: int | None = 1
):
    key = (weight, warmup_s, rng_seed)
    template = _MH_WARMUP_CACHE.get(key)
    if template is None:
        template = engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=rng_seed),
            weight=weight,
            start=True,
        )
        template.start_malignant_hyperthermia()
        advance_time(template, warmup_s, dt=2.0, monitors=False)
        _MH_WARMUP_CACHE[key] = template
    return copy.deepcopy(template)


@pytest.mark.invariant
def test_untreated_mh_raises_co2_before_fever_and_persists_under_paralysis(engine_factory, advance_time):
    engines = []
    for dt in (0.2, 1.0):
        engine = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="balanced"), start=True)
        engine.give_drug_bolus("roc", 100)
        engine.set_drug_rate("roc", 10.0)
        advance_time(engine, 20.0, dt=dt, monitors=False)
        baseline_ppeak, baseline_k = engine.state.paw_peak, engine.state.potassium
        engine.start_malignant_hyperthermia()
        advance_time(engine, 180.0, dt=dt, monitors=False)
        assert engine.state.pa_co2 > 50 and engine.state.temp_c < 38
        assert engine.state.hr > 95 and engine.state.muscle_rigidity
        assert engine.state.twitch < 5
        engines.append((engine, baseline_ppeak, baseline_k))
    assert engines[0][0].state.pa_co2 == pytest.approx(engines[1][0].state.pa_co2, abs=1.5)
    assert engines[0][0].state.temp_c == pytest.approx(engines[1][0].state.temp_c, abs=0.1)
    engine, baseline_ppeak, baseline_k = engines[1]
    advance_time(engine, 600.0, dt=2.0, monitors=False)
    assert engine.state.temp_c > 38.0 and engine.state.hr > 120
    assert engine.state.paw_peak > baseline_ppeak + 4.0
    assert engine.state.potassium > baseline_k + 0.8
    assert engine.state.ph < 7.25 and engine.state.lactate > 2


@pytest.mark.parametrize("trigger", ["none", "n2o", "succinylcholine", "sevoflurane"])
def test_mh_starts_only_with_a_triggering_agent(engine_factory, advance_time, trigger):
    engine = engine_factory(config=SimulationConfig(mode="steady_state"), start=True)
    if trigger == "succinylcholine":
        engine.give_drug_bolus(trigger, 100)
    elif trigger == "sevoflurane":
        engine.set_vaporizer(3)
    elif trigger == "n2o":
        engine.set_fgf(3, 0, 3)
    advance_time(engine, 60.0, dt=2.0, monitors=False)
    if trigger in {"none", "n2o"}:
        with pytest.raises(ValueError, match="requires sevoflurane"):
            engine.start_malignant_hyperthermia()
        return
    engine.start_malignant_hyperthermia()
    advance_time(engine, 120.0, dt=2.0, monitors=False)
    assert engine.state.muscle_rigidity


@pytest.mark.parametrize(("weight", "treatment"), [
    (55, "trigger_removal"),
    (55, "cooling"),
    (55, "dantrolene"),
    (100, "dantrolene"),
])
def test_cooling_and_hyperventilation_do_not_replace_dantrolene(engine_factory, advance_time, weight, treatment):
    engine = _warmed_mh_engine(engine_factory, advance_time, weight=weight, warmup_s=180.0)
    peak_co2, peak_hr = engine.state.pa_co2, engine.state.hr
    engine.set_vaporizer(0)
    engine.set_fgf(10, 0)
    engine.set_drug_rate("propofol", 100)
    engine.set_vent_settings(rr=28, vt=0.5, peep=5, ie="1:2", mode="VCV")
    if treatment == "cooling":
        engine.set_surface_cooling(True)
    if treatment == "dantrolene":
        engine.give_drug_bolus("dantrolene", 2.5 * weight)
    advance_time(engine, 600.0, dt=2.0, monitors=False)
    if treatment == "dantrolene":
        assert engine.malignant_hyperthermia.severity < 0.05
        assert engine.state.pa_co2 < peak_co2 and engine.state.hr < peak_hr
        assert not engine.state.muscle_rigidity
    else:
        assert engine.malignant_hyperthermia.severity > 0.9
        assert engine.state.lactate > 1 and engine.state.ph < 7.3


def test_repeat_dantrolene_controls_an_undertreated_crisis(engine_factory, advance_time):
    engine = _warmed_mh_engine(engine_factory, advance_time, weight=70.0, warmup_s=180.0)
    engine.set_vaporizer(0)
    engine.set_fgf(10, 0)
    engine.give_drug_bolus("dantrolene", 0.25 * engine.patient.weight)
    advance_time(engine, 180.0, dt=2.0, monitors=False)
    undertreated = engine.malignant_hyperthermia.severity
    assert undertreated > 0.4
    engine.give_drug_bolus("dantrolene", 2.5 * engine.patient.weight)
    advance_time(engine, 300.0, dt=2.0, monitors=False)
    assert engine.malignant_hyperthermia.severity < 0.1 * undertreated


@pytest.mark.clinical
def test_dantrolene_depresses_twitch_without_fade_or_hypoventilation(engine_factory, advance_time):
    """Flewellen 1983: in awake volunteers, twitch depression reached a 75%
    plateau at about 2.4 mg/kg, and ventilation was unchanged."""
    engine = engine_factory(start=True)
    advance_time(engine, 60.0, dt=2.0, monitors=False)
    paco2 = engine.state.pa_co2
    engine.give_drug_bolus("dantrolene", 2.4 * engine.patient.weight)
    advance_time(engine, 600.0, dt=2.0, monitors=False)
    assert 20 < engine.state.twitch < 35
    assert engine.state.tof == pytest.approx(100)
    assert engine.state.pa_co2 == pytest.approx(paco2, abs=1)
    assert check_airway_removal(engine) is None


def test_dantrolene_stops_hypermetabolism_while_cooling_removes_accumulated_heat(engine_factory, advance_time):
    prefix = _warmed_mh_engine(engine_factory, advance_time, weight=70.0, warmup_s=180.0)
    prefix.state.temp_c = 40.0
    prefix.set_vaporizer(0)
    prefix.set_fgf(10, 0)
    prefix.give_drug_bolus("dantrolene", 175)
    temperatures = []
    for cooling in (False, True):
        engine = copy.deepcopy(prefix)
        engine.set_surface_cooling(cooling)
        advance_time(engine, 300.0, dt=2.0, monitors=False)
        assert engine.malignant_hyperthermia.severity < 0.05
        temperatures.append(engine.state.temp_c)
    assert temperatures[0] > 39.5
    assert temperatures[1] < temperatures[0] - 0.3


@pytest.mark.parametrize(("dose_mg_kg", "sustains_remission"), [(2.5, True), (1.0, False)])
def test_dantrolene_dose_controls_mh_remission_vs_relapse(
    engine_factory, advance_time, dose_mg_kg, sustains_remission
):
    """Full-dose dantrolene (2.5 mg/kg) sustains remission after washout until trigger re-exposure,
    whereas subtherapeutic dosing (1.0 mg/kg) relapses."""
    engine = _warmed_mh_engine(engine_factory, advance_time, weight=70.0, warmup_s=180.0)
    engine.set_vaporizer(0)
    engine.set_fgf(10, 0)
    engine.set_drug_rate("propofol", 100)
    engine.give_drug_bolus("dantrolene", dose_mg_kg * engine.patient.weight)
    # Verify trigger withdrawal and dantrolene bolus wiring over 5 min, then step PK and MH directly.
    advance_time(engine, 300.0, dt=5.0, monitors=False)
    tail_s = 1800.0 if sustains_remission else 900.0
    va = engine.resp.state.va
    co = engine.state.co
    dant_pk = engine.pk["dantrolene"]
    sevo = engine.pk_sevo
    mh = engine.malignant_hyperthermia
    for _ in range(int(tail_s / 5.0)):
        sevo.step(5.0, 0.0, va, co)
        dant_pk.step(5.0, 0.0)
        engine.state.mac_sevo = sevo.state.mac
        mh.step(
            5.0,
            sevo_mac=skeletal_muscle_sevo_mac(engine, include_brain_max=True),
            succinylcholine_cp=0.0,
            dantrolene_ce=dant_pk.state.ce,
            oxygen_supply=1.0,
            muscle_sevo_mac=skeletal_muscle_compartment_sevo_mac(engine),
        )
    engine.state.dantrolene_ce = dant_pk.state.ce

    if not sustains_remission:
        assert engine.malignant_hyperthermia.active is True
        assert engine.malignant_hyperthermia.severity > 0.03
        return

    assert engine.malignant_hyperthermia.severity == 0.0
    assert not engine.malignant_hyperthermia.active

    engine.pk["dantrolene"].reset()
    engine.state.dantrolene_ce = 0.0
    advance_time(engine, 60.0, dt=1.0, monitors=False)
    assert not engine.malignant_hyperthermia.active and engine.malignant_hyperthermia.severity == 0.0

    engine.set_vaporizer(2.0)
    engine.set_fgf(6, 0)
    advance_time(engine, 180.0, dt=2.0, monitors=False)
    assert engine.malignant_hyperthermia.active and engine.malignant_hyperthermia.severity > 0.05


def test_early_trigger_removal_without_dantrolene_still_progresses_mh():
    """Removing sevoflurane early without dantrolene does not abort an established MH crisis."""
    early_stop = MalignantHyperthermia()
    early_stop.active = True
    early_stop.step(15.0, sevo_mac=1.0, succinylcholine_cp=0.0, dantrolene_ce=0.0)
    early_stop.step(300.0, sevo_mac=0.0, succinylcholine_cp=0.0, dantrolene_ce=0.0)
    assert early_stop.severity > 0.25


def test_delayed_post_succinylcholine_mh_trigger_allowed_after_washout(engine_factory, advance_time):
    """Succinylcholine allows delayed MH onset beyond 10 min even after plasma concentration washes out."""
    mh = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1), start=True)
    mh.give_drug_bolus("succinylcholine", 100.0)
    sux_pk = mh.pk["succinylcholine"]
    for _ in range(54):
        sux_pk.step(10.0, 0.0)
    mh.state.time += 540.0
    advance_time(mh, 60.0, dt=2.0, monitors=False)
    assert mh.pk["succinylcholine"].state.c1 < 0.01
    mh.start_malignant_hyperthermia()
    assert mh.malignant_hyperthermia.active is True


def test_continuous_sevoflurane_opposes_dantrolene_mh_control(engine_factory, advance_time):
    """Leaving sevoflurane running opposes dantrolene MH control compared with trigger withdrawal."""
    sevo_on = _warmed_mh_engine(engine_factory, advance_time, weight=70.0, warmup_s=180.0)
    sevo_off = copy.deepcopy(sevo_on)

    sevo_on.give_drug_bolus("dantrolene", 2.5 * sevo_on.patient.weight)
    sevo_off.set_vaporizer(0.0)
    sevo_off.set_fgf(10.0, 0.0)
    sevo_off.give_drug_bolus("dantrolene", 2.5 * sevo_off.patient.weight)
    advance_time(sevo_on, 450.0, dt=5.0, monitors=False)
    advance_time(sevo_off, 450.0, dt=5.0, monitors=False)
    assert sevo_on.malignant_hyperthermia.severity > 0.30
    assert sevo_off.malignant_hyperthermia.severity < 0.05


def test_mh_heart_rate_increase_gates_on_anoxic_reserve():
    """Malignant hyperthermia tachycardia collapses when oxygen supply depletes anoxic_reserve."""
    mh = MalignantHyperthermia()
    mh.active = True
    for _ in range(180):
        mh.step(1.0, sevo_mac=1.0, succinylcholine_cp=0.0, dantrolene_ce=0.0, oxygen_supply=1.0)
    hr_norm = mh.heart_rate_increase
    assert hr_norm > 20.0
    for _ in range(900):
        mh.step(1.0, sevo_mac=1.0, succinylcholine_cp=0.0, dantrolene_ce=0.0, oxygen_supply=0.0)
    assert mh.heart_rate_increase < 0.25 * hr_norm


@pytest.mark.invariant
def test_inactive_mh_severity_snaps_to_exact_zero():
    """Inactive MH severity decays to exact 0.0 after crisis teardown."""
    mh = MalignantHyperthermia()
    mh.active = True
    for _ in range(60):
        mh.step(1.0, sevo_mac=1.0, succinylcholine_cp=0.0, dantrolene_ce=0.0)
    assert mh.severity > 0.1
    mh.active = False
    for _ in range(1800):
        mh.step(1.0, sevo_mac=0.0, succinylcholine_cp=0.0, dantrolene_ce=0.0)
    assert mh.severity == 0.0
