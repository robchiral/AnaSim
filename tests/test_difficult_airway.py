"""Tests for difficult laryngoscopy (ASA 2022 / Mort 2004b / Joffe 2010) and esophageal intubation."""

import copy
import json

import pytest

from anasim.core.clinical_actions import check_airway_removal
from anasim.core.engine import SimulationEngine
from anasim.core.state import AirwayType, SimulationConfig
from anasim.scenarios.airway import _check_esoph_removed
from anasim.web import WebSession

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


@pytest.mark.clinical
def test_anterior_difficult_laryngoscopy_usa_or_pathway_and_trauma_escalation(engine_factory, advance_time):
    """Anterior difficult DL fails direct laryngoscopy, improves mask ventilation with OPA/2-hand (patency in Joffe 2010; seal gain calibrated in AnaSim),
    succeeds with VL+bougie, and escalates airway edema on repeated failed attempts (ASA 2022; calibrated from Mort 2004b)."""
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
    engine.call_airway_help()
    advance_time(engine, 15.0, dt=0.5, monitors=False)
    assert engine.state.airway_obstruction < obs_before
    assert engine.state.vt > vt_before
    assert engine.state.airway_help_called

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


@pytest.mark.clinical
def test_sga_rescue_and_cico_efona_pathway(engine_factory, advance_time):
    """2nd-gen SGA rescues anterior difficult airway; severe CICO fails intubation and SGA and is rescued by eFONA."""
    # Anterior difficult airway rescued by SGA.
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
    # Blind DL enters esophagus; prior mask ventilation seeds ~18 mmHg gastric CO2.
    engine.attempt_intubation("dl")
    assert engine.state.airway_mode == AirwayType.ETT
    assert engine.state.esophageal_intubation is True
    assert engine.airway_crisis.esophageal_co2_mmhg == pytest.approx(18.0, abs=0.5)

    engine.set_vent_settings(rr=12.0, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    engine.set_vent_power(True)
    paco2_start = engine.state.pa_co2

    # First ~2 breaths show attenuated, per-breath decaying gastric CO2 (no stale mask EtCO2 hold)
    # and no low-FiO2 alarm on 100% O2; by 65 s CO2 is flatline 0, VTe is ~70 mL, alveolar
    # ventilation is 0, and preoxygenated SpO2 stays >98% while PaCO2 rises (Linko 1983; Sum-Ping 1989; Chrimes 2022).
    advance_time(engine, 6.0, dt=0.5, monitors=False)
    et_b1 = engine.state.display_etco2
    assert 0.5 < et_b1 < 18.0
    advance_time(engine, 5.0, dt=0.5, monitors=False)
    assert engine.state.display_etco2 < et_b1
    assert 0.5 < engine.state.etco2 < 12.0
    assert "FiO2" not in engine.state.alarms
    assert engine.state.fio2 > 0.85
    pao2_peak = engine.state.pao2
    advance_time(engine, 54.0, dt=0.5, monitors=False)
    assert engine.state.etco2 == 0.0
    assert engine.state.display_etco2 < 1.0
    assert engine.state.sao2 > 98.0
    assert 30.0 <= engine.state.vt <= 120.0  # Sum-Ping 1989 low returned VTe
    assert engine.state.va == 0.0
    assert engine.state.pa_co2 > paco2_start + 3.0
    # Sustained unrecognized esophageal intubation steadily drains PaO2 and raises PaCO2.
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


@pytest.mark.parametrize("mg_per_kg", [4, 16])
def test_failed_laryngoscopy_independent_accepts_sugammadex_wakeup(mg_per_kg):
    """ASA 2022 independent pathway accepts 4 or 16 mg/kg sugammadex reversal + wake-up as a valid resolution."""
    session = WebSession({"scenario_id": "failed_laryngoscopy", "practice_mode": "independent"})
    session.engine.config.dt = 0.5
    session.command("run", '{"running": true}')
    session.command("speed", '{"value": 20}')
    session.command("airway", json.dumps({"mode": "ETT", "technique": "dl"}))
    session.command("call_airway_help", "{}")
    session.command("oral_airway", '{"placed": true}')
    session.command("two_hand_mask", '{"active": true}')
    session.command("drug_rate", '{"key": "propofol", "rate": 0}')
    session.command("sugammadex", json.dumps({"mg_per_kg": mg_per_kg}))
    # Ventilate while propofol washes out, then allow unassisted awake spontaneous breathing.
    for _ in range(200):
        session.advance(0.25)
        if session.engine.state.tof >= 95.0 and session.engine.state.display_bis > 72.0:
            break
    session.command("bag_mask", '{"active": false}')
    min_vt_ml = 5.0 * session.engine.patient.predicted_body_weight()
    for _ in range(160):
        session.advance(0.25)
        s = session.engine.state
        resp = session.engine.resp.state
        if (
            s.display_bis > 80.0
            and s.loc < 0.20
            and not resp.apnea
            and resp.rr > 8.0
            and resp.vt >= min_vt_ml
            and s.tof >= 95.0
        ):
            break
    debrief = json.loads(session.command("case_finish"))["debrief"]
    unmet = [o["id"] for o in debrief["outcomes"] if not o["achieved"]]
    assert unmet == []
    assert debrief["safety_events"] == []


@pytest.mark.invariant
def test_esophageal_volume_continuity_fona_exit_and_input_validation(engine_factory, advance_time):
    """Esophageal transitions preserve lung volume, eFONA avoids extubation stimulus, and NaN CO2 is rejected."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    with pytest.raises(ValueError):
        eng.set_esophageal_intubation(True, gastric_co2_mmhg=float("nan"))

    advance_time(eng, 10.0, dt=0.5, monitors=False)
    eng.set_esophageal_intubation(True, gastric_co2_mmhg=18.0)
    advance_time(eng, 15.0, dt=0.5, monitors=False)
    vol_before_exit = eng.resp_mech.volume
    eng.set_esophageal_intubation(False)
    assert abs(eng.resp_mech.volume - vol_before_exit) < 0.05

    fona = _induce_paralyzed_mask(engine_factory, advance_time)
    fona.set_esophageal_intubation(True, gastric_co2_mmhg=18.0)
    fona._extubation_stimulus_until = -1.0
    fona.perform_fona()
    assert fona._extubation_stimulus_until < 0.0


def test_mask_adjunct_relief_cleanup_and_mode_guards(engine_factory, advance_time):
    """OPA relieves sedated pharyngeal collapse on AirwayType.NONE, Mask -> ETT clears both
    mask adjuncts, and invalid airway/adjunct combinations raise ValueError."""
    opa = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    opa.give_drug_bolus("propofol", 140.0)
    advance_time(opa, 25.0, dt=0.5, monitors=False)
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


def test_esophageal_reintubation_while_paused_requires_sustained_capnography():
    """Reintubating while paused invalidates stale capnography and requires 7 consecutive breaths > 7.5 mmHg."""
    session = WebSession({"scenario_id": "esophageal_intubation", "practice_mode": "independent"})
    session.engine.config.dt = 0.5
    assert session.case_run is not None and session.scenario is not None
    # Reintubate with VL while paused (0 s elapsed, 0 breaths delivered).
    session.command("airway", json.dumps({"mode": "ETT", "technique": "vl"}))
    eng = session.engine
    assert not eng.state.esophageal_intubation
    assert not eng.state.etco2_signal_valid
    assert eng.state.display_etco2 == 0.0
    assert eng.etco2_readout.consecutive_breaths_above(7.5) == 0
    outcomes = {o.id: o.check(eng) for o in session.scenario.outcomes}
    assert outcomes["tracheal_capnography"] is False
    assert outcomes["oxygenation_restored"] is False

    # Deliver breaths at RR 12/min (5 s/breath): 3 breaths are not enough; 7 consecutive breaths confirm placement.
    eng.start()
    for _ in range(30):
        session.case_run.before_step()
        eng.step(0.5)
        session.case_run.observe(0.5)
    assert 1 <= eng.etco2_readout.consecutive_breaths_above(7.5) < 7
    outcomes_mid = {o.id: o.check(eng) for o in session.scenario.outcomes}
    assert outcomes_mid["tracheal_capnography"] is False

    for _ in range(60):
        session.case_run.before_step()
        eng.step(0.5)
        session.case_run.observe(0.5)
    breaths = eng.etco2_readout.consecutive_breaths_above(7.5)
    assert breaths >= 7
    eng.stop()
    session.apply_command("vent", {"peep": 8.0})
    session.apply_command("drug_bolus", {"key": "heparin", "amount": 1000.0})
    assert eng.etco2_readout.consecutive_breaths_above(7.5) == breaths
    outcomes_end = {o.id: o.check(eng) for o in session.scenario.outcomes}
    assert outcomes_end["tracheal_capnography"] is True
    assert outcomes_end["oxygenation_restored"] is True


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

    # Delivering esophageal mechanical breaths then surfaces transient gastric CO2.
    eng.set_vent_power(True)
    advance_time(eng, 10.0, dt=0.5, monitors=False)
    assert eng.airway_crisis.esophageal_breaths_delivered > 0
    assert eng.state.etco2 > 0.0
