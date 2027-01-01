"""Learner checks must give feedback without hiding physiological consequences."""

import copy
import json

import pytest

from anasim.core.action_log import ACTION_AIRWAY, ACTION_INTUBATION_ATTEMPT
from anasim.core.clinical_actions import (
    _time_to_induction_hypnosis,
    check_airway_removal,
    check_drug_administration,
    check_extracorporeal_start,
    check_extracorporeal_stop,
    check_intubation,
    check_oral_airway,
    check_sga_placement,
    check_shock,
    check_sugammadex_dose,
    check_ventilation_withdrawal,
    has_monitored_overlap_inputs,
)
from anasim.core.enums import RhythmType
from anasim.core.projection import cardiovascular_hypnotic_ce, loss_of_response
from anasim.core.state import SimulationConfig
from anasim.web import WebSession


def command(session, name, **args):
    return json.loads(session.command(name, json.dumps(args)))


@pytest.mark.parametrize("dt", [0.1, 0.5])
def test_awake_intubation_fails_with_feedback_and_a_pressor_response(dt, advance_time):
    session = WebSession({"mode": "awake"})
    engine = session.engine
    engine.start()
    command(session, "airway", mode="Mask")
    command(session, "bag_mask", active=True)
    before = engine.state.hr, engine.state.map
    result = command(session, "airway", mode="ETT")
    feedback = result["feedback"]
    assert feedback["level"] == "blocked" and feedback["code"] == "awake_intubation"
    assert "tube not placed" in feedback["message"]
    assert engine.state.airway_mode.value == "Mask" and engine.bag_mask_active
    assert engine.actions.records[-1].action == ACTION_INTUBATION_ATTEMPT
    assert engine.actions.records[-1].label == "failed"
    assert not any(r.action == ACTION_AIRWAY and r.label == "ETT" for r in engine.actions.records)
    advance_time(engine, 30, dt=dt, monitors=False)
    assert engine.state.hr > before[0] + 20 and engine.state.map > before[1] + 20
    # An aborted attempt stops at gagging/resistance, before laryngeal passage.
    assert engine.state.laryngospasm == 0
    assert session.snapshot()["controls"]["clinical_feedback"] == feedback
    command(session, "dismiss_feedback")
    assert session.snapshot()["controls"]["clinical_feedback"] is None

    # A corrective airway action also clears stale failed-placement feedback without erasing stimulus onset.
    fresh = WebSession({})
    command(fresh, "airway", mode="ETT")
    assert fresh.snapshot()["controls"]["clinical_feedback"]["level"] == "blocked"
    cleared = command(fresh, "airway", mode="Mask")
    assert cleared == {"feedback": None}
    assert fresh.snapshot()["controls"]["clinical_feedback"] is None
    assert fresh.engine.intubation_start_time is not None


def test_anesthetized_intubation_needs_no_muscle_block_and_starts_only_once(advance_time):
    session = WebSession({"mode": "awake", "tci_enabled": True})
    engine = session.engine
    engine.start()
    command(session, "airway", mode="Mask")
    command(session, "bag_mask", active=True)
    command(session, "drug_target", key="propofol", target=4)
    command(session, "drug_target", key="remi", target=4)
    advance_time(engine, 300, dt=2.0, monitors=False)
    assert engine.state.tof == engine.state.twitch == 100
    assert engine.state.loc > 0.9 and engine.state.tol > 0.9
    assert command(session, "airway", mode="ETT") is None
    assert engine.state.airway_mode.value == "ETT" and not engine.bag_mask_active
    started = engine.intubation_start_time
    advance_time(engine, 10, dt=1.0, monitors=False)
    command(session, "airway", mode="ETT")
    assert engine.intubation_start_time == started
    assert len([r for r in engine.actions.records if r.action == ACTION_INTUBATION_ATTEMPT]) == 1


def test_awake_paralysis_does_not_supply_hypnosis_or_block_the_pressor_response(advance_time):
    session = WebSession({"mode": "awake"})
    engine = session.engine
    engine.start()
    command(session, "airway", mode="Mask")
    command(session, "bag_mask", active=True)
    result = command(session, "drug_bolus", key="ROC", amount=56)
    assert result["feedback"]["code"] == "awake_neuromuscular_block"
    assert result["medication"]["key"] == "roc"
    advance_time(engine, 120, dt=1.0, monitors=False)
    assert engine.state.tof < 1 and engine.state.loc == 0
    result = command(session, "airway", mode="ETT")
    assert result["feedback"]["code"] == "intubation_awareness"
    assert engine.state.airway_mode.value == "ETT"
    before = engine.state.hr
    command(session, "vent_power", on=True)
    advance_time(engine, 30, dt=0.5, monitors=False)
    assert engine.state.hr > before + 20
    assert engine.state.loc == 0


@pytest.mark.parametrize(
    "case",
    ["drug_rate", "small_propofol", "flumazenil_reversal", "tci_propofol_exempt", "tci_remimazolam_reversal"],
)
def test_awake_nmba_warning_tracks_infusion_small_dose_and_flumazenil_reversal(
    case, engine_factory, advance_time,
):
    """Awake NMBA checks warn on infusions, tiny propofol doses, and post-flumazenil reversal
    (including remimazolam TCI after reversal for both rocuronium and succinylcholine),
    while stopping infusions or genuine induction-onset TCI clears the warning."""
    if case == "drug_rate":
        session = WebSession({"tci_enabled": True})
        result = command(session, "drug_rate", key="roc", rate=10)
        assert result["feedback"]["code"] == "awake_neuromuscular_block"
        assert result["medication"]["key"] == "roc"
        res_stop = command(session, "drug_rate", key="roc", rate=0)
        assert res_stop["medication"]["key"] == "roc" and res_stop["feedback"] is None
    elif case == "small_propofol":
        session = WebSession({})
        command(session, "drug_bolus", key="propofol", amount=5)
        result = command(session, "drug_bolus", key="roc", amount=42)
        assert result["feedback"]["code"] == "awake_neuromuscular_block"
    elif case == "flumazenil_reversal":
        flum_eng = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=2), start=True)
        flum_eng.give_drug_bolus("midazolam", 10.0)
        advance_time(flum_eng, 90.0, dt=2.0, monitors=False)
        flum_eng.give_drug_bolus("flumazenil", 1.0)
        advance_time(flum_eng, 60.0, dt=2.0, monitors=False)
        fb_nmb = check_drug_administration(flum_eng, "roc", amount=50.0)
        assert fb_nmb is not None and fb_nmb.code == "awake_neuromuscular_block"
    elif case == "tci_remimazolam_reversal":
        remim = engine_factory(config=SimulationConfig(mode="awake", tci_enabled=True, dt=0.5, rng_seed=4), start=True)
        remim.set_drug_target("remimazolam", 0.7)
        assert check_drug_administration(remim, "roc", amount=50.0) is None
        assert check_drug_administration(remim, "succinylcholine", amount=100.0) is None
        advance_time(remim, 150.0, dt=2.0, monitors=False)
        remim.give_drug_bolus("flumazenil", 0.4)
        advance_time(remim, 130.0, dt=2.0, monitors=False)
        assert remim.state.loc < 0.1
        for nmba, dose in (("roc", 50.0), ("succinylcholine", 100.0)):
            fb = check_drug_administration(remim, nmba, amount=dose)
            assert fb is not None and fb.code == "awake_neuromuscular_block"
    else:
        tci_eng = engine_factory(config=SimulationConfig(mode="awake", tci_enabled=True, dt=0.5, rng_seed=3), start=True)
        tci_eng.set_drug_target("propofol", 4.0)
        assert check_drug_administration(tci_eng, "roc", amount=50.0) is None
        assert check_drug_administration(tci_eng, "succinylcholine", amount=100.0) is None


@pytest.mark.parametrize("hypnotic,amount", [
    ("propofol", 150), ("etomidate", 20), ("ketamine", 70), ("midazolam", 15),
])
def test_induction_bolus_before_block_does_not_trigger_a_premature_awareness_warning(hypnotic, amount):
    session = WebSession({})
    command(session, "drug_bolus", key=hypnotic, amount=amount)
    result = command(session, "drug_bolus", key="roc", amount=42)
    assert "feedback" not in result
    assert result["medication"]["key"] == "roc"
    # Pending induction is not permission to instrument an awake, reactive airway.
    attempted = command(session, "airway", mode="ETT")
    assert attempted["feedback"]["code"] == "awake_intubation"


def test_light_sedation_non_hypnotics_and_laryngospasm_block_intubation(engine_factory, advance_time):
    """Light propofol, lidocaine alone, light ketamine, and severe laryngospasm all block intubation."""
    light = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    light.give_drug_bolus("propofol", 50.0)
    advance_time(light, 45.0, dt=0.5, monitors=False)
    fb_prop = check_intubation(light)
    assert fb_prop is not None and fb_prop.blocked and fb_prop.code == "awake_intubation"

    lidocaine = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    lidocaine.give_drug_bolus("lidocaine", 120.0)
    advance_time(lidocaine, 180.0, dt=2.0, monitors=False)
    assert lidocaine.state.loc == 0.0 and lidocaine.state.tol >= 0.1
    fb_lido = check_intubation(lidocaine)
    assert fb_lido is not None and fb_lido.blocked and fb_lido.code == "awake_intubation"

    ket = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    ket.give_drug_bolus("ketamine", 30.0)
    advance_time(ket, 60.0, dt=1.0, monitors=False)
    fb_ket = check_intubation(ket)
    assert fb_ket is not None and fb_ket.blocked and fb_ket.code == "awake_intubation"

    spasm = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    spasm.give_drug_bolus("propofol", 140.0)
    advance_time(spasm, 45.0, dt=0.5, monitors=False)
    spasm.laryngospasm_severity = 0.85
    fb_spasm = check_intubation(spasm)
    assert fb_spasm is not None and fb_spasm.blocked and fb_spasm.code == "laryngospasm_blocked"


@pytest.mark.parametrize("ce", [1.8, 2.2, 3.0])
def test_borderline_hypnosis_and_partial_airway_reflex_suppression_do_not_generate_advisories(ce):
    session = WebSession({})
    engine = session.engine
    engine.pk["propofol"].state.ce = engine.pk["propofol"].state.ce_response = ce
    assert command(session, "airway", mode="ETT") is None
    assert 0.1 < loss_of_response(engine) < 0.9
    res_roc = command(session, "drug_bolus", key="roc", amount=42)
    assert res_roc["medication"]["key"] == "roc" and "feedback" not in res_roc


def test_ventilation_changes_and_extubation_without_a_hazard_give_no_feedback():
    session = WebSession({})
    engine = session.engine
    # Setting up assistance while disconnected, and switching between bag and ventilator.
    assert command(session, "bag_mask", active=True) is None
    assert command(session, "vent_power", on=True) is None
    assert command(session, "airway", mode="Mask") is None
    # Slow spontaneous breathing is not apnea.
    engine.resp.state.rr, engine.resp.state.vt = 5.0, 150.0
    assert not engine.resp.state.apnea
    assert command(session, "vent_power", on=False) is None
    command(session, "bag_mask", active=True)
    assert command(session, "bag_mask", active=False) is None
    # Tube removal after recovery.
    engine.set_airway_mode("ETT")  # Fixture connection; no learner intubation.
    assert command(session, "airway", mode="Mask") is None


@pytest.mark.parametrize(
    "case",
    ["apneic_disconnect_and_removal", "paralyzed_modes_and_bag_limits", "mask_seal_zero", "ecmo_sweep"],
)
def test_ventilation_withdrawal_and_airway_removal_feedback(case, engine_factory, advance_time):
    """Ventilation withdrawal and airway removal checks evaluate unassisted breathing,
    mask seal loss, paralyzed mode/bag limits, and active ECMO sweep gas."""
    if case == "apneic_disconnect_and_removal":
        session = WebSession({"mode": "steady_state"})
        engine = session.engine
        # The displayed RR/VT come from the ventilator despite absent spontaneous drive.
        assert engine.state.rr > 6 and engine.state.vt > 300
        stopped = command(session, "vent_power", on=False)
        assert stopped["feedback"]["code"] == "ventilation_stopped"
        removed = command(session, "airway", mode="Mask")
        assert removed["feedback"]["code"] == "unsafe_airway_removal"
        assert engine.state.airway_mode.value == "Mask" and not engine.vent.is_on

        command(session, "apl", cmh2o=20)
        command(session, "bag_mask", active=True)
        disconnected = command(session, "airway", mode="None")
        assert disconnected["feedback"]["code"] == "ventilation_stopped"
        assert not engine.bag_mask_active

        # Removing a mask on spontaneous CPAP does not emit a false ventilation_stopped warning.
        cpap = WebSession({"mode": "steady_state"})
        command(cpap, "airway", mode="Mask")
        command(cpap, "vent", mode="CPAP", peep=5)
        assert command(cpap, "airway", mode="None") is None
    elif case == "paralyzed_modes_and_bag_limits":
        par = WebSession({"mode": "steady_state"})
        par.engine.start()
        par.engine.give_drug_bolus("roc", 70.0)
        advance_time(par.engine, 30.0, dt=2.0, monitors=False)
        sga = copy.deepcopy(par)
        res_cpap = command(par, "vent", mode="CPAP", peep=5)
        assert res_cpap["feedback"]["code"] == "ventilation_stopped"
        res_off = command(par, "vent_power", on=False)
        assert res_off == {"feedback": None}

        command(par, "apl", cmh2o=20)
        command(par, "bag_mask", active=True)
        assert command(par, "apl", cmh2o=0)["feedback"]["code"] == "ventilation_stopped"
        command(par, "apl", cmh2o=20)
        assert command(par, "bag_settings", rr=12, tv=500, p_max=0)["feedback"]["code"] == "ventilation_stopped"

        # Switching ETT -> SGA while paralyzed preserves unsafe_airway_removal feedback.
        assert command(sga, "airway", mode="SGA")["feedback"]["code"] == "unsafe_airway_removal"
    elif case == "mask_seal_zero":
        s = WebSession({"mode": "steady_state"})
        s.apply_command("airway", {"mode": "Mask"})
        s.apply_command("mask_seal", {"percent": 100})
        s.apply_command("vent_power", {"on": True})
        res = s.apply_command("mask_seal", {"percent": 0})
        assert res is not None and res["feedback"]["code"] == "ventilation_stopped"
    else:
        ecmo_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=4), start=True)
        ecmo_eng.give_drug_bolus("roc", 70.0)
        advance_time(ecmo_eng, 30.0, dt=2.0, monitors=False)
        ecmo_eng.start_vv_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=0.0, prime_volume_ml=0.0)
        fb_nosweep = check_ventilation_withdrawal(ecmo_eng)
        assert fb_nosweep is not None and fb_nosweep.code == "ventilation_stopped"
        ecmo_eng.set_ecmo_sweep(3.0)
        assert check_ventilation_withdrawal(ecmo_eng) is None


def test_intubation_uses_unscaled_cardiovascular_hypnotic_ce(engine_factory):
    """check_intubation evaluates cardiovascular_hypnotic_ce without BIS EEG-curve or ceiling artifacts."""
    young = engine_factory(
        config=SimulationConfig(mode="awake"), start=True, age=20, weight=65, height=165, sex="female",
    )
    young.pk["etomidate"].state.ce = 0.255
    young.pk["succinylcholine"].state.ce = 5.0
    young.step(0.01)
    assert young.state.hypnotic_ce < cardiovascular_hypnotic_ce(young) < 1.65
    feedback = check_intubation(young)
    assert feedback is not None and feedback.code == "intubation_awareness"

    # Straddle ce_floor = 0.55 * bis.c50 so reading BIS-ceilinged state.hypnotic_ce
    # would falsely flag awake_intubation while cardiovascular_hypnotic_ce passes
    # sustained-hypnosis gating (blocked only by intact unparalyzed airway reflexes).
    mid_straddle = engine_factory(
        config=SimulationConfig(mode="awake"), start=True, age=25, weight=70, height=175, sex="male",
    )
    mid_straddle.pk["midazolam"].state.ce = 350.0
    mid_straddle.step(0.01)
    ce_floor = 0.55 * float(mid_straddle.bis.c50)
    assert mid_straddle.state.hypnotic_ce < ce_floor < cardiovascular_hypnotic_ce(mid_straddle)
    fb_straddle = check_intubation(mid_straddle)
    assert fb_straddle is not None and fb_straddle.code == "airway_reflexes_intact"

    mid = engine_factory(
        config=SimulationConfig(mode="awake"), start=True, age=40, weight=70, height=175, sex="male",
    )
    mid.pk["midazolam"].state.ce = 400.0
    mid.pk["succinylcholine"].state.ce = 5.0
    mid.step(0.01)
    assert mid.state.hypnotic_ce < 2.2
    assert cardiovascular_hypnotic_ce(mid) > 3.0
    assert check_intubation(mid) is None


@pytest.mark.parametrize(
    "case",
    [
        "sux_arrest_exempt",
        "sux_mh",
        "sux_hyperkalemia",
        "bicarbonate",
        "insulin",
        "magnesium_renal",
        "pending_paused_last_vaso",
    ],
)
def test_drug_contraindication_warnings_and_arrest_exemption(case, engine_factory):
    """Drug contraindication checks warn on MH/hyperK, alkalemia/hypernatremia, hypoglycemia/hypokalemia,
    severe renal impairment, and pending-paused LAST while exempting awake NMBA warnings in arrest."""
    if case == "sux_arrest_exempt":
        arrest = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
        arrest.set_rhythm("VFIB")
        arrest.step(0.5)
        assert check_drug_administration(arrest, "succinylcholine") is None
    elif case == "sux_mh":
        mh = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=1), start=True)
        mh.start_malignant_hyperthermia()
        fb = check_drug_administration(mh, "succinylcholine")
        assert fb is not None and fb.code == "succinylcholine_in_mh"
    elif case == "sux_hyperkalemia":
        hyperk = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
        hyperk.state.potassium = 6.2
        fb = check_drug_administration(hyperk, "succinylcholine")
        assert fb is not None and fb.code == "succinylcholine_in_hyperkalemia"
    elif case == "bicarbonate":
        eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1))
        assert check_drug_administration(eng, "sodium_bicarbonate") is None
        eng.state.ph = 7.55
        fb_alk = check_drug_administration(eng, "sodium_bicarbonate")
        assert fb_alk is not None and fb_alk.code == "bicarbonate_in_alkalemia" and not fb_alk.blocked
        eng.state.ph = 7.38
        eng.state.sodium = 158.0
        fb_na = check_drug_administration(eng, "sodium_bicarbonate")
        assert fb_na is not None and fb_na.code == "bicarbonate_in_hypernatremia" and not fb_na.blocked
    elif case == "insulin":
        eng = engine_factory(config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0), baseline_glucose=185.0)
        assert check_drug_administration(eng, "insulin") is None
        hypo = engine_factory(config=SimulationConfig(dt=1.0, maintenance_fluid_ml_hr=0.0), baseline_glucose=58.0)
        fb_hypo = check_drug_administration(hypo, "insulin")
        assert fb_hypo is not None and fb_hypo.code == "insulin_in_hypoglycemia" and not fb_hypo.blocked
        eng.state.potassium = 3.1
        fb_k = check_drug_administration(eng, "insulin")
        assert fb_k is not None and fb_k.code == "insulin_in_hypokalemia" and not fb_k.blocked
    elif case == "magnesium_renal":
        ckd = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True, renal_function=0.2)
        fb_mg = check_drug_administration(ckd, "magnesium_sulfate", amount=4.0)
        assert fb_mg is not None and fb_mg.code == "magnesium_in_renal_impairment"
    else:
        last_eng = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=False)
        last_eng.trigger_last_crisis("bupivacaine", 75.0)
        assert last_eng._last_crisis_pending and not last_eng.toxicity.active
        fb_last = check_drug_administration(last_eng, "vaso", amount=2.0)
        assert fb_last is not None and fb_last.code == "vasopressin_in_last"


@pytest.mark.clinical
def test_sub_mac_volatile_blocks_unparalyzed_intubation_and_light_sedation_warns_awareness(
    engine_factory,
):
    """0.45 MAC sevoflurane blocks unparalyzed intubation (Kimura 1994: n=86, MAC_EI = 4.52%),
    whereas AnaSim's deep-volatile gate (>= 1.6 MAC) permits placement and light sedation with
    paralysis warns of awareness."""
    sevo = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    sevo.pk_sevo.state.p_brain = sevo.pk_sevo.state.p_alv = 0.45 * sevo.pk_sevo.mac_age / 100.0
    sevo.pk_sevo.state.mac = 0.45
    sevo.state.mac_sevo = sevo.state.mac = 0.45
    fb = check_intubation(sevo)
    assert fb is not None and fb.blocked and fb.code == "awake_intubation"

    sevo.pk_sevo.state.p_brain = sevo.pk_sevo.state.p_alv = 1.6 * sevo.pk_sevo.mac_age / 100.0
    sevo.pk_sevo.state.mac = 1.6
    sevo.state.mac_sevo = sevo.state.mac = 1.6
    assert check_intubation(sevo) is None

    light_par = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    light_par.pk["propofol"].state.ce = light_par.pk["propofol"].state.ce_response = 1.9
    light_par.pk["succinylcholine"].state.ce = 5.0
    light_par.step(0.01)
    assert 0.1 < loss_of_response(light_par) < 0.5
    fb_par = check_intubation(light_par)
    assert fb_par is not None and not fb_par.blocked and fb_par.code == "intubation_awareness"


def test_awake_va_ecmo_vf_warns_shock_while_responsive(engine_factory, advance_time):
    """An awake VA-ECMO patient in VF retains a perfused cortex and triggers a shock_while_responsive warning."""
    va = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    va.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, prime_volume_ml=0.0)
    va.set_rhythm(RhythmType.VFIB)
    advance_time(va, 10.0, dt=0.5, monitors=False)
    fb_shock = check_shock(va)
    assert fb_shock is not None and fb_shock.code == "shock_while_responsive"


def test_oral_airway_allowed_in_deep_non_drug_coma(engine_factory):
    """Deep non-drug coma from severe hypercapnia or cortical injury accepts an oral airway without gagging."""
    coma = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    fb_coma = check_oral_airway(coma)
    assert fb_coma is not None and fb_coma.blocked and fb_coma.code == "awake_opa"
    coma.cerebral.co2_narcosis = 0.95
    assert check_oral_airway(coma) is None

    anoxic = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    fb_anoxic = check_oral_airway(anoxic)
    assert fb_anoxic is not None and fb_anoxic.blocked and fb_anoxic.code == "awake_opa"
    anoxic.cerebral.cortical_injury = 0.90
    assert check_oral_airway(anoxic) is None


def test_unsync_shock_warns_on_perfusing_rhythms(engine_factory):
    """Unsynchronized shock on any anesthetized perfusing rhythm warns, while synchronized cardioversion is permitted."""
    perf = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    for rhythm in (RhythmType.SINUS, RhythmType.AFIB, RhythmType.SVT, RhythmType.SINUS_BRADY):
        perf.set_rhythm(rhythm)
        fb = check_shock(perf, synchronized=False)
        assert fb is not None and not fb.blocked and fb.code == "unsync_shock_perfusing"
        assert check_shock(perf, synchronized=True) is None

    perf.set_rhythm(RhythmType.ASYSTOLE)
    perf.set_pacing(mode="vvi", route="epicardial", rate_bpm=75.0, output_ma=10.0)
    assert perf.hemo.state.rhythm_type == RhythmType.SINUS
    fb_paced = check_shock(perf, synchronized=False)
    assert fb_paced is not None and not fb_paced.blocked and fb_paced.code == "unsync_shock_perfusing"
    perf.set_pacing(mode="off")

    perf.set_rhythm(RhythmType.VTACH)
    perf.hemo.state.intrinsic_co = max(perf.hemo.state.intrinsic_co, 3.0)
    assert perf.spontaneous_circulation
    fb_vt = check_shock(perf, synchronized=False)
    assert fb_vt is not None and not fb_vt.blocked and fb_vt.code == "unsync_shock_perfusing"


@pytest.mark.parametrize("arrest_s", [4.0, 20.0], ids=["brief_pre_latch", "confirmed_arrest"])
def test_rosc_resets_stacked_shock_window(engine_factory, advance_time, arrest_s):
    """ROSC after either brief (<15 s) or confirmed (>=15 s) VF arrest resets the stacked-shock window."""
    arr = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    arr.set_rhythm(RhythmType.VFIB)
    advance_time(arr, arrest_s, dt=0.5, monitors=False)
    if arrest_s < 15.0:
        assert not arr.state.cardiac_arrest and arr._pulseless_s > 0.0
    else:
        assert arr.state.cardiac_arrest
    arr.actions.record(arr.state.time, "shock", label="unsynchronized", amount=200.0)
    arr.set_rhythm(RhythmType.SINUS)
    advance_time(arr, 5.0, dt=0.5, monitors=False)
    assert arr._last_rosc_time > 0.0
    arr.set_rhythm(RhythmType.VFIB)
    advance_time(arr, 20.0, dt=0.5, monitors=False)
    assert check_shock(arr, synchronized=False) is None


@pytest.mark.parametrize("weakness_cause", ["succinylcholine", "dantrolene", "hypermagnesemia"])
def test_sugammadex_feedback_ignores_non_rocuronium_weakness(engine_factory, advance_time, weakness_cause):
    """Sugammadex dose feedback evaluates rocuronium-specific block, tracking infusion exposure
    while ignoring twitch depression caused by succinylcholine (including Phase II fade or without
    prior rocuronium), dantrolene, or hypermagnesemia."""
    nmba = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=5), start=True)
    if weakness_cause == "dantrolene":
        nmba.set_drug_rate("roc", 0.5)
        advance_time(nmba, 1.0, dt=1.0, monitors=False)
        nmba.set_drug_rate("roc", 0.0)
        advance_time(nmba, 30.0, dt=1.0, monitors=False)
        nmba.give_drug_bolus("dantrolene", 2.5 * nmba.patient.weight)
        advance_time(nmba, 300.0, dt=2.0, monitors=False)
    elif weakness_cause == "succinylcholine":
        nmba.give_drug_bolus("succinylcholine", 100.0)
        advance_time(nmba, 60.0, dt=2.0, monitors=False)
    else:
        nmba.give_magnesium_sulfate(20.0)
        advance_time(nmba, 90.0, dt=2.0, monitors=False)
    assert nmba.state.twitch < 90.0
    fb_sug = check_sugammadex_dose(nmba, 2.0)
    assert fb_sug is not None and fb_sug.code == "sugammadex_unnecessary"
    if weakness_cause == "succinylcholine":
        assert "recovery is already complete" not in fb_sug.message.lower()
        assert "succinylcholine" in fb_sug.message.lower()
        nmba._pk_succinylcholine.state.ce = 0.0
        nmba._pk_succinylcholine.phase2_exposure = 42.0  # Phase II fade with T1 >= 90%, TOF < 90%
        fb_p2 = check_sugammadex_dose(nmba, 2.0)
        assert fb_p2 is not None and fb_p2.code == "sugammadex_unnecessary"
        assert "recovery is already complete" not in fb_p2.message.lower()
        assert "succinylcholine" in fb_p2.message.lower()
    elif weakness_cause == "hypermagnesemia":
        assert nmba.state.tof >= 90.0
        assert "non-steroidal" in fb_sug.message.lower()


@pytest.mark.parametrize("arrest_mode", ["asystole", "pea"])
def test_epinephrine_after_rosc_warns_after_nonshockable_arrest(engine_factory, advance_time, arrest_mode):
    """Arrest-dose epinephrine after ROSC warns following both asystole and PEA arrest."""
    rosc = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=6), start=True)
    if arrest_mode == "asystole":
        rosc.set_rhythm("ASYSTOLE")
        advance_time(rosc, 20.0, dt=1.0, monitors=False)
        assert rosc.state.cardiac_arrest
        rosc.set_rhythm("SINUS")
    else:
        loss_ml = 0.85 * rosc.hemo.blood_volume_0
        rosc.hemo.add_volume(-loss_ml)
        advance_time(rosc, 40.0, dt=1.0, monitors=False)
        assert rosc.state.cardiac_arrest and rosc.state.rhythm_type == RhythmType.SINUS
        rosc.hemo.add_volume(loss_ml)
    advance_time(rosc, 10.0, dt=1.0, monitors=False)
    assert not rosc.state.cardiac_arrest
    fb_epi = check_drug_administration(rosc, "epi", amount=1000.0)
    assert fb_epi is not None and fb_epi.code == "epinephrine_after_rosc"


def test_mild_hypothermia_does_not_bypass_awake_airway_guards(engine_factory):
    """Mild hypothermia (33.5 °C) in an awake unparalyzed patient still blocks intubation and SGA."""
    cold = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1))
    cold.state.temp_c = 33.5
    fb_ett = check_intubation(cold)
    fb_sga = check_sga_placement(cold)
    assert fb_ett is not None and fb_ett.blocked and fb_ett.code == "awake_intubation"
    assert fb_sga is not None and fb_sga.blocked and fb_sga.code == "awake_sga"


def test_sugammadex_dose_selection_and_onset_feedback(advance_time):
    """Early rocuronium onset does not flag unnecessary sugammadex, while low, excessive,
    and post-recovery doses emit separate dose-selection advisories."""
    onset = WebSession({"mode": "steady_state", "practice_mode": "guided"})
    onset.engine.start()
    onset.apply_command("drug_bolus", {"key": "roc", "amount": 1.2 * onset.engine.patient.weight})
    advance_time(onset.engine, 10.0, dt=2.0, monitors=False)
    assert onset.engine.state.twitch >= 90.0 and onset.engine.state.tof >= 90.0
    res_onset = onset.apply_command("sugammadex", {"mg_per_kg": 16.0})
    assert res_onset["medication"]["key"] == "sugammadex" and "feedback" not in res_onset

    low = WebSession({"scenario_id": "failed_laryngoscopy", "practice_mode": "guided"})
    extra = copy.deepcopy(low)
    fb_low = json.loads(low.command("sugammadex", '{"mg_per_kg": 2}')).get("feedback")
    assert fb_low is not None and fb_low["code"] == "sugammadex_dose_low"

    high = WebSession({"scenario_id": "emergence_tiva", "practice_mode": "guided"})
    fb_high = json.loads(high.command("sugammadex", '{"mg_per_kg": 16}')).get("feedback")
    assert fb_high is not None and fb_high["code"] == "sugammadex_dose_high"

    extra.engine.start()
    extra.command("sugammadex", '{"mg_per_kg": 4}')
    for _ in range(40):
        advance_time(extra.engine, 5.0, dt=5.0, monitors=False)
        if extra.engine.state.tof >= 95.0:
            break
    assert extra.engine.state.tof >= 95.0
    fb_extra = json.loads(extra.command("sugammadex", '{"mg_per_kg": 6}')).get("feedback")
    assert fb_extra is not None and fb_extra["code"] == "sugammadex_unnecessary"


def test_cpb_low_act_and_protamine_on_bypass_blocks(engine_factory, advance_time):
    """Starting CPB below therapeutic ACT blocks, protamine during or before CPB/ECMO blocks,
    pre-started lipid warns, and stopping CPB while cross-clamped blocks (while residual cardioplegia warns)."""
    ctrl = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=11), start=True)
    hep = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=11), start=True)
    hep.give_drug_bolus("heparin", 300.0 * hep.patient.weight)
    advance_time(ctrl, 60.0, dt=2.0, monitors=False)
    advance_time(hep, 60.0, dt=2.0, monitors=False)

    block_low = check_extracorporeal_start(ctrl, "cpb")
    assert block_low is not None and block_low.code == "cpb_low_act" and block_low.blocked
    assert check_extracorporeal_start(hep, "cpb") is None

    # Pre-started protamine blocks extracorporeal start across CPB/VA/VV; pre-started lipid warns.
    pre_prot = copy.deepcopy(hep)
    pre_prot.set_drug_rate("protamine", 30.0)
    for mode in ("cpb", "va_ecmo", "vv_ecmo"):
        fb_start = check_extracorporeal_start(pre_prot, mode=mode)
        assert fb_start is not None and fb_start.blocked and fb_start.code == "protamine_on_bypass"

    pre_lip = copy.deepcopy(hep)
    pre_lip.set_lipid_infusion(15.0)
    fb_lip = check_extracorporeal_start(pre_lip, mode="cpb")
    assert fb_lip is not None and not fb_lip.blocked and fb_lip.code == "lipid_on_extracorporeal"

    hep.start_cpb(blood_flow_l_min=4.5, prime_volume_ml=0.0)
    block_cpb = check_drug_administration(hep, "protamine")
    assert block_cpb is not None and block_cpb.code == "protamine_on_bypass" and block_cpb.blocked
    hep.set_cpb_cross_clamp(True)
    block_clamp = check_extracorporeal_stop(hep)
    assert block_clamp is not None and block_clamp.code == "cpb_stop_while_clamped" and block_clamp.blocked
    hep.give_cardioplegia(protocol="del_nido", route="antegrade", phase="induction")
    advance_time(hep, 30.0, dt=2.0, monitors=False)
    hep.stop_cardioplegia()
    hep.set_cpb_cross_clamp(False)
    advance_time(hep, 16.0, dt=2.0, monitors=False)
    warn_prot = check_extracorporeal_stop(hep)
    assert warn_prot is not None and warn_prot.code == "cpb_stop_during_washout" and not warn_prot.blocked
    hep.extracorporeal.cardioplegia.protection = 0.0
    assert check_extracorporeal_stop(hep) is None
    hep.start_vv_ecmo(blood_flow_l_min=4.0, prime_volume_ml=0.0)
    block_vv = check_drug_administration(hep, "protamine")
    assert block_vv is not None and block_vv.code == "protamine_on_bypass" and block_vv.blocked
    hep.start_va_ecmo(blood_flow_l_min=4.0, prime_volume_ml=0.0)
    block_va = check_drug_administration(hep, "protamine")
    assert block_va is not None and block_va.code == "protamine_on_bypass" and block_va.blocked
    hep.stop_extracorporeal(reinfuse=False)
    assert check_drug_administration(hep, "protamine") is None


def test_last_contraindicated_drug_warnings_and_weight_based_epi_limit(engine_factory, advance_time):
    """Active LAST flags all ASRA contraindicated drugs and enforces the 1 mcg/kg epinephrine limit."""
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=7), start=True)
    eng.set_airway_mode("ETT")
    eng.set_fgf(10.0, 0.0, 0.0)
    eng.set_vent_power(True)
    eng.trigger_last_crisis("bupivacaine", 80.0)
    advance_time(eng, 40.0, dt=1.0, monitors=False)
    assert eng.toxicity.active

    for key, amt, code in (
        ("vaso", 40.0, "vasopressin_in_last"),
        ("esmolol", 30.0, "beta_blocker_in_last"),
        ("labetalol", 10.0, "beta_blocker_in_last"),
        ("nicardipine", 1.0, "ccb_in_last"),
        ("flumazenil", 0.2, "flumazenil_in_last"),
        ("epi", 1000.0, "high_dose_epi_in_last"),
        ("propofol", 100.0, "propofol_in_last_cv"),
        ("lidocaine", 50.0, "lidocaine_in_last"),
        ("bupivacaine", 50.0, "lidocaine_in_last"),
        ("ropivacaine", 50.0, "lidocaine_in_last"),
    ):
        fb = check_drug_administration(eng, key, amount=amt)
        assert fb is not None and fb.code == code
    fb_nic_rate = check_drug_administration(eng, "nicardipine", rate_per_s=5.0 / 3600.0)
    assert fb_nic_rate is not None and fb_nic_rate.code == "ccb_in_last"
    assert check_drug_administration(eng, "epi", amount=50.0) is None

    # For a 50 kg patient, 50 mcg (1 mcg/kg) is allowed while 100 mcg (2 mcg/kg) warns.
    small = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=19),
        start=True, weight=50.0, height=160.0, sex="female",
    )
    small.trigger_last_crisis("bupivacaine", 80.0)
    advance_time(small, 20.0, dt=1.0, monitors=False)
    assert check_drug_administration(small, "epi", amount=50.0) is None
    fb_high = check_drug_administration(small, "epi", amount=100.0)
    assert fb_high is not None and fb_high.code == "high_dose_epi_in_last"


def test_cumulative_max_dose_ceilings_block(engine_factory, advance_time):
    """Cumulative ceilings block further methylene blue (>7 mg/kg), tranexamic acid (>50 mg/kg,
    max 4 g), and 20% lipid emulsion (>12 mL/kg), while dantrolene >10 mg/kg warns without
    blocking (unpenalized during active MH), and every bolus-capable drug enforces its
    central-compartment drug_model_ceiling."""
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True)
    w = eng.patient.weight

    eng.give_drug_bolus("methylene_blue", 1.5 * w)
    assert check_drug_administration(eng, "methylene_blue", amount=2.0 * w) is None
    fb_mb = check_drug_administration(eng, "methylene_blue", amount=6.0 * w)
    assert fb_mb is not None and fb_mb.code == "methylene_blue_max_dose" and fb_mb.blocked
    eng.methemoglobin.cumulative_mb_mg = 6.5 * w
    assert check_drug_administration(eng, "methylene_blue", amount=None) is None
    eng.methemoglobin.cumulative_mb_mg = 7.0 * w
    fb_mb_none = check_drug_administration(eng, "methylene_blue", amount=None)
    assert fb_mb_none is not None and fb_mb_none.blocked and fb_mb_none.code == "methylene_blue_max_dose"

    eng.give_drug_bolus("dantrolene", 7.5 * w)
    assert check_drug_administration(eng, "dantrolene", amount=2.5 * w) is None
    fb_dant = check_drug_administration(eng, "dantrolene", amount=3.0 * w)
    assert fb_dant is not None and fb_dant.code == "dantrolene_max_dose" and not fb_dant.blocked and fb_dant.score_safety
    eng.give_drug_bolus("succinylcholine", 100.0)
    eng.start_malignant_hyperthermia()
    fb_dant_mh = check_drug_administration(eng, "dantrolene", amount=3.0 * w)
    assert fb_dant_mh is not None and fb_dant_mh.code == "dantrolene_max_dose" and not fb_dant_mh.blocked and not fb_dant_mh.score_safety
    eng.stop_malignant_hyperthermia()
    eng.give_drug_bolus("dantrolene", 25.0 * w)
    fb_dant_ceil = check_drug_administration(eng, "dantrolene", amount=10.0 * w)
    assert fb_dant_ceil is not None and fb_dant_ceil.blocked and fb_dant_ceil.code == "drug_model_ceiling"

    eng.give_drug_bolus("txa", 2000.0)
    assert check_drug_administration(eng, "txa", amount=1000.0) is None
    fb_txa = check_drug_administration(eng, "txa", amount=2000.0)
    assert fb_txa is not None and fb_txa.code == "txa_max_dose" and fb_txa.blocked
    eng.give_drug_bolus("txa", 1450.0)
    eng.set_drug_rate("txa", 2000.0)
    advance_time(eng, 100.0, dt=5.0, monitors=False)
    fb_txa_rate = check_drug_administration(eng, "txa")
    assert fb_txa_rate is not None and fb_txa_rate.code == "txa_max_dose" and fb_txa_rate.blocked

    eng.give_lipid_emulsion(10.0 * w)
    assert check_drug_administration(eng, "lipid", amount=1.5 * w) is None
    fb_lip = check_drug_administration(eng, "lipid", amount=3.0 * w)
    assert fb_lip is not None and fb_lip.code == "lipid_max_dose" and fb_lip.blocked

    # Every drug's max_c1 allows at least a full single max_bolus on a 50 kg elderly patient,
    # while repeated massive boluses block at the validated plasma ceiling.
    from anasim.core.drug_registry import DRUG_REGISTRY

    small = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=2),
        start=True, age=85, weight=50.0, height=150.0, sex="female",
    )
    for spec in DRUG_REGISTRY:
        if spec.max_c1 is not None and spec.allow_bolus:
            fb_single = check_drug_administration(small, spec.key, amount=spec.max_bolus)
            codes = {i.code for i in fb_single.all_items()} if fb_single is not None else set()
            assert "drug_model_ceiling" not in codes, f"{spec.key} max_bolus exceeds max_c1 on 50 kg patient"

    eng.give_drug_bolus("propofol", 500.0)
    eng.give_drug_bolus("propofol", 500.0)
    eng.give_drug_bolus("propofol", 500.0)
    fb_ceil = check_drug_administration(eng, "propofol", amount=500.0)
    assert fb_ceil is not None and fb_ceil.code == "drug_model_ceiling" and fb_ceil.blocked


def test_efona_responsiveness_checks_stimulation_and_removal_feedback(engine_factory, advance_time):
    """eFONA blocks non-emergent awake placement, warns on inadequate hypnosis in emergencies or
    paralysis with a strong pressor/BIS surge, attenuates under deep anesthesia, produces no surge
    in cardiac arrest, and blocks intraoperative surgical-airway removal."""
    awake = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    # A prior routine Grade I intubation does not turn a recovered awake patient into an airway emergency.
    awake.airway_crisis.laryngoscopy_attempts = 1
    hr0, map0 = awake.state.hr, awake.state.map
    fb_awake = awake.perform_fona()
    assert fb_awake is not None and fb_awake.blocked and fb_awake.code == "awake_fona"
    assert awake.state.airway_mode.value == "None"
    assert not awake.airway_crisis.fona_performed
    advance_time(awake, 40.0, dt=0.5, monitors=False)
    assert abs(awake.state.hr - hr0) < 2.0 and abs(awake.state.map - map0) < 2.0

    # Awake CICO emergency is not blocked, warns of awareness, and elicits strong pressor/BIS surge.
    cico_awake = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    cico_awake.set_difficult_airway("severe_cico")
    cico_ctrl = copy.deepcopy(cico_awake)
    fb_cico = cico_awake.perform_fona()
    assert fb_cico is not None and not fb_cico.blocked and fb_cico.code == "fona_awareness"
    assert cico_awake.state.airway_mode.value == "FONA"
    peak_dhr = peak_dmap = peak_dbis = 0.0
    for _ in range(90):
        advance_time(cico_awake, 0.5, dt=0.5, monitors=False)
        advance_time(cico_ctrl, 0.5, dt=0.5, monitors=False)
        peak_dhr = max(peak_dhr, cico_awake.state.hr - cico_ctrl.state.hr)
        peak_dmap = max(peak_dmap, cico_awake.state.map - cico_ctrl.state.map)
        peak_dbis = max(peak_dbis, cico_awake.state.bis - cico_ctrl.state.bis)
    assert peak_dhr > 25.0 and peak_dmap > 25.0 and peak_dbis > 4.0

    # Paralyzed without hypnosis emits fona_awareness with strong unblunted pressor surge.
    par = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    par.give_drug_bolus("roc", 60.0)
    advance_time(par, 90.0, dt=2.0, monitors=False)
    par_ctrl = copy.deepcopy(par)
    fb_par = par.perform_fona()
    assert fb_par is not None and not fb_par.blocked and fb_par.code == "fona_awareness"
    advance_time(par, 35.0, dt=0.5, monitors=False)
    advance_time(par_ctrl, 35.0, dt=0.5, monitors=False)
    assert par.state.hr - par_ctrl.state.hr > 25.0 and par.state.map - par_ctrl.state.map > 25.0

    # Deep TIVA without airway crisis warns unnecessary_fona with attenuated pressor response;
    # intraoperative eFONA removal and direct intubation/SGA overwrite are blocked.
    from anasim.core.state import AirwayType

    deep = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", tci_enabled=True, dt=0.5, rng_seed=1),
        start=True,
    )
    deep.set_airway_mode("Mask")
    deep.enable_tci("propofol", 4.0)
    deep.enable_tci("remi", 4.0)
    advance_time(deep, 15.0, dt=1.0, monitors=False)
    deep_ctrl = copy.deepcopy(deep)
    fb_unnec = deep.perform_fona()
    assert fb_unnec is not None and not fb_unnec.blocked and fb_unnec.code == "unnecessary_fona"
    advance_time(deep, 35.0, dt=0.5, monitors=False)
    advance_time(deep_ctrl, 35.0, dt=0.5, monitors=False)
    assert 5.0 < deep.state.hr - deep_ctrl.state.hr < 22.0
    assert 5.0 < deep.state.map - deep_ctrl.state.map < 25.0
    fb_rem = check_airway_removal(deep)
    assert fb_rem is not None and fb_rem.blocked and fb_rem.code == "fona_removal_blocked"
    fb_int = deep.attempt_intubation("dl")
    fb_sga = deep.attempt_sga()
    assert fb_int is not None and fb_int.blocked and fb_int.code == "fona_removal_blocked"
    assert fb_sga is not None and fb_sga.blocked and fb_sga.code == "fona_removal_blocked"
    assert deep.state.airway_mode == AirwayType.FONA

    # Emergent CICO eFONA in cardiac arrest succeeds without awareness warning or pressor surge.
    arrest = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    arrest.set_difficult_airway("severe_cico")
    arrest.set_rhythm("ASYSTOLE")
    advance_time(arrest, 25.0, dt=1.0, monitors=False)
    map_before = arrest.state.map
    fb_arr = arrest.perform_fona()
    assert fb_arr is None
    assert arrest.state.airway_mode == AirwayType.FONA
    advance_time(arrest, 35.0, dt=1.0, monitors=False)
    assert arrest.state.hr == 0.0 and arrest.state.map < 20.0
    assert abs(arrest.state.map - map_before) < 1.0


def test_concurrent_drug_and_blocked_neuraxial_safety_warnings(engine_factory):
    """Concurrent drug warnings are preserved across clinical_actions/web, while a blocked neuraxial
    action reports only its blocking code without logging unadministered drug warnings."""
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=21), start=True)
    eng.malignant_hyperthermia.active = True
    eng.state.potassium = 6.2
    fb_sux = check_drug_administration(eng, "succinylcholine", amount=100.0)
    assert fb_sux is not None
    codes = {item.code for item in fb_sux.all_items()}
    assert {"succinylcholine_in_mh", "succinylcholine_in_hyperkalemia", "awake_neuromuscular_block"} <= codes

    hypo_eng = engine_factory(
        config=SimulationConfig(mode="awake", dt=0.5, rng_seed=21), start=True, baseline_glucose=55.0,
    )
    hypo_eng.state.potassium = 3.0
    fb_ins = check_drug_administration(hypo_eng, "insulin", amount=5.0)
    assert fb_ins is not None and {i.code for i in fb_ins.all_items()} == {
        "insulin_in_hypoglycemia", "insulin_in_hypokalemia",
    }
    eng.state.ph = 7.56
    eng.state.sodium = 160.0
    fb_bic = check_drug_administration(eng, "sodium_bicarbonate", amount=50.0)
    assert fb_bic is not None and {i.code for i in fb_bic.all_items()} == {
        "bicarbonate_in_alkalemia", "bicarbonate_in_hypernatremia",
    }

    sess = WebSession({"scenario_id": "last_crisis", "practice_mode": "guided"})
    sess.engine.trigger_last_crisis("bupivacaine", 60.0)
    sess.engine.state.heparin_u_ml = 1.0
    res_sp = command(sess, "neuraxial_spinal", drug="lidocaine", dose_mg=50.0, baricity="hyperbaric")
    assert res_sp["feedback"]["code"] == "neuraxial_coagulopathy"
    assert res_sp["feedback"]["level"] == "blocked"
    assert "ASRA" in res_sp["feedback"]["message"]
    assert sess.case_run is not None
    safety_codes = {s["code"] for s in sess.case_run.safety}
    assert "neuraxial_coagulopathy" in safety_codes
    assert "lidocaine_in_last" not in safety_codes


def test_age_and_weight_scaled_safety_thresholds(engine_factory):
    """Propofol TCI/intubation thresholds scale with age and LAST CV propofol ceiling scales with weight."""
    old = engine_factory(
        config=SimulationConfig(mode="awake", tci_enabled=True, dt=0.5, rng_seed=22),
        start=True, age=85, weight=50.0, height=155.0, sex="female",
    )
    young = engine_factory(
        config=SimulationConfig(mode="awake", tci_enabled=True, dt=0.5, rng_seed=22),
        start=True, age=25, weight=70.0, height=175.0, sex="male",
    )
    old.set_drug_target("propofol", 2.5)
    young.set_drug_target("propofol", 2.5)
    assert check_drug_administration(old, "roc", amount=35.0) is None
    fb_young_roc = check_drug_administration(young, "roc", amount=35.0)
    assert fb_young_roc is not None and fb_young_roc.code == "awake_neuromuscular_block"

    old.pk["propofol"].state.ce = old.pk["propofol"].state.ce_response = 1.55
    young.pk["propofol"].state.ce = young.pk["propofol"].state.ce_response = 1.55
    assert check_intubation(old) is None
    fb_young_intub = check_intubation(young)
    assert fb_young_intub is not None and fb_young_intub.blocked and fb_young_intub.code == "awake_intubation"

    old.trigger_last_crisis("bupivacaine", 50.0)
    old.toxicity.conduction_block = 0.40
    fb_last_prop = check_drug_administration(old, "propofol", amount=49.0)
    assert fb_last_prop is not None and fb_last_prop.code == "propofol_in_last_cv"
    obese = engine_factory(
        config=SimulationConfig(mode="awake", dt=0.5, rng_seed=23),
        start=True, age=40, weight=180.0, height=180.0, sex="male",
    )
    obese.trigger_last_crisis("bupivacaine", 90.0)
    obese.toxicity.conduction_block = 0.40
    assert check_drug_administration(obese, "propofol", amount=50.0) is None


@pytest.mark.clinical
def test_non_paralyzed_intubation_requires_airway_reflex_suppression(engine_factory, advance_time):
    """Erhan 2003, Woods and Allam 2005: etomidate or ketamine alone (or etomidate with routine fentanyl)
    does not suppress laryngeal reflexes enough for non-paralyzed tracheal intubation, whereas
    propofol or adequate neuromuscular blockade allows intubation."""
    for drug, dose in (("etomidate", 21.0), ("ketamine", 140.0)):
        eng = engine_factory(
            config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1),
            start=True, age=40.0, weight=70.0, height=170.0, sex="male",
        )
        eng.give_drug_bolus(drug, dose)
        advance_time(eng, 60.0, dt=2.0, monitors=False)
        fb = check_intubation(eng)
        assert fb is not None and fb.blocked and fb.code == "airway_reflexes_intact"

    fent_base = engine_factory(
        config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1),
        start=True, age=40.0, weight=70.0, height=170.0, sex="male",
    )
    fent_base.give_drug_bolus("fentanyl", 140.0)
    advance_time(fent_base, 120.0, dt=2.0, monitors=False)

    etom_fent = copy.deepcopy(fent_base)
    etom_fent.give_drug_bolus("etomidate", 21.0)
    advance_time(etom_fent, 60.0, dt=2.0, monitors=False)
    fb_ef = check_intubation(etom_fent)
    assert fb_ef is not None and fb_ef.blocked and fb_ef.code == "airway_reflexes_intact"

    etom_roc = engine_factory(
        config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1),
        start=True, age=40.0, weight=70.0, height=170.0, sex="male",
    )
    etom_roc.give_drug_bolus("etomidate", 21.0)
    etom_roc.give_drug_bolus("roc", 42.0)
    advance_time(etom_roc, 90.0, dt=2.0, monitors=False)
    assert check_intubation(etom_roc) is None

    prop = fent_base
    prop.give_drug_bolus("propofol", 175.0)
    advance_time(prop, 60.0, dt=2.0, monitors=False)
    assert check_intubation(prop) is None


@pytest.mark.invariant
def test_continuous_txa_and_lipid_infusions_autostop_at_cumulative_ceilings(engine_factory, advance_time):
    """Continuous TXA and 20% lipid infusions auto-stop cleanly and emit blocked ActionFeedback at ceilings."""
    s_auto = WebSession({"age": 40, "weight": 70, "height": 170, "sex": "male", "mode": "awake"})
    s_auto.engine.start()
    s_auto.engine.toxicity.add_lipid(700.0)
    command(s_auto, "drug_bolus", key="txa", amount=2000)
    command(s_auto, "drug_bolus", key="txa", amount=1450)
    command(s_auto, "drug_rate", key="txa", rate=2000)
    command(s_auto, "lipid_rate", ml_min=200)
    advance_time(s_auto.engine, 150.0, dt=5.0, monitors=False)
    assert s_auto.engine.lipid_infusion_ml_min == 0.0
    assert s_auto.engine.toxicity.total_lipid_ml == pytest.approx(12.0 * 70.0, abs=1.0)
    assert s_auto.engine.infusion_rates["txa"] == 0.0
    assert s_auto.engine.txa_total_mg == pytest.approx(3500.0, abs=5.0)

    # Direct engine infusions emit blocked ActionFeedback for each cumulative ceiling independently.
    ceil_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=87), start=True)
    ceil_eng.give_drug_bolus("txa", 3495.0)
    ceil_eng.set_drug_rate("txa", 600.0)
    advance_time(ceil_eng, 60.0, dt=1.0, monitors=False)
    assert any(fb.code == "txa_max_dose" and fb.blocked for _, fb in ceil_eng._pending_auto_feedback)
    ceil_eng._pending_auto_feedback.clear()
    ceil_eng.toxicity.total_lipid_ml = 12.0 * ceil_eng.patient.weight - 2.0
    ceil_eng.set_lipid_infusion(20.0)
    advance_time(ceil_eng, 15.0, dt=1.0, monitors=False)
    assert any(fb.code == "lipid_max_dose" and fb.blocked for _, fb in ceil_eng._pending_auto_feedback)


def test_furosemide_and_adenosine_advisories_and_central_model_ceiling(engine_factory):
    """Furosemide, adenosine, and nicardipine (ccb_in_mh) emit their non-blocking clinical
    advisories, and adenosine's model ceiling accounts for central, peripheral, and
    mixed-route cumulative bolus loads."""
    # Furosemide advisories: hypokalemia, hypovolemia/hypotension, and ototoxicity bolus threshold.
    furo = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=91), start=True)
    assert check_drug_administration(furo, "furosemide", amount=40.0) is None
    furo.state.potassium = 3.1
    furo.state.map = 58.0
    fb_furo = check_drug_administration(furo, "furosemide", amount=160.0)
    assert fb_furo is not None and not fb_furo.blocked
    assert {item.code for item in fb_furo.all_items()} == {
        "furosemide_in_hypokalemia",
        "furosemide_in_hypovolemia",
        "furosemide_ototoxicity_dose",
    }

    # Adenosine advisories: COPD bronchospasm, VTach warning, and central-line dose reduction.
    adeno = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=92),
        start=True, copd_severity=0.5,
    )
    adeno.set_central_line(True)
    adeno.hemo.rhythm_type = RhythmType.VTACH
    fb_adeno = check_drug_administration(adeno, "adenosine", amount=6.0)
    assert fb_adeno is not None and not fb_adeno.blocked
    assert {item.code for item in fb_adeno.all_items()} == {
        "adenosine_in_copd",
        "adenosine_in_vtach",
        "adenosine_central_line",
    }
    fb_central_3 = check_drug_administration(adeno, "adenosine", amount=3.0)
    assert fb_central_3 is not None
    assert "adenosine_central_line" not in {item.code for item in fb_central_3.all_items()}

    # Model ceiling enforces across peripheral, central, and alternating-route boluses while paused.
    for route_mode in ("periph", "central", "mixed"):
        eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=93))
        if route_mode == "central":
            eng.set_central_line(True)
        blocked_at = None
        for idx in range(15):
            if route_mode == "mixed":
                eng.set_central_line(idx % 2 == 0)
            fb = check_drug_administration(eng, "adenosine", amount=24.0)
            if fb is not None and fb.blocked:
                assert fb.code == "drug_model_ceiling"
                blocked_at = idx
                break
            eng.give_drug_bolus("adenosine", 24.0)
        assert blocked_at is not None and 7 <= blocked_at <= 10

    # Nicardipine warns (non-blocking) during active MH, but stays silent for MH susceptibility
    # alone or non-MH dantrolene exposure (MHAUS distinguishes dihydropyridines from verapamil/diltiazem).
    from anasim.scenarios.runtime import SAFETY_REVIEW

    mh = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=1.0, rng_seed=94),
        start=True,
    )
    mh.malignant_hyperthermia._susceptible = True
    assert check_drug_administration(mh, "nicardipine", amount=0.5) is None
    mh.start_malignant_hyperthermia()
    fb_mh = check_drug_administration(mh, "nicardipine", amount=0.5)
    assert fb_mh is not None and not fb_mh.blocked and fb_mh.code == "ccb_in_mh"
    assert "ccb_in_mh" in SAFETY_REVIEW

    dant = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=95), start=True)
    dant.give_drug_bolus("dantrolene", 175.0)
    assert check_drug_administration(dant, "nicardipine", amount=0.5) is None
    assert check_drug_administration(dant, "clevidipine", rate_per_s=2.0 / 3600.0) is None


@pytest.mark.clinical
def test_remimazolam_ysite_txa_renal_and_clevidipine_extracorporeal_advisories(
    engine_factory, advance_time,
):
    """Hofmann 2024 remimazolam Y-site drug/maintenance-crystalloid precipitation advisories,
    Dowd 2002 / Lecker 2012 TXA renal-impairment accumulation/seizure warning and low-weight
    ceiling consistency, and Lee 2015 lipid-emulsion extracorporeal warnings extended to
    clevidipine's 20% lipid vehicle."""
    from anasim.core.clinical_actions import check_extracorporeal_start

    # Symmetric remimazolam Y-site precipitation with alkaline IV drugs and maintenance crystalloid.
    sess = WebSession({"age": 40, "weight": 70, "height": 170, "sex": "male", "mode": "awake"})
    sess.engine.start()
    # Default background maintenance fluid must not falsely flag routine remimazolam administration.
    res_rem_clean = command(sess, "drug_rate", key="remimazolam", rate=1.0)
    assert "feedback" not in res_rem_clean
    res_furo = command(sess, "drug_bolus", key="furosemide", amount=20.0)
    assert res_furo["feedback"]["code"] == "remimazolam_ysite_precipitation"
    assert res_furo["feedback"]["level"] == "warning"
    # Zeroing maintenance fluid and sending a snapped sub-threshold value does not warn; raising it does.
    command(sess, "maintenance_fluid", ml_hr=0.0)
    assert command(sess, "maintenance_fluid", ml_hr=1e-10) is None
    res_maint = command(sess, "maintenance_fluid", ml_hr=150.0)
    assert res_maint is not None and res_maint["feedback"]["code"] == "remimazolam_ringers_precipitation"
    command(sess, "fluid", kind="crystalloid", volume_ml=500.0)
    fb_rem_back = check_drug_administration(sess.engine, "remimazolam", amount=5.0)
    assert fb_rem_back is not None and "remimazolam_ringers_precipitation" in {
        item.code for item in fb_rem_back.all_items()
    }
    sess.engine.set_drug_rate("remimazolam", 0.0)
    sess.engine.set_drug_rate("txa", 500.0)
    fb_rev = check_drug_administration(sess.engine, "remimazolam", amount=5.0)
    assert fb_rev is not None and "remimazolam_ysite_precipitation" in {
        item.code for item in fb_rev.all_items()
    }

    # TXA renal impairment advisory and cumulative weight-based auto-stop ceiling consistency.
    esrd = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=96),
        start=True, weight=50.0, height=155.0, renal_function=0.20,
    )
    fb_txa_ren = check_drug_administration(esrd, "txa", amount=1000.0)
    assert fb_txa_ren is not None and not fb_txa_ren.blocked and fb_txa_ren.code == "txa_in_renal_impairment"
    esrd.give_drug_bolus("txa", 2495.0)
    esrd.set_drug_rate("txa", 600.0)
    advance_time(esrd, 60.0, dt=1.0, monitors=False)
    auto_txa = [fb for _, fb in esrd._pending_auto_feedback if fb.code == "txa_max_dose"]
    assert auto_txa and "2500 mg" in auto_txa[0].message

    # Bidirectional clevidipine 20% lipid emulsion warning on extracorporeal circulation.
    ecmo_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=97), start=True)
    ecmo_eng.set_drug_rate("clevidipine", 4.0)
    fb_start = check_extracorporeal_start(ecmo_eng, "vv_ecmo")
    assert fb_start is not None and not fb_start.blocked and fb_start.code == "lipid_on_extracorporeal"
    ecmo_eng.set_drug_rate("clevidipine", 0.0)
    ecmo_eng.start_vv_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    fb_clev = check_drug_administration(ecmo_eng, "clevidipine")
    assert fb_clev is not None and not fb_clev.blocked and fb_clev.code == "lipid_on_extracorporeal"


@pytest.mark.invariant
def test_declarative_bidirectional_overlap_rules_and_expanded_clinical_guardrails(
    engine_factory, advance_time,
):
    """Bidirectional CompatibilityRule transitions fire symmetrically regardless of drug-vs-crisis
    order without duplicates, and expanded guardrails cover prone airway, sitting/perfusing CPR,
    tamponade/AS neuraxial, thrombolysis contraindications, N2O gas-space/PH, phenylephrine/PH,
    labetalol/bronchospasm, non-shockable arrest, pacing, hyperglycemia dextrose, and neostigmine."""
    from anasim.core.clinical_actions import (
        check_airway_removal,
        check_compressions,
        check_fgf_n2o,
        check_fona,
        check_intubation,
        check_neuraxial_hemodynamics,
        check_pacing,
        check_pe_thrombolysis,
        check_position_change,
        check_sga_placement,
        check_shock,
        check_sugammadex_dose,
    )

    # 1. Bidirectional order-independence: drug-first vs crisis/threshold-first transition alerts.
    ov = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=1.0, rng_seed=98),
        start=True,
    )
    ov.set_drug_rate("nicardipine", 5.0)
    ov.start_malignant_hyperthermia()
    advance_time(ov, 2.0, dt=1.0, monitors=False)
    mh_codes = [fb.code for _, fb in ov.consume_auto_feedback()]
    assert "ccb_in_mh" in mh_codes and "volatile_in_mh" in mh_codes
    # No duplicate on subsequent second while condition persists.
    advance_time(ov, 2.0, dt=1.0, monitors=False)
    assert "ccb_in_mh" not in [fb.code for _, fb in ov.consume_auto_feedback()]

    # Insulin infusion crossing into hypoglycemia fires scored transition warning.
    ins = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, maintenance_fluid_ml_hr=0.0, rng_seed=99),
        start=True, baseline_glucose=75.0,
    )
    ins.set_drug_rate("insulin", 12.0)
    ins.glucose._fluids.glucose_mmol = (62.0 / 18.0182) * ins.glucose._fluids.ecf_l
    ins.glucose._arterial_glucose_mg_dl = 62.0
    advance_time(ins, 2.0, dt=1.0, monitors=False)
    ins_fbs = ins.consume_auto_feedback()
    assert any(fb.code == "insulin_in_hypoglycemia" and fb.score_safety for _, fb in ins_fbs)
    # Threshold hysteresis prevents re-spamming across small borderline oscillations (69 <-> 71 mg/dL).
    ins.glucose._fluids.glucose_mmol = (71.0 / 18.0182) * ins.glucose._fluids.ecf_l
    ins.glucose._arterial_glucose_mg_dl = 71.0
    advance_time(ins, 1.0, dt=1.0, monitors=False)
    ins.glucose._fluids.glucose_mmol = (68.0 / 18.0182) * ins.glucose._fluids.ecf_l
    ins.glucose._arterial_glucose_mg_dl = 68.0
    advance_time(ins, 1.0, dt=1.0, monitors=False)
    assert not any(fb.code == "insulin_in_hypoglycemia" for _, fb in ins.consume_auto_feedback())

    # 2. Prone airway (intubation/FONA blocked, SGA bridge allowed, prone extubation/turn warnings).
    pr = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=100), start=True, position="prone")
    fb_ext = check_airway_removal(pr)
    assert fb_ext is not None and "prone_extubation_warning" in {i.code for i in fb_ext.all_items()}
    pr.set_airway_mode("Mask")
    fb_int = check_intubation(pr)
    assert fb_int is not None and fb_int.blocked and fb_int.code == "prone_airway_blocked"
    fb_fona = check_fona(pr)
    assert fb_fona is not None and fb_fona.blocked and fb_fona.code == "prone_airway_blocked"
    assert check_sga_placement(pr) is None
    fb_pos = check_position_change(pr, "prone")
    assert fb_pos is not None and fb_pos.code == "prone_unsecured_airway"

    # 3. Sitting CPR blocked symmetrically in both directions; supine CPR on perfusing patient warns.
    sit = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=101), start=True, position="sitting")
    fb_sit = check_compressions(sit, True)
    assert fb_sit is not None and fb_sit.blocked and fb_sit.code == "sitting_cpr_blocked"
    sup = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=102), start=True)
    fb_perf = check_compressions(sup, True)
    assert fb_perf is not None and not fb_perf.blocked and fb_perf.code == "cpr_on_perfusing_patient"
    sess_cpr = WebSession({"mode": "awake", "position": "sitting"})
    command(sess_cpr, "position", position="supine")
    sess_cpr.engine.set_rhythm("ASYSTOLE")
    command(sess_cpr, "compressions", active=True)
    assert sess_cpr.engine.hemo.compressions is True
    fb_sit_pos = check_position_change(sess_cpr.engine, "sitting")
    assert fb_sit_pos is not None and fb_sit_pos.blocked and fb_sit_pos.code == "sitting_cpr_blocked"
    res_sit_pos = command(sess_cpr, "position", position="sitting")
    assert res_sit_pos["feedback"]["code"] == "sitting_cpr_blocked"
    assert res_sit_pos["feedback"]["level"] == "blocked"
    assert sess_cpr.engine.hemo.position == "supine"

    # 4. Opioid rigidity blocks SGA placement; protamine without circulating heparin warns (non-blocking).
    rig = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=103), start=True)
    rig.pk["roc"].reset()
    rig.tof_pd.ce = 0.0
    rig.opioid_toxicity.glottic_obstruction = 0.8
    fb_sga_rig = check_sga_placement(rig)
    assert fb_sga_rig is not None and fb_sga_rig.blocked and fb_sga_rig.code == "opioid_rigidity_blocked"
    fb_prot = check_drug_administration(sup, "protamine", amount=50.0)
    assert fb_prot is not None and not fb_prot.blocked and fb_prot.code == "protamine_without_heparin"

    # 5. Neuraxial hemodynamics (tamponade & severe AS), vasodilator in AS, phenylephrine/N2O in PH, labetalol/COPD.
    as_ph = engine_factory(
        config=SimulationConfig(mode="awake", dt=0.5, rng_seed=104),
        start=True, aortic_stenosis=True, pulmonary_hypertension=True, copd_severity=0.7,
    )
    as_ph.start_tamponade(initial_volume_ml=300.0)
    fb_nx = check_neuraxial_hemodynamics(as_ph)
    assert fb_nx is not None
    nx_codes = {i.code for i in fb_nx.all_items()}
    assert {"neuraxial_in_tamponade", "neuraxial_in_severe_as"} <= nx_codes
    fb_phe = check_drug_administration(as_ph, "phenyl", amount=100.0)
    assert fb_phe is not None and fb_phe.code == "phenylephrine_in_phtn"
    fb_ntg = check_drug_administration(as_ph, "nitroglycerin", amount=100.0)
    assert fb_ntg is not None and "vasodilator_in_severe_as" in {i.code for i in fb_ntg.all_items()}
    fb_lab = check_drug_administration(as_ph, "labetalol", amount=20.0)
    assert fb_lab is not None and fb_lab.code == "labetalol_in_bronchospasm"
    fb_n2o_ph = check_fgf_n2o(as_ph, 3.0)
    assert fb_n2o_ph is not None and fb_n2o_ph.code == "n2o_in_phtn"

    # 6. N2O in PTX/VAE & PE thrombolysis with hemorrhage/epidural.
    th = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=105), start=True)
    th.start_pneumothorax(severity=0.8, initial_volume_l=0.4)
    th.start_venous_air_embolism(rate_ml_min=40.0, initial_bolus_ml=20.0)
    fb_n2o_th = check_fgf_n2o(th, 2.0)
    assert fb_n2o_th is not None
    n2o_codes = {i.code for i in fb_n2o_th.all_items()}
    assert {"n2o_in_pneumothorax", "n2o_in_vae"} <= n2o_codes
    th.start_hemorrhage(300.0)
    th.place_epidural(True)
    fb_th = check_pe_thrombolysis(th)
    assert fb_th is not None
    th_codes = {i.code for i in fb_th.all_items()}
    assert {"thrombolysis_in_hemorrhage", "thrombolysis_with_epidural"} <= th_codes

    # 7. Shock non-shockable arrest, pacing hazards, dextrose in hyperglycemia, unexposed sugammadex & neostigmine.
    aw = engine_factory(
        config=SimulationConfig(mode="awake", dt=0.5, rng_seed=106), start=True, baseline_glucose=280.0,
    )
    fb_sug = check_sugammadex_dose(aw, 2.0)
    assert fb_sug is not None and fb_sug.code == "sugammadex_unnecessary"
    fb_neo = check_drug_administration(aw, "neostigmine", amount=2.5)
    assert fb_neo is not None
    neo_codes = {i.code for i in fb_neo.all_items()}
    assert neo_codes == {"neostigmine_unnecessary"}
    from anasim.core.clinical_actions import check_fluid_administration
    fb_d50 = check_fluid_administration(aw, "d50w", volume_ml=50.0)
    assert fb_d50 is not None and fb_d50.code == "dextrose_in_hyperglycemia"
    fb_pace = check_pacing(aw, mode="voo", route="transcutaneous", output_ma=80.0)
    assert fb_pace is not None
    pace_codes = {i.code for i in fb_pace.all_items()}
    assert {"awake_transcutaneous_pacing", "async_pacing_competing"} <= pace_codes
    aw.set_rhythm("VFIB")
    fb_pace_vf = check_pacing(aw, mode="vvi", route="transcutaneous", output_ma=80.0)
    assert fb_pace_vf is not None and fb_pace_vf.code == "pacing_in_vfib"
    aw.set_rhythm("ASYSTOLE")
    fb_shock = check_shock(aw, synchronized=False)
    assert fb_shock is not None and fb_shock.code == "shock_nonshockable_rhythm"


@pytest.mark.clinical
def test_neostigmine_asa_2023_depth_categories_and_deferred_antimuscarinic_check(
    engine_factory, advance_time,
):
    """ASA 2023 (Thilen 2023) quantitative depth checks distinguish deep (TOF count 0),
    moderate/shallow (TOF count 1-3 or TOF ratio <40%), minimal (TOF ratio 40-89%),
    and recovered (>=90%), while neostigmine_unopposed evaluates after time advances so
    same-timestamp paired glycopyrrolate never emits a false safety penalty."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=107), start=True)
    eng.give_drug_bolus("roc", 50.0)
    advance_time(eng, 120.0, dt=1.0, monitors=False)

    from anasim.core.clinical_actions import _rocuronium_block_status
    from anasim.core.projection import sync_neuromuscular_state

    # Deep block (TOF count 0): neostigmine_deep_block.
    assert _rocuronium_block_status(eng)[3] == 0
    fb_deep = check_drug_administration(eng, "neostigmine", amount=2.5)
    assert fb_deep is not None and fb_deep.code == "neostigmine_deep_block"

    # Moderate block (TOF count 2): neostigmine_moderate_block (ASA 2023 prefers sugammadex).
    eng.tof_pd.ce = 1.4
    eng.pk["roc"].state.ce = 1.4
    eng.state.roc_ce = 1.4
    sync_neuromuscular_state(eng)
    assert 1 <= _rocuronium_block_status(eng)[3] <= 3
    fb_mod = check_drug_administration(eng, "neostigmine", amount=2.5)
    assert fb_mod is not None and fb_mod.code == "neostigmine_moderate_block"

    # Shallow block (TOF count 4, TOF ratio <40%): neostigmine_moderate_block.
    eng.tof_pd.ce = 1.0
    eng.pk["roc"].state.ce = 1.0
    eng.state.roc_ce = 1.0
    sync_neuromuscular_state(eng)
    _, _, roc_tof_shal, count_shal, _ = _rocuronium_block_status(eng)
    assert count_shal == 4 and roc_tof_shal < 40.0
    fb_shal = check_drug_administration(eng, "neostigmine", amount=2.5)
    assert fb_shal is not None and fb_shal.code == "neostigmine_moderate_block"

    # Minimal block (TOF count 4, TOF ratio 40-89%): acceptable for neostigmine (no depth warning).
    eng.tof_pd.ce = 0.85
    eng.pk["roc"].state.ce = 0.85
    eng.state.roc_ce = 0.85
    sync_neuromuscular_state(eng)
    _, _, roc_tof_min, count_min, _ = _rocuronium_block_status(eng)
    assert count_min == 4 and 40.0 <= roc_tof_min < 90.0
    assert check_drug_administration(eng, "neostigmine", amount=2.5) is None

    # Same-timestamp paused neostigmine followed by glycopyrrolate produces zero safety penalty.
    anaph_base = WebSession({"scenario_id": "anaphylaxis_response", "practice_mode": "independent"})
    anaph_base.engine.tof_pd.ce = 0.85
    anaph_base.engine.pk["roc"].state.ce = 0.85
    anaph_base.engine.state.roc_ce = 0.85
    sync_neuromuscular_state(anaph_base.engine)

    paired = copy.deepcopy(anaph_base)
    command(paired, "drug_bolus", key="neostigmine", amount=2.5)
    command(paired, "drug_bolus", key="glyco", amount=0.5)
    paired.engine.start()
    advance_time(paired.engine, 25.0, dt=1.0, monitors=False)
    paired._drain_auto_feedback()
    assert paired.case_run is not None
    assert not any(ev["code"] == "neostigmine_unopposed" for ev in paired.case_run.safety)

    # Leaving neostigmine unopposed past the pairing window records neostigmine_unopposed at t=15 s.
    unopp = copy.deepcopy(anaph_base)
    command(unopp, "drug_bolus", key="neostigmine", amount=2.5)
    assert unopp.case_run is not None
    assert not any(ev["code"] == "neostigmine_unopposed" for ev in unopp.case_run.safety)
    unopp.engine.start()
    advance_time(unopp.engine, 15.0, dt=1.0, monitors=False)
    unopp._drain_auto_feedback()
    assert any(ev["code"] == "neostigmine_unopposed" for ev in unopp.case_run.safety)

    # Sub-therapeutic glycopyrrolate (0.001 mg) produces identical scoring regardless of order.
    for order in (("neostigmine", "glyco"), ("glyco", "neostigmine")):
        sub = copy.deepcopy(anaph_base)
        for drug in order:
            command(sub, "drug_bolus", key=drug, amount=2.5 if drug == "neostigmine" else 0.001)
        sub.engine.start()
        advance_time(sub.engine, 15.0, dt=1.0, monitors=False)
        sub._drain_auto_feedback()
        assert sub.case_run is not None
        assert any(ev["code"] == "neostigmine_unopposed" for ev in sub.case_run.safety)


@pytest.mark.invariant
def test_awake_nmba_deferral_adenosine_pause_and_developing_block_extubation(
    engine_factory, advance_time,
):
    """Transient awake adenosine pause does not bypass awake NMBA guardrail, sub-induction
    propofol boluses warn while full induction defers, and developing NMBA blocks extubation."""
    from anasim.core.clinical_actions import check_airway_removal

    adeno = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=51), start=True)
    adeno.set_rhythm("SVT")
    adeno.give_drug_bolus("adenosine", 6.0)
    advance_time(adeno, 5.0, dt=0.5, monitors=False)
    fb_adeno = check_drug_administration(adeno, "roc", amount=50.0)
    assert fb_adeno is not None and fb_adeno.code == "awake_neuromuscular_block"

    for dose, expect_warn in ((20.0, True), (60.0, True), (140.0, False)):
        ep = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=54), start=True)
        ep.give_drug_bolus("propofol", dose)
        fb = check_drug_administration(ep, "rocuronium", amount=50.0)  # Also tests alias normalization.
        assert (fb is not None and fb.code == "awake_neuromuscular_block") is expect_warn

    dev = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=55), start=True)
    dev.set_airway_mode("ETT")
    dev.give_drug_bolus("rocuronium", 50.0)
    advance_time(dev, 0.5, dt=0.5, monitors=False)
    fb_dev = check_airway_removal(dev)
    assert fb_dev is not None and fb_dev.code == "unsafe_airway_removal"


@pytest.mark.invariant
def test_shock_guardrails_for_va_ecmo_asystole_and_same_timestamp_rosc(
    engine_factory, advance_time,
):
    """VA-ECMO asystole warns shock_nonshockable_rhythm without setting native _last_rosc_time,
    and same-timestamp ROSC -> recurrent VF -> shock still triggers stacked_shocks."""
    import math

    from anasim.core.action_log import ACTION_CIRCULATION_RESTORED, ACTION_SHOCK

    va = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=52), start=True)
    va.set_rhythm("ASYSTOLE")
    advance_time(va, 1.0, dt=0.5, monitors=False)
    va.start_va_ecmo(blood_flow_l_min=4.5)
    advance_time(va, 1.0, dt=0.5, monitors=False)
    fb_va = check_shock(va)
    assert fb_va is not None and fb_va.code == "shock_nonshockable_rhythm"
    assert va._last_rosc_time == -math.inf

    stk = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=53), start=True)
    stk.state.time = 4.0
    stk._record_circulation_restored(4.0, native=True)
    stk.set_rhythm("VFIB")
    stk.actions.record(4.0, ACTION_SHOCK, label="unsynchronized", amount=200.0)
    stk.state.time = 8.0
    fb_stk = check_shock(stk, synchronized=False)
    assert fb_stk is not None and fb_stk.code == "stacked_shocks"
    assert stk.actions.last_index(ACTION_CIRCULATION_RESTORED) < stk.actions.last_index(ACTION_SHOCK)


@pytest.mark.invariant
def test_heparin_after_neuraxial_and_remimazolam_compatibility_symmetry(engine_factory):
    """ASRA heparin-after-spinal advisory, order-independent remimazolam precipitation advisories
    (raised maintenance fluid and queued bicarbonate), and 500 mL D5W hyperglycemia advisory."""
    from anasim.core.clinical_actions import check_fluid_administration

    hep = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=56), start=True)
    hep.give_spinal("bupivacaine", 12.5)
    fb_hep = check_drug_administration(hep, "heparin", amount=5000.0)
    assert fb_hep is not None and fb_hep.code == "heparin_after_neuraxial"

    s_rem = WebSession({"mode": "awake"})
    s_rem.engine.start()
    command(s_rem, "maintenance_fluid", ml_hr=150.0)
    fb_m = check_drug_administration(s_rem.engine, "remimazolam", amount=5.0)
    assert fb_m is not None and fb_m.code == "remimazolam_ringers_precipitation"
    s_rem.engine.set_continuous_fluid_rate(0.0)
    s_rem.engine.give_sodium_bicarbonate(50.0)
    fb_b = check_drug_administration(s_rem.engine, "remimazolam", amount=5.0)
    assert fb_b is not None and fb_b.code == "remimazolam_ysite_precipitation"
    s_rem.engine.glucose.state.glucose_mg_dl = 280.0
    s_rem.engine.glucose._arterial_glucose_mg_dl = 280.0
    fb_d5 = check_fluid_administration(s_rem.engine, "d5w", volume_ml=500.0)
    assert fb_d5 is not None and fb_d5.code == "dextrose_in_hyperglycemia"


@pytest.mark.invariant
def test_pk_model_ceiling_enforced_across_arrest_and_allows_post_rosc_restart(advance_time):
    """Ongoing manual and TCI delivery enforce max_c1 across arrest, emit drug_model_ceiling,
    and allow restarting infusions once post-ROSC circulation lowers plasma concentration."""
    from anasim.core.enums import RhythmType

    manual_hold = WebSession({"mode": "steady_state"})
    manual_hold.engine.start()
    manual_hold.engine.hemo.rhythm_type = RhythmType.ASYSTOLE
    manual_hold.engine.pk["phenyl"].state.c1 = 260.0
    command(manual_hold, "drug_rate", key="phenyl", rate=500.0)
    advance_time(manual_hold.engine, 40.0, dt=1.0, monitors=False)
    hold_snap = manual_hold.snapshot()
    assert 295.0 <= manual_hold.engine.pk["phenyl"].state.c1 <= 300.0 + 1e-6
    assert manual_hold.engine.infusion_rates["phenyl"] == 0.0
    assert hold_snap["controls"]["clinical_feedback"]["code"] == "drug_model_ceiling"
    assert any("Phenylephrine held" in item["text"] for item in hold_snap["timeline"])
    manual_hold.engine.hemo.rhythm_type = RhythmType.SINUS
    advance_time(manual_hold.engine, 30.0, dt=1.0, monitors=False)
    assert manual_hold.engine.pk["phenyl"].state.c1 < 250.0
    restarted = command(manual_hold, "drug_rate", key="phenyl", rate=40.0)
    assert restarted.get("feedback") is None and manual_hold.engine.infusion_rates["phenyl"] > 0.0

    tci_hold = WebSession({"mode": "awake", "tci_enabled": True})
    tci_hold.engine.start()
    tci_hold.engine.hemo.rhythm_type = RhythmType.ASYSTOLE
    tci_hold.engine.pk["remimazolam"].state.c1 = 39.2
    command(tci_hold, "drug_target", key="remimazolam", target=2.0)
    advance_time(tci_hold.engine, 30.0, dt=1.0, monitors=False)
    tci_snap = tci_hold.snapshot()
    assert 39.0 <= tci_hold.engine.pk["remimazolam"].state.c1 <= 40.0 + 1e-6
    assert "remimazolam" not in tci_hold.engine.tci
    assert tci_hold.engine.infusion_rates["remimazolam"] == 0.0
    assert tci_snap["controls"]["clinical_feedback"]["code"] == "drug_model_ceiling"


@pytest.mark.invariant
def test_epidural_auto_placement_heparin_timing_and_paused_heparin_block(advance_time):
    """Epidural bolus/infusion auto-placement arms the ASRA heparin timing check without resetting on
    top-ups, and an active or paused heparin infusion blocks neuraxial placement and triggers overlap."""
    for action_name, kwargs in (
        ("neuraxial_epidural_bolus", {"drug": "bupivacaine", "volume_ml": 10.0, "concentration_pct": 0.25}),
        ("neuraxial_epidural_rate", {"drug": "bupivacaine", "ml_hr": 8.0, "concentration_pct": 0.125}),
    ):
        sess = WebSession({"mode": "awake"})
        command(sess, action_name, **kwargs)
        assert sess.engine.neuraxial.epidural_catheter is True
        t_placed = sess.engine.neuraxial.last_procedure_time_s
        assert t_placed is not None
        res_hep = command(sess, "drug_bolus", key="heparin", amount=5000.0)
        assert res_hep["feedback"] is not None and res_hep["feedback"]["code"] == "heparin_after_neuraxial"
        # Subsequent epidural top-up preserves original placement timestamp.
        sess.engine.start()
        advance_time(sess.engine, 10.0, dt=1.0, monitors=False)
        command(sess, "neuraxial_epidural_bolus", drug="bupivacaine", volume_ml=5.0, concentration_pct=0.25)
        assert sess.engine.neuraxial.last_procedure_time_s == pytest.approx(t_placed)

    # Paused heparin infusion blocks immediate neuraxial placement even while circulating heparin is zero.
    paused = WebSession({"mode": "awake"})
    command(paused, "drug_rate", key="heparin", rate=1200.0)
    assert paused.engine.state.heparin_u_ml == 0.0
    blocked = command(paused, "neuraxial_epidural_catheter", placed=True)
    assert blocked["feedback"] is not None
    assert blocked["feedback"]["level"] == "blocked"
    assert blocked["feedback"]["code"] == "neuraxial_coagulopathy"
    assert paused.engine.neuraxial.epidural_catheter is False

    # Starting a heparin infusion shortly after epidural placement triggers the runtime overlap warning.
    overlap = WebSession({"mode": "awake"})
    command(overlap, "neuraxial_epidural_catheter", placed=True)
    overlap.engine.start()
    command(overlap, "drug_rate", key="heparin", rate=1000.0)
    advance_time(overlap.engine, 3.0, dt=0.5, monitors=False)
    assert "heparin_after_neuraxial" in overlap.engine._active_overlap_warnings


@pytest.mark.invariant
def test_induction_predictor_binding_dilution_and_staggered_combinations(engine_factory, advance_time):
    """Induction hypnosis prediction respects unbound fraction (lipid sink, albumin dilution) and
    evaluates multi-drug combinations concurrently rather than summing non-simultaneous peaks."""
    from anasim.core.clinical_actions import _induction_in_progress

    # 1. Lipid sink lowers propofol unbound fraction so 70 mg after 150 mL lipid does not qualify.
    lip = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=61), start=True)
    lip.give_lipid_emulsion(150.0)
    advance_time(lip, 120.0, dt=0.5, monitors=False)
    lip.give_drug_bolus("propofol", 70.0)
    assert _induction_in_progress(lip) is False

    # 2. Substantial saline loading lowers albumin and increases unbound propofol fraction.
    dil = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=62), start=True)
    dil.hemo.fluids.plasma_albumin_g *= 0.45
    dil.hemo.fluids.interstitial_albumin_g *= 0.45
    advance_time(dil, 1.0, dt=0.5, monitors=False)
    dil.give_drug_bolus("propofol", 60.0)
    assert _induction_in_progress(dil) is True

    # 3. Staggered sub-induction etomidate + midazolam peaks do not sum non-simultaneously.
    stag = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=63), start=True)
    stag.give_drug_bolus("etomidate", 5.0)
    stag.give_drug_bolus("midazolam", 4.0)
    assert _induction_in_progress(stag) is False

    # 4. Cache invalidates when cardiac output updates PK volumes/clearances directly, and
    #    neostigmine washout slowing does not amplify projected succinylcholine peak or washout.
    from anasim.core.clinical_actions import _projected_peak_ce

    co_eng = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=64), start=True)
    co_eng.give_drug_bolus("propofol", 60.0)
    assert _induction_in_progress(co_eng) is False
    co_eng._pk_propofol.update_hemodynamics(1.0, 0.35, 1.0, blood_volume_l=5.0, temp_c=37.0)
    assert _induction_in_progress(co_eng) is True

    sux = co_eng._pk_succinylcholine
    sux.update_neostigmine(cp_ng_ml=100.0, ce_nmj_ng_ml=50.0)
    sux.state.c1 = 0.0
    sux.state.c2 = 0.0
    sux.state.ce_transit = 0.5
    sux.state.ce = 1.0
    assert _projected_peak_ce(sux) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.invariant
def test_last_delivery_scoring_manual_to_tci_cancel_and_segmented_tci_dt_parity(advance_time):
    """Switching manual remimazolam to TCI and canceling while paused grants zero LAST benzo credit,
    and segmented TCI propofol delivery scores CV contraindication identically across dt=0.2 vs 2x0.1."""
    from anasim.scenarios.last_crisis import _benzodiazepine_given

    lc = WebSession({"scenario_id": "last_crisis", "tci_enabled": True})
    advance_time(lc.engine, 6.0, dt=1.0, monitors=False)
    lc.engine.stop()
    command(lc, "drug_rate", key="remimazolam", rate=1.0)
    command(lc, "drug_target", key="remimazolam", target=0.5)
    command(lc, "drug_target", key="remimazolam", target=0.0)
    lc.engine.start()
    advance_time(lc.engine, 2.0, dt=0.5, monitors=False)
    assert lc.engine.state.remimazolam_cp == 0.0
    assert _benzodiazepine_given(lc.engine) is False

    # Sub-threshold remimazolam TCI loading rate must not bypass min_target via manual delivery spans.
    lc_low = WebSession({"scenario_id": "last_crisis", "tci_enabled": True})
    lc_low.engine.start()
    for _ in range(12):
        lc_low.step(0.5)
    command(lc_low, "drug_target", key="remimazolam", target=0.05)
    advance_time(lc_low.engine, 1.0, dt=0.5, monitors=False)
    assert _benzodiazepine_given(lc_low.engine) is False

    # drug_given_since_event must return False before event_name starts even after prior infusions.
    from anasim.scenarios.base import drug_given_since_event

    pre_ev = WebSession({"mode": "steady_state"})
    pre_ev.engine.start()
    command(pre_ev, "drug_rate", key="nore", rate=0.05)
    advance_time(pre_ev.engine, 2.0, dt=0.5, monitors=False)
    command(pre_ev, "drug_rate", key="nore", rate=0.0)
    assert drug_given_since_event(
        pre_ev.engine, "high_spinal", bolus_labels=("nore",), infusion_labels=("nore",),
    ) is False

    # Segmented propofol TCI during evolving bupivacaine LAST flags CV violation regardless of step dt.
    base = WebSession({"scenario_id": "last_crisis", "tci_enabled": True})
    base.engine.start()
    for _ in range(12):
        base.step(0.5)
    assert base.engine.event_active("last_crisis") is True
    base.engine.toxicity.conduction_block = 0.20
    alt = copy.deepcopy(base)
    for sess, steps, step_dt in ((base, 1, 0.2), (alt, 2, 0.1)):
        command(sess, "drug_target", key="propofol", target=4.0)
        for _ in range(steps):
            advance_time(sess.engine, step_dt, dt=step_dt, monitors=False)
    assert base.engine._last_propofol_cv_violation is True
    assert alt.engine._last_propofol_cv_violation is True


@pytest.mark.invariant
def test_slow_onset_intermediate_loc_and_stalled_tci_trigger_awake_block_and_bis_alarm(
    engine_factory, advance_time,
):
    """Slow-onset midazolam + succinylcholine, intermediate P(LOC) rocuronium, and stalled TCI
    trigger awake_neuromuscular_block without suppressing high-BIS alarms for minutes, while
    fast propofol + succinylcholine RSI clears without false warnings."""
    # 1. Slow-onset midazolam 15 mg + succinylcholine 100 mg: warning fires and BIS alarm is eligible early.
    slow = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=71), start=True)
    slow.set_airway_mode("ETT")
    slow.set_vent_power(True)
    slow.give_drug_bolus("midazolam", 15.0)
    slow.give_drug_bolus("succinylcholine", 100.0)
    warn_time = None
    bis_eligible_time = None
    for _ in range(120):
        slow.step(0.5)
        if warn_time is None and "awake_neuromuscular_block" in slow._active_overlap_warnings:
            warn_time = slow.state.time
        if bis_eligible_time is None and slow._alarm_values.get("BIS") is not None and slow._alarm_values["BIS"] > 60:
            bis_eligible_time = slow.state.time
    assert warn_time is not None and warn_time <= 30.0
    assert bis_eligible_time is not None and bis_eligible_time <= 30.0

    # 2. Intermediate P(LOC) in [0.10, 0.50): propofol 50 mg followed 90 s later by rocuronium 50 mg.
    mid = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=72), start=True)
    mid.set_airway_mode("ETT")
    mid.set_vent_power(True)
    mid.give_drug_bolus("propofol", 50.0)
    advance_time(mid, 90.0, dt=1.0, monitors=False)
    mid.give_drug_bolus("roc", 50.0)
    mid_warned = False
    for _ in range(120):
        mid.step(0.5)
        if "awake_neuromuscular_block" in mid._active_overlap_warnings:
            mid_warned = True
            break
    assert mid_warned is True

    # 3. Classic fast RSI (propofol 150 mg + succinylcholine 100 mg) clears without false warning.
    rsi = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=73), start=True)
    rsi.set_airway_mode("ETT")
    rsi.set_vent_power(True)
    rsi.give_drug_bolus("propofol", 150.0)
    rsi.give_drug_bolus("succinylcholine", 100.0)
    for _ in range(120):
        rsi.step(0.5)
        assert "awake_neuromuscular_block" not in rsi._active_overlap_warnings

    # 4. Solo dexmedetomidine sedation (rousable) plus NMBA must not silence the high-BIS awareness alarm.
    from anasim.core.monitors import _compute_alarm_values

    dex = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=74), start=True)
    dex._pk_dexmedetomidine.state.ce_response = 2.0
    dex.state.dexmedetomidine_ce = 2.0
    dex.state.display_bis = 78.0
    dex.state.tof = 0.0
    dex._bis_anesthetized = False
    vals_dex = _compute_alarm_values(
        dex, sealed=True, loc_val=0.75, mac_sevo=0.0, bypass_silence=False,
        update_bis_latch=False, vent_active=True,
    )
    assert vals_dex["BIS"] == 78.0


@pytest.mark.invariant
def test_last_contraindicated_exposure_persists_after_stopping_preexisting_infusions_and_ignores_paused_cancels(
    advance_time,
):
    """Pre-existing vasopressin, esmolol, or high-dose propofol continued during LAST fails
    avoided_contraindicated even after stopping, whereas paused start/cancel with zero delivery passes."""
    from anasim.scenarios.last_crisis import _contraindicated_drugs_avoided

    for key, rate in (("vaso", 0.04), ("esmolol", 100.0)):
        sess = WebSession({"scenario_id": "last_crisis"})
        sess.engine.start()
        sess.engine.set_drug_rate(key, rate)
        advance_time(sess.engine, 2.0, dt=0.5, monitors=False)
        sess.engine.trigger_last_crisis("bupivacaine", 80.0)
        advance_time(sess.engine, 34.0, dt=1.0, monitors=False)
        assert _contraindicated_drugs_avoided(sess.engine) is False
        sess.engine.set_drug_rate(key, 0.0)
        assert _contraindicated_drugs_avoided(sess.engine) is False

    # Pre-existing manual propofol 125 mcg/kg/min continued through CV compromise fails outcome too.
    prop_pre = WebSession({"scenario_id": "last_crisis"})
    prop_pre.engine.start()
    prop_pre.engine.set_drug_rate("propofol", 125.0)
    prop_pre.engine.trigger_last_crisis("bupivacaine", 90.0)
    advance_time(prop_pre.engine, 35.0, dt=1.0, monitors=False)
    assert prop_pre.engine.toxicity.conduction_block >= 0.15 or prop_pre.engine.toxicity.contractility_loss >= 0.15
    assert _contraindicated_drugs_avoided(prop_pre.engine) is False
    prop_pre.engine.set_drug_rate("propofol", 0.0)
    assert _contraindicated_drugs_avoided(prop_pre.engine) is False

    # Paused contraindicated infusion started and canceled with zero delivery keeps avoidance intact.
    paused = WebSession({"scenario_id": "last_crisis"})
    paused.engine.start()
    paused.engine.trigger_last_crisis("bupivacaine", 80.0)
    advance_time(paused.engine, 20.0, dt=1.0, monitors=False)
    paused.engine.stop()
    paused.engine.set_drug_rate("vaso", 0.04)
    paused.engine.set_drug_rate("vaso", 0.0)
    paused.engine.set_drug_rate("esmolol", 100.0)
    paused.engine.set_drug_rate("esmolol", 0.0)
    paused.engine.set_epidural_infusion(10.0, drug="bupivacaine", concentration_pct=0.25)
    paused.engine.set_epidural_infusion(0.0, drug="bupivacaine", concentration_pct=0.25)
    assert _contraindicated_drugs_avoided(paused.engine) is True


@pytest.mark.invariant
def test_dormant_pk_v1_ceiling_blocks_during_severe_hemorrhage_without_activating(
    engine_factory, advance_time,
):
    """check_drug_administration syncs deferred hemodynamic v1 shrinkage for dormant PK models
    (midazolam, insulin, heparin, adenosine) without activating them."""
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True)
    # Doses below baseline v1 ceiling but above shrunken v1 ceiling after severe hemorrhage.
    test_cases = (
        ("midazolam", 50.0),
        ("insulin", 150.0),
        ("heparin", 150000.0),
        ("adenosine", 180.0),
    )
    for key, dose in test_cases:
        assert key not in eng._active_pk_step
        assert eng._pk_all_idx_by_key[key] not in eng._active_pk_all
        fb_base = check_drug_administration(eng, key, amount=dose)
        assert fb_base is None or not any(item.code == "drug_model_ceiling" for item in fb_base.all_items())

    eng.start_hemorrhage(900.0)
    advance_time(eng, 180.0, dt=2.0, monitors=False)
    eng.stop_hemorrhage()
    assert eng.hemo.blood_volume < 0.55 * eng.hemo.blood_volume_0

    for key, dose in test_cases:
        assert key not in eng._active_pk_step
        assert eng._pk_all_idx_by_key[key] not in eng._active_pk_all
        fb_hem = check_drug_administration(eng, key, amount=dose)
        assert fb_hem is not None and fb_hem.blocked
        assert any(item.code == "drug_model_ceiling" for item in fb_hem.all_items())
        # Read-only ceiling check must leave dormant PK models inactive.
        assert key not in eng._active_pk_step
        assert eng._pk_all_idx_by_key[key] not in eng._active_pk_all


@pytest.mark.invariant
def test_time_to_induction_hypnosis_pregnant_no_double_count_propofol_c50(engine_factory):
    """_time_to_induction_hypnosis uses mb_div (not prop_div) against engine.bis.c50 so
    pregnancy.propofol_c50_factor is not applied twice in TCI onset checks."""
    eng = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=7, tci_enabled=True),
        start=True,
        age=30,
        weight=75,
        height=165,
        sex="female",
        gestational_age_weeks=38.0,
    )
    preg_factor = eng.patient.pregnancy.propofol_c50_factor
    assert preg_factor < 0.95
    c50 = float(eng.bis.c50)

    # Target strictly below 0.95 * bis.c50 (but above 0.95 * bis.c50 * preg_factor):
    # must NOT falsely satisfy the TCI induction-target onset exception.
    sub_target = 0.90 * c50
    assert sub_target < 0.95 * c50
    assert sub_target / preg_factor > 0.95 * c50
    eng.set_drug_target("propofol", sub_target)
    eng._pk_propofol.state.ce_response = 0.0
    t_sub = _time_to_induction_hypnosis(eng, max_horizon_s=60.0)
    assert t_sub is None or t_sub > 45.0

    # At an induction-level target (>= 0.95 * bis.c50), remaining fraction uses mb_div * 0.95 * c50.
    ind_target = 1.25 * c50
    eng.set_drug_target("propofol", ind_target)
    eng._pk_propofol.state.ce_response = 0.50 * 0.95 * c50
    t_ind = _time_to_induction_hypnosis(eng, max_horizon_s=60.0)
    assert t_ind == pytest.approx(22.5, abs=0.5)


@pytest.mark.invariant
def test_has_monitored_overlap_inputs_skips_routine_propofol_and_gates_last_crisis(
    engine_factory, advance_time,
):
    """Routine propofol TIVA/TCI returns False from has_monitored_overlap_inputs, while
    active LAST returns True and still flags high-dose propofol during CV compromise."""
    eng = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=7, tci_enabled=True),
        start=True,
    )
    eng.infusion_rates["propofol"] = 0.15
    eng.infusion_rates["remi"] = 0.20
    eng.infusion_rates["nore"] = 0.05
    assert has_monitored_overlap_inputs(eng) is False

    eng.infusion_rates["propofol"] = 0.0
    eng.set_drug_target("propofol", 4.0)
    assert has_monitored_overlap_inputs(eng) is False

    eng.set_drug_target("propofol", 0.0)
    eng.set_drug_rate("propofol", 125.0)
    eng.trigger_last_crisis("bupivacaine", 90.0)
    assert has_monitored_overlap_inputs(eng) is True
    advance_time(eng, 35.0, dt=1.0, monitors=False)
    assert "propofol_in_last_cv" in eng._active_overlap_warnings
