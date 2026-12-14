"""Unit and integration tests for bedside patient exam and scenario realism refinements."""

import json

import pytest

from anasim.core.action_log import ACTION_EXAM
from anasim.core.state import SimulationConfig
from anasim.scenarios import create_last_crisis
from anasim.scenarios.extracorporeal import _require_lung_rest, _vv_lung_rest_max_vt_ml
from anasim.web import WebSession


def _step(scenario, step_id: str):
    return next(step for step in scenario.steps if step.id == step_id)


def test_neuro_exam_tracks_awake_surgical_stage_ii_paralysis_and_crises(engine_factory):
    eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    awake = eng.perform_exam("neuro")
    assert awake.domain == "neuro"
    assert awake.status == "normal"
    assert "follows commands" in awake.summary.lower()
    assert eng.actions.since_case(ACTION_EXAM)

    # Induce to surgical depth.
    eng.give_drug_bolus("propofol", 180.0)
    for _ in range(30):
        eng.step(2.0)
    deep = eng.perform_exam("neuro")
    assert "unresponsive" in deep.summary.lower()
    assert "eyelash" in deep.summary.lower()

    # Stage II reactive plane (light sevoflurane).
    eng.pk["propofol"].state.c1 = eng.pk["propofol"].state.c2 = eng.pk["propofol"].state.c3 = 0.0
    eng.pk["propofol"].state.ce = eng.pk["propofol"].state.ce_response = 0.0
    eng.pk_sevo.state.mac = 0.42
    eng.state.mac_sevo = 0.42
    stage2 = eng.perform_exam("neuro")
    assert stage2.status == "caution"
    assert "stage ii" in stage2.summary.lower()

    # Paralysis while light triggers critical masking warning and does not claim command following.
    eng.pk_sevo.state.mac = eng.state.mac_sevo = 0.0
    eng.give_drug_bolus("roc", 50.0)
    for _ in range(45):
        eng.step(2.0)
    paralyzed_awake = eng.perform_exam("neuro")
    assert paralyzed_awake.status == "critical"
    assert "masked" in paralyzed_awake.summary.lower()
    assert "follows commands" not in paralyzed_awake.summary.lower()

    # Convulsions in LAST.
    eng.state.convulsions = True
    conv = eng.perform_exam("neuro")
    assert conv.status == "critical"
    assert "convulsions" in conv.summary.lower()

    with pytest.raises(ValueError, match="Unsupported exam domain"):
        eng.perform_exam("invalid_domain")


def test_chest_exam_detects_esophageal_ptx_bronchospasm_laryngospasm_and_edema(engine_factory):
    eng = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    normal = eng.perform_exam("chest")
    assert normal.status == "normal"
    assert "clear, symmetric" in normal.summary.lower()

    # Esophageal intubation.
    eng.set_esophageal_intubation(True, gastric_co2_mmhg=10.0)
    esoph = eng.perform_exam("chest")
    assert esoph.status == "critical"
    assert "epigastric" in esoph.summary.lower()
    eng.set_esophageal_intubation(False)

    # Tension pneumothorax.
    eng.start_pneumothorax(severity=1.0, initial_volume_l=1.4)
    for _ in range(15):
        eng.step(2.0)
    ptx = eng.perform_exam("chest")
    assert ptx.status == "critical"
    assert "absent right breath sounds" in ptx.summary.lower()
    eng.decompress_pneumothorax()
    eng.pneumothorax.air_volume_l = eng.pneumothorax.n2o_volume_l = 0.0

    # Severe bronchospasm.
    eng.state.bronchospasm = 0.75
    wheeze = eng.perform_exam("chest")
    assert wheeze.status == "critical"
    assert "wheezing" in wheeze.summary.lower()
    eng.state.bronchospasm = 0.0

    # Laryngospasm with facemask airway.
    eng.set_airway_mode("Mask")
    eng.state.laryngospasm = 0.45
    stridor = eng.perform_exam("chest")
    assert stridor.status == "critical"
    assert "stridor" in stridor.summary.lower()
    eng.state.laryngospasm = 0.0

    # Pulmonary edema crackles.
    eng.state.lung_water = 9.0
    edema = eng.perform_exam("chest")
    assert "crackles" in edema.summary.lower()
    eng.state.lung_water = 0.0

    # Surgical airway (eFONA) matches ETT for epigastric check and light-plane coughing.
    eng.set_airway_mode("FONA")
    fona_normal = eng.perform_exam("chest")
    assert "no epigastric sounds" in fona_normal.summary.lower()
    awake_fona = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    awake_fona.set_airway_mode("FONA")
    fona_light = awake_fona.perform_exam("chest")
    assert "bucking/coughing on surgical airway" in fona_light.summary.lower()


def test_circulation_and_cardiac_exams_reflect_arrest_shock_harlequin_vae_pe_and_mh(engine_factory):
    # Arrest pulse check & echo.
    eng = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    eng.set_rhythm("VFIB")
    eng.step(2.0)
    circ_vf = eng.perform_exam("circulation")
    assert circ_vf.status == "critical"
    assert "no palpable" in circ_vf.summary.lower()
    card_vf = eng.perform_exam("cardiac")
    assert card_vf.status == "critical"
    assert "fibrillatory" in card_vf.summary.lower()

    eng.set_chest_compressions(True)
    eng.step(2.0)
    circ_cpr = eng.perform_exam("circulation")
    assert "compression" in circ_cpr.summary.lower()

    # Anaphylaxis cutaneous exam.
    ana = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    ana.anaphylaxis.active = True
    ana.anaphylaxis.severity = 0.85
    circ_ana = ana.perform_exam("circulation")
    assert circ_ana.status == "critical"
    assert "urticaria" in circ_ana.summary.lower()

    # Warm sepsis vs hemorrhage perfusion exam.
    sep = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    sep.sepsis.active = True
    sep.sepsis.severity = 0.80
    sep.state.svr = 9.0
    circ_sep = sep.perform_exam("circulation")
    assert "bounding" in circ_sep.summary.lower()
    assert "flash cap refill" in circ_sep.summary.lower()

    hem = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    hem.state.blood_volume = 0.72 * hem.hemo.blood_volume_0
    hem.state.lap = 4.0
    hem.state.co = 2.8
    circ_hem = hem.perform_exam("circulation")
    assert "cap refill >3 s" in circ_hem.summary.lower()
    card_hem = hem.perform_exam("cardiac")
    assert "underfilled" in card_hem.summary.lower()

    # Harlequin VA ECMO differential cyanosis.
    harl = WebSession({"scenario_id": "va_ecmo_harlequin"})
    circ_harl = harl.engine.perform_exam("circulation")
    assert circ_harl.status == "critical"
    assert "differential cyanosis" in circ_harl.summary.lower()

    # VAE Doppler / TEE & massive PE RV strain.
    vae = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    vae.start_venous_air_embolism(rate_ml_min=95.0, initial_bolus_ml=60.0)
    vae.step(2.0)
    vae.step(2.0)
    card_vae = vae.perform_exam("cardiac")
    assert card_vae.status == "critical"
    assert "doppler" in card_vae.summary.lower()

    pe = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    pe.start_pulmonary_embolism(obstruction=0.62)
    for _ in range(15):
        pe.step(2.0)
    card_pe = pe.perform_exam("cardiac")
    assert card_pe.status == "critical"
    assert "rv dilation" in card_pe.summary.lower()
    assert "(tee)" in card_pe.summary.lower()

    # Unintubated PE uses TTE rather than TEE; neuraxial level is not testable under GA.
    pe.set_airway_mode("Mask")
    assert "(tte)" in pe.perform_exam("cardiac").summary.lower()
    ga_nx = pe.perform_exam("neuraxial")
    assert "not testable under general anesthesia" in ga_nx.summary.lower()

    # MH skin & rigidity.
    mh = WebSession({"scenario_id": "malignant_hyperthermia"})
    mh.engine.start()
    mh.engine.step(2.0)
    circ_mh = mh.engine.perform_exam("circulation")
    assert circ_mh.status == "critical"
    assert "rigidity" in circ_mh.summary.lower()

    # Baseline surgical TIVA stays normal; ARDS shows crackles; arrhythmias reflect rhythm accurately.
    o2 = WebSession({"scenario_id": "oxygen_supply_failure"})
    assert o2.engine.perform_exam("circulation").status == "normal"
    vv = WebSession({"scenario_id": "vv_ecmo_ards"})
    assert "crackles" in vv.engine.perform_exam("chest").summary.lower()

    rhythm_eng = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    rhythm_eng.set_rhythm("AFIB")
    rhythm_eng.step(2.0)
    assert "irregularly irregular" in rhythm_eng.perform_exam("circulation").summary.lower()
    assert "irregularly irregular" in rhythm_eng.perform_exam("cardiac").summary.lower()

    rhythm_eng.set_rhythm("SVT")
    rhythm_eng.step(2.0)
    svt_circ = rhythm_eng.perform_exam("circulation")
    assert svt_circ.status == "caution"
    assert "rapid" in svt_circ.summary.lower()

    rhythm_eng.set_rhythm("VTACH")
    rhythm_eng.step(2.0)
    vt_card = rhythm_eng.perform_exam("cardiac")
    assert vt_card.status == "critical"
    assert "ventricular rhythm" in vt_card.summary.lower()


def test_web_session_patient_exam_command_info_and_debrief_timeline():
    sess = WebSession({"scenario_id": "high_spinal", "practice_mode": "independent"})
    assert sess.case_run is not None
    sess.engine.start()
    for _ in range(35):
        sess.case_run.before_step()
        sess.engine.step(2.0)
        sess.case_run.observe(2.0)

    neuro = json.loads(sess.command("patient_exam", '{"domain": "neuro"}'))["exam"]
    nx = json.loads(sess.command("patient_exam", '{"domain": "neuraxial"}'))["exam"]
    assert neuro["domain"] == "neuro"
    assert nx["domain"] == "neuraxial"
    assert nx["status"] in ("caution", "critical")

    info = json.loads(sess.info())
    assert len(info["exam_findings"]) == 2
    assert [f["domain"] for f in info["exam_findings"]] == ["neuro", "neuraxial"]

    debrief = json.loads(sess.command("case_finish"))["debrief"]
    texts = [item["text"] for item in debrief["timeline"]]
    assert any(t.startswith("Neuro exam:") for t in texts)
    assert any(t.startswith("Neuraxial exam:") for t in texts)


def test_tiva_emergence_readiness_does_not_require_bis_over_80_once_awake():
    """Young TIVA emergence reaches extubation readiness at LOC < 0.20 even with BIS in the 70s."""
    sess = WebSession({"scenario_id": "emergence_tiva", "age": 25, "weight": 60, "height": 165, "sex": "female"})
    e = sess.engine
    e.start()
    e.give_drug_bolus("sugammadex", 2.0 * e.patient.weight)
    for _ in range(60):
        e.step(2.0)
    sess.command("nmb_measure")
    e.set_drug_rate("propofol", 0.0)
    e.set_drug_rate("remi", 0.0)
    e.set_fgf(8.0, 0.0, 0.0)
    readiness = _step(sess.scenario, "EXTUBATION_READINESS")
    ready_bis = None
    for _ in range(450):
        e.step(2.0)
        if e.resp.state.rr > 6 and not e.resp.state.apnea and e.vent.is_on:
            e.set_vent_power(False)
        if readiness.check_requirements(e)[0]:
            ready_bis = e.state.display_bis
            break
    assert ready_bis is not None
    assert ready_bis < 80.0
    assert e.state.loc < 0.20


def test_elderly_gentle_induction_does_not_stall_on_lagged_bis():
    """80y F gentle balanced induction passes CONFIRM_LOC and WAIT_PARALYSIS on LOC + TOF despite lagged BIS."""
    sess = WebSession({"scenario_id": "induction_balanced", "age": 80, "weight": 60, "height": 160, "sex": "female"})
    e = sess.engine
    e.start()
    e.set_airway_mode("Mask")
    e.set_fgf(10.0, 0.0, 0.0)
    e.give_drug_bolus("fentanyl", 90.0)
    for _ in range(60):
        e.step(2.0)
        if e.state.et_o2 >= 85.0:
            break
    e.give_drug_bolus("propofol", 60.0)  # Gentle 1.0 mg/kg
    confirm_loc = _step(sess.scenario, "CONFIRM_LOC")
    wait_par = _step(sess.scenario, "WAIT_PARALYSIS")

    loc_sec = None
    for sec in range(2, 62, 2):
        e.step(2.0)
        if confirm_loc.check_requirements(e)[0]:
            loc_sec = sec
            break
    assert loc_sec is not None and loc_sec <= 30

    e.give_drug_bolus("roc", 36.0)
    e.set_apl_valve(20.0)
    e.set_bag_mask_ventilation(True)
    e.set_vaporizer(2.5)
    par_sec = None
    last_nmb = -999.0
    for sec in range(2, 122, 2):
        e.step(2.0)
        if e.state.time - last_nmb >= 15.0:
            sess.command("nmb_measure")
            last_nmb = e.state.time
        if wait_par.check_requirements(e)[0]:
            par_sec = sec
            break
    assert par_sec is not None and par_sec <= 100
    assert e.state.display_bis > 60.0  # Passed without waiting for Eleveld's 78s elderly BIS lag.


def test_vv_ecmo_lung_rest_vt_scales_with_predicted_body_weight():
    small = WebSession({"scenario_id": "vv_ecmo_ards", "sex": "female", "height": 155, "weight": 55}).engine
    tall = WebSession({"scenario_id": "vv_ecmo_ards", "sex": "male", "height": 190, "weight": 90}).engine
    assert _vv_lung_rest_max_vt_ml(small) == 220.0
    assert _vv_lung_rest_max_vt_ml(tall) == 380.0

    small.set_vent_settings(rr=10.0, vt=0.30, peep=10.0, ie="1:2", mode="VCV")
    assert not _require_lung_rest(small)[0]
    small.set_vent_settings(rr=10.0, vt=0.22, peep=10.0, ie="1:2", mode="VCV")
    assert _require_lung_rest(small)[0]

    tall.set_vent_settings(rr=10.0, vt=0.36, peep=10.0, ie="1:2", mode="VCV")
    assert _require_lung_rest(tall)[0]
    tall.set_vent_settings(rr=10.0, vt=0.40, peep=10.0, ie="1:2", mode="VCV")
    assert not _require_lung_rest(tall)[0]


def test_mh_dantrolene_not_gated_behind_tiva_and_last_prioritizes_ventilation():
    mh = WebSession({"scenario_id": "malignant_hyperthermia"})
    assert mh.case_run is not None
    e = mh.engine
    e.start()
    mh.case_run.before_step()
    e.step(2.0)
    e.set_vaporizer(0.0)
    e.set_fgf(10.0, 0.0, 0.0)
    e.vent.update_settings(rr=28.0)
    for _ in range(10):
        e.step(2.0)
    # STOP_TRIGGERS passes without starting propofol first so dantrolene is not delayed.
    assert _step(mh.scenario, "STOP_TRIGGERS").check_requirements(e)[0]
    assert not _step(mh.scenario, "STABILIZE").check_requirements(e)[0]

    last = create_last_crisis()
    ids = [step.id for step in last.steps]
    assert ids.index("AIRWAY_VENT") < ids.index("LIPID_RESCUE")
