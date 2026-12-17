"""Unit and integration tests for bedside patient exam."""

import json

import pytest

from anasim.core.action_log import ACTION_EXAM
from anasim.core.state import SimulationConfig
from anasim.web import WebSession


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


@pytest.mark.clinical
def test_exam_neuro_respiratory_and_hypothermia_distinctions(engine_factory, advance_time):
    """Bedside exam flags 84-89% TOF fade as residual NMB, labels hypermagnesemia distinctly,
    gates wheeze/stridor on airflow, and reflects hypothermia skin and neuro exam."""
    roc = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=11), start=True)
    roc.tof_pd._ce = roc.tof_pd._ec50(0.0, 0.0) * 0.76  # ~86% TOF ratio with near-full T1
    assert 80.0 < roc.tof_pd.compute_tof_from_ce(roc.tof_pd.ce) < 90.0
    assert "residual nmb" in roc.perform_exam("neuro").summary.lower()

    mg = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=12), start=True)
    mg.give_magnesium_sulfate(16.0)
    advance_time(mg, 120.0, dt=2.0, monitors=False)
    mg_neuro = mg.perform_exam("neuro")
    assert "hypermagnesemia" in mg_neuro.summary.lower()
    assert "residual nmb" not in mg_neuro.summary.lower()

    apnea = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=13), start=True)
    apnea.set_vent_power(False)
    apnea.state.bronchospasm = 0.75
    assert "wheezing" not in apnea.perform_exam("chest").summary.lower()
    apnea.state.bronchospasm = 0.0
    apnea.set_airway_mode("Mask")
    apnea.state.laryngospasm = 0.40
    assert "stridor" not in apnea.perform_exam("chest").summary.lower()
    apnea.set_vent_power(True)
    apnea.state.laryngospasm = 0.40
    ppv_partial = apnea.perform_exam("chest").summary.lower()
    assert "high resistance" in ppv_partial and "paradoxical effort" not in ppv_partial
    apnea.state.laryngospasm = 0.80
    ppv_complete = apnea.perform_exam("chest").summary.lower()
    assert "high resistance" in ppv_complete and "retraction" not in ppv_complete

    cold = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=14), start=True, baseline_temp=33.0)
    cold_circ = cold.perform_exam("circulation").summary.lower()
    assert "warm" not in cold_circ and ("cold" in cold_circ or "cool" in cold_circ)
    cold.state.temp_c = 29.0
    assert "stage ii" not in cold.perform_exam("neuro").summary.lower()


@pytest.mark.clinical
def test_exam_rigidity_paced_afib_and_ecmo_cpb_perfusion_distinctions(engine_factory, advance_time):
    """Bedside exam separates MH vs opioid rigidity, reports paced AFib as regular,
    indexes CO/SVR/BV to patient size, and distinguishes VV-ECMO hypovolemia vs warm full-flow CPB."""
    op = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=15), start=True)
    op.give_drug_bolus("fentanyl", 1000.0)
    advance_time(op, 60.0, dt=1.0, monitors=False)
    assert "masseter" not in op.perform_exam("circulation").summary.lower()

    af = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=16), start=True)
    af.set_rhythm("AFIB")
    af.set_pacing(mode="vvi", route="epicardial", rate_bpm=140.0, output_ma=15.0)
    af.step(0.5)
    assert af.hemo.state.paced_capture
    assert "irregularly irregular" not in af.perform_exam("circulation").summary.lower()
    assert "irregularly irregular" not in af.perform_exam("cardiac").summary.lower()

    small = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=17),
        start=True, age=85, weight=50.0, height=155.0, sex="female",
    )
    small.state.map = 68.0
    assert "cap refill >3 s" not in small.perform_exam("circulation").summary.lower()

    vv = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=18), start=True)
    vv.start_vv_ecmo(blood_flow_l_min=3.5, sweep_gas_l_min=3.0, prime_volume_ml=1200.0)
    vv.hemo.add_volume(-1100.0)
    advance_time(vv, 10.0, dt=1.0, monitors=False)
    assert "underfilled" in vv.perform_exam("cardiac").summary.lower()

    cpb = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=19), start=True)
    cpb.give_drug_bolus("heparin", 300.0 * cpb.patient.weight)
    cpb.start_cpb(blood_flow_l_min=4.8, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    advance_time(cpb, 15.0, dt=1.0, monitors=False)
    assert cpb.state.temp_c >= 35.5 and cpb.state.map >= 55.0
    assert "cap refill >3 s" not in cpb.perform_exam("circulation").summary.lower()

    # Tension PTX tracheal-deviation threshold (>=10 mmHg) stays consistent between ventilated and apneic states.
    ptx = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=20), start=True)
    ptx.start_pneumothorax(severity=1.0, initial_volume_l=1.6)
    ptx.step(0.5)
    assert 6.0 <= ptx.pneumothorax.pleural_pressure_mmhg < 10.0
    assert "tracheal deviation" not in ptx.perform_exam("chest").summary.lower()
    ptx.set_vent_power(False)
    ptx.step(0.5)
    assert "tracheal deviation" not in ptx.perform_exam("chest").summary.lower()
