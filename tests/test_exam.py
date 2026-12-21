"""Unit and integration tests for bedside patient exam."""

import json

import pytest

from anasim.core.action_log import ACTION_EXAM
from anasim.core.state import SimulationConfig
from anasim.web import WebSession


def test_neuro_exam_tracks_awake_surgical_stage_ii_paralysis_and_crises(engine_factory, advance_time):
    eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    awake = eng.perform_exam("neuro")
    assert awake.domain == "neuro"
    assert awake.status == "normal"
    assert "follows commands" in awake.summary.lower()
    assert eng.actions.since_case(ACTION_EXAM)

    # Induce to surgical depth.
    eng.give_drug_bolus("propofol", 180.0)
    advance_time(eng, 60.0, dt=2.0, monitors=False)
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
    advance_time(eng, 90.0, dt=2.0, monitors=False)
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


def test_chest_exam_detects_esophageal_ptx_bronchospasm_laryngospasm_and_edema(engine_factory, advance_time):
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
    advance_time(eng, 30.0, dt=2.0, monitors=False)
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


def test_circulation_and_cardiac_exams_reflect_arrest_shock_harlequin_vae_pe_and_mh(engine_factory, advance_time):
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
    advance_time(pe, 30.0, dt=2.0, monitors=False)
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
    advance_time(af, 0.5, dt=0.5, monitors=False)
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
    advance_time(ptx, 0.5, dt=0.5, monitors=False)
    assert 6.0 <= ptx.pneumothorax.pleural_pressure_mmhg < 10.0
    assert "tracheal deviation" not in ptx.perform_exam("chest").summary.lower()
    ptx.set_vent_power(False)
    advance_time(ptx, 0.5, dt=0.5, monitors=False)
    assert "tracheal deviation" not in ptx.perform_exam("chest").summary.lower()


def test_exam_multi_etiology_cardiac_neuro_neuraxial_chest_and_circulation(engine_factory, advance_time):
    """Multi-etiology cardiac exams never mask arrest or severe ischemia; neuro separates
    hypoglycemia, hypercapnia, and cooperative dex sedation; neuraxial flags NMB paralysis;
    chest composes tension PTX + esophageal intubation; circulation flags non-MH fever."""
    # 1. Cardiac: VAE + VFIB and unclamped CPB + VFIB stay critical and report arrest.
    vae = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=21), start=True)
    vae.start_venous_air_embolism(rate_ml_min=10.0, initial_bolus_ml=5.0)
    vae.set_rhythm("VFIB")
    advance_time(vae, 16.0, dt=1.0, monitors=False)
    vae_card = vae.perform_exam("cardiac")
    assert vae_card.status == "critical"
    assert "fibrillat" in vae_card.summary.lower() or "no forward" in vae_card.summary.lower()

    cpb = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=22), start=True)
    cpb.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    cpb.set_rhythm("VFIB")
    advance_time(cpb, 16.0, dt=1.0, monitors=False)
    cpb_card = cpb.perform_exam("cardiac")
    assert cpb_card.status == "critical"
    assert "fibrillat" in cpb_card.summary.lower() or "no forward" in cpb_card.summary.lower()

    # Hemorrhage + severe myocardial ischemia surfaces depressed LV / RWMA rather than hyperdynamic LV.
    isch = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=23),
        start=True,
        coronary_flow_reserve=1.0,
    )
    isch.hemo.add_volume(-1200.0)
    advance_time(isch, 5.0, dt=1.0, monitors=False)
    isch.state.myocardial_ischemia = 0.75
    isch_card = isch.perform_exam("cardiac")
    assert "hyperdynamic" not in isch_card.summary.lower()
    assert "rwma" in isch_card.summary.lower() or "depressed" in isch_card.summary.lower()

    # 2. Neuro: normoxic hypoglycemia, acute hypercapnia, and solo dex sedation are labeled distinctly.
    hypo = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=24), start=True)
    hypo.state.glucose = 28.0
    hypo.state.map = 92.0
    hypo.cerebral.hypoglycemic_dysfunction = 0.65
    hypo_neuro = hypo.perform_exam("neuro").summary.lower()
    assert "hypoglyc" in hypo_neuro and "hypoperfusion" not in hypo_neuro

    co2 = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=25), start=True)
    co2.state.pa_co2 = 95.0
    co2.state.map = 92.0
    co2.cerebral.co2_narcosis = 0.70
    co2_neuro = co2.perform_exam("neuro").summary.lower()
    assert "hypercapn" in co2_neuro or "co2" in co2_neuro
    assert "hypoperfusion" not in co2_neuro

    dex = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=26), start=True)
    pk_d = dex.pk["dexmedetomidine"]
    for attr in ("c1", "c2", "c3", "ce", "ce_response"):
        setattr(pk_d.state, attr, 2.0)
    advance_time(dex, 5.0, dt=1.0, monitors=False)
    dex_neuro = dex.perform_exam("neuro").summary.lower()
    assert "stage ii" not in dex_neuro
    assert "sedat" in dex_neuro or "rousable" in dex_neuro

    # 3. Neuraxial: awake NMB paralysis flags neuromuscular block rather than Bromage 0.
    par = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=27), start=True)
    par.give_drug_bolus("roc", 50.0)
    advance_time(par, 90.0, dt=1.0, monitors=False)
    par_nx = par.perform_exam("neuraxial")
    assert "bromage 0" not in par_nx.summary.lower()
    assert "neuromuscular" in par_nx.summary.lower() or "paraly" in par_nx.summary.lower()

    # 4. Chest: esophageal intubation does not mask tension pneumothorax signs.
    both = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=28), start=True)
    both.set_esophageal_intubation(True)
    both.start_pneumothorax(severity=1.0, initial_volume_l=2.4)
    advance_time(both, 10.0, dt=1.0, monitors=False)
    both_chest = both.perform_exam("chest").summary.lower()
    assert "esophageal" in both_chest or "gastric" in both_chest or "epigastric" in both_chest
    assert "hyperreson" in both_chest or "tracheal deviation" in both_chest

    # 5. Circulation: non-MH fever flags febrile skin; anaphylaxis + hemorrhage avoids flushing + pale conflict.
    feb = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=29), start=True, baseline_temp=39.6)
    feb_circ = feb.perform_exam("circulation")
    assert feb_circ.status != "normal"
    assert "febrile" in feb_circ.summary.lower() or "hot" in feb_circ.summary.lower()

    ana = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=30), start=True)
    ana.start_anaphylaxis()
    ana.hemo.add_volume(-1500.0)
    advance_time(ana, 60.0, dt=1.0, monitors=False)
    assert ana.anaphylaxis.severity >= 0.25
    ana_circ = ana.perform_exam("circulation").summary.lower()
    assert "urticaria" in ana_circ
    assert "pale" in ana_circ
    assert "flushing" not in ana_circ


@pytest.mark.invariant
def test_exam_cpb_chest_va_ecmo_cpr_and_non_drug_encephalopathy(engine_factory, advance_time):
    """Chest exam flags low CPB flow/sweep when ventilation is paused, VA-ECMO/CPB arrest+CPR reports
    no native ejection or normal pulse, and paralyzed hypothermic encephalopathy avoids Stage II label."""
    cpb = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=66), start=True)
    cpb.give_drug_bolus("heparin", 25000.0)
    cpb.start_cpb(blood_flow_l_min=0.5, sweep_gas_l_min=0.0, prime_volume_ml=0.0)
    cpb.set_vent_power(False)
    advance_time(cpb, 2.0, dt=0.5, monitors=False)
    chest = cpb.perform_exam("chest")
    assert chest.status != "normal"

    va = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=67), start=True)
    va.set_rhythm("VFIB")
    va.start_va_ecmo(blood_flow_l_min=3.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    va.set_chest_compressions(True)
    advance_time(va, 5.0, dt=0.5, monitors=False)
    circ = va.perform_exam("circulation")
    card = va.perform_exam("cardiac")
    assert circ.status != "normal" and "strong, regular" not in circ.summary.lower()
    assert "aortic valve opening" not in card.summary.lower()

    hypo = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=68), start=True)
    hypo.state.temp_c = 29.0
    hypo.thermal.core_temp_c = 29.0
    hypo.give_drug_bolus("roc", 80.0)
    advance_time(hypo, 90.0, dt=1.0, monitors=False)
    neuro = hypo.perform_exam("neuro").summary.lower()
    assert "stage ii" not in neuro
    assert "non-anesthetic" in neuro or "encephalopathy" in neuro or "coma" in neuro
