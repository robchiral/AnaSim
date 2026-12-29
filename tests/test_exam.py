"""Unit and integration tests for bedside patient exam."""

import copy
import json

import pytest

from anasim.core.action_log import ACTION_EXAM
from anasim.core.state import SimulationConfig
from anasim.web import WebSession


def test_neuro_exam_tracks_depth_paralysis_metabolic_and_hypothermia_states(engine_factory, advance_time):
    """Neuro exam separates depth planes, NMB masking, residual fade, hypermagnesemia,
    LAST convulsions, metabolic/hypercapnic encephalopathy, dex sedation, and hypothermia."""
    awake_base = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True)

    eng = copy.deepcopy(awake_base)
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

    # 84-89% TOF fade flags residual NMB, whereas hypermagnesemia is labeled distinctly.
    roc = copy.deepcopy(awake_base)
    roc.tof_pd._ce = roc.tof_pd._base_ec50(0.0, 0.0) * 0.76
    assert 80.0 < roc.tof_pd.compute_tof_from_ce(roc.tof_pd.ce) < 90.0
    assert "residual nmb" in roc.perform_exam("neuro").summary.lower()

    mg = copy.deepcopy(awake_base)
    mg.give_magnesium_sulfate(16.0)
    advance_time(mg, 120.0, dt=2.0, monitors=False)
    mg_neuro = mg.perform_exam("neuro").summary.lower()
    assert "hypermagnesemia" in mg_neuro
    assert "residual nmb" not in mg_neuro

    # Hypothermia depresses consciousness without invoking Stage II, even when paralyzed.
    cold = copy.deepcopy(awake_base)
    cold.state.temp_c = 29.0
    cold_neuro = cold.perform_exam("neuro").summary.lower()
    assert "hypothermia" in cold_neuro
    assert "obtunded" in cold_neuro or "coma" in cold_neuro
    assert "stage ii" not in cold_neuro

    cold.give_drug_bolus("roc", 80.0)
    advance_time(cold, 90.0, dt=2.0, monitors=False)
    cold_par_neuro = cold.perform_exam("neuro").summary.lower()
    assert "stage ii" not in cold_par_neuro
    assert "non-anesthetic" in cold_par_neuro or "encephalopathy" in cold_par_neuro or "coma" in cold_par_neuro

    # Normoxic hypoglycemia, acute hypercapnia, and solo dexmedetomidine sedation are labeled distinctly.
    hypo = copy.deepcopy(awake_base)
    hypo.state.glucose = 28.0
    hypo.state.map = 92.0
    hypo.cerebral.hypoglycemic_dysfunction = 0.65
    hypo_neuro = hypo.perform_exam("neuro").summary.lower()
    assert "hypoglyc" in hypo_neuro and "hypoperfusion" not in hypo_neuro

    co2 = copy.deepcopy(awake_base)
    co2.state.pa_co2 = 95.0
    co2.state.map = 92.0
    co2.cerebral.co2_narcosis = 0.70
    co2_neuro = co2.perform_exam("neuro").summary.lower()
    assert "hypercapn" in co2_neuro or "co2" in co2_neuro
    assert "hypoperfusion" not in co2_neuro

    dex = copy.deepcopy(awake_base)
    pk_d = dex.pk["dexmedetomidine"]
    for attr in ("c1", "c2", "c3", "ce", "ce_response"):
        setattr(pk_d.state, attr, 2.0)
    advance_time(dex, 5.0, dt=1.0, monitors=False)
    dex_neuro = dex.perform_exam("neuro").summary.lower()
    assert "stage ii" not in dex_neuro
    assert "sedat" in dex_neuro or "rousable" in dex_neuro


def test_chest_exam_detects_airway_pleural_rigidity_and_cpb_findings(engine_factory, advance_time):
    """Chest exam detects esophageal placement, tension PTX and tracheal-deviation threshold,
    airflow-gated wheeze/stridor, laryngospasm PPV, right mainstem intubation, intentional OLV,
    cardiac tamponade, opioid rigidity, edema/ARDS, eFONA, and CPB flow."""
    steady_base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    eng = copy.deepcopy(steady_base)

    normal = eng.perform_exam("chest")
    assert normal.status == "normal"
    assert "clear, symmetric" in normal.summary.lower()

    # Esophageal intubation.
    eng.set_esophageal_intubation(True, gastric_co2_mmhg=10.0)
    esoph = eng.perform_exam("chest")
    assert esoph.status == "critical"
    assert "epigastric" in esoph.summary.lower()
    eng.set_esophageal_intubation(False)

    # Tension pneumothorax: breath sounds absent; tracheal deviation requires pleural pressure >= 10 mmHg.
    ptx = copy.deepcopy(steady_base)
    ptx.start_pneumothorax(severity=1.0, initial_volume_l=1.6)
    advance_time(ptx, 0.5, dt=0.5, monitors=False)
    assert 6.0 <= ptx.pneumothorax.pleural_pressure_mmhg < 10.0
    ptx_mid = ptx.perform_exam("chest")
    assert ptx_mid.status == "critical"
    assert "absent right breath sounds" in ptx_mid.summary.lower()
    assert "tracheal deviation" not in ptx_mid.summary.lower()
    ptx.set_vent_power(False)
    advance_time(ptx, 0.5, dt=0.5, monitors=False)
    assert "tracheal deviation" not in ptx.perform_exam("chest").summary.lower()
    ptx.set_vent_power(True)
    ptx.pneumothorax.air_volume_l = 2.4
    advance_time(ptx, 0.5, dt=0.5, monitors=False)
    assert ptx.pneumothorax.pleural_pressure_mmhg >= 10.0
    assert "tracheal deviation" in ptx.perform_exam("chest").summary.lower()

    # Esophageal intubation does not mask tension pneumothorax signs.
    both = copy.deepcopy(steady_base)
    both.set_esophageal_intubation(True)
    both.start_pneumothorax(severity=1.0, initial_volume_l=2.4)
    advance_time(both, 10.0, dt=1.0, monitors=False)
    both_chest = both.perform_exam("chest").summary.lower()
    assert "esophageal" in both_chest or "gastric" in both_chest or "epigastric" in both_chest
    assert "hyperreson" in both_chest or "tracheal deviation" in both_chest

    # Severe bronchospasm and laryngospasm require airflow for wheeze/stridor and distinguish PPV resistance.
    eng.state.bronchospasm = 0.75
    wheeze = eng.perform_exam("chest")
    assert wheeze.status == "critical" and "wheezing" in wheeze.summary.lower()
    eng.set_vent_power(False)
    assert "wheezing" not in eng.perform_exam("chest").summary.lower()
    eng.state.bronchospasm = 0.0

    eng.set_airway_mode("Mask")
    eng.state.laryngospasm = 0.40
    assert "stridor" not in eng.perform_exam("chest").summary.lower()
    eng.set_vent_power(True)
    eng.state.laryngospasm = 0.45
    ppv_partial = eng.perform_exam("chest")
    assert ppv_partial.status == "critical"
    assert "stridor" in ppv_partial.summary.lower()
    assert "high resistance" in ppv_partial.summary.lower()
    assert "paradoxical effort" not in ppv_partial.summary.lower()
    eng.state.laryngospasm = 0.80
    ppv_complete = eng.perform_exam("chest").summary.lower()
    assert "high resistance" in ppv_complete and "retraction" not in ppv_complete
    eng.state.laryngospasm = 0.0

    eng.set_airway_mode("ETT")
    # Right mainstem intubation reports absent left breath sounds with normal percussion/midline trachea,
    # and lung US shows absent left sliding with lung pulse (no pneumothorax); intentional OLV reports unilateral sounds.
    eng.start_right_mainstem_intubation()
    rmsb_chest = eng.perform_exam("chest")
    assert rmsb_chest.status == "critical"
    assert "absent left breath sounds" in rmsb_chest.summary.lower()
    assert "midline trachea" in rmsb_chest.summary.lower()
    eng.set_bronchospasm(0.35)
    rmsb_wheeze = eng.perform_exam("chest").summary.lower()
    assert "absent left breath sounds" in rmsb_wheeze
    assert "ventilated right lung" in rmsb_wheeze and "bilateral expiratory wheezing" not in rmsb_wheeze
    eng.set_bronchospasm(0.0)
    rmsb_card = eng.perform_exam("cardiac")
    assert "lung pulse" in rmsb_card.summary.lower()
    eng.reposition_ett()
    eng.set_lung_isolation("dlt_left", isolated_lung="right")
    eng.set_nondependent_cpap(5.0, reinflate=True)
    olv_chest = eng.perform_exam("chest")
    assert olv_chest.status == "normal"
    assert "unilateral left breath sounds" in olv_chest.summary.lower()
    assert "cpap 5 cmh2o" in olv_chest.summary.lower()
    eng.set_lung_isolation("none")

    # Cardiac tamponade: pulsus paradoxus on circulation exam + effusion/RA-RV collapse/Doppler on bedside echo,
    # with PPV blunting noted when mechanically ventilated.
    tamp_spont = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=1), start=True)
    tamp_spont.start_tamponade(rate_ml_min=0.0, initial_volume_ml=230.0)
    advance_time(tamp_spont, 45.0, dt=0.5, monitors=False)
    tamp_circ = tamp_spont.perform_exam("circulation")
    assert "pulsus paradoxus" in tamp_circ.summary.lower()
    tamp_card = tamp_spont.perform_exam("cardiac")
    assert tamp_card.status == "critical"
    assert "pericardial effusion" in tamp_card.summary.lower()
    assert "rv early diastolic collapse" in tamp_card.summary.lower()
    assert "mitral inflow drop" in tamp_card.summary.lower()
    tamp_ppv = copy.deepcopy(steady_base)
    tamp_ppv.start_tamponade(rate_ml_min=0.0, initial_volume_ml=225.0)
    advance_time(tamp_ppv, 10.0, dt=0.5, monitors=False)
    assert "unreliable under ppv" in tamp_ppv.perform_exam("cardiac").summary.lower()

    # Pulmonary edema crackles and ARDS scenario crackles.
    eng.state.lung_water = 9.0
    assert "crackles" in eng.perform_exam("chest").summary.lower()
    eng.state.lung_water = 0.0
    vv = WebSession({"scenario_id": "vv_ecmo_ards"})
    assert "crackles" in vv.engine.perform_exam("chest").summary.lower()

    # Opioid rigidity surfaces rigid chest wall without MH masseter rigidity.
    op = copy.deepcopy(steady_base)
    op.give_drug_bolus("fentanyl", 1000.0)
    advance_time(op, 60.0, dt=1.0, monitors=False)
    assert op.state.opioid_rigidity >= 0.25
    assert "rigid chest wall" in op.perform_exam("chest").summary.lower()
    assert "masseter" not in op.perform_exam("circulation").summary.lower()

    # Surgical airway (eFONA) matches ETT for epigastric check and light-plane coughing.
    eng.set_airway_mode("FONA")
    assert "no epigastric sounds" in eng.perform_exam("chest").summary.lower()
    awake_fona = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    awake_fona.set_airway_mode("FONA")
    assert "bucking/coughing on surgical airway" in awake_fona.perform_exam("chest").summary.lower()

    # Full-flow CPB with ventilation paused is normal, while low CPB flow/sweep flags apnea.
    cpb = copy.deepcopy(steady_base)
    cpb.give_drug_bolus("heparin", 25000.0)
    cpb.start_cpb(blood_flow_l_min=4.8, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    cpb.set_vent_power(False)
    advance_time(cpb, 2.0, dt=0.5, monitors=False)
    cpb_ok = cpb.perform_exam("chest")
    assert cpb_ok.status == "normal"
    assert "ventilation paused on cpb" in cpb_ok.summary.lower()

    cpb.set_ecmo_flow(0.5)
    cpb.set_ecmo_sweep(0.0)
    advance_time(cpb, 2.0, dt=0.5, monitors=False)
    cpb_low = cpb.perform_exam("chest")
    assert cpb_low.status == "critical"
    assert "apneic" in cpb_low.summary.lower()


def test_circulation_exam_reflects_perfusion_rhythms_temperature_and_support(engine_factory, advance_time):
    """Circulation exam reflects arrest/CPR, rhythms and paced capture, shock phenotypes,
    patient-size CO indexing, temperature states, MH, and extracorporeal perfusion."""
    steady_base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)

    # Arrest pulse check & CPR.
    arr = copy.deepcopy(steady_base)
    arr.set_rhythm("VFIB")
    advance_time(arr, 2.0, dt=0.5, monitors=False)
    circ_vf = arr.perform_exam("circulation")
    assert circ_vf.status == "critical" and "no palpable" in circ_vf.summary.lower()
    arr.set_chest_compressions(True)
    advance_time(arr, 2.0, dt=0.5, monitors=False)
    assert "compression" in arr.perform_exam("circulation").summary.lower()

    # Arrhythmias and ventricularly paced AFib.
    rhythm_eng = copy.deepcopy(steady_base)
    rhythm_eng.set_rhythm("AFIB")
    advance_time(rhythm_eng, 2.0, dt=0.5, monitors=False)
    assert "irregularly irregular" in rhythm_eng.perform_exam("circulation").summary.lower()
    rhythm_eng.set_pacing(mode="vvi", route="epicardial", rate_bpm=140.0, output_ma=15.0)
    advance_time(rhythm_eng, 0.5, dt=0.5, monitors=False)
    assert rhythm_eng.hemo.state.paced_capture
    assert "irregularly irregular" not in rhythm_eng.perform_exam("circulation").summary.lower()
    rhythm_eng.set_pacing(mode="off")
    rhythm_eng.set_rhythm("SVT")
    advance_time(rhythm_eng, 2.0, dt=0.5, monitors=False)
    svt_circ = rhythm_eng.perform_exam("circulation")
    assert svt_circ.status == "caution" and "rapid" in svt_circ.summary.lower()

    # Anaphylaxis isolated vs anaphylaxis + hemorrhage avoids flushing + pale conflict.
    ana = copy.deepcopy(steady_base)
    ana.anaphylaxis.active = True
    ana.anaphylaxis.severity = 0.85
    circ_ana = ana.perform_exam("circulation")
    assert circ_ana.status == "critical" and "urticaria" in circ_ana.summary.lower()

    ana_hem = copy.deepcopy(steady_base)
    ana_hem.start_anaphylaxis()
    ana_hem.hemo.add_volume(-1500.0)
    advance_time(ana_hem, 60.0, dt=1.0, monitors=False)
    assert ana_hem.anaphylaxis.severity >= 0.25
    ana_hem_circ = ana_hem.perform_exam("circulation").summary.lower()
    assert "urticaria" in ana_hem_circ and "pale" in ana_hem_circ and "flushing" not in ana_hem_circ

    # Warm sepsis vs hemorrhage perfusion exam.
    sep = copy.deepcopy(steady_base)
    sep.sepsis.active = True
    sep.sepsis.severity = 0.80
    sep.state.svr = 9.0
    circ_sep = sep.perform_exam("circulation").summary.lower()
    assert "bounding" in circ_sep and "flash cap refill" in circ_sep

    hem = copy.deepcopy(steady_base)
    hem.state.blood_volume = 0.72 * hem.hemo.blood_volume_0
    hem.state.lap = 4.0
    hem.state.co = 2.8
    assert "cap refill >3 s" in hem.perform_exam("circulation").summary.lower()

    # CO indexing to small elderly body size avoids false delayed capillary refill.
    small = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=17),
        start=True, age=85, weight=50.0, height=155.0, sex="female",
    )
    small.state.map = 68.0
    assert small.state.co < 3.5
    small_circ = small.perform_exam("circulation").summary.lower()
    assert "warm" in small_circ and "cap refill >3 s" not in small_circ

    # Warm full-flow CPB reports warm nonpulsatile perfusion without delayed capillary refill.
    cpb = copy.deepcopy(steady_base)
    cpb.give_drug_bolus("heparin", 300.0 * cpb.patient.weight)
    cpb.start_cpb(blood_flow_l_min=4.8, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    advance_time(cpb, 15.0, dt=1.0, monitors=False)
    assert cpb.state.temp_c >= 35.5 and cpb.state.map >= 55.0
    cpb_circ = cpb.perform_exam("circulation").summary.lower()
    assert "warm" in cpb_circ and "nonpulsatile" in cpb_circ and "cap refill >3 s" not in cpb_circ

    # VA-ECMO VFIB + CPR reports compression pulse rather than normal native pulse.
    va = copy.deepcopy(steady_base)
    va.set_rhythm("VFIB")
    va.start_va_ecmo(blood_flow_l_min=3.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    va.set_chest_compressions(True)
    advance_time(va, 5.0, dt=0.5, monitors=False)
    va_circ = va.perform_exam("circulation")
    assert va_circ.status == "critical"
    assert "compression pulse" in va_circ.summary.lower()
    assert "strong, regular" not in va_circ.summary.lower()

    # Harlequin VA-ECMO, MH rigidity, and baseline TIVA scenarios.
    harl = WebSession({"scenario_id": "va_ecmo_harlequin"})
    circ_harl = harl.engine.perform_exam("circulation")
    assert circ_harl.status == "critical" and "differential cyanosis" in circ_harl.summary.lower()

    mh = WebSession({"scenario_id": "malignant_hyperthermia"})
    mh.engine.start()
    advance_time(mh.engine, 2.0, dt=1.0, monitors=False)
    circ_mh = mh.engine.perform_exam("circulation")
    assert circ_mh.status == "critical" and "rigidity" in circ_mh.summary.lower()

    o2 = WebSession({"scenario_id": "oxygen_supply_failure"})
    assert o2.engine.perform_exam("circulation").status == "normal"

    # Hypothermia cool/cold skin vs non-MH fever hot/febrile skin.
    cold = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=14), start=True, baseline_temp=33.0)
    cold_circ = cold.perform_exam("circulation").summary.lower()
    assert "warm" not in cold_circ and ("cold" in cold_circ or "cool" in cold_circ)

    feb = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=29), start=True, baseline_temp=39.6)
    feb_circ = feb.perform_exam("circulation")
    assert feb_circ.status != "normal"
    assert "febrile" in feb_circ.summary.lower() or "hot" in feb_circ.summary.lower()


def test_cardiac_exam_reflects_arrest_echo_rhythms_and_support(engine_factory, advance_time):
    """Cardiac exam reports arrest, arrhythmias and paced AFib, hypovolemia vs ischemia,
    VAE Doppler, PE TEE/TTE, VV-ECMO hypovolemia, multi-etiology arrest on CPB/VA-ECMO,
    and severe aortic stenosis / pulmonary hypertension murmurs and P2 accentuation."""
    steady_base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)

    # Arrest echo.
    vf = copy.deepcopy(steady_base)
    vf.set_rhythm("VFIB")
    advance_time(vf, 2.0, dt=0.5, monitors=False)
    card_vf = vf.perform_exam("cardiac")
    assert card_vf.status == "critical" and "fibrillatory" in card_vf.summary.lower()

    # AFib, paced AFib, and VTach.
    rhythm_eng = copy.deepcopy(steady_base)
    rhythm_eng.set_rhythm("AFIB")
    advance_time(rhythm_eng, 2.0, dt=0.5, monitors=False)
    assert "irregularly irregular" in rhythm_eng.perform_exam("cardiac").summary.lower()
    rhythm_eng.set_pacing(mode="vvi", route="epicardial", rate_bpm=140.0, output_ma=15.0)
    advance_time(rhythm_eng, 0.5, dt=0.5, monitors=False)
    assert "irregularly irregular" not in rhythm_eng.perform_exam("cardiac").summary.lower()
    rhythm_eng.set_pacing(mode="off")
    rhythm_eng.set_rhythm("VTACH")
    advance_time(rhythm_eng, 2.0, dt=0.5, monitors=False)
    vt_card = rhythm_eng.perform_exam("cardiac")
    assert vt_card.status == "critical" and "ventricular rhythm" in vt_card.summary.lower()

    # Hemorrhage underfilled LV vs hemorrhage + severe myocardial ischemia RWMA/depressed LV.
    hem = copy.deepcopy(steady_base)
    hem.state.blood_volume = 0.72 * hem.hemo.blood_volume_0
    hem.state.lap = 4.0
    hem.state.co = 2.8
    assert "underfilled" in hem.perform_exam("cardiac").summary.lower()

    isch = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=23),
        start=True,
        coronary_flow_reserve=1.0,
    )
    isch.hemo.add_volume(-1200.0)
    advance_time(isch, 5.0, dt=1.0, monitors=False)
    isch.state.myocardial_ischemia = 0.75
    isch_card = isch.perform_exam("cardiac").summary.lower()
    assert "hyperdynamic" not in isch_card
    assert "rwma" in isch_card or "depressed" in isch_card

    # VV-ECMO hypovolemia still reports underfilled ventricles.
    vv = copy.deepcopy(steady_base)
    vv.start_vv_ecmo(blood_flow_l_min=3.5, sweep_gas_l_min=3.0, prime_volume_ml=1200.0)
    vv.hemo.add_volume(-1100.0)
    advance_time(vv, 10.0, dt=1.0, monitors=False)
    assert "underfilled" in vv.perform_exam("cardiac").summary.lower()

    # VAE Doppler/TEE and massive PE RV strain (TEE intubated vs TTE on mask).
    vae = copy.deepcopy(steady_base)
    vae.start_venous_air_embolism(rate_ml_min=95.0, initial_bolus_ml=60.0)
    advance_time(vae, 4.0, dt=1.0, monitors=False)
    card_vae = vae.perform_exam("cardiac")
    assert card_vae.status == "critical" and "doppler" in card_vae.summary.lower()

    pe = copy.deepcopy(steady_base)
    pe.start_pulmonary_embolism(obstruction=0.62)
    advance_time(pe, 30.0, dt=2.0, monitors=False)
    card_pe = pe.perform_exam("cardiac")
    assert card_pe.status == "critical"
    assert "rv dilation" in card_pe.summary.lower() and "(tee)" in card_pe.summary.lower()
    pe.set_airway_mode("Mask")
    assert "(tte)" in pe.perform_exam("cardiac").summary.lower()

    # Multi-etiology arrest never masked by VAE, unclamped CPB, or VA-ECMO + CPR.
    vae_vf = copy.deepcopy(steady_base)
    vae_vf.start_venous_air_embolism(rate_ml_min=10.0, initial_bolus_ml=5.0)
    vae_vf.set_rhythm("VFIB")
    advance_time(vae_vf, 16.0, dt=1.0, monitors=False)
    vae_vf_card = vae_vf.perform_exam("cardiac")
    assert vae_vf_card.status == "critical"
    assert "fibrillat" in vae_vf_card.summary.lower() or "no forward" in vae_vf_card.summary.lower()

    cpb_vf = copy.deepcopy(steady_base)
    cpb_vf.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    cpb_vf.set_rhythm("VFIB")
    advance_time(cpb_vf, 16.0, dt=1.0, monitors=False)
    cpb_vf_card = cpb_vf.perform_exam("cardiac")
    assert cpb_vf_card.status == "critical"
    assert "fibrillat" in cpb_vf_card.summary.lower() or "no forward" in cpb_vf_card.summary.lower()

    va_cpr = copy.deepcopy(steady_base)
    va_cpr.set_rhythm("VFIB")
    va_cpr.start_va_ecmo(blood_flow_l_min=3.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    va_cpr.set_chest_compressions(True)
    advance_time(va_cpr, 5.0, dt=0.5, monitors=False)
    va_card = va_cpr.perform_exam("cardiac")
    assert va_card.status == "critical"
    assert "fibrillat" in va_card.summary.lower()
    assert "aortic valve closed" in va_card.summary.lower()
    assert "aortic valve opening" not in va_card.summary.lower()

    # Severe AS and chronic PH bedside exam findings.
    as_eng = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=31), start=True, aortic_stenosis=True)
    as_card = as_eng.perform_exam("cardiac").summary.lower()
    as_circ = as_eng.perform_exam("circulation").summary.lower()
    assert "rusb" in as_card and "calcified restricted aortic valve" in as_card
    assert "pulsus parvus et tardus" in as_circ

    ph_eng = engine_factory(
        config=SimulationConfig(mode="awake", dt=0.5, rng_seed=32), start=True, pulmonary_hypertension=True,
    )
    ph_card = ph_eng.perform_exam("cardiac").summary.lower()
    assert "loud p2" in ph_card and "d-shaped" in ph_card and "mpap" in ph_card


def test_neuraxial_exam_flags_ga_and_nmb_masking(engine_factory, advance_time):
    """Neuraxial exam reports untestable status under GA and flags awake NMB paralysis instead of Bromage 0."""
    ga = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    assert "not testable under general anesthesia" in ga.perform_exam("neuraxial").summary.lower()

    par = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=27), start=True)
    par.give_drug_bolus("roc", 50.0)
    advance_time(par, 90.0, dt=2.0, monitors=False)
    par_nx = par.perform_exam("neuraxial").summary.lower()
    assert "bromage 0" not in par_nx
    assert "neuromuscular" in par_nx or "paraly" in par_nx


def test_web_session_patient_exam_command_info_and_debrief_timeline(advance_time):
    sess = WebSession({"scenario_id": "high_spinal", "practice_mode": "independent"})
    assert sess.case_run is not None
    sess.engine.start()
    for _ in range(35):
        sess.case_run.before_step()
        advance_time(sess.engine, 2.0, dt=2.0, monitors=False)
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


def test_exam_obstruction_effort_stage2_bucking_anaphylaxis_ptx_and_functional_sao2(
    engine_factory, advance_time,
):
    """Complete obstruction with effort does not report Apneic, Stage II ETT bucking is reported,
    cardiac exam detects anaphylaxis vasoplegia and 6-10 mmHg tension PTX, normoxic anemic MetHb
    uses functional SaO2 without false central cyanosis, and transient adenosine AV pause reports
    as an adenosine pause rather than EMD or cardiac arrest."""
    from anasim.core.projection import loss_of_response

    steady_base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=77), start=True)

    # 1. 100% upper airway obstruction with spontaneous effort does not report "Apneic".
    obs = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=76), start=True)
    obs.set_airway_mode("Mask")
    obs.set_airway_obstruction(1.0)
    advance_time(obs, 3.0, dt=0.5, monitors=False)
    obs_chest = obs.perform_exam("chest")
    assert obs_chest.status == "critical"
    assert "apneic" not in obs_chest.summary.lower()
    assert "paradoxical effort" in obs_chest.summary.lower()

    # 2. Active Stage II ETT bucking (_ett_bucking >= 0.10 with loc >= 0.35) is reported instead of normal.
    buck = copy.deepcopy(steady_base)
    buck._ett_bucking = 0.25
    assert loss_of_response(buck) >= 0.35
    buck_chest = buck.perform_exam("chest")
    assert buck_chest.status == "caution"
    assert "bucking" in buck_chest.summary.lower()

    # 3. Cardiac exam detects non-septic vasoplegia (anaphylaxis) and tension PTX at 6 <= pleural_pressure_mmhg < 10 mmHg.
    ana = copy.deepcopy(steady_base)
    ana.start_anaphylaxis()
    advance_time(ana, 80.0, dt=2.0, monitors=False)
    assert ana.sepsis.severity == 0.0 and ana.anaphylaxis.severity >= 0.25
    assert (ana.state.svr / max(1.0, ana.hemo.base_tpr * 1000.0)) < 0.72
    ana_card = ana.perform_exam("cardiac")
    assert ana_card.status != "normal"
    assert "vasopleg" in ana_card.summary.lower()

    ptx = copy.deepcopy(steady_base)
    ptx.start_pneumothorax(severity=1.0, initial_volume_l=1.4)
    assert 6.0 <= ptx.pneumothorax.pleural_pressure_mmhg < 10.0
    ptx_card = ptx.perform_exam("cardiac")
    assert ptx_card.status == "critical"
    assert "compressed, underfilled ventricles" in ptx_card.summary.lower()
    assert "mediastinal shift" not in ptx_card.summary.lower()

    # 4. Normoxic anemic MetHb (MetHb < 1.5 g/dL, raw fractional SaO2 < 88%, functional SaO2 ~ 99%)
    # does not falsely report central cyanosis.
    methb = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=80), start=True, baseline_hb=7.0,
    )
    methb.trigger_methemoglobinemia("benzocaine", initial_fraction=0.18)
    advance_time(methb, 2.0, dt=0.5, monitors=False)
    assert methb.state.hb_g_dl < 10.0
    assert methb.state.hb_g_dl * methb.state.methb_pct / 100.0 < 1.5
    assert methb.state.sao2 < 88.0
    circ = methb.perform_exam("circulation")
    assert "central cyanosis" not in circ.summary.lower()
    assert "slate-gray cyanosis" not in circ.summary.lower()

    # 5. Transient adenosine AV pause is reported as adenosine pause rather than EMD or cardiac arrest.
    ad = copy.deepcopy(steady_base)
    ad.give_drug_bolus("fentanyl", 250.0)
    advance_time(ad, 10.0, dt=0.5, monitors=False)
    ad.give_drug_bolus("adenosine", 6.0)
    saw_pause = False
    for _ in range(120):
        advance_time(ad, 0.25, dt=0.25, monitors=False)
        if ad.state.hr == 0.0 and not ad.state.cardiac_arrest:
            card = ad.perform_exam("cardiac")
            neuro = ad.perform_exam("neuro")
            nx = ad.perform_exam("neuraxial")
            circ_ad = ad.perform_exam("circulation")
            assert "adenosine pause" in card.summary.lower()
            assert "electromechanical dissociation" not in card.summary.lower()
            assert "no spontaneous circulation" not in neuro.summary.lower()
            assert "pinpoint pupils" in neuro.summary.lower()
            assert "cardiac arrest" not in nx.summary.lower()
            assert circ_ad.status == "caution" and "transient av block" in circ_ad.summary.lower()
            saw_pause = True
            break
    assert saw_pause


def test_exam_covers_hfref_copd_hfpef_hemorrhage_iap_ph_pe_bronch_ptx_olv_hypo_and_vvi(
    engine_factory, advance_time,
):
    """Bedside exam reports compensated HFrEF, severe COPD baseline, HFpEF hemorrhage relative to
    resting LAP, high-IAP IVC compression, non-duplicated PH+PE RV strain, co-existing bronchospasm
    with mild PTX/upper obstruction, intentional OLV lung pulse, GA hypoglycemia diaphoresis, and
    VVI AV dissociation."""
    # 1. Baseline HFrEF & severe COPD.
    hf_copd = engine_factory(
        config=SimulationConfig(mode="awake", dt=0.5, rng_seed=81),
        start=True, heart_failure="hfref", copd_severity=0.7,
    )
    assert "reduced ef" in hf_copd.perform_exam("cardiac").summary.lower()
    assert "prolonged expiratory" in hf_copd.perform_exam("chest").summary.lower()

    # 2. HFpEF hemorrhage detects underfilled LV relative to elevated resting LAP.
    hfpef = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=82),
        start=True, heart_failure="hfpef",
    )
    hfpef.state.blood_volume = 0.78 * hfpef.hemo.blood_volume_0
    hfpef.state.lap = hfpef.hemo.resting_lap_mmhg - 3.0
    assert hfpef.state.lap > 7.5
    assert "underfilled" in hfpef.perform_exam("cardiac").summary.lower()

    # 3. High-IAP pneumoperitoneum low CO reports compressed IVC / reduced venous return.
    pneumo = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=83), start=True)
    pneumo.pneumoperitoneum.iap_mmhg = 16.0
    pneumo.state.co = 0.65 * pneumo.hemo.base_co_l_min
    assert "elevated iap" in pneumo.perform_exam("cardiac").summary.lower()

    # 4. PH + PE does not emit duplicate "RV dilation/hypokinesis" clauses.
    ph_pe = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=84),
        start=True, pulmonary_hypertension=True,
    )
    ph_pe.start_pulmonary_embolism(obstruction=0.60)
    advance_time(ph_pe, 35.0, dt=1.0, monitors=False)
    ph_pe_card = ph_pe.perform_exam("cardiac").summary.lower()
    assert ph_pe_card.count("rv dilation/hypokinesis") == 1
    assert "mpap" in ph_pe_card

    # 5. Bronchospasm + mild PTX + upper-airway obstruction co-report, and intentional OLV shows lung pulse.
    combo = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=85), start=True)
    combo.set_airway_mode("Mask")
    combo.set_bronchospasm(0.35)
    combo.set_airway_obstruction(0.45)
    combo.start_pneumothorax(severity=0.4, initial_volume_l=0.45)
    combo_chest = combo.perform_exam("chest").summary.lower()
    assert "wheezing" in combo_chest and "pneumothorax" in combo_chest and "obstructed upper airway" in combo_chest

    olv = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=86), start=True)
    olv.set_lung_isolation("dlt_left", isolated_lung="right")
    assert "lung pulse" in olv.perform_exam("cardiac").summary.lower()

    # 6. Hypoglycemia diaphoresis under GA and VVI AV dissociation on cardiac exam.
    ga_hypo = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=87), start=True)
    ga_hypo.glucose.state.hypoglycemic_epi_ng_ml = 0.45
    assert "diaphoretic" in ga_hypo.perform_exam("circulation").summary.lower()
    ga_hypo.set_rhythm("SINUS_BRADY")
    ga_hypo.set_pacing(mode="vvi", route="epicardial", rate_bpm=85.0, output_ma=15.0)
    advance_time(ga_hypo, 1.0, dt=0.5, monitors=False)
    assert "av dissociation" in ga_hypo.perform_exam("cardiac").summary.lower()


def test_exam_cpb_vasoplegia_and_resting_hfpef(engine_factory, advance_time):
    """Full CPB with drained PE is not labeled EMD or acute RV dilation, CPB vasoplegia reports
    poor perfusion, and resting euvolemic HFpEF stays normal."""
    # 1. Full CPB and drained PE do not report EMD or acute RV dilation.
    cpb = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=91), start=True)
    cpb.give_drug_bolus("heparin", 25000.0)
    advance_time(cpb, 1.0, dt=0.5, monitors=False)
    cpb.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0)
    cpb.start_pulmonary_embolism(obstruction=0.60)
    advance_time(cpb, 5.0, dt=0.5, monitors=False)
    card_cpb = cpb.perform_exam("cardiac")
    assert card_cpb.status == "normal"
    assert "decompressed beating ventricles" in card_cpb.summary.lower()
    assert "rv dilation" not in card_cpb.summary.lower()

    # 2. CPB vasoplegic shock reports vasodilated poor perfusion instead of normal cap refill.
    cpb.extracorporeal.state.post_cpb_vasoplegia = 0.95
    cpb.hemo.anaphylaxis_severity = 0.85
    cpb.hemo.invalidate_state_cache()
    advance_time(cpb, 2.0, dt=0.5, monitors=False)
    assert cpb.state.map < 55.0
    circ_cpb = cpb.perform_exam("circulation")
    assert "poor perfusion" in circ_cpb.summary.lower()

    # 3. Resting euvolemic HFpEF cardiac exam stays normal (baseline-normalized LAP).
    hfpef = engine_factory(
        config=SimulationConfig(mode="awake", dt=0.5, rng_seed=92), start=True, heart_failure="hfpef",
    )
    advance_time(hfpef, 5.0, dt=0.5, monitors=False)
    assert hfpef.perform_exam("cardiac").status == "normal"
