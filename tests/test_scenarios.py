import copy
import json
import math
import re
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from anasim.core.clinical_actions import check_airway_removal
from anasim.core.enums import RhythmType
from anasim.core.state import AirwayType, SimulationConfig
from anasim.monitors.neuromuscular import TwitchReading
from anasim.scenarios import (
    SCENARIO_REGISTRY,
    create_anaphylaxis_scenario,
    create_cardiac_arrest,
    create_emergence,
    create_hemorrhage_response,
    create_induction_balanced,
    create_malignant_hyperthermia,
    create_oxygen_supply_failure,
    create_sepsis_response,
)
from anasim.scenarios.base import (
    CrisisStartMAP,
    format_unmet_float,
    format_unmet_int,
    neuromuscular_response,
    require_crisis_resolved_with_map,
    require_hypotension_or_treatment,
    require_map_at_least,
    require_oxygen_flow,
    require_tracheal_ventilation,
    require_vasopressor_if_hypotensive,
)
from anasim.scenarios.emergence import _require_normocapnia
from anasim.scenarios.hemorrhage import _require_volume_replacement
from anasim.scenarios.last_crisis import (
    _contraindicated_drugs_avoided,
    create_last_crisis,
)
from anasim.scenarios.malignant_hyperthermia import (
    _require_controlled,
    _require_etco2_normal,
)
from anasim.scenarios.neuraxial import _fluid_given, _vasoactive_given
from anasim.web import WebSession

# Browser commands for each objective; TCI targets become manual rates when disabled.
SCENARIO_WALKTHROUGHS: dict[str, dict[str, list[tuple[str, dict[str, Any]]]]] = {
    "malignant_hyperthermia": {
        "STOP_TRIGGERS": [
            ("vaporizer", {"percent": 0}),
            ("fgf", {"o2": 10, "air": 0, "n2o": 0}),
            ("vent", {"rr": 28}),
            ("drug_rate", {"key": "propofol", "rate": 120}),
        ],
        "DANTROLENE": [("drug_bolus", {"key": "dantrolene", "amount": 175})],
        "STABILIZE": [
            ("bair_hugger", {"target_c": 0}),
            ("vent", {"rr": 12}),
        ],
    },
    "hemorrhage_response": {
        "GIVE_FLUIDS": [("fluid", {"kind": "crystalloid", "volume_ml": 1000})],
        "START_VASOPRESSOR": [("drug_rate", {"key": "nore", "rate": 12})],
        "STOP_BLEEDING": [("case_action", {"action": "hemostasis"})],
    },
    "sepsis_response": {
        "GIVE_FLUIDS": [("fluid", {"kind": "crystalloid", "volume_ml": 1000})],
        "START_VASOPRESSOR": [("drug_rate", {"key": "nore", "rate": 15})],
        "SOURCE_CONTROL": [("case_action", {"action": "source_control"})],
    },
    "anaphylaxis_response": {
        "EPINEPHRINE": [
            ("drug_bolus", {"key": "epi", "amount": 100}),
            ("fgf", {"o2": 10, "air": 0, "n2o": 0}),
        ],
        "FLUIDS": [("fluid", {"kind": "crystalloid", "volume_ml": 1000})],
        "STABILIZE": [
            ("case_action", {"action": "stop_trigger"}),
            ("drug_rate", {"key": "epi", "rate": 6}),
        ],
    },
    "induction_tiva": {
        "APPLY_MASK": [("airway", {"mode": "Mask"})],
        "SET_FGF_PREOX": [("fgf", {"o2": 10, "air": 0, "n2o": 0})],
        "START_ANALGESIA": [("drug_target", {"key": "remi", "target": 4})],
        "INDUCE": [
            ("drug_bolus", {"key": "propofol", "amount": 175}),
            ("drug_target", {"key": "propofol", "target": 4}),
        ],
        "MASK_VENTILATE": [("apl", {"cmh2o": 20}), ("bag_mask", {"active": True})],
        "GIVE_NMB": [("drug_bolus", {"key": "roc", "amount": 50})],
        "INTUBATE": [("airway", {"mode": "ETT"})],
        "CONFIRM_ETT": [("vent_power", {"on": True})],
        "MAINTENANCE": [
            ("fgf", {"o2": 1, "air": 1, "n2o": 0}),
            ("drug_target", {"key": "propofol", "target": 3}),
            ("drug_bolus", {"key": "phenyl", "amount": 100}),
            ("drug_rate", {"key": "nore", "rate": 6}),
        ],
    },
    "induction_balanced": {
        "APPLY_MASK": [("airway", {"mode": "Mask"})],
        "SET_FGF_PREOX": [("fgf", {"o2": 10, "air": 0, "n2o": 0})],
        "GIVE_OPIOID": [("drug_bolus", {"key": "fentanyl", "amount": 100})],
        "INDUCE": [("drug_bolus", {"key": "propofol", "amount": 150})],
        "MASK_VENTILATE": [("apl", {"cmh2o": 20}), ("bag_mask", {"active": True})],
        "GIVE_NMB": [("drug_bolus", {"key": "roc", "amount": 50})],
        "START_SEVO": [("vaporizer", {"percent": 3})],
        "INTUBATE": [("airway", {"mode": "ETT"})],
        "CONFIRM_ETT": [("vent_power", {"on": True})],
        "MAINTENANCE": [
            ("vaporizer", {"percent": 1.6}),
            ("fgf", {"o2": 1, "air": 1, "n2o": 0}),
            # Unstimulated sevoflurane before incision needs pressor support.
            ("drug_rate", {"key": "phenyl", "rate": 40}),
        ],
    },
    "emergence_tiva": {
        "ASSESS_BLOCK": [("sugammadex", {"mg_per_kg": 2})],
        "STOP_AGENTS": [
            ("drug_rate", {"key": "propofol", "rate": 0}),
            ("drug_rate", {"key": "remi", "rate": 0}),
            ("fgf", {"o2": 10, "air": 0, "n2o": 0}),
        ],
        "EXTUBATION_READINESS": [("vent_power", {"on": False})],
        "EXTUBATE": [("airway", {"mode": "Mask"})],
        "RECOVERY": [("fgf", {"o2": 5, "air": 0, "n2o": 0})],
    },
    "emergence_balanced": {
        "ASSESS_BLOCK": [("sugammadex", {"mg_per_kg": 2})],
        "STOP_AGENTS": [
            ("vaporizer", {"percent": 0}),
            ("fgf", {"o2": 10, "air": 0, "n2o": 0}),
        ],
        "EXTUBATION_READINESS": [("vent_power", {"on": False})],
        "EXTUBATE": [("airway", {"mode": "Mask"})],
        "RECOVERY": [("fgf", {"o2": 5, "air": 0, "n2o": 0})],
    },
    "cardiac_arrest": {
        "START_COMPRESSIONS": [
            ("compressions", {"active": True}),
            ("drug_rate", {"key": "propofol", "rate": 0}),
            ("drug_rate", {"key": "remi", "rate": 0}),
            ("fgf", {"o2": 10, "air": 0, "n2o": 0}),
        ],
        "DEFIBRILLATE": [("shock", {"synchronized": False})],
        "CONTINUE_CYCLES": [
            ("shock", {"synchronized": False}),
            ("drug_bolus", {"key": "epi", "amount": 1000}),
            ("shock", {"synchronized": False}),
        ],
        "POST_ARREST": [("compressions", {"active": False})],
    },
    "oxygen_supply_failure": {
        "CONNECT_BACKUP_OXYGEN": [
            ("case_action", {"action": "backup_oxygen"}),
            ("fgf", {"o2": 2, "air": 0, "n2o": 0}),
        ],
    },
    "vv_ecmo_ards": {
        "INITIATE_VV_ECMO": [
            ("extracorporeal_start", {"mode": "vv_ecmo", "blood_flow": 4.5, "sweep_gas": 4.0, "sweep_fio2": 1.0}),
        ],
        "STABILIZE_VV_ECMO": [
            ("vent", {"rr": 10, "tv": 280, "peep": 10}),
            ("extracorporeal_settings", {"blood_flow": 4.5, "sweep_gas": 5.5}),
            ("drug_rate", {"key": "nore", "rate": 6}),
        ],
        "CONFIRM_VV_ABG": [
            ("blood_gas", {}),
        ],
    },
    "va_ecmo_harlequin": {
        "CONFIRM_HARLEQUIN": [
            ("blood_gas", {"site": "right_radial"}),
            ("blood_gas", {"site": "femoral"}),
        ],
        "CORRECT_HARLEQUIN": [
            ("fgf", {"o2": 10, "air": 0, "n2o": 0}),
            ("vent", {"rr": 14, "tv": 460, "peep": 12}),
            ("extracorporeal_settings", {"blood_flow": 5.0}),
        ],
    },
    "cpb_weaning": {
        "REWARM_AND_UNCLAMP": [
            ("extracorporeal_settings", {"heater_cooler_on": True, "water_target_c": 37.0, "cross_clamp": False}),
        ],
        "VENTILATE_AND_FILL": [
            ("fgf", {"o2": 10, "air": 0, "n2o": 0}),
            ("vent_power", {"on": True}),
            ("extracorporeal_settings", {"blood_flow": 2.0, "venous_clamp": 0}),
            ("drug_rate", {"key": "nore", "rate": 6}),
        ],
        "SEPARATE_FROM_CPB": [
            ("extracorporeal_settings", {"bypass_alarm_mode": False}),
            ("extracorporeal_stop", {"reinfuse": False}),
        ],
    },
    "protamine_reversal": {
        "MEASURE_PRE_ACT": [
            ("act", {}),
        ],
        "REVERSE_HEPARIN": [
            ("drug_rate", {"key": "protamine", "rate": 22}),
            ("drug_rate", {"key": "nore", "rate": 5}),
        ],
        "CONFIRM_REVERSAL_ACT": [
            ("drug_rate", {"key": "protamine", "rate": 0}),
            ("act", {}),
        ],
    },
    "failed_laryngoscopy": {
        "ATTEMPT_DL": [
            ("airway", {"mode": "ETT", "technique": "dl"}),
        ],
        "OPTIMIZE_MASK_OXYGENATION": [
            ("oral_airway", {"placed": True}),
            ("two_hand_mask", {"active": True}),
            ("fgf", {"o2": 10, "air": 0, "n2o": 0}),
        ],
        "ALTERNATE_AIRWAY": [
            ("airway", {"mode": "ETT", "technique": "vl_bougie"}),
        ],
        "CONFIRM_VENTILATION": [
            ("vent_power", {"on": True}),
        ],
    },
    "esophageal_intubation": {
        "REMOVE_TUBE": [
            ("airway", {"mode": "Mask"}),
        ],
        "REOXYGENATE": [
            ("fgf", {"o2": 10, "air": 0, "n2o": 0}),
            ("apl", {"cmh2o": 20}),
            ("bag_mask", {"active": True}),
        ],
        "REINTUBATE": [
            ("airway", {"mode": "ETT", "technique": "vl"}),
            ("vent_power", {"on": True}),
        ],
        "CONFIRM_CAPNO": [],
    },
    "right_mainstem_intubation": {
        "INCREASE_O2_EXAM": [
            ("patient_exam", {"domain": "chest"}),
            ("fgf", {"o2": 8, "air": 0, "n2o": 0}),
        ],
        "REPOSITION_ETT": [
            ("reposition_ett", {}),
        ],
        "CONFIRM_BILATERAL": [],
    },
    "olv_hypoxemia": {
        "OLV_FIO2_100": [
            ("fgf", {"o2": 8, "air": 0, "n2o": 0}),
        ],
        "OPTIMIZE_PEEP_AND_HPV": [
            ("vent", {"peep": 8}),
            ("vaporizer", {"percent": 0}),
            ("drug_rate", {"key": "propofol", "rate": 100}),
        ],
        "APPLY_NONDEP_CPAP": [
            ("reinflate_nondependent", {}),
            ("nondependent_cpap", {"cmh2o": 5}),
        ],
        "CONFIRM_OLV_OXYGENATION": [],
    },
    "tension_pneumothorax": {
        "STOP_N2O_100_O2": [
            ("fgf", {"o2": 10, "air": 0, "n2o": 0}),
        ],
        "DECOMPRESS_PTX": [
            ("chest_decompress", {}),
        ],
        "STABILIZE_PTX": [
            ("fluid", {"kind": "crystalloid", "volume_ml": 500}),
        ],
    },
    "venous_air_embolism": {
        "O2_100_VAE": [
            ("fgf", {"o2": 10, "air": 0, "n2o": 0}),
        ],
        "STOP_ENTRAINMENT": [
            ("case_action", {"action": "flood_field_lower_head"}),
        ],
        "ASPIRATE_CVC": [
            ("vae_aspirate", {}),
        ],
        "STABILIZE_VAE": [
            ("drug_rate", {"key": "nore", "rate": 6}),
        ],
    },
    "pulmonary_embolism": {
        "FIO2_100_PE": [
            ("fgf", {"o2": 10, "air": 0, "n2o": 0}),
        ],
        "SUPPORT_RV": [
            ("drug_rate", {"key": "nore", "rate": 10}),
        ],
        "ANTICOAG_LYSIS": [
            ("drug_bolus", {"key": "heparin", "amount": 5600}),
            ("pe_thrombolysis", {}),
        ],
        "STABILIZE_PE": [],
    },
    "cardiac_tamponade": {
        "ECHO_DIAGNOSE": [
            ("patient_exam", {"domain": "cardiac"}),
        ],
        "BRIDGE_SPONTANEOUS": [
            ("fluid", {"kind": "crystalloid", "volume_ml": 250}),
            ("drug_bolus", {"key": "ketamine", "amount": 50}),
        ],
        "DRAIN_PERICARDIUM": [
            ("pericardiocentesis", {}),
        ],
        "STABILIZE_POST_DRAIN": [],
    },
    "high_spinal": {
        "FLUID_O2": [
            ("airway", {"mode": "Mask"}),
            ("fgf", {"o2": 10, "air": 0, "n2o": 0}),
            ("fluid", {"kind": "crystalloid", "volume_ml": 1000}),
        ],
        "VASOACTIVE": [
            ("drug_bolus", {"key": "atropine", "amount": 1.0}),
            ("drug_bolus", {"key": "ephedrine", "amount": 25.0}),
            ("drug_rate", {"key": "nore", "rate": 10}),
        ],
        "ASSIST_VENTILATION": [
            ("bag_mask", {"active": True}),
        ],
        "SECURE_AIRWAY": [
            ("airway", {"mode": "ETT"}),
            ("vent_power", {"on": True}),
        ],
        "STABILIZE_SPINAL": [],
    },
    "last_crisis": {
        "SEIZURE_O2": [
            ("drug_bolus", {"key": "midazolam", "amount": 5.0}),
            ("airway", {"mode": "Mask"}),
            ("fgf", {"o2": 10, "air": 0, "n2o": 0}),
        ],
        "LIPID_RESCUE": [
            ("fluid", {"kind": "lipid", "volume_ml": 100.0}),
            ("lipid_rate", {"ml_min": 15.0}),
        ],
        "AIRWAY_VENT": [
            ("bag_mask", {"active": True}),
            ("sodium_bicarbonate", {"meq": 50.0}),
            ("drug_bolus", {"key": "epi", "amount": 50.0}),
        ],
        "STABILIZE_LAST": [],
    },
}

# Scenarios that neither initialize TCI infusions nor alter instructions with tci_enabled=True.
NON_TCI_SCENARIOS = frozenset({
    "induction_balanced",
    "emergence_balanced",
    "malignant_hyperthermia",
    "right_mainstem_intubation",
    "olv_hypoxemia",
    "tension_pneumothorax",
    "venous_air_embolism",
    "cardiac_tamponade",
    "high_spinal",
    "last_crisis",
})

GUIDED_CASES = [
    pytest.param(spec, tci_enabled, id=f"{'tci' if tci_enabled else 'manual'}-{spec.id}")
    for tci_enabled in (False, True)
    for spec in SCENARIO_REGISTRY
    if not tci_enabled or spec.id not in NON_TCI_SCENARIOS
]


def _step(scenario, step_id):
    return next(step for step in scenario.steps if step.id == step_id)


def _early_extubation(engine):
    """Set awake, breathing, reversed state so individual extubation gates can be toggled."""
    engine.state.display_bis = 90.0
    engine.resp.state.rr = engine.state.rr = 12.0
    engine.resp.state.vt = engine.state.vt = 500.0
    engine.resp.state.apnea = False
    engine.state.tof = engine.state.twitch = 100.0
    engine.state.display_spo2 = 98.0
    engine.state.spo2_signal_valid = True
    engine.set_vent_power(False)
    engine.set_airway_mode("Mask")
    engine.vent.monitors.rr_total = 12.0
    engine.vent.monitors.tv_exp = 500.0
    engine.vent.monitors.mv_exp = 6.0
    engine.state.rr = 12.0
    engine.state.vt = 500.0
    engine.state.mv = 6.0
    engine.nmb.reading = TwitchReading(
        engine.state.time, "tof", (1.0, 1.0, 1.0, 1.0), 4, 100.0, 100.0, False,
    )


@pytest.mark.parametrize(("spec", "tci_enabled"), GUIDED_CASES)
def test_guided_scenario_completes_through_browser_commands(spec, tci_enabled):
    """Every guided objective remains reachable through the browser protocol."""
    session = WebSession({"scenario_id": spec.id, "tci_enabled": tci_enabled})
    if spec.id in ("failed_laryngoscopy", "esophageal_intubation") and tci_enabled:
        assert session.engine.tci["propofol"].target > 0.0
        assert session.engine.state.propofol_ce > 1.5
    session.engine.config.dt = 0.5
    # Deterministic RNGs so guided walkthroughs (shocks and spontaneous arrhythmias) are reproducible.
    session.engine._shock_rng = np.random.default_rng(0)
    session.engine.arrhythmias.rng = np.random.default_rng(0)
    info = json.loads(session.info())
    session.command("run", '{"running": true}')
    session.command("speed", '{"value": 25}')
    pending = dict(SCENARIO_WALKTHROUGHS[spec.id])
    samples = 0
    snap = json.loads(session.advance(0.0))
    assert session.engine.disturbance_active is spec.surgery
    if spec.surgery:
        assert session.engine.state.map > 65.0

    # Continue does nothing until the current objective is met.
    if not snap["scenario"]["met"]:
        session.command("scenario_next")
        assert json.loads(session.advance(0.0))["scenario"]["id"] == snap["scenario"]["id"]

    seen = set()
    while not snap["scenario"]["complete"]:
        step = snap["scenario"]
        if step["id"] not in seen:
            seen.add(step["id"])
            assert not (step["id"] == "RECOGNIZE_SHOCK" and step["met"])
        if spec.id == "induction_tiva":
            uses_tci_guidance = tci_enabled and step["id"] in {"START_ANALGESIA", "INDUCE"}
            assert ("TCI" in step["instruction"]) is uses_tci_guidance
            if not tci_enabled:
                assert "mcg/mL" not in step["instruction"] and "ng/mL" not in step["instruction"]
        ran_cmd = False
        for name, args in pending.pop(step["id"], []):
            ran_cmd = True
            if name == "shock":
                session.command("charge_defibrillator")
                session.command("speed", '{"value": 10}')
                for _ in range(3):
                    charged = json.loads(session.advance(0.2))
                    samples += len(charged["waves"]["ecg"])
                session.command("speed", '{"value": 25}')
            if spec.id == "induction_tiva" and tci_enabled and name == "drug_bolus" and args["key"] == "propofol":
                continue  # TCI provides induction loading automatically.
            if name == "drug_target" and not tci_enabled:
                name = "drug_rate"
                key = args["key"]
                args = {"key": key, "rate": {"propofol": (100 if step["id"] == "MAINTENANCE" else 150), "remi": 0.2}[key]}
            session.command(name, json.dumps(args))
        met = json.loads(session.advance(0.0))["scenario"]["met"] if ran_cmd else step["met"]
        if met:
            session.command("scenario_next")
            snap = json.loads(session.advance(0.0))
        else:
            assert snap["time"] < 1800, f"{spec.id}/{step['id']} unreachable: {step['status']}"
            snap = json.loads(session.advance(0.2))
            samples += len(snap["waves"]["ecg"])

    assert not pending
    assert [o["id"] for o in snap["scenario"]["debrief"]["outcomes"] if not o["achieved"]] == []
    assert samples == round(snap["time"] / info["sample_interval"])
    if spec.id == "induction_tiva":
        controls = snap["controls"]
        assert controls["airway"] == "ETT" and not controls["bag_mask"] and controls["vent"]["on"]
        assert snap["vitals"]["etco2"] > 25
        for key in ("propofol", "remi"):
            assert controls["drugs"][key]["is_tci"] is tci_enabled
            assert controls["drugs"][key]["rate"] > 0 or controls["drugs"][key]["target"] > 0
        assert snap["vitals"]["bis"] < 60
        assert session.engine.state.tof < 25


@pytest.mark.parametrize("assisted", [False, True], ids=["tidal-breathing", "assisted-shallow-breathing"])
def test_preoxygenation_waits_for_lung_washin(engine_factory, advance_time, assisted):
    spec = next(spec for spec in SCENARIO_REGISTRY if spec.id == "induction_tiva")
    step = _step(spec.builder(), "PREOXYGENATE")
    patient = dict(age=70, baseline_rr=24, baseline_vt=250) if assisted else {}
    engine = engine_factory(start=True, **patient)
    engine.set_airway_mode("Mask")
    engine.set_fgf(10.0, 0.0)
    advance_time(engine, 60.0, dt=2.0, monitors=False)
    assert not step.check_requirements(engine)[0]
    advance_time(engine, 60.0, dt=2.0, monitors=False)
    if assisted:
        # Rapid shallow breaths mostly move dead space; high FiO2 alone is not preoxygenation.
        assert engine.state.fio2 > 0.95
        assert not step.check_requirements(engine)[0]
        engine.set_vent_settings(rr=16, vt=0.5, peep=5, ie="1:2", mode="VCV")
        engine.set_vent_power(True)
        advance_time(engine, 180.0, dt=1.0, monitors=False)
    else:
        advance_time(engine, 120.0, dt=2.0, monitors=False)
    assert engine.state.et_o2 >= 85
    assert step.check_requirements(engine)[0]

    engine.set_oxygen_supply_connected(False)
    assert not step.check_requirements(engine)[0]


def test_induction_handover_accepts_transitional_bis_while_propofol_clears(engine_factory):
    """Both balanced and manual TIVA maintenance accept BIS 30-60 while an induction bolus clears."""
    bal = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=1), start=True)
    bal_step = _step(create_induction_balanced(), "MAINTENANCE")
    bal.set_fgf(10.0, 0.0, 0.0)
    bal.set_fgf(1.0, 1.0, 0.0)
    bal.state.et_mac = 0.8
    bal.state.propofol_ce = 1.2
    bal.state.display_bis = 35.0
    bal.state.art_map = bal.state.map = 75.0
    bal.state.spo2_signal_valid = True
    bal.state.display_spo2 = 98.0
    assert bal_step.check_requirements(bal)[0] is True
    bal.state.propofol_ce = 0.2
    assert bal_step.check_requirements(bal)[0] is False

    tiva = WebSession({"scenario_id": "induction_tiva", "tci_enabled": False})
    te = tiva.engine
    assert tiva.scenario is not None
    tiva_step = _step(tiva.scenario, "MAINTENANCE")
    te.set_airway_mode("ETT")
    te.set_vent_power(True)
    te.set_fgf(1.0, 1.0, 0.0)
    te.give_drug_bolus("propofol", 150.0)
    te.set_drug_rate("propofol", 100.0)
    te.set_drug_rate("remi", 0.2)
    te.state.display_bis = 34.0
    te.state.art_map = te.state.map = 75.0
    te.state.spo2_signal_valid = True
    te.state.display_spo2 = 98.0
    assert tiva_step.check_requirements(te)[0] is True
    te.state.time = 700.0
    assert tiva_step.check_requirements(te)[0] is False


def test_failed_attempt_does_not_complete_guided_intubation():
    """A blocked intubation attempt must not satisfy or advance the guided INTUBATE step."""
    session = WebSession({"scenario_id": "induction_balanced"})
    assert session.scenario is not None
    session.step_index = next(i for i, step in enumerate(session.scenario) if step.id == "INTUBATE")
    session._begin_step()
    session.command("airway", json.dumps({"mode": "ETT"}))
    assert not session.snapshot()["scenario"]["met"]
    session.command("scenario_next")
    assert session.snapshot()["scenario"]["id"] == "INTUBATE"


@pytest.mark.parametrize("scenario_id", ["emergence_tiva", "emergence_balanced"])
def test_emergence_starts_with_residual_block_reversed_by_sugammadex(scenario_id, advance_time):
    """Emergence starts stably at upper maintenance depth with TOF count 2-3 reversed by sugammadex 2 mg/kg."""
    session = WebSession({"scenario_id": scenario_id})
    engine = session.engine
    assert session.scenario is not None
    if scenario_id == "emergence_balanced":
        assert engine.circuit.fgf_total() == pytest.approx(2.0, abs=0.1)
    assess_step = _step(session.scenario, "ASSESS")
    block_step = _step(session.scenario, "ASSESS_BLOCK")
    engine.start()
    advance_time(engine, 30.0, dt=2.0, monitors=True)
    assert assess_step.check_requirements(engine)[0]
    reading = engine.nmb.reading
    assert reading is not None and reading.mode == "tof"
    assert 2 <= reading.count <= 3
    assert not block_step.check_requirements(engine)[0]

    session.command("sugammadex", '{"mg_per_kg": 2}')
    seconds = 0
    while engine.state.tof < 90.0 and seconds < 600:
        advance_time(engine, 2.0, dt=2.0, monitors=False)
        seconds += 2
    assert 60 <= seconds <= 180
    advance_time(engine, 26.0, dt=2.0, monitors=True)
    assert block_step.check_requirements(engine)[0]


@pytest.mark.parametrize("overrides", [
    {"age": 40, "weight": 70, "height": 175, "sex": "male"},
    {"age": 60, "weight": 62, "height": 162, "sex": "female"},
    {"age": 80, "weight": 75, "height": 172, "sex": "male"},
    {"age": 45, "weight": 130, "height": 178, "sex": "male"},
])
def test_tiva_emergence_preroll_lands_in_target_bis_band_across_demographics(overrides):
    """TCI emergence_tiva finishes preroll in the surgical/emergence BIS band across demographics."""
    em = WebSession({"scenario_id": "emergence_tiva", "tci_enabled": True, **overrides})
    assert 45.0 <= em.engine.state.bis <= 68.0, f"Unexpected BIS for {overrides}: {em.engine.state.bis}"


def test_extubation_requires_quantitative_nmb_recovery_and_unassisted_ventilation(engine_factory):
    """Extubation requires fresh TOF >= 90%, adequate twitch and VT, and unassisted breathing (or CPAP)."""
    engine = engine_factory(start=True, weight=100, height=177)
    balanced = create_emergence("balanced")
    tiva = create_emergence("tiva")
    extubate = _step(tiva, "EXTUBATE")

    _early_extubation(engine)
    engine.state.tof = 89.0
    assert not extubate.check_requirements(engine)[0]
    engine.state.tof = 90.0
    engine.state.twitch = 20.0
    met, msg = extubate.check_requirements(engine)
    assert not met and "T1: 20%" in msg
    engine.state.twitch = 100.0

    for toggle in (engine.set_vent_power, engine.set_bag_mask_ventilation):
        toggle(True)
        assert not extubate.check_requirements(engine)[0]
        toggle(False)
        assert extubate.check_requirements(engine)[0]

    reading = engine.nmb.reading
    assert reading is not None
    for invalid in (None, replace(reading, time=engine.state.time - 61),
                    replace(reading, ratio=89.0), replace(reading, mode="single", ratio=None)):
        engine.nmb.reading = invalid
        assert not extubate.check_requirements(engine)[0]
    engine.nmb.reading = reading
    engine.state.vt = 200.0
    assert not extubate.check_requirements(engine)[0]

    # Post-NMB recovery persists across later emergence steps unless NMB is redosed.
    _early_extubation(engine)
    engine.state.time = 200.0
    engine.nmb.reading = replace(reading, time=50.0, started_at=48.5)
    assert not _step(balanced, "ASSESS_BLOCK").check_requirements(engine)[0]
    assert _step(balanced, "EXTUBATE").check_requirements(engine)[0]
    engine.give_drug_bolus("roc", 5.0)
    engine.state.tof = engine.state.twitch = 100.0
    assert not _step(balanced, "EXTUBATE").check_requirements(engine)[0]
    # Same-timestamp reading and dose-interrupted train both remain invalid.
    engine.nmb.reading = replace(reading, time=200.0, started_at=198.5)
    assert not _step(balanced, "EXTUBATE").check_requirements(engine)[0]
    engine.state.time = 201.0
    engine.nmb.reading = replace(reading, time=201.0, started_at=199.5)
    assert not _step(balanced, "EXTUBATE").check_requirements(engine)[0]
    # Only a new train started after the dose (or after an infusion stop) restores validity.
    engine.state.time = 203.0
    engine.nmb.reading = replace(reading, time=202.5, started_at=201.0)
    assert _step(balanced, "EXTUBATE").check_requirements(engine)[0]
    engine.set_drug_rate("roc", 10.0)
    engine.state.time = 210.0
    engine.set_drug_rate("roc", 0.0)
    assert not _step(balanced, "EXTUBATE").check_requirements(engine)[0]
    engine.state.time = 213.0
    engine.nmb.reading = replace(reading, time=212.5, started_at=211.0)
    assert _step(balanced, "EXTUBATE").check_requirements(engine)[0]

    # CPAP is accepted as unassisted breathing at emergence.
    _early_extubation(engine)
    engine.set_airway_mode("ETT")
    engine.vent.update_settings(mode="CPAP", rr=0, peep=5.0)
    engine.set_vent_power(True)
    assert _step(tiva, "EXTUBATION_READINESS").check_requirements(engine)[0]


def test_stage_ii_blocks_extubation_readiness_and_warns_on_removal(engine_factory):
    """Stage II emergence blocks EXTUBATION_READINESS and triggers a warning on tube removal."""
    engine = engine_factory(start=True, weight=100, height=177)
    readiness = _step(create_emergence("balanced"), "EXTUBATION_READINESS")
    _early_extubation(engine)
    engine.set_airway_mode("ETT")
    engine.pk_sevo.state.mac = 0.42
    engine.state.display_bis = 82.0
    engine.state.loc = 0.27
    met, msg = readiness.check_requirements(engine)
    assert not met and "Stage II" in msg
    feedback = check_airway_removal(engine)
    assert feedback is not None and "Stage II" in feedback.message

    engine.pk_sevo.state.mac = engine.state.loc = 0.0
    assert check_airway_removal(engine) is None


@pytest.mark.parametrize(
    ("overrides", "good_etco2", "bad_etco2"),
    [
        pytest.param({}, 34.7, 31.5, id="adult"),
        pytest.param({"sex": "female", "gestational_age_weeks": 39.0}, 31.0, 42.0, id="pregnant"),
        pytest.param({"copd_severity": 1.0}, 31.5, 25.0, id="copd"),
    ],
)
def test_emergence_normocapnia_adapts_to_patient_baseline(engine_factory, overrides, good_etco2, bad_etco2):
    """Emergence normocapnia adapts to pregnancy and COPD baselines and rejects out-of-range EtCO2."""
    case = engine_factory(config=SimulationConfig(rng_seed=1), **overrides)
    case.state.etco2_signal_valid = True
    case.state.display_etco2 = good_etco2
    assert _require_normocapnia(case)[0] is True
    case.state.display_etco2 = bad_etco2
    assert _require_normocapnia(case)[0] is False


@pytest.mark.parametrize("scenario_id,event,fluid_ml", [
    ("hemorrhage_response", "hemorrhage", 1000),
    ("sepsis_response", "sepsis", 500),
    ("anaphylaxis_response", "anaphylaxis", 1000),
])
def test_crisis_objectives_accept_prompt_treatment_without_repeating_doses(scenario_id, event, fluid_ml):
    session = WebSession({"scenario_id": scenario_id})
    engine, scenario = session.engine, session.scenario
    assert scenario is not None
    fluid_step = _step(scenario, "FLUIDS" if event == "anaphylaxis" else "GIVE_FLUIDS")
    engine.give_fluid(fluid_ml)
    scenario.events[0].apply(engine)
    assert not fluid_step.check_requirements(engine)[0]  # Pre-event fluid does not count.
    if event == "hemorrhage":
        engine.give_fluid(500)
        engine.give_blood(300)  # 500 mL crystalloid + 1 U PRBC meets initial target.
    else:
        engine.give_fluid(fluid_ml)
    if event == "anaphylaxis":
        engine.give_drug_bolus("epi", 100)
        engine.set_fgf(10, 0, 0)
        assert _step(scenario, "EPINEPHRINE").check_requirements(engine)[0]
    else:
        step = _step(scenario, "RECOGNIZE_SHOCK" if event == "hemorrhage" else "RECOGNIZE_WARM_SHOCK")
        assert engine.state.map > 65.0
        assert step.check_requirements(engine)[0]  # Treatment need not wait for hypotension.
    assert fluid_step.check_requirements(engine)[0]
    getattr(engine, f"stop_{event}")()
    if event != "anaphylaxis":
        step = _step(scenario, "STOP_BLEEDING" if event == "hemorrhage" else "SOURCE_CONTROL")
        assert step.check_requirements(engine)[0]
    getattr(engine, f"start_{event}")()
    assert not fluid_step.check_requirements(engine)[0]  # A later event needs its own response.
    engine.give_saline(fluid_ml)
    assert fluid_step.check_requirements(engine)[0]


def test_hemorrhage_credits_blood_components_toward_volume_replacement():
    """Hemorrhage volume replacement credits FFP and cryoprecipitate alongside crystalloid and PRBC."""
    hem = WebSession({"scenario_id": "hemorrhage_response"})
    he = hem.engine
    he.start_hemorrhage(450.0)
    he.give_ffp(500.0)
    he.give_cryoprecipitate(100.0)
    assert _require_volume_replacement(he)[0]


@pytest.mark.parametrize("builder,event", [
    (create_hemorrhage_response, "hemorrhage"),
    (create_sepsis_response, "sepsis"),
])
def test_vasopressor_objective_tracks_pressure_and_current_support(engine_factory, advance_time, builder, event):
    engine = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced",
                                disturbance_profile="stim_sustained_surgery"),
        start=True,
    )
    step = _step(builder(), "START_VASOPRESSOR")
    assert step.check_requirements(engine)[0]

    getattr(engine, f"start_{event}")()
    for _ in range(300):
        advance_time(engine, 2.0, dt=2.0, monitors=False)
        if engine.state.monitored_blood_pressure(True)[2] < 65:
            break
    assert engine.state.monitored_blood_pressure(True)[2] < 65
    engine.set_drug_rate("nore", 5.0)
    assert step.check_requirements(engine)[0]
    if event == "hemorrhage":
        engine.set_drug_rate("nore", 0.0)
        engine.set_drug_rate("phenyl", 20.0)
        assert step.check_requirements(engine)[0]
        engine.set_drug_rate("phenyl", 0.0)
        assert not step.check_requirements(engine)[0]
        engine.set_drug_rate("nore", 5.0)
    engine.set_drug_rate("nore", 0.0)
    assert not step.check_requirements(engine)[0]


def test_sepsis_requires_crystalloid_vasopressor_and_retains_vasoplegia(engine_factory, advance_time):
    """Sepsis fluid step requires crystalloid, a 500 mL bolus alone leaves MAP < 65, and source control
    does not terminate established vasoplegia."""
    eng = engine_factory(start=True)
    fluid_step = _step(create_sepsis_response(), "GIVE_FLUIDS")
    eng.start_sepsis()
    eng.give_blood(600)
    eng.give_albumin(500)
    assert not fluid_step.check_requirements(eng)[0]
    eng.give_fluid(500)
    assert fluid_step.check_requirements(eng)[0]

    session = WebSession({"scenario_id": "sepsis_response"})
    assert session.snapshot()["vitals"]["fi_co2"] == 0
    se = session.engine
    assert session.case_run is not None
    se.start()
    for _ in range(38):
        session.case_run.before_step()
        advance_time(se, 2.0, dt=2.0, monitors=False)
        session.case_run.observe(2.0)
    assert se.state.map < 60.0
    se.give_fluid(500.0)
    for _ in range(90):
        session.case_run.before_step()
        advance_time(se, 2.0, dt=2.0, monitors=False)
        session.case_run.observe(2.0)
    assert se.state.map < 65.0
    session.command("case_action", '{"action": "source_control"}')
    assert se.sepsis.active


def test_sepsis_and_anaphylaxis_early_actions_do_not_soft_lock_step1(advance_case):
    """Clicking source control or stop trigger early must still satisfy Guided Step 1."""
    sepsis = WebSession({"scenario_id": "sepsis_response"})
    sepsis.engine.config.dt = 0.5
    advance_case(sepsis, 16.0, dt=1.0)
    sepsis.command("case_action", json.dumps({"action": "source_control"}))
    scen_s = sepsis.snapshot()["scenario"]
    assert scen_s["id"] == "OBSERVE" and scen_s["met"] is True
    # Early source control advances Observe without aborting septic shock progression.
    advance_case(sepsis, 60.0, dt=1.0)
    assert sepsis.engine.sepsis.severity > 0.60 and sepsis.engine.state.map < 65.0

    anaph = WebSession({"scenario_id": "anaphylaxis_response"})
    anaph.engine.config.dt = 0.5
    advance_case(anaph, 41.0, dt=1.0)
    anaph.command("case_action", json.dumps({"action": "stop_trigger"}))
    scen_a = anaph.snapshot()["scenario"]
    assert scen_a["id"] == "OBSERVE" and scen_a["met"] is True


def test_malignant_hyperthermia_scaling_and_resolution_status(engine_factory, advance_time):
    """MH starts on low-flow maintenance with warmer on, adapts hyperventilation and EtCO2 bounds
    for COPD/pregnancy, and distinguishes active dantrolene resolution from undertreatment."""
    mh_scen = create_malignant_hyperthermia()
    copd_obese = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=1),
        start=True, age=60, weight=200, height=185, sex="male", copd_severity=1.0,
    )
    mh_scen.prepare(copd_obese)
    mh_scen.events[0].apply(copd_obese)
    assert copd_obese.circuit.fgf_total() == pytest.approx(2.0, abs=0.1)
    assert copd_obese.state.bair_hugger_target == pytest.approx(38.0)
    copd_obese.state.etco2_signal_valid = True
    copd_obese.state.display_etco2 = 19.0
    assert _require_etco2_normal(copd_obese)[0] is False
    copd_obese.state.display_etco2 = 38.0
    assert _require_etco2_normal(copd_obese)[0] is True
    copd_obese.set_vaporizer(0.0)
    copd_obese.set_fgf(10.0, 0.0, 0.0)
    copd_obese.set_drug_rate("propofol", 120.0)
    copd_obese.set_vent_settings(rr=24, vt=0.6, peep=5.0, ie="1:2", mode="VCV")
    copd_obese.state.mv = 14.0
    assert _step(mh_scen, "STOP_TRIGGERS").check_requirements(copd_obese)[0] is True

    preg = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=1),
        start=True, sex="female", gestational_age_weeks=38.0,
    )
    preg.state.etco2_signal_valid = True
    preg.state.display_etco2 = 27.0
    assert _require_etco2_normal(preg)[0] is True
    assert "22-37" in _step(mh_scen, "STABILIZE").instruction_for(preg)

    session = WebSession({"scenario_id": "malignant_hyperthermia"})
    me = session.engine
    me.start()
    session.command("vaporizer", '{"percent": 0}')
    session.command("fgf", '{"o2": 10, "air": 0, "n2o": 0}')
    session.command("vent", '{"rr": 24, "tv": 550}')
    session.command("drug_bolus", '{"key": "dantrolene", "amount": 175}')
    advance_time(me, 120.0, dt=2.0, monitors=False)
    assert "resolving" in _require_controlled(me)[1].lower()


def test_cardiac_arrest_acls_objectives(engine_factory, advance_time):
    """Non-arterial-line prompts omit arterial-line cues, immediate ROSC satisfies Step 2,
    N2O fails anesthetic shutoff, and epinephrine requires 1000 mcg total during persistent VF."""
    from anasim.scenarios.cardiac_arrest import _anesthetics_stopped

    scen = create_cardiac_arrest()
    no_art = engine_factory(
        config=SimulationConfig(mode="steady_state", arterial_line_enabled=False, rng_seed=1), start=True,
    )
    start_cpr_text = _step(scen, "START_COMPRESSIONS").instruction_for(no_art).lower()
    assert "arterial line" not in start_cpr_text and "anesthetic" in start_cpr_text

    scen.events[0].apply(no_art)
    no_art.set_rhythm("SINUS")
    advance_time(no_art, 0.5, dt=0.5, monitors=True)
    assert _step(scen, "START_COMPRESSIONS").check_requirements(no_art)[0]

    no_art.set_drug_rate("propofol", 0.0)
    no_art.set_drug_rate("remi", 0.0)
    no_art.set_vaporizer(0.0)
    no_art.set_fgf(4.0, 0.0, 0.0)
    assert _anesthetics_stopped(no_art)[0] is True
    no_art.set_fgf(4.0, 0.0, 6.0)
    assert _anesthetics_stopped(no_art)[0] is False

    # Epinephrine before the second shock does not satisfy CONTINUE_CYCLES;
    # split 500 + 500 mcg after the second shock does during persistent VF.
    split = WebSession({"scenario_id": "cardiac_arrest"})
    se, s_scen = split.engine, split.scenario
    assert s_scen is not None
    s_scen.events[0].apply(se)
    se.start()
    advance_time(se, 20.0, dt=2.0, monitors=False)
    epi_step = _step(s_scen, "CONTINUE_CYCLES")
    epi_outcome = next(o for o in s_scen.outcomes if o.id == "epinephrine")
    se.give_drug_bolus("epi", 1000)
    assert not epi_step.check_requirements(se)[0]
    assert not epi_outcome.check(se)
    for _ in range(2):
        se.charge_defibrillator()
        advance_time(se, 5.0, dt=1.0, monitors=False)
        se.defibrillate(synchronized=False)
    assert not epi_step.check_requirements(se)[0]
    assert not epi_outcome.check(se)
    se.give_drug_bolus("epi", 500)
    assert not epi_step.check_requirements(se)[0]
    se.give_drug_bolus("epi", 500)
    assert epi_step.check_requirements(se)[0]
    assert epi_outcome.check(se)


@pytest.mark.parametrize(
    "case_id",
    [
        "oxygen_supply_obese",
        "anaphylaxis_tiva",
        "vae_initial",
        "ptx_initial",
        "harlequin_initial",
        "harlequin_hfref",
        "cpb_heavy",
        "failed_dl_elderly",
    ],
)
def test_scenario_initial_conditions(engine_factory, advance_time, case_id):
    """Crisis and phenotype-scaled scenarios initialize expected gas, hemodynamic, thermal, and BIS states."""
    if case_id == "oxygen_supply_obese":
        obese_ox = engine_factory(
            config=SimulationConfig(mode="steady_state", rng_seed=1),
            age=40, weight=200, height=185, sex="male",
        )
        create_oxygen_supply_failure().prepare(obese_ox)
        obese_ox.start()
        advance_time(obese_ox, 25.0, dt=1.0)
        assert 0.34 <= obese_ox.state.fio2 <= 0.43
        assert obese_ox.state.sao2 >= 95.0
        assert "FiO2" not in obese_ox.state.alarms
    elif case_id == "anaphylaxis_tiva":
        ana_scen = create_anaphylaxis_scenario()
        ana_eng = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1))
        ana_scen.prepare(ana_eng)
        ana_eng.start()
        assert 0.35 <= ana_eng.state.fio2 <= 0.45
        assert "volatile" not in _step(ana_scen, "EPINEPHRINE").instruction_for(ana_eng).lower()
    elif case_id == "vae_initial":
        vae = WebSession({"scenario_id": "venous_air_embolism"})
        assert vae.engine.circuit.fgf_n2o == 0.0
        assert vae.engine.state.et_n2o == 0.0
        assert vae.engine.config.arterial_line_enabled is True
    elif case_id == "ptx_initial":
        ptx = WebSession({"scenario_id": "tension_pneumothorax"})
        assert 0.85 <= ptx.engine.state.mac <= 1.15
    elif case_id == "harlequin_initial":
        harl = WebSession({"scenario_id": "va_ecmo_harlequin"})
        assert harl.engine.circuit.composition.fio2 < 0.35
        assert harl.engine.state.upper_sao2 < 88.0
        assert harl.engine.state.lower_sao2 > 97.0
    elif case_id == "harlequin_hfref":
        harl = WebSession({
            "scenario_id": "va_ecmo_harlequin", "age": 65, "weight": 70, "height": 170, "sex": "male", "heart_failure": "hfref",
        })
        assert harl.engine.state.upper_sao2 < 90.0
    elif case_id == "cpb_heavy":
        cpb_heavy = WebSession({"scenario_id": "cpb_weaning", "age": 55, "weight": 160, "height": 180, "sex": "male"})
        assert cpb_heavy.engine.state.temp_c < 35.8
    elif case_id == "failed_dl_elderly":
        dl_old = WebSession({"scenario_id": "failed_laryngoscopy", "age": 85, "weight": 50, "height": 155, "sex": "female"})
        assert dl_old.engine._bis_anesthetized is True
        assert dl_old.engine.state.display_bis < 70.0


@pytest.mark.invariant
@pytest.mark.parametrize(
    ("fn", "value", "kwargs", "expected"),
    [
        (format_unmet_int, 80.0, {"low": 80}, 79),
        (format_unmet_int, 45.3, {"low": 35, "high": 45}, 46),
        (format_unmet_int, math.nan, {"low": 65.0}, "--"),
        (format_unmet_float, 7.96, {"low": 8.0, "decimals": 1}, "7.9"),
        (format_unmet_float, 2.96, {"low": 3.0, "decimals": 1}, "2.9"),
        (format_unmet_float, 35.96, {"low": 36.0, "decimals": 1}, "35.9"),
        (format_unmet_float, 2.54, {"high": 2.5, "decimals": 1}, "2.6"),
        (format_unmet_float, 12.000001, {"high": 12.0, "decimals": 0}, "13"),
        (format_unmet_float, math.nan, {"low": 3.0}, "--"),
    ],
)
def test_format_unmet_helpers_never_display_met_values_or_nan(fn, value, kwargs, expected):
    """Directional unmet formatters avoid displaying an already-met boundary value or 'nan'."""
    assert fn(value, **kwargs) == expected


def test_scenario_requirement_helpers_handle_nibp_and_boundary_messages(engine_factory):
    """Covers boundary requirement strings, stale/failed NIBP reassessment, and instability status hints."""
    ana_eng = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1), start=True)
    ana_eng.state.art_map = 64.8
    met_map, map_msg = require_map_at_least(65)(ana_eng)
    assert not met_map and "64/65+" in map_msg
    ana_eng.set_fgf(7.96, 0.0, 0.0)
    ok_o2, msg_o2 = require_oxygen_flow(8.0)(ana_eng)
    assert ok_o2 is False and "7.9/8+" in msg_o2

    # Stale NIBP forces reassessment; failed shock NIBP satisfies onset hypotension check.
    no_art = engine_factory(config=SimulationConfig(arterial_line_enabled=False, rng_seed=1))
    no_art.state.nibp_map, no_art.state.nibp_timestamp, no_art.state.time, no_art.state.map = 75.0, 0.0, 120.0, 52.0
    met, msg = require_vasopressor_if_hypotensive("nore", fail_message="Start norepinephrine")(no_art)
    assert not met and "measure blood pressure again" in msg.lower()

    no_art.state.nibp_map, no_art.state.nibp_timestamp = 0.0, None
    start_map = CrisisStartMAP()
    start_map.record(no_art)
    assert start_map.value is None
    assert not require_hypotension_or_treatment(start_map, "hemorrhage", "Assess BP")(no_art)[0]
    no_art.state.nibp_measurement_failed, no_art.state.map = True, 22.0
    assert require_hypotension_or_treatment(start_map, "hemorrhage", "Assess BP")(no_art)[0] is True
    no_art.state.nibp_measurement_failed = False
    ok, msg = require_hypotension_or_treatment(start_map, "hemorrhage", "Assess BP")(no_art)
    assert not ok and "MAP: 0/" not in msg

    no_art.state.nibp_measurement_failed = True
    no_art.state.nibp_sys = no_art.state.nibp_dia = no_art.state.nibp_map = float("nan")
    met_fail, msg_fail = require_map_at_least(65)(no_art)
    assert not met_fail and "blood pressure" in msg_fail.lower() and "again" in msg_fail.lower()

    # Instability produces a non-empty guidance hint.
    ana_eng.state.display_spo2 = ana_eng.state.sao2 = 93.0
    ana_eng.state.etco2 = 35.0
    ok, msg = require_crisis_resolved_with_map("hemorrhage")(ana_eng)
    assert not ok and bool(msg)


@pytest.mark.parametrize(
    ("scenario_id", "step_id"),
    [
        ("tension_pneumothorax", "STABILIZE_PTX"),
        ("venous_air_embolism", "STABILIZE_VAE"),
        ("pulmonary_embolism", "STABILIZE_PE"),
        ("high_spinal", "STABILIZE_SPINAL"),
    ],
)
def test_nibp_only_stabilization_steps_require_fresh_blood_pressure_reading(scenario_id, step_id):
    """NIBP-only stabilization steps require a fresh blood pressure reading instead of leaking hidden true MAP."""
    nibp_case = WebSession({"scenario_id": scenario_id, "arterial_line_enabled": False})
    eng = nibp_case.engine
    assert nibp_case.scenario is not None
    step = _step(nibp_case.scenario, step_id)
    eng.state.time = 200.0
    eng.state.nibp_timestamp = 100.0  # > 60 s stale
    eng.state.map = eng.state.nibp_map = 80.0
    eng.state.sao2 = eng.state.display_spo2 = 99.0
    eng.state.spo2_signal_valid = True
    eng.state.etco2 = eng.state.display_etco2 = 35.0
    eng.state.etco2_signal_valid = True
    eng.state.hr = eng.state.display_hr = 75.0
    eng.set_airway_mode("ETT")
    eng.set_vent_power(True)
    if scenario_id == "tension_pneumothorax":
        eng.start_pneumothorax()
        eng.decompress_pneumothorax()
    elif scenario_id == "venous_air_embolism":
        eng.start_venous_air_embolism()
        eng.stop_venous_air_embolism()
    elif scenario_id == "pulmonary_embolism":
        eng.start_pulmonary_embolism()
        eng.give_thrombolysis()
    met, msg = step.check_requirements(eng)
    assert not met and "measure blood pressure again" in msg.lower()


@pytest.mark.invariant
def test_scenario_prose_uses_drugs_tab_label_and_omits_inline_citations(engine_factory):
    """Scenario briefings, dynamic instructions, status text, and reviews avoid 'Medications' and inline citations."""
    assert set(SCENARIO_WALKTHROUGHS) == {spec.id for spec in SCENARIO_REGISTRY}
    citation_re = re.compile(r"\([^()]*\b(?:19|20)\d{2}\b[^()]*\)")
    probes = [
        engine_factory(config=SimulationConfig(mode="awake", rng_seed=1)),
        engine_factory(config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1)),
        engine_factory(config=SimulationConfig(
            mode="steady_state", maint_type="balanced", arterial_line_enabled=False, rng_seed=1,
        )),
        engine_factory(
            config=SimulationConfig(mode="awake", rng_seed=1),
            sex="female", gestational_age_weeks=39.0,
        ),
    ]
    for spec in SCENARIO_REGISTRY:
        scen = spec.builder()
        assert "Medications" not in scen.briefing
        assert not citation_re.search(scen.briefing), f"{spec.id} briefing contains inline citation"
        for step in scen.steps:
            texts = [step.instruction_for(p) for p in probes]
            if step.tci_instruction is not None:
                texts.append(step.tci_instruction)
            for text in texts:
                assert "Medications" not in text, f"{spec.id}/{step.id} mentions Medications instead of Drugs"
                assert not citation_re.search(text), f"{spec.id}/{step.id} contains inline citation"
            for probe in probes:
                _, status = step.check_requirements(probe)
                assert "Medications" not in status
        for outcome in scen.outcomes:
            assert not citation_re.search(outcome.review), f"{spec.id}/{outcome.id} review contains inline citation"


def test_guided_steps_avoid_leaking_unmeasured_labs_and_physiology(engine_factory):
    """Guided steps never leak unmeasured plasma heparin, live ACT, live PaCO2, unmonitored CO, or unmeasured TOF."""
    probe = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1))

    # Protamine reversal waits for 60 s Lab ACT and never leaks plasma heparin or live ACT.
    prot = WebSession({"scenario_id": "protamine_reversal"})
    assert prot.scenario is not None
    step1 = _step(prot.scenario, "MEASURE_PRE_ACT")
    step2 = _step(prot.scenario, "REVERSE_HEPARIN")
    step3 = _step(prot.scenario, "CONFIRM_REVERSAL_ACT")
    prot.command("act")
    met1, msg1 = step1.check_requirements(prot.engine)
    assert not met1 and "wait" in msg1.lower()
    _, msg2 = step2.check_requirements(prot.engine)
    assert "heparin" not in msg2.lower() and "act" not in msg2.lower()
    prot.engine.give_drug_bolus("protamine", 50.0)
    _, msg2_mid = step2.check_requirements(prot.engine)
    assert "protamine delivered" in msg2_mid.lower()
    assert "heparin" not in msg2_mid.lower() and "act" not in msg2_mid.lower()
    # Confirmatory ACT requires waiting for the 60 s Lab result.
    prot.engine.give_drug_bolus("protamine", 100.0)
    prot.command("act")
    met3, msg3 = step3.check_requirements(prot.engine)
    assert not met3 and "wait" in msg3.lower()

    # VV ECMO requires a resulted Lab ABG rather than leaking live PaCO2.
    vv = WebSession({"scenario_id": "vv_ecmo_ards"})
    assert vv.scenario is not None
    vv.command("extracorporeal_start", json.dumps({"mode": "vv_ecmo", "blood_flow": 4.5, "sweep_gas": 4.0}))
    _, stab_msg = _step(vv.scenario, "STABILIZE_VV_ECMO").check_requirements(vv.engine)
    assert "paco" not in stab_msg.lower()
    vv.command("blood_gas", "{}")
    met_abg, msg_abg = _step(vv.scenario, "CONFIRM_VV_ABG").check_requirements(vv.engine)
    assert not met_abg and "wait" in msg_abg.lower()

    # CPB weaning checks monitored ART pulse pressure instead of unmonitored cardiac output.
    cpb = WebSession({"scenario_id": "cpb_weaning"})
    assert cpb.scenario is not None
    _, fill_msg = _step(cpb.scenario, "VENTILATE_AND_FILL").check_requirements(cpb.engine)
    assert "cardiac output" not in fill_msg.lower()
    assert "pulse pressure" in fill_msg.lower()

    # Emergence block check prompts to measure TOF rather than leaking unmeasured TOF ratio.
    probe.nmb.reading = None
    probe.state.tof = 47.0
    met_tof, msg_tof = _step(create_emergence("balanced"), "ASSESS_BLOCK").check_requirements(probe)
    assert not met_tof and "measure tof" in msg_tof.lower()
    assert "47" not in msg_tof
    assert all(num == "90" for num in re.findall(r"\d+", msg_tof))


def test_va_ecmo_harlequin_completes_on_hfref_nonpulsatile_flow(advance_case):
    """On HFrEF, raising peripheral VA ECMO flow to 5 L/min can close the aortic valve
    and flatten the pleth; a resulted right-radial ABG >= 92% satisfies upper-body oxygenation."""
    session = WebSession({
        "scenario_id": "va_ecmo_harlequin",
        "age": 68, "weight": 78, "height": 172, "sex": "male",
        "heart_failure": "hfref",
    })
    assert session.scenario is not None
    session.engine.config.dt = 0.5
    session.command("blood_gas", json.dumps({"site": "right_radial"}))
    session.command("blood_gas", json.dumps({"site": "femoral"}))
    advance_case(session, 125.0, dt=2.0)
    assert session.snapshot()["scenario"]["met"] is True
    session.command("scenario_next")
    assert session.snapshot()["scenario"]["id"] == "CORRECT_HARLEQUIN"

    # Optimize native lung ventilation and raise VA flow to 5.0 L/min.
    session.command("fgf", json.dumps({"o2": 10.0, "air": 0.0, "n2o": 0.0}))
    session.command("vent", json.dumps({"rr": 14, "tv": 460, "peep": 12}))
    session.command("extracorporeal_settings", json.dumps({"blood_flow": 5.0}))
    advance_case(session, 80.0, dt=2.0)
    advance_case(session, 10.0, dt=0.5, monitors=True)
    # Nonpulsatile HFrEF VA ECMO flattens pleth so SpO2 is unavailable until confirmatory ABG results.
    assert not session.engine.state.spo2_signal_valid
    assert session.snapshot()["scenario"]["met"] is False
    # Draw confirmatory right-radial ABG and wait 120 s for analyzer result.
    session.command("blood_gas", json.dumps({"site": "right_radial"}))
    advance_case(session, 125.0, dt=2.0)
    assert session.snapshot()["scenario"]["met"] is True
    session.command("scenario_next")
    assert session.snapshot()["scenario"]["complete"] is True
    debrief = json.loads(session.command("case_finish"))["debrief"]
    assert all(o["achieved"] for o in debrief["outcomes"])


def test_pe_stabilization_accepts_nonpulsatile_va_ecmo_without_arterial_line():
    """PE stabilization succeeds on nonpulsatile VA ECMO when arterial_line_enabled=False and NIBP fails."""
    pe_sess = WebSession({"scenario_id": "pulmonary_embolism", "arterial_line_enabled": False})
    assert pe_sess.scenario is not None
    eng = pe_sess.engine
    step = _step(pe_sess.scenario, "STABILIZE_PE")
    eng.set_airway_mode("ETT")
    eng.set_vent_power(True)
    eng.start_pulmonary_embolism(0.75)
    eng.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, prime_volume_ml=0.0)
    eng.set_rhythm(RhythmType.VFIB)
    eng.state.map = 75.0
    eng.state.sbp = eng.state.dbp = 75.0
    eng.state.nibp_measurement_failed = True
    eng.state.sao2 = eng.state.display_spo2 = 98.0
    eng.state.spo2_signal_valid = True
    eng.state.etco2 = eng.state.display_etco2 = 34.0
    eng.state.etco2_signal_valid = True
    met, _ = step.check_requirements(eng)
    assert met is True


def test_balanced_maintenance_scenarios_use_fentanyl_without_remifentanil():
    """Balanced maintenance scenarios run fentanyl analgesia without a running remifentanil pump."""
    for sid in ("emergence_balanced", "malignant_hyperthermia", "tension_pneumothorax", "venous_air_embolism"):
        s = WebSession({"scenario_id": sid})
        assert s.engine.get_drug_state("remi")["rate"] == 0.0
        assert s.engine.get_drug_state("remi")["target"] == 0.0
        assert s.engine.state.remi_ce == 0.0
        assert s.engine.state.fentanyl_ce > 0.5
        assert s.engine.get_drug_state("fentanyl")["rate"] == 0.0


def test_esophageal_intubation_preserves_anterior_airway_profile():
    """Esophageal intubation preserves the Grade III anterior airway so blind repeat DL fails while VL succeeds."""
    esoph = WebSession({"scenario_id": "esophageal_intubation"})
    assert esoph.engine.airway_crisis.difficult_profile == "anterior_dl"
    esoph.command("airway", json.dumps({"mode": "Mask"}))
    esoph.command("airway", json.dumps({"mode": "ETT", "technique": "dl"}))
    assert esoph.engine.state.airway_mode != AirwayType.ETT
    esoph.command("airway", json.dumps({"mode": "ETT", "technique": "vl"}))
    assert esoph.engine.state.airway_mode == AirwayType.ETT and not esoph.engine.state.esophageal_intubation


def test_last_crisis_lipid_instruction_scales_by_weight():
    """LAST lipid infusion follows ASRA fixed ~15 mL/min for >= 70 kg patients and 0.25 mL/kg/min under 70 kg."""
    last_heavy = WebSession({"scenario_id": "last_crisis", "weight": 128.0})
    assert last_heavy.scenario is not None
    heavy_instr = _step(last_heavy.scenario, "LIPID_RESCUE").instruction_for(last_heavy.engine)
    assert "15 mL/min" in heavy_instr and "32 mL/min" not in heavy_instr

    last_light = WebSession({"scenario_id": "last_crisis", "weight": 50.0, "height": 155.0})
    assert last_light.scenario is not None
    light_instr = _step(last_light.scenario, "LIPID_RESCUE").instruction_for(last_light.engine)
    assert "12.5 mL/min" in light_instr


def test_manual_ett_bagging_satisfies_tracheal_ventilation_check(advance_time):
    """Manual ETT bagging satisfies require_tracheal_ventilation even with dead ventilator drive; esophageal does not."""
    o2 = WebSession({"scenario_id": "oxygen_supply_failure"})
    e = o2.engine
    e.start()
    e.set_ventilator_drive_gas("o2_only")
    e.set_oxygen_supply_connected(False)
    advance_time(e, 5.0, dt=0.5, monitors=True)
    assert not require_tracheal_ventilation(e)[0]
    e.set_bag_mask_ventilation(True, p_max=20.0)
    advance_time(e, 0.5, dt=0.5, monitors=True)
    assert require_tracheal_ventilation(e)[0]
    e.set_esophageal_intubation(True)
    assert not require_tracheal_ventilation(e)[0]


def test_high_spinal_credits_colloid_vasopressors_and_early_intubation_prompt(engine_factory, advance_time):
    """High-spinal scenario credits colloid fluid boluses and delivered vasopressor infusions, and ASSIST_VENTILATION
    notes cardiostable induction with a neuromuscular blocker for early intubation."""
    from anasim.scenarios.neuraxial import create_high_spinal

    sc = engine_factory(
        config=SimulationConfig(mode="awake", tci_enabled=True, dt=1.0, rng_seed=1),
        age=35,
    )
    sc.trigger_high_spinal()
    sc.give_albumin(500.0)
    assert _fluid_given(sc)
    sc.set_drug_rate("nore", 4.0)
    assert not _vasoactive_given(sc)
    sc.start()
    advance_time(sc, 1.0, dt=1.0, monitors=False)
    assert _vasoactive_given(sc)

    assist = _step(create_high_spinal(), "ASSIST_VENTILATION")
    assist_text = assist.instruction_for(sc).lower()
    assert "etomidate" in assist_text and "intubat" in assist_text and "rocuronium" in assist_text


def test_failed_laryngoscopy_rejects_wakeup_credit_while_anesthetized(advance_time):
    """Failed laryngoscopy wake-up credit requires stopping hypnotics/sedatives/N2O plus awake spontaneous ventilation."""
    from anasim.scenarios.airway import _sugammadex_wakeup_met

    for tci in (False, True):
        s = WebSession({"scenario_id": "failed_laryngoscopy", "tci_enabled": tci})
        eng = s.engine
        eng.start()
        s.command("sugammadex", json.dumps({"mg_per_kg": 16.0}))
        if tci:
            eng.set_drug_target("propofol", 3.1)
        else:
            eng.set_drug_rate("propofol", 75.0)
        eng.set_bag_mask_ventilation(False)
        advance_time(eng, 360.0, dt=2.0, monitors=False)
        assert eng.state.tof >= 90.0
        assert not _sugammadex_wakeup_met(eng)

    # Awake + reversed patient with inadequate tidal volume (120 mL << 5 mL/kg PBW) still fails;
    # adequate VT passes, while running dexmedetomidine or N2O rejects wake-up credit.
    awake_s = WebSession({"scenario_id": "failed_laryngoscopy", "tci_enabled": False})
    awake_eng = awake_s.engine
    awake_s.command("sugammadex", json.dumps({"mg_per_kg": 16.0}))
    awake_eng.set_drug_rate("propofol", 0.0)
    awake_eng.set_drug_rate("remi", 0.0)
    awake_eng.set_vaporizer(0.0)
    awake_eng.set_fgf(6.0, 0.0, 0.0)
    awake_eng.set_bag_mask_ventilation(False)
    awake_eng.set_vent_power(False)
    awake_eng.pk["propofol"].state.ce_response = 0.0
    awake_eng.state.opioid_ce = 0.0
    awake_eng.state.display_bis = 90.0
    awake_eng.state.loc = 0.05
    awake_eng.state.tof = 95.0
    awake_eng.state.twitch = 95.0
    awake_eng.state.sao2 = 98.0
    awake_eng.resp.state.apnea = False
    awake_eng.resp.state.rr = 14.0
    awake_eng.resp.state.vt = 120.0
    assert not _sugammadex_wakeup_met(awake_eng)
    awake_eng.resp.state.vt = 500.0
    assert _sugammadex_wakeup_met(awake_eng)
    awake_eng.set_drug_rate("dexmedetomidine", 0.7)
    assert not _sugammadex_wakeup_met(awake_eng)
    awake_eng.set_drug_rate("dexmedetomidine", 0.0)
    awake_eng.set_fgf(4.0, 0.0, 6.0)
    assert not _sugammadex_wakeup_met(awake_eng)


def test_emergence_scenarios_require_100_percent_o2_and_label_accurate_sugammadex_guidance():
    """Both balanced and TIVA emergence require 100% O2 >= 6 L/min on STOP_AGENTS, and ASSESS_BLOCK
    gives US-label sugammadex dosing (2 mg/kg TOF >= 2, 4 mg/kg 1-2 PTC, 16 mg/kg only after 1.2 mg/kg)."""
    bal = WebSession({"scenario_id": "emergence_balanced"})
    bal_stop = _step(bal.scenario, "STOP_AGENTS")
    bal.engine.set_vaporizer(0.0)
    bal.engine.set_fgf(6.0, 9.0, 0.0)
    assert not bal_stop.check_requirements(bal.engine)[0]
    bal.engine.set_fgf(6.0, 0.0, 0.0)
    assert bal_stop.check_requirements(bal.engine)[0]

    tiva = WebSession({"scenario_id": "emergence_tiva"})
    tiva_stop = _step(tiva.scenario, "STOP_AGENTS")
    tiva.engine.set_drug_rate("propofol", 0.0)
    tiva.engine.set_drug_rate("remi", 0.0)
    tiva.engine.set_fgf(1.0, 1.0, 0.0)
    assert not tiva_stop.check_requirements(tiva.engine)[0]
    tiva.engine.set_fgf(6.0, 0.0, 0.0)
    assert tiva_stop.check_requirements(tiva.engine)[0]

    assess = _step(bal.scenario, "ASSESS_BLOCK")
    instr = assess.instruction_for(bal.engine)
    assert "2 mg/kg" in instr and "4 mg/kg" in instr
    assert "1.2 mg/kg" in instr
    assert "immediate reversal at PTC 0" not in instr


@pytest.mark.parametrize(
    ("patient_overrides", "vent_kwargs", "expected"),
    [
        pytest.param({}, {"mode": "PCV-VG", "rr": 10.0, "vt": 0.50, "peep": 10.0, "ie": "1:2"}, False, id="pcv_vg_high_vt"),
        pytest.param({}, {"mode": "PCV-VG", "rr": 10.0, "vt": 0.30, "peep": 10.0, "ie": "1:2"}, True, id="pcv_vg_rest_vt"),
        pytest.param({}, {"mode": "SIMV-VC", "rr": 10.0, "vt": 0.30, "peep": 10.0, "ie": "1:2"}, True, id="simv_vc_rest"),
        pytest.param({}, {"mode": "SIMV-VC", "rr": 10.0, "vt": 0.01, "peep": 10.0, "ie": "1:2"}, False, id="simv_vc_sub_floor_vt"),
        pytest.param({}, {"mode": "SIMV-VC", "rr": 10.0, "vt": 0.30, "peep": 10.0, "ie": "1:2", "p_support": 22.0}, False, id="simv_vc_high_ps"),
        pytest.param({}, {"mode": "SIMV-PC", "rr": 10.0, "vt": 0.30, "peep": 10.0, "ie": "1:2", "p_insp": 22.0, "p_support": 10.0}, False, id="simv_pc_high_pinsp"),
        pytest.param({}, {"mode": "PSV", "rr": 10.0, "vt": 0.30, "peep": 10.0, "ie": "1:2", "p_insp": 12.0, "p_support": 20.0}, False, id="psv_high_ps"),
        pytest.param({}, {"mode": "PSV", "rr": 10.0, "vt": 0.30, "peep": 10.0, "ie": "1:2", "p_insp": 12.0, "p_support": 12.0}, True, id="psv_rest"),
        pytest.param({"sex": "female", "height": 155, "weight": 55}, {"mode": "VCV", "rr": 10.0, "vt": 0.30, "peep": 10.0, "ie": "1:2"}, False, id="small_pbw_high_vt"),
        pytest.param({"sex": "female", "height": 155, "weight": 55}, {"mode": "VCV", "rr": 10.0, "vt": 0.22, "peep": 10.0, "ie": "1:2"}, True, id="small_pbw_rest_vt"),
        pytest.param({"sex": "male", "height": 190, "weight": 90}, {"mode": "VCV", "rr": 10.0, "vt": 0.36, "peep": 10.0, "ie": "1:2"}, True, id="tall_pbw_rest_vt"),
        pytest.param({"sex": "male", "height": 190, "weight": 90}, {"mode": "VCV", "rr": 10.0, "vt": 0.40, "peep": 10.0, "ie": "1:2"}, False, id="tall_pbw_high_vt"),
    ],
)
def test_vv_ecmo_lung_rest_enforces_mode_floor_and_pbw_limits(
    engine_factory, patient_overrides, vent_kwargs, expected,
):
    """VV ECMO lung rest enforces VT, Pinsp, PS, sub-deliverable VT floor, and PBW-scaled VT ceilings."""
    from anasim.scenarios.extracorporeal import _require_lung_rest

    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1), start=True, **patient_overrides,
    )
    eng.set_airway_mode("ETT")
    eng.set_vent_power(True)
    eng.set_vent_settings(**vent_kwargs)
    assert _require_lung_rest(eng)[0] is expected


@pytest.mark.invariant
def test_scenario_requirement_helpers_handle_nan_monitor_values_cleanly(engine_factory):
    """Non-finite (NaN) monitor and trend values fail scenario checks cleanly and format as '--'."""
    from anasim.scenarios.base import (
        _preroll_trend_point,
        patient_stable,
        require_etco2_above,
        require_mac_above,
        require_oxygenation,
    )

    nan_eng = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    nan_eng.state.art_map = math.nan
    nan_eng.state.display_bis = math.nan
    nan_eng.state.display_spo2 = math.nan
    nan_eng.state.display_etco2 = math.nan
    nan_eng.state.map = math.nan
    nan_eng.state.sao2 = math.nan
    nan_eng.state.et_mac = math.nan
    nan_eng.state.twitch = math.nan
    nan_eng.state.net_fluid_ml = math.nan
    ok_map, msg_map = require_map_at_least(65.0)(nan_eng)
    assert not ok_map and "--" in msg_map
    assert not require_oxygenation(94.0)(nan_eng)[0]
    assert not require_etco2_above(20.0)(nan_eng)[0]
    assert not patient_stable(nan_eng)
    ok_mac, msg_mac = require_mac_above(0.7)(nan_eng)
    assert not ok_mac and "nan" not in msg_mac.lower() and "--" in msg_mac
    assert math.isnan(neuromuscular_response(nan_eng)[1])
    assert _preroll_trend_point(nan_eng, -5.0, last_nibp=None)["net"] is None


def test_scenario_observe_steps_latch_after_early_resuscitation(advance_case):
    """LAST and high-spinal OBSERVE steps latch once met, and pre-onset LAST cannot bypass STABILIZE_LAST."""
    lc = WebSession({"scenario_id": "last_crisis"})
    lc.engine.config.dt = 0.5
    stab = _step(lc.scenario, "STABILIZE_LAST")
    assert not stab.check_requirements(lc.engine)[0]
    advance_case(lc, 30.0, dt=1.0)
    obs_lc = _step(lc.scenario, "OBSERVE")
    assert obs_lc.check_requirements(lc.engine)[0]
    lc.engine.state.convulsions = False
    lc.engine.toxicity.conduction_block = 0.0
    lc.engine.state.map = 85.0
    assert obs_lc.check_requirements(lc.engine)[0]

    hs = WebSession({"scenario_id": "high_spinal"})
    hs.engine.config.dt = 0.5
    advance_case(hs, 60.0, dt=1.0)
    obs_hs = _step(hs.scenario, "OBSERVE")
    assert obs_hs.check_requirements(hs.engine)[0]
    hs.engine.stop_neuraxial()
    hs.engine.state.map = 85.0
    hs.engine.state.hr = 75.0
    assert obs_hs.check_requirements(hs.engine)[0]


def test_unsealed_or_disconnected_airways_cannot_bypass_oxygenation_steps():
    """Zero-seal facemask and disconnected airways cannot bypass recovery or oxygenation steps."""
    em = WebSession({"scenario_id": "emergence_tiva"})
    assert em.scenario is not None
    em.engine.set_airway_mode("Mask")
    em.engine.set_mask_seal(0.0)
    em.engine.set_fgf(6.0, 0.0, 0.0)
    ok_rec, msg_rec = _step(em.scenario, "RECOVERY").check_requirements(em.engine)
    assert not ok_rec and "seal" in msg_rec.lower()

    fl = WebSession({"scenario_id": "failed_laryngoscopy"})
    assert fl.scenario is not None
    fl.engine.set_airway_mode("None")
    fl.engine.set_oral_airway(True)
    fl.engine.set_fgf(10.0, 0.0, 0.0)
    ok_help, msg_help = _step(fl.scenario, "OPTIMIZE_MASK_OXYGENATION").check_requirements(fl.engine)
    assert not ok_help and "facemask" in msg_help.lower()


def test_proactive_ett_ventilation_satisfies_induction_mask_ventilate():
    """Proactive ETT ventilation satisfies induction MASK_VENTILATE once gas targets are met."""
    ind = WebSession({"scenario_id": "induction_tiva"})
    assert ind.scenario is not None
    ind.engine.set_airway_mode("ETT")
    ind.engine.set_vent_settings(rr=12.0, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    ind.engine.set_vent_power(True)
    ind.engine.state.etco2_signal_valid = True
    ind.engine.state.display_etco2 = 35.0
    ind.engine.state.spo2_signal_valid = True
    ind.engine.state.display_spo2 = 99.0
    assert _step(ind.scenario, "MASK_VENTILATE").check_requirements(ind.engine)[0]


def test_last_seizure_step_requires_delivered_midazolam_infusion(advance_case):
    """LAST SEIZURE_O2 requires >= 5 mg/hr midazolam infusion with positive delivery time."""
    lc = WebSession({"scenario_id": "last_crisis"})
    assert lc.scenario is not None
    lc.engine.config.dt = 0.5
    advance_case(lc, 30.0, dt=1.0)
    outcomes_lc = {o.id: o for o in lc.scenario.outcomes}
    lc.engine.set_airway_mode("Mask")
    lc.engine.set_fgf(10.0, 0.0)
    treatment = _step(lc.scenario, "SEIZURE_O2")
    lc.engine.set_drug_rate("midazolam", 2.0)
    advance_case(lc, 1.0, dt=0.5)
    assert not treatment.check_requirements(lc.engine)[0]
    lc.engine.set_drug_rate("midazolam", 5.0)
    assert not treatment.check_requirements(lc.engine)[0]
    advance_case(lc, 1.0, dt=0.5)
    assert treatment.check_requirements(lc.engine)[0]
    assert not outcomes_lc["seizure_control"].check(lc.engine)


def test_emergence_does_not_credit_sga_exchange_as_extubation():
    """Emergence does not credit exchanging an ETT for an SGA as extubation."""
    from anasim.scenarios.emergence import _require_tube_removed

    em = WebSession({"scenario_id": "emergence_balanced"})
    assert em.scenario is not None
    em.engine.set_vent_power(False)
    outcomes_em = {o.id: o for o in em.scenario.outcomes}
    em.engine.set_airway_mode("SGA")
    em.engine.resp.state.apnea = False
    em.engine.state.display_bis = 92.0
    em.engine.state.loc = 0.0
    assert outcomes_em["extubation"].check(em.engine) is False
    assert _require_tube_removed(em.engine)[0] is False
    em.engine.set_airway_mode("Mask")
    em.engine.resp.state.apnea = False
    em.engine.state.display_bis = 92.0
    em.engine.state.loc = 0.0
    assert outcomes_em["extubation"].check(em.engine) is True
    assert _require_tube_removed(em.engine)[0] is True


@pytest.mark.clinical
def test_cardiac_arrest_credits_qualifying_va_ecmo_ecpr(advance_case):
    """Cardiac arrest credits qualifying VA-ECMO eCPR (Richardson 2021: >= 3 L/min, MAP >= 60, upper SaO2 >= 92%)
    across POST_ARREST and outcomes, prompting stop compressions while CPR remains active."""
    ca = WebSession({"scenario_id": "cardiac_arrest"})
    assert ca.scenario is not None
    ca.engine.config.dt = 0.5
    advance_case(ca, 32.0, dt=1.0)
    ca.engine.start_va_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=4.0, prime_volume_ml=0.0)
    ca.engine.set_chest_compressions(False)
    ca.engine.set_airway_mode("ETT")
    ca.engine.set_vent_power(True)
    ca.engine.state.map = 62.0
    ca.engine.state.upper_sao2 = 95.0
    ca.engine.state.display_etco2 = 12.0  # Low native pulmonary blood flow on VA-ECMO
    # With compressions still active on qualifying eCPR, guidance prompts stopping compressions.
    ca.engine.set_chest_compressions(True)
    ok_comp, msg_comp = _step(ca.scenario, "POST_ARREST").check_requirements(ca.engine)
    assert ok_comp is False and "stop compressions" in msg_comp.lower()
    ca.engine.set_chest_compressions(False)
    outcomes_ca = {o.id: o for o in ca.scenario.outcomes}
    assert _step(ca.scenario, "POST_ARREST").check_requirements(ca.engine)[0] is True
    assert outcomes_ca["rosc"].check(ca.engine) is True
    assert outcomes_ca["ventilation"].check(ca.engine) is True
    assert outcomes_ca["stability"].check(ca.engine) is True


@pytest.mark.invariant
def test_reusable_scenario_prepare_resets_closure_state(engine_factory):
    """Calling prepare() again on the same Scenario instance resets closure state without leaking prior runs."""
    # Running engines bypass conftest._SCENARIO_PREPARE_CACHE so Scenario.prepare() runs setup_engine directly.
    anaph = WebSession({"scenario_id": "anaphylaxis_response"})
    assert anaph.scenario is not None
    anaph.scenario.events[0].apply(anaph.engine)
    anaph.scenario.events[1].apply(anaph.engine)
    e2 = engine_factory(config=copy.deepcopy(anaph.engine.config), start=True)
    assert _step(anaph.scenario, "OBSERVE").check_requirements(e2)[0] is True
    anaph.scenario.prepare(e2)
    assert _step(anaph.scenario, "OBSERVE").check_requirements(e2)[0] is False
    assert e2.state.time == 0.0

    hem = WebSession({"scenario_id": "hemorrhage_response"})
    assert hem.scenario is not None
    hem.engine.state.art_map = hem.engine.state.map = 70.0
    hem.scenario.events[0].apply(hem.engine)  # Records start_map = 70 -> 0.8 * 70 = 56 mmHg threshold.
    e_hem = engine_factory(config=copy.deepcopy(hem.engine.config), start=True)
    e_hem.state.art_map = e_hem.state.map = 60.0
    assert _step(hem.scenario, "RECOGNIZE_SHOCK").check_requirements(e_hem)[0] is False
    hem.scenario.prepare(e_hem)
    assert e_hem.state.time == 0.0
    assert e_hem.state.blood_out_ml > 400.0
    e_hem.state.art_map = e_hem.state.map = 60.0
    assert _step(hem.scenario, "RECOGNIZE_SHOCK").check_requirements(e_hem)[0] is True

    sepsis = WebSession({"scenario_id": "sepsis_response"})
    assert sepsis.scenario is not None
    sepsis.scenario.events[0].apply(sepsis.engine)
    sepsis.scenario.events[1].apply(sepsis.engine)
    e_sep = engine_factory(config=copy.deepcopy(sepsis.engine.config), start=True)
    assert _step(sepsis.scenario, "OBSERVE").check_requirements(e_sep)[0] is True
    sepsis.scenario.prepare(e_sep)
    assert _step(sepsis.scenario, "OBSERVE").check_requirements(e_sep)[0] is False
    assert not sepsis.scenario.actions[0].available(e_sep)
    assert e_sep.state.time == 0.0 and e_sep.state.temp_c > 38.0

    last = WebSession({"scenario_id": "last_crisis"})
    assert last.scenario is not None
    last.scenario.events[1].apply(last.engine)
    e_last = engine_factory(config=copy.deepcopy(last.engine.config), start=True)
    assert _step(last.scenario, "OBSERVE").check_requirements(e_last)[0] is True
    assert "await last onset" not in _step(last.scenario, "STABILIZE_LAST").check_requirements(e_last)[1].lower()
    last.scenario.prepare(e_last)
    assert _step(last.scenario, "OBSERVE").check_requirements(e_last)[0] is False
    assert "await last onset" in _step(last.scenario, "STABILIZE_LAST").check_requirements(e_last)[1].lower()
    assert e_last.state.time == 0.0

    mh_scen = create_malignant_hyperthermia()
    mh_cfg = SimulationConfig(mode="steady_state", maint_type="balanced", disturbance_profile="stim_sustained_surgery")
    e_mh1 = engine_factory(config=copy.deepcopy(mh_cfg), start=True)
    mh_scen.prepare(e_mh1)  # Captures baseline RR 12 in closure.
    e_mh2 = engine_factory(config=copy.deepcopy(mh_cfg), start=True)
    e_mh2.set_vent_settings(rr=18, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    e_mh2.state.mv = 16.0
    assert "increase the ventilator" not in _step(mh_scen, "STOP_TRIGGERS").check_requirements(e_mh2)[1].lower()
    mh_scen.prepare(e_mh2)
    assert e_mh2.state.time == 0.0
    assert e_mh2.malignant_hyperthermia.active
    ok_mh, msg_mh = _step(mh_scen, "STOP_TRIGGERS").check_requirements(e_mh2)
    assert not ok_mh and "increase the ventilator" in msg_mh.lower()

    hs = WebSession({"scenario_id": "high_spinal"})
    assert hs.scenario is not None
    hs.scenario.events[1].apply(hs.engine)
    e_hs = engine_factory(config=copy.deepcopy(hs.engine.config), start=True)
    assert _step(hs.scenario, "OBSERVE").check_requirements(e_hs)[0] is True
    hs.scenario.prepare(e_hs)
    assert _step(hs.scenario, "OBSERVE").check_requirements(e_hs)[0] is False
    assert e_hs.state.time == 0.0


@pytest.mark.invariant
def test_preroll_scenario_rewinds_timestamps_and_clears_pending_ec_heat(engine_factory, advance_time):
    """preroll_scenario rewinds visible clock, clears stale arrest/shock timestamps, and zeroes pending EC heat."""
    from anasim.scenarios.base import preroll_scenario

    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=8), start=True)
    eng.charge_defibrillator(200.0)
    advance_time(eng, 10.0, dt=1.0, monitors=False)
    eng.defibrillate(synchronized=False)
    eng._last_rosc_time = 25.0
    eng.thermal.add_fluid_heat_j(100.0, 42.0, 37.0, is_blood=False, extracorporeal=True)
    preroll_scenario(eng, 10.0, dt=2.0, settle_s=2.0, sample_interval_s=5.0)
    assert eng.state.time == 0.0
    assert eng._last_rosc_time == -math.inf
    assert eng.defibrillator.last_shock is None
    assert eng.thermal._pending_ec_heat_j == 0.0


def test_cpb_weaning_step1_blocks_cardioplegia_washout_and_vf():
    """cpb_weaning step 1 prompts cardioplegia washout after unclamping and blocks progression during VF."""
    cpb = WebSession({"scenario_id": "cpb_weaning"})
    assert cpb.scenario is not None
    step1 = _step(cpb.scenario, "REWARM_AND_UNCLAMP")
    cpb.engine.state.temp_c = 36.8
    cpb.engine.set_cpb_cross_clamp(False)
    cpb.engine.extracorporeal.cardioplegia.protection = 0.6
    ok_unclamp, msg_unclamp = step1.check_requirements(cpb.engine)
    assert ok_unclamp is False and "washout" in msg_unclamp.lower()

    cpb.engine.extracorporeal.cardioplegia.protection = 0.0
    cpb.engine.set_rhythm("VFIB")
    assert not step1.check_requirements(cpb.engine)[0]


@pytest.mark.invariant
def test_preroll_scenario_ignores_sub_min_dt_remainders(engine_factory):
    """Sub-MIN_DT_S remainders in preroll_scenario do not raise ValueError."""
    from anasim.scenarios.base import preroll_scenario

    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    stepped: list[float] = []
    preroll_scenario(eng, duration_s=1.0000005, dt=0.5, on_step=lambda _e, d: stepped.append(d))
    assert eng.state.time == 0.0
    assert sum(stepped) == pytest.approx(1.0, abs=1e-5)


def test_transient_rosc_refibrillation_credits_post_second_shock_epinephrine(engine_factory):
    """Recurrent arrest reopens post-second-shock epinephrine credit, while toggling compressions in ROSC does not."""
    from anasim.core.action_log import (
        ACTION_CIRCULATION_LOST,
        ACTION_CIRCULATION_RESTORED,
        ACTION_COMPRESSIONS,
        ACTION_DRUG_BOLUS,
        ACTION_EVENT_START,
        ACTION_SHOCK,
    )
    from anasim.core.clinical_actions import check_drug_administration
    from anasim.scenarios.cardiac_arrest import EVENT, _epinephrine_after_second_shock

    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=46), start=True)
    eng.actions.record(10.0, ACTION_EVENT_START, label=EVENT)
    eng.actions.record(20.0, ACTION_SHOCK, label="unsynchronized", amount=200.0)
    eng.actions.record(30.0, ACTION_CIRCULATION_RESTORED)
    eng.actions.record(35.0, ACTION_CIRCULATION_LOST)
    eng.actions.record(40.0, ACTION_COMPRESSIONS, label="on")
    eng.actions.record(50.0, ACTION_SHOCK, label="unsynchronized", amount=200.0)
    eng.actions.record(55.0, ACTION_DRUG_BOLUS, label="epi", amount=1000.0)
    eng.actions.record(65.0, ACTION_CIRCULATION_RESTORED)
    assert _epinephrine_after_second_shock(eng) is True

    # After ROSC, toggling compressions on/off while paused must not reopen epinephrine credit.
    rosc = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=46), start=False)
    rosc.actions.record(10.0, ACTION_EVENT_START, label=EVENT)
    rosc.actions.record(20.0, ACTION_SHOCK, label="unsynchronized", amount=200.0)
    rosc.actions.record(30.0, ACTION_SHOCK, label="unsynchronized", amount=200.0)
    rosc.actions.record(40.0, ACTION_SHOCK, label="unsynchronized", amount=200.0)
    rosc._record_circulation_restored(45.0)
    rosc.state.time = 45.0
    rosc.set_chest_compressions(True)
    rosc.set_chest_compressions(False)
    fb = check_drug_administration(rosc, "epi", amount=1000.0)
    rosc.give_drug_bolus("epi", 1000.0)
    assert fb is not None and fb.code == "epinephrine_after_rosc"
    assert _epinephrine_after_second_shock(rosc) is False


def test_scenario_delivery_ordering_and_exam_alignment(advance_time):
    """Anaphylaxis/PE require infusion delivery; protamine ACT and VV ECMO enforce action order and delivery;
    induction readiness aligns with neuro exam responsiveness."""
    from anasim.core.exam import perform_patient_exam
    from anasim.scenarios.anaphylaxis import create_anaphylaxis_scenario
    from anasim.scenarios.extracorporeal import (
        _baseline_act_before_protamine,
        _require_post_protamine_act,
        _require_vv_abg_confirmed,
        _require_vv_active,
        _require_vv_started,
        _vv_stable,
    )
    from anasim.scenarios.induction import _require_intubation_depth, _require_loc
    from anasim.scenarios.thoracic_embolism import _pe_anticoagulated, _pressor_used

    # 1. Anaphylaxis and PE: paused start/stop infusion gives zero credit; completed infusion and bolus pass.
    ana = WebSession({"scenario_id": "anaphylaxis_response", "practice_mode": "independent"})
    ana_epi = _step(create_anaphylaxis_scenario(), "EPINEPHRINE")
    ana.engine.start_anaphylaxis()
    ana.engine.stop()
    ana.engine.set_drug_rate("epi", 5.0)
    ana.engine.set_drug_rate("epi", 0.0)
    ana.engine.set_fgf(10.0, 0.0, 0.0)
    assert not ana_epi.check_requirements(ana.engine)[0]
    ana.engine.set_drug_rate("epi", 5.0)
    ana.engine.start()
    advance_time(ana.engine, 1.0, dt=1.0, monitors=False)
    ana.engine.set_drug_rate("epi", 0.0)
    assert ana_epi.check_requirements(ana.engine)[0]
    ana_bolus = WebSession({"scenario_id": "anaphylaxis_response", "practice_mode": "independent"})
    ana_bolus.engine.start_anaphylaxis()
    ana_bolus.engine.stop()
    ana_bolus.engine.set_fgf(10.0, 0.0, 0.0)
    ana_bolus.engine.give_drug_bolus("epi", 50.0)
    assert ana_epi.check_requirements(ana_bolus.engine)[0]

    pe = WebSession({"scenario_id": "pulmonary_embolism", "practice_mode": "independent"})
    pe.engine.start_pulmonary_embolism(obstruction=0.62)
    pe.engine.stop()
    pe.engine.set_drug_rate("heparin", 1000.0)
    pe.engine.set_drug_rate("heparin", 0.0)
    pe.engine.set_drug_rate("nore", 5.0)
    pe.engine.set_drug_rate("nore", 0.0)
    assert not _pe_anticoagulated(pe.engine)
    assert not _pressor_used(pe.engine, "pulmonary_embolism")
    pe.engine.set_drug_rate("heparin", 1000.0)
    pe.engine.set_drug_rate("nore", 5.0)
    pe.engine.start()
    advance_time(pe.engine, 1.0, dt=1.0, monitors=False)
    pe.engine.set_drug_rate("heparin", 0.0)
    pe.engine.set_drug_rate("nore", 0.0)
    # 1 s of a 1,000 U/hr heparin drip (~0.28 U) and 0.083 mcg norepinephrine are negligible.
    assert not _pe_anticoagulated(pe.engine)
    assert not _pressor_used(pe.engine, "pulmonary_embolism")
    pe.engine.set_drug_rate("nore", 5.0)
    advance_time(pe.engine, 8.0, dt=1.0, monitors=False)
    pe.engine.set_drug_rate("nore", 0.0)
    assert _pressor_used(pe.engine, "pulmonary_embolism")
    pe_bolus = WebSession({"scenario_id": "pulmonary_embolism", "practice_mode": "independent"})
    pe_bolus.engine.start_pulmonary_embolism(obstruction=0.62)
    pe_bolus.engine.stop()
    pe_bolus.engine.give_drug_bolus("heparin", 5000.0)
    pe_bolus.engine.give_drug_bolus("phenyl", 100.0)
    assert _pe_anticoagulated(pe_bolus.engine)
    assert _pressor_used(pe_bolus.engine, "pulmonary_embolism")

    # 2. Protamine reversal: ordered ACT before first dose (with result ready) and repeat after final dose/stop.
    prot = WebSession({"scenario_id": "protamine_reversal"})
    prot.engine.stop()
    prot.engine.give_drug_bolus("protamine", 20.0)
    prot.engine.measure_act()
    prot.engine.start()
    advance_time(prot.engine, 65.0, dt=1.0, monitors=False)
    assert not _baseline_act_before_protamine(prot.engine)

    prot2 = WebSession({"scenario_id": "protamine_reversal"})
    prot2.engine.measure_act()
    prot2.engine.start()
    advance_time(prot2.engine, 10.0, dt=1.0, monitors=False)  # ACT not yet ready (60 s turnaround)
    prot2.engine.give_drug_bolus("protamine", 20.0)
    advance_time(prot2.engine, 60.0, dt=1.0, monitors=False)
    assert not _baseline_act_before_protamine(prot2.engine)
    # Repeat ACT drawn before final protamine stop at same paused timestamp must not count.
    prot2.engine.stop()
    prot2.engine.set_drug_rate("protamine", 20.0)
    prot2.engine.measure_act()
    prot2.engine.set_drug_rate("protamine", 0.0)
    prot2.engine.start()
    advance_time(prot2.engine, 65.0, dt=1.0, monitors=False)
    assert not _require_post_protamine_act(prot2.engine)[0]

    # 3. VV ECMO: 100% sweep FiO2 at initiation, actual delivery after start, and post-start ABG order.
    vv = WebSession({"scenario_id": "vv_ecmo_ards"})
    vv.engine.stop()
    vv.engine.draw_blood_gas("arterial")  # Drawn just before starting VV ECMO while paused
    vv.engine.start_vv_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, sweep_fio2=0.21)
    assert not _require_vv_started(vv.engine)[0]
    vv.engine.set_ecmo_fio2(1.0)
    assert _require_vv_started(vv.engine)[0]
    vv.engine.start()
    advance_time(vv.engine, 125.0, dt=1.0, monitors=False)
    assert not _require_vv_abg_confirmed(vv.engine)[0]
    vv.engine.draw_blood_gas("arterial")
    advance_time(vv.engine, 125.0, dt=1.0, monitors=False)
    assert _require_vv_abg_confirmed(vv.engine)[0]
    # Interrupting blood flow or sweep gas separately fails active delivery and stability.
    vv.engine.set_ecmo_flow(0.0)
    assert not _require_vv_active(vv.engine)[0] and not _vv_stable(vv.engine)
    vv.engine.set_ecmo_flow(4.5)
    vv.engine.set_ecmo_sweep(0.0)
    assert not _require_vv_active(vv.engine)[0] and not _vv_stable(vv.engine)
    vv.engine.set_ecmo_sweep(4.0)
    assert _require_vv_active(vv.engine)[0]
    # Restarting VV ECMO invalidates pre-restart ABG credit.
    vv.engine.stop_extracorporeal()
    vv.engine.start_vv_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, sweep_fio2=1.0)
    assert not _require_vv_abg_confirmed(vv.engine)[0]

    # 4. Induction readiness aligns with neuro exam during both onset and propofol washout.
    ind = WebSession({"scenario_id": "induction_balanced"})
    ind.engine.set_airway_mode("Mask")
    ind.engine.set_fgf(10.0, 0.0, 0.0)
    ind.engine.set_apl_valve(20.0)
    ind.engine.set_bag_mask_ventilation(True)
    ind.engine.start()
    ind.engine.give_drug_bolus("propofol", 140.0)
    advance_time(ind.engine, 55.0, dt=1.0, monitors=False)
    advance_time(ind.engine, 5.0, dt=1.0, monitors=True)
    assert _require_loc(ind.engine)[0]
    assert "unresponsive" in perform_patient_exam(ind.engine, "neuro").summary.lower()
    # During washout, lagging BIS < 65 must not pass while neuro exam is still responsive to voice.
    advance_time(ind.engine, 420.0, dt=2.0, monitors=False)
    ind.engine.state.display_bis = 64.0
    neuro = perform_patient_exam(ind.engine, "neuro").summary.lower()
    assert "unresponsive" not in neuro
    assert not _require_loc(ind.engine)[0]
    assert not _require_intubation_depth(ind.engine)[0]


@pytest.mark.invariant
def test_cardiac_arrest_scenario_engine_supports_deepcopy(advance_time):
    """Cardiac arrest scenario RNG wrapper preserves copy.deepcopy compatibility after VF onset."""
    from anasim.scenarios.cardiac_arrest import _RefractoryShockRNG

    sess = WebSession({"scenario_id": "cardiac_arrest"})
    assert sess.scenario is not None
    sess.engine.config.dt = 0.5
    sess.engine.start()
    sess.scenario.events[0].apply(sess.engine)
    assert sess.engine.hemo.rhythm_type == RhythmType.VFIB
    assert isinstance(sess.engine._shock_rng, _RefractoryShockRNG)
    cloned = copy.deepcopy(sess.engine)
    assert cloned.hemo.rhythm_type == RhythmType.VFIB
    assert isinstance(cloned._shock_rng, _RefractoryShockRNG)
    advance_time(cloned, 0.5, dt=0.5, monitors=True)
    assert math.isfinite(cloned.state.map)


@pytest.mark.invariant
def test_va_ecmo_restart_preserves_harlequin_regional_blood_gases():
    """Stopping and restarting peripheral VA ECMO with zero prime preserves regional arterial gases
    and differential hypoxemia rather than snapping upper-body blood to systemic arterial gas."""
    sess = WebSession({"scenario_id": "va_ecmo_harlequin", "practice_mode": "independent"})
    eng = sess.engine
    assert sess.scenario is not None and sess.case_run is not None
    upper_before = eng.state.upper_sao2
    radial_before = eng.draw_blood_gas(site="right_radial").pao2
    assert upper_before < 90.0 and radial_before < 65.0

    flow = eng.extracorporeal.state.blood_flow_l_min
    sweep = eng.extracorporeal.state.sweep_gas_l_min
    fio2 = eng.extracorporeal.state.sweep_fio2
    eng.stop_extracorporeal(reinfuse=False)
    assert eng.resp.has_regional_arterial_pools
    assert eng.state.upper_sao2 == pytest.approx(upper_before, abs=0.5)
    eng.start_va_ecmo(
        blood_flow_l_min=flow,
        sweep_gas_l_min=sweep,
        sweep_fio2=fio2,
        prime_volume_ml=0.0,
    )
    radial_after = eng.draw_blood_gas(site="right_radial").pao2
    assert eng.state.upper_sao2 == pytest.approx(upper_before, abs=0.5)
    assert radial_after == pytest.approx(radial_before, abs=2.0)
    sess.case_run.observe(0.0, force=True)
    outcomes = {o.id: o.check(eng) for o in sess.scenario.outcomes}
    assert outcomes["upper_sao2"] is False
    assert outcomes["stability"] is False


@pytest.mark.clinical
def test_last_contraindicated_drugs_avoided_rules(engine_factory, advance_time):
    """LAST contraindicated-drug scoring flags vasopressin, calcium channel blockers (nicardipine),
    neuraxial local anesthetics, epinephrine > 1 mcg/kg, and propofol once cardiovascular
    compromise develops (Neal 2018 Table 5)."""
    avoided_outcome = next(o for o in create_last_crisis().outcomes if o.id == "avoided_contraindicated")

    base = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=7), start=True)
    base.set_airway_mode("ETT")
    base.set_fgf(10.0, 0.0, 0.0)
    base.set_vent_power(True)
    base.trigger_last_crisis("bupivacaine", 80.0)
    advance_time(base, 20.0, dt=1.0, monitors=False)
    assert _contraindicated_drugs_avoided(base) is True
    assert avoided_outcome.check(base) is True

    vaso_inf = copy.deepcopy(base)
    vaso_inf.set_drug_rate("vaso", 0.04)
    advance_time(vaso_inf, 1.0, dt=1.0, monitors=False)
    assert _contraindicated_drugs_avoided(vaso_inf) is False
    vaso_inf.set_drug_rate("vaso", 0.0)
    assert _contraindicated_drugs_avoided(vaso_inf) is False

    nic_inf = copy.deepcopy(base)
    nic_inf.set_drug_rate("nicardipine", 5.0)
    advance_time(nic_inf, 1.0, dt=1.0, monitors=False)
    assert _contraindicated_drugs_avoided(nic_inf) is False
    nic_inf.set_drug_rate("nicardipine", 0.0)
    assert _contraindicated_drugs_avoided(nic_inf) is False

    base.place_epidural(True)
    base.give_epidural_bolus(drug="ropivacaine", volume_ml=5.0, concentration_pct=0.2)
    assert _contraindicated_drugs_avoided(base) is False

    small = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=19),
        start=True, weight=50.0, height=160.0, sex="female",
    )
    small.trigger_last_crisis("bupivacaine", 80.0)
    advance_time(small, 20.0, dt=1.0, monitors=False)
    small.give_drug_bolus("epi", 50.0)
    assert _contraindicated_drugs_avoided(small) is True
    small.give_drug_bolus("epi", 100.0)
    assert _contraindicated_drugs_avoided(small) is False

    prop_eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=21), start=True)
    prop_eng.trigger_last_crisis("bupivacaine", 80.0)
    advance_time(prop_eng, 1.0, dt=1.0, monitors=False)
    assert prop_eng.toxicity.conduction_block < 0.15 and prop_eng.toxicity.contractility_loss < 0.15
    prop_eng.give_drug_bolus("propofol", 100.0)
    assert _contraindicated_drugs_avoided(prop_eng) is True
    advance_time(prop_eng, 40.0, dt=1.0, monitors=False)
    assert prop_eng.toxicity.conduction_block >= 0.15 or prop_eng.toxicity.contractility_loss >= 0.15
    prop_eng.give_drug_bolus("propofol", 80.0)
    assert _contraindicated_drugs_avoided(prop_eng) is False
    assert avoided_outcome.check(prop_eng) is False


def test_del_nido_cardioplegia_triggers_lidocaine_warning_in_last():
    """del Nido cardioplegia triggers lidocaine_in_last feedback and fails LAST contraindicated-drug scoring."""
    sess = WebSession({"mode": "steady_state"})
    sess.engine.start()
    sess.engine.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=3.0)
    sess.engine.set_cpb_cross_clamp(True)
    sess.engine.trigger_last_crisis("bupivacaine", 80.0)
    res = json.loads(sess.command("cardioplegia_dose", json.dumps({"protocol": "del_nido"})))
    assert res["feedback"]["code"] == "lidocaine_in_last"
    assert _contraindicated_drugs_avoided(sess.engine) is False


def _build_scenario(scenario_id: str):
    return next(s for s in SCENARIO_REGISTRY if s.id == scenario_id).builder()


def test_last_crisis_accepts_va_ecmo_and_right_radial_abg_rescue(engine_factory, advance_time):
    """Refractory LAST arrest rescued on VA-ECMO with right-radial ABG satisfies STABILIZE_LAST and debrief."""
    scenario = create_last_crisis()
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=31))
    scenario.prepare(eng)
    eng.start()
    eng.set_airway_mode("ETT")
    eng.set_vent_power(True)
    eng.give_epidural_bolus(drug="bupivacaine", volume_ml=12.0, concentration_pct=0.5, accidental_intravascular=True)
    advance_time(eng, 18.0, dt=0.5, monitors=False)
    eng.give_drug_bolus("midazolam", 4.0)
    eng.give_lipid_emulsion(100.0)
    eng.set_lipid_infusion(15.0)
    eng.set_rhythm("VFIB")
    eng.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, sweep_fio2=1.0, prime_volume_ml=0.0)
    advance_time(eng, 20.0, dt=1.0, monitors=False)
    eng.draw_blood_gas("right_radial")
    advance_time(eng, 115.0, dt=2.0, monitors=False)
    advance_time(eng, 10.0, dt=1.0, monitors=True)
    eng.set_drug_rate("nore", 8.0)
    advance_time(eng, 20.0, dt=1.0, monitors=True)
    stab_step = next(s for s in scenario.steps if s.id == "STABILIZE_LAST")
    stab_outcome = next(o for o in scenario.outcomes if o.id == "stabilized")
    ok, msg = stab_step.check_requirements(eng)
    assert ok, msg
    assert stab_outcome.check(eng) is True


@pytest.mark.parametrize("escalation", ["vv", "central_va"])
def test_va_ecmo_harlequin_accepts_vv_and_central_va_escalation_at_protective_fio2(
    engine_factory, advance_time, escalation,
):
    """Converting Harlequin to VV-ECMO or central VA-ECMO at protective FiO2 satisfies CORRECT_HARLEQUIN."""
    scenario = _build_scenario("va_ecmo_harlequin")
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=32), start=False)
    scenario.prepare(eng)
    eng.start()
    assert eng.circuit.composition.fio2 < 0.60
    if escalation == "vv":
        eng.start_vv_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=5.0, sweep_fio2=1.0, prime_volume_ml=0.0)
    else:
        eng.start_va_ecmo(
            blood_flow_l_min=4.5, sweep_gas_l_min=5.0, sweep_fio2=1.0, cannulation="central", prime_volume_ml=0.0,
        )
    advance_time(eng, 30.0, dt=2.0, monitors=False)
    advance_time(eng, 15.0, dt=1.0, monitors=True)
    assert eng.state.spo2_signal_valid
    correct_step = next(s for s in scenario.steps if s.id == "CORRECT_HARLEQUIN")
    lung_outcome = next(o for o in scenario.outcomes if o.id == "lung_optimized")
    ok, msg = correct_step.check_requirements(eng)
    assert ok, msg
    assert lung_outcome.check(eng) is True


@pytest.mark.parametrize(
    ("scenario_id", "step_id", "outcome_id"),
    [
        ("cardiac_arrest", "POST_ARREST", "ventilation"),
        ("pulmonary_embolism", "STABILIZE_PE", "stabilized"),
        ("venous_air_embolism", "STABILIZE_VAE", "stabilized"),
    ],
)
def test_full_cpb_bypass_with_ventilator_off_accepted_across_arrest_pe_and_vae(
    engine_factory, advance_time, scenario_id, step_id, outcome_id,
):
    """Full CPB with ventilator off (pulmonary_flow == 0) passes stabilization steps and debrief outcomes."""
    scenario = _build_scenario(scenario_id)
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=33), start=False)
    scenario.prepare(eng)
    eng.start()
    scenario.events[0].apply(eng)
    if scenario_id == "venous_air_embolism":
        eng.stop_venous_air_embolism()
    eng.give_drug_bolus("heparin", 25000.0)
    eng.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, sweep_fio2=1.0, prime_volume_ml=0.0)
    eng.set_cpb_cross_clamp(True)
    eng.set_cpb_cardioplegia(True)
    eng.set_vent_power(False)
    advance_time(eng, 20.0, dt=1.0, monitors=False)
    eng.draw_blood_gas("arterial")
    advance_time(eng, 110.0, dt=2.0, monitors=False)
    advance_time(eng, 15.0, dt=1.0, monitors=True)
    assert eng.hemo.state.pulmonary_flow <= 0.1
    step = next(s for s in scenario.steps if s.id == step_id)
    outcome = next(o for o in scenario.outcomes if o.id == outcome_id)
    ok, msg = step.check_requirements(eng)
    assert ok, msg
    assert outcome.check(eng) is True


def test_hemorrhage_and_sepsis_accept_equivalent_vasopressors(engine_factory, advance_time):
    """hemorrhage_response accepts vasopressin/epi infusions and phenylephrine boluses;
    sepsis_response accepts non-NE early pressors in RECOGNIZE_WARM_SHOCK."""
    hem = _build_scenario("hemorrhage_response")
    hem_base = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=34), start=False)
    hem.prepare(hem_base)
    hem_base.start()
    hem.events[0].apply(hem_base)
    hem_base.hemo.add_volume(-1000.0)
    advance_time(hem_base, 5.0, dt=0.5, monitors=False)
    rec_step = next(s for s in hem.steps if s.id == "RECOGNIZE_SHOCK")
    vp_step = next(s for s in hem.steps if s.id == "START_VASOPRESSOR")
    for action_kind in ("vaso_inf", "epi_inf", "phenyl_bolus"):
        eng = copy.deepcopy(hem_base)
        if action_kind == "vaso_inf":
            eng.set_drug_rate("vaso", 0.04)
        elif action_kind == "epi_inf":
            eng.set_drug_rate("epi", 5.0)
        else:
            eng.give_drug_bolus("phenyl", 100.0)
        assert rec_step.check_requirements(eng)[0] is True
        assert vp_step.check_requirements(eng)[0] is True

    sep = _build_scenario("sepsis_response")
    s_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=35), start=False)
    sep.prepare(s_eng)
    s_eng.start()
    sep.events[0].apply(s_eng)
    s_eng.set_drug_rate("vaso", 0.04)
    rec_warm = next(s for s in sep.steps if s.id == "RECOGNIZE_WARM_SHOCK")
    assert rec_warm.check_requirements(s_eng)[0] is True


def test_mh_preroll_refreshes_nibp_high_map_alarm():
    """Prerolled NIBP MAP above threshold raises the MAP high alarm immediately at t=0."""
    mh_sess = WebSession({"scenario_id": "malignant_hyperthermia", "arterial_line_enabled": False})
    assert mh_sess.engine.state.nibp_map > mh_sess.engine.alarms.thresholds["MAP_max"]
    assert mh_sess.engine.state.alarms["MAP"]["high"] is True


@pytest.mark.invariant
def test_mh_ventilation_target_tapers_smoothly_across_copd_threshold(engine_factory):
    """MH STOP_TRIGGERS minute-ventilation cap binds on larger patients and tapers smoothly across COPD 0.49 -> 0.50."""
    scen = _build_scenario("malignant_hyperthermia")
    e = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=2),
        start=False, weight=100.0, height=185.0, copd_severity=0.0,
    )
    scen.prepare(e)
    e.set_vaporizer(0.0)
    e.set_fgf(10.0, 0.0, 0.0)
    e.set_drug_rate("propofol", 100.0)
    e.set_vent_settings(rr=14.0, vt=0.50, peep=5.0, ie="1:2", mode="VCV")
    vent_step = next(s for s in scen.steps if s.id == "STOP_TRIGGERS")
    targets = {}
    for copd in (0.0, 0.49, 0.50, 0.7):
        e.patient.copd_severity = copd
        _, msg = vent_step.check_requirements(e)
        mv_part = next(part for part in msg.split(", ") if "Minute ventilation:" in part)
        target_str = mv_part.split("/")[1].split("+")[0]
        targets[copd] = float(target_str)
    assert targets[0.0] > targets[0.7] + 1.0
    assert abs(targets[0.50] - targets[0.49]) <= 0.2


def test_bag_mask_started_rejects_sub_deliverable_apl_floor(engine_factory):
    """require_bag_mask_started accepts normal APL settings and rejects sub-deliverable APL values."""
    from anasim.scenarios.base import require_bag_mask_started

    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=36), start=True)
    eng.set_airway_mode("Mask")
    eng.set_vent_power(False)
    eng.set_apl_valve(20.0)
    eng.set_bag_mask_ventilation(True)
    assert require_bag_mask_started(eng)[0] is True
    eng.set_apl_valve(0.2)
    ok_apl, msg_apl = require_bag_mask_started(eng)
    assert not ok_apl and "apl" in msg_apl.lower()


def test_pe_stabilization_requires_adequate_va_ecmo_flow_floor(engine_factory):
    """PE obstruction bypass requires VA-ECMO flow above the minimum perfusion floor."""
    from anasim.scenarios.thoracic_embolism import _check_embolism_stable

    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=36), start=True)
    eng.set_airway_mode("ETT")
    eng.set_vent_power(True)
    eng.set_vent_settings(mode="VCV", rr=12.0, vt=0.45, peep=5.0, ie="1:2")
    eng.state.display_spo2 = 98.0
    eng.state.spo2_signal_valid = True
    eng.state.display_etco2 = 34.0
    eng.state.etco2_signal_valid = True
    eng.state.art_map = 75.0
    eng.start_va_ecmo(blood_flow_l_min=3.0, sweep_gas_l_min=2.0, prime_volume_ml=0.0)
    ok_hi, msg_hi = _check_embolism_stable(
        eng,
        event_name="pulmonary_embolism",
        resolved=True,
        unresolved_msg="x",
        obstruction=0.60,
        max_obstruction=0.30,
        obstruction_msg="obstructed",
        min_etco2=24.0,
    )
    assert ok_hi, msg_hi
    eng.set_ecmo_flow(0.5)
    ok_lo, msg_lo = _check_embolism_stable(
        eng,
        event_name="pulmonary_embolism",
        resolved=True,
        unresolved_msg="x",
        obstruction=0.60,
        max_obstruction=0.30,
        obstruction_msg="obstructed",
        min_etco2=24.0,
    )
    assert not ok_lo and "obstructed" in msg_lo.lower()


def test_tiva_emergence_readiness_does_not_require_bis_over_80_once_awake(advance_time):
    """Young TIVA emergence reaches extubation readiness at LOC < 0.20 even with BIS in the 70s."""
    sess = WebSession({"scenario_id": "emergence_tiva", "age": 25, "weight": 60, "height": 165, "sex": "female"})
    e = sess.engine
    e.start()
    e.give_drug_bolus("sugammadex", 2.0 * e.patient.weight)
    advance_time(e, 120.0, dt=5.0, monitors=False)
    sess.command("nmb_measure")
    e.set_drug_rate("propofol", 0.0)
    e.set_drug_rate("remi", 0.0)
    e.set_fgf(8.0, 0.0, 0.0)
    assert sess.scenario is not None
    readiness = next(step for step in sess.scenario.steps if step.id == "EXTUBATION_READINESS")
    ready_bis = None
    for _ in range(450):
        advance_time(e, 2.0, dt=2.0, monitors=False)
        if e.vent.is_on and e.resp.state.neural_rr > 1.0:
            e.set_vent_power(False)
        if readiness.check_requirements(e)[0]:
            ready_bis = e.state.display_bis
            break
    assert ready_bis is not None
    assert ready_bis < 80.0
    assert e.state.loc < 0.20


def test_elderly_gentle_induction_does_not_stall_on_lagged_bis(advance_time):
    """80y F gentle balanced induction passes CONFIRM_LOC and WAIT_PARALYSIS on LOC + TOF despite lagged BIS."""
    sess = WebSession({"scenario_id": "induction_balanced", "age": 80, "weight": 60, "height": 160, "sex": "female"})
    e = sess.engine
    e.start()
    e.set_airway_mode("Mask")
    e.set_fgf(10.0, 0.0, 0.0)
    e.give_drug_bolus("fentanyl", 90.0)
    for _ in range(60):
        advance_time(e, 2.0, dt=2.0, monitors=False)
        if e.state.et_o2 >= 85.0:
            break
    e.give_drug_bolus("propofol", 60.0)
    assert sess.scenario is not None
    confirm_loc = next(step for step in sess.scenario.steps if step.id == "CONFIRM_LOC")
    wait_par = next(step for step in sess.scenario.steps if step.id == "WAIT_PARALYSIS")

    loc_sec = None
    for sec in range(2, 62, 2):
        advance_time(e, 2.0, dt=2.0, monitors=False)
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
        advance_time(e, 2.0, dt=2.0, monitors=False)
        if e.state.time - last_nmb >= 15.0:
            sess.command("nmb_measure")
            last_nmb = e.state.time
        if wait_par.check_requirements(e)[0]:
            par_sec = sec
            break
    assert par_sec is not None and par_sec <= 100
    assert e.state.display_bis > 60.0


def test_mh_stop_triggers_not_gated_behind_tiva_and_rejects_solo_dex(advance_time):
    """MH STOP_TRIGGERS does not require TIVA before dantrolene, and solo dexmedetomidine does not
    satisfy non-triggering GA maintenance."""
    mh = WebSession({"scenario_id": "malignant_hyperthermia"})
    assert mh.case_run is not None and mh.scenario is not None
    e = mh.engine
    e.start()
    mh.case_run.before_step()
    advance_time(e, 2.0, dt=2.0, monitors=False)
    e.set_vaporizer(0.0)
    e.set_fgf(10.0, 0.0, 0.0)
    e.vent.update_settings(rr=28.0)
    advance_time(e, 20.0, dt=2.0, monitors=False)
    stop_triggers = next(step for step in mh.scenario.steps if step.id == "STOP_TRIGGERS")
    stabilize = next(step for step in mh.scenario.steps if step.id == "STABILIZE")
    assert stop_triggers.check_requirements(e)[0]
    assert not stabilize.check_requirements(e)[0]

    e.set_drug_rate("dexmedetomidine", 0.7)
    outcomes_dex = {o.id: o.check(e) for o in mh.scenario.outcomes}
    assert outcomes_dex["anesthesia"] is False


def test_last_prioritizes_ventilation_before_lipid_rescue():
    """LAST walkthrough prioritizes airway and ventilation before lipid rescue."""
    last = create_last_crisis()
    ids = [step.id for step in last.steps]
    assert ids.index("AIRWAY_VENT") < ids.index("LIPID_RESCUE")


def test_solo_dexmedetomidine_does_not_satisfy_ga_intubation_or_pre_emergence_depth(engine_factory, advance_time):
    """Solo dexmedetomidine lowers BIS without satisfying GA intubation or pre-emergence depth gates."""
    from anasim.scenarios.emergence import _require_pre_emergence_depth
    from anasim.scenarios.induction import _require_intubation_depth

    dex = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=69), start=True)
    dex.give_drug_bolus("dexmedetomidine", 100.0)
    dex.set_drug_rate("dexmedetomidine", 6.0)
    advance_time(dex, 120.0, dt=1.0, monitors=False)
    assert dex.state.display_bis < 60.0
    assert _require_intubation_depth(dex)[0] is False
    assert _require_pre_emergence_depth(dex)[0] is False


def test_vv_ecmo_decarboxylation_uses_37c_abg_paco2_in_febrile_patient(engine_factory):
    """Febrile vv_ecmo_ards decarboxylation outcome aligns with 37 C ABG pa_co2_37 rather than in-vivo pa_co2."""
    from anasim.scenarios.extracorporeal import create_vv_ecmo_ards

    vv_scen = create_vv_ecmo_ards()
    vv_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=70), start=True, baseline_temp=39.5)
    vv_eng.start_vv_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    vv_eng.resp.state.pa_co2_37 = 49.0
    vv_eng.state.pa_co2 = 54.5
    bg_vv = vv_eng.draw_blood_gas()
    vv_eng.state.time = bg_vv.ready_at + 1.0
    decarb = next(o for o in vv_scen.outcomes if o.id == "decarboxylation")
    assert decarb.check(vv_eng) is True


def test_sepsis_scenario_preseed_establishes_metabolic_acidosis_base_deficit():
    """Sepsis scenario pre-seed produces a measurable metabolic base deficit and updates base removal."""
    sep = WebSession({"scenario_id": "sepsis_response"}).engine
    assert sep.state.base_excess < -1.0
    assert sep.lactate._base_removed_mmol > 0.0


def test_vae_preexisting_durant_and_mh_oxygenator_trigger(advance_case):
    """VAE on a patient starting left_lateral still requires a post-onset action, and MH trigger
    outcome remains unmet while CPB oxygenator sweep sevoflurane is active."""
    vae = WebSession({
        "scenario_id": "venous_air_embolism",
        "sex": "female",
        "age": 30,
        "gestational_age_weeks": 36,
    })
    assert vae.scenario is not None
    ve = vae.engine
    assert ve.hemo.position == "sitting"
    assert ve.hemo.head_hydrostatic_offset_mmhg > 15.0
    ve.set_position("left_lateral")
    vae.scenario.events[0].apply(ve)
    pod = next(o for o in vae.scenario.outcomes if o.id == "pressor_or_durant")
    assert pod.check(ve) is False
    ve.give_drug_bolus("ephedrine", 10.0)
    assert pod.check(ve) is True

    mh = WebSession({"scenario_id": "malignant_hyperthermia"})
    advance_case(mh, 5.0, dt=1.0)
    mh.apply_command("vaporizer", {"percent": 0.0})
    mh.apply_command("drug_bolus", {"key": "heparin", "amount": 25000})
    mh.apply_command("extracorporeal_start", {"mode": "cpb"})
    mh.apply_command("extracorporeal_settings", {"sweep_sevo": 3.0})
    advance_case(mh, 10.0, dt=1.0)
    assert mh.engine.pk_sevo.last_exhaust_fraction > 0.0
    assert mh.scenario is not None
    triggers = next(o for o in mh.scenario.outcomes if o.id == "triggers")
    assert not triggers.check(mh.engine)
    mh.apply_command("extracorporeal_settings", {"sweep_sevo": 0.0})
    assert triggers.check(mh.engine)


@pytest.mark.invariant
def test_o2_preopened_cylinder_sepsis_paused_cancel_and_last_canceled_propofol(advance_time):
    """O2 pipeline failure preserves a pre-opened backup cylinder, paused NE start/stop fails
    sepsis recognition, and paused propofol start/cancel does not fail LAST contraindicated avoidance."""
    from anasim.scenarios.last_crisis import _contraindicated_drugs_avoided

    s_o2 = WebSession({"scenario_id": "oxygen_supply_failure"})
    assert s_o2.case_run is not None
    s_o2.engine.start()
    s_o2.engine.set_cylinder_valve("o2", True)
    for _ in range(70):
        s_o2.case_run.before_step()
        s_o2.engine.step(0.5)
        s_o2.case_run.observe(0.5)
    assert s_o2.engine.circuit.gas_supply.o2.cylinder_valve_open is True
    assert s_o2.engine.circuit.oxygen_supply_connected is True
    assert s_o2.case_run.scenario.outcomes[0].check(s_o2.engine) is True

    s_sep = WebSession({"scenario_id": "sepsis_response"})
    s_sep.engine.start_sepsis()
    s_sep.engine.set_drug_rate("nore", 0.05)
    s_sep.engine.set_drug_rate("nore", 0.0)
    assert s_sep.case_run is not None
    recog = next(st for st in s_sep.case_run.scenario.steps if st.id == "RECOGNIZE_WARM_SHOCK")
    assert recog.check_requirements(s_sep.engine)[0] is False

    s_last = WebSession({"scenario_id": "last_crisis", "tci_enabled": True})
    s_last.engine.start()
    s_last.engine.trigger_last_crisis("bupivacaine", 80.0)
    advance_time(s_last.engine, 35.0, dt=1.0, monitors=False)
    s_last.engine.stop()
    s_last.engine.set_drug_rate("propofol", 150.0)
    s_last.engine.set_drug_rate("propofol", 0.0)
    assert _contraindicated_drugs_avoided(s_last.engine) is True


@pytest.mark.invariant
def test_emergence_spontaneous_stability_briefings_and_extracorporeal_arterial_line_specs(engine_factory):
    """Emergence stability requires unassisted spontaneous breathing, harlequin/LAST briefings
    are patient-agnostic, extracorporeal specs declare arterial_line, vv_ecmo_ards starts
    hypercapnic and rejects stale ABGs, and sepsis vasopressor credit requires positive delivery
    time."""
    from anasim.core.state import AirwayType
    from anasim.scenarios.emergence import create_emergence
    from anasim.scenarios.extracorporeal import create_va_ecmo_harlequin
    from anasim.scenarios.last_crisis import create_last_crisis

    em_scen = create_emergence()
    em_stab = next(o for o in em_scen.outcomes if o.id == "stability")
    em = engine_factory(config=SimulationConfig(mode="awake", rng_seed=89), start=True)
    em.set_airway_mode("Mask")
    em.set_vent_power(False)
    em.set_bag_mask_ventilation(False)
    em.state.sao2 = em.state.display_spo2 = 99.0
    em.state.map = em.state.art_map = 82.0
    em.state.hr = em.state.display_hr = 75.0
    em.resp.state.apnea = True
    assert em.state.airway_mode == AirwayType.MASK
    assert em_stab.check(em) is False
    em.resp.state.apnea = False
    em.set_bag_mask_ventilation(True)
    assert em_stab.check(em) is False
    em.set_bag_mask_ventilation(False)
    assert em_stab.check(em) is True

    harl_brief = create_va_ecmo_harlequin().briefing
    last_brief = create_last_crisis().briefing
    assert "3.0 L/min" not in harl_brief
    assert "12 mL" not in last_brief and "60 mg" not in last_brief
    specs = {spec.id: spec for spec in SCENARIO_REGISTRY}
    for sid in ("vv_ecmo_ards", "va_ecmo_harlequin", "cpb_weaning", "protamine_reversal"):
        assert specs[sid].arterial_line is True
    assert WebSession({"scenario_id": "protamine_reversal"}).engine.config.arterial_line_enabled is True

    # vv_ecmo_ards starts hypercapnic (PaCO2 > 52) and rejects a stale ABG when live PaCO2 > 50.
    from anasim.scenarios.extracorporeal import _require_vv_abg_confirmed

    vv = WebSession({"scenario_id": "vv_ecmo_ards"})
    assert vv.engine.resp.state.pa_co2_37 > 52.0
    vv.engine.start_vv_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, sweep_fio2=1.0)
    vv.engine.resp.state.pa_co2_37 = 45.0
    bg = vv.engine.draw_blood_gas("arterial")
    vv.engine.state.time = bg.ready_at + 1.0
    assert _require_vv_abg_confirmed(vv.engine)[0] is True
    vv.engine.resp.state.pa_co2_37 = 58.0
    met_stale, msg_stale = _require_vv_abg_confirmed(vv.engine)
    assert met_stale is False and "58" not in msg_stale

    # Sepsis vasopressor outcome requires positive delivered time (not paused start->stop).
    sep = WebSession({"scenario_id": "sepsis_response", "practice_mode": "independent"})
    assert sep.case_run is not None
    sep.engine.stop()
    sep.engine.state.time = 20.0
    sep.case_run.before_step()
    sep.engine.set_drug_rate("nore", 6.0)
    sep.case_run.observe(force=True)
    sep.engine.set_drug_rate("nore", 0.0)
    sep.case_run.observe(force=True)
    assert "vasopressor" not in sep.case_run.achieved_at


@pytest.mark.invariant
def test_tamponade_olv_mainstem_last_and_vae_scenario_integrity(engine_factory, advance_time, advance_case):
    """Tamponade starts perfusing with RA/RV collapse across sizes and separates bridge/echo from
    drainage; OLV rejects bilateral shortcuts, CPAP > 8, and canceled propofol TIVA; mainstem
    rejects t=0 exams and unchanged-depth resubmissions; LAST requires delivered remimazolam TCI;
    VAE starts seated and lowers on action; PE/OLV positions and pending-repeat-lab credits hold."""
    # 1. Tamponade body-size parity, gated cue, and separated echo/bridge milestones.
    for size_kwargs in (
        {"sex": "female", "height": 155, "weight": 50},
        {"sex": "male", "height": 190, "weight": 110},
    ):
        ts = WebSession({"scenario_id": "cardiac_tamponade", **size_kwargs})
        te = ts.engine
        assert te.spontaneous_circulation and not te.state.cardiac_arrest
        assert te.state.loc < 0.5 and te.state.map >= 52.0
        assert te.tamponade.ra_systolic_collapse and te.tamponade.rv_diastolic_collapse

    tamp = WebSession({"scenario_id": "cardiac_tamponade", "practice_mode": "independent"})
    assert tamp.case_run is not None
    # Paused fluid order and canceled pressor do not earn hemodynamic_bridge; immediate drain marks it exempt.
    tamp.apply_command("fluid", {"kind": "crystalloid", "volume_ml": 500})
    tamp.apply_command("drug_rate", {"key": "nore", "rate": 8})
    tamp.apply_command("drug_rate", {"key": "nore", "rate": 0})
    tamp.apply_command("pericardiocentesis", {})
    advance_case(tamp, 45.0, dt=1.0)
    assert tamp.case_run.observations == []  # Cue gated off after early drainage.
    tamp.apply_command("patient_exam", {"domain": "cardiac"})  # Post-resolution echo does not confirm.
    deb = tamp.case_run.finish("completed")
    by_id = {o["id"]: o for o in deb["outcomes"]}
    assert by_id["echo_confirmed"]["achieved"] is False
    assert by_id["hemodynamic_bridge"]["achieved"] is False and by_id["hemodynamic_bridge"]["exempt"] is True
    assert by_id["pericardial_drainage"]["achieved"] is True

    # Post-drainage fluid order must not revoke credit for pre-drainage delivered bridge fluid.
    tamp_bridge = WebSession({"scenario_id": "cardiac_tamponade", "practice_mode": "independent"})
    assert tamp_bridge.scenario is not None
    tamp_bridge.engine.start()
    tamp_bridge.apply_command("fluid", {"kind": "crystalloid", "volume_ml": 500})
    advance_time(tamp_bridge.engine, 20.0, dt=1.0, monitors=False)
    bridge_outcome = next(o for o in tamp_bridge.scenario.outcomes if o.id == "hemodynamic_bridge")
    assert bridge_outcome.check(tamp_bridge.engine) is True
    tamp_bridge.apply_command("pericardiocentesis", {})
    tamp_bridge.apply_command("fluid", {"kind": "crystalloid", "volume_ml": 500})
    assert bridge_outcome.check(tamp_bridge.engine) is True

    # 2. OLV rejects bilateral shortcut, CPAP > 8, and paused-and-canceled propofol TIVA.
    olv = WebSession({"scenario_id": "olv_hypoxemia"})
    assert olv.scenario is not None and olv.case_run is not None
    olv.apply_command("fgf", {"o2": 6, "air": 0, "n2o": 0})
    olv.apply_command("vent", {"peep": 6})
    olv.apply_command("vaporizer", {"percent": 1.6})
    olv.apply_command("drug_rate", {"key": "propofol", "rate": 100})
    olv.apply_command("drug_rate", {"key": "propofol", "rate": 0})
    assert _step(olv.scenario, "OPTIMIZE_PEEP_AND_HPV").check_requirements(olv.engine)[0] is False
    olv.apply_command("vaporizer", {"percent": 0})
    olv.apply_command("nondependent_cpap", {"cmh2o": 12})
    assert _step(olv.scenario, "APPLY_NONDEP_CPAP").check_requirements(olv.engine)[0] is False
    olv.apply_command("nondependent_cpap", {"cmh2o": 0})
    olv.apply_command("lung_isolation", {"mode": "none"})
    olv.engine.start()
    advance_time(olv.engine, 25.0, dt=0.5, monitors=False)
    assert _step(olv.scenario, "APPLY_NONDEP_CPAP").check_requirements(olv.engine)[0] is False
    assert _step(olv.scenario, "CONFIRM_OLV_OXYGENATION").check_requirements(olv.engine)[0] is False

    # 3. Mainstem rejects t=0 normal exam and unchanged depth resubmission.
    ms = WebSession({"scenario_id": "right_mainstem_intubation", "practice_mode": "independent"})
    assert ms.case_run is not None
    ms.apply_command("patient_exam", {"domain": "chest"})
    ms.apply_command("ett_depth", {"depth_cm": ms.engine.one_lung.ett_depth_cm})
    advance_case(ms, 55.0, dt=1.0)
    assert ms.engine.one_lung.is_endobronchial
    assert "auscultated" not in ms.case_run.achieved_at
    assert "repositioned_ett" not in ms.case_run.achieved_at

    # 4. LAST requires positive post-onset remimazolam TCI delivery (not paused set->cancel).
    from anasim.scenarios.last_crisis import _benzodiazepine_given

    lc = WebSession({"scenario_id": "last_crisis", "tci_enabled": True})
    assert lc.case_run is not None
    advance_case(lc, 6.0, dt=1.0)
    lc.engine.start()
    lc.apply_command("drug_target", {"key": "remimazolam", "target": 0.5})
    lc.apply_command("drug_target", {"key": "remimazolam", "target": 0.0})
    assert _benzodiazepine_given(lc.engine) is False
    lc.apply_command("drug_target", {"key": "remimazolam", "target": 0.5})
    advance_time(lc.engine, 2.0, dt=0.5, monitors=False)
    assert _benzodiazepine_given(lc.engine) is True
    # Lowering remimazolam TCI target during weaning preserves prior >=0.3 delivery credit.
    lc.apply_command("drug_target", {"key": "remimazolam", "target": 0.2})
    advance_time(lc.engine, 40.0, dt=1.0, monitors=False)
    assert _benzodiazepine_given(lc.engine) is True

    # 5. VAE starts seated (via WebSession and direct Scenario.setup_engine) and lowers on action.
    from anasim.scenarios.thoracic_embolism import create_venous_air_embolism

    vae_direct = engine_factory(config=SimulationConfig(mode="steady_state", central_line_enabled=True))
    vae_scen = create_venous_air_embolism()
    assert vae_scen.setup_engine is not None
    vae_scen.setup_engine(vae_direct)
    assert vae_direct.hemo.position == "sitting"
    vae = WebSession({"scenario_id": "venous_air_embolism"})
    assert vae.case_run is not None
    assert vae.engine.hemo.position == "sitting"
    assert vae.engine.hemo.head_hydrostatic_offset_mmhg > 18.0
    assert "sitting" in vae.snapshot()["controls"]["allowed_positions"]
    vae.apply_command("arterial_transducer_level", {"level": "brain"})
    assert vae.engine.state.art_map < vae.engine.state.map - 15.0
    advance_case(vae, 40.0, dt=1.0, until=lambda s: bool(s.case_run.observations))
    vae.engine.start()
    vae.apply_command("case_action", {"action": "flood_field_lower_head"})
    assert vae.engine.hemo.position == "supine"
    advance_time(vae.engine, 60.0, dt=1.0, monitors=False)
    assert abs(vae.engine.state.art_map - vae.engine.state.map) < 2.0

    # 6. pulmonary_embolism stays supine, olv_hypoxemia declares left_lateral,
    #    and vv_ecmo_ards / protamine_reversal preserve credit when a repeat lab is still pending.
    from anasim.scenarios import SCENARIO_REGISTRY
    from anasim.scenarios.extracorporeal import (
        _require_post_protamine_act,
        _require_vv_abg_confirmed,
    )

    spec_by_id = {s.id: s for s in SCENARIO_REGISTRY}
    pe_sess = WebSession({"scenario_id": "pulmonary_embolism"})
    assert pe_sess.engine.hemo.position == "supine"
    assert spec_by_id["olv_hypoxemia"].position == "left_lateral"
    assert spec_by_id["right_mainstem_intubation"].position == "supine"
    olv_ind = WebSession({"scenario_id": "olv_hypoxemia", "practice_mode": "independent"})
    assert olv_ind.engine.hemo.position == "left_lateral"

    vv = WebSession({"scenario_id": "vv_ecmo_ards", "practice_mode": "independent"})
    vv.engine.start()
    vv.apply_command("extracorporeal_start", {"mode": "vv_ecmo", "blood_flow": 4.5, "sweep_gas": 8.0, "sweep_fio2": 1.0})
    advance_time(vv.engine, 240.0, dt=1.0, monitors=False)
    vv.engine.draw_blood_gas("arterial")
    advance_time(vv.engine, 130.0, dt=1.0, monitors=False)
    assert _require_vv_abg_confirmed(vv.engine)[0] is True
    vv.engine.draw_blood_gas("arterial")
    assert _require_vv_abg_confirmed(vv.engine)[0] is True

    pr = WebSession({"scenario_id": "protamine_reversal", "practice_mode": "independent"})
    pr.engine.start()
    pr.engine.give_drug_bolus("protamine", 200.0)
    advance_time(pr.engine, 90.0, dt=1.0, monitors=False)
    pr.engine.measure_act()
    advance_time(pr.engine, 190.0, dt=1.0, monitors=False)
    assert _require_post_protamine_act(pr.engine)[0] is True
    pr.engine.measure_act()
    assert _require_post_protamine_act(pr.engine)[0] is True


@pytest.mark.invariant
def test_rescue_delivery_thresholds_effective_ventilation_and_post_support_abg(
    engine_factory, advance_time, advance_case,
):
    """Pre-existing negligible infusions fail PE anticoagulation while therapeutic heparin passes;
    brief/obstructed/unsealed ventilation fails LAST airway credit; and pre-bypass ABGs do not
    satisfy post-support VA ECMO or CPB oxygenation confirmation."""
    from anasim.scenarios.base import require_ecmo_upper_oxygenation
    from anasim.scenarios.last_crisis import create_last_crisis
    from anasim.scenarios.thoracic_embolism import _pe_anticoagulated

    # 1. Pre-existing heparin 1,000 U/hr stopped 0.2 s after PE onset (~0.056 U) must not pass.
    pe = WebSession({"scenario_id": "pulmonary_embolism", "practice_mode": "independent"})
    pe.engine.start()
    pe.engine.set_drug_rate("heparin", 1000.0)
    advance_time(pe.engine, 1.0, dt=0.5, monitors=False)
    pe.engine.start_pulmonary_embolism(obstruction=0.62)
    advance_time(pe.engine, 0.2, dt=0.2, monitors=False)
    pe.engine.set_drug_rate("heparin", 0.0)
    assert pe.engine.coagulation.state.act_s < 140.0
    assert _pe_anticoagulated(pe.engine) is False
    # Pre-existing therapeutic anticoagulation (ACT >= 180 s) is still credited.
    pe_ther = WebSession({"scenario_id": "pulmonary_embolism", "practice_mode": "independent"})
    pe_ther.engine.start()
    pe_ther.engine.give_drug_bolus("heparin", 5000.0)
    advance_time(pe_ther.engine, 5.0, dt=1.0, monitors=False)
    pe_ther.engine.start_pulmonary_embolism(obstruction=0.62)
    assert pe_ther.engine.coagulation.state.act_s >= 180.0
    assert _pe_anticoagulated(pe_ther.engine) is True

    # 2. LAST airway_oxygenation rejects 0.6 s bag-mask, obstructed airway, and bad mask seal,
    #    and credits completed effective assisted breaths without requiring capnography.
    airway_outcome = next(o for o in create_last_crisis().outcomes if o.id == "airway_oxygenation")
    lc = WebSession({"scenario_id": "last_crisis", "practice_mode": "independent"})
    lc.engine.start()
    lc.engine.trigger_last_crisis("bupivacaine", 90.0)
    lc.engine.give_drug_bolus("propofol", 200.0)
    lc.engine.give_drug_bolus("roc", 50.0)
    advance_time(lc.engine, 30.0, dt=0.5, monitors=False)
    lc.engine.set_airway_mode("Mask")
    lc.engine.set_fgf(10.0, 0.0, 0.0)
    lc.engine.set_apl_valve(20.0)
    lc.engine.set_bag_mask_ventilation(True)
    advance_time(lc.engine, 0.6, dt=0.2, monitors=False)
    assert airway_outcome.check(lc.engine) is False
    lc.engine.set_bag_mask_ventilation(False)
    assert airway_outcome.check(lc.engine) is False

    obstr = copy.deepcopy(lc.engine)
    obstr.airway_obstruction_manual = 0.99
    obstr.set_bag_mask_ventilation(True)
    advance_time(obstr, 10.0, dt=0.2, monitors=False)
    assert airway_outcome.check(obstr) is False

    bad_seal = copy.deepcopy(lc.engine)
    bad_seal.mask_seal = 0.05
    bad_seal.set_bag_mask_ventilation(True)
    advance_time(bad_seal, 10.0, dt=0.2, monitors=False)
    assert airway_outcome.check(bad_seal) is False

    good_bag = copy.deepcopy(lc.engine)
    good_bag.set_bag_mask_ventilation(True)
    advance_time(good_bag, 6.0, dt=0.2, monitors=False)
    assert airway_outcome.check(good_bag) is True

    # 3. Pre-support ABG drawn after PE onset but before VA ECMO or CPB must not satisfy oxygenation check.
    for mode in ("va_ecmo", "cpb"):
        ec = WebSession({"scenario_id": "pulmonary_embolism", "practice_mode": "independent"})
        ec.engine.start()
        if mode == "cpb":
            ec.engine.give_drug_bolus("heparin", 25000.0)
            advance_time(ec.engine, 5.0, dt=1.0, monitors=False)
        ec.engine.start_pulmonary_embolism(obstruction=0.62)
        ec.engine.draw_blood_gas("arterial")  # Drawn before mechanical support begins.
        advance_time(ec.engine, 6.0, dt=1.0, monitors=False)
        if mode == "va_ecmo":
            ec.engine.start_va_ecmo(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, sweep_fio2=1.0)
        else:
            ec.engine.start_cpb(blood_flow_l_min=4.5, sweep_gas_l_min=4.0, sweep_fio2=1.0)
        advance_time(ec.engine, 125.0, dt=1.0, monitors=False)  # Pre-support ABG is now resulted.
        assert require_ecmo_upper_oxygenation(ec.engine, 92.0, event_name="pulmonary_embolism")[0] is False
        ec.engine.draw_blood_gas("right_radial")
        advance_time(ec.engine, 125.0, dt=1.0, monitors=False)
        assert require_ecmo_upper_oxygenation(ec.engine, 92.0, event_name="pulmonary_embolism")[0] is True
