"""Browser sessions driven through the same JSON commands the web page sends."""

import copy
import json
import math
import re
from pathlib import Path
from typing import Any

import pytest

from anasim import web
from anasim.core.drug_registry import DRUG_REGISTRY
from anasim.core.enums import RhythmType
from anasim.machine.ventilator import MODES
from anasim.scenarios import SCENARIO_REGISTRY
from anasim.web import WebSession

PATIENT: dict[str, Any] = dict(age=40, weight=70, height=170, sex="male")


def _reject_constant(name):
    raise AssertionError(f"Snapshot is not valid browser JSON: {name}")


def parse(text):
    """Parse like JSON.parse, which rejects NaN and Infinity."""
    return json.loads(text, parse_constant=_reject_constant)


def cmd(session, name, /, **args):
    return parse(session.command(name, json.dumps(args)))


def run_seconds(session, seconds, tick_s=1.0):
    """Advance simulated seconds in 0.2 s real ticks (tick_s simulated seconds per tick); return the snapshots."""
    cmd(session, "speed", value=tick_s / 0.2)
    return [parse(session.advance(0.2)) for _ in range(round(seconds / tick_s))]


# --- Setup, Catalog, and Command Validation --------------------------------


@pytest.mark.invariant
def test_web_session_catalog_and_init_validation():
    from anasim.web_catalog import catalog as light_catalog

    assert light_catalog() == web.catalog()
    assert "models" not in parse(web.catalog())
    for name in ("pk_model_propofol", "bis_model", "loc_model", "pk_model_nore", "pk_model_epi"):
        with pytest.raises(ValueError, match=name):
            WebSession({name: "Eleveld"})
    with pytest.raises(ValueError, match="maintenance initialization includes opioids"):
        WebSession({"mode": "steady_state", "concomitant_opioids": False})
    with pytest.raises(ValueError, match="Unknown scenario"):
        WebSession({**PATIENT, "scenario_id": "nonexistent_case"})
    with pytest.raises(ValueError, match="Session settings must be a dict"):
        WebSession("not-a-dict")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="string keys"):
        WebSession({1: "invalid"})
    with pytest.raises(ValueError, match="Unknown mode"):
        WebSession({"scenario_id": "induction_tiva", "mode": "induction"})
    for field in ("aortic_stenosis", "pulmonary_hypertension", "chronic_acei_arb", "chronic_beta_blocker"):
        with pytest.raises(ValueError, match=field):
            WebSession({**PATIENT, field: "yes"})


def test_condition_inputs_and_maternal_position_round_trip_through_browser_protocol():
    session = WebSession({
        **PATIENT,
        "sex": "female",
        "weight": 140,
        "mode": "awake",
        "heart_failure": "hfpef",
        "copd_severity": 0.65,
        "surgical_site": "upper_abdominal",
        "coronary_flow_reserve": 2,
        "gestational_age_weeks": 36,
        "creatinine_clearance_ml_min": 30.0,
    })
    info = parse(session.info())["patient"]
    assert info["creatinine_clearance_ml_min"] == session.engine.patient.creatinine_clearance() == 30.0
    assert info["heart_failure"] == "hfpef" and info["surgical_site"] == "upper_abdominal"
    assert info["copd_severity"] == 0.65 and info["coronary_flow_reserve"] == 2
    assert info["gestational_age_weeks"] == 36 and info["weight"] == 140
    cmd(session, "position", position="left_lateral")
    snap = session.snapshot()
    assert snap["controls"]["position"] == "left_lateral"
    assert snap["vitals"]["st_depression_mv"] == 0


_VALIDATION_SESSION_TEMPLATE: WebSession | None = None


@pytest.fixture
def validation_session():
    """Session with non-default controls to verify atomic rejection on invalid commands."""
    global _VALIDATION_SESSION_TEMPLATE
    if _VALIDATION_SESSION_TEMPLATE is None:
        session = WebSession({**PATIENT, "mode": "awake", "tci_enabled": True})
        cmd(session, "vent", mode="PCV", p_insp=18, peep=8, p_max=35, trigger=2.5)
        cmd(session, "bag_settings", rr=20, tv=400, p_max=25)
        cmd(session, "mask_seal", percent=80)
        cmd(session, "airway_technique", technique="vl")
        cmd(session, "drug_bolus", key="propofol", amount=50)
        _VALIDATION_SESSION_TEMPLATE = session
    return copy.deepcopy(_VALIDATION_SESSION_TEMPLATE)


INVALID_COMMANDS: list[tuple[str, dict[str, Any], str | None]] = [
    ("position", {"position": "upright"}, "position"),
    ("arterial_transducer_level", {"level": "ankle"}, "arterial_transducer_level"),
    ("drug_bolus", {"key": "clevidipine", "amount": 2.0}, "bolus"),
    ("drug_rate", {"key": "clevidipine", "rate": 40.0}, None),
    ("drug_rate", {"key": "remimazolam", "rate": 30.0}, None),
    ("drug_target", {"key": "remimazolam", "target": 10.0}, None),
    # Ventilator settings
    ("vent", {"mode": "SIMV"}, None),
    ("vent", {"p_max": 8}, None),
    ("vent", {"t_insp": 0}, None),
    ("vent", {"rr": 18, "ie": "1:0"}, "I:E ratio"),
    ("vent", {"rr": 18, "tv": float("nan")}, None),
    ("vent", {"rr": 18, "tv": None}, None),
    ("vent", {"rr": 18, "p_support": float("inf")}, None),
    ("vent", {"rr": 18, "unknown": 1}, "Unknown ventilator setting"),
    # Bag-mask and seal bounds
    ("bag_settings", {"rr": 0, "tv": 400}, None),
    ("bag_settings", {"rr": 41, "tv": 400}, None),
    ("bag_settings", {"rr": 20, "tv": 1300}, None),
    ("bag_settings", {"rr": 20, "tv": float("nan")}, None),
    ("bag_settings", {"rr": 20, "tv": 400, "p_max": -1}, None),
    ("bag_settings", {"rr": 20, "tv": 400, "p_max": 71}, None),
    ("bag_settings", {"rr": 20, "tv": 400, "p_max": float("nan")}, None),
    ("mask_seal", {"percent": -1}, None),
    ("mask_seal", {"percent": 101}, None),
    ("mask_seal", {"percent": float("nan")}, None),
    # Machine, temperature, speed, and event bounds
    ("fgf", {"o2": float("inf"), "air": 0, "n2o": 0}, None),
    ("fgf", {"o2": 20, "air": 0, "n2o": 0}, None),
    ("vaporizer", {"percent": float("nan")}, None),
    ("obstruction", {"percent": float("nan")}, None),
    ("bronchospasm", {"percent": 101}, None),
    ("bair_hugger", {"target_c": 400}, None),
    ("maintenance_fluid", {"ml_hr": None}, None),
    ("maintenance_fluid", {"ml_hr": 6000}, None),
    ("speed", {"value": float("nan")}, None),
    ("speed", {"value": 1.0, "unknown_arg": 1.0}, "unexpected keyword"),
    ("hemorrhage", {"active": True, "rate_ml_min": 0.0}, "hemorrhage rate"),
    ("hemorrhage", {"active": True, "rate_ml_min": 6000}, None),
    # Strict booleans and inactive-flag parameter bounds
    ("run", {"running": "false"}, "boolean"),
    ("vent_power", {"on": 1}, "boolean"),
    ("oxygen_supply", {"connected": "true"}, "boolean"),
    ("hemorrhage", {"active": "false"}, "boolean"),
    ("neuraxial_epidural_catheter", {"placed": 0}, "boolean"),
    ("arterial_line", {"placed": 1}, "boolean"),
    ("central_line", {"placed": "true"}, "boolean"),
    ("hemorrhage", {"active": False, "rate_ml_min": -50.0}, None),
    ("pneumothorax", {"active": False, "severity": 99.0}, None),
    ("pulmonary_embolism", {"active": False, "obstruction": 2.0}, None),
    ("venous_air_embolism", {"active": False, "rate_ml_min": 999.0}, None),
    ("pneumoperitoneum", {"active": False, "iap_mmhg": 99.0}, None),
    ("ett_depth", {"depth_cm": 5.0}, None),
    ("ett_depth", {"depth_cm": float("nan")}, None),
    ("lung_isolation", {"mode": "invalid_dlt"}, "lung_isolation_mode"),
    ("lung_isolation", {"mode": "none", "isolated_lung": "right"}, "isolated_lung"),
    ("lung_isolation", {"mode": "dlt_left", "dlt_size_fr": 36}, "dlt_size_fr"),
    ("nondependent_cpap", {"cmh2o": 25.0}, None),
    ("nondependent_cpap", {"cmh2o": 5.0, "reinflate": "true"}, "boolean"),
    ("right_mainstem", {"active": "true"}, "boolean"),
    ("right_mainstem", {"active": False, "depth_cm": 50.0}, None),
    ("cardiac_tamponade", {"active": "true"}, "boolean"),
    ("cardiac_tamponade", {"active": False, "rate_ml_min": 999.0}, None),
    ("cardiac_tamponade", {"active": True, "rate_ml_min": 0.0, "initial_volume_ml": 0.0}, None),
    ("pericardiocentesis", {"volume_ml": 5.0}, None),
    ("pericardiocentesis", {"volume_ml": 100.0, "continuous_drain": 1}, "boolean"),
    ("gas_pipeline", {"gas": "o2", "connected": False, "pressure_psig": 500.0}, None),
    # Medication, electrolyte, lipid, and fluid bounds
    ("drug_bolus", {"key": "missing", "amount": 50}, "Unknown controllable drug"),
    ("drug_bolus", {"key": "Propofol 10 mg/mL", "amount": 50}, "Unknown controllable drug"),
    ("drug_bolus", {"key": "bupivacaine", "amount": 50}, "has no bolus control"),
    ("drug_bolus", {"key": "ropivacaine", "amount": 50}, "has no bolus control"),
    ("drug_bolus", {"key": "propofol", "amount": 0}, "positive"),
    ("drug_bolus", {"key": "propofol", "amount": 1e-12}, "positive"),
    ("fluid", {"kind": "crystalloid", "volume_ml": 1e-12}, "positive"),
    ("vent", {"rr": 1e-12}, "Ventilator rate"),
    ("vent", {"tv": 1e-12}, "Tidal volume"),
    ("extracorporeal_settings", {"cross_clamp": False}, None),
    ("extracorporeal_settings", {"bypass_alarm_mode": False}, None),
    ("neuraxial_epidural_rate", {"ml_hr": 0}, None),
    ("neuraxial_epidural_rate", {"ml_hr": 1e-12}, "without an epidural catheter"),
    ("albuterol", {"puffs": 0}, "positive"),
    ("albuterol", {"puffs": 50}, None),
    ("drug_bolus", {"key": "propofol", "amount": float("nan")}, None),
    ("drug_bolus", {"key": "propofol", "amount": 600}, None),
    ("drug_bolus", {"key": "remi", "amount": 300}, None),
    ("drug_bolus", {"key": "dexmedetomidine", "amount": 200}, None),
    ("drug_bolus", {"key": "atropine", "amount": 10}, None),
    ("drug_bolus", {"key": "glyco", "amount": 5}, None),
    ("drug_bolus", {"key": "dobu", "amount": 10000}, "has no bolus"),
    ("drug_rate", {"key": "propofol", "rate": 400}, None),
    ("drug_rate", {"key": "remi", "rate": 3.0}, None),
    ("drug_rate", {"key": "dexmedetomidine", "rate": 10.0}, None),
    ("drug_rate", {"key": "nore", "rate": 150}, None),
    ("drug_rate", {"key": "vaso", "rate": 0.5}, None),
    ("drug_rate", {"key": "nitroglycerin", "rate": 600}, None),
    ("drug_rate", {"key": "nicardipine", "rate": 40}, None),
    ("drug_rate", {"key": "furosemide", "rate": 150}, None),
    ("drug_target", {"key": "propofol", "target": 25}, None),
    ("drug_target", {"key": "dexmedetomidine", "target": 6.0}, None),
    ("sugammadex", {"mg_per_kg": 20}, None),
    ("calcium_chloride", {"mg": True}, "calcium chloride dose"),
    ("calcium_chloride", {"mg": 0}, "positive"),
    ("calcium_chloride", {"mg": 4000}, None),
    ("magnesium_sulfate", {"grams": 15}, None),
    ("sodium_bicarbonate", {"meq": 0}, None),
    ("sodium_bicarbonate", {"meq": -50}, None),
    ("sodium_bicarbonate", {"meq": 250}, None),
    ("sodium_bicarbonate", {"meq": True}, None),
    ("sodium_bicarbonate", {"meq": float("nan")}, None),
    ("sodium_bicarbonate", {"meq": float("inf")}, None),
    ("fluid", {"kind": "lipid", "volume_ml": 2000}, None),
    ("lipid_rate", {"ml_min": -1}, None),
    ("lipid_rate", {"ml_min": float("nan")}, None),
    ("lipid_rate", {"ml_min": float("inf")}, None),
    ("fluid", {"kind": "plasma", "volume_ml": 250}, "Unknown fluid"),
    ("fluid", {"kind": "crystalloid", "volume_ml": 0}, "positive"),
    ("fluid", {"kind": "crystalloid", "volume_ml": -1}, "between 0 and 5000"),
    ("fluid", {"kind": "saline", "volume_ml": float("nan")}, "finite"),
    ("fluid", {"kind": "blood", "volume_ml": float("inf")}, "finite"),
    ("fluid", {"kind": "crystalloid", "volume_ml": 6000}, None),
    ("fluid", {"kind": "d50w", "volume_ml": 600}, r"fluid volume|positive"),
    ("fluid", {"kind": "d50w", "volume_ml": 0}, r"fluid volume|positive"),
    ("fluid", {"kind": "d10w", "volume_ml": 2500}, r"fluid volume|positive"),
    ("fluid", {"kind": "d10w", "volume_ml": -10}, r"fluid volume|positive"),
    # Airway, neuraxial, and extracorporeal bounds
    ("airway_technique", {"technique": "blind_wand"}, "technique"),
    ("airway", {"mode": "ETT", "technique": "blind_wand"}, "technique"),
    ("neuraxial_spinal", {"drug": "tetracaine", "dose_mg": 10}, "neuraxial drug"),
    ("neuraxial_epidural_rate", {"ml_hr": "100", "drug": "bupivacaine"}, None),
    ("extracorporeal_settings", {"unknown_field": 1}, "Unknown extracorporeal"),
    ("extracorporeal_settings", {"blood_flow": 3.0}, None),
    ("extracorporeal_start", {"mode": "impella"}, "Unknown extracorporeal mode"),
    ("extracorporeal_start", {"mode": "va_ecmo", "arterial_fr": 18}, "Unknown VA ECMO"),
    ("extracorporeal_start", {"mode": "vv_ecmo", "sweep_fco2": 0.02}, "Unknown VV ECMO"),
    # Disturbance, alarm limit, and ECG lead validation
    ("disturbance_profile", {"profile": "stim_fona_pulse"}, "Unsupported disturbance profile"),
    ("alarm_limits", {"limits": {"MAP_min": 150}}, "below the high limit"),
    ("ecg_lead", {"lead": "aVR"}, "ECG lead"),
    # Remaining parameterized numeric, enum, and range bounds
    ("apl", {"cmh2o": -1}, "APL valve"),
    ("apl", {"cmh2o": 100}, "APL valve"),
    ("ards_shunt", {"percent": 95}, "ARDS shunt"),
    ("blood_gas", {"site": "capillary"}, "blood gas site"),
    ("cardioplegia_dose", {"protocol": "buckberg"}, "active CPB"),
    ("case_action", {"action": "intubate"}, "No case is active"),
    ("charge_defibrillator", {"energy_j": 999}, "shock energy"),
    ("cpb_reservoir_fluid", {"volume_ml": 100, "kind": "milk"}, "reservoir fluid"),
    ("cpb_reservoir_fluid", {"volume_ml": 100, "kind": "crystalloid"}, "active CPB"),
    ("defib_energy", {"energy_j": 500}, "shock energy"),
    ("difficult_airway", {"profile": "impossible"}, "difficult airway profile"),
    ("gas_cylinder", {"gas": "helium", "valve_open": True}, "medical gas"),
    ("gas_cylinder", {"gas": "o2", "valve_open": 1}, "boolean"),
    ("gas_cylinder", {"gas": "o2", "replace": "yes"}, "boolean"),
    ("last_crisis", {"active": 1}, "boolean"),
    ("last_crisis", {"active": True, "drug": "tetracaine"}, "LAST drug"),
    ("last_crisis", {"active": True, "drug": "bupivacaine", "dose_mg": 5000}, "LAST dose"),
    ("magnesium_rate", {"g_hr": -1}, "magnesium infusion"),
    ("magnesium_rate", {"g_hr": 20}, "magnesium infusion"),
    ("methemoglobinemia", {"active": 1}, "boolean"),
    ("methemoglobinemia", {"active": True, "agent": "dapsone"}, "methemoglobinemia agent"),
    ("methemoglobinemia", {"active": True, "severity": 5.0}, "methemoglobinemia severity"),
    ("neuraxial_epidural_bolus", {"drug": "tetracaine", "volume_ml": 10}, "neuraxial drug"),
    ("neuraxial_epidural_bolus", {"drug": "bupivacaine", "volume_ml": 50}, "epidural bolus volume"),
    ("neuraxial_epidural_bolus", {"drug": "bupivacaine", "volume_ml": 10, "concentration_pct": 0.75}, "epidural concentration"),
    ("neuraxial_epidural_bolus", {"drug": "bupivacaine", "volume_ml": 10, "concentration_pct": 1.0}, "epidural concentration"),
    ("vae_aspirate", {}, "central line"),
    ("neuraxial_epidural_bolus", {"drug": "bupivacaine", "volume_ml": 10, "with_epinephrine": 1}, "boolean"),
    ("neuraxial_spinal", {"drug": "bupivacaine", "dose_mg": 10, "baricity": "floating"}, "baricity"),
    ("neuraxial_spinal", {"drug": "bupivacaine", "dose_mg": 500}, "spinal dose"),
    ("nibp_interval", {"seconds": -10}, "NIBP interval"),
    ("nmb_mode", {"mode": "double_burst"}, "TOF"),
    ("nmb_repeat", {"seconds": 15}, "Repeat must be"),
    ("pacing", {"mode": "aai", "route": "transcutaneous"}, "ventricular modes"),
    ("pacing", {"rate_bpm": 300}, "pacing rate"),
    ("patient_exam", {"domain": "abdomen"}, "exam domain"),
    ("refill_vaporizer", {"level_ml": -10}, "vaporizer level"),
    ("rhythm", {"name": "Bigeminy"}, "Unknown rhythm"),
    ("vent_drive", {"mode": "nitrogen"}, "drive gas mode"),
    # Remaining strict-boolean non-bool checks
    ("anaphylaxis", {"active": "true"}, "boolean"),
    ("auto_laryngospasm", {"enabled": 1}, "boolean"),
    ("bag_mask", {"active": "yes"}, "boolean"),
    ("compressions", {"active": 1}, "boolean"),
    ("disturbance", {"active": "true"}, "boolean"),
    ("esophageal_intubation", {"active": 1}, "boolean"),
    ("esophageal_intubation", {"armed": "true"}, "boolean"),
    ("extracorporeal_stop", {"reinfuse": "no"}, "boolean"),
    ("extracorporeal_stop", {"reinfuse_reservoir": 0}, "boolean"),
    ("fluid_warmer", {"enabled": "true"}, "boolean"),
    ("high_spinal", {"active": 1}, "boolean"),
    ("malignant_hyperthermia", {"active": "true"}, "boolean"),
    ("oral_airway", {"placed": 1}, "boolean"),
    ("protamine_reaction", {"active": 1}, "boolean"),
    ("record", {"active": "true"}, "boolean"),
    ("sepsis", {"active": "yes"}, "boolean"),
    ("shock", {"synchronized": 1}, "boolean"),
    ("surface_cooling", {"on": "true"}, "boolean"),
    ("two_hand_mask", {"active": 0}, "boolean"),
]


@pytest.mark.invariant
@pytest.mark.parametrize("name,args,match", INVALID_COMMANDS)
def test_command_validation_rejects_invalid_arguments_without_mutating_state(
    validation_session, name, args, match,
):
    before_controls = validation_session.snapshot()["controls"]
    before_speed = validation_session.speed
    before_c1 = validation_session.engine.pk["propofol"].state.c1
    before_meds = list(validation_session.info_data()["medication_history"])
    before_thresholds = dict(validation_session.engine.alarms.thresholds)
    before_lead = validation_session.engine.ecg.lead
    before_actions = len(validation_session.engine.actions.records)

    with pytest.raises(ValueError, match=match):
        cmd(validation_session, name, **args)

    assert validation_session.snapshot()["controls"] == before_controls
    assert validation_session.speed == before_speed
    assert validation_session.engine.pk["propofol"].state.c1 == before_c1
    assert validation_session.info_data()["medication_history"] == before_meds
    assert validation_session.engine.alarms.thresholds == before_thresholds
    assert validation_session.engine.ecg.lead == before_lead
    assert len(validation_session.engine.actions.records) == before_actions
    assert validation_session.engine.pending_infusions == []


@pytest.mark.invariant
def test_non_object_command_arguments_are_rejected():
    session = WebSession(PATIENT)
    with pytest.raises(ValueError, match="JSON object"):
        session.command("run", "[1, 2]")
    with pytest.raises(ValueError, match="dict"):
        session.apply_command("run", ["bad"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown command"):
        session.apply_command(123, {})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="string keys"):
        session.apply_command("run", {1: True})
    with pytest.raises(ValueError, match="Unknown command"):
        session.command(123)  # type: ignore[arg-type]


# --- Frontend Contract, Clock, Trends, and Recording -----------------------


@pytest.mark.invariant
def test_page_reads_only_snapshot_fields_and_commands_the_session_provides():
    """A renamed snapshot field or command fails here instead of silently in the browser."""
    assets = Path(web.__file__).parent / "web_assets"
    script = {path.name: path.read_text() for path in assets.glob("*.js")}
    session = WebSession({**PATIENT, "scenario_id": SCENARIO_REGISTRY[0].id})
    snap = parse(session.advance(0.0))

    def read(name, receiver):
        return set(re.findall(rf"\b{receiver}\.([a-z_][a-z0-9_]*)", script[name]))

    assert set().union(*(read(name, "snap") for name in ("app.js", "audio.js", "monitor.js", "trends.js", "worker.js"))) <= set(snap)
    assert read("monitor.js", "v") <= set(snap["vitals"])
    assert read("controls.js", "c") <= set(snap["controls"])
    commands = set(re.findall(r'\b(?:command|send|sendSelect)\(\s*"([a-z0-9_]+)"', "".join(script.values())))
    commands |= set(re.findall(r'\bperformAction\([^,]+,\s*"([a-z0-9_]+)"', "".join(script.values())))
    toggles_match = re.search(r"const EVENT_TOGGLES\s*=\s*\[(.*?)\];", script["controls.js"], re.S)
    assert toggles_match is not None
    commands |= set(re.findall(r'\[\s*"c-[a-z0-9-]+",\s*"([a-z0-9_]+)"', toggles_match.group(1)))
    assert len(commands) > 20
    assert {name for name in commands if not hasattr(session, f"_cmd_{name}")} == set()
    from html.parser import HTMLParser

    class _TabParser(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.tabs: set[str] = set()

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            for key, val in attrs:
                if key == "data-tab" and val:
                    self.tabs.add(val)

    parser = _TabParser()
    parser.feed((assets / "index.html").read_text())
    tabs = parser.tabs
    for spec in SCENARIO_REGISTRY:
        for step in spec.builder():
            assert step.target_tab is None or step.target_tab in tabs


@pytest.mark.invariant
def test_build_web_strip_python_source_edge_cases_and_line_numbers():
    """Browser zip source stripping handles semicolons, consecutive sole-body strings,
    PEP 701 multiline debug f-strings, and preserves exact function/class line numbers."""
    import ast

    from scripts.build_web import _strip_python_source

    samples = [
        ("semi", 'def f():\n    x = 1; "doc"\ny = 2\n', lambda ns: ns.get("y") == 2),
        ("multi_doc", 'class A:\n    "d1"\n    "d2"\n', lambda ns: "A" in ns),
        ("pep701", 'a = 1\nx = f"{a\n=}"\n', lambda ns: ns.get("x") == "a\n=1"),
        ("pep701_sp", 'a = 1\nx = f"{a   \n=}"\n', lambda ns: ns.get("x") == "a   \n=1"),
    ]
    for name, src, check in samples:
        stripped = _strip_python_source(src, f"{name}.py").decode("utf-8")
        ns: dict[str, object] = {}
        exec(compile(stripped, f"{name}.py", "exec"), ns)
        assert check(ns)
        orig_lines = [
            (n.name, n.lineno)
            for n in ast.walk(ast.parse(src))
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))
        ]
        strip_lines = [
            (n.name, n.lineno)
            for n in ast.walk(ast.parse(stripped))
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))
        ]
        assert strip_lines == orig_lines


@pytest.mark.invariant
def test_build_web_bundle_omits_duplicate_worker_preloads_and_emits_deterministic_zip(tmp_path, monkeypatch):
    """Hosted web build avoids main-document preloads of worker assets, boots the fingerprinted
    worker early, and emits a deterministic bytecode (Py 3.14) or source zip."""
    import hashlib
    import marshal
    import zipfile

    from scripts import build_web

    out = tmp_path / "web"
    build_web.build(out)
    html_text = (out / "index.html").read_text(encoding="utf-8")
    assert 'rel="preload"' not in html_text
    assert 'rel="modulepreload" href="worker-' not in html_text
    assert re.search(r'new Worker\("worker-[0-9a-f]{12}\.js",\{type:"module"\}\)', html_text)

    build_meta = json.loads((out / "build.json").read_text(encoding="utf-8"))
    zip_path = out / build_meta["package"]
    zip_bytes = zip_path.read_bytes()
    assert build_meta["package"] == f"anasim-{hashlib.sha256(zip_bytes).hexdigest()[:12]}.zip"
    sample_src = b"def f():\n    return 1\n"
    assert build_web._compile_python_source(sample_src, "x.py") == build_web._compile_python_source(sample_src, "x.py")

    with zipfile.ZipFile(zip_path) as zf:
        infos = zf.infolist()
        assert all(info.date_time == (1980, 1, 1, 0, 0, 0) for info in infos)
        names = {info.filename for info in infos}
        assert "LICENSE" in names
        if build_web._emit_bytecode():
            assert "anasim/web_catalog.pyc" in names
            assert "anasim/web_catalog.py" not in names
            raw = zf.read("anasim/web_catalog.pyc")
            assert raw[:4] == build_web.PYODIDE_BYTECODE_MAGIC
            code = marshal.loads(raw[16:])
            assert code.co_filename == "anasim/web_catalog.py"
        else:
            assert "anasim/web_catalog.py" in names

    # Reuse the verified package bytes for subsequent overwrite/safety/error-recovery builds.
    monkeypatch.setattr(build_web, "package_zip", lambda: zip_bytes)

    # Second build atomically replaces a valid previous AnaSim build.
    build_web.build(out)
    assert (out / "build.json").is_file()

    # Refuses unrelated directories even if they contain a dummy build.json or extra files.
    dummy_dir = tmp_path / "dummy"
    dummy_dir.mkdir()
    (dummy_dir / "build.json").write_text('{"foo": 1}\n', encoding="utf-8")
    (dummy_dir / "important.txt").write_text("keep\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        build_web.build(dummy_dir)
    assert (dummy_dir / "important.txt").read_text(encoding="utf-8") == "keep\n"

    (out / "extra_user_file.txt").write_text("keep\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        build_web.build(out)
    assert (out / "extra_user_file.txt").read_text(encoding="utf-8") == "keep\n"
    (out / "extra_user_file.txt").unlink()

    # Packaging failure preserves an existing valid build and leaves no partial output on a fresh path.
    def _boom() -> bytes:
        raise RuntimeError("simulated packaging failure")

    monkeypatch.setattr(build_web, "package_zip", _boom)
    with pytest.raises(RuntimeError, match="simulated packaging failure"):
        build_web.build(out)
    assert (out / "build.json").is_file()
    fresh = tmp_path / "fresh_fail"
    with pytest.raises(RuntimeError, match="simulated packaging failure"):
        build_web.build(fresh)
    assert not fresh.exists()

    monkeypatch.setattr(build_web, "package_zip", lambda: zip_bytes)
    build_web.build(fresh)
    assert (fresh / "build.json").is_file()


@pytest.mark.invariant
def test_binary_snapshot_omits_unchanged_controls():
    sess = WebSession({**PATIENT, "mode": "steady_state"})
    snap1 = sess.snapshot(binary_waves=True)
    assert snap1["controls"] is not None
    assert sess.snapshot(binary_waves=True)["controls"] is None


@pytest.mark.invariant
def test_step_accumulator_executes_exact_sim_steps_across_float_boundaries():
    """Binary-float accumulator residuals (e.g. 0.016 * 50 = 16 * 0.05) do not drop a step."""
    session = WebSession(PATIENT)
    session.engine.config.dt = 0.05
    cmd(session, "run", running=True)
    cmd(session, "speed", value=50)
    session.step(0.016)
    assert session.engine.state.time == pytest.approx(0.80, abs=1e-12)


@pytest.mark.invariant
def test_step_ignores_nonfinite_and_boolean_dt(advance_web_session):
    """Non-finite, negative, and boolean real_dt values do not poison WebSession."""
    session = WebSession({**PATIENT, "mode": "steady_state"})
    session.engine.config.dt = 0.5
    cmd(session, "run", running=True)
    t0 = session.engine.state.time
    session.step(float("nan"))
    session.step(float("inf"))
    session.step(-1.0)
    session.step(True)
    assert session.engine.state.time == t0
    assert math.isfinite(session._accumulator) and session._accumulator == 0.0
    advance_web_session(session, 2)
    assert session.engine.state.time > t0


@pytest.mark.invariant
def test_paused_commands_refresh_instant_alarms():
    session = WebSession({**PATIENT, "mode": "steady_state"})
    cmd(session, "gas_pipeline", gas="o2", connected=False)
    snap = session.snapshot()
    assert snap["alarms"].get("O2Supply") == "low"
    assert snap["alarms"].get("O2Pipeline") == "low"
    cmd(session, "gas_pipeline", gas="o2", connected=True)
    assert "O2Supply" not in session.snapshot()["alarms"]


@pytest.mark.invariant
def test_info_consumes_initial_trend_without_duplicate_t0():
    session = WebSession({**PATIENT, "mode": "steady_state"})
    info = parse(session.info())
    assert [pt["time"] for pt in info["trends"]] == [0]
    assert session.snapshot()["trends"] == []


@pytest.mark.parametrize("arterial", [True, False])
def test_trends_record_displayed_pressures_and_recover_after_reload(arterial):
    session = WebSession({**PATIENT, "mode": "steady_state", "arterial_line_enabled": arterial})
    initial = session.snapshot()["trends"]
    assert [sample["time"] for sample in initial] == [0]
    cmd(session, "run", running=True)
    snapshots = []
    # Poll at sampling boundaries to compare recorded and displayed measurements.
    for _ in range(12):
        for _ in range(5):
            session.step(0.2)
        snapshots.append(session.snapshot())
    samples = initial + [sample for snap in snapshots for sample in snap["trends"]]
    assert [sample["time"] for sample in samples] == pytest.approx(range(13))
    for snap in snapshots:
        sample = snap["trends"][-1]
        vitals = snap["vitals"]
        displayed = vitals["art"] if arterial else vitals["nibp"]
        assert sample["map"] == displayed[2]
        assert (sample["hr"], sample["etco2"], sample["bis"]) == (
            vitals["hr"], vitals["etco2"], vitals["bis"],
        )
        if arterial:
            assert sample["map_time"] == sample["time"]
        else:
            assert sample["map_time"] <= sample["time"]
    cmd(session, "run", running=False)
    assert parse(session.advance(0.2))["trends"] == []
    session.replay_waves()
    assert parse(session.info())["trends"] == samples
    assert session.snapshot()["trends"] == []


def test_recording_returns_the_session_as_csv_even_after_a_failure(tmp_path, advance_web_session):
    session = WebSession(PATIENT, recordings_dir=str(tmp_path))
    cmd(session, "run", running=True)
    cmd(session, "record", active=True)
    advance_web_session(session, 5)
    assert parse(session.advance(0.0))["recording"]

    result = cmd(session, "record", active=False)

    header, *rows = result["csv"].strip().splitlines()
    times = [float(row.split(",")[0]) for row in rows]
    assert header.startswith("time,")
    assert len(rows) == 5 and times == sorted(times)
    assert not any(tmp_path.iterdir())
    assert not parse(session.advance(0.0))["recording"]

    # A write failure pauses the session and still hands over the rows recorded so far.
    cmd(session, "record", active=True)
    advance_web_session(session, 3)
    recorder = session.engine.recorder
    assert recorder is not None and recorder.file is not None
    recorder.file.close()
    snap = advance_web_session(session, 1)
    assert not snap["running"] and not snap["recording"]
    assert "incomplete" in snap["notice"]
    header, *rows = snap["download"]["csv"].strip().splitlines()
    assert header.startswith("time,") and len(rows) == 3
    assert not any(tmp_path.iterdir())


def test_packed_recording_stages_binary_csv_download_buffer(tmp_path):
    """Packed stop stages a CSV path/memoryview once and clears it on take_download_buffer()."""
    sess = WebSession({**PATIENT, "mode": "awake"}, recordings_dir=str(tmp_path))
    sess.apply_command("run", {"running": True})
    sess.apply_command("record", {"active": True})
    for _ in range(6):
        sess.advance_packed(0.2)
    desc = json.loads(sess.command_packed("record", json.dumps({"active": False})))
    assert desc is not None and desc["binary"] is True and desc["filename"].endswith(".csv")
    buf = sess.take_download_buffer()
    assert buf is not None and bytes(buf).decode("utf-8").startswith("time,")
    assert sess.take_download_buffer() is None
    assert sess.take_download_path() is None
    sess.close()


@pytest.mark.invariant
@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("auto_stop", [False, True])
def test_recording_download_survives_cleanup_permission_error(monkeypatch, tmp_path, binary, auto_stop):
    """A cleanup PermissionError on os.remove must not drop already-read CSV downloads."""
    import os

    sess = WebSession({**PATIENT, "mode": "awake"}, recordings_dir=str(tmp_path))
    sess.apply_command("run", {"running": True})
    sess.apply_command("record", {"active": True})
    if binary:
        for _ in range(5):
            sess.advance_packed(0.2)
    else:
        for _ in range(5):
            sess.advance(0.2)

    def fail_remove(_path):
        raise PermissionError("locked by antivirus")

    monkeypatch.setattr(os, "remove", fail_remove)
    if auto_stop:
        sess.engine.config.dt = 0.5
        sess.apply_command("speed", {"value": 25})
        sess.engine.set_rhythm("ASYSTOLE")
        sess.engine.hemo.coronary.injury = 1.0
        payload = None
        for _ in range(10):
            snap = parse(sess.advance_packed(1.0) if binary else sess.advance(1.0))
            if snap["download"] is not None:
                payload = snap["download"]
                break
        assert snap["ended"]
    else:
        payload = (
            parse(sess.command_packed("record", json.dumps({"active": False})))
            if binary
            else cmd(sess, "record", active=False)
        )
    assert payload is not None and payload["filename"].endswith(".csv")
    if binary:
        buf = sess.take_download_buffer()
        assert buf is not None and bytes(buf).decode("utf-8").startswith("time,")
    else:
        assert payload["csv"].startswith("time,")
    sess.close()


@pytest.mark.invariant
@pytest.mark.parametrize("binary", [False, True])
def test_recording_read_error_preserves_file_and_allows_retry(monkeypatch, tmp_path, binary):
    """A transient read OSError or worker read failure preserves the CSV on disk and allows stop retry."""
    import builtins
    import os

    sess = WebSession({**PATIENT, "mode": "awake"}, recordings_dir=str(tmp_path))
    sess.apply_command("run", {"running": True})
    sess.apply_command("record", {"active": True})
    for _ in range(5):
        if binary:
            sess.advance_packed(0.2)
        else:
            sess.advance(0.2)

    rec = sess.engine.recorder
    assert rec is not None
    rec_path = rec.file_path
    rec_name = rec.filename
    real_open = builtins.open
    fail_once = {"armed": True}

    def flaky_open(file, mode="r", *args, **kwargs):
        if str(file) == rec_path and "rb" in mode and fail_once["armed"]:
            fail_once["armed"] = False
            raise PermissionError("temporary read lock")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", flaky_open)
    first = (
        parse(sess.command_packed("record", json.dumps({"active": False})))
        if binary
        else cmd(sess, "record", active=False)
    )
    assert first is None
    assert sess.notice is not None and "Could not read recording" in sess.notice
    assert tmp_path.joinpath(rec_name).exists()

    retry = (
        parse(sess.command_packed("record", json.dumps({"active": False})))
        if binary
        else cmd(sess, "record", active=False)
    )
    assert retry is not None and retry["filename"].endswith(".csv")
    if binary:
        staged = sess.take_download_path()
        assert staged == rec_path and staged is not None and os.path.exists(staged)
        # Worker read/EOF failure restores the pending recorder so the user can retry download cleanly.
        sess.release_staged_download(False, "Simulated EOF")
        assert sess._pending_download_recorder is not None
        assert sess.notice is not None and "Simulated EOF" in sess.notice
        retry2 = parse(sess.command_packed("record", json.dumps({"active": False})))
        assert retry2 is not None and retry2.get("binary") is True
        staged2 = sess.take_download_path()
        assert staged2 == rec_path and staged2 is not None and os.path.exists(staged2)
        with real_open(staged2, "rb") as fh:
            assert fh.read().decode("utf-8").startswith("time,")
        sess.release_staged_download(True)
    else:
        assert retry["csv"].startswith("time,")
    sess.close()


def test_session_continues_through_arrest_until_circulation_cannot_return(monkeypatch, tmp_path, advance_web_session):
    session = WebSession(PATIENT, recordings_dir=str(tmp_path))
    engine = session.engine
    engine.config.dt = 0.5
    steps_after_end = []
    step = engine.step

    def recording_step(dt):
        if engine.irreversible_arrest:
            steps_after_end.append(dt)
        step(dt)

    monkeypatch.setattr(engine, "step", recording_step)
    cmd(session, "run", running=True)
    cmd(session, "record", active=True)
    cmd(session, "rhythm", name="Asystole")
    arrest_snap = advance_web_session(session, 20)
    assert engine.state.cardiac_arrest
    assert arrest_snap["running"] and not arrest_snap["ended"]

    # Skip the minutes until ischemic injury is complete; open-session arrest finalizes the CSV.
    engine.hemo.coronary.injury = 1.0
    end_snaps = run_seconds(session, 20, tick_s=10.0)
    snap = end_snaps[-1]
    assert snap["ended"] and not snap["running"] and not snap["recording"]
    assert snap["arrest_reason"] == "Asystole"
    downloads = [s["download"] for s in end_snaps if s["download"] is not None]
    assert len(downloads) == 1
    assert downloads[0]["actions_filename"].endswith("_actions.jsonl")
    assert "circulation_lost" in downloads[0]["actions_jsonl"]
    assert not any(tmp_path.iterdir())
    # The final state is the one at the endpoint, even at 50x.
    assert not steps_after_end
    cmd(session, "run", running=False)
    with pytest.raises(ValueError, match="ended"):
        cmd(session, "run", running=True)
    assert not parse(session.advance(0.2))["running"]
    with pytest.raises(ValueError, match="ended"):
        cmd(session, "drug_bolus", key="epi", amount=100)


# --- Ventilation, Loops, Machine, and Snapshot Blanking --------------------


def test_ventilator_and_bag_settings_survive_handover(advance_time):
    session = WebSession({**PATIENT, "mode": "steady_state"})
    snap = parse(session.advance(0.0))
    assert snap["controls"]["vent"]["on"]

    cmd(session, "vent", mode="PCV", p_insp=18, peep=8, p_max=35, trigger=2.5)
    cmd(session, "bag_settings", rr=20, tv=400, p_max=25)
    cmd(session, "bag_mask", active=True)
    cmd(session, "mask_seal", percent=80)
    controls = parse(session.advance(0.0))["controls"]
    vent, bag = controls["vent"], controls["bag"]
    assert not vent["on"] and bag == {"rr": 20, "tv": 400}
    assert controls["apl"] == 25
    assert controls["mask_seal"] == 80
    assert (vent["mode"], vent["p_insp"], vent["peep"], vent["p_max"], vent["trigger"]) == ("PCV", 18, 8, 35, 2.5)
    cmd(session, "mask_seal", percent=100)

    # The monitor counts every bag breath, and expired volume is near the set volume.
    cmd(session, "run", running=True)
    advance_time(session.engine, 30, dt=0.25)
    vitals = session.snapshot()["vitals"]
    assert vitals["rr"] == 20 and 380 <= vitals["vte"] <= 440

    cmd(session, "vent_power", on=True)
    advance_time(session.engine, 60, dt=0.5)
    snap = session.snapshot()
    settings = session.engine.vent.settings
    assert not snap["controls"]["bag_mask"] and snap["controls"]["bag"] == bag
    assert snap["controls"]["apl"] == 25
    assert (settings.mode, settings.p_insp, settings.peep) == ("PCV", 18, 8)
    assert 25 <= snap["vitals"]["etco2"] <= 50


def test_ventilator_display_and_disconnection_alarm(advance_web_session):
    session = WebSession({**PATIENT, "mode": "steady_state"})
    engine = session.engine
    cmd(session, "run", running=True)
    snaps = run_seconds(session, 12)
    v = snaps[-1]["vitals"]
    assert all(len(samples) == len(snap["waves"]["ecg"]) for snap in snaps for samples in snap["waves"].values())

    # Loops trace each breath as it happens; a completed one spans VTe and Ppeak.
    runs: dict[int, list] = {}
    for snap in snaps:
        for run in snap["loop"]:
            runs.setdefault(run["breath"], []).append(run)
    completed = runs[sorted(runs)[-2]]
    assert len(completed) > 1
    loop = {key: [x for run in completed for x in run[key]] for key in ("paw", "flow", "volume")}
    assert loop["volume"][0] == 0 and max(loop["volume"]) == pytest.approx(v["vte"], rel=0.05)
    assert max(loop["paw"]) == pytest.approx(v["ppeak"], abs=0.5)
    # A stable breath includes the zero-flow boundary at both ends, rather than
    # leaving a gap between the last expiration sample and the next inspiration.
    assert loop["flow"][0] == loop["flow"][-1] == 0
    assert loop["volume"][-1] == pytest.approx(0, abs=1.0)  # Slow aeration changes can shift end-expiratory volume.
    assert loop["paw"][-1] == pytest.approx(loop["paw"][0], abs=0.01)
    # A reloaded page gets the previous and current breaths back.
    session.replay_waves()
    replayed = parse(session.advance(0.0))["loop"]
    assert [run["breath"] for run in replayed] == sorted(runs)[-2:]
    assert replayed[0]["volume"] == loop["volume"]
    assert v["rr_source"] == "co2"
    # Oxygen uptake keeps end-tidal below inspired O2.
    assert 40 < v["eto2"] < v["fio2"] - 3
    assert snaps[-1]["alarms"] == {}

    # A brief disconnection emits a loop reset and must not accumulate into the next episode's delay.
    cmd(session, "airway", mode="None")
    assert session.snapshot()["loop"] == [{"reset": True}]
    assert all("MV" not in snap["alarms"] for snap in run_seconds(session, 10))
    cmd(session, "airway", mode="ETT")
    assert "MV" not in advance_web_session(session, 10)["alarms"]

    # The circuit then measures no exhaled gas, and the MV alarm sounds after its delay.
    cmd(session, "airway", mode="None")
    snaps = run_seconds(session, 18)
    alarm_onset = next(i for i, snap in enumerate(snaps, 1) if snap["alarms"].get("MV") == "low")
    assert 15 <= alarm_onset <= 16
    v = snaps[-1]["vitals"]
    assert v["vte"] is v["ppeak"] is v["eto2"] is None
    # After disconnection RR comes from the patient's chest movement.
    assert v["rr_source"] == "impedance" and v["rr"] < 6.0
    assert v["rr"] == pytest.approx(engine.resp.state.rr, abs=0.1)

    cmd(session, "airway", mode="ETT")
    assert "MV" not in advance_web_session(session, 10)["alarms"]


@pytest.mark.invariant
@pytest.mark.parametrize("mode", [None, *MODES])
def test_loops_retain_the_flow_boundary_across_modes(mode):
    session = WebSession({**PATIENT, "mode": "awake"})
    session.engine.resp.hcvr_slope_baseline = 0.0
    cmd(session, "airway", mode="Mask")
    cmd(session, "vent", mode=mode or "VCV", rr=6, peep=5, p_insp=12, p_support=5)
    cmd(session, "vent_power", on=mode is not None)
    cmd(session, "run", running=True)
    runs: dict[int, list] = {}
    for snap in run_seconds(session, 30, tick_s=5.0):
        for run in snap["loop"]:
            runs.setdefault(run["breath"], []).extend(zip(run["paw"], run["flow"], run["volume"], strict=True))
    completed = [runs[breath] for breath in sorted(runs)[-3:-1]]
    assert max(p[2] for points in completed for p in points) > 350.0
    for points in completed:
        assert points[0][1] == points[-1][1] == 0.0
        assert points[0][2] == 0.0
        assert min(p[1] for p in points) < 0 < max(p[1] for p in points)
        assert max(p[2] for p in points) > 50.0  # Unsupported breaths between mandatory breaths can be smaller.
        if mode in (None, "PSV", "CPAP"):
            assert points[-1][2] == pytest.approx(0.0, abs=0.1)
        elif mode in ("PCV", "SIMV-PC"):
            # Mixed breaths preserve changes in end-expiratory volume.
            assert points[-1][2] != pytest.approx(0.0, abs=0.5)


def test_first_spontaneous_breath_streams_loop_points_during_inspiration():
    """Breath 1 on a facemask streams inspiratory loop points before exhalation begins."""
    session = WebSession({**PATIENT, "mode": "awake"})
    cmd(session, "airway", mode="Mask")
    cmd(session, "run", running=True)
    insp_streamed = False
    for _ in range(30):
        snap = parse(session.advance(0.1))
        for run in snap["loop"]:
            if any(f > 2.0 for f in run["flow"]) and all(f >= -0.5 for f in run["flow"]):
                insp_streamed = True
                break
        if insp_streamed:
            break
    assert insp_streamed


def test_simv_shows_untriggered_breaths_in_numerics_and_loops():
    session = WebSession({**PATIENT, "mode": "awake"})
    engine = session.engine
    engine.resp.hcvr_slope_baseline = 0.0
    engine.resp.rr_0, engine.resp.vt_0 = 18.0, 250.0
    cmd(session, "airway", mode="Mask")
    cmd(session, "vent", mode="SIMV-VC", rr=3, p_insp=8, p_support=5, trigger=20, t_insp=0.5)
    cmd(session, "vent_power", on=True)
    cmd(session, "run", running=True)
    runs: dict[int, list] = {}
    for snap in run_seconds(session, 18, tick_s=3.0):
        for loop in snap["loop"]:
            runs.setdefault(loop["breath"], []).extend(zip(loop["paw"], loop["flow"], loop["volume"], strict=True))
    assert snap["vitals"]["rr"] == pytest.approx(18, abs=0.2)
    assert 200 < snap["vitals"]["vte"] < 260
    assert snap["vitals"]["mv"] > 3.5
    assert snap["vitals"]["etco2"] > 20
    # The latest unsupported breaths retain both limbs and their zero-flow boundaries.
    for breath in sorted(runs)[-3:-1]:
        points = runs[breath]
        assert points[0][1] == points[-1][1] == 0
        assert min(p[1] for p in points) < 0 < max(p[1] for p in points) < 20
        assert 200 < max(p[2] for p in points) < 260
        assert max(p[0] for p in points) < 8  # No pressure support was triggered.


def test_web_apl_vaporizer_refill_and_fluid_warmer_command_round_trips(advance_time):
    session = WebSession({**PATIENT, "mode": "awake"})
    assert session.snapshot()["controls"]["apl"] == 0
    assert session.snapshot()["controls"]["fluid_warmer"] is False
    assert session.snapshot()["controls"]["reservoir"]["state"] == "normal"
    assert session.snapshot()["controls"]["o2_flush"] is False
    session.engine.vaporizer.state.level = 12.5
    assert session.snapshot()["controls"]["vaporizer_level"] == pytest.approx(12.5)
    cmd(session, "refill_vaporizer")
    assert session.snapshot()["controls"]["vaporizer_level"] == pytest.approx(250.0)
    cmd(session, "apl", cmh2o=0.5)
    cmd(session, "fluid_warmer", enabled=True)
    snap = session.snapshot()["controls"]
    assert snap["apl"] == 0.5
    assert snap["fluid_warmer"] is True

    cmd(session, "airway", mode="Mask")
    cmd(session, "apl", cmh2o=20.0)
    cmd(session, "run", running=True)
    session.engine.circuit.reservoir_volume = 0.0
    assert session.snapshot()["controls"]["reservoir"]["state"] == "empty"
    cmd(session, "o2_flush")
    assert session.snapshot()["controls"]["o2_flush"] is True
    advance_time(session.engine, 2.0, dt=0.25, monitors=False)
    assert session.snapshot()["controls"]["reservoir"]["fill"] > 0.3
    assert session.snapshot()["controls"]["o2_flush"] is False

    breaths_before = session.engine.vent.breath_count
    cmd(session, "bag_breath")
    advance_time(session.engine, 6.0, dt=0.25, monitors=False)
    assert session.engine.vent.breath_count >= breaths_before + 1


def test_gas_supply_commands_round_trip():
    """Gas supply pipelines, backup E-cylinders, and ventilator drive gas round-trip via JSON."""
    session = WebSession({**PATIENT, "mode": "steady_state"})
    cmd(session, "gas_pipeline", gas="o2", connected=False)
    cmd(session, "gas_cylinder", gas="o2", valve_open=True)
    cmd(session, "vent_drive", mode="electric")
    gs = session.snapshot()["controls"]["gas_supply"]
    assert gs["o2_pipeline"] is False
    assert gs["o2_cylinder_open"] is True
    assert gs["o2_source"] == "cylinder"
    assert gs["vent_drive_mode"] == "electric"
    cmd(session, "gas_cylinder", gas="o2", replace=True)
    cmd(session, "gas_pipeline", gas="o2", connected=True)
    gs_restored = session.snapshot()["controls"]["gas_supply"]
    assert gs_restored["o2_pipeline"] is True and gs_restored["o2_source"] == "pipeline"


def test_snapshot_blanks_invalid_vitals_on_vfib_esophageal_intubation_and_unsealed_mask(
    advance_time, advance_web_session,
):
    """Web JSON blanks unreadable vitals on VFIB, esophageal intubation, and unsealed mask."""
    base_ss = WebSession({**PATIENT, "mode": "steady_state"})

    # VFIB blanks ST and HR while keeping state floats; asystole displays 0.0 HR.
    rhythm = copy.deepcopy(base_ss)
    rhythm.engine.set_rhythm("ASYSTOLE")
    assert rhythm.snapshot()["vitals"]["hr"] == 0.0
    rhythm.engine.start()
    rhythm.engine.set_rhythm(RhythmType.VFIB)
    rhythm.engine.step(0.5)
    assert rhythm.engine.state.st_depression_mv == 0.0
    v_vfib = rhythm.snapshot()["vitals"]
    assert v_vfib["st_depression_mv"] is None and v_vfib["hr"] is None
    rhythm.engine.set_rhythm("ASYSTOLE")
    rhythm.engine.step(0.5)
    assert rhythm.snapshot()["vitals"]["hr"] == 0.0

    # Ventricular pacing blanks ST depression even during active coronary ischemia.
    paced = copy.deepcopy(base_ss)
    paced.engine.start()
    paced.engine.hemo.coronary.ischemia = 0.6
    paced.engine.set_pacing(mode="vvi", route="epicardial", rate_bpm=110.0, output_ma=10.0)
    advance_time(paced.engine, 4.0, dt=0.5)
    assert paced.engine.state.pacing_capture
    assert paced.snapshot()["vitals"]["st_depression_mv"] is None

    # Esophageal intubation blanks EtO2, EtSevo, EtN2O, and EtMAC.
    esoph = base_ss
    esoph.engine.set_esophageal_intubation(True, gastric_co2_mmhg=18.0)
    advance_web_session(esoph, 10)
    v_esoph = esoph.snapshot()["vitals"]
    assert v_esoph["eto2"] is None and v_esoph["et_sevo"] is None
    assert v_esoph["et_n2o"] is None and v_esoph["et_mac"] is None

    # Mask seal = 0% projects disconnected spirometry/EtCO2/loops and impedance RR;
    # removing an unsealed mask does not emit a false ventilation_stopped warning.
    mask = WebSession({**PATIENT, "mode": "awake"})
    cmd(mask, "airway", mode="Mask")
    cmd(mask, "mask_seal", percent=100)
    advance_web_session(mask, 10)
    cmd(mask, "mask_seal", percent=0)
    assert mask.snapshot()["loop"] == [{"reset": True}]
    snap_m = advance_web_session(mask, 5)
    v_m = snap_m["vitals"]
    assert v_m["ppeak"] is None and v_m["vte"] is None and v_m["mv"] is None
    assert v_m["etco2"] is None and v_m["rr_source"] == "impedance"
    assert snap_m["loop"] == []

    mask.engine.give_drug_bolus("roc", 70.0)
    advance_time(mask.engine, 90.0, dt=2.0, monitors=False)
    assert mask.engine.resp.state.apnea
    cmd(mask, "apl", cmh2o=20)
    cmd(mask, "bag_mask", active=True)
    res_rm_unsealed = cmd(mask, "airway", mode="None")
    assert res_rm_unsealed is None


# --- Medications, Fluids, Labs, and Transfusion ----------------------------


def test_medication_acknowledgments_reflect_accepted_actions_and_survive_reload(advance_time):
    session = WebSession({**PATIENT, "tci_enabled": True})
    assert parse(session.info())["medication_history"] == []
    first = cmd(session, "drug_bolus", key="Propofol", amount=50)["medication"]
    assert first["key"] == "propofol"
    second = cmd(session, "drug_bolus", key="propofol", amount=50)["medication"]
    assert first["time"] == second["time"] == 0
    assert second["id"] == first["id"] + 1
    assert first["text"] == "Propofol 50 mg given"
    cmd(session, "drug_target", key="propofol", target=3)
    stopped = cmd(session, "drug_rate", key="propofol", rate=0)["medication"]
    assert stopped["text"] == "Propofol infusion stopped"
    assert not session.engine.get_drug_state("propofol")["is_tci"]
    assert cmd(session, "drug_rate", key="fentanyl", rate=100.0)["medication"]["key"] == "fentanyl"
    reversal = cmd(session, "sugammadex", mg_per_kg=2)["medication"]
    assert reversal["text"] == "Sugammadex 140 mg given (2 mg/kg)"
    bicarb = cmd(session, "sodium_bicarbonate", meq=50)
    assert bicarb.get("feedback") is None
    assert bicarb["medication"]["key"] == "sodium_bicarbonate"
    assert "Sodium bicarbonate 50 mEq given" in bicarb["medication"]["text"]

    cmd(session, "airway", mode="Mask")
    cmd(session, "vent_power", on=True)
    session.engine.start()
    alb = cmd(session, "albuterol", puffs=4)
    assert "Albuterol MDI 4 puffs given" in alb["medication"]["text"]
    advance_time(session.engine, 10, dt=2.0, monitors=False)
    assert session.engine.state.albuterol_ce > 0.0
    assert any(r.label == "albuterol" for r in session.engine.actions.records)

    before = parse(session.info())["medication_history"]
    session.replay_waves()
    assert parse(session.info())["medication_history"] == before
    for rate in range(55):
        cmd(session, "drug_rate", key="propofol", rate=rate)
    history = parse(session.info())["medication_history"]
    assert len(history) == 50
    assert history[-1]["text"] == "Propofol infusion 54 mcg/kg/min"


@pytest.mark.invariant
def test_tci_repeat_target_is_noop_and_subepsilon_stops_tci():
    """Repeated TCI targets emit no duplicate receipt and sub-epsilon targets stop TCI."""
    sess = WebSession({**PATIENT, "mode": "steady_state", "tci_enabled": True})
    cmd(sess, "drug_target", key="propofol", target=3.0)
    n_act = len(sess.engine.actions.records)
    assert cmd(sess, "drug_target", key="propofol", target=3.0) is None
    assert len(sess.engine.actions.records) == n_act
    stop_tci = cmd(sess, "drug_target", key="propofol", target=1e-12)
    assert "propofol" not in sess.engine.tci and stop_tci is not None and stop_tci.get("medication") is not None


@pytest.mark.invariant
def test_manual_session_hides_and_rejects_tci_for_every_supported_drug():
    session = WebSession({**PATIENT, "mode": "steady_state"})
    drugs = parse(session.info())["drugs"]
    assert all(drug["tci_unit"] is drug["tci_range"] is drug["target_label"] is None for drug in drugs)
    before = session.snapshot()["controls"]["drugs"]
    for spec in DRUG_REGISTRY:
        if spec.has_tci:
            assert not before[spec.key]["is_tci"]
            with pytest.raises(ValueError, match="TCI is disabled"):
                cmd(session, "drug_target", key=spec.key, target=3)
            with pytest.raises(ValueError, match="TCI is disabled"):
                session.engine.enable_tci(spec.key, 3)
    assert session.snapshot()["controls"]["drugs"] == before


@pytest.mark.parametrize("weight", [60.0, 90.0])
def test_weight_based_rates_reach_the_engine_and_round_trip_through_browser_commands(advance_web_session, weight):
    session = WebSession({**PATIENT, "weight": weight})
    specs = {spec["key"]: spec for spec in parse(session.info())["drugs"]}
    for key, rate in (("propofol", 100.0), ("remi", 0.15)):
        assert specs[key]["rate_unit"] == "mcg/kg/min"
        receipt = cmd(session, "drug_rate", key=key, rate=rate)["medication"]
        assert f"{rate:g} mcg/kg/min" in receipt["text"]
    assert session.engine.infusion_rates["propofol"] == pytest.approx(100.0 * weight / 60000)
    assert session.engine.infusion_rates["remi"] == pytest.approx(0.15 * weight / 60)
    snap = advance_web_session(session, 1)
    for key, rate in (("propofol", 100.0), ("remi", 0.15)):
        assert snap["controls"]["drugs"][key]["rate"] == pytest.approx(rate)
        assert not snap["controls"]["drugs"][key]["is_tci"]
    assert session.engine.pk["propofol"].state.c1 > 0 and session.engine.pk["remi"].state.c1 > 0


@pytest.mark.parametrize("kind,label", [
    ("crystalloid", "lactated Ringer's"), ("saline", "0.9% saline"), ("albumin", "5% albumin"), ("blood", "PRBC"),
])
def test_fluid_confirmation_follows_acceptance_and_delivery_continues_over_time(advance_time, kind, label):
    session = WebSession(PATIENT)
    before = session.snapshot()["vitals"]
    receipt = cmd(session, "fluid", kind=kind, volume_ml=250)["fluid"]
    assert receipt == {"time": 0, "text": f"250 mL {label} started"}
    assert session.engine.pending_infusions[0].remaining_ml == 250
    after = session.snapshot()["vitals"]
    assert (after["fluid_in"], after["blood_in"]) == (before["fluid_in"], before["blood_in"])
    cmd(session, "run", running=True)
    advance_time(session.engine, 2.0, dt=1.0, monitors=False)
    delivered = session.snapshot()["vitals"]
    assert 0 < delivered["blood_in" if kind == "blood" else "fluid_in"] < 250
    assert 0 < session.engine.pending_infusions[0].remaining_ml < 250


def test_blood_gas_freezes_values_at_draw_survives_reload_and_tracks_calcium_receipt():
    session = WebSession({**PATIENT, "mode": "steady_state"})
    state = session.engine.state
    first = cmd(session, "blood_gas")["blood_gas"]
    assert first["ready_at"] - first["drawn_at"] == pytest.approx(120)
    assert (first["ph"], first["lactate"], first["base_excess"]) == pytest.approx(
        (state.ph, state.lactate, state.base_excess), abs=0.01,
    )
    assert first["potassium"] == pytest.approx(4.0, abs=0.05)

    receipt = cmd(session, "calcium_chloride", mg=1000)["medication"]
    assert receipt["text"] == "Calcium chloride 1000 mg given"
    second = cmd(session, "blood_gas")["blood_gas"]
    assert second["ionized_calcium"] > first["ionized_calcium"] + 0.2

    # Subsequent live pH changes do not mutate already-drawn blood gas records.
    session.engine.state.ph = first["ph"] + 0.12
    info = parse(session.info())
    assert info["blood_gases"] == [first, second]
    assert info["medication_history"][-1] == receipt


def test_transfusion_products_and_coag_panel_round_trip(advance_time):
    """PRBCs, plasma products, blood_in accounting, and coagulation panels round-trip via JSON."""
    session = WebSession({**PATIENT, "mode": "steady_state"})
    cmd(session, "run", running=True)
    res_prbc = cmd(session, "fluid", kind="blood", volume_ml=100)
    assert "PRBC" in res_prbc["fluid"]["text"]
    assert "FFP" in cmd(session, "fluid", kind="ffp", volume_ml=50)["fluid"]["text"]
    assert "platelets" in cmd(session, "fluid", kind="platelets", volume_ml=50)["fluid"]["text"]
    assert "cryoprecipitate" in cmd(session, "fluid", kind="cryoprecipitate", volume_ml=25)["fluid"]["text"]
    cmd(session, "fluid", kind="crystalloid", volume_ml=100)
    mid = session.snapshot()
    assert mid["controls"]["pending_infusions"]["blood_ml"] == pytest.approx(225, abs=1)
    assert mid["controls"]["pending_infusions"]["fluid_ml"] == pytest.approx(100, abs=1)
    advance_time(session.engine, 240, dt=5.0, monitors=False)
    end = session.snapshot()
    assert end["vitals"]["blood_in"] == pytest.approx(225.0, abs=1.0)
    assert end["controls"]["pending_infusions"] == {"fluid_ml": 0, "blood_ml": 0}
    coag = cmd(session, "coag_panel")["coag_panel"]
    assert coag["inr"] == pytest.approx(1.0, abs=0.05)
    assert coag["ready_at"] == pytest.approx(coag["drawn_at"] + 120.0)
    assert len(parse(session.info())["coag_panels"]) == 1


def test_glucose_insulin_dextrose_and_poc_meter_round_trip(advance_time):
    """Type 2 diabetes, baseline glucose, dextrose fluids, regular insulin, and POC glucose round-trip via JSON."""
    session = WebSession({**PATIENT, "mode": "awake", "type2_diabetes": True, "baseline_glucose": 210.0})
    info = parse(session.info())
    assert info["patient"]["type2_diabetes"] is True
    assert info["patient"]["baseline_glucose"] == pytest.approx(210.0)
    assert info["glucoses"] == []
    assert any(
        drug["key"] == "insulin"
        and drug["rate_unit"] == "U/hr"
        and drug["name"].startswith(drug["generic_name"])
        for drug in info["drugs"]
    )

    cmd(session, "run", running=True)
    poc0 = cmd(session, "glucose")["glucose"]
    assert poc0["glucose"] == pytest.approx(210.0, abs=1.0)
    assert poc0["ready_at"] == pytest.approx(poc0["drawn_at"] + 10.0)
    abg0 = cmd(session, "blood_gas")["blood_gas"]
    assert abg0["glucose"] == pytest.approx(210.0, abs=1.0)

    # Regular insulin bolus and infusion post receipts without warning when hyperglycemic.
    bolus_res = cmd(session, "drug_bolus", key="insulin", amount=5.0)
    assert bolus_res.get("feedback") is None
    assert "Insulin 5 U given" in bolus_res["medication"]["text"]
    rate_res = cmd(session, "drug_rate", key="insulin", rate=4.0)
    assert rate_res.get("feedback") is None
    assert "4 U/hr" in rate_res["medication"]["text"]

    # D50W and D10W route through the Drugs tab (returning both fluid and medication receipts with gram doses),
    # while D5W is a Circulation fluid.
    for kind, vol, label, grams in (("d50w", 50, "D50W", "25 g"), ("d10w", 100, "D10W", "10 g"), ("d5w", 250, "D5W", None)):
        res = cmd(session, "fluid", kind=kind, volume_ml=vol)
        assert label in res["fluid"]["text"]
        if kind in ("d50w", "d10w"):
            assert res["medication"]["key"] == kind
            assert label in res["medication"]["text"] and grams in res["medication"]["text"]
        else:
            assert "medication" not in res
    advance_time(session.engine, 15.0, dt=1.0, monitors=False)
    assert cmd(session, "glucose")["glucose"]["glucose"] > 220.0

    hist_keys = [entry["key"] for entry in parse(session.info())["medication_history"]]
    assert {"d50w", "d10w"} <= set(hist_keys)
    assert "d5w" not in hist_keys


# --- Resuscitation, Pacing, and Toxicity -----------------------------------


def test_resuscitation_commands_reach_the_engine_and_warn_on_awake_cardioversion(
    monkeypatch, shock_succeeds, advance_time, advance_web_session,
):
    session = WebSession({**PATIENT, "mode": "awake"})
    engine = session.engine
    monkeypatch.setattr(engine, "_shock_rng", shock_succeeds)
    cmd(session, "run", running=True)
    cmd(session, "rhythm", name="Supraventricular tachycardia")
    assert "not charged" in cmd(session, "shock", synchronized=True)["shock"]["text"]
    cmd(session, "charge_defibrillator")
    assert session.snapshot()["controls"]["defibrillator"]["status"] == "charging"
    advance_time(engine, 6.0, dt=1.0, monitors=False)
    assert session.snapshot()["controls"]["defibrillator"]["status"] == "ready"
    result = cmd(session, "shock", synchronized=True)
    assert result["shock"]["text"] == "Waiting for an R wave"
    snap = advance_web_session(session, 1)
    assert snap["controls"]["defibrillator"]["last_shock"]["text"] == "Synchronized shock 200 J delivered"
    assert snap["controls"]["clinical_feedback"]["code"] == "shock_while_responsive"
    assert engine.hemo.rhythm_type.name == "SINUS"
    assert session.snapshot()["controls"]["ecg_rhythm"] == "Sinus rhythm"
    cmd(session, "rhythm", name="Ventricular fibrillation")
    cmd(session, "charge_defibrillator")
    advance_time(engine, 6.0, dt=1.0, monitors=False)
    assert cmd(session, "shock", synchronized=True)["shock"]["text"] == "No R wave detected; no shock delivered"
    cmd(session, "compressions", active=True)
    started = engine.state.time
    advance_time(engine, 5.0, dt=1.0, monitors=False)
    snap = session.snapshot()
    assert snap["controls"]["compressions"] == {"active": True, "since": started}
    assert snap["vitals"]["art"][1] > 20
    # Unconscious in VF, an unsynchronized shock proceeds without an awake-shock warning.
    assert cmd(session, "shock", synchronized=False).get("feedback") is None
    assert session.snapshot()["controls"]["ecg_rhythm"] == "Sinus rhythm"


def test_pacing_and_defib_energy_commands_round_trip(advance_time):
    """Pacing, variable defibrillator energy, and disarm controls round-trip via JSON."""
    session = WebSession({**PATIENT, "mode": "steady_state"})
    session.engine.config.dt = 0.5
    cmd(session, "run", running=True)

    cmd(session, "pacing", mode="vvi", route="transcutaneous", rate_bpm=95, output_ma=80)
    advance_time(session.engine, 3.0, dt=1.0, monitors=False)
    pm = session.snapshot()["controls"]["pacemaker"]
    assert pm["mode"] == "vvi" and pm["rate"] == 95 and pm["output_ma"] == 80
    cmd(session, "pacing", mode="off")
    assert session.snapshot()["controls"]["pacemaker"]["mode"] == "off"

    cmd(session, "defib_energy", energy_j=360)
    assert session.snapshot()["controls"]["defibrillator"]["energy_j"] == 360
    cmd(session, "charge_defibrillator")
    advance_time(session.engine, 8.0, dt=1.0, monitors=False)
    assert session.snapshot()["controls"]["defibrillator"]["status"] == "ready"
    cmd(session, "disarm_defibrillator")
    assert session.snapshot()["controls"]["defibrillator"]["status"] == "idle"


def test_lipid_bolus_and_infusion_reach_the_engine_and_round_trip_through_controls(advance_time):
    session = WebSession({**PATIENT, "mode": "awake"})
    receipt = cmd(session, "fluid", kind="lipid", volume_ml=100)
    assert "20% lipid emulsion over 2.5 min" in receipt["fluid"]["text"]
    cmd(session, "lipid_rate", ml_min=17.5)
    controls = session.snapshot()["controls"]
    assert controls["lipid"] == {"rate": 17.5, "total_ml": 0, "max_ml": 840}
    assert not controls["convulsions"]
    cmd(session, "run", running=True)
    advance_time(session.engine, 10, dt=2.0, monitors=False)
    assert session.snapshot()["controls"]["lipid"]["total_ml"] > 5.0
    session.engine.pending_infusions.clear()
    cmd(session, "lipid_rate", ml_min=0)
    assert session.snapshot()["controls"]["lipid"]["rate"] == 0.0
    before = session.engine.toxicity.total_lipid_ml
    advance_time(session.engine, 2, dt=1.0, monitors=False)
    assert session.engine.toxicity.total_lipid_ml == before


def test_web_extended_toxicity_reversals_magnesium_and_methemoglobinemia(advance_time):
    """Verify UI drug filtering, LAST/MetHb events, MgSO4 commands, and ABG analytes."""
    s = WebSession({**PATIENT, "mode": "awake"})
    info = parse(s.info())
    drug_keys = {d["key"] for d in info["drugs"]}
    assert {"naloxone", "flumazenil", "methylene_blue"} <= drug_keys
    assert "bupivacaine" not in drug_keys and "ropivacaine" not in drug_keys
    controls0 = s.snapshot()["controls"]
    assert "bupivacaine" not in controls0["drugs"] and "ropivacaine" not in controls0["drugs"]

    # Magnesium bolus and infusion commands + ABG magnesium field.
    cmd(s, "run", running=True)
    mg_res = cmd(s, "magnesium_sulfate", grams=4.0)
    assert "Magnesium sulfate 4 g given" in mg_res["medication"]["text"]
    mg_rate = cmd(s, "magnesium_rate", g_hr=2.0)
    assert "2 g/hr" in mg_rate["medication"]["text"]
    advance_time(s.engine, 90, dt=5.0, monitors=False)
    snap_mg = s.snapshot()
    assert snap_mg["controls"]["magnesium"]["rate"] == pytest.approx(2.0)
    assert snap_mg["controls"]["magnesium"]["serum_mmol_l"] > 1.2
    abg_mg = cmd(s, "blood_gas")["blood_gas"]
    assert abg_mg["magnesium"] > 1.2 and abg_mg["methb_pct"] == pytest.approx(0.0)

    # LAST crisis trigger -> controls exposure -> clear.
    cmd(s, "last_crisis", active=True, drug="bupivacaine")
    advance_time(s.engine, 20, dt=5.0, monitors=False)
    assert s.snapshot()["controls"]["last_crisis"]["active"] is True
    cmd(s, "last_crisis", active=False)
    assert s.snapshot()["controls"]["last_crisis"]["active"] is False

    # Methemoglobinemia trigger -> ABG methb_pct -> clear.
    cmd(s, "methemoglobinemia", active=True, agent="benzocaine")
    advance_time(s.engine, 60, dt=5.0, monitors=False)
    snap_mh = s.snapshot()
    assert snap_mh["controls"]["methemoglobinemia"]["active"] is True
    assert snap_mh["controls"]["methemoglobinemia"]["methb_pct"] > 5.0
    abg_mh = cmd(s, "blood_gas")["blood_gas"]
    assert abg_mh["methb_pct"] > 5.0
    cmd(s, "methemoglobinemia", active=False)
    assert s.snapshot()["controls"]["methemoglobinemia"]["active"] is False

    # Paused open session exposes triggered LAST agent immediately and accumulates Mg infusion once running.
    paused = WebSession({"mode": "steady_state"})
    paused.engine.trigger_last_crisis("lidocaine", 300.0)
    snap_paused = paused.snapshot()
    assert snap_paused["controls"]["last_crisis"]["active"] is True
    assert snap_paused["controls"]["last_crisis"]["agent"] == "lidocaine"
    paused.engine.set_magnesium_infusion(6.0)
    cmd(paused, "run", running=True)
    advance_time(paused.engine, 60, dt=5.0, monitors=False)
    assert paused.snapshot()["controls"]["magnesium"]["total_g"] >= 0.09


# --- Extracorporeal Support and Anticoagulation ----------------------------


def test_extracorporeal_va_ecmo_and_multisite_blood_gas_round_trip(advance_time):
    """VA ECMO controls, ARDS shunt, multi-site ABGs, timeline entry, and Lee 2015 lipid advisory round-trip via JSON."""
    session = WebSession({**PATIENT, "mode": "steady_state", "arterial_line_enabled": True})
    cmd(session, "run", running=True)
    snap0 = parse(session.advance(0.0))
    assert snap0["controls"]["extracorporeal"]["active"] is False
    assert snap0["controls"]["extracorporeal"]["mode"] == "none"

    cmd(session, "ards_shunt", percent=55)
    assert parse(session.advance(0.0))["controls"]["ards_shunt"] == pytest.approx(55.0)

    cmd(
        session,
        "extracorporeal_start",
        mode="va_ecmo",
        blood_flow=3.5,
        sweep_gas=4.0,
        cannulation="peripheral_fem",
        fio2_percent=80,
        bypass_alarm_mode=True,
    )
    advance_time(session.engine, 15, dt=5.0, monitors=False)
    snap_va = parse(session.advance(0.0))
    assert any("VA ECMO started" in item["text"] for item in snap_va["timeline"])
    ec_va = snap_va["controls"]["extracorporeal"]
    assert ec_va["active"] is True
    assert ec_va["mode"] == "va_ecmo"
    assert ec_va["cannulation"] == "peripheral_fem"
    assert ec_va["flow"] == pytest.approx(3.5, abs=0.05)
    assert ec_va["fio2"] == pytest.approx(80.0)
    assert ec_va["bypass_alarm_mode"] is True
    assert session.engine.extracorporeal.state.sweep_fio2 == pytest.approx(0.80)
    assert 10.0 <= ec_va["pre_so2"] <= 100.0

    abg_rad = cmd(session, "blood_gas", site="right_radial")["blood_gas"]
    abg_fem = cmd(session, "blood_gas", site="femoral")["blood_gas"]
    abg_pre = cmd(session, "blood_gas", site="pre_oxy")["blood_gas"]
    assert abg_rad["site"] == "right_radial"
    assert abg_fem["site"] == "femoral"
    assert abg_pre["site"] == "pre_oxy"
    assert abg_fem["pao2"] > abg_rad["pao2"]
    assert 15.0 <= abg_pre["hco3"] <= 32.0

    # Lee 2015: 20% lipid bolus or infusion on active VA-ECMO emits non-blocking advisory.
    bolus_res = cmd(session, "fluid", kind="lipid", volume_ml=100.0)
    assert bolus_res["feedback"]["code"] == "lipid_on_extracorporeal"
    assert bolus_res["feedback"]["level"] == "warning"
    rate_res = cmd(session, "lipid_rate", ml_min=15.0)
    assert rate_res["feedback"]["code"] == "lipid_on_extracorporeal"
    assert rate_res["feedback"]["level"] == "warning"

    cmd(session, "extracorporeal_stop")
    assert parse(session.advance(0.0))["controls"]["extracorporeal"]["active"] is False


def test_extracorporeal_cpb_cardioplegia_and_ph_stat_round_trip(advance_time, advance_web_session):
    """CPB LV vent, cardioplegia, reservoir fluid/reinfusion, sweep FCO2, and pH-stat ABGs round-trip via JSON."""
    session = WebSession({**PATIENT, "mode": "steady_state", "arterial_line_enabled": True})
    session.engine.config.dt = 0.5
    cmd(session, "run", running=True)
    cmd(session, "drug_bolus", key="heparin", amount=25000)

    cmd(
        session,
        "extracorporeal_start",
        mode="cpb",
        blood_flow=4.5,
        sweep_gas=3.0,
        water_target_c=28.0,
        blood_gas_strategy="ph_stat",
        lv_vent=1.5,
    )
    assert session.engine.extracorporeal.state.lv_vent_l_min == pytest.approx(1.5)
    cmd(
        session,
        "extracorporeal_settings",
        cross_clamp=True,
        cardioplegia=True,
        sweep_sevo=1.5,
        sweep_fco2=0.04,
        lv_vent=2.5,
    )
    assert session.engine.extracorporeal.state.lv_vent_l_min == pytest.approx(2.5)
    cpg_res = cmd(session, "cardioplegia_dose", protocol="del_nido", route="retrograde", phase="induction")
    assert "del Nido" in cpg_res["fluid"]["text"]

    snap_cpb = advance_web_session(session, 10)
    ec_cpb = snap_cpb["controls"]["extracorporeal"]
    assert ec_cpb["mode"] == "cpb"
    assert ec_cpb["cross_clamp"] is True
    assert ec_cpb["cardioplegia"] is True
    assert ec_cpb["sevo"] == pytest.approx(1.5)
    assert ec_cpb["fco2"] == pytest.approx(4.0)
    assert ec_cpb["blood_gas_strategy"] == "ph_stat"
    assert ec_cpb["lv_vent"] == pytest.approx(2.5)
    assert ec_cpb["cardioplegia_protocol"] == "del_nido"
    assert ec_cpb["cardioplegia_route"] == "retrograde"
    assert ec_cpb["cardioplegia_active"] is True
    assert snap_cpb["vitals"]["art"][0] is None and snap_cpb["vitals"]["art"][2] > 40.0

    cmd(session, "cardioplegia_stop")
    assert session.snapshot()["controls"]["extracorporeal"]["cardioplegia_active"] is False

    # Continued cooling under pH-stat shifts the blood-gas reporting temperature below 36.5 C.
    advance_time(session.engine, 50, dt=5.0, monitors=False)
    abg = cmd(session, "blood_gas")["blood_gas"]
    assert abg["report_temp_c"] < 36.5

    # Reservoir fluid addition, partial cap, and full-reservoir reporting.
    res_before = parse(session.advance(0.0))["controls"]["extracorporeal"]["reservoir_ml"]
    receipt = cmd(session, "cpb_reservoir_fluid", volume_ml=500, kind="crystalloid")
    assert "CPB reservoir" in receipt["fluid"]["text"]
    assert parse(session.advance(0.0))["controls"]["extracorporeal"]["reservoir_ml"] > res_before + 350.0

    session.engine.extracorporeal.state.reservoir_volume_ml = (
        session.engine.extracorporeal.config.cpb_reservoir_max_ml - 100.0
    )
    partial = cmd(session, "cpb_reservoir_fluid", volume_ml=500, kind="crystalloid")
    assert "100 mL" in partial["fluid"]["text"]
    full = cmd(session, "cpb_reservoir_fluid", volume_ml=500, kind="crystalloid")
    assert "full" in full["fluid"]["text"].lower()

    # Stopping CPB is blocked while the aortic cross-clamp is engaged; unclamping allows separation
    # and default reservoir reinfusion back to the patient.
    blocked_stop = cmd(session, "extracorporeal_stop")
    assert blocked_stop["feedback"]["code"] == "cpb_stop_while_clamped"
    assert blocked_stop["feedback"]["level"] == "blocked"
    assert session.engine.extracorporeal.is_cpb is True

    cmd(session, "extracorporeal_settings", cross_clamp=False, cardioplegia=False)
    bv_before = session.engine.hemo.patient_blood_volume
    assert session.engine.extracorporeal.state.reservoir_volume_ml > 100.0
    cmd(session, "extracorporeal_stop")
    assert session.engine.hemo.patient_blood_volume > bv_before + 100.0
    assert parse(session.advance(0.0))["controls"]["extracorporeal"]["active"] is False


def test_cpb_act_gate_and_protamine_bypass_blocks():
    """ACT gate, VV ECMO feedback clearing, CPB protamine blocks (including downward rate), and protamine_reaction."""
    session = WebSession({**PATIENT, "mode": "steady_state", "arterial_line_enabled": True})
    cmd(session, "run", running=True)
    act0 = cmd(session, "act")["act"]
    assert act0["act_s"] == pytest.approx(120.0, abs=1.0)
    assert act0["ready_at"] == pytest.approx(act0["drawn_at"] + 60.0)

    cpb_res = cmd(session, "extracorporeal_start", mode="cpb", blood_flow=4.5, sweep_gas=3.0)
    assert cpb_res["feedback"]["code"] == "cpb_low_act"
    assert cpb_res["feedback"]["level"] == "blocked"
    assert session.engine.extracorporeal.is_active is False

    vv_res = cmd(session, "extracorporeal_start", mode="vv_ecmo", blood_flow=4.0, sweep_gas=4.0)
    assert vv_res == {"feedback": None}
    assert session.engine.extracorporeal.is_active is True
    assert parse(session.advance(0.0))["controls"]["clinical_feedback"] is None
    cmd(session, "extracorporeal_stop", reinfuse=False)

    cmd(session, "drug_bolus", key="heparin", amount=21000)
    assert cmd(session, "act")["act"]["act_s"] >= 480.0
    cpb_ok = cmd(session, "extracorporeal_start", mode="cpb", blood_flow=4.5, sweep_gas=3.0)
    assert cpb_ok is None
    assert session.engine.extracorporeal.is_cpb is True

    prot_bolus_block = cmd(session, "drug_bolus", key="protamine", amount=50)
    assert prot_bolus_block["feedback"]["code"] == "protamine_on_bypass"
    assert prot_bolus_block["feedback"]["level"] == "blocked"
    assert "medication" not in prot_bolus_block
    assert session.engine.pk["protamine"].state.c1 == 0.0

    prot_rate_block = cmd(session, "drug_rate", key="protamine", rate=20)
    assert prot_rate_block["feedback"]["code"] == "protamine_on_bypass"
    assert prot_rate_block["feedback"]["level"] == "blocked"
    assert session.engine.infusion_rates["protamine"] == 0.0

    # Downward protamine rate reduction while on bypass is still blocked (never skipped by reducing=True).
    session.engine.infusion_rates["protamine"] = 50.0 / 60.0
    prot_down_block = cmd(session, "drug_rate", key="protamine", rate=40)
    assert prot_down_block["feedback"]["code"] == "protamine_on_bypass"
    assert prot_down_block["feedback"]["level"] == "blocked"
    cmd(session, "extracorporeal_stop", reinfuse=True)

    cmd(session, "protamine_reaction", active=True)
    assert parse(session.advance(0.0))["controls"]["protamine_reaction"] is True
    cmd(session, "protamine_reaction", active=False)
    assert parse(session.advance(0.0))["controls"]["protamine_reaction"] is False


@pytest.mark.invariant
def test_web_extracorporeal_command_atomicity(advance_time):
    """Extracorporeal commands stay atomic on invalid multi-field, FiO2, clamp, and empty-reservoir updates."""
    session = WebSession({**PATIENT, "mode": "steady_state"})
    cmd(session, "drug_bolus", key="heparin", amount=25000)
    cmd(session, "extracorporeal_start", mode="cpb", blood_flow=4.5, sweep_gas=3.0)
    with pytest.raises(ValueError, match="sweep gas"):
        cmd(session, "extracorporeal_settings", blood_flow=2.5, sweep_gas=99.0)
    assert session.engine.extracorporeal.state.target_blood_flow_l_min == pytest.approx(4.5)
    fio2_before = session.engine.extracorporeal.state.sweep_fio2
    with pytest.raises(ValueError, match="Conflicting"):
        cmd(session, "extracorporeal_settings", sweep_fio2=0.8, fio2_percent=50)
    assert session.engine.extracorporeal.state.sweep_fio2 == pytest.approx(fio2_before)
    with pytest.raises(ValueError, match="cross-clamp"):
        cmd(session, "extracorporeal_settings", cross_clamp=False, cardioplegia=True)
    assert not session.engine.extracorporeal.state.aortic_cross_clamp
    assert not session.engine.extracorporeal.state.cardioplegia_arrest
    res_before = session.engine.extracorporeal.state.reservoir_volume_ml
    with pytest.raises(ValueError, match="volume"):
        cmd(session, "cpb_reservoir_fluid", volume_ml=-50, kind="crystalloid")
    assert session.engine.extracorporeal.state.reservoir_volume_ml == pytest.approx(res_before)
    cmd(session, "extracorporeal_stop", reinfuse=False)

    # Empty-reservoir closed-venous CPB settings batch rejects atomically with zero state or action-log mutations.
    session.engine.start()
    advance_time(session.engine, 0.5, dt=0.5, monitors=False)
    session.engine.start_cpb(blood_flow_l_min=0.0, initial_reservoir_ml=0.0, venous_clamp_open=0.0)
    n_logs = len(session.engine.actions)
    with pytest.raises(ValueError, match="isolated"):
        cmd(session, "extracorporeal_settings", blood_flow=4.0, sweep_gas=5.0, cross_clamp=True, cardioplegia=True)
    assert session.engine.extracorporeal.state.aortic_cross_clamp is False
    assert session.engine.extracorporeal.state.target_blood_flow_l_min == 0.0
    assert len(session.engine.actions) == n_logs


def test_txa_plasmalyte_and_rotem_round_trip(advance_time):
    """TXA dosing, Plasma-Lyte fluids, progressive ROTEM, and PMP volatile warning round-trip."""
    session = WebSession({**PATIENT, "mode": "steady_state", "arterial_line_enabled": True})
    cmd(session, "run", running=True)
    cmd(session, "drug_bolus", key="heparin", amount=21000)

    txa_spec = next(d for d in parse(session.info())["drugs"] if d["key"] == "txa")
    assert txa_spec["default_bolus"] == pytest.approx(1000.0)
    assert txa_spec["max_rate"] == pytest.approx(2000.0)
    txa_bolus = cmd(session, "drug_bolus", key="txa", amount=1000)
    assert "Tranexamic acid 1000 mg" in txa_bolus["medication"]["text"]
    txa_rate = cmd(session, "drug_rate", key="txa", rate=125)
    assert "125 mg/hr" in txa_rate["medication"]["text"]
    advance_time(session.engine, 10, dt=5.0, monitors=False)
    assert session.engine.state.txa_cp > 15.0
    cmd(session, "drug_rate", key="txa", rate=0)

    pl_receipt = cmd(session, "fluid", kind="plasmalyte", volume_ml=500)
    assert "Plasma-Lyte" in pl_receipt["fluid"]["text"]
    rotem_res = cmd(session, "rotem")["rotem"]
    assert rotem_res["started_at"] == pytest.approx(rotem_res["drawn_at"] + 60.0)
    assert rotem_res["complete_at"] == pytest.approx(rotem_res["started_at"] + 2700.0)
    assert rotem_res["extem"]["a5_mm"] > 0 and rotem_res["extem"]["tau_s"] > 0
    assert len(parse(session.info())["rotems"]) == 1

    vv_warn = cmd(session, "extracorporeal_start", mode="vv_ecmo", blood_flow=4.0, sweep_gas=4.0, sweep_sevo=2.0)
    assert vv_warn["feedback"]["code"] == "pmp_volatile_delivery"
    cmd(session, "extracorporeal_stop", reinfuse=False)
    cmd(session, "extracorporeal_start", mode="cpb", blood_flow=4.5, sweep_gas=3.0)
    res_pl = cmd(session, "cpb_reservoir_fluid", volume_ml=500, kind="plasmalyte")
    assert "Plasma-Lyte" in res_pl["fluid"]["text"]
    cmd(session, "extracorporeal_stop", reinfuse=False)


# --- Airway Crises, Thoracic/Embolism Events, and Neuraxial ----------------


def test_airway_crisis_and_thoracic_embolism_commands_round_trip():
    """Airway, thoracic, and embolism crisis catalog entries and open-sim controls round-trip via JSON."""
    cat = parse(web.catalog())
    scenarios_by_id = {entry["id"]: entry for entry in cat["scenarios"]}
    for sid in (
        "failed_laryngoscopy",
        "esophageal_intubation",
        "tension_pneumothorax",
        "venous_air_embolism",
        "pulmonary_embolism",
        "high_spinal",
    ):
        assert scenarios_by_id[sid]["category"] == "crisis"

    session = WebSession({**PATIENT, "mode": "steady_state"})
    dist_keys = {d["key"] for d in parse(session.info())["disturbances"]}
    assert dist_keys == {"stim_intubation_pulse", "stim_sustained_surgery"}
    cmd(session, "run", running=True)
    cmd(session, "difficult_airway", profile="anterior_dl")
    cmd(session, "airway", mode="Mask")
    cmd(session, "airway_technique", technique="dl")
    fail_res = cmd(session, "airway", mode="ETT")
    assert fail_res["feedback"]["code"] == "failed_laryngoscopy"
    assert fail_res["feedback"]["level"] == "blocked"
    cmd(session, "oral_airway", placed=True)
    cmd(session, "two_hand_mask", active=True)
    ac = parse(session.advance(0.0))["controls"]["airway_crisis"]
    assert ac["difficult_profile"] == "anterior_dl"
    assert ac["oral_airway"] is True and ac["two_hand_mask"] is True
    assert ac["attempts"] == 1 and ac["last_view"] == "Grade III"

    cmd(session, "airway", mode="SGA")
    assert parse(session.advance(0.0))["controls"]["airway"] == "SGA"
    cmd(session, "perform_fona")
    assert parse(session.advance(0.0))["controls"]["airway"] == "FONA"
    fona_rm = cmd(session, "airway", mode="Mask")
    assert fona_rm["feedback"]["code"] == "fona_removal_blocked"
    assert fona_rm["feedback"]["level"] == "blocked"
    assert parse(session.advance(0.0))["controls"]["airway"] == "FONA"
    fona_ett = cmd(session, "airway", mode="ETT")
    assert fona_ett["feedback"]["code"] == "fona_removal_blocked"
    assert parse(session.advance(0.0))["controls"]["airway"] == "FONA"

    cmd(session, "difficult_airway", profile="none")
    session.engine.set_airway_mode("Mask")
    cmd(session, "esophageal_intubation", armed=True)
    assert parse(session.advance(0.0))["controls"]["airway_crisis"]["esophageal_armed"] is True
    cmd(session, "airway", mode="ETT", technique="dl")
    assert parse(session.advance(0.0))["controls"]["airway_crisis"]["esophageal_active"] is True
    cmd(session, "esophageal_intubation", active=False)
    assert parse(session.advance(0.0))["controls"]["airway_crisis"]["esophageal_active"] is False

    cmd(session, "pneumothorax", active=True)
    assert parse(session.advance(0.0))["controls"]["pneumothorax"]["active"] is True
    ptx_res = cmd(session, "chest_decompress")
    assert "Chest decompression" in ptx_res["procedure"]["text"]
    assert parse(session.advance(0.0))["controls"]["pneumothorax"]["decompressed"] is True

    cmd(session, "pulmonary_embolism", active=True)
    assert parse(session.advance(0.0))["controls"]["embolism"]["pe_active"] is True
    pe_res = cmd(session, "pe_thrombolysis")
    assert "thrombolysis" in pe_res["procedure"]["text"].lower()
    assert parse(session.advance(0.0))["controls"]["embolism"]["thrombolysis"] is True
    cmd(session, "pulmonary_embolism", active=False)

    cmd(session, "venous_air_embolism", active=True)
    assert parse(session.advance(0.0))["controls"]["embolism"]["vae_active"] is True
    cmd(session, "central_line", placed=True)
    vae_res = cmd(session, "vae_aspirate")
    assert "CVC" in vae_res["procedure"]["text"]
    cmd(session, "venous_air_embolism", active=False)

    # Right lateral positioning, ETT depth/repositioning, OLV isolation/CPAP, and cardiac tamponade.
    cmd(session, "position", position="right_lateral")
    assert parse(session.advance(0.0))["controls"]["position"] == "right_lateral"
    cmd(session, "right_mainstem", active=True)
    assert parse(session.advance(0.0))["controls"]["one_lung"]["endobronchial"] is True
    repos_res = cmd(session, "reposition_ett")
    assert "repositioned" in repos_res["procedure"]["text"].lower()
    assert parse(session.advance(0.0))["controls"]["one_lung"]["endobronchial"] is False
    cmd(session, "lung_isolation", mode="dlt_left", isolated_lung="right", dlt_size_fr=39)
    cmd(session, "nondependent_cpap", cmh2o=5.0, reinflate=True)
    ol_ctrl = parse(session.advance(0.0))["controls"]["one_lung"]
    assert ol_ctrl["mode"] == "dlt_left" and ol_ctrl["isolated_lung"] == "right" and ol_ctrl["nondep_cpap"] == 5
    reinf_res = cmd(session, "reinflate_nondependent")
    assert "reinflated" in reinf_res["procedure"]["text"].lower()
    cmd(session, "lung_isolation", mode="none")

    cmd(session, "cardiac_tamponade", active=True, initial_volume_ml=220.0, rate_ml_min=10.0)
    tamp_ctrl = parse(session.advance(0.0))["controls"]["tamponade"]
    assert tamp_ctrl["active"] is True and tamp_ctrl["volume_ml"] >= 200
    peric_res = cmd(session, "pericardiocentesis", volume_ml=150.0, continuous_drain=True)
    assert "pericardiocentesis" in peric_res["procedure"]["text"].lower()
    assert parse(session.advance(0.0))["controls"]["tamponade"]["drained"] is True
    win_res = cmd(session, "pericardial_window")
    assert "window" in win_res["procedure"]["text"].lower()


def test_neuraxial_commands_round_trip(advance_time):
    """Spinal, epidural bolus/infusion, level checks, numeric/case-normalized args, and high spinal round-trip."""
    awake = WebSession({**PATIENT, "mode": "awake"})
    cmd(awake, "run", running=True)
    sp = cmd(awake, "neuraxial_spinal", drug=" Bupivacaine ", dose_mg=12.5, baricity=" HYPERBARIC ")
    assert "Spinal hyperbaric bupivacaine 12.5 mg" in sp["medication"]["text"]
    advance_time(awake.engine, 180, dt=5.0, monitors=False)
    block = parse(awake.advance(0.0))["controls"]["neuraxial"]
    assert block["last_check"] is None and "sensory_label" not in block
    finding = cmd(awake, "patient_exam", domain="neuraxial")["exam"]["summary"]
    level = parse(awake.advance(0.0))["controls"]["neuraxial"]["last_check"]["sensory_label"]
    assert level != "None" and level in finding
    cmd(awake, "neuraxial_clear")
    assert parse(awake.advance(0.0))["controls"]["neuraxial"]["active"] is False

    # Numeric string arguments validate and parse cleanly.
    sp_str = cmd(awake, "neuraxial_spinal", drug="bupivacaine", dose_mg="10", baricity="isobaric")
    assert "10 mg" in sp_str["medication"]["text"]
    cmd(awake, "neuraxial_clear")

    cmd(awake, "neuraxial_epidural_catheter", placed=True)
    eb = cmd(awake, "neuraxial_epidural_bolus", drug="bupivacaine", volume_ml=12, concentration_pct=0.5, with_epinephrine=True)
    assert "1:200k epi" in eb["medication"]["text"]
    ropi = cmd(awake, "neuraxial_epidural_bolus", drug="ropivacaine", volume_ml=10.0, concentration_pct=0.5)
    assert "ropivacaine" in ropi["medication"]["text"]
    er = cmd(awake, "neuraxial_epidural_rate", ml_hr=8, drug="bupivacaine", concentration_pct=0.125)
    assert "8 mL/hr" in er["medication"]["text"]
    assert parse(awake.advance(0.0))["controls"]["neuraxial"]["epidural_rate"] == pytest.approx(8.0)
    cmd(awake, "neuraxial_epidural_rate", ml_hr=8.0, drug="ropivacaine", concentration_pct=0.2)
    cmd(awake, "neuraxial_epidural_rate", ml_hr=0.0)
    assert awake.engine.neuraxial.epidural_infusion_drug == "ropivacaine"
    assert awake.engine.neuraxial.epidural_infusion_conc_pct == pytest.approx(0.2)
    cmd(awake, "high_spinal", active=True)
    assert parse(awake.advance(0.0))["controls"]["neuraxial"]["mode"] == "high_spinal"


def test_disconnected_airway_and_poor_seal_blank_gas_without_false_vent_warning():
    """Disconnected airways and poor mask seals blank gas numerics without false ventilation_stopped warnings."""
    disc = WebSession({**PATIENT, "mode": "awake"})
    v_disc = parse(disc.advance(0.0))["vitals"]
    assert v_disc["fio2"] is None and v_disc["fi_n2o"] is None and v_disc["fi_sevo"] is None

    base_ss = WebSession({**PATIENT, "mode": "steady_state"})
    ap_disc = copy.deepcopy(base_ss)
    cmd(ap_disc, "airway", mode="None")
    assert (cmd(ap_disc, "vent_power", on=False) or {}).get("feedback") is None

    m3 = base_ss
    cmd(m3, "airway", mode="Mask")
    cmd(m3, "mask_seal", percent=3)
    snap3 = m3.snapshot()["vitals"]
    assert snap3["etco2"] is None
    assert snap3["rr_source"] != "co2"


def test_impedance_rr_and_alarm_consistency_across_obstruction_and_arrest_ppv(advance_time):
    """Displayed impedance RR matches RR alarm evaluation during airway obstruction and preserves
    mechanical chest-wall RR during paralyzed tracheal PPV when capnography washes out."""
    obs = WebSession({**PATIENT, "mode": "awake"})
    cmd(obs, "run", running=True)
    cmd(obs, "airway", mode="Mask")
    cmd(obs, "mask_seal", percent=100)
    advance_time(obs.engine, 10, dt=0.5, monitors=True)
    assert obs.snapshot()["vitals"]["rr_source"] == "co2"
    cmd(obs, "obstruction", percent=100)
    advance_time(obs.engine, 20, dt=0.5, monitors=True)
    snap_obs = obs.snapshot()
    assert obs.engine.resp.state.rr == 0.0
    assert snap_obs["vitals"]["rr_source"] == "impedance"
    assert snap_obs["vitals"]["rr"] > 8.0
    assert "RR" not in snap_obs["alarms"]

    arr = WebSession({**PATIENT, "mode": "steady_state"})
    cmd(arr, "run", running=True)
    arr.engine.set_rhythm("VFIB")
    advance_time(arr.engine, 100, dt=5.0, monitors=False)
    advance_time(arr.engine, 15, dt=0.5, monitors=True)
    snap_arr = arr.snapshot()
    assert snap_arr["vitals"]["rr_source"] == "impedance"
    assert snap_arr["vitals"]["rr"] >= 10.0
    assert "RR" not in snap_arr["alarms"]


@pytest.mark.invariant
def test_accelerated_playback_preserves_exact_csv_sample_intervals(tmp_path):
    """Switching to 50x playback keeps CSV recording timestamps spaced at the exact 1.0 s interval,
    and non-aligned sample intervals never overshoot by a full accelerated step."""
    from itertools import pairwise

    s = WebSession({**PATIENT, "mode": "awake"}, recordings_dir=str(tmp_path))
    cmd(s, "run", running=True)
    cmd(s, "record", active=True)
    s.advance(0.05)
    cmd(s, "speed", value=50)
    for _ in range(4):
        s.advance(0.05)
    csv_text = cmd(s, "record", active=False)["csv"]
    times = [float(line.split(",")[0]) for line in csv_text.strip().splitlines()[1:]]
    assert len(times) >= 6
    for t0, t1 in pairwise(times):
        assert t1 - t0 == pytest.approx(1.0, abs=1e-6)

    # Non-aligned 0.52 s interval at 30x logs first sample at base_step (0.05 s) and never overshoots > base_step.
    s2 = WebSession({**PATIENT, "mode": "awake"}, recordings_dir=str(tmp_path))
    cmd(s2, "run", running=True)
    cmd(s2, "speed", value=30)
    s2.engine.start_recording(output_dir=str(tmp_path), sample_interval_sec=0.52)
    for _ in range(4):
        s2.advance(0.05)
    csv2 = cmd(s2, "record", active=False)["csv"]
    times2 = [float(line.split(",")[0]) for line in csv2.strip().splitlines()[1:]]
    assert times2[0] == pytest.approx(0.05, abs=1e-6)
    assert len(times2) >= 6
    for t0, t1 in pairwise(times2):
        assert 0.50 <= t1 - t0 <= 0.60


@pytest.mark.parametrize("maint_type", ["tiva", "balanced"])
def test_maintenance_starts_on_low_flow_air_o2_with_ui_tci_subset(maint_type):
    """Maintenance starts on low-flow air/O2 with baseline rhythm/ST and exposes TCI only for anesthetic drugs."""
    maint = WebSession({**PATIENT, "mode": "steady_state", "maint_type": maint_type, "tci_enabled": True})
    snap = maint.snapshot()
    assert snap["controls"]["fgf"] == {"o2": 1.0, "air": 1.0, "n2o": 0.0}
    assert 40.0 <= snap["vitals"]["fio2"] <= 65.0
    assert snap["vitals"]["rhythm"] == snap["controls"]["ecg_rhythm"]
    assert snap["vitals"]["st_depression_mv"] == pytest.approx(0.0)
    ui_tci_keys = {d["key"] for d in parse(maint.info())["drugs"] if d["tci_unit"] is not None}
    assert ui_tci_keys == {"propofol", "remimazolam", "remi", "fentanyl", "dexmedetomidine"}


def test_extubation_to_mask_stops_ventilator_while_disconnect_keeps_it_running():
    """Extubating ETT to Mask stops mechanical ventilation while preserving the apneic warning;
    disconnecting to None keeps the ventilator on so disconnect alarms trigger."""
    base_ss = WebSession({**PATIENT, "mode": "steady_state"})
    ext = copy.deepcopy(base_ss)
    assert ext.engine.vent.is_on is True
    res_mask = cmd(ext, "airway", mode="Mask")
    assert ext.engine.vent.is_on is False
    assert res_mask["feedback"]["code"] == "unsafe_airway_removal"
    disc = base_ss
    cmd(disc, "airway", mode="None")
    assert disc.engine.vent.is_on is True


def test_patient_scaled_ventilator_and_medication_ui_defaults():
    """Awake standby VT scales to PBW, bolus defaults respect patient caps, and UI drug labels match registry specs."""
    petite = WebSession({**PATIENT, "sex": "female", "height": 155, "weight": 52, "mode": "awake"})
    assert 300 <= petite.snapshot()["controls"]["vent"]["tv"] <= 375

    obese = WebSession({**PATIENT, "sex": "male", "height": 175, "weight": 128, "mode": "awake"})
    drugs = {d["key"]: d for d in parse(obese.info())["drugs"]}
    assert drugs["neostigmine"]["default_bolus"] == pytest.approx(5.0)
    assert drugs["naloxone"]["default_bolus"] == pytest.approx(0.04)
    assert drugs["heparin"]["default_bolus"] == pytest.approx(80.0 * 128.0)
    assert drugs["dobu"]["allow_bolus"] is False

    for key in ("vaso", "amiodarone", "epi"):
        assert drugs[key]["name"].startswith(drugs[key]["generic_name"])
        assert drugs[key]["name"][len(drugs[key]["generic_name"]):].strip()


def test_nibp_interval_round_trip():
    """NIBP interval command updates auto-cycling cadence and clears next-cycle countdown in manual mode."""
    nibp_sess = WebSession({**PATIENT, "mode": "steady_state", "arterial_line_enabled": False})
    assert nibp_sess.snapshot()["controls"]["nibp_interval"] == 300
    cmd(nibp_sess, "nibp_interval", seconds=60)
    nibp_sess.engine.state.nibp_is_cycling = False
    snap60 = nibp_sess.snapshot()
    assert snap60["controls"]["nibp_interval"] == 60
    assert nibp_sess.engine.nibp.interval == pytest.approx(60.0)
    assert snap60["vitals"]["nibp_next"] == pytest.approx(60.0)
    cmd(nibp_sess, "nibp_interval", seconds=0)
    snap0 = nibp_sess.snapshot()
    assert snap0["controls"]["nibp_interval"] == 0
    assert nibp_sess.engine.nibp.interval == 0.0
    assert snap0["vitals"]["nibp_next"] is None


# --- Bedside Monitor Readouts, Alarm Limits, ECG Leads, and Timeline -------------


@pytest.mark.parametrize("scenario_id", ["tension_pneumothorax", "venous_air_embolism"])
def test_obstructive_shock_cases_enable_central_line_and_stream_cvp(advance_web_session, scenario_id):
    session = WebSession({**PATIENT, "scenario_id": scenario_id, "central_line_enabled": False})
    assert parse(session.info())["central_line"] is True
    initial_cvp = session.snapshot()["vitals"]["cvp"]
    snap = advance_web_session(session, 5)
    assert snap["vitals"]["cvp"] > initial_cvp
    assert len(snap["waves"]["cvp"]) == len(snap["waves"]["ecg"]) > 0


def test_lines_placed_mid_session_take_over_and_hand_back_the_blood_pressure_source(advance_web_session):
    session = WebSession({**PATIENT, "mode": "steady_state", "arterial_line_enabled": False})
    before = advance_web_session(session, 25)
    assert before["controls"]["lines"] == {"arterial": False, "central": False, "arterial_zero": "heart"}
    assert before["trends"][-1]["map_time"] < before["trends"][-1]["time"]

    cmd(session, "arterial_line", placed=True)
    cmd(session, "central_line", placed=True)
    cmd(session, "central_line", placed=True)
    # The patient changes between cuff cycles, so only the arterial line sees it.
    session.engine.set_rhythm("VFIB")
    last = advance_web_session(session, 20)
    info = parse(session.info())
    texts = [entry["text"] for entry in info["timeline"]]
    assert texts.count("Arterial line placed") == 1 and texts.count("Central line placed") == 1
    assert last["controls"]["lines"] == {"arterial": True, "central": True, "arterial_zero": "heart"}
    assert last["trends"][-1]["map"] == last["vitals"]["art"][2] < 40
    assert last["alarms"]["MAP"] == "low" and "MAPExtreme" in last["alarms"]
    assert info["arterial_line"] is True

    cmd(session, "arterial_line", placed=False)
    after = advance_web_session(session, 3)
    assert after["trends"][-1]["map_time"] < after["trends"][-1]["time"]
    assert "MAPExtreme" not in after["alarms"]


def test_snapshot_carries_bedside_readouts_and_central_venous_waveform(advance_time, advance_web_session):
    session = WebSession({**PATIENT, "mode": "steady_state", "central_line_enabled": True})
    assert session.snapshot()["vitals"]["fi_co2"] == 0
    info = parse(session.info())
    assert info["central_line"] is True and info["ecg_lead"] == "II"
    assert info["clock_start"] > 1.6e9 and info["alarm_thresholds"]["Apnea_max"] == 20
    snap = advance_web_session(session, 12)
    vitals = snap["vitals"]
    assert vitals["pr"] == pytest.approx(vitals["hr"], abs=3)
    assert 0 < vitals["pi"] < 5 and vitals["fi_co2"] == 0
    assert 0 < vitals["cvp"] < 20 and vitals["apnea_s"] < 8
    assert vitals["nibp_next"] is not None and 0 <= vitals["nibp_next"] <= 300
    assert vitals["bis_sr"] == 0 and vitals["bis_sqi"] == 100 and 25 <= vitals["bis_emg"] <= 50
    cvp = snap["waves"]["cvp"]
    assert len(cvp) == len(snap["waves"]["ecg"]) and max(cvp) - min(cvp) > 1
    trend = snap["trends"][-1]
    assert {"spo2", "temp", "mac"} <= trend.keys()

    # Packed binary waves include the 7th CVP channel when central line is enabled.
    session.advance_packed(0.2)
    buffer = session.take_wave_buffer()
    assert buffer is not None and buffer.shape[0] == 7

    # Trends temperature rounds half-up at 38.05 C (38.1 C) to match monitor display and alarms.
    session.engine.state.temp_c = 38.05
    session._sample_trends()
    assert session.snapshot()["trends"][-1]["temp"] == pytest.approx(38.1, abs=1e-9)

    session.engine.set_rhythm("Asystole")
    advance_time(session.engine, 10, dt=0.5)
    vitals = session.snapshot()["vitals"]
    assert vitals["pr"] is None and vitals["pi"] is None


def test_alarm_limit_and_ecg_lead_commands():
    session = WebSession({**PATIENT, "mode": "steady_state"})
    result = cmd(session, "alarm_limits", limits={"HR_min": "45", "Apnea_max": 30})
    assert result["alarm_thresholds"]["HR_min"] == 45.0 and result["alarm_thresholds"]["Apnea_max"] == 30
    assert parse(session.info())["alarm_thresholds"]["HR_min"] == 45.0

    assert cmd(session, "ecg_lead", lead="V5") == {"ecg_lead": "V5"}
    assert session.engine.ecg.lead == "V5" and parse(session.info())["ecg_lead"] == "V5"


def test_nmb_web_monitor_keeps_selected_mode_and_survives_reconnect(advance_time):
    session = WebSession({**PATIENT, "mode": "awake"})
    engine = session.engine
    engine.start()
    advance_time(engine, 2, dt=0.5, monitors=False)
    initial = session.snapshot()["nmb"]
    assert initial["baseline"] == 1.0
    assert initial["reading"]["ratio"] == 100
    cmd(session, "drug_bolus", key="succinylcholine", amount=70)
    advance_time(engine, 88, dt=1.0, monitors=False)
    snap = session.snapshot()
    # Readings taken between polls all reach the browser trend.
    assert snap["nmb_trend"] == engine.nmb.trend_history(after=initial["reading"]["time"])
    assert len(snap["nmb_trend"]) == 4
    assert snap["nmb"]["mode"] == "tof"
    assert snap["nmb"]["reading"]["count"] == 0
    assert snap["nmb"]["reading"]["ratio"] is None
    assert engine.state.tof == 100
    cmd(session, "nmb_mode", mode="single")
    advance_time(engine, 2, dt=0.5, monitors=False)
    snap = session.snapshot()["nmb"]
    assert snap["repeat"] == 10
    assert snap["reading"]["t1"] < 5
    assert len(snap["reading"]["responses"]) == 1
    cmd(session, "run", running=False)
    session.step(1)
    assert session.snapshot()["nmb"] == snap
    session.replay_waves()
    assert session.snapshot()["nmb"] == snap
    assert parse(session.info())["nmb_history"] == engine.nmb.trend_history()


def test_timeline_records_learner_actions_for_trends_without_revealing_case_events():
    session = WebSession({**PATIENT, "mode": "steady_state"})
    cmd(session, "run", running=True)
    cmd(session, "drug_bolus", key="phenyl", amount=100)
    cmd(session, "fluid", kind="crystalloid", volume_ml=250)
    cmd(session, "vent_power", on=False)
    cmd(session, "anaphylaxis", active=True)
    texts = [entry["text"] for entry in session.snapshot()["timeline"]]
    assert texts[0].startswith("Phenylephrine 100")
    assert texts[1:] == ["250 mL lactated Ringer's started", "Ventilator off"]
    assert session.snapshot()["timeline"] == []
    assert [entry["text"] for entry in parse(session.info())["timeline"]] == texts

    # Distinct paused administrations (repeated boluses and fluids) keep separate timeline entries across reload.
    cmd(session, "run", running=False)
    cmd(session, "drug_bolus", key="phenyl", amount=50)
    cmd(session, "drug_bolus", key="phenyl", amount=50)
    cmd(session, "fluid", kind="crystalloid", volume_ml=500)
    cmd(session, "fluid", kind="crystalloid", volume_ml=500)
    paused_texts = [entry["text"] for entry in session.snapshot()["timeline"]]
    assert len(paused_texts) == 4
    assert sum(1 for t in paused_texts if t.startswith("Phenylephrine 50")) == 2
    assert paused_texts.count("500 mL lactated Ringer's started") == 2
    reloaded = [entry["text"] for entry in parse(session.info())["timeline"]]
    assert reloaded[-4:] == paused_texts


# --- Clinical Safety Feedback Protocol and 12-Hour Limit -------------------


def test_web_warning_feedback_passes_through_and_clears():
    """WebSession forwards non-blocking safety warnings with receipts and clears them on dismiss or rescue."""
    base_ss = WebSession({**PATIENT, "mode": "steady_state"})

    # O2 drive-gas loss, SGA removal, and apneic ECMO sweep zero/stop surface warning feedback.
    gas_s = copy.deepcopy(base_ss)
    cmd(gas_s, "vent_drive", mode="o2_only")
    assert cmd(gas_s, "oxygen_supply", connected=False)["feedback"]["code"] == "ventilation_stopped"

    sga_s = copy.deepcopy(base_ss)
    cmd(sga_s, "airway", mode="SGA")
    rm_sga = cmd(sga_s, "airway", mode="Mask")
    assert rm_sga["feedback"]["code"] == "unsafe_airway_removal"
    assert "SGA removed" in rm_sga["feedback"]["message"]

    ec = base_ss
    cmd(ec, "extracorporeal_start", mode="vv_ecmo", blood_flow=4.0, sweep_gas=3.0)
    cmd(ec, "vent_power", on=False)
    assert cmd(ec, "extracorporeal_settings", sweep_gas=0.0)["feedback"]["code"] == "ventilation_stopped"
    cmd(ec, "extracorporeal_settings", sweep_gas=3.0)
    assert cmd(ec, "extracorporeal_stop")["feedback"]["code"] == "ventilation_stopped"

    # MH volatile warning clears on setting 0% and fires on refilling an empty dialed vaporizer.
    mh = WebSession({**PATIENT, "mode": "steady_state", "maint_type": "balanced"})
    cmd(mh, "malignant_hyperthermia", active=True)
    assert cmd(mh, "vaporizer", percent=2.0)["feedback"]["code"] == "volatile_in_mh"
    assert cmd(mh, "vaporizer", percent=0.0) == {"feedback": None}
    mh.engine.vaporizer.state.level = 0.0
    mh.engine.vaporizer.state.setting = 2.0
    assert cmd(mh, "refill_vaporizer", level_ml=150.0)["feedback"]["code"] == "volatile_in_mh"

    # Warning alongside medication receipt clears on dismiss_feedback and on corrective rescue.
    hypo = WebSession({**PATIENT, "mode": "awake", "baseline_glucose": 55.0})
    warn = cmd(hypo, "drug_bolus", key="insulin", amount=2.0)
    assert warn["feedback"]["code"] == "insulin_in_hypoglycemia"
    assert warn["feedback"]["level"] == "warning"
    assert warn["medication"]["key"] == "insulin"
    rescue = cmd(hypo, "fluid", kind="d50w", volume_ml=50)
    assert rescue["feedback"] is None
    assert rescue["medication"]["key"] == "d50w"

    hypo.engine.state.ph = 7.56
    alk_warn = cmd(hypo, "sodium_bicarbonate", meq=50)
    assert alk_warn["feedback"]["code"] == "bicarbonate_in_alkalemia"
    assert alk_warn["medication"]["key"] == "sodium_bicarbonate"
    assert cmd(hypo, "dismiss_feedback") == {"feedback": None}

    # LAST drug-route checks: rate escalation warns, epidural down-titration does not, vaso infusion warns.
    last = WebSession({**PATIENT, "mode": "awake", "tci_enabled": True})
    last.engine.start()
    last.engine.trigger_last_crisis("bupivacaine", 90.0)
    last.engine.step(0.5)
    assert cmd(last, "drug_rate", key="epi", rate=5.0).get("feedback") is None
    assert cmd(last, "drug_rate", key="epi", rate=25.0)["feedback"]["code"] == "high_dose_epi_in_last"

    last.engine.place_epidural(True)
    last.engine.set_epidural_infusion(10.0, drug="bupivacaine", concentration_pct=0.125)
    assert cmd(last, "neuraxial_epidural_rate", ml_hr=5.0).get("feedback") is None
    assert cmd(last, "neuraxial_epidural_rate", ml_hr=12.0)["feedback"]["code"] == "lidocaine_in_last"

    assert cmd(last, "drug_rate", key="vaso", rate=0.02)["feedback"]["code"] == "vasopressin_in_last"


@pytest.mark.invariant
def test_web_blocked_feedback_prevents_mutation_and_allows_rate_reduction(advance_time):
    """Blocked commands return feedback without receipts or state mutation, while downward rate reductions apply."""
    # Neuraxial coagulopathy blocks spinal and catheter placement/removal without mutating state.
    hep = WebSession({**PATIENT, "mode": "steady_state"})
    hep.engine.start()
    hep.engine.give_drug_bolus("heparin", 10000.0)
    advance_time(hep.engine, 20.0, dt=5.0, monitors=False)
    sp = cmd(hep, "neuraxial_spinal", drug="bupivacaine", dose_mg=10.0)
    assert sp["feedback"]["code"] == "neuraxial_coagulopathy" and sp["feedback"]["level"] == "blocked"
    assert "medication" not in sp and hep.engine.neuraxial.active is False

    cat_place = cmd(hep, "neuraxial_epidural_catheter", placed=True)
    assert cat_place["feedback"]["code"] == "neuraxial_coagulopathy" and cat_place["feedback"]["level"] == "blocked"
    assert hep.engine.neuraxial.epidural_catheter is False

    eb = cmd(hep, "neuraxial_epidural_bolus", drug="lidocaine", volume_ml=10.0, concentration_pct=2.0)
    assert eb["feedback"]["code"] == "neuraxial_coagulopathy" and eb["feedback"]["level"] == "blocked"
    assert hep.engine.neuraxial.epidural_catheter is False

    er = cmd(hep, "neuraxial_epidural_rate", ml_hr=8.0, drug="bupivacaine", concentration_pct=0.125)
    assert er["feedback"]["code"] == "neuraxial_coagulopathy" and er["feedback"]["level"] == "blocked"
    assert hep.engine.neuraxial.epidural_infusion_ml_hr == 0.0

    hep.engine.place_epidural(True)
    cat_rm = cmd(hep, "neuraxial_epidural_catheter", placed=False)
    assert cat_rm["feedback"]["code"] == "neuraxial_coagulopathy" and cat_rm["feedback"]["level"] == "blocked"
    assert hep.engine.neuraxial.epidural_catheter is True

    # Cumulative and model ceilings block without receipts or excess drug delivery.
    base_awake = WebSession({**PATIENT, "mode": "awake"})
    s = copy.deepcopy(base_awake)
    cmd(s, "fluid", kind="lipid", volume_ml=700)
    lip_block = cmd(s, "fluid", kind="lipid", volume_ml=200)
    assert lip_block["feedback"]["code"] == "lipid_max_dose" and lip_block["feedback"]["level"] == "blocked"
    assert "fluid" not in lip_block
    s.engine.toxicity.add_lipid(200.0)
    lip_rate_block = cmd(s, "lipid_rate", ml_min=15.0)
    assert lip_rate_block["feedback"]["code"] == "lipid_max_dose" and lip_rate_block["feedback"]["level"] == "blocked"
    assert s.engine.lipid_infusion_ml_min == 0.0

    cmd(s, "drug_bolus", key="txa", amount=2000)
    cmd(s, "drug_bolus", key="txa", amount=1500)
    txa_block = cmd(s, "drug_bolus", key="txa", amount=500)
    assert txa_block["feedback"]["code"] == "txa_max_dose" and txa_block["feedback"]["level"] == "blocked"
    assert "medication" not in txa_block
    txa_rate_block = cmd(s, "drug_rate", key="txa", rate=200)
    assert txa_rate_block["feedback"]["code"] == "txa_max_dose" and txa_rate_block["feedback"]["level"] == "blocked"
    assert s.engine.infusion_rates["txa"] == 0.0

    for _ in range(3):
        assert cmd(s, "drug_bolus", key="propofol", amount=500)["medication"]["key"] == "propofol"
    c1_before = s.engine.pk["propofol"].state.c1
    prop_block = cmd(s, "drug_bolus", key="propofol", amount=500)
    assert prop_block["feedback"]["code"] == "drug_model_ceiling" and prop_block["feedback"]["level"] == "blocked"
    assert "medication" not in prop_block
    assert s.engine.pk["propofol"].state.c1 == pytest.approx(c1_before)

    # Downward rate reductions are allowed even when cumulative ceiling is already reached.
    cmd(s, "dismiss_feedback")
    s.engine.infusion_rates["txa"] = 200.0 / 3600.0
    txa_down = cmd(s, "drug_rate", key="txa", rate=50)
    assert "medication" in txa_down and "feedback" not in txa_down
    assert s.engine.infusion_rates["txa"] == pytest.approx(50.0 / 3600.0)

    # Zero-to-zero lipid_rate(0) and magnesium_rate(0) when already off emit no orphan logs.
    s_idle = base_awake
    n_idle = len(s_idle.engine.actions.records)
    assert cmd(s_idle, "lipid_rate", ml_min=0) is None
    assert cmd(s_idle, "magnesium_rate", g_hr=0) is None
    assert len(s_idle.engine.actions.records) == n_idle


@pytest.mark.invariant
def test_web_preblock_validation_and_subepsilon_rate_stop():
    """Invalid args raise ValueError before safety blocks, blocked TCI/CPB switches do not mutate,
    and sub-epsilon rates (<1e-9) normalize to stop without triggering start-only blocks."""
    tci_sess = WebSession({**PATIENT, "mode": "awake", "tci_enabled": True})
    tci_sess.engine.pk["propofol"].state.c1 = 260.0
    tci_block = cmd(tci_sess, "drug_target", key="propofol", target=8.0)
    assert tci_block["feedback"]["code"] == "drug_model_ceiling"
    assert tci_block["feedback"]["level"] == "blocked"

    sess = WebSession({**PATIENT, "mode": "steady_state"})
    cmd(sess, "drug_bolus", key="heparin", amount=25000)
    cmd(sess, "extracorporeal_start", mode="cpb", blood_flow=4.5, sweep_gas=3.0)
    cmd(sess, "extracorporeal_settings", cross_clamp=True)
    switch_block = cmd(sess, "extracorporeal_start", mode="va_ecmo", blood_flow=4.0, sweep_gas=4.0)
    assert switch_block["feedback"]["code"] == "cpb_stop_while_clamped"
    assert switch_block["feedback"]["level"] == "blocked"
    assert sess.engine.extracorporeal.is_cpb is True

    # Invalid arguments still raise ValueError rather than silently returning a block.
    with pytest.raises(ValueError, match="bolus amount"):
        cmd(sess, "drug_bolus", key="protamine", amount=-10)

    # Sub-epsilon rates normalize to stop without triggering start-only blocks or orphan receipts.
    stop_prot = cmd(sess, "drug_rate", key="protamine", rate=1e-12)
    assert stop_prot.get("feedback") is None
    assert stop_prot.get("medication") is None
    cmd(sess, "drug_rate", key="nore", rate=5.0)
    stop_nore = cmd(sess, "drug_rate", key="nore", rate=1e-12)
    assert stop_nore.get("feedback") is None
    assert "stopped" in stop_nore["medication"]["text"]


@pytest.mark.invariant
def test_web_12h_simulation_limit_ends_sessions_cleanly(tmp_path, advance_time):
    """The 12-hour MAX_SIMULATION_TIME_S cutoff ends open, guided case, and reversible-arrest sessions cleanly."""
    from anasim.core.constants import MAX_SIMULATION_TIME_S

    # Open session hitting 12h limit ends with time_limit, auto-stops recording, and blocks resume.
    sess = WebSession({**PATIENT, "mode": "awake"}, recordings_dir=str(tmp_path))
    sess.apply_command("run", {"running": True})
    sess.apply_command("record", {"active": True})
    sess.engine.state.time = MAX_SIMULATION_TIME_S - 0.04
    snap = json.loads(sess.advance_packed(0.05))
    assert snap["ended"] is True and snap["end_reason"] == "time_limit" and snap["running"] is False
    assert snap["download"] is not None and snap["download"]["binary"] is True
    end_buf = sess.take_download_buffer()
    assert end_buf is not None
    last_row = bytes(end_buf).decode("utf-8").strip().splitlines()[-1]
    assert float(last_row.split(",")[0]) == pytest.approx(MAX_SIMULATION_TIME_S)
    with pytest.raises(ValueError, match="session has ended"):
        sess.apply_command("run", {"running": True})
    sess.close()

    # Active case hitting 12h limit finishes with debrief reason="time_limit"; late case_finish keeps it.
    case_sess = WebSession({"scenario_id": SCENARIO_REGISTRY[0].id, "practice_mode": "guided"})
    case_sess.apply_command("run", {"running": True})
    case_sess.engine.state.time = MAX_SIMULATION_TIME_S - 0.04
    case_sess.step(0.05)
    case_snap = case_sess.snapshot()
    assert case_snap["ended"] is True and case_snap["end_reason"] == "time_limit"
    assert case_snap["scenario"]["debrief"]["reason"] == "time_limit"
    case_sess.apply_command("case_finish", {})
    assert case_sess.snapshot()["end_reason"] == "time_limit"
    case_sess.close()

    # Reversible cardiac arrest hitting 12h limit reports end_reason="time_limit" (not cardiac_arrest).
    rev_sess = WebSession({**PATIENT, "mode": "awake"})
    rev_sess.apply_command("run", {"running": True})
    rev_sess.engine.set_rhythm("VFIB")
    advance_time(rev_sess.engine, 20.0, dt=2.0, monitors=False)
    assert rev_sess.engine.state.cardiac_arrest and not rev_sess.engine.irreversible_arrest
    rev_sess.engine.state.time = MAX_SIMULATION_TIME_S - 0.04
    rev_sess.step(0.05)
    rev_snap = rev_sess.snapshot()
    assert rev_snap["ended"] is True and rev_snap["end_reason"] == "time_limit"
    assert rev_snap["arrest_reason"] is not None
    rev_sess.close()


def test_web_stale_feedback_clearing_mg_reduce_same_mode_cpb_and_ropivacaine_075():
    """Corrective commands clear stale clinical feedback, reducing Mg skips renal re-warning,
    same-mode CPB start skips stop check, and 0.75% ropivacaine epidural bolus succeeds."""
    s = WebSession({**PATIENT, "mode": "awake"})

    # 1. Stale _clinical_feedback is cleared by mask_seal(0) (unassisted) and non-lipid fluid.
    cmd(s, "airway", mode="Mask")
    assert cmd(s, "airway", mode="ETT")["feedback"]["code"] == "awake_intubation"
    assert s.snapshot()["controls"]["clinical_feedback"] is not None
    res_seal = cmd(s, "mask_seal", percent=0)
    assert res_seal == {"feedback": None}
    assert s.snapshot()["controls"]["clinical_feedback"] is None

    assert cmd(s, "airway", mode="ETT")["feedback"]["code"] == "awake_intubation"
    res_fl = cmd(s, "fluid", kind="crystalloid", volume_ml=250)
    assert res_fl["feedback"] is None
    assert s.snapshot()["controls"]["clinical_feedback"] is None

    # 2. Stale _clinical_feedback is cleared by extracorporeal_settings (cross-clamp release) and cardioplegia_dose;
    # same-mode CPB start skips check_extracorporeal_stop even while cross-clamped.
    cpb = WebSession({**PATIENT, "mode": "steady_state", "arterial_line_enabled": True})
    cmd(cpb, "drug_bolus", key="heparin", amount=25000)
    cmd(cpb, "extracorporeal_start", mode="cpb", blood_flow=4.5, sweep_gas=3.0)
    cmd(cpb, "extracorporeal_settings", cross_clamp=True)
    assert cmd(cpb, "extracorporeal_stop")["feedback"]["code"] == "cpb_stop_while_clamped"
    assert cpb.snapshot()["controls"]["clinical_feedback"] is not None

    same_mode = cmd(cpb, "extracorporeal_start", mode="cpb", blood_flow=4.0, sweep_gas=3.0)
    assert same_mode == {"feedback": None}
    assert cpb.engine.extracorporeal.is_cpb is True

    assert cmd(cpb, "extracorporeal_stop")["feedback"]["code"] == "cpb_stop_while_clamped"
    cpg_res = cmd(cpb, "cardioplegia_dose", protocol="del_nido", route="antegrade", phase="induction")
    assert cpg_res["feedback"] is None
    assert cpb.snapshot()["controls"]["clinical_feedback"] is None

    assert cmd(cpb, "extracorporeal_stop")["feedback"]["code"] == "cpb_stop_while_clamped"
    rel_res = cmd(cpb, "extracorporeal_settings", cross_clamp=False)
    assert rel_res == {"feedback": None}
    assert cpb.snapshot()["controls"]["clinical_feedback"] is None

    # 3. _cmd_magnesium_rate does not re-fire renal warning when reducing an active rate.
    ren = WebSession({**PATIENT, "mode": "awake", "renal_function": 0.25})
    mg_up = cmd(ren, "magnesium_rate", g_hr=2.0)
    assert mg_up["feedback"]["code"] == "magnesium_in_renal_impairment"
    mg_down = cmd(ren, "magnesium_rate", g_hr=1.0)
    assert mg_down["feedback"] is None
    assert ren.snapshot()["controls"]["clinical_feedback"] is None

    # 4. 0.75% ropivacaine epidural bolus succeeds via web command.
    ropi = cmd(s, "neuraxial_epidural_bolus", drug="ropivacaine", volume_ml=10, concentration_pct=0.75)
    assert "ropivacaine" in ropi["medication"]["text"]


def test_web_vasodilators_furosemide_adenosine_and_trendelenburg_round_trip(advance_time):
    """WebSession exposes nitroglycerin, nicardipine, furosemide, adenosine, and Trendelenburg
    setup/in-session positioning with infusion limits, safety feedback, and pause rhythm display."""
    s = WebSession({**PATIENT, "mode": "steady_state", "position": "trendelenburg"})
    assert s.engine.patient.position == "trendelenburg"
    assert s.snapshot()["controls"]["position"] == "trendelenburg"
    cmd(s, "position", position="supine")
    assert s.snapshot()["controls"]["position"] == "supine"
    cmd(s, "position", position="trendelenburg")
    assert s.snapshot()["controls"]["position"] == "trendelenburg"

    drugs = {d["key"]: d for d in parse(s.info())["drugs"]}
    assert {"nitroglycerin", "nicardipine", "furosemide", "adenosine"} <= drugs.keys()
    assert drugs["nitroglycerin"]["max_rate"] == 500
    assert drugs["nicardipine"]["max_rate"] == 30
    assert drugs["furosemide"]["max_rate"] == 100
    assert drugs["adenosine"]["rate_unit"] is None

    cmd(s, "run", running=True)
    assert cmd(s, "drug_rate", key="nitroglycerin", rate=50)["medication"]["key"] == "nitroglycerin"
    assert cmd(s, "drug_rate", key="nicardipine", rate=5)["medication"]["key"] == "nicardipine"
    assert cmd(s, "drug_bolus", key="furosemide", amount=40)["medication"]["key"] == "furosemide"

    cmd(s, "central_line", placed=True)
    adeno_res = cmd(s, "drug_bolus", key="adenosine", amount=6)
    assert adeno_res["medication"]["key"] == "adenosine"
    assert adeno_res["feedback"]["code"] == "adenosine_central_line"
    saw_pause = False
    for _ in range(40):
        advance_time(s.engine, 0.25, dt=0.25, monitors=False)
        if s.snapshot()["vitals"]["rhythm"] == "AV block (pause)":
            saw_pause = True
            break
    assert saw_pause


def test_web_remimazolam_clevidipine_positions_zeroing_and_phenotypes(advance_web_session):
    """WebSession exposes remimazolam (manual + TCI + balanced-crystalloid advisory), clevidipine, all 7
    positions, arterial transducer zeroing, and all 4 cardiovascular phenotype booleans."""
    s = WebSession({
        **PATIENT,
        "mode": "steady_state",
        "tci_enabled": True,
        "arterial_line_enabled": True,
        "position": "sitting",
        "arterial_transducer_level": "brain",
        "aortic_stenosis": True,
        "pulmonary_hypertension": True,
        "chronic_acei_arb": True,
        "chronic_beta_blocker": True,
    })
    info = parse(s.info())
    drugs = {d["key"]: d for d in info["drugs"]}
    assert {"remimazolam", "clevidipine"} <= drugs.keys()
    assert drugs["remimazolam"]["tci_unit"] == "mcg/mL"
    assert drugs["clevidipine"]["rate_unit"] == "mg/hr" and drugs["clevidipine"]["allow_bolus"] is False
    assert info["patient"]["aortic_stenosis"] is True
    assert info["patient"]["pulmonary_hypertension"] is True
    assert info["patient"]["chronic_acei_arb"] is True
    assert info["patient"]["chronic_beta_blocker"] is True

    expected_positions = [
        "supine", "left_lateral", "right_lateral", "trendelenburg",
        "reverse_trendelenburg", "prone", "sitting",
    ]
    snap = advance_web_session(s, 5)
    assert snap["controls"]["position"] == "sitting"
    assert snap["controls"]["allowed_positions"] == expected_positions
    assert snap["controls"]["lines"]["arterial_zero"] == "brain"
    assert snap["vitals"]["nibp"] is not None
    assert snap["vitals"]["art"][2] < snap["vitals"]["nibp"][2] - 12.0

    # All 7 positions stay consistently available in canonical order regardless of starting posture.
    for pos in expected_positions:
        cmd(s, "position", position=pos)
        assert s.snapshot()["controls"]["position"] == pos
        assert s.snapshot()["controls"]["allowed_positions"] == expected_positions

    sess_prone = WebSession({**PATIENT, "mode": "awake", "position": "prone"})
    assert sess_prone.snapshot()["controls"]["allowed_positions"] == expected_positions

    cmd(s, "arterial_transducer_level", level="heart")
    assert s.snapshot()["controls"]["lines"]["arterial_zero"] == "heart"

    # Remimazolam TCI + manual infusion + balanced-crystalloid precipitation advisory; clevidipine infusion.
    cmd(s, "run", running=True)
    cmd(s, "drug_target", key="remimazolam", target=1.2)
    assert s.engine.get_drug_state("remimazolam")["is_tci"] is True
    cmd(s, "drug_rate", key="remimazolam", rate=1.0)
    fl_res = cmd(s, "fluid", kind="plasmalyte", volume_ml=250)
    assert fl_res["feedback"]["code"] == "remimazolam_ringers_precipitation"
    assert cmd(s, "drug_rate", key="clevidipine", rate=4.0)["medication"]["key"] == "clevidipine"


def test_recording_actions_sidecar_read_error_preserves_files_for_retry(tmp_path, monkeypatch):
    """A transient OSError reading the actions JSONL preserves both CSV and actions files for retry,
    while a missing actions file exports the CSV with a notice."""
    import os

    s = WebSession({**PATIENT, "mode": "steady_state"}, recordings_dir=str(tmp_path))
    cmd(s, "record", active=True)
    cmd(s, "drug_bolus", key="phenyl", amount=100)
    s.engine.step(0.5)
    rec = s.engine.recorder
    assert rec is not None
    csv_path = rec.file_path

    real_open = open
    fail_once = {"armed": True}

    def flaky_open(file, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if str(file).endswith("_actions.jsonl") and "w" not in str(mode) and fail_once["armed"]:
            fail_once["armed"] = False
            raise PermissionError("temporary lock")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", flaky_open)
    first = cmd(s, "record", active=False)
    assert first is None
    assert s.snapshot()["pending_download"] is True
    act_path = rec.actions_file_path
    assert act_path is not None and os.path.exists(csv_path) and os.path.exists(act_path)

    # Retry recovers both CSV and action log and cleans up both files.
    retried = cmd(s, "record", active=False)
    assert retried is not None and "csv" in retried and "actions_jsonl" in retried
    assert s.snapshot()["pending_download"] is False
    assert not os.path.exists(csv_path) and not os.path.exists(act_path)

    # Missing actions file still delivers CSV with a clear notice.
    s2 = WebSession({**PATIENT, "mode": "steady_state"}, recordings_dir=str(tmp_path))
    cmd(s2, "record", active=True)
    cmd(s2, "drug_bolus", key="phenyl", amount=100)
    s2.engine.step(0.5)
    rec2 = s2.engine.recorder
    assert rec2 is not None
    fail_missing = {"armed": True}

    def missing_open(file, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if str(file).endswith("_actions.jsonl") and "w" not in str(mode) and fail_missing["armed"]:
            fail_missing["armed"] = False
            raise FileNotFoundError(file)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", missing_open)
    delivered = cmd(s2, "record", active=False)
    assert delivered is not None and "csv" in delivered and "actions_jsonl" not in delivered
    assert "was missing" in (s2.snapshot()["notice"] or "")


@pytest.mark.invariant
def test_web_neuraxial_ceiling_bolus_only_rate_target_stop_maintenance_and_stop_events():
    """Neuraxial lidocaine commands bypass the IV bolus c1 ceiling, bolus-only drug_rate rejects
    rate=0, drug_target=0 on a manual infusion reports 'infusion stopped', maintenance_fluid clears
    stale feedback, and stop_events resets crises."""
    from anasim.core.drug_registry import DRUGS_BY_KEY

    # 1. Neuraxial spinal/epidural lidocaine commands are not falsely blocked by IV drug_model_ceiling.
    lido_max = DRUGS_BY_KEY["lidocaine"].max_c1
    assert lido_max is not None
    for action, args in (
        ("neuraxial_spinal", {"drug": "lidocaine", "dose_mg": 75.0, "baricity": "hyperbaric"}),
        ("neuraxial_epidural_bolus", {"drug": "lidocaine", "volume_ml": 15.0, "concentration_pct": 2.0}),
        ("neuraxial_epidural_rate", {"ml_hr": 10.0, "drug": "lidocaine", "concentration_pct": 2.0}),
    ):
        sess = WebSession({**PATIENT, "mode": "awake"})
        sess.engine.pk["lidocaine"].state.c1 = lido_max - 2.0
        # An IV bolus of 100 mg exceeds max_c1 and is blocked, but neuraxial dosing must not be.
        iv_res = cmd(sess, "drug_bolus", key="lidocaine", amount=100.0)
        assert iv_res["feedback"]["level"] == "blocked"
        assert iv_res["feedback"]["code"] == "drug_model_ceiling"
        nx_res = cmd(sess, action, **args)
        assert nx_res.get("medication") is not None
        assert nx_res.get("feedback") is None or nx_res["feedback"]["code"] != "drug_model_ceiling"

    # 2. _cmd_drug_rate rejects bolus-only drugs even at rate=0.
    sess = WebSession({**PATIENT, "mode": "awake", "tci_enabled": True})
    with pytest.raises(ValueError, match="has no infusion"):
        cmd(sess, "drug_rate", key="atropine", rate=0.0)

    # 3. _cmd_drug_target(..., target=0) on a manual infusion emits "infusion stopped", while TCI emits "TCI stopped".
    cmd(sess, "drug_rate", key="propofol", rate=100.0)
    stop_manual = cmd(sess, "drug_target", key="propofol", target=0.0)
    assert "infusion stopped" in stop_manual["medication"]["text"].lower()
    cmd(sess, "drug_target", key="propofol", target=3.0)
    stop_tci = cmd(sess, "drug_target", key="propofol", target=0.0)
    assert "tci stopped" in stop_tci["medication"]["text"].lower()

    # 4. _cmd_maintenance_fluid returns clinical result dict clearing stale feedback.
    sess._clinical_feedback = {"code": "stale_warn", "level": "warning", "message": "stale"}
    maint_res = cmd(sess, "maintenance_fluid", ml_hr=0.0)
    assert maint_res == {"feedback": None}
    assert sess._clinical_feedback is None

    # 5. Open-sim stop_events command clears active crises and produces a valid snapshot.
    open_sess = WebSession({**PATIENT, "mode": "steady_state"})
    open_sess.engine.start()
    cmd(open_sess, "pneumothorax", active=True, severity=0.8)
    open_sess.engine.step(0.5)
    assert open_sess.engine.pneumothorax.active
    cmd(open_sess, "stop_events")
    assert not open_sess.engine.pneumothorax.active
    assert parse(json.dumps(open_sess.snapshot()))["controls"] is not None
