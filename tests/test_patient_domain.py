from typing import Any

import pytest

from anasim.core.engine import SimulationEngine
from anasim.core.state import SimulationConfig, SimulationState
from anasim.patient.domain import (
    AGE_RANGE_YEARS,
    CREATININE_CLEARANCE_RANGE_ML_MIN,
    HEIGHT_RANGE_CM,
    HEMATOCRIT_RANGE,
    HEMOGLOBIN_RANGE_G_DL,
    HEPATIC_FUNCTION_RANGE,
    RENAL_FUNCTION_RANGE,
    WEIGHT_RANGE_KG,
)
from anasim.patient.patient import Patient

BOUNDARY_PATIENTS: tuple[dict[str, Any], ...] = (
    {
        "age": AGE_RANGE_YEARS[0],
        "weight": WEIGHT_RANGE_KG[0],
        "height": HEIGHT_RANGE_CM[0],
        "sex": "female",
        "baseline_hb": HEMOGLOBIN_RANGE_G_DL[0],
        "baseline_hct": HEMATOCRIT_RANGE[0],
        "renal_function": RENAL_FUNCTION_RANGE[0],
        "creatinine_clearance_ml_min": CREATININE_CLEARANCE_RANGE_ML_MIN[0],
        "hepatic_function": HEPATIC_FUNCTION_RANGE[0],
    },
    {
        "age": AGE_RANGE_YEARS[1],
        "weight": WEIGHT_RANGE_KG[1],
        "height": HEIGHT_RANGE_CM[1],
        "sex": "male",
        "baseline_hb": HEMOGLOBIN_RANGE_G_DL[1],
        "baseline_hct": HEMATOCRIT_RANGE[1],
        "renal_function": RENAL_FUNCTION_RANGE[1],
        "creatinine_clearance_ml_min": CREATININE_CLEARANCE_RANGE_ML_MIN[1],
        "hepatic_function": HEPATIC_FUNCTION_RANGE[1],
    },
    {"age": 40, "weight": 72.0, "height": HEIGHT_RANGE_CM[1], "sex": "male"},
    {"age": 40, "weight": 72.0, "height": HEIGHT_RANGE_CM[0], "sex": "female"},
    # BMI 60 as entered; floating-point division gives 60.00000000000001.
    {"age": 40, "weight": 173.4, "height": 170.0, "sex": "male"},
)


def _run(
    patient: Patient,
    config: SimulationConfig,
    boluses: tuple[tuple[str, float], ...],
    duration_s: float,
) -> tuple[SimulationEngine, SimulationState]:
    engine = SimulationEngine(patient, config)
    engine.start()
    baseline = engine.get_latest_state()
    for drug, dose in boluses:
        engine.give_drug_bolus(drug, dose)
    for _ in range(int(duration_s / config.dt)):
        engine.step(config.dt)
    return engine, baseline


def _assert_plausible_integrated_state(engine: SimulationEngine) -> None:
    assert 20.0 <= engine.state.hr <= 220.0
    assert 10.0 <= engine.state.map <= 220.0
    assert 0.0 < engine.state.co <= 20.0
    assert 0.0 <= engine.state.bis <= 100.0
    assert 0.0 <= engine.state.loc <= 1.0
    assert 0.0 <= engine.state.spo2 <= 100.0
    assert 0.0 < engine.state.hb_g_dl <= 25.0
    assert 0.0 < engine.state.hct <= 0.70
    assert engine.state.propofol_cp >= 0.0
    assert engine.state.propofol_ce >= 0.0


def test_supported_patient_boundaries_run_through_integrated_model():
    for patient_kwargs in BOUNDARY_PATIENTS:
        patient = Patient(**patient_kwargs)
        config = SimulationConfig(mode="awake", dt=0.5, rng_seed=1)
        # The Eleveld BIS processing delay reaches 96 s at age 85.
        engine, baseline = _run(
            patient,
            config,
            (("Propofol", 1.5 * patient.weight),),
            duration_s=120.0,
        )

        _assert_plausible_integrated_state(engine)
        assert engine.state.propofol_ce > 0.0
        assert engine.state.bis < baseline.bis


def test_opioid_regimen_changes_propofol_exposure(engine_factory):
    no_opioids = engine_factory(config=SimulationConfig(mode="awake", concomitant_opioids=False, rng_seed=1))
    with_opioids = engine_factory(config=SimulationConfig(mode="awake", concomitant_opioids=True, rng_seed=1))
    assert with_opioids.pk["propofol"].v3 < no_opioids.pk["propofol"].v3
    assert with_opioids.pk["propofol"].cl1 < no_opioids.pk["propofol"].cl1


def test_invalid_patient_values_are_rejected():
    invalid_values: tuple[tuple[dict[str, Any], str], ...] = (
        ({"age": float("nan")}, "age"),
        ({"age": 17.0}, "age"),
        ({"age": 85.1}, "age"),
        ({"weight": 49.9}, "weight"),
        ({"height": "unknown"}, "height"),
        ({"height": 200.1}, "height"),
        ({"sex": "other"}, "sex"),
        ({"baseline_hb": 5.9}, "baseline_hb"),
        ({"baseline_hct": 0.61}, "baseline_hct"),
        ({"baseline_hb": 8.0, "baseline_hct": 0.42}, "grossly inconsistent"),
        ({"renal_function": 0.04}, "renal_function"),
        ({"creatinine_clearance_ml_min": float("nan")}, "creatinine_clearance_ml_min"),
        ({"creatinine_clearance_ml_min": True}, "creatinine_clearance_ml_min"),
        ({"creatinine_clearance_ml_min": 4.2}, "creatinine_clearance_ml_min"),
        ({"creatinine_clearance_ml_min": 221.1}, "creatinine_clearance_ml_min"),
        ({"hepatic_function": 1.01}, "hepatic_function"),
        ({"weight": 50.0, "height": 200.0}, "bmi"),
        ({"weight": 200.0, "height": 150.0}, "bmi"),
        ({"coronary_flow_reserve": float("nan")}, "coronary_flow_reserve"),
        ({"coronary_flow_reserve": 0.9}, "coronary_flow_reserve"),
        ({"heart_failure": "unknown"}, "heart_failure"),
        ({"heart_failure": []}, "heart_failure"),
        ({"copd_severity": 1.1}, "copd_severity"),
        ({"surgical_site": "thoracic"}, "surgical_site"),
        ({"gestational_age_weeks": 36.0}, "gestational_age_weeks"),
        ({"sex": "female", "gestational_age_weeks": 2.0}, "gestational_age_weeks"),
        ({"sex": "female", "gestational_age_weeks": 41.0}, "gestational_age_weeks"),
        ({"position": "upright"}, "position"),
    )
    for patient_kwargs, field_name in invalid_values:
        with pytest.raises(ValueError, match=field_name):
            Patient(**patient_kwargs)


def test_invalid_simulation_config_is_rejected(engine_factory):
    invalid_values: tuple[tuple[dict[str, Any], str], ...] = (
        ({"dt": float("nan")}, "dt"),
        ({"dt": 2.5}, "dt"),
        ({"concomitant_opioids": "false"}, "concomitant_opioids"),
        ({"sevoflurane_enabled": "false"}, "sevoflurane_enabled"),
        ({"arterial_line_enabled": "no"}, "arterial_line_enabled"),
        ({"maint_type": "balanced", "sevoflurane_enabled": False}, "sevoflurane_enabled"),
        ({"maintenance_fluid_ml_hr": -10.0}, "maintenance_fluid_ml_hr"),
    )
    for config_kwargs, field_name in invalid_values:
        with pytest.raises(ValueError, match=field_name):
            SimulationConfig(**config_kwargs)

    engine = engine_factory(start=True)
    with pytest.raises(ValueError):
        engine.set_continuous_fluid_rate(-5.0)
