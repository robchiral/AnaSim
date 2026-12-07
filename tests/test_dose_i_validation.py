"""Unit tests for DOSE-I external validation parsers, scoring helpers, and patient mapping."""

from __future__ import annotations

import math

import numpy as np
import pytest

from validation.dose_i.dose_i_data import (
    _parse_bool,
    _parse_float,
    _parse_int,
    demographics_in_domain,
    mean_ci,
    median_iqr,
    patient_from_dose_i,
)
from validation.dose_i.dose_i_sedation import (
    _binary_auroc,
    _extract_endoscopy_intervals,
    _in_intervals,
)


def test_dose_i_scalar_parsers_and_domain_bounds():
    assert _parse_bool("True") is True
    assert _parse_bool(" true ") is True
    assert _parse_bool("False") is False
    assert _parse_bool(None) is False

    assert _parse_float("42.5") == pytest.approx(42.5)
    assert _parse_float("  ") is None
    assert _parse_float("nan") is None
    assert _parse_float("inf") is None
    assert _parse_float("abc") is None

    assert _parse_int("3.6") == 4
    assert _parse_int(None) is None

    assert demographics_in_domain(55.0, 75.0, 175.0)
    assert not demographics_in_domain(17.0, 70.0, 170.0)
    assert not demographics_in_domain(86.0, 70.0, 170.0)
    assert not demographics_in_domain(50.0, 45.0, 170.0)
    assert not demographics_in_domain(50.0, 50.0, 190.0)  # BMI < 18


def test_dose_i_patient_constructor_and_summary_stats():
    pat = patient_from_dose_i(
        {"age": 64.0, "weight_kg": 78.0, "height_cm": 172.0, "sex": "Female"},
        baseline_map=96.0,
        baseline_hr=74.0,
        baseline_rr=15.0,
        position="left_lateral",
    )
    assert pat.age == pytest.approx(64.0)
    assert pat.sex == "female"
    assert pat.baseline_map == pytest.approx(96.0)
    assert pat.baseline_hr == pytest.approx(74.0)
    assert pat.baseline_rr == pytest.approx(15.0)
    assert pat.position == "left_lateral"

    m, lo, hi = mean_ci([1.0, 2.0, 3.0, float("nan")], n_boot=200, seed=1)
    assert m == pytest.approx(2.0)
    assert lo <= m <= hi
    assert math.isnan(mean_ci([])[0])

    med, q25, q75 = median_iqr([10.0, 20.0, 30.0, 40.0])
    assert med == pytest.approx(25.0)
    assert q25 == pytest.approx(17.5)
    assert q75 == pytest.approx(32.5)


def test_dose_i_endoscopy_intervals_and_binary_auroc():
    # Out-of-order events, repeated start, and an unclosed trailing interval clipped to t_end.
    events = [(300.0, 0.0), (120.0, 1.0), (150.0, 1.0), (500.0, 1.0)]
    intervals = _extract_endoscopy_intervals(events, t_end=700.0)
    assert intervals == [(120.0, 300.0), (500.0, 700.0)]

    times = np.array([60.0, 120.0, 200.0, 400.0, 550.0, 701.0])
    assert _in_intervals(times, intervals).tolist() == [False, True, True, False, True, False]

    # Exact rank-based AUROC including ties and single-class guard.
    assert _binary_auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert _binary_auroc(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)
    assert _binary_auroc(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)
    assert math.isnan(_binary_auroc(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.8])))
