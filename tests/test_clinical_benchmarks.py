"""Consolidated primary-literature clinical trial benchmarks.

Each benchmark replays a published clinical study protocol (primary references
cataloged in docs/REFERENCES.md) and checks quantitative direction and magnitude
bounds so parameter changes cannot silently break clinical trial calibration.
"""

from __future__ import annotations

import pytest

from anasim.core.state import SimulationConfig

pytestmark = pytest.mark.clinical


def test_thwaites_1997_and_kirkbride_2001_propofol_vs_sevoflurane_induction(engine_factory, advance_time):
    """Thwaites 1997 (n=102, age ~59, 66.7% N2O): 8% sevoflurane induction dropped MAP less than
    propofol 167 mg over 57 s (-8.5% vs -20.3% at 2 min; -7.7% vs -21.8% at 3 min).
    Kirkbride 2001 (n=45 elderly >75 yr, 50% N2O): 6-min MAP drop was 34 +/- 7% (SD) with propofol
    versus 21 +/- 6% with 8% sevoflurane."""
    def _run_induction(*, age: float, weight: float, n2o_l: float, o2_l: float, arm: str, duration_s: int) -> float:
        eng = engine_factory(
            config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
            start=True, age=age, weight=weight, height=170.0, sex="female",
            baseline_map=105.0, baseline_hr=76.0,
        )
        map0 = eng.state.map
        eng.set_airway_mode("ETT")
        eng.set_vent_settings(rr=12, vt=0.5, peep=0.0, ie="1:2", mode="VCV")
        eng.set_vent_power(True)
        eng.set_fgf(o2_l, 0.0, n2o_l)
        if arm == "propofol":
            bolus = 167.0 if age < 70 else 180.0
            for _ in range(60):
                eng.give_drug_bolus("propofol", bolus / 60.0)
                advance_time(eng, 1.0, dt=1.0, monitors=False)
            eng.set_vaporizer(2.0 if age < 70 else 1.5)
            advance_time(eng, float(duration_s - 60), dt=2.0, monitors=False)
        else:
            eng.set_vaporizer(8.0)
            advance_time(eng, 120.0, dt=2.0, monitors=False)
            eng.set_vaporizer(2.0 if age < 70 else 1.5)
            advance_time(eng, float(duration_s - 120), dt=2.0, monitors=False)
        return (map0 - eng.state.map) / map0

    thw_prop = _run_induction(age=59.0, weight=73.0, n2o_l=4.0, o2_l=2.0, arm="propofol", duration_s=180)
    thw_sevo = _run_induction(age=59.0, weight=73.0, n2o_l=4.0, o2_l=2.0, arm="sevo", duration_s=180)
    assert 0.16 <= thw_prop <= 0.36
    assert 0.04 <= thw_sevo <= 0.22
    assert thw_prop - thw_sevo >= 0.08

    kirk_prop = _run_induction(age=77.0, weight=70.0, n2o_l=3.0, o2_l=3.0, arm="propofol", duration_s=360)
    kirk_sevo = _run_induction(age=77.0, weight=70.0, n2o_l=3.0, o2_l=3.0, arm="sevo", duration_s=360)
    assert 0.24 <= kirk_prop <= 0.45
    assert 0.10 <= kirk_sevo <= 0.30
    assert kirk_prop - kirk_sevo >= 0.08


def test_reich_2005_and_schonberger_2022_elderly_propofol_vs_etomidate(engine_factory, advance_time):
    """Reich 2005 (n=4,096): severe post-induction hypotension rises with age >= 50 (OR 2.25)
    and propofol vs etomidate (OR 3.94).
    Schonberger 2022 (N=319,948 >= 65 yr, mean age 73): MAP fell 31.0 +/- 17.9 mmHg (NIBP) and
    37.0 +/- 20.8 mmHg (IBP), deepened per +1 mg/kg propofol, and was attenuated by etomidate."""
    def _run_case(*, age: float, agent: str, dose_mg_kg: float) -> tuple[float, float]:
        eng = engine_factory(
            config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
            start=True, age=age, weight=75.0, height=170.0, sex="male",
            baseline_map=95.0, baseline_hr=72.0,
        )
        eng.set_airway_mode("ETT")
        eng.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
        eng.set_vent_power(True)
        eng.set_fgf(2.0, 2.0, 0.0)
        m0 = eng.state.map
        eng.give_drug_bolus("fentanyl", 1.5 * 75.0)
        eng.give_drug_bolus(agent, dose_mg_kg * 75.0)
        min_0_5 = m0
        min_5_10 = m0
        for step_idx in range(1, 301):
            advance_time(eng, 2.0, dt=2.0, monitors=False)
            if step_idx <= 150:
                min_0_5 = min(min_0_5, eng.state.map)
            else:
                min_5_10 = min(min_5_10, eng.state.map)
        return m0 - min_0_5, m0 - min_5_10

    eld_17_early, eld_17_late = _run_case(age=73.0, agent="propofol", dose_mg_kg=1.7)
    _, eld_25_late = _run_case(age=73.0, agent="propofol", dose_mg_kg=2.5)
    _, yng_17_late = _run_case(age=35.0, agent="propofol", dose_mg_kg=1.7)
    _, eld_eto_late = _run_case(age=73.0, agent="etomidate", dose_mg_kg=0.25)

    assert 20.0 <= eld_17_late <= 45.0
    assert eld_17_late >= eld_17_early
    assert eld_25_late > eld_17_late + 2.0
    assert eld_17_late > yng_17_late + 4.0
    assert eld_eto_late < 15.0 and eld_eto_late < 0.45 * eld_17_late
