"""Consolidated primary-literature clinical trial benchmarks.

Each benchmark replays a published clinical, animal, or in vitro study protocol (primary references
cataloged in docs/REFERENCES.md) and checks quantitative direction and magnitude
bounds so parameter changes cannot silently break clinical trial calibration.
"""

from __future__ import annotations

import copy

import pytest

from anasim.core.runtime import step_simulation
from anasim.core.state import SimulationConfig

pytestmark = pytest.mark.clinical


def test_fowler_1986_and_steen_1978_hfref_beta1_downregulation(engine_factory, advance_time):
    """Fowler 1986: severe heart failure blunts dobutamine inotropy (modeled in HFrEF).
    Steen 1978 (n=34 post-CPB patients with preop LV dysfunction): epi 0.04 mcg/kg/min raises CO and widens PP."""
    def _dob_ci_gain(heart_failure: str) -> float:
        eng = engine_factory(
            config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
            start=True,
            heart_failure=heart_failure,
        )
        advance_time(eng, 30.0, dt=1.0, monitors=False)
        ci0 = eng.state.co / eng.patient.bsa
        eng.set_drug_rate("dobu", 8.2)
        advance_time(eng, 300.0, dt=1.0, monitors=False)
        return eng.state.co / eng.patient.bsa - ci0

    normal_gain = _dob_ci_gain("none")
    hfref_gain = _dob_ci_gain("hfref")
    assert normal_gain > 0.5
    assert 0.25 * normal_gain < hfref_gain < 0.85 * normal_gain

    # Steen 1978 dose (0.04 mcg/kg/min epinephrine) applied in HFrEF raises CO and widens PP.
    epi = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1),
        start=True,
        heart_failure="hfref",
    )
    pp0 = epi.state.sbp - epi.state.dbp
    co0 = epi.state.co
    epi.set_drug_rate("epi", 0.04 * epi.patient.weight)
    advance_time(epi, 300.0, dt=1.0, monitors=False)
    assert epi.state.co > co0 * 1.05
    assert (epi.state.sbp - epi.state.dbp) > pp0 * 1.15


def test_tanaka_2005_sevoflurane_blunts_glucose_stimulated_insulin(engine_factory):
    """Tanaka 2005 (n=15 sevoflurane + n=15 isoflurane across 0.5-1.5 MAC with 66% N2O vs n=5 awake controls,
    20 g D50W IVGTT): volatile anesthesia suppresses acute insulin secretion by ~77% and slows glucose clearance."""
    awake = engine_factory(config=SimulationConfig(mode="awake", dt=2.0, maintenance_fluid_ml_hr=0.0))
    sevo = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=2.0, maintenance_fluid_ml_hr=0.0),
    )
    awake.give_d50w(40.0)  # 20 g IVGTT
    sevo.give_d50w(40.0)
    peak_awake_delta = 0.0
    peak_sevo_delta = 0.0
    for _ in range(30 * 30):
        step_simulation(awake, 2.0, update_monitors=False)
        step_simulation(sevo, 2.0, update_monitors=False)
        awake.state.time += 2.0
        sevo.state.time += 2.0
        peak_awake_delta = max(peak_awake_delta, awake.state.insulin_mu_l - 10.0)
        peak_sevo_delta = max(peak_sevo_delta, sevo.state.insulin_mu_l - 10.0)
    suppression = 1.0 - peak_sevo_delta / max(1e-6, peak_awake_delta)
    assert 0.55 <= suppression <= 0.88
    assert sevo.state.glucose > awake.state.glucose + 10.0


def test_feneck_1992_milrinone_pvr_reduction_and_rv_septal_shift(engine_factory, advance_time):
    """Feneck 1992 (n=99, mean +/- SEM): milrinone (50 mcg/kg + 0.5 mcg/kg/min) lowers
    elevated PVR by 15-40% (14.8% at 15 min, up to 35-40% at 12 h); acute severe PVR elevation
    with high RAP induces RV overdistension and septal-shift LV filling depression."""
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=2), start=True)
    eng.start_pulmonary_embolism(obstruction=0.55)
    advance_time(eng, 120.0, dt=1.0, monitors=False)
    pvr_pre = eng.hemo._calc_pvr_factor(eng.state.pao2, eng.resp_mech.peep)
    eng.give_drug_bolus("milri", 50.0 * eng.patient.weight)
    eng.set_drug_rate("milri", 0.5)
    advance_time(eng, 900.0, dt=1.0, monitors=False)
    pvr_post = eng.hemo._calc_pvr_factor(eng.state.pao2, eng.resp_mech.peep)
    drop_frac = 1.0 - pvr_post / pvr_pre
    assert 0.12 <= drop_frac <= 0.45

    # Volume loading under severe acute PE raises RAP into RV overdistension and lowers SV.
    eng_rv = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=2), start=True)
    eng_rv.start_pulmonary_embolism(obstruction=0.72)
    advance_time(eng_rv, 120.0, dt=1.0, monitors=False)
    sv_before = eng_rv.state.sv
    eng_rv.hemo.add_volume(2000.0)
    advance_time(eng_rv, 30.0, dt=1.0, monitors=False)
    assert eng_rv.hemo.state.rap > 12.0
    assert eng_rv.state.sv < sv_before


def test_thwaites_1997_and_kirkbride_2001_propofol_vs_sevoflurane_induction(engine_factory):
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
            for sec in range(duration_s):
                if sec < 60:
                    eng.give_drug_bolus("propofol", bolus / 60.0)
                elif sec == 60:
                    eng.set_vaporizer(2.0 if age < 70 else 1.5)
                step_simulation(eng, 1.0, update_monitors=False)
                eng.state.time += 1.0
        else:
            eng.set_vaporizer(8.0)
            for sec in range(duration_s):
                if sec == 120:
                    eng.set_vaporizer(2.0 if age < 70 else 1.5)
                step_simulation(eng, 1.0, update_monitors=False)
                eng.state.time += 1.0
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


def test_reich_2005_and_schonberger_2022_elderly_propofol_vs_etomidate(engine_factory):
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
        for sec in range(1, 601):
            step_simulation(eng, 1.0, update_monitors=False)
            eng.state.time += 1.0
            if sec <= 300:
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


def test_kanaya_2002_propofol_enhances_ephedrine_over_sevoflurane(engine_factory):
    """Kanaya 2002 (n=30, 0.1 mg/kg IV ephedrine): propofol anesthesia enhances the
    pressor response compared with awake and 2% sevoflurane states."""
    rises = {}
    for arm in ("awake", "sevo", "propofol"):
        mode = "awake" if arm == "awake" else "steady_state"
        maint = "balanced" if arm == "sevo" else "tiva"
        eng = engine_factory(
            config=SimulationConfig(mode=mode, maint_type=maint, dt=1.0, rng_seed=1),
            start=True, age=42.0, weight=58.0, height=162.0, sex="female",
            baseline_map=85.0, baseline_hr=68.0,
        )
        if arm != "awake":
            eng.infusion_rates["remi"] = 0.0
            r = eng.pk["remi"]
            r.state.c1 = r.state.c2 = r.state.c3 = r.state.ce = 0.0
            if arm == "sevo":
                eng.set_vaporizer(2.3)
            else:
                eng.infusion_rates["propofol"] = 0.100 * 58.0 / 60.0
            for _ in range(180):
                step_simulation(eng, 2.0, update_monitors=False)
                eng.state.time += 2.0
        m0 = eng.state.map
        eng.give_drug_bolus("ephedrine", 0.1 * 58.0)
        peak = m0
        for _ in range(300):
            step_simulation(eng, 1.0, update_monitors=False)
            eng.state.time += 1.0
            peak = max(peak, eng.state.map)
        rises[arm] = peak - m0

    assert rises["propofol"] > rises["sevo"] + 3.0
    assert rises["propofol"] > rises["awake"] + 3.0


def test_jardin_1985b_and_ghignone_1984_massive_pe_inotropes_and_pressors(engine_factory, advance_time):
    """Jardin 1985b (n=9 human massive PE): dobutamine increases CO/SV and lowers PVR and RAP;
    Ghignone 1984 (canine acute PVR): norepinephrine supports MAP and CO."""
    pe_ctrl = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1), start=True)
    pe_ctrl.start_pulmonary_embolism(0.70)
    advance_time(pe_ctrl, 120.0, dt=1.0, monitors=False)
    pe_dobu = copy.deepcopy(pe_ctrl)
    pe_ne = copy.deepcopy(pe_ctrl)
    pe_dobu.set_drug_rate("dobu", 8.0)
    pe_ne.set_drug_rate("nore", 8.0)
    for model in (pe_ctrl, pe_dobu, pe_ne):
        advance_time(model, 240.0, dt=1.0, monitors=False)
    assert pe_dobu.state.co > pe_ctrl.state.co * 1.15
    assert pe_dobu.state.sv > pe_ctrl.state.sv * 1.10
    assert pe_dobu.hemo._last_pvr < pe_ctrl.hemo._last_pvr * 0.90
    assert pe_dobu.hemo._last_rap_tm < pe_ctrl.hemo._last_rap_tm
    assert pe_ne.state.map > pe_ctrl.state.map + 10.0
    assert pe_ne.state.co > pe_ctrl.state.co * 1.10
