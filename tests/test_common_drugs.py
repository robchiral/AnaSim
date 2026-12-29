"""Atropine, ephedrine, succinylcholine, morphine, hydromorphone, and albuterol against published protocols."""

import copy
import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import expm

from anasim.core.state import SimulationConfig
from anasim.patient.patient import Patient
from anasim.patient.pd.anesthesia import (
    opioid_controller_fraction,
    opioid_rate_fraction,
)
from anasim.patient.pd.nmba import succinylcholine_twitch_fraction
from anasim.patient.pk_models import (
    EphedrinePK,
    HydromorphonePK,
    MorphinePK,
    SuccinylcholinePK,
)
from anasim.patient.variability import TYPICAL, OpioidRateVariability
from anasim.physiology.hemodynamics import HemodynamicModel
from anasim.physiology.respiration import RespiratoryModel
from anasim.scenarios.base import require_tof_count_at_most


@pytest.mark.clinical
@pytest.mark.parametrize(
    "model_type,v1,rates,dose,half_life,rr_half_life,c25,gamma",
    [
        (MorphinePK, 20.0, (5.1, 4.3, 1.3, 1.2, 0.306), 14_000.0,
         3.3 / 0.694, 2.2 / 0.736, 7.7 / 0.518, 0.43 / 1.08),
        (HydromorphonePK, 13.6 / 0.908, (6.1, 6.6, 1.6, 1.6, 0.41), 3500.0,
         3.3 * 0.694, 2.2 * 0.736, 7.7 * 0.518, 0.43 * 1.08),
    ],
)
@pytest.mark.parametrize("sampled_rate", [False, True])
def test_opioid_two_hour_infusion_matches_source_odes(
    model_type, v1, rates, dose, half_life, rr_half_life, c25, gamma, sampled_rate,
):
    """Meissner 2025 PK and Olofsen 2026 controller and rate effect sites.

    Independently solve the amount equations for 0.2 mg/kg morphine and
    0.05 mg/kg hydromorphone over two hours, followed by washout.
    """
    patient = Patient(age=28, weight=70, height=170, sex="male")
    if sampled_rate:
        patient.variability = replace(TYPICAL, opioid_rate=OpioidRateVariability(0.6, 0.5, 1.5))
        rr_half_life *= 0.6
        c25 *= 0.5
        gamma *= 1.5
    model = model_type(patient)
    k10, k12, k21, k13, k31 = rates
    matrix = np.array([
        [-k10 - k12 - k13, k21, k31, 0, 0],
        [k12, -k21, 0, 0, 0], [k13, 0, -k31, 0, 0],
        [math.log(2) / half_life / v1, 0, 0, -math.log(2) / half_life, 0],
        [math.log(2) / rr_half_life / v1, 0, 0, 0, -math.log(2) / rr_half_life],
    ])
    transition = expm(matrix / 60.0)
    input_vector = np.array([dose / 2.0, 0, 0, 0, 0])  # mcg/h for two hours
    equilibrium = np.linalg.solve(-matrix, input_vector)
    expected = np.zeros(5)
    for minute in range(360):
        target = equilibrium if minute < 120 else np.zeros(5)
        expected = transition @ (expected - target) + target
        model.step(60.0, dose / 7200.0 if minute < 120 else 0.0)
        if minute in (9, 119, 239, 359):
            assert model.state.c1 == pytest.approx(expected[0] / v1, rel=0.015)
            assert model.state.ce_resp == pytest.approx(expected[3], rel=0.015)
            assert model.state.ce_rr == pytest.approx(expected[4], rel=0.015)
            concentrations = (model.state.ce_rr, 0.0) if model_type is MorphinePK else (0.0, model.state.ce_rr)
            expected_rate = 1.0 / (1.0 + (expected[4] / c25) ** gamma / 3.0)
            assert opioid_rate_fraction(
                *concentrations, variability=patient.variability.opioid_rate,
            ) == pytest.approx(expected_rate, rel=0.005)
    assert model.state.ce_resp > model.state.c1


@pytest.mark.clinical
@pytest.mark.parametrize("drug,pk_cls,dose,peak_hours,rate_fraction,nadir_hours", [
    ("morphine", MorphinePK, 0.2, (2.7, 8.3), 0.740, (2.3, 2.8)),
    ("hydromorphone", HydromorphonePK, 0.05, (1.5, 4.5), 0.696, (2.0, 2.5)),
])
def test_long_opioid_infusions_follow_separate_respiratory_endpoints(
    engine_factory, advance_time, drug, pk_cls, dose, peak_hours, rate_fraction, nadir_hours,
):
    """Meissner 2023: 2-h infusions of morphine 0.2 or hydromorphone 0.05 mg/kg.

    CO2 checks use observed peak sizes and timing. Rate checks follow Olofsen
    2026 typical PK/PD predictions (matching Meissner 2023 Fig. 11A marginal
    means ~68-69% hydromorphone vs ~74-76% morphine and Fig. 5's ordering of
    hydromorphone < morphine, which was transposed in the paper's prose).
    """
    patient = Patient(age=40, weight=70, height=170, sex="male")
    hemo = HemodynamicModel(patient)
    pk = pk_cls(patient)
    resp = RespiratoryModel(patient)
    resp.attach_fluid_balance(hemo.fluids, hemo.config.donor_mchc_g_dl)
    resp.baseline_co_l_min = hemo.base_co_l_min
    baseline_rr, baseline_co2 = resp.state.rr, resp.state.pa_co2
    rate_ug_s = dose * patient.weight * 1000.0 / 7200.0
    peak_co2, peak_hour, min_rr, nadir_hour = 0.0, 0.0, baseline_rr, 0.0
    for minute in range(1, 4 * 60 + 1):
        inf_rate = rate_ug_s if minute <= 120 else 0.0
        for _ in range(6):
            pk.step(10.0, inf_rate)
            pair_resp = (pk.state.ce_resp, 0.0) if pk_cls is MorphinePK else (0.0, pk.state.ce_resp)
            pair_rr = (pk.state.ce_rr, 0.0) if pk_cls is MorphinePK else (0.0, pk.state.ce_rr)
            state = resp.step(
                10.0, 0.0, 0.0,
                cardiac_output=hemo.base_co_l_min,
                opioid_controller_fraction=opioid_controller_fraction(*pair_resp),
                opioid_rate_fraction=opioid_rate_fraction(*pair_rr),
            )
        if minute == 120:
            e = engine_factory(config=SimulationConfig(mode="awake", rng_seed=4), start=True)
            e.set_drug_rate(drug, dose * e.patient.weight / 2.0)
            advance_time(e, 10.0, dt=2.0, monitors=False)
            assert e.pk[drug].state.c1 > 0.0 and e.state.bis > 85.0
            e.pk[drug] = copy.deepcopy(pk)
            advance_time(e, 2.0, dt=2.0, monitors=False)
            assert e.state.bis > 85.0 and e.state.rr < baseline_rr
        if state.pa_co2 - baseline_co2 > peak_co2:
            peak_co2, peak_hour = state.pa_co2 - baseline_co2, minute / 60
        if state.rr < min_rr:
            min_rr, nadir_hour = state.rr, minute / 60.0
    assert 4.0 < peak_co2 < 12.0
    assert min_rr / baseline_rr == pytest.approx(rate_fraction, abs=0.02)
    assert nadir_hours[0] < nadir_hour < nadir_hours[1]
    assert peak_hours[0] < peak_hour < peak_hours[1]


@pytest.mark.clinical
@pytest.mark.parametrize("propofol", [False, True])
def test_atropine_dose_response_awake_and_during_propofol(engine_factory, advance_time, propofol):
    """Horiguchi and Nishikawa 2002: atropine 5 mcg/kg every 2 min, HR and mBP read 2 min after each dose.

    At 10 mcg/kg HR rose 28 ± 13 bpm awake and 9 ± 6 bpm with propofol
    10 mg/kg/h and N2O, while mBP stayed near baseline (91 ± 15 to 94 ± 17 mmHg
    awake; 76 ± 9 to 75 ± 9 mmHg in P-10). At 20 mcg/kg all awake patients but
    only 13% of that group exceeded +20 bpm. HR follows the Hinderling 1985
    peripheral compartment.
    """
    e = engine_factory(config=SimulationConfig(mode="awake", rng_seed=4), start=True)
    weight = e.patient.weight
    if propofol:
        e.set_airway_mode("ETT")
        e.set_vent_power(True)
        e.set_fgf(2.0, 0.0, 4.0)
        e.give_drug_bolus("propofol", 2.5 * weight)
        e.set_drug_rate("propofol", 10.0 * 1000 / 60)
        e.give_drug_bolus("roc", 0.6 * weight)
        advance_time(e, 25 * 60, dt=2.0, monitors=False)
    baseline = e.state.hr
    baseline_map = e.state.map
    rises = []
    map_rises = []
    for _ in range(4):
        e.give_drug_bolus("atropine", 0.005 * weight)
        advance_time(e, 120, dt=1.0, monitors=False)
        rises.append(e.state.hr - baseline)
        map_rises.append(e.state.map - baseline_map)
    if propofol:
        assert 3 < rises[1] < 15
        assert rises[3] < 20
        assert abs(map_rises[1]) < 8.0
        assert abs(map_rises[3]) < 8.0
    else:
        assert 15 < rises[1] < 41
        assert rises[3] > 20
        assert abs(map_rises[1]) < 12.0
        assert abs(map_rises[3]) < 12.0
    assert e.pk["atropine"].state.ce == pytest.approx(e.pk["atropine"].state.c2)
    e.set_rhythm("Asystole")
    advance_time(e, 10, dt=2.0, monitors=False)
    assert e.state.hr == 0.0


@pytest.mark.clinical
def test_atropine_hemodynamics_follow_vascular_baroreflex_and_venous_unloading(
    engine_factory, advance_time,
):
    """Weissler 1957 Tables I-IV and Berry 1959 Table I and Fig. 1 (2 mg IV over 1 min).

    At 1-3 min in recumbent young men, CO rose 65-76% while TPR fell 35% and MAP
    rose 7 mmHg; by 4-14 min (mean 7 min), central venous unloading lowered SV
    25% and tempered the CO rise to 28% (MAP +5 ± 9 mmHg, TPR -16%). During
    60-deg head-up tilt, SV fell 41% immediately and CO rose 9% (P > 0.05) with
    unchanged MAP; recumbent limb venous-occlusion cuffs lowered SV 34% and
    cut the CI rise from 72% to 29%.
    """
    supine = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1), start=True,
        age=22, weight=75.0, height=179.0, sex="male", baseline_hr=69.0, baseline_map=81.0,
    )
    supine.set_airway_mode("Mask")
    supine.set_fgf(8.0, 0.0)
    advance_time(supine, 60, monitors=False)
    depleted = copy.deepcopy(supine)
    sv0, co0, map0, svr0 = supine.state.sv, supine.state.co, supine.state.map, supine.state.svr
    for _ in range(60):
        supine.give_drug_bolus("atropine", 2.0 / 60.0)
        advance_time(supine, 1.0, dt=1.0, monitors=False)
    advance_time(supine, 90, monitors=False)
    sv_early, co_early, map_early, svr_early = (
        supine.state.sv, supine.state.co, supine.state.map, supine.state.svr,
    )
    assert 1.45 * co0 < co_early < 1.80 * co0
    assert 0.62 * svr0 < svr_early < 0.78 * svr0
    assert 2.0 < map_early - map0 < 12.0

    advance_time(supine, 330, monitors=False)
    assert 0.65 * sv0 < supine.state.sv < 0.80 * sv0
    assert supine.state.sv < 0.88 * sv_early
    assert 1.20 * co0 < supine.state.co < 1.42 * co0
    assert 0.75 * svr0 < supine.state.svr < 0.88 * svr0
    assert 1.0 < supine.state.map - map0 < 10.0

    depleted.hemo.add_volume(-850.0)
    advance_time(depleted, 180, dt=2.0, monitors=False)
    sv_dep0, co_dep0, map_dep0 = depleted.state.sv, depleted.state.co, depleted.state.map
    for _ in range(60):
        depleted.give_drug_bolus("atropine", 2.0 / 60.0)
        advance_time(depleted, 1.0, dt=1.0, monitors=False)
    advance_time(depleted, 90, monitors=False)
    assert depleted.state.sv < 0.68 * sv_dep0
    assert depleted.state.co < 1.20 * co_dep0
    assert abs(depleted.state.map - map_dep0) < 6.0


@pytest.mark.clinical
def test_ephedrine_raises_pressure_and_preserves_output(engine_factory, advance_time):
    """Bolus pressors under TIVA (calibrated to Meng 2011): ephedrine 0.1 mg/kg raises MAP
    (bounded to 15-30 mmHg here) and HR (0-10 bpm) while preserving CO; phenylephrine 100 mcg
    raises MAP (15-25 mmHg) with reflex bradycardia.

    The 30-min washout checks have no matched single-bolus data.
    """
    template = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=4), start=True)
    advance_time(template, 30, dt=2.0, monitors=False)

    phenyl = copy.deepcopy(template)
    pe_base_map, pe_base_hr = phenyl.state.map, phenyl.state.hr
    phenyl.give_drug_bolus("phenyl", 100.0)
    pe_peak = (pe_base_map, pe_base_hr)
    for _ in range(200):
        advance_time(phenyl, 1.0, dt=1.0, monitors=False)
        if phenyl.state.map > pe_peak[0]:
            pe_peak = (phenyl.state.map, phenyl.state.hr)
    assert 15.0 <= pe_peak[0] - pe_base_map <= 25.0
    assert -15.0 <= pe_peak[1] - pe_base_hr <= -5.0

    engine = template
    baseline = engine.state.map, engine.state.hr, engine.state.co
    engine.give_drug_bolus("ephedrine", 0.1 * engine.patient.weight)
    peak = baseline
    for _ in range(360):
        advance_time(engine, 0.5, dt=0.5, monitors=False)
        if engine.state.map > peak[0]:
            peak = engine.state.map, engine.state.hr, engine.state.co
    assert 15.0 <= peak[0] - baseline[0] <= 30.0
    assert 0.0 <= peak[1] - baseline[1] <= 10.0
    assert peak[2] > baseline[2]
    eph_pk = engine.pk["ephedrine"]
    for _ in range(168):
        eph_pk.step(10.0, 0.0)
    advance_time(engine, 120.0, dt=2.0, monitors=False)
    assert engine.state.map < peak[0] - 5.0
    assert abs(engine.state.hr - baseline[1]) < 8.0


@pytest.mark.clinical
def test_ephedrine_preserves_pressure_during_induction(engine_factory, advance_time):
    """Sjøen 2026: ephedrine 0.1 mg/kg at propofol-remifentanil induction reduced
    the SBP fall by 15 mmHg (95% CI 9-22), preserved CO, and retained benefit at
    five minutes, whereas phenylephrine 1.0 mcg/kg raised SVR with lower HR.

    Eleveld plasma targets approximate the study's Marsh/Minto protocol;
    effect-site targets would leave the patient unresponsive during sedation.
    """
    base_eng = engine_factory(
        config=SimulationConfig(mode="awake", tci_enabled=True, rng_seed=4),
        start=True, age=35, weight=73, sex="female", height=165,
    )
    base_eng.set_airway_mode("ETT")
    base_eng.set_vent_power(True)
    base_eng.enable_tci("propofol", 1.0, mode="plasma")
    base_eng.enable_tci("remi", 1.0, mode="plasma")
    sedation = []
    for _ in range(300):
        advance_time(base_eng, 0.5, dt=0.5, monitors=False)
        sedation.append((base_eng.state.sbp, base_eng.state.hr, base_eng.state.co))
    # The paper averaged the interval 55-5 s before the induction bolus.
    baseline = np.mean(sedation[190:290], axis=0)
    svr0 = base_eng.state.svr
    assert base_eng.state.loc < 0.5

    traces = {}
    max_svr = {}
    min_hr = {}
    for arm in ("placebo", "ephedrine", "phenyl"):
        e = copy.deepcopy(base_eng) if arm != "phenyl" else base_eng
        e.enable_tci("propofol", 6.0, mode="plasma")
        e.enable_tci("remi", 8.0, mode="plasma")
        samples = []
        reduced = False
        # At 1 mg/mL and 0.5 mL/s, 0.1 mg/kg ephedrine takes 0.2 s/kg to inject.
        remaining_eph = (0.1 * e.patient.weight) if arm == "ephedrine" else 0.0
        if arm == "phenyl":
            e.give_drug_bolus("phenyl", 1.0 * e.patient.weight)
        arm_max_svr = e.state.svr
        arm_min_hr = e.state.hr
        for _ in range(570):
            injection = min(remaining_eph, 0.5 * 0.5)
            if injection > 0.0:
                e.give_drug_bolus("ephedrine", injection)
                remaining_eph -= injection
            advance_time(e, 0.5, dt=0.5, monitors=False)
            if not reduced and e.state.loc > 0.95:
                e.enable_tci("propofol", 2.0, mode="plasma")
                e.enable_tci("remi", 5.0, mode="plasma")
                reduced = True
            arm_max_svr = max(arm_max_svr, e.state.svr)
            arm_min_hr = min(arm_min_hr, e.state.hr)
            samples.append((e.state.sbp, e.state.hr, e.state.co))
        assert reduced
        assert remaining_eph == pytest.approx(0.0)
        max_svr[arm] = arm_max_svr
        min_hr[arm] = arm_min_hr
        # Ten-second sliding means, five-second overlap, through 285 s.
        traces[arm] = np.array([
            np.mean(samples[i:i + 20], axis=0) for i in range(0, len(samples) - 19, 10)
        ])
    control, treated = traces["placebo"], traces["ephedrine"]
    nadir_ctrl = control[:, 0].min() - baseline[0]
    nadir_eph = treated[:, 0].min() - baseline[0]
    assert 5.0 < nadir_eph - nadir_ctrl < 25.0
    # Gradual onset, and benefit that persists through five minutes.
    pressure_benefit = treated[:, 0] - control[:, 0]
    assert pressure_benefit[2] < 3.0  # Mean of the 10-20 s interval.
    assert 10.0 < pressure_benefit[-1] < 30.0
    assert pressure_benefit[-1] > 0.5 * pressure_benefit.max()
    assert treated[-1, 1] > control[-1, 1]
    assert treated[-1, 2] > control[-1, 2]
    assert (max_svr["phenyl"] - svr0) / svr0 > (max_svr["placebo"] - svr0) / svr0 + 0.20
    assert min_hr["phenyl"] < min_hr["ephedrine"]


@pytest.mark.clinical
def test_uemura_2023_ephedrine_5min_response_is_age_invariant_under_volatile_ga(engine_factory, advance_time):
    """Uemura 2023 (n=75 across ages 45-64, 65-74, >=75 yr, desflurane + remifentanil GA,
    replayed here with matched-MAC sevoflurane + remifentanil): 0.1 mg/kg IV ephedrine
    produced age-invariant 5-min rises in MAP (+8.34 mmHg, group SD 9-11), CO (+7.43%,
    SD 8-11%), HR (+3.79 bpm), and SV (+3.49%).
    """
    deltas = {}
    for age in (55, 70, 80):
        eng = engine_factory(
            config=SimulationConfig(
                mode="steady_state", maint_type="balanced", dt=2.0, rng_seed=1, maintenance_fluid_ml_hr=620.0,
            ),
            start=True, age=age, weight=62.0, height=162.0, sex="female",
            baseline_hr=70.0, baseline_map=95.0,
        )
        eng.set_vent_settings(mode="VCV", rr=12.0, vt=0.45, peep=5.0, ie="1:2")
        eng.set_fgf(1.5, 2.5)
        eng.set_vaporizer(1.3)
        eng.pk["fentanyl"].reset()
        eng.set_drug_rate("remi", 0.21)
        advance_time(eng, 300.0, dt=5.0, monitors=False)
        ctrl = copy.deepcopy(eng)
        eng.give_drug_bolus("ephedrine", 0.1 * 62.0)
        advance_time(eng, 300.0, dt=5.0, monitors=False)
        advance_time(ctrl, 300.0, dt=5.0, monitors=False)
        deltas[age] = (
            eng.state.map - ctrl.state.map,
            eng.state.co / ctrl.state.co - 1.0,
            eng.state.hr - ctrl.state.hr,
            eng.state.sv / ctrl.state.sv - 1.0,
        )
    for age, (dmap, dco, dhr, dsv) in deltas.items():
        assert 4.0 <= dmap <= 18.0, f"age {age} dMAP={dmap}"
        assert 0.03 <= dco <= 0.18, f"age {age} dCO={dco}"
        assert 1.5 <= dhr <= 9.0, f"age {age} dHR={dhr}"
        assert 0.005 <= dsv <= 0.10, f"age {age} dSV={dsv}"
    assert abs(deltas[80][0] - deltas[55][0]) < 3.0
    assert abs(deltas[80][1] - deltas[55][1]) < 0.03


@pytest.mark.clinical
def test_ephedrine_repeated_boluses_have_a_smaller_pressor_response(patient):
    """Multiplicative partial tolerance (oral ephedrine tolerance in Persky 2004; cesarean spinal
    IV dose-response in Ngan Kee 2000, tested here in TIVA HemodynamicModel) blunts repeated
    boluses while preserving monotonic single-bolus dose response across 10, 20, and 30 mg."""
    final_pressures = []
    for tolerance in (False, True):
        hemo = HemodynamicModel(patient)
        pk = EphedrinePK(patient)
        if not tolerance:
            hemo.config = replace(hemo.config, ephedrine_tolerance_max=0.0)
        hemo.initialize_steady_state(3.5, 4.0, 0.0)
        for _ in range(60):
            state = hemo.step(1.0, 3.5, 4.0, 0.0, -2.0, 40.0, 95.0, remifentanil_cp=4.0)
        rises = []
        base_bv = hemo.blood_volume_0
        base_co = hemo.base_co_l_min / hemo.failure.output_factor
        for _ in range(4):
            baseline = state.map
            pk.state.c1 += 5000.0 / pk.v1
            peak = baseline
            for _ in range(300):
                pk.update_hemodynamics(hemo.blood_volume / base_bv, state.co / base_co, hemo.renal_perfusion)
                ce = pk.step(1.0, 0.0).ce
                state = hemo.step(1.0, 3.5, 4.0, 0.0, -2.0, 40.0, 95.0, ce_ephedrine=ce, remifentanil_cp=4.0)
                peak = max(peak, state.map)
            rises.append(peak - baseline)
        final_pressures.append(state.map)
        if tolerance:
            assert rises[0] > 10.0
            assert rises[-1] < 0.2 * rises[0]
    assert final_pressures[0] - final_pressures[1] > 4.0

    # Ngan Kee 2000 (extended to TIVA HemodynamicModel): larger single boluses (10, 20, 30 mg) stay strictly monotonic through 15 min.
    dose_peaks, dose_15m = [], []
    for dose_mg in (10.0, 20.0, 30.0):
        hemo = HemodynamicModel(patient)
        pk = EphedrinePK(patient)
        hemo.initialize_steady_state(3.5, 4.0, 0.0)
        for _ in range(60):
            state = hemo.step(1.0, 3.5, 4.0, 0.0, -2.0, 40.0, 95.0, remifentanil_cp=4.0)
        m0 = state.map
        pk.state.c1 += dose_mg * 1000.0 / pk.v1
        peak = m0
        for _ in range(180):
            ce = pk.step(5.0, 0.0).ce
            state = hemo.step(5.0, 3.5, 4.0, 0.0, -2.0, 40.0, 95.0, ce_ephedrine=ce, remifentanil_cp=4.0)
            peak = max(peak, state.map)
        dose_peaks.append(peak - m0)
        dose_15m.append(state.map - m0)
    assert 0.0 < dose_peaks[0] < dose_peaks[1] < dose_peaks[2]
    assert 0.0 < dose_15m[0] < dose_15m[1] < dose_15m[2]


@pytest.mark.clinical
def test_succinylcholine_paralysis_and_sugammadex_independence(engine_factory, advance_time):
    """Kopman 2003 / Dhonneur 1999 / Martyn and Richtsfeld 2006: profound short block without hypnosis.

    Phase I block depresses T1 without TOF fade while transiently raising serum
    potassium ~0.4-0.5 mmol/L, and sugammadex leaves recovery unchanged.
    """
    base_eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=4), start=True)
    base_eng.set_airway_mode("ETT")
    base_eng.set_vent_power(True)
    base_eng.nmb.set_repeat(10.0, 0.0)
    baseline_k = base_eng.state.potassium
    base_eng.give_drug_bolus("succinylcholine", base_eng.patient.weight)
    advance_time(base_eng, 90.0, dt=2.0, monitors=False)
    assert base_eng.state.twitch < 5
    assert base_eng.state.tof == 100.0
    assert require_tof_count_at_most(1)(base_eng)[0]
    assert base_eng.state.loc < 0.01 and base_eng.state.tol < 0.01
    assert base_eng.resp.state.effort_rr == 0.0

    # Sugammadex 16 mg/kg leaves deep succinylcholine recovery unchanged over a 180 s window.
    suga = copy.deepcopy(base_eng)
    suga.give_drug_bolus("sugammadex", 16.0 * suga.patient.weight)
    advance_time(suga, 180.0, dt=2.0, monitors=False)

    peak_k = base_eng.state.potassium
    ratios = []
    twitch_at_180 = None
    for elapsed in range(10, 520, 10):
        advance_time(base_eng, 10.0, dt=2.0, monitors=False)
        if base_eng.nmb.reading and base_eng.nmb.reading.ratio is not None:
            ratios.append(base_eng.nmb.reading.ratio)
        peak_k = max(peak_k, base_eng.state.potassium)
        if elapsed == 180:
            twitch_at_180 = base_eng.state.twitch
    assert twitch_at_180 is not None
    assert suga.state.twitch == pytest.approx(twitch_at_180, abs=0.01)
    assert suga.state.tof == pytest.approx(100.0)
    assert peak_k >= baseline_k + 0.35
    assert ratios and min(ratios) == pytest.approx(100.0) and max(ratios) == pytest.approx(100.0)
    assert base_eng.state.tof == pytest.approx(100.0)
    assert base_eng.resp.state.effort_rr > 0.0
    assert base_eng.state.twitch > 95.0


@pytest.mark.clinical
@pytest.mark.parametrize("dose,nadir,onset,recovery", [
    (0.4, 6.8, 105, (4.4, 5.0, 6.6)),
    (0.6, 0.0, 81, (5.5, 6.1, 7.6)),
    (1.0, 0.0, 71, (6.6, 7.4, 9.3)),
])
def test_succinylcholine_dose_response_matches_kopman_calibration(
    patient, dose, nadir, onset, recovery,
):
    """Kopman 2003 Table 2 means for T1 nadir, onset, and 25/50/90% recovery (calibration targets)."""
    pk = SuccinylcholinePK(patient)
    pk.state.c1 += dose * patient.weight / pk.v1
    trace = []
    for step in range(1, 1441):
        t = step * 0.5
        ce = pk.step(0.5, 0.0).ce
        twitch = 100.0 * succinylcholine_twitch_fraction(ce)
        central_strength = succinylcholine_twitch_fraction(ce, central=True)
        trace.append((t, twitch, central_strength))
    peak_time, minimum, _ = min(trace, key=lambda point: point[1])
    assert minimum == pytest.approx(nadir, abs=8.8 if dose == 0.4 else 2.0)
    # The recorded plateau starts within 0.1 percentage point of the nadir.
    plateau = next(t for t, twitch, _ in trace if twitch <= minimum + 0.1)
    assert plateau == pytest.approx(onset, abs=25)
    for fraction, expected_min in zip((25, 50, 90), recovery, strict=True):
        recovered = next(t for t, twitch, _ in trace if t > peak_time and twitch >= fraction)
        assert recovered / 60.0 == pytest.approx(expected_min, abs=0.6)
    if dose == 1.0:
        central_recovery = next(t for t, _, strength in trace if t > peak_time and strength >= 0.9)
        assert central_recovery / 60.0 == pytest.approx(7.2, abs=1.0)  # Dhonneur 1999


def test_succinylcholine_phase2_fade_and_neostigmine_interaction(engine_factory, advance_time):
    """Repeated succinylcholine produces Phase II TOF fade and central weakness, tracks
    phase2_exposure in has_mass(), and suppresses unopposed neostigmine fade during active block.
    """
    sux_eng = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    for _ in range(8):
        sux_eng.give_drug_bolus("succinylcholine", 100.0)
        advance_time(sux_eng, 45.0, dt=2.0, monitors=False)
    advance_time(sux_eng, 600.0, dt=5.0, monitors=False)
    assert sux_eng.state.tof < 70.0
    assert sux_eng.resp.state.muscle_factor < 0.90

    sux_pk = SuccinylcholinePK(Patient())
    assert not sux_pk.has_mass()
    sux_pk.phase2_exposure = 1.0
    assert sux_pk.has_mass()
    sux_pk.phase2_exposure = 0.0
    assert not sux_pk.has_mass()

    # Unopposed neostigmine fade is suppressed during active succinylcholine block.
    ctrl = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    ctrl.pk["roc"].reset()
    ctrl.tof_pd.ce = 0.0
    sux = copy.deepcopy(ctrl)
    sux.give_drug_bolus("succinylcholine", 100.0)
    advance_time(ctrl, 60.0, dt=5.0, monitors=False)
    advance_time(sux, 60.0, dt=5.0, monitors=False)
    ctrl.give_drug_bolus("neostigmine", 2.5)
    sux.give_drug_bolus("neostigmine", 2.5)
    advance_time(ctrl, 240.0, dt=5.0, monitors=False)
    advance_time(sux, 240.0, dt=5.0, monitors=False)
    assert ctrl.state.tof < 98.0
    assert sux.state.tof > ctrl.state.tof + 1.5


@pytest.mark.clinical
def test_morphine_rapid_bolus_histamine_hypotension_vs_slow_titration(engine_factory, advance_time):
    """Rosow 1982 / Philbin 1981: rapid large-bolus morphine triggers mast-cell histamine SVR drop
    and hypotension, whereas routine 10 mg bolus and slow divided dosing avoid severe surges."""
    def _vented():
        e = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
        e.set_airway_mode("ETT")
        e.set_vent_power(True)
        e.set_fgf(2.0, 2.0, 0.0)
        advance_time(e, 30.0, dt=1.0, monitors=False)
        return e

    routine = _vented()
    rapid, slow = copy.deepcopy(routine), copy.deepcopy(routine)
    m0 = routine.state.map
    routine.give_drug_bolus("morphine", 10.0)
    advance_time(routine, 180.0, dt=2.0, monitors=False)

    rapid.give_drug_bolus("morphine", 70.0)
    advance_time(rapid, 180.0, dt=2.0, monitors=False)

    for _ in range(20):
        slow.give_drug_bolus("morphine", 3.5)
        advance_time(slow, 60.0, dt=5.0, monitors=False)

    assert routine._pk_morphine.histamine_level < 0.25
    assert rapid._pk_morphine.histamine_level > 0.60
    assert rapid.state.svr < routine.state.svr * 0.78
    assert rapid.state.map < routine.state.map - 15.0
    assert slow._pk_morphine.histamine_level < rapid._pk_morphine.histamine_level * 0.50
    assert (m0 - slow.state.map) < (m0 - rapid.state.map) - 15.0


@pytest.mark.clinical
@pytest.mark.invariant
def test_albuterol_mdi_bronchodilation_and_high_dose_potassium_shift(engine_factory, advance_time):
    """4 puffs MDI albuterol relieves ventilated bronchospasm, plateauing by 8-12 puffs
    (Dhand 1996); high-dose rescue puffs produce systemic absorption (Duarte 1996) and a mild
    beta-2 hypokalemic shift (extrapolated from nebulized albuterol in hemodialysis in Allon
    and Copkney 1990)."""
    base = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    base.set_bronchospasm(0.8)
    advance_time(base, 30.0, dt=1.0, monitors=False)
    b0 = base.state.bronchospasm

    p4 = copy.deepcopy(base)
    p12 = copy.deepcopy(base)
    p4.give_albuterol(4.0)
    p12.give_albuterol(12.0)
    advance_time(p4, 300.0, dt=2.0, monitors=False)
    advance_time(p12, 300.0, dt=2.0, monitors=False)
    assert p4.state.bronchospasm < b0 - 0.15
    assert p12.state.bronchospasm < p4.state.bronchospasm
    assert (p4.state.bronchospasm - p12.state.bronchospasm) < (b0 - p4.state.bronchospasm)

    k_eng = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    advance_time(k_eng, 60.0, dt=2.0, monitors=False)
    k0 = k_eng.hemo.fluids.arterial_potassium
    k_eng.give_albuterol(20.0)
    advance_time(k_eng, 1800.0, dt=10.0, monitors=False)
    assert -0.60 <= (k_eng.hemo.fluids.arterial_potassium - k0) <= -0.10

    # Bateman dt-invariance and CPB zero-pulmonary-flow gating.
    from anasim.patient.pk_models import AlbuterolPK
    p_fine, p_coarse = AlbuterolPK(Patient()), AlbuterolPK(Patient())
    p_fine.deliver_puffs(4.0)
    p_coarse.deliver_puffs(4.0)
    for _ in range(360):
        p_fine.step(10.0)
    p_coarse.step(3600.0)
    assert p_coarse.ce == pytest.approx(p_fine.ce, rel=1e-6)
    assert p_coarse.systemic_ce == pytest.approx(p_fine.systemic_ce, rel=1e-6)
    p_cpb = AlbuterolPK(Patient())
    p_cpb.deliver_puffs(4.0)
    p_cpb.pulmonary_circulation = 0.0
    p_cpb.step(600.0)
    assert p_cpb.systemic_ce == 0.0


@pytest.mark.clinical
def test_albuterol_esrd_potassium_preservation_glucose_and_beta2_blockade(
    engine_factory, advance_time,
):
    """Allon and Copkney 1990 / Allon and Shanklin 1991 / Lipworth 1989: selective beta-2
    albuterol preserves K+ uptake in ESRD, modestly raises glucose and endogenous insulin,
    and is antagonized across K+ and glucose by non-selective beta-blockade."""
    from anasim.core.runtime import _albuterol_systemic_beta2_equiv, _beta2_dose_ratio

    esrd = engine_factory(
        config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1),
        start=True, renal_function=0.05,
    )
    esrd.set_airway_mode("Mask")
    ctrl = copy.deepcopy(esrd)
    alb = copy.deepcopy(esrd)
    alb_lab = copy.deepcopy(esrd)
    alb.give_albuterol(16.0)
    alb_lab.give_drug_bolus("labetalol", 40.0)
    alb_lab.give_albuterol(16.0)

    for eng in (ctrl, alb, alb_lab):
        advance_time(eng, 120.0, dt=5.0, monitors=False)
        hemo = eng.hemo
        ph_37 = eng.resp.state.ph_37
        paco2 = eng.resp.state.pa_co2_37
        resting_paco2 = eng.resp.paco2_setpoint
        rf = eng.patient.renal_function
        rcf = eng.patient.renal_clearance_factor
        hf = eng.patient.hepatic_function
        temp_c = eng.state.temp_c
        pk_lab = eng.pk["labetalol"]
        for _ in range(162):
            eng.pk_albuterol.step(10.0)
            if pk_lab.state.c1 > 0.0 or pk_lab.state.ce > 0.0:
                pk_lab.step(10.0, 0.0)
                eng.state.labetalol_ce = pk_lab.state.ce
            beta2_dr = _beta2_dose_ratio(eng)
            alb_sys = eng.pk_albuterol.systemic_ce
            glu_st = eng.glucose.step(
                10.0,
                fluids=hemo.fluids,
                albuterol_ng_ml=alb_sys,
                beta2_dose_ratio=beta2_dr,
                temp_c=temp_c,
                renal_perfusion=hemo.renal_perfusion,
                circulation=1.0,
            )
            hemo.fluids.step(
                10.0,
                ph=ph_37,
                paco2=paco2,
                resting_paco2=resting_paco2,
                renal_function=rf,
                renal_clearance_factor=rcf,
                renal_perfusion=hemo.renal_perfusion,
                hepatic_function=hf,
                oxygen_supply=1.0,
                epinephrine=0.0,
                albuterol_k_equiv=_albuterol_systemic_beta2_equiv(alb_sys, beta2_dr),
                circulation=1.0,
                temp_c=temp_c,
                insulin_k_uptake=glu_st.insulin_k_uptake,
                enforce_urine_gate=True,
            )
        eng.resp.sync_fluid_balance_now(hemo.hb_conc, hemo.get_hematocrit(), hemo.blood_volume)
        advance_time(eng, 60.0, dt=5.0, monitors=False)

    dk_alb = alb.state.potassium - ctrl.state.potassium
    dk_lab = alb_lab.state.potassium - ctrl.state.potassium
    assert dk_alb <= -0.12
    assert abs(dk_lab) < abs(dk_alb) * 0.35
    assert alb.glucose.state.glucose_mg_dl > ctrl.glucose.state.glucose_mg_dl + 0.8
    assert alb.glucose.state.endogenous_insulin_mu_l > ctrl.glucose.state.endogenous_insulin_mu_l + 1.0
    assert alb_lab.glucose.state.glucose_mg_dl < alb.glucose.state.glucose_mg_dl - 0.5
