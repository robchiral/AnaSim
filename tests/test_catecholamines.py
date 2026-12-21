"""Epinephrine, norepinephrine, and phenylephrine calibration against published cohort responses and guards.

Epinephrine infusion: Freyschuss 1986 (arterial samples, basal 0.27 nmol/L, mean age 24),
Ensinger 1992b (arterial concentration-response through 23.9 nmol/L), Marker 1998
(sequential infusions across age), Leenen 2005 (cardiac responses across age with and
without neuronal uptake and reflex buffering), and Stratton 1985 (relative flow and cuff
pressure during two infusion sequences). Epinephrine bolus: Takahashi 2002a (5-15 mcg IV
under propofol, mean age 32) and Guinard 1995 (10-15 mcg IV while awake).
Norepinephrine and phenylephrine: de Keijzer 2026 and Li 2024 volunteer cohort, Joachim
2024 10 mcg bolus, Hengstmann and Goronzy 1982 PK, Martinsson 1986 awake infusions,
Vallée 2017 resuscitated boluses, Maas 2013 preload dependence, Ko 2020 infusions, and
Ngan Kee 2017 bolus potency parity.
"""

import copy
import itertools
import math
from dataclasses import replace

import numpy as np
import pytest

from anasim.core.enums import RhythmType
from anasim.core.state import SimulationConfig
from anasim.monitors.arterial import ArterialWaveformConfig, ArterialWaveformRenderer
from anasim.monitors.cardiac_cycle import CardiacCycle
from anasim.patient.patient import Patient
from anasim.patient.pk_models import EpinephrinePK, NorepinephrinePK, PhenylephrinePK
from anasim.physiology.hemo_config import HemodynamicConfig
from anasim.physiology.hemodynamics import HemodynamicModel


def _step_epi(model, ce=0.0, *, dt=1.0, propofol=0.0, mac=0.0):
    return model.step(dt, propofol, 0.0, 0.0, -2.0, 40.0, 95.0, ce_epi=ce, mac_sevo=mac)


def _equilibrated_nore(patient, propofol, remifentanil):
    pk = NorepinephrinePK(patient)
    pk.update_propofol(propofol)
    pk.equilibrate_endogenous()
    model = HemodynamicModel(patient, replace(HemodynamicConfig(), vol_clearance=0.0))
    model.initialize_steady_state(propofol, remifentanil, pk.state.ce)
    for _ in range(900):
        state = model.step(1.0, propofol, remifentanil, pk.state.ce, -2.0, 40.0, 95.0)
    return pk, model, state


def _bolus_response(dose, *, dt=0.2, mac=0.0, baroreflex=True):
    patient = Patient(age=32, weight=56, height=160, sex="female")
    config = HemodynamicConfig()
    if not baroreflex:
        config = replace(config, fb=0.0, baro_gain_brady=0.0, baro_gain_tachy=0.0)
    model = HemodynamicModel(patient, config)
    # Fixed propofol Cp 3 approximates the trial's propofol/N2O anesthetic.
    model.initialize_steady_state(3.0, 0.0, 0.0, mac_sevo=mac)
    base = _step_epi(model, dt=0.0, propofol=3.0, mac=mac)
    cycle = CardiacCycle(np.random.default_rng(0))
    renderer = ArterialWaveformRenderer(age=patient.age)
    baseline_pressure = renderer.step(
        cycle.seed(base.hr, RhythmType.SINUS), base.map, base.sv,
        pulse_pressure_factor=base.pulse_pressure_factor,
    )
    pk = EpinephrinePK(patient)
    pk.state.c1 = dose / pk.v1
    rows = []
    for _ in range(round(300 / dt)):
        state = _step_epi(model, pk.step(dt, 0.0).ce, dt=dt, propofol=3.0, mac=mac)
        pressure = renderer.step(
            cycle.step(dt, state.hr, state.rhythm_type), state.map, state.sv,
            pulse_pressure_factor=state.pulse_pressure_factor,
        )
        rows.append((state.hr - base.hr, pressure.systolic - baseline_pressure.systolic, state.map))
    response = np.asarray(rows)
    hr_peak, sbp_peak = response[:, :2].max(axis=0)
    hr_time, sbp_time = (response[:, :2].argmax(axis=0) + 1) * dt
    late_hr = response[round(160 / dt):, 0].min()
    return np.array([
        hr_peak, sbp_peak, hr_time, sbp_time, late_hr, response[-1, 0],
        response[:, 2].min() - base.map, response[:, 2].max(),
    ])


def _awake_epi_models(age: float = 45.0):
    patient = Patient(age=age)
    model = HemodynamicModel(patient)
    pk = EpinephrinePK(patient)
    cycle = CardiacCycle(np.random.default_rng(0))
    renderer = ArterialWaveformRenderer(age=age)
    base = _step_epi(model, dt=0.0)
    bp0 = renderer.step(
        cycle.seed(base.hr, RhythmType.SINUS), base.map, base.sv,
        static_pressure=base.venous_pressure, pulse_pressure_factor=base.pulse_pressure_factor,
    )
    return patient, model, pk, cycle, renderer, base, bp0


# Norepinephrine ---------------------------------------------------------------

@pytest.mark.clinical
def test_norepinephrine_pk_co_invariance_propofol_clearance_and_endogenous_washout():
    """Li 2024 PK: clearance is independent of cardiac output, falls with propofol Cp,
    and returns to positive endogenous spillover on washout."""
    patient = Patient(age=52, weight=71, height=163, sex="female")
    pk_norm, pk_high_co, pk_prop = (
        NorepinephrinePK(patient),
        NorepinephrinePK(patient),
        NorepinephrinePK(patient),
    )
    pk_high_co.update_hemodynamics(1.0, 1.6)
    pk_prop.update_propofol(3.53)
    assert pk_high_co.elimination_clearance == pytest.approx(pk_norm.elimination_clearance)
    assert pk_prop.elimination_clearance < pk_norm.elimination_clearance

    rate_ug_s = 10.0 / 60.0
    for _ in range(3600):
        pk_norm.step(1.0, rate_ug_s)
        pk_high_co.step(1.0, rate_ug_s)
        pk_prop.step(1.0, rate_ug_s)
    assert pk_high_co.state.c1 == pytest.approx(pk_norm.state.c1, rel=1e-6)
    assert pk_high_co.state.ce == pytest.approx(pk_norm.state.ce, rel=1e-6)
    assert pk_prop.state.c1 > pk_norm.state.c1 * 1.10
    assert pk_prop.state.ce == pytest.approx(pk_prop.state.c1, rel=0.005)
    peak_prop = pk_prop.state.c1

    for _ in range(5400):
        pk_norm.step(1.0, 0.0)
        pk_prop.step(1.0, 0.0)
    assert 0.0 < pk_norm.state.c1 < pk_prop.state.c1 < 0.1 * peak_prop
    assert pk_prop.state.c1 == pytest.approx(pk_prop.endogenous_ug_min / pk_prop.elimination_clearance, rel=0.005)


@pytest.mark.clinical
def test_de_keijzer_infusion_pressure_and_cardiac_output():
    patient = Patient(age=35, weight=70, height=170, baseline_map=88)
    phases = []
    for propofol, remifentanil in ((0.0, 0.0), (3.53, 3.6)):
        pk, model, baseline = _equilibrated_nore(patient, propofol, remifentanil)
        states = [baseline]
        rates = (0.0, 0.04, 0.08, 0.12, 0.16, 0.20)  # mcg/kg/min
        for rate in rates[1:]:
            for _ in range(900):
                pk.step(1.0, rate * patient.weight / 60.0)
                state = model.step(1.0, propofol, remifentanil, pk.state.ce, -2.0, 40.0, 95.0)
            states.append(state)
        phases.append(states)
        slope = np.polyfit(rates, [s.map for s in states], 1)[0]
        if propofol == 0.0:
            assert 81.0 < slope < 124.0  # Reported awake 95% CI.
            assert states[-1].co == pytest.approx(baseline.co, rel=0.15)
        else:
            assert slope == pytest.approx(222.0, abs=35.0)
            assert states[-1].co > states[1].co
            assert states[-1].hr == pytest.approx(states[1].hr, abs=10.0)
    # CO recovers toward the awake baseline as MAP is restored.
    assert phases[1][-1].co == pytest.approx(phases[0][0].co, rel=0.15)
    # The cohort was enrolled for hypotension, so its MAP bounds the model within 2 SD.
    assert phases[1][0].map == pytest.approx(54.0, abs=18.0)


@pytest.mark.clinical
def test_joachim_peripheral_bolus_pressure_and_timing():
    patient = Patient(age=52, weight=71, height=163, sex="female", baseline_map=88)
    propofol, remifentanil = 3.53, 3.6
    pk, model, baseline = _equilibrated_nore(patient, propofol, remifentanil)
    pk.state.c1 += 10.0 / pk.v1
    dt = 0.2
    pressures = []
    for _ in range(round(300.0 / dt)):
        pk.step(dt, 0.0)
        state = model.step(dt, propofol, remifentanil, pk.state.ce, -2.0, 40.0, 95.0)
        pressures.append(state.map)
    rise = 100.0 * (max(pressures) / baseline.map - 1.0)
    peak_time = (np.argmax(pressures) + 1) * dt
    assert 15.0 < rise < 31.0  # Reported IQR; median 24%.
    assert 53.0 < peak_time < 94.0  # Reported IQR; median 74 s.
    assert pressures[-1] < baseline.map + 5.0


def test_propofol_bolus_clearance_cap_and_hypovolemic_pressor_response(patient):
    """Bolus propofol Cp spikes cap at 8 mcg/mL, and clinical norepinephrine
    infusion monotonically raises MAP during TIVA hypovolemia.
    """
    pk = NorepinephrinePK(patient)
    base_cl = pk.elimination_clearance
    pk.update_propofol(60.0)
    assert pk.elimination_clearance >= 0.70 * base_cl
    pk_cap = NorepinephrinePK(patient)
    pk_cap.update_propofol(8.0)
    assert pk.elimination_clearance == pytest.approx(pk_cap.elimination_clearance)

    pk_h, model_h, _ = _equilibrated_nore(patient, 3.5, 3.0)
    model_h.add_volume(-1400.0)
    for _ in range(180):
        pk_h.step(1.0, 0.0)
        pre_nore = model_h.step(1.0, 3.5, 3.0, pk_h.state.ce, -2.0, 40.0, 95.0)
    maps = []
    for _ in range(120):
        pk_h.step(1.0, 0.15 * patient.weight / 60.0)
        maps.append(model_h.step(1.0, 3.5, 3.0, pk_h.state.ce, -2.0, 40.0, 95.0).map)
    assert min(maps) >= pre_nore.map - 0.1
    assert maps[-1] > pre_nore.map + 12.0


@pytest.mark.invariant
def test_zero_flow_arrest_halts_endogenous_norepinephrine_spillover(patient):
    """Zero-flow cardiac arrest halts basal sympathetic spillover, and reset restores baseline."""
    pk = NorepinephrinePK(patient)
    c1_0, ce_0 = pk.state.c1, pk.state.ce
    pk.update_hemodynamics(1.0, 0.0, 0.0)
    for _ in range(120):
        pk.step(1.0, 0.0)
    assert pk.state.c1 == pytest.approx(c1_0, abs=1e-12)
    assert pk.state.ce == pytest.approx(ce_0, abs=1e-12)

    pk.state.c1 = 40.0
    pk.reset()
    assert pk.state.c1 == pytest.approx(c1_0)
    assert pk.circulation == 1.0 and pk.cl1_scale == 1.0

    # Equilibrating endogenous norepinephrine at zero circulation neither divides by zero
    # nor inflates basal concentration, and drops effective_basal_input_rate to zero.
    pk.circulation = 0.0
    pk.equilibrate_endogenous()
    assert math.isfinite(pk.state.c1) and pk.state.c1 == pytest.approx(c1_0, rel=1e-6)
    assert pk.effective_basal_input_rate == 0.0


# Epinephrine ------------------------------------------------------------------

@pytest.mark.clinical
def test_freyschuss_arterial_infusion_steps():
    """Three 15-min steps, sampled at 12 min; baseline 0.27 nmol/L is endogenous."""
    patient = Patient(age=24, weight=70, height=178, baseline_hr=60, baseline_map=91)
    model = HemodynamicModel(patient)
    base = _step_epi(model, dt=0.0)
    measurements = []
    for total_nmol_l in (1.34, 2.30, 6.02):
        ce = (total_nmol_l - 0.27) * 0.1832
        for _ in range(720):
            state = _step_epi(model, ce)
        measurements.append(state)
        for _ in range(180):
            _step_epi(model, ce)

    for state, hr, sv, co, svr in zip(
        (measurements[0], measurements[2]), (5, 13), (10, 34), (19, 60), (-15, -38), strict=True
    ):
        assert state.hr - base.hr == pytest.approx(hr, abs=3.0)
        assert 100 * (state.sv / base.sv - 1) == pytest.approx(sv, abs=7.0)
        assert 100 * (state.co / base.co - 1) == pytest.approx(co, abs=10.0)
        assert 100 * (state.svr / base.svr - 1) == pytest.approx(svr, abs=6.0)
    # The paper found no significant MAP change.
    assert all(abs(s.map - base.map) < 6.0 for s in measurements)
    assert measurements[0].co < measurements[1].co < measurements[2].co
    assert measurements[0].svr > measurements[1].svr > measurements[2].svr


@pytest.mark.clinical
def test_ensinger_arterial_concentration_response():
    """Ensinger 1992b, Eur J Clin Pharmacol Table 2: five 30-min steps.

    Use arterial increments to isolate PD from clearance. Body dimensions are
    range midpoints; resting pressure matches the cohort. Bounds use 1.5 of
    the reported endpoint SD, rather than an unavailable SD of paired changes.
    """
    hr, sbp, dbp = 57.0, 132.0, 66.0
    renderer = ArterialWaveformRenderer(age=24.5)
    area = renderer._build_shape(60 / hr, hr).mean
    patient = Patient(age=24.5, weight=77, height=180, sex="male", baseline_hr=hr,
                      baseline_map=dbp + area * (sbp - dbp))
    model = HemodynamicModel(patient)
    base = _step_epi(model, dt=0)
    nominal = ArterialWaveformConfig()
    modeled_pp = base.sv / renderer.compliance_at(base.map)
    renderer = ArterialWaveformRenderer(patient.age, replace(
        nominal, compliance_ref_ml_mmhg=nominal.compliance_ref_ml_mmhg * modeled_pp / (sbp - dbp),
    ))
    cycle = CardiacCycle(np.random.default_rng(0))
    bp0 = renderer.step(cycle.seed(base.hr, RhythmType.SINUS), base.map, base.sv)
    responses = []
    for total_nmol_l in (1.75, 8.06, 12.2, 17.6, 23.9):
        pressure, heart_rate = [], []
        for second in range(1, 1801):
            state = _step_epi(model, (total_nmol_l - 0.29) * 0.1832)
            bp = renderer.step(cycle.step(1, state.hr, state.rhythm_type), state.map, state.sv,
                               pulse_pressure_factor=state.pulse_pressure_factor)
            if second > 1500:
                pressure.append((bp.systolic - bp0.systolic, bp.diastolic - bp0.diastolic))
            if second > 1680:
                heart_rate.append(state.hr - base.hr)
        responses.append([np.mean(heart_rate), *np.mean(pressure, axis=0)])
    observed = np.array([[1, 8, -2], [11, 28, -9], [22, 30, -9], [31, 31, -8], [38, 42, -5]])
    sd = np.array([[7, 5, 7], [10, 8, 7], [14, 10, 6], [13, 15, 6], [14, 22, 7]])
    assert np.all(np.abs(responses - observed) < 1.5 * sd), responses


@pytest.mark.clinical
def test_stratton_graded_infusions():
    """Table 1: five subjects per sequence, with each dose lasting 14 min.

    Size and absolute flow were unavailable; assume 70 kg, 175 cm and CI 3.0.
    Match resting BP before dosing. MAE limits allow the infusion/bolus
    calibration tradeoff; they are not reported cohort uncertainty.
    """
    sequences = []
    for hr, sbp, rest_map, doses in ((59, 120, 89, (25, 50)), (62, 115, 86, (50, 100))):
        dbp = (3 * rest_map - sbp) / 2
        renderer = ArterialWaveformRenderer(age=27)
        area = renderer._build_shape(60 / hr, hr).mean
        patient = Patient(age=27, weight=70, height=175, baseline_hr=hr,
                          baseline_map=dbp + area * (sbp - dbp))
        model = HemodynamicModel(patient, replace(HemodynamicConfig(), cardiac_index=3.0))
        pk = EpinephrinePK(patient)
        base = _step_epi(model, dt=0)
        modeled_pp = base.sv / renderer.compliance_at(base.map)
        nominal = ArterialWaveformConfig()
        renderer = ArterialWaveformRenderer(27, replace(
            nominal, compliance_ref_ml_mmhg=nominal.compliance_ref_ml_mmhg * modeled_pp / (sbp - dbp),
        ))
        cycle = CardiacCycle(np.random.default_rng(0))
        bp0 = renderer.step(cycle.seed(base.hr, RhythmType.SINUS), base.map, base.sv)
        map0 = (bp0.systolic + 2 * bp0.diastolic) / 3
        responses = []
        for dose in doses:
            late = []
            for second in range(1, 841):
                state = _step_epi(model, pk.step(1, dose * 1e-3 * patient.weight / 60).ce)
                bp = renderer.step(cycle.step(1, state.hr, state.rhythm_type), state.map, state.sv,
                                   pulse_pressure_factor=state.pulse_pressure_factor)
                if second > 720:
                    late.append((state.hr, state.sv, state.co))
            mean_hr, mean_sv, mean_co = np.mean(late, axis=0)
            co_ratio = mean_co / base.co
            cuff_map = (bp.systolic + 2 * bp.diastolic) / 3
            responses.append(np.array([
                mean_hr - base.hr, 100 * (mean_sv / base.sv - 1), 100 * (co_ratio - 1),
                100 * ((cuff_map / map0) / co_ratio - 1),
                cuff_map - map0, bp.diastolic - bp0.diastolic,
            ]))
        sequences.append(responses)
    pooled = np.array([sequences[0][0], (sequences[0][1] + sequences[1][0]) / 2, sequences[1][1]])
    observed = np.array([[8, 26, 41, -31], [12, 31, 58, -42], [15, 40, 74, -48]])
    mae = np.abs(pooled[:, :4] - observed).mean(axis=0)
    assert np.all(mae < [8.0, 10.0, 10.0, 9.0]), mae
    # Guard the final pressure response, not only flow and derived resistance.
    assert pooled[-1, 4] < 3.0
    assert pooled[-1, 1] > pooled[1, 1]


@pytest.mark.clinical
def test_takahashi_bolus_and_mean_dose_response():
    cases = [(5, 25, 8, 24, 11, 60, 99), (10, 36, 11, 46, 16, 53, 88), (15, 43, 16, 75, 27, 53, 84)]
    responses = []
    for dose, hr_mean, hr_sd, sbp_mean, sbp_sd, hr_time, sbp_time in cases:
        response = _bolus_response(dose)
        assert response[0] == pytest.approx(hr_mean, abs=1.5 * hr_sd)
        assert response[1] == pytest.approx(sbp_mean, abs=1.5 * sbp_sd)
        assert response[2] == pytest.approx(hr_time, abs=15.0)
        assert response[3] == pytest.approx(sbp_time, abs=25.0)
        assert response[3] > response[2] + 15.0
        assert response[4] < 0.0  # Figure 1: late fall below baseline.
        assert abs(response[5]) < 5.0
        responses.append(response[:2])

    peaks = np.array(responses)
    observed = np.array([[25, 24], [36, 46], [43, 75]])
    rmse = np.sqrt(np.mean((peaks - observed) ** 2, axis=0))
    assert np.all(rmse < [4.0, 8.0]), rmse
    assert np.all(np.diff(peaks, axis=0) > [3.0, 15.0]), peaks


@pytest.mark.parametrize("age", [25, 85])
def test_epinephrine_bolus_high_dose_sbp_across_age(age):
    """A 100 mcg awake epinephrine bolus produces a bounded high-dose SBP rise across adult age."""
    _, model, pk, cycle, renderer, _, bp0 = _awake_epi_models(age=age)
    baseline_sbp = peak = bp0.systolic
    pk.state.c1 += 100.0 / pk.v1
    for _ in range(300):
        state = _step_epi(model, pk.step(1.0, 0.0).ce, dt=1.0)
        bp = renderer.step(
            cycle.step(1.0, state.hr, state.rhythm_type), state.map, state.sv,
            static_pressure=state.venous_pressure, pulse_pressure_factor=state.pulse_pressure_factor,
        )
        peak = max(peak, bp.systolic)
    assert 60.0 < peak - baseline_sbp < 200.0


def test_epinephrine_bolus_dose_ladder_and_awake_engine_hr(awake_engine, advance_time):
    """Awake epinephrine boluses raise HR promptly in the engine and scale monotonically across 15-100 mcg."""
    base_hr = awake_engine.state.hr
    awake_engine.give_drug_bolus("epi", 15.0)
    advance_time(awake_engine, 15.0, dt=1.0, monitors=False)
    assert awake_engine.state.hr > base_hr + 10.0

    rows = []
    for dose in (15, 25, 50, 100):
        _, model, pk, cycle, renderer, base, bp0 = _awake_epi_models(age=45.0)
        baseline = np.array([base.hr, bp0.systolic])
        peak = np.zeros(2)
        pk.state.c1 += dose / pk.v1
        for _ in range(300):
            state = _step_epi(model, pk.step(1.0, 0.0).ce, dt=1.0)
            bp = renderer.step(
                cycle.step(1.0, state.hr, state.rhythm_type), state.map, state.sv,
                static_pressure=state.venous_pressure, pulse_pressure_factor=state.pulse_pressure_factor,
            )
            peak = np.maximum(peak, [state.hr, bp.systolic] - baseline)
        rows.append(peak)
    peaks = np.array(rows)
    assert np.all(np.diff(peaks, axis=0) > [1.0, 8.0]), peaks
    assert 40.0 < peaks[-1, 0] < 65.0
    assert 80.0 < peaks[-1, 1] < 180.0


@pytest.mark.invariant
def test_epinephrine_bolus_dt_convergence_baroreflex_and_volatile_blunting():
    """Epinephrine bolus responses converge across dt=0.1 vs 0.5 s, require baroreflex for the
    late HR dip, blunt under sevoflurane, and stay below the 300 mmHg MAP cap up to 200 mcg."""
    fine = _bolus_response(10, dt=0.1)
    coarse = _bolus_response(10, dt=0.5)
    assert coarse[:2] == pytest.approx(fine[:2], abs=0.6)
    assert coarse[2:4] == pytest.approx(fine[2:4], abs=2.0)
    assert _bolus_response(10, baroreflex=False)[4] > 0.0 > fine[4]
    assert fine[6] > -5.0
    assert _bolus_response(10, mac=1.0)[0] < 0.85 * fine[0]

    high = np.array([_bolus_response(dose) for dose in (15, 50, 100, 200)])
    assert np.all(np.diff(high[:3, :2], axis=0) > 0.0), high[:, :2]
    map_peaks = high[:, 7]
    assert all(a < b for a, b in itertools.pairwise(map_peaks))
    assert max(map_peaks) < 280.0  # Leave headroom below the 300 mmHg safety cap.


@pytest.mark.parametrize("age", [25, 85])
def test_epinephrine_awake_infusion_transitions_to_vasoconstriction_across_age(age):
    """Awake epinephrine infusions from 0.1 to 0.4 mcg/kg/min restore SVR monotonically and raise DBP."""
    resistance, dbp = [], []
    for rate in (0.1, 0.2, 0.4):
        patient, model, pk, cycle, renderer, base, bp0 = _awake_epi_models(age=age)
        rate_ug_s = rate * patient.weight / 60.0
        for _ in range(600):
            state = _step_epi(model, pk.step(2.0, rate_ug_s).ce, dt=2.0)
        bp = renderer.step(
            cycle.step(1.0, state.hr, state.rhythm_type), state.map, state.sv,
            static_pressure=state.venous_pressure, pulse_pressure_factor=state.pulse_pressure_factor,
        )
        resistance.append(state.svr / base.svr)
        dbp.append(bp.diastolic - bp0.diastolic)
    assert np.all(np.diff(resistance) > 0.03), resistance
    assert dbp[-1] > 5.0


def test_epinephrine_awake_infusion_beta2_dip_before_alpha_crossover():
    """Awake epinephrine dips SVR from 0.05 to 0.1 mcg/kg/min via beta-2 before alpha crossover at 0.2-0.4."""
    resistance = []
    for rate in (0.05, 0.1, 0.2, 0.4):
        patient, model, pk, _, _, base, _ = _awake_epi_models(age=45.0)
        rate_ug_s = rate * patient.weight / 60.0
        for _ in range(600):
            state = _step_epi(model, pk.step(2.0, rate_ug_s).ce, dt=2.0)
        resistance.append(state.svr / base.svr)
    assert resistance[1] < resistance[0] - 0.01, resistance
    assert np.all(np.diff(resistance[1:]) > [0.03, 0.05]), resistance
    assert resistance[-1] > 0.85


@pytest.mark.invariant
@pytest.mark.parametrize(
    ("propofol", "remifentanil", "steady_state", "min_at_05"),
    [
        pytest.param(0.0, 0.0, False, 0.90, id="awake"),
        pytest.param(3.5, 4.0, True, 1.0, id="steady_state_tiva"),
    ],
)
def test_epinephrine_shock_dose_infusion_raises_svr_monotonically(
    propofol, remifentanil, steady_state, min_at_05,
):
    """Shock-dose epinephrine infusions (0.4-1.5 mcg/kg/min) increase SVR monotonically awake and under TIVA."""
    shock_res = []
    for rate in (0.4, 0.5, 0.7, 1.0, 1.5):
        patient = Patient(age=45)
        model = HemodynamicModel(patient)
        pk = EpinephrinePK(patient)
        if steady_state:
            model.initialize_steady_state(propofol, remifentanil, 0.0)
        baseline = model.step(0.0, propofol, remifentanil, 0.0, -2.0, 40.0, 95.0, remifentanil_cp=remifentanil).svr
        rate_ug_s = rate * patient.weight / 60.0
        for _ in range(1200):
            ce = pk.step(1.0, rate_ug_s).ce
            state = model.step(
                1.0, propofol, remifentanil, 0.0, -2.0, 40.0, 95.0,
                ce_epi=ce, remifentanil_cp=remifentanil,
            )
        shock_res.append(state.svr / baseline)
    assert np.all(np.diff(shock_res) > 0.01), shock_res
    assert shock_res[1] > min_at_05, shock_res
    assert shock_res[2] > 0.97, shock_res
    assert shock_res[3] > 1.05, shock_res


@pytest.mark.clinical
def test_guinard_awake_bolus_by_age():
    """Guinard 1995, Tables 1-2: unpremedicated, supine, 3-s IV injections.

    Use the cohort's mean size and age-group resting HR, with representative
    ages in AnaSim's adult domain. Only SBP is reported, so baseline MAP is fixed.
    """
    cohorts = (
        (30, 71, (40, 39), (10, 9), (22, 28), (7, 10)),
        (50, 82, (28, 29), (8, 8), (22, 28), (9, 10)),
        (65, 67, (29, 31), (10, 8), (28, 33), (12, 14)),
    )
    hr_peaks_10mcg = {}
    for age, baseline_hr, hr_means, hr_sds, sbp_means, sbp_sds in cohorts:
        for dose_index, dose in ((0, 10.0), (1, 15.0)):
            patient = Patient(age=age, weight=74.5, height=173, baseline_hr=baseline_hr, baseline_map=85)
            model, pk = HemodynamicModel(patient), EpinephrinePK(patient)
            cycle = CardiacCycle(np.random.default_rng(0))
            renderer = ArterialWaveformRenderer(age=age)
            base = _step_epi(model, dt=0.0)
            baseline_pressure = renderer.step(
                cycle.seed(base.hr, RhythmType.SINUS), base.map, base.sv,
                pulse_pressure_factor=base.pulse_pressure_factor,
            )
            hr_peak = sbp_peak = 0.0
            for index in range(1500):
                ce = pk.step(0.2, dose / 3.0 if index < 15 else 0.0).ce
                state = _step_epi(model, ce, dt=0.2)
                pressure = renderer.step(
                    cycle.step(0.2, state.hr, state.rhythm_type), state.map, state.sv,
                    pulse_pressure_factor=state.pulse_pressure_factor,
                )
                if index < 600:  # Continuous peak measurement for 2 min; recovery at 5 min.
                    hr_peak = max(hr_peak, state.hr - base.hr)
                    sbp_peak = max(sbp_peak, pressure.systolic - baseline_pressure.systolic)
            assert hr_peak == pytest.approx(hr_means[dose_index], abs=1.5 * hr_sds[dose_index])
            assert sbp_peak == pytest.approx(sbp_means[dose_index], abs=1.5 * sbp_sds[dose_index])
            assert abs(state.hr - base.hr) < 5.0
            assert abs(pressure.systolic - baseline_pressure.systolic) < 5.0
            if dose_index == 0:
                hr_peaks_10mcg[age] = hr_peak
    assert 0.65 < hr_peaks_10mcg[65] / hr_peaks_10mcg[30] < 0.95


@pytest.mark.invariant
def test_pk_infusion_mass_balance_and_washout():
    pk = EpinephrinePK(Patient(age=25))
    # Clearance must not scale with the resulting rise in cardiac output.
    pk.update_hemodynamics(1.0, 1.6)
    rate = 0.2 * 70 / 60  # mcg/kg/min -> mcg/s
    eliminated_ug = 0.0
    for _ in range(3600):
        c_before = pk.state.c1
        c_after = pk.step(0.5, rate).c1
        eliminated_ug += 0.5 * (c_before + c_after) * pk.cl1_base * (0.5 / 60.0)
    infused_ug = rate * 1800.0
    retained_ug = pk.state.c1 * pk.v1
    assert retained_ug + eliminated_ug == pytest.approx(infused_ug, rel=1e-3)
    assert pk.state.c1 == pytest.approx(rate * 60 / pk.cl1_base, rel=0.005)
    assert pk.state.ce == pytest.approx(pk.state.c1, rel=0.005)
    for _ in range(3600):
        pk.step(0.5, 0.0)
    assert pk.state.ce < 0.02


@pytest.mark.clinical
def test_marker_and_leenen_infusion_cardiovascular_responses_by_age():
    """Marker 1998 Table 4: five 30-min steps (7.5-60 ng/kg/min) raised HR by 21
    and 25 bpm and lowered DBP by up to 7 and 11 mmHg at 23 and 63 yr.
    Leenen 2005 Tables 1 and 3, Figs. 1 and 3: HR, SVI, and CI rises during 8-min
    steps did not differ significantly by age (SVI +17 vs +14 mL/m2 at 120
    ng/kg/min). With neuronal uptake and ganglia blocked, HR and EF rises at 61 yr
    were 0.59 and 0.50 of those at 29 yr; the model has no neuronal uptake, whose
    decline with age offsets part of that loss.
    """
    marker_hr, marker_dbp_nadir, marker_dbp_final = {}, {}, {}
    for age, weight, height, base_hr, sbp0, dbp0 in (
        (23, 69.4, 174, 64, 115, 64),
        (63, 75.4, 169, 63, 128, 73),
    ):
        map0 = round((sbp0 + 2 * dbp0) / 3)
        patient = Patient(age=age, weight=weight, height=height, baseline_hr=base_hr, baseline_map=map0)
        model, pk = HemodynamicModel(patient), EpinephrinePK(patient)
        cycle = CardiacCycle(np.random.default_rng(0))
        renderer = ArterialWaveformRenderer(age=age)
        base = _step_epi(model, dt=0.0)
        bp_base = renderer.step(
            cycle.seed(base.hr, RhythmType.SINUS), base.map, base.sv,
            pulse_pressure_factor=base.pulse_pressure_factor,
        )
        dbp_changes = []
        for ng_kg_min in (7.5, 15.0, 30.0, 45.0, 60.0):
            rate_ug_s = (ng_kg_min * 1e-3 * weight) / 60.0
            for _ in range(1800):
                state = _step_epi(model, pk.step(1.0, rate_ug_s).ce)
            bp = renderer.step(
                cycle.seed(state.hr, state.rhythm_type), state.map, state.sv,
                pulse_pressure_factor=state.pulse_pressure_factor,
            )
            dbp_changes.append(bp.diastolic - bp_base.diastolic)
        marker_hr[age] = state.hr - base.hr
        marker_dbp_nadir[age] = min(dbp_changes)
        marker_dbp_final[age] = dbp_changes[-1]

    assert 17.0 < marker_hr[23] < 27.0
    assert 17.0 < marker_hr[63] < 27.0
    assert abs(marker_hr[63] - marker_hr[23]) < 5.0
    assert -12.0 < marker_dbp_nadir[23] < -4.0
    assert -12.0 < marker_dbp_nadir[63] < -4.0
    assert marker_dbp_final[63] == pytest.approx(-11.0, abs=3.0)

    leenen_intact = {}
    for age, weight, height, base_hr, sbp0, dbp0 in ((29, 72, 170, 59, 111, 63), (61, 71, 175, 51, 127, 71)):
        map0 = round((sbp0 + 2 * dbp0) / 3)
        patient = Patient(age=age, weight=weight, height=height, baseline_hr=base_hr, baseline_map=map0)
        model, pk = HemodynamicModel(patient), EpinephrinePK(patient)
        base = _step_epi(model, dt=0.0)
        for ng_kg_min in (20.0, 40.0, 80.0, 120.0):
            rate_ug_s = (ng_kg_min * 1e-3 * weight) / 60.0
            for _ in range(480):
                state = _step_epi(model, pk.step(1.0, rate_ug_s).ce)
        leenen_intact[age] = (
            state.hr - base.hr,
            (state.sv - base.sv) / patient.bsa,
            (state.co - base.co) / patient.bsa,
        )
    assert leenen_intact[61][0] == pytest.approx(leenen_intact[29][0], rel=0.15)
    assert leenen_intact[61][1] < leenen_intact[29][1]
    assert leenen_intact[61][2] == pytest.approx(leenen_intact[29][2], rel=0.21)

    no_baro = replace(HemodynamicConfig(), fb=0.0, baro_gain_brady=0.0, baro_gain_tachy=0.0, vol_clearance=0.0)
    intrinsic = {}
    for age in (29, 61):
        patient = Patient(age=age, weight=78, height=176, baseline_hr=65, baseline_map=85)
        model = HemodynamicModel(patient, no_baro)
        base = _step_epi(model, dt=0.0)
        for _ in range(480):
            state = _step_epi(model, 0.42)
        intrinsic[age] = (state.hr - base.hr, state.sv / base.sv - 1.0)
    assert 0.65 < intrinsic[61][0] / intrinsic[29][0] < 0.85
    assert 0.65 < intrinsic[61][1] / intrinsic[29][1] < 0.85


def test_epinephrine_venous_return_co_cap_and_bolus_offset(engine_factory, advance_time):
    """High-dose epinephrine stays bounded by Guyton venous return and 100 mcg bolus avoids delayed bradycardia."""
    epi_inf = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    co0 = epi_inf.state.co
    epi_inf.set_drug_rate("epi", 0.3 * epi_inf.patient.weight)
    advance_time(epi_inf, 300.0, dt=1.0, monitors=False)
    assert co0 + 1.0 < epi_inf.state.co < 11.5

    epi_bolus = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    hr0 = epi_bolus.state.hr
    epi_bolus.give_drug_bolus("epi", 100.0)
    peak_hr = hr0
    min_hr = hr0
    for _ in range(300):
        advance_time(epi_bolus, 1.0, dt=1.0, monitors=False)
        peak_hr = max(peak_hr, epi_bolus.state.hr)
        min_hr = min(min_hr, epi_bolus.state.hr)
    assert peak_hr > hr0 + 15.0
    assert min_hr > 58.0


def test_epinephrine_avoids_map_collapse_in_hemorrhage(engine_factory, advance_time):
    """During severe hemorrhage, epinephrine infusion raises MAP without paradoxical collapse."""
    bleed_epi = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    bleed_epi.hemo.add_volume(-0.35 * bleed_epi.hemo.blood_volume_0)
    advance_time(bleed_epi, 60.0, dt=1.0, monitors=False)
    pre_epi_map = bleed_epi.state.map
    bleed_epi.set_drug_rate("epi", 15.0)
    min_epi_map = pre_epi_map
    for _ in range(180):
        advance_time(bleed_epi, 1.0, dt=1.0, monitors=False)
        min_epi_map = min(min_epi_map, bleed_epi.state.map)
    assert min_epi_map >= pre_epi_map - 3.0
    assert bleed_epi.state.map > pre_epi_map + 3.0


def test_epinephrine_respects_elderly_hr_ceiling(engine_factory, advance_time):
    """Age-dependent sinus rate ceiling bounds combined atropine and high-dose epinephrine tachycardia."""
    elderly = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True, age=80)
    elderly.give_drug_bolus("atropine", 2.0)
    elderly.set_drug_rate("epi", 25.0)
    advance_time(elderly, 240.0, dt=1.0, monitors=False)
    assert 120.0 < elderly.state.hr < 190.0


@pytest.mark.clinical
def test_phenylephrine_hengstmann_pk_and_martinsson_awake_response(engine_factory, advance_time):
    """Hengstmann and Goronzy 1982 (842 mcg IV over 15 min) and Martinsson 1986
    (0.5-4.0 mcg/kg/min awake graded infusions): 3-compartment arterial-mixing PK
    tracks multi-hour serum decay while keeping 100 mcg bolus Ce above a routine
    steady infusion, and awake pressor response rises across 0.5-4.0 mcg/kg/min
    without premature saturation.
    """
    patient = Patient(age=30, weight=70, height=175, sex="male", baseline_map=84, baseline_hr=65)
    pk = PhenylephrinePK(patient)
    for _ in range(180):
        pk.step(5.0, 842.0 / 900.0)
    samples = {0: pk.state.c1}
    prev_min = 0
    for target_min in (5, 15, 60, 240):
        for _ in range((target_min - prev_min) * 12):
            pk.step(5.0, 0.0)
        samples[target_min] = pk.state.c1
        prev_min = target_min
    assert samples[0] == pytest.approx(10.35, rel=0.20)
    assert samples[5] == pytest.approx(3.93, rel=0.25)
    assert samples[15] == pytest.approx(2.04, rel=0.25)
    assert samples[60] == pytest.approx(1.04, rel=0.35)
    assert samples[240] == pytest.approx(0.38, rel=0.35)

    pk_bol = PhenylephrinePK(patient)
    pk_bol.state.c1 += 100.0 / pk_bol.v1
    bol_peak = max(pk_bol.step(1.0, 0.0).ce for _ in range(180))
    pk_inf = PhenylephrinePK(patient)
    for _ in range(360):
        pk_inf.step(5.0, 0.287 * 70.0 / 60.0)
    assert bol_peak > pk_inf.state.ce * 1.25

    awake = engine_factory(
        config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
        start=True, age=30, weight=70, height=175, sex="male", baseline_map=84, baseline_hr=65,
    )
    advance_time(awake, 120.0, dt=2.0, monitors=False)
    sbp0, hr0 = awake.state.sbp, awake.state.hr
    pp0 = awake.state.sbp - awake.state.dbp
    cps, dsbps, dhrs = [], [], []
    for rate in (0.5, 1.0, 2.0, 4.0):
        awake.set_drug_rate("phenyl", rate * 70.0)
        advance_time(awake, 360.0, dt=2.0, monitors=False)
        cps.append(awake.pk["phenyl"].state.c1)
        dsbps.append(awake.state.sbp - sbp0)
        dhrs.append(awake.state.hr - hr0)
    assert 3.0 < cps[0] < 7.0 and 45.0 < cps[-1] < 85.0
    assert dsbps[0] < 10.0 and 35.0 < dsbps[-1] < 65.0
    assert all(a < b for a, b in itertools.pairwise(dsbps))
    assert all(a > b for a, b in itertools.pairwise(dhrs))
    assert (awake.state.sbp - awake.state.dbp) > pp0 * 1.25


@pytest.mark.clinical
def test_vallee_2017_resuscitated_vasopressor_stiffening_and_output(engine_factory, advance_time):
    """Vallée 2017 (n=47 fluid-resuscitated neurosurgery TIVA, 50 mcg PE vs 5 mcg NE):
    both boluses widen arterial pulse pressure, while PE lowers SV and CO more than NE."""
    v_base = engine_factory(
        config=SimulationConfig(
            mode="steady_state", maint_type="tiva", dt=1.0, rng_seed=1,
            tci_enabled=True, maintenance_fluid_ml_hr=0.0,
        ),
        start=True, age=53, weight=73, height=170, sex="male", baseline_map=92, baseline_hr=68,
    )
    v_base.set_drug_target("propofol", 3.5)
    v_base.set_drug_target("remi", 4.0)
    v_base.give_albumin(500.0)
    advance_time(v_base, 300.0, dt=1.0, monitors=False)
    vallee = {}
    for arm, dose in (("phenyl", 50.0), ("nore", 5.0)):
        eng = copy.deepcopy(v_base)
        m0, co0, sv0 = eng.state.map, eng.state.co, eng.state.sv
        pp0 = eng.state.sbp - eng.state.dbp
        eng.give_drug_bolus(arm, dose)
        best = (m0, co0, sv0, pp0)
        for _ in range(180):
            advance_time(eng, 1.0, dt=1.0, monitors=False)
            if eng.state.map > best[0]:
                best = (eng.state.map, eng.state.co, eng.state.sv, eng.state.sbp - eng.state.dbp)
        vallee[arm] = (best[0] - m0, best[1] / co0 - 1.0, best[2] / sv0 - 1.0, best[3] / pp0 - 1.0)
    assert vallee["phenyl"][0] > 3.0 and vallee["nore"][0] > 2.0
    assert vallee["phenyl"][3] > vallee["nore"][3] > 0.02
    assert vallee["phenyl"][1] < vallee["nore"][1]
    assert vallee["phenyl"][2] < vallee["nore"][2]


@pytest.mark.clinical
def test_maas_2013_norepinephrine_preload_dependence(engine_factory, advance_time):
    """Maas 2013 (postoperative cardiac surgery): norepinephrine infusion raises CO
    in preload-dependent patients and lowers CO in preload-independent patients."""
    base = engine_factory(
        config=SimulationConfig(
            mode="steady_state", maint_type="tiva", dt=2.0, rng_seed=1,
            tci_enabled=True, maintenance_fluid_ml_hr=0.0,
        ),
        start=True, age=65, weight=80, height=175, sex="male",
    )
    base.set_drug_target("propofol", 2.5)
    base.set_drug_target("remi", 2.0)
    maas_dco = {}
    for preload_ml, label in ((0.0, "dep"), (700.0, "indep")):
        eng = copy.deepcopy(base)
        if preload_ml > 0.0:
            eng.give_albumin(preload_ml)
        else:
            eng.hemo.add_volume(-0.08 * eng.hemo.blood_volume)
        advance_time(eng, 300.0, dt=2.0, monitors=False)
        co0 = eng.state.co
        eng.set_drug_rate("nore", 0.04 * 80.0)
        advance_time(eng, 300.0, dt=2.0, monitors=False)
        maas_dco[label] = eng.state.co / co0 - 1.0
    assert maas_dco["dep"] > 0.05
    assert maas_dco["indep"] < -0.01


@pytest.mark.clinical
def test_poterman_2015_and_de_keijzer_2026_vasopressor_preload_reserve(engine_factory, advance_time):
    """Preload-dependent norepinephrine response: unpreloaded hypotensive TIVA (de Keijzer 2026)
    shows stronger CO restoration than colloid-preloaded TIVA (Poterman 2015), where SVR rises
    more prominently and HR slows slightly."""
    base = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", dt=1.0, rng_seed=1),
        start=True, age=44.0, weight=79.0, height=176.0, sex="male",
    )

    def _run_ne(*, preload_ml: float) -> tuple[float, float, float, float]:
        eng = copy.deepcopy(base)
        if preload_ml > 0.0:
            eng.give_albumin(preload_ml)
        advance_time(eng, 900.0, dt=5.0, monitors=False)
        b_map, b_hr, b_co, b_svr = eng.state.map, eng.state.hr, eng.state.co, eng.state.svr
        eng.set_drug_rate("nore", 0.05 * 79.0)
        advance_time(eng, 600.0, dt=5.0, monitors=False)
        return eng.state.map - b_map, eng.state.hr - b_hr, eng.state.co - b_co, eng.state.svr / b_svr

    u_dmap, _u_dhr, u_dco, _u_svr = _run_ne(preload_ml=0.0)
    p_dmap, p_dhr, p_dco, p_svr = _run_ne(preload_ml=500.0)
    assert u_dmap > 8.0 and p_dmap > 8.0
    assert u_dco > p_dco + 0.10
    assert p_dhr <= 1.0
    assert p_svr > 1.12


@pytest.mark.clinical
def test_ko_2020_phenylephrine_infusion_and_bolus_potency_parity(engine_factory, advance_time):
    """Ko 2020 (sevoflurane-remifentanil 0.5 vs 1.0 mcg/kg/min PE over 5 min: +9.2 vs
    +21.7 mmHg MAP) and Ngan Kee 2017 spinal relative bolus potency (~13:1: 8 mcg NE ~ 100 mcg PE)."""
    ko_base = engine_factory(
        config=SimulationConfig(
            mode="steady_state", maint_type="balanced", dt=2.0, rng_seed=1,
            maintenance_fluid_ml_hr=0.0,
        ),
        start=True, age=56, weight=64, height=162, sex="female",
    )
    ko_base.set_vaporizer(1.8)
    ko_base.set_drug_rate("remi", 0.1)
    advance_time(ko_base, 600.0, dt=2.0, monitors=False)
    ko_dmap = {}
    for rate in (0.5, 1.0):
        eng = copy.deepcopy(ko_base)
        m0 = eng.state.map
        eng.set_drug_rate("phenyl", rate * 64.0)
        advance_time(eng, 300.0, dt=2.0, monitors=False)
        ko_dmap[rate] = eng.state.map - m0
    assert 5.0 <= ko_dmap[0.5] <= 14.0
    assert 14.0 <= ko_dmap[1.0] <= 28.0
    assert ko_dmap[1.0] > 1.8 * ko_dmap[0.5]

    pot_base = engine_factory(
        config=SimulationConfig(
            mode="steady_state", maint_type="tiva", dt=2.0, rng_seed=1,
            tci_enabled=True, maintenance_fluid_ml_hr=0.0,
        ),
        start=True, age=55, weight=65, height=165, sex="male",
    )
    pot_base.set_drug_target("propofol", 3.0)
    pot_base.set_drug_target("remi", 3.0)
    advance_time(pot_base, 300.0, dt=2.0, monitors=False)
    bol_dmap = {}
    for drug, dose in (("nore", 8.0), ("phenyl", 100.0)):
        eng = copy.deepcopy(pot_base)
        m0 = eng.state.map
        eng.give_drug_bolus(drug, dose)
        pk_map = m0
        for _ in range(90):
            advance_time(eng, 2.0, dt=2.0, monitors=False)
            pk_map = max(pk_map, eng.state.map)
        bol_dmap[drug] = pk_map - m0
    assert 0.65 <= bol_dmap["phenyl"] / bol_dmap["nore"] <= 1.55


@pytest.mark.invariant
def test_phenylephrine_plus_norepinephrine_remains_monotonic_in_sepsis(engine_factory, advance_time):
    """Adding phenylephrine on top of high-dose norepinephrine in septic shock does not lower MAP."""
    base = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=31, maintenance_fluid_ml_hr=0.0),
        start=True,
    )
    base.start_sepsis()
    base.sepsis.severity = 0.9
    base.set_drug_rate("nore", 25.0)
    advance_time(base, 180.0, dt=1.0, monitors=False)
    ne_only = copy.deepcopy(base)
    ne_plus_pe = copy.deepcopy(base)
    ne_plus_pe.set_drug_rate("phenyl", 80.0)
    advance_time(ne_only, 120.0, dt=1.0, monitors=False)
    advance_time(ne_plus_pe, 120.0, dt=1.0, monitors=False)
    assert ne_plus_pe.state.map >= ne_only.state.map - 0.5
    assert ne_plus_pe.state.svr > ne_only.state.svr


@pytest.mark.invariant
def test_norepinephrine_endogenous_level_invariant_in_deep_hypothermia():
    """Endogenous norepinephrine remains invariant during deep hypothermia without an artificial surge."""
    p = Patient(age=55, weight=75, height=175, sex="male")
    nore = NorepinephrinePK(p)
    base_ne = nore.state.c1
    nore.update_hemodynamics(1.0, 1.0, 1.0, temp_c=20.0)
    for _ in range(600):
        nore.step(1.0, 0.0)
    assert nore.state.c1 == pytest.approx(base_ne, rel=0.03)


@pytest.mark.clinical
def test_kalmar_2018_and_poterman_2015_vasopressor_preload_and_afterload(engine_factory, advance_time):
    """Kalmar 2018 (n=18, preload-dependent methylatropine-pretreated [replayed with atropine] TIVA + epidural, 2 mcg/kg phenylephrine):
    raised MAP +34 mmHg, CO +26%, SV +28%, SVR +37% with flat HR.
    Poterman 2015 (n=57, propofol Ce 2.5 + remi Ce 8): phenylephrine 100 mcg + 0.49 mcg/kg/min and
    norepinephrine 10 mcg + 0.05 mcg/kg/min both restored MAP (+13 mmHg) via increased SVR."""
    # Kalmar 2018: pre-incision preload-dependent, vagolytically blocked patient given 2 mcg/kg phenylephrine.
    kal = engine_factory(
        config=SimulationConfig(
            mode="awake", dt=1.0, rng_seed=1, tci_enabled=True, maintenance_fluid_ml_hr=0.0,
        ),
        start=True, age=62.0, weight=74.0, height=172.0, sex="male",
    )
    kal.set_airway_mode("ETT")
    kal.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    kal.set_vent_power(True)
    kal.set_fgf(2.0, 2.0, 0.0)
    kal.set_drug_target("propofol", 3.0)
    kal.set_drug_target("remi", 4.0)
    kal.give_epidural_bolus("bupivacaine", 10.0, 0.5)
    kal.hemo.add_volume(-650.0)  # Fasted/bowel-prep preload dependence before surgical incision
    kal.give_drug_bolus("atropine", 0.5)  # Prophylactic vagolytic (methylatropine 0.5 mg)
    advance_time(kal, 900.0, dt=1.0, monitors=False)
    m0, hr0, co0, sv0, svr0 = kal.state.map, kal.state.hr, kal.state.co, kal.state.sv, kal.state.svr
    kal.give_drug_bolus("phenyl", 2.0 * 74.0)
    peak_map, peak_co, peak_sv, peak_svr, min_hr = m0, co0, sv0, svr0, hr0
    for _ in range(300):
        advance_time(kal, 1.0, dt=1.0, monitors=False)
        peak_map = max(peak_map, kal.state.map)
        peak_co = max(peak_co, kal.state.co)
        peak_sv = max(peak_sv, kal.state.sv)
        peak_svr = max(peak_svr, kal.state.svr)
        min_hr = min(min_hr, kal.state.hr)
    assert 20.0 <= peak_map - m0 <= 65.0
    assert (peak_co - co0) / co0 >= 0.12
    assert (peak_sv - sv0) / sv0 >= 0.12
    assert (peak_svr - svr0) / svr0 >= 0.20
    assert hr0 - min_hr <= 8.0

    # Poterman 2015: phenylephrine vs norepinephrine infusion under propofol/remifentanil.
    pot_base = engine_factory(
        config=SimulationConfig(
            mode="steady_state", maint_type="tiva", dt=1.0, rng_seed=1,
            tci_enabled=True, maintenance_fluid_ml_hr=0.0,
        ),
        start=True, age=58.0, weight=81.0, height=175.0, sex="male",
    )
    pot_base.set_drug_target("propofol", 2.5)
    pot_base.set_drug_target("remi", 8.0)
    advance_time(pot_base, 300.0, dt=1.0, monitors=False)
    pot_results = {}
    for arm in ("phenyl", "nore"):
        eng = copy.deepcopy(pot_base)
        pm0, phr0, psvr0 = eng.state.map, eng.state.hr, eng.state.svr
        if arm == "phenyl":
            eng.give_drug_bolus("phenyl", 100.0)
            eng.set_drug_rate("phenyl", 0.49 * 81.0)
        else:
            eng.give_drug_bolus("nore", 10.0)
            eng.set_drug_rate("nore", 0.05 * 81.0)
        advance_time(eng, 240.0, dt=1.0, monitors=False)
        pot_results[arm] = (eng.state.map - pm0, eng.state.hr - phr0, eng.state.svr / psvr0)

    assert pot_results["phenyl"][0] >= 8.0 and pot_results["phenyl"][2] > 1.15
    assert pot_results["nore"][0] >= 8.0 and pot_results["nore"][2] > 1.04
    assert pot_results["phenyl"][1] < pot_results["nore"][1]


@pytest.mark.clinical
def test_epinephrine_bolus_under_tiva(engine_factory, advance_time):
    """A 10 mcg epinephrine bolus under steady-state TIVA raises HR 20-40 bpm and SBP 30-50 mmHg."""
    engine = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=3), start=True)
    base_sbp, base_hr = engine.state.sbp, engine.state.hr
    engine.give_drug_bolus("epi", 10.0)
    sbp, hr = [], []
    for _ in range(180):
        advance_time(engine, 1.0, dt=1.0, monitors=False)
        sbp.append(engine.state.sbp)
        hr.append(engine.state.hr)
    assert 20.0 <= max(hr) - base_hr <= 40.0
    assert 30.0 <= max(sbp) - base_sbp <= 50.0


@pytest.mark.clinical
def test_stacked_catecholamines_saturate_beta1_preserve_beta2_and_cap_total_pressor_svr(
    engine_factory, advance_time,
):
    """Stacked catecholamines saturate shared beta-1 inotropy/chronotropy (Levy 1997),
    keep dobutamine beta-2 dilation outside alpha-1 saturation, leave septic-shock
    vasopressin rescue uncompressed (Tsuneyoshi 2001; Patel 2002), and cap extreme
    multi-pressor SVR smoothly."""
    from anasim.physiology.hemo_drugs import (
        combine_positive_gains,
        combine_saturating_factors,
        combine_saturating_gains,
        saturate_total_pressor_svr,
    )

    assert combine_positive_gains((25.0, 0.0, 0.0), 2.0) == pytest.approx(25.0)
    assert combine_saturating_gains((25.0, 0.0, 0.0), 30.0) == pytest.approx(25.0)
    assert combine_saturating_factors((1.45, 1.0, 1.0), 0.28) == pytest.approx(1.45)
    assert 1.45 < combine_saturating_factors((1.45, 1.25), 0.28) < 1.45 * 1.25
    assert saturate_total_pressor_svr(2.9) == pytest.approx(2.9)
    assert 3.10 < saturate_total_pressor_svr(4.5) < saturate_total_pressor_svr(7.0) < 4.30

    base = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True, age=40, weight=70.0, height=170.0, sex="male",
    )
    advance_time(base, 120.0, dt=2.0, monitors=False)

    def _run_rates(template, rates):
        eng = copy.deepcopy(template)
        for key, rate in rates.items():
            eng.set_drug_rate(key, rate)
        advance_time(eng, 600.0, dt=5.0, monitors=False)
        return eng

    epi = _run_rates(base, {"epi": 7.0})
    epi_dobu = _run_rates(base, {"epi": 7.0, "dobu": 10.0})
    assert epi_dobu.state.co > epi.state.co
    assert epi_dobu.state.co < 10.6
    assert epi_dobu.hemo.vasopressor_sv_factor < 1.70

    ne = _run_rates(base, {"nore": 14.0})
    ne_dobu = _run_rates(base, {"nore": 14.0, "dobu": 5.0})
    assert ne_dobu.state.svr < ne.state.svr - 1.5
    assert ne_dobu.state.co > ne.state.co + 0.25
    assert ne_dobu.state.sv < 120.0

    quad = _run_rates(base, {"nore": 20.0, "phenyl": 150.0, "epi": 14.0, "vaso": 0.04})
    assert 140.0 < quad.state.map < 245.0

    # Septic shock: vasopressin preserves strong V1 SVR/MAP rescue on top of NE (Tsuneyoshi 2001).
    sep = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", maintenance_fluid_ml_hr=0.0, rng_seed=2),
        start=True, age=55, weight=70.0, height=170.0, sex="male",
    )
    sep.start_sepsis()
    sep.sepsis.severity = 0.85
    advance_time(sep, 180.0, dt=2.0, monitors=False)
    sep_ne = _run_rates(sep, {"nore": 0.25 * 70.0})
    sep_ne_vaso = _run_rates(sep, {"nore": 0.25 * 70.0, "vaso": 0.04})
    assert sep_ne_vaso.state.map > sep_ne.state.map + 15.0
    assert sep_ne_vaso.state.svr > sep_ne.state.svr * 1.25
