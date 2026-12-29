"""Fentanyl, midazolam, etomidate, ketamine, lidocaine, magnesium sulfate, and remimazolam through the engine; docstrings cite each bound."""

import copy
from typing import Any

import pytest

from anasim.core.projection import PROPOFOL_LOC_TRANSFER, hypnotic_equivalent
from anasim.core.state import SimulationConfig
from anasim.core.tci import TCIController
from anasim.patient.patient import Patient
from anasim.patient.pd.anesthesia import (
    ClinicalResponseModel,
    midazolam_loss_of_response,
)
from anasim.patient.pk_models import (
    ANESTHETIZED_OUTPUT,
    EsmololPK,
    EtomidatePK,
    FentanylPK,
    KetaminePK,
    LabetalolPK,
    MidazolamPK,
    PropofolPKEleveld,
)
from anasim.physiology.hemo_config import HemodynamicConfig
from anasim.physiology.hemodynamics import HemodynamicModel


def _awake(engine_factory, advance_time, **patient):
    engine = engine_factory(config=SimulationConfig(mode="awake", rng_seed=3), start=True, **patient)
    engine.set_airway_mode("Mask")
    engine.set_fgf(8.0, 0.0)
    advance_time(engine, 30, monitors=False)
    return engine


def _measure_intubation_peak(engine, advance_time):
    base_hr, base_map, tolerance = engine.state.hr, engine.state.map, engine.state.tol
    engine.start_disturbance("stim_intubation_pulse")
    peak_hr, peak_map = base_hr, base_map
    for _ in range(120):
        advance_time(engine, 0.5, dt=0.5, monitors=False)
        peak_hr = max(peak_hr, engine.state.hr)
        peak_map = max(peak_map, engine.state.map)
    return peak_hr - base_hr, peak_map - base_map, tolerance


@pytest.mark.clinical
def test_ketamine_induction_keeps_breathing_and_raises_pressure(engine_factory, advance_time):
    """Tweed 1972: without atropine, 2 mg/kg raised HR 33%, cardiac index 29%,
    and aortic pressure 28%, with SVR unchanged. Idvall 1979: patients woke at
    0.64 mcg/mL. Bourke 1987: 3 mg/kg shifted the CO2 response 2 mmHg. In
    AnaSim, ketamine preserves pharyngeal tone and BIS.
    """
    engine = _awake(engine_factory, advance_time)
    base_map, base_hr, base_co, base_svr = engine.state.map, engine.state.hr, engine.state.co, engine.state.svr
    base_mv = engine.state.mv

    engine.give_drug_bolus("ketamine", 2.0 * engine.patient.weight)
    advance_time(engine, 60, monitors=False)
    assert engine.state.loc > 0.9
    advance_time(engine, 120, monitors=False)
    assert 1.15 * base_map < engine.state.map < 1.4 * base_map
    assert 1.2 * base_hr < engine.state.hr < 1.45 * base_hr
    assert 1.15 * base_co < engine.state.co < 1.45 * base_co
    assert abs(engine.state.svr / base_svr - 1.0) < 0.1
    assert engine.state.mv > 0.85 * base_mv
    assert engine.state.airway_obstruction < 0.05
    assert engine.state.bis > 90.0
    assert engine.state.tol >= 0.45

    for _ in range(15 * 60):
        advance_time(engine, 2.0, dt=2.0, monitors=False)
        if engine.state.loc < 0.5:
            break
    assert 0.5 < engine.state.ketamine_ce < 0.8


@pytest.mark.clinical
def test_ketamine_nitrous_maintenance_settles_to_baseline(engine_factory, advance_time):
    """Idvall 1979, simplified: pressure rises with 65% N2O and settles as the
    infusion falls. The study's titrated infusions and premedication are not replayed.
    """
    engine = _awake(engine_factory, advance_time, age=67, weight=66)
    base_map, base_hr, base_co = engine.state.map, engine.state.hr, engine.state.co
    engine.give_drug_bolus("ketamine", 2.0 * engine.patient.weight)
    engine.give_drug_bolus("roc", 0.6 * engine.patient.weight)
    engine.set_drug_rate("roc", 10.0)
    engine.set_airway_mode("ETT")
    engine.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    engine.set_vent_power(True)
    engine.set_fgf(1.0, 0.0, n2o_l_min=2.0)
    engine.set_drug_rate("ketamine", 0.058 * 60.0)  # 58 mcg/kg/min
    peak_map = 0.0
    for _ in range(300):
        advance_time(engine, 2.0, dt=2.0, monitors=False)
        peak_map = max(peak_map, engine.state.map)
    assert peak_map > 1.12 * base_map

    engine.set_drug_rate("ketamine", 0.030 * 60.0)
    # Advance the steady maintenance PK directly for 45 min, then settle the full engine for 5 min.
    ket_pk = engine.pk["ketamine"]
    ket_rate = engine.infusion_rates["ketamine"]
    for _ in range(45 * 6):
        ket_pk.step(10.0, ket_rate)
    advance_time(engine, 5 * 60.0, dt=5.0, monitors=False)
    assert abs(engine.state.map / base_map - 1.0) < 0.10
    assert abs(engine.state.hr / base_hr - 1.0) < 0.10
    assert engine.state.co < 1.03 * base_co


@pytest.mark.clinical
def test_ketamine_with_atropine_and_nitrous_uses_premedicated_hr_baseline(engine_factory, advance_time):
    """Idvall 1979: after atropine 0.5 mg IM, ketamine 2 mg/kg over 1 min and
    65% N2O, HR peaked 19% above the postpremedication baseline within 10 min,
    with wide variability. IV atropine 30 min earlier stands in for IM
    premedication; the infusion is the reported first-30-min mean.
    """
    engine = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=3), start=True, age=67, weight=66.5,
    )
    engine.set_airway_mode("ETT")
    engine.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    engine.set_vent_power(True)
    engine.set_fgf(4.0, 0.0)
    unpremedicated_hr = engine.state.hr
    engine.give_drug_bolus("atropine", 0.5)
    for _ in range(28):
        engine.pk["atropine"].step(60.0, 0.0)
    advance_time(engine, 120, dt=2.0, monitors=False)
    premedicated_hr = engine.state.hr
    assert premedicated_hr > unpremedicated_hr + 10.0

    engine.set_drug_rate("ketamine", 2.0 * 60.0)
    trace = []
    for second in range(600):
        if second == 60:
            engine.set_drug_rate("ketamine", 0.058 * 60.0)
            engine.set_fgf(2.1, 0.0, n2o_l_min=3.9)
        advance_time(engine, 1.0, dt=1.0, monitors=False)
        trace.append(engine.state.hr)
    peak_hr = max(trace)
    peak_time = trace.index(peak_hr) + 1
    assert 1.05 < peak_hr / premedicated_hr < 1.40
    assert 60 < peak_time < 600
    assert engine.state.mac_n2o > 0.4  # N2O has reached the alveoli.


@pytest.mark.clinical
def test_bovill_ketamine_hr_and_map_rises_after_iv_atropine(engine_factory, advance_time):
    """Bovill and Dundee 1972 Table 1 and Fig. 1 (mean ± SEM): ketamine 2 mg/kg over 30 s
    added 17 ± 2.5 bpm and 27 ± 1.7 mmHg peak (21 mmHg on the minute-mean curve)
    without premedication, and 18 ± 4.7 bpm and 19 ± 2.1 mmHg above
    pre-ketamine (25 ± 2.0 mmHg above rest) after 2 mg IV atropine. Atropine
    raised HR from 90 to 149 bpm and MAP from 92 to 98 mmHg before ketamine.

    Doses and timing match; the paper gives no ages or weights for its fit young
    women, so assume 30 years, 60 kg, and 165 cm.
    """
    dt = 1.0
    hr_rises = []
    map_rises = []
    for atropine in (0.0, 2.0):
        engine = engine_factory(
            config=SimulationConfig(mode="awake", rng_seed=3), start=True,
            age=30, weight=60, height=165, sex="female",
            baseline_hr=90 if atropine else 95, baseline_map=92 if atropine else 95,
        )
        engine.set_airway_mode("Mask")
        engine.set_fgf(8.0, 0.0)
        advance_time(engine, 60, dt, monitors=False)
        resting_hr, resting_map = engine.state.hr, engine.state.map
        # Supplement over 5 min, then 2 min before ketamine.
        if atropine > 0.0:
            for _ in range(round(300 / dt)):
                engine.give_drug_bolus("atropine", atropine * dt / 300.0)
                advance_time(engine, dt, dt=dt, monitors=False)
        else:
            advance_time(engine, 300.0, dt=5.0, monitors=False)
        advance_time(engine, 120, dt, monitors=False)
        before_hr, before_map = engine.state.hr, engine.state.map
        if atropine:
            assert 45.0 < before_hr - resting_hr < 70.0
            assert 1.0 < before_map - resting_map < 10.0
        engine.set_drug_rate("ketamine", 2.0 * 120.0)
        readings = []
        for index in range(round(420 / dt)):
            if index == round(30 / dt):
                engine.set_drug_rate("ketamine", 0.0)
            advance_time(engine, dt, dt=dt, monitors=False)
            if (index + 1) % round(60 / dt) == 0:
                readings.append((engine.state.hr, engine.state.map))
        peak_hr = max(hr for hr, _ in readings)
        peak_map = max(map_value for _, map_value in readings)
        peak_minute = max(range(len(readings)), key=lambda index: readings[index][0]) + 1
        hr_rise = peak_hr - before_hr
        map_rise = peak_map - before_map
        assert hr_rise == pytest.approx(18.0 if atropine else 17.0, abs=6.0)
        assert peak_minute <= 3
        if atropine:
            assert 15.0 < map_rise < 27.0
            assert 20.0 < peak_map - resting_map < 32.0
        else:
            assert 19.0 < map_rise < 31.0
        hr_rises.append(hr_rise)
        map_rises.append(map_rise)
    assert abs(hr_rises[1] - hr_rises[0]) < 8.0
    assert map_rises[1] < map_rises[0]


@pytest.mark.clinical
def test_ketamine_pressor_response_persists_during_pacing_and_beta_block_until_alpha_blocked(
    engine_factory, advance_time, monkeypatch,
):
    """Tweed 1972 Table 3: right atrial pacing at 1.5x resting HR (n=6 vs n=3
    unpaced) lowered SVI 29% and SVR 16% with a 5.5 mmHg pressure rise, and
    ketamine 2 mg/kg over 1 min then raised CI 26-34% and aortic pressure
    17-24.5 mmHg (SVR +19-32%, NS). Bovill and Dundee 1972 and Bålfors 1983: beta blockade
    leaves a substantial pressor response, whereas droperidol (modeled here via
    alpha-adrenergic blockade) attenuates it.
    """
    paced = _awake(
        engine_factory, advance_time,
        age=39, weight=72.3, height=172, sex="male", baseline_hr=73.5, baseline_map=89.0,
    )
    unpaced_sv, unpaced_svr, unpaced_map = paced.state.sv, paced.state.svr, paced.state.map
    # Fixed-rate right atrial pacing at 1.5x resting HR (110 bpm).
    monkeypatch.setattr(paced.hemo, "_rhythm_rate", lambda _: 110.0)
    paced.hemo.invalidate_state_cache()
    advance_time(paced, 240, dt=2.0, monitors=False)
    ctrl_co, ctrl_svr, ctrl_map = paced.state.co, paced.state.svr, paced.state.map
    assert 0.65 * unpaced_sv < paced.state.sv < 0.88 * unpaced_sv
    assert 0.75 * unpaced_svr < ctrl_svr < 0.90 * unpaced_svr
    assert 0.0 < ctrl_map - unpaced_map < 8.0

    for _ in range(60):
        paced.give_drug_bolus("ketamine", 2.0 * paced.patient.weight / 60.0)
        advance_time(paced, 1.0, dt=1.0, monitors=False)
    traces = []
    for _ in range(300):
        advance_time(paced, 1.0, dt=1.0, monitors=False)
        traces.append((paced.state.co, paced.state.svr, paced.state.map))
    peak_co, _, peak_map = max(traces, key=lambda row: row[2])
    assert max(svr for _, svr, _ in traces[:90]) > 1.10 * ctrl_svr
    assert peak_co > 1.10 * ctrl_co
    assert 15.0 < peak_map - ctrl_map < 30.0

    early_map_rises = {}
    pt_bovill = Patient(age=30, weight=60, height=165, sex="female", baseline_hr=95, baseline_map=95)
    for arm in ("none", "esmolol", "labetalol"):
        hemo = HemodynamicModel(pt_bovill)
        ket_pk = KetaminePK(pt_bovill)
        esm_pk = EsmololPK(pt_bovill)
        lab_pk = LabetalolPK(pt_bovill)
        base_bv = hemo.blood_volume_0
        base_co = hemo.base_co_l_min / hemo.failure.output_factor
        state = hemo.state
        for _ in range(300):
            esm_rate = 80.0 * 60.0 / 60000.0 if arm == "esmolol" else 0.0
            if arm == "labetalol":
                lab_pk.state.c1 += (40.0 * 1000.0 / 300.0) / lab_pk.v1
            lab_pk.update_hemodynamics(1.0, state.co / base_co, hemo.renal_perfusion)
            ce_esm = esm_pk.step(1.0, esm_rate).ce
            ce_lab = lab_pk.step(1.0, 0.0).ce
            state = hemo.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_esmolol=ce_esm, ce_labetalol=ce_lab)
        for _ in range(120):
            lab_pk.update_hemodynamics(1.0, state.co / base_co, hemo.renal_perfusion)
            ce_esm = esm_pk.step(1.0, 80.0 * 60.0 / 60000.0 if arm == "esmolol" else 0.0).ce
            ce_lab = lab_pk.step(1.0, 0.0).ce
            state = hemo.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, ce_esmolol=ce_esm, ce_labetalol=ce_lab)
        before_map = state.map
        peaks = []
        for idx in range(180):
            ket_rate = 2.0 * 60.0 / 30.0 if idx < 30 else 0.0
            ket_pk.update_hemodynamics(hemo.blood_volume / base_bv, state.co / base_co, hemo.renal_perfusion)
            lab_pk.update_hemodynamics(hemo.blood_volume / base_bv, state.co / base_co, hemo.renal_perfusion)
            ket_pk.step(1.0, ket_rate)
            ce_esm = esm_pk.step(1.0, 80.0 * 60.0 / 60000.0 if arm == "esmolol" else 0.0).ce
            ce_lab = lab_pk.step(1.0, 0.0).ce
            state = hemo.step(
                1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0,
                ce_esmolol=ce_esm, ce_labetalol=ce_lab,
                ce_ketamine=ket_pk.state.ce_cv, ce_ketamine_hr=ket_pk.state.ce_hr,
            )
            peaks.append(state.map)
        early_map_rises[arm] = max(peaks) - before_map
    assert early_map_rises["esmolol"] > 14.0
    assert early_map_rises["labetalol"] < 0.45 * early_map_rises["none"]


@pytest.mark.clinical
def test_midazolam_sedates_more_with_age_and_potentiates_propofol(engine_factory, advance_time):
    """Albrecht 1999: elderly volunteers needed half the young EC50. Short 1992:
    midazolam lowered the propofol ED50 for anesthesia by 52%.
    """
    engine = _awake(engine_factory, advance_time)
    engine.give_drug_bolus("midazolam", 2.0)
    advance_time(engine, 180, dt=2.0, monitors=False)
    assert engine.state.midazolam_ce > 20.0
    assert engine.state.loc < 0.05
    assert engine.state.bis > 85.0

    peak_loc = {}
    for age in (26, 70):
        pt = Patient(age=age)
        mid_pk = MidazolamPK(pt)
        crm = ClinicalResponseModel(age=age)
        mid_c50 = midazolam_loss_of_response(age)
        mid_pk.state.c1 += 0.1 * pt.weight * 1000.0 / mid_pk.v1
        peaks = []
        for _ in range(900):
            ce = mid_pk.step(1.0, 0.0).ce
            hyp = hypnotic_equivalent(0.0, 0.0, ce, mid_c50, crm.age_factor)
            peaks.append(crm.loss_of_response(hyp, 0.0))
        peak_loc[age] = max(peaks)
    assert peak_loc[70] > 2.0 * peak_loc[26]

    # Probe near the LOC transition; 70 and 140 mg both saturate the clinical
    # response and cannot distinguish the interaction.
    def _induction_loc(midazolam_mg: float, propofol_mg: float) -> float:
        pt = Patient()
        prop_pk = PropofolPKEleveld(pt)
        mid_pk = MidazolamPK(pt)
        crm = ClinicalResponseModel(age=pt.age)
        mid_c50 = midazolam_loss_of_response(pt.age)
        if midazolam_mg > 0.0:
            mid_pk.state.c1 += midazolam_mg * 1000.0 / mid_pk.v1
            for _ in range(180):
                prop_cp, mid_cp = prop_pk.state.c1, mid_pk.state.c1
                prop_pk.update_midazolam(mid_cp)
                mid_pk.update_propofol(prop_cp)
                prop_pk.step(1.0, 0.0)
                mid_pk.step(1.0, 0.0)
        prop_pk.state.c1 += propofol_mg / prop_pk.v1
        for _ in range(90):
            prop_cp, mid_cp = prop_pk.state.c1, mid_pk.state.c1
            prop_pk.update_midazolam(mid_cp)
            mid_pk.update_propofol(prop_cp)
            prop_pk.step(1.0, 0.0)
            mid_pk.step(1.0, 0.0)
        hyp = hypnotic_equivalent(
            PROPOFOL_LOC_TRANSFER * prop_pk.state.ce_response, 0.0, mid_pk.state.ce, mid_c50, crm.age_factor
        )
        return crm.loss_of_response(hyp, 0.0)

    half_loc = _induction_loc(0.0, 25.0)
    with_midaz_loc = _induction_loc(2.0, 25.0)
    full_loc = _induction_loc(0.0, 50.0)
    assert half_loc < 0.4
    assert with_midaz_loc > full_loc


@pytest.mark.clinical
def test_fentanyl_depresses_breathing_and_accumulates(engine_factory, advance_time, measure_decay):
    """Fentanyl acts as 0.82 times its concentration of remifentanil (isoflurane
    MAC reduction: McEwan 1993; Lang 1996). Hughes 1992: the half-time after an
    infusion depends on its duration.
    """
    engine = _awake(engine_factory, advance_time)
    engine.set_fgf(0.0, 8.0)
    base_paco2 = engine.state.pa_co2
    base_rr = engine.resp.state.rr
    engine.give_drug_bolus("fentanyl", 100.0)
    advance_time(engine, 300, monitors=False)
    # Tissue uptake buffers the CO2 rise; both PaCO2 elevation and RR drop reflect drug depression.
    assert engine.state.pa_co2 > base_paco2 + 3.0
    assert engine.resp.state.rr < 0.85 * base_rr

    engine = engine_factory(config=SimulationConfig(mode="awake", tci_enabled=True, rng_seed=3), start=True)
    engine.enable_tci("fentanyl", 2.0)
    advance_time(engine, 15 * 60, dt=2.0, monitors=False)
    assert engine.prediction_model("fentanyl").state.ce == pytest.approx(2.0, rel=0.03)
    short_half_time = measure_decay(engine.prediction_model("fentanyl"), max_seconds=7200)

    # Keep the short pump history in the engine. The three-hour accumulation
    # comparison only needs PK; long full-engine stability has its own test.
    pk = FentanylPK(engine.patient)
    pk.update_hemodynamics(1.0, ANESTHETIZED_OUTPUT)
    tci = TCIController(pk, max_rate=1000.0 / 60.0, sampling_time=1.0)
    for _ in range(180 * 60):
        pk.step(1.0, tci.step(2.0))
    assert pk.state.ce == pytest.approx(2.0, rel=0.03)
    long_half_time = measure_decay(pk, max_seconds=7200)
    assert long_half_time > 3.0 * short_half_time
    assert long_half_time > 60.0


@pytest.mark.clinical
def test_fentanyl_blunts_the_intubation_response_more_than_lidocaine(engine_factory, advance_time):
    """Ebert 1992: without opioid, intubation after propofol raised HR 36 bpm and
    MAP 35 mmHg. Qin 2025 (18 trials): lidocaine 1-2 mg/kg lowered the MAP rise at
    intubation by 3.85 mmHg (95% CI 1.09-6.61), with no significant HR effect in
    Western trials; Wilson 1991 found HR rose 21-26% with or without it. Okuda
    1990: intubation 30 s after lidocaine raised MAP and HR, unlike at 1-3 min.
    """
    base = _awake(engine_factory, advance_time)
    fent = copy.deepcopy(base)
    fent.give_drug_bolus("fentanyl", 140.0)
    advance_time(base, 90, dt=2.0, monitors=False)
    advance_time(fent, 90, dt=2.0, monitors=False)

    lido = copy.deepcopy(base)
    lido.give_drug_bolus("lidocaine", 105.0)
    for eng in (base, fent, lido):
        eng.give_drug_bolus("propofol", 140.0)
        advance_time(eng, 90, dt=1.0, monitors=False)
        eng.give_drug_bolus("roc", 0.6 * eng.patient.weight)
        advance_time(eng, 90, dt=1.0, monitors=False)
        eng.set_airway_mode("ETT")
        eng.set_vent_power(True)

    rushed = copy.deepcopy(base)
    rushed.give_drug_bolus("lidocaine", 105.0)
    for eng in (base, fent, lido, rushed):
        advance_time(eng, 30, dt=1.0, monitors=False)

    hr_alone, map_alone, tol_alone = _measure_intubation_peak(base, advance_time)
    assert 28.0 < hr_alone < 45.0
    assert 28.0 < map_alone < 45.0
    hr_fentanyl, map_fentanyl, tol_fentanyl = _measure_intubation_peak(fent, advance_time)
    hr_lidocaine, map_lidocaine, _ = _measure_intubation_peak(lido, advance_time)
    _, map_rushed, _ = _measure_intubation_peak(rushed, advance_time)

    assert tol_fentanyl > tol_alone + 0.2
    assert hr_fentanyl < 0.75 * hr_alone
    assert 0.0 < map_fentanyl < map_alone
    assert 1.09 < map_alone - map_lidocaine < 6.61
    assert hr_lidocaine > 0.8 * hr_alone
    # Lidocaine reaches its effect site over minutes, so 30 s gives less blunting.
    assert map_alone - map_rushed < 0.8 * (map_alone - map_lidocaine)
    # Systemic lidocaine also spares volatile MAC tolerance.
    crm = ClinicalResponseModel(40.0)
    assert crm.tolerance(0.0, 0.0, mac_sevo=1.0, ce_lidocaine=4.0) > (
        crm.tolerance(0.0, 0.0, mac_sevo=1.0, ce_lidocaine=0.0) + 0.05
    )


@pytest.mark.clinical
def test_etomidate_induction_is_brief_and_hemodynamically_stable(engine_factory, advance_time):
    """Valk and Struys 2021: 0.3 mg/kg gives 5-10 min of hypnosis with minimal change in
    blood pressure and less ventilatory depression than other hypnotics.
    Arden 1986: a smaller initial volume deepens the effect in the elderly.
    """
    base_awake = _awake(engine_factory, advance_time)
    prop = copy.deepcopy(base_awake)
    etom = base_awake

    etom_base_map = etom.state.map
    etom.give_drug_bolus("etomidate", 0.3 * etom.patient.weight)
    trace = []
    for _ in range(450):
        advance_time(etom, 2.0, dt=2.0, monitors=False)
        trace.append((etom.state.loc, etom.state.map, etom.state.mv))
    assert trace[59][0] > 0.85
    awake_at = 2 * next(idx for idx, (loc, _, _) in enumerate(trace) if idx > 30 and loc < 0.5)
    assert 4 * 60 < awake_at < 10 * 60
    assert min(map_ for _, map_, _ in trace) > 0.95 * etom_base_map

    prop_base = prop.state.map
    prop.give_drug_bolus("propofol", 2.0 * prop.patient.weight)
    propofol_trace = []
    for _ in range(240):
        advance_time(prop, 1.0, dt=1.0, monitors=False)
        propofol_trace.append((prop.state.loc, prop.state.map, prop.state.mv))
    assert min(map_ for _, map_, _ in propofol_trace) / prop_base < min(map_ for _, map_, _ in trace) / etom_base_map
    assert min(mv for _, _, mv in trace) > min(mv for _, _, mv in propofol_trace)

    peak_loc = {}
    for age in (25, 70):
        pt = Patient(age=age)
        pk = EtomidatePK(pt)
        crm = ClinicalResponseModel(age=age)
        pk.state.c1 += 0.2 * pt.weight / pk.v1
        peaks = []
        for _ in range(300):
            ce = pk.step(1.0, 0.0).ce
            hyp = hypnotic_equivalent(0.0, ce, 0.0, 605.0, crm.age_factor)
            peaks.append(crm.loss_of_response(hyp, 0.0))
        peak_loc[age] = max(peaks)
    assert peak_loc[70] > peak_loc[25] + 0.1


@pytest.mark.clinical
def test_ketamine_depresses_catecholamine_depleted_shock(engine_factory, advance_time):
    """Ketamine unmasks direct myocardial depression when sympathetic reserve is exhausted
    in hemorrhagic shock (Waxman 1980).
    """
    shock_ctrl = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    shock_ctrl.hemo.add_volume(-1850.0)
    advance_time(shock_ctrl, 60, monitors=False)
    shock_ket = copy.deepcopy(shock_ctrl)
    shock_ket.give_drug_bolus("ketamine", 140.0)
    for model in (shock_ctrl, shock_ket):
        advance_time(model, 90, monitors=False)
    assert shock_ket.state.map < 0.90 * shock_ctrl.state.map


@pytest.mark.clinical
def test_midazolam_induction_preserves_breathing_bis_and_thermoregulation(engine_factory, advance_time):
    """0.3 mg/kg midazolam preserves spontaneous breathing with moderate PaCO2 rise
    (Marty 1986a, with nasal O2), causes little core cooling (Kurz 1995b), and lowers
    BIS into Glass 1997's benzodiazepine hypnotic range above burst suppression
    (BIS50 70, BIS95 49).
    """
    midaz = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1),
        start=True, age=43, weight=72.0, height=175.0, sex="male",
    )
    for _ in range(15):
        midaz.give_drug_bolus("midazolam", 0.3 * 72.0 / 15.0)
        advance_time(midaz, 4.0, dt=2.0, monitors=False)
    advance_time(midaz, 540, dt=2.0, monitors=False)
    assert 48.0 < midaz.state.bis < 65.0
    assert midaz.state.rr > 8.0 and not midaz.state.apnea
    assert 42.0 < midaz.state.pa_co2 < 49.0 and midaz.state.spo2 > 90.0

    t0 = midaz.state.temp_c
    advance_time(midaz, 1200, dt=5.0, monitors=False)
    assert t0 - midaz.state.temp_c < 0.45


@pytest.mark.clinical
def test_midazolam_cardiovascular_dose_response_propofol_overlap_and_high_opioid_synergy(
    engine_factory, advance_time,
):
    """Frölich 2011: low premedication (10-80 ng/mL) leaves MAP nearly flat.
    Forster 1980, Lebowitz 1982, and Marty 1986b: 0.15-0.25 mg/kg alone lowers MAP
    modestly (10-17%). Tzabar 1996 (propofol TCI alone) and Koh 2017 (propofol +
    remifentanil) found small extra hypotension with midazolam co-induction, which
    AnaSim reproduces with propofol + fentanyl via overlapping arterial sympatholysis.
    Heikkilä 1984: adding midazolam to high-dose fentanyl drops MAP sharply.
    """
    premed = _awake(engine_factory, advance_time, age=35, weight=70.0, height=172.0, sex="male")
    premed_base = premed.state.map
    premed.give_drug_bolus("midazolam", 2.0)
    advance_time(premed, 300, dt=2.0, monitors=False)
    assert -6.0 < 100.0 * (premed.state.map / premed_base - 1.0) < 2.0

    ind = _awake(engine_factory, advance_time, age=43, weight=72.0, height=175.0, sex="male")
    ind_base = ind.state.map
    ind.give_drug_bolus("midazolam", 0.20 * 72.0)
    ind_nadir = ind_base
    for _ in range(150):
        advance_time(ind, 2.0, dt=2.0, monitors=False)
        ind_nadir = min(ind_nadir, ind.state.map)
    ind_drop_pct = 100.0 * (ind_nadir / ind_base - 1.0)
    assert -21.0 < ind_drop_pct < -6.0

    # Propofol 2 mg/kg + fentanyl 2 mcg/kg +/- midazolam 2 mg: overlapping sympatholysis keeps extra MAP drop small (0.5-4 pp).
    coind_base = _awake(engine_factory, advance_time, age=45, weight=70.0, height=170.0, sex="male")
    coind_base.set_airway_mode("ETT")
    coind_base.set_vent_power(True)
    coind_maps = {}
    for midaz_mg in (0.0, 2.0):
        eng = copy.deepcopy(coind_base) if midaz_mg == 0.0 else coind_base
        m0 = eng.state.map
        if midaz_mg > 0.0:
            eng.give_drug_bolus("midazolam", midaz_mg)
        eng.give_drug_bolus("fentanyl", 140.0)
        advance_time(eng, 120, dt=2.0, monitors=False)
        eng.give_drug_bolus("propofol", 140.0)
        nadir = m0
        for _ in range(180):
            advance_time(eng, 2.0, dt=2.0, monitors=False)
            nadir = min(nadir, eng.state.map)
        coind_maps[midaz_mg] = 100.0 * (nadir / m0 - 1.0)
    assert 0.5 < coind_maps[0.0] - coind_maps[2.0] < 4.0

    # High-dose fentanyl (30 mcg/kg) +/- midazolam 0.15 mg/kg (Heikkilä 1984).
    fent_base = _awake(engine_factory, advance_time, age=55, weight=75.0, height=172.0, sex="male")
    fent_base.set_airway_mode("ETT")
    fent_base.set_vent_power(True)
    fent_m0 = fent_base.state.map
    fent_base.give_drug_bolus("fentanyl", 30.0 * 75.0)
    advance_time(fent_base, 240, dt=2.0, monitors=False)
    high_opioid_maps = {}
    for midaz_mg_kg in (0.0, 0.15):
        eng = copy.deepcopy(fent_base) if midaz_mg_kg == 0.0 else fent_base
        if midaz_mg_kg > 0.0:
            eng.give_drug_bolus("midazolam", midaz_mg_kg * 75.0)
        advance_time(eng, 300, dt=2.0, monitors=False)
        high_opioid_maps[midaz_mg_kg] = 100.0 * (eng.state.map / fent_m0 - 1.0)
    assert high_opioid_maps[0.15] < high_opioid_maps[0.0] - 12.0

    # Route scale fields in HemodynamicConfig independently toggle each midazolam route.
    pt = Patient(age=45, weight=70.0, height=170.0, sex="male")
    full = HemodynamicModel(pt, HemodynamicConfig())
    no_vasc = HemodynamicModel(pt, HemodynamicConfig(midazolam_vascular_scale=0.0))
    no_ven = HemodynamicModel(pt, HemodynamicConfig(midazolam_venous_scale=0.0))
    for _ in range(180):
        s_full = full.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 98.0, ce_midazolam=250.0)
        s_nv = no_vasc.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 98.0, ce_midazolam=250.0)
        s_np = no_ven.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 98.0, ce_midazolam=250.0)
    assert s_nv.svr > s_full.svr + 1.0 and s_np.sv > s_full.sv + 1.5


def test_fentanyl_single_lag_hemodynamic_onset_and_steady_state_init(engine_factory, advance_time):
    """Fentanyl enters hemodynamics from its own effect site without a second
    1.5-min remifentanil CV plasma lag, and balanced steady state initializes it at equilibrium.
    """
    eng = _awake(engine_factory, advance_time)
    eng.set_airway_mode("ETT")
    eng.set_vent_power(True)
    hr0 = eng.state.hr
    eng.give_drug_bolus("fentanyl", 210.0)
    advance_time(eng, 60, dt=1.0, monitors=False)
    # Single-lag fentanyl CV drive tracks its own effect site promptly without a second CV filter delay.
    assert eng.state.fentanyl_ce > 1.0
    assert eng.hemo.ce_opioid_cv > 0.7 * eng.state.fentanyl_ce
    assert eng.state.hr < hr0 - 1.0

    bal = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=1),
        start=True,
    )
    cv_init = bal.hemo.ce_opioid_cv
    assert cv_init > 0.5
    advance_time(bal, 10.0, dt=1.0, monitors=False)
    assert abs(bal.hemo.ce_opioid_cv - cv_init) < 0.25


@pytest.mark.clinical
def test_etomidate_preserves_baroreflex_and_shows_age_and_opioid_dependent_hypotension(
    engine_factory, advance_time,
):
    """Ebert 1992: etomidate preserves baroreflex control unlike propofol.
    Gooding and Corssen 1977, Lindeburg 1982, Stockham 1988, Kaneda 2011, and
    Möller Petrun and Kamenik 2013: etomidate alone changes MAP minimally in young
    adults, whereas adding fentanyl in older patients produces a slower-developing,
    moderate fall that stays gentler than propofol.
    """
    pt_young = Patient(age=30, weight=75.0, height=175.0, sex="male")
    etom_h, prop_h = HemodynamicModel(pt_young), HemodynamicModel(pt_young)
    for _ in range(180):
        etom_h.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 98.0, ce_etomidate=0.5)
        prop_h.step(1.0, 3.0, 0.0, 0.0, -2.0, 40.0, 98.0)
    # Hypotensive blood loss still recruits reflex tachycardia under etomidate, unlike propofol.
    hr_e0, map_e0 = etom_h.state.hr, etom_h.state.map
    hr_p0, map_p0 = prop_h.state.hr, prop_h.state.map
    etom_h.add_volume(-900.0)
    prop_h.add_volume(-900.0)
    for _ in range(120):
        etom_h.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 98.0, ce_etomidate=0.5)
        prop_h.step(1.0, 3.0, 0.0, 0.0, -2.0, 40.0, 98.0)
    etom_dhr = etom_h.state.hr - hr_e0
    prop_dhr = prop_h.state.hr - hr_p0
    assert etom_dhr > prop_dhr + 4.0
    assert etom_dhr / max(1.0, map_e0 - etom_h.state.map) > 1.5 * prop_dhr / max(1.0, map_p0 - prop_h.state.map)

    # Young standalone 0.3 mg/kg vs older (68 yr) + fentanyl 3 mcg/kg vs propofol 2 mg/kg + fentanyl.
    def _nadir_after_bolus(eng, m0: float, drug: str, dose_mg_kg: float) -> float:
        eng.give_drug_bolus(drug, dose_mg_kg * 75.0)
        nadir = m0
        for _ in range(210):
            advance_time(eng, 2.0, dt=2.0, monitors=False)
            nadir = min(nadir, eng.state.map)
        return 100.0 * (nadir / m0 - 1.0)

    young_eng = _awake(engine_factory, advance_time, age=30.0, weight=75.0, height=172.0, sex="male")
    young_eng.set_airway_mode("ETT")
    young_eng.set_vent_power(True)
    advance_time(young_eng, 60, dt=2.0, monitors=False)
    young_etom = _nadir_after_bolus(young_eng, young_eng.state.map, "etomidate", 0.3)

    older_base = _awake(engine_factory, advance_time, age=68.0, weight=75.0, height=172.0, sex="male")
    older_base.set_airway_mode("ETT")
    older_base.set_vent_power(True)
    advance_time(older_base, 60, dt=2.0, monitors=False)
    older_m0 = older_base.state.map
    older_base.give_drug_bolus("fentanyl", 3.0 * 75.0)
    advance_time(older_base, 120, dt=2.0, monitors=False)
    older_etom_fent = _nadir_after_bolus(copy.deepcopy(older_base), older_m0, "etomidate", 0.3)
    older_prop_fent = _nadir_after_bolus(older_base, older_m0, "propofol", 2.0)
    assert young_etom > -6.5
    assert -27.0 < older_etom_fent < young_etom - 6.0
    assert older_prop_fent < older_etom_fent - 4.0


@pytest.mark.invariant
def test_elderly_midazolam_propofol_bis_respects_eleveld_delay(engine_factory, advance_time):
    """In an elderly patient pretreated with midazolam, a propofol bolus does not drop BIS
    during Eleveld's initial transport delay before delayed propofol Ce arrives."""
    base = _awake(engine_factory, advance_time, age=85.0, weight=70.0, height=168.0, sex="female")
    base.set_airway_mode("ETT")
    base.set_vent_power(True)
    base.give_drug_bolus("midazolam", 3.0)
    advance_time(base, 180.0, dt=1.0, monitors=False)
    ctrl = copy.deepcopy(base)
    prop = base
    prop.give_drug_bolus("propofol", 120.0)
    # Within Eleveld's elderly BIS transport delay (~96 s at age 85), BIS stays close to control.
    advance_time(ctrl, 60.0, dt=1.0, monitors=False)
    advance_time(prop, 60.0, dt=1.0, monitors=False)
    assert prop.state.bis == pytest.approx(ctrl.state.bis, abs=2.0)
    # After the transport delay clears (~150 s total), propofol+midazolam synergy drops BIS sharply.
    advance_time(ctrl, 90.0, dt=1.0, monitors=False)
    advance_time(prop, 90.0, dt=1.0, monitors=False)
    assert prop.state.bis < ctrl.state.bis - 30.0


@pytest.mark.invariant
def test_etomidate_overlaps_subadditively_during_tiva_and_balanced_maintenance(
    engine_factory, advance_time,
):
    """During established TIVA or sevoflurane maintenance, a standard etomidate bolus
    overlaps with existing propofol/sevoflurane cardiovascular depression rather than
    stacking a large extra MAP drop, while preserving single-drug etomidate factors."""
    from anasim.physiology.hemo_drugs import compute_anesthetic_factors

    cfg = HemodynamicConfig()
    f_prop = compute_anesthetic_factors(cfg, 3.0, 0.0, 0.0, 0.0, 1.0, -0.15)
    f_etom = compute_anesthetic_factors(
        cfg, 0.0, 0.0, 0.0, 0.0, 1.0, -0.15, eff_etom_tpr=-0.04, eff_etom_sv=-0.07,
    )
    f_both = compute_anesthetic_factors(
        cfg, 3.0, 0.0, 0.0, 0.0, 1.0, -0.15, eff_etom_tpr=-0.04, eff_etom_sv=-0.07,
    )
    assert f_etom == pytest.approx((0.96, 0.93, 1.0))
    assert f_prop[0] * f_etom[0] < f_both[0] <= f_prop[0]
    assert f_prop[1] * f_etom[1] < f_both[1] <= f_prop[1]

    base_cache: dict[tuple[float, str], tuple[Any, list[tuple[float, float]]]] = {}

    def _max_map_and_bis_drop(age: float, maint_type: str, drug: str, dose_mg: float) -> tuple[float, float]:
        key = (age, maint_type)
        entry = base_cache.get(key)
        if entry is None:
            cached = engine_factory(
                config=SimulationConfig(mode="steady_state", maint_type=maint_type, rng_seed=1),
                start=True, age=age, weight=70.0, height=170.0, sex="male",
            )
            advance_time(cached, 60.0, dt=2.0, monitors=False)
            ctrl = copy.deepcopy(cached)
            ctrl_trace = []
            for _ in range(150):
                advance_time(ctrl, 2.0, dt=2.0, monitors=False)
                ctrl_trace.append((ctrl.state.map, ctrl.state.bis))
            entry = (cached, ctrl_trace)
            base_cache[key] = entry
        cached, ctrl_trace = entry
        base = copy.deepcopy(cached)
        base.give_drug_bolus(drug, dose_mg)
        worst_map = 0.0
        worst_bis = 0.0
        for ctrl_map, ctrl_bis in ctrl_trace:
            advance_time(base, 2.0, dt=2.0, monitors=False)
            worst_map = min(worst_map, base.state.map - ctrl_map)
            worst_bis = min(worst_bis, base.state.bis - ctrl_bis)
        return worst_map, worst_bis

    tiva_40_etom, tiva_40_bis = _max_map_and_bis_drop(40.0, "tiva", "etomidate", 20.0)
    tiva_70_etom, tiva_70_bis = _max_map_and_bis_drop(70.0, "tiva", "etomidate", 20.0)
    tiva_70_prop, _ = _max_map_and_bis_drop(70.0, "tiva", "propofol", 100.0)
    bal_70_etom, bal_70_bis = _max_map_and_bis_drop(70.0, "balanced", "etomidate", 20.0)
    assert tiva_40_bis < -5.0 and tiva_70_bis < -5.0 and bal_70_bis < -3.0
    assert tiva_40_etom > -1.0
    assert tiva_70_etom > -1.0
    assert tiva_70_etom > tiva_70_prop + 1.5
    assert bal_70_etom > -1.0


@pytest.mark.clinical
@pytest.mark.invariant
def test_midazolam_bolus_during_established_tiva_and_balanced_ga_bis_hemo_and_dt_invariance(
    engine_factory, advance_time,
):
    """Adding 5 mg midazolam during established TIVA or balanced GA produces symmetric,
    moderate BIS nadirs (Wilder-Smith 2001; Glass 1997), avoids duplicate central
    sympatholysis under high-dose remifentanil, and stays dt-invariant."""
    warmed: dict[tuple[str, float, bool], Any] = {}

    def _nadir(maint_type: str, age: float, *, high_remi: bool = False, dt: float = 2.0) -> tuple[float, float]:
        key = (maint_type, age, high_remi)
        cached = warmed.get(key)
        if cached is None:
            cached = engine_factory(
                config=SimulationConfig(mode="steady_state", maint_type=maint_type, maintenance_fluid_ml_hr=0.0, rng_seed=1),
                start=True, age=age, weight=70.0, height=170.0, sex="male",
            )
            if high_remi:
                cached.set_drug_rate("remi", 0.40)
            advance_time(cached, 300.0, dt=2.0, monitors=False)
            warmed[key] = cached
        eng = copy.deepcopy(cached)
        b0, m0 = eng.state.bis, eng.state.map
        eng.give_drug_bolus("midazolam", 5.0)
        bmin, mmin = b0, m0
        steps = round(300.0 / dt)
        for _ in range(steps):
            advance_time(eng, dt, dt=dt, monitors=False)
            bmin = min(bmin, eng.state.bis)
            mmin = min(mmin, eng.state.map)
        return bmin, mmin - m0

    tiva_bis, tiva_dmap = _nadir("tiva", 40.0)
    bal_bis, bal_dmap = _nadir("balanced", 40.0)
    assert 30.0 <= tiva_bis <= 42.0
    assert 29.0 <= bal_bis <= 40.0
    assert abs(tiva_bis - bal_bis) < 5.0
    assert tiva_dmap > -4.0 and bal_dmap > -4.5

    # Elderly TIVA + high remifentanil avoids duplicate Heikkilä 1984-style collapse.
    hi_remi_bis, hi_remi_dmap = _nadir("tiva", 70.0, high_remi=True)
    assert hi_remi_bis < 45.0
    assert hi_remi_dmap > -4.5

    # dt-invariance across 0.25 s vs 2.0 s steps.
    fine_bis, fine_dmap = _nadir("balanced", 40.0, dt=0.25)
    assert fine_bis == pytest.approx(bal_bis, abs=1.0)
    assert fine_dmap == pytest.approx(bal_dmap, abs=0.5)


def _ketamine_delta_vs_ctrl(advance_time, base, dose_mg: float, window_s: int = 300) -> tuple[float, float, float, float]:
    ctrl = copy.deepcopy(base)
    test = copy.deepcopy(base)
    test.give_drug_bolus("ketamine", dose_mg)
    min_dmap = max_dmap = min_dhr = max_dhr = 0.0
    for _ in range(window_s // 2):
        advance_time(ctrl, 2.0, dt=2.0, monitors=False)
        advance_time(test, 2.0, dt=2.0, monitors=False)
        dmap = test.state.map - ctrl.state.map
        dhr = test.state.hr - ctrl.state.hr
        min_dmap = min(min_dmap, dmap)
        max_dmap = max(max_dmap, dmap)
        min_dhr = min(min_dhr, dhr)
        max_dhr = max(max_dhr, dhr)
    return min_dmap, max_dmap, min_dhr, max_dhr


@pytest.mark.clinical
def test_ketamine_blunted_under_established_volatile_and_tiva(engine_factory, advance_time):
    """Established volatile or TIVA anesthesia abolishes ketamine's central sympathetic surge
    and unmasks mild myocardial depression (halothane/enflurane in Bidwai 1975 extended to
    sevoflurane; Stanley 1973)."""
    sevo = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True, age=40.0, weight=70.0, height=175.0, sex="male",
    )
    sevo.set_vaporizer(2.4)
    advance_time(sevo, 900.0, dt=5.0, monitors=False)
    s_min_m, s_max_m, _, s_max_hr = _ketamine_delta_vs_ctrl(advance_time, sevo, 140.0)
    assert s_max_m < 2.0 and s_max_hr < 5.0
    assert s_min_m < -2.0

    tiva = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True, age=40.0, weight=70.0, height=175.0, sex="male",
    )
    advance_time(tiva, 300.0, dt=2.0, monitors=False)
    t_min_m, t_max_m, _, t_max_hr = _ketamine_delta_vs_ctrl(advance_time, tiva, 105.0)
    assert t_max_m < 2.0 and t_max_hr < 4.0
    assert t_min_m < -1.5


@pytest.mark.clinical
def test_ketamine_blunted_under_high_spinal_sympathectomy(engine_factory, advance_time):
    """High spinal sympathectomy abolishes ketamine's sympathetic surge and unmasks mild
    myocardial depression (canine epidural in Traber and Wilson 1969; Chodoff 1972)."""
    spinal = engine_factory(
        config=SimulationConfig(mode="awake", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True, age=40.0, weight=70.0, height=175.0, sex="male",
    )
    spinal.set_airway_mode("ETT")
    spinal.set_vent_power(True)
    spinal.give_spinal("bupivacaine", 15.0, high_spinal=True)
    advance_time(spinal, 900.0, dt=2.0, monitors=False)
    assert spinal.hemo._neuraxial_cardioaccel_block > 0.9
    sp_min_m, sp_max_m, _, sp_max_hr = _ketamine_delta_vs_ctrl(advance_time, spinal, 105.0)
    assert sp_max_m < 1.5 and sp_max_hr < 1.0
    assert sp_min_m < -0.5


@pytest.mark.clinical
def test_ketamine_propofol_coinduction_offsets_early_hypotension(engine_factory, advance_time):
    """Early propofol-ketamine co-induction offsets propofol's early MAP drop over 1-3 min
    before propofol's cardiovascular compartment equilibrates (Guit 1991; Hui 1995)."""
    base_ind = _awake(engine_factory, advance_time, age=40, weight=70.0, height=175.0, sex="male")
    base_ind.set_airway_mode("ETT")
    base_ind.set_vent_power(True)
    prop_only = copy.deepcopy(base_ind)
    coind = base_ind
    prop_only.give_drug_bolus("propofol", 140.0)
    coind.give_drug_bolus("ketamine", 70.0)
    coind.give_drug_bolus("propofol", 140.0)
    nadir_prop = prop_only.state.map
    nadir_coind = coind.state.map
    map_diff_120 = 0.0
    for step in range(90):
        advance_time(prop_only, 2.0, dt=2.0, monitors=False)
        advance_time(coind, 2.0, dt=2.0, monitors=False)
        nadir_prop = min(nadir_prop, prop_only.state.map)
        nadir_coind = min(nadir_coind, coind.state.map)
        if step == 59:
            map_diff_120 = coind.state.map - prop_only.state.map
    assert map_diff_120 > 4.0
    assert nadir_coind > nadir_prop + 3.5


@pytest.mark.clinical
def test_ketamine_hfref_blunts_pressor_and_drops_stroke_volume(engine_factory, advance_time):
    """In HFrEF, ketamine 2 mg/kg drops stroke volume (as in NYHA II-III valvular heart disease
    in Spotoft 1979, n=6) and blunts the MAP pressor rise relative to healthy controls (depleted
    catecholamine-reserve attenuation informed by Waxman 1980); analgesic 0.5 mg/kg ketamine
    during steady-state TIVA stays near-neutral."""
    healthy = _awake(engine_factory, advance_time, age=50, weight=70.0, height=175.0, sex="male")
    hfref = _awake(
        engine_factory, advance_time, age=50, weight=70.0, height=175.0, sex="male", heart_failure="hfref",
    )
    h_ctrl, h_test = copy.deepcopy(healthy), copy.deepcopy(healthy)
    f_ctrl, f_test = copy.deepcopy(hfref), copy.deepcopy(hfref)
    h_test.give_drug_bolus("ketamine", 140.0)
    f_test.give_drug_bolus("ketamine", 140.0)
    h_max_map = f_max_map = 0.0
    f_min_sv_rel = 0.0
    for _ in range(150):
        for eng in (h_ctrl, h_test, f_ctrl, f_test):
            advance_time(eng, 2.0, dt=2.0, monitors=False)
        h_max_map = max(h_max_map, h_test.state.map - h_ctrl.state.map)
        f_max_map = max(f_max_map, f_test.state.map - f_ctrl.state.map)
        f_min_sv_rel = min(f_min_sv_rel, (f_test.state.sv - f_ctrl.state.sv) / max(1.0, f_ctrl.state.sv))
    assert f_max_map < 0.65 * h_max_map
    assert f_min_sv_rel < -0.04

    tiva = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True, age=45.0, weight=70.0, height=175.0, sex="male",
    )
    advance_time(tiva, 300.0, dt=2.0, monitors=False)
    t_min_m, t_max_m, _, _ = _ketamine_delta_vs_ctrl(advance_time, tiva, 35.0)  # 0.5 mg/kg analgesic
    assert -2.5 <= t_min_m <= t_max_m <= 2.5


@pytest.mark.clinical
def test_elderly_etomidate_high_opioid_matches_hao_and_weiss_bloom(engine_factory, advance_time):
    """Hao 2025 (N=25, age 70.2 +/- 3.9, split etomidate 0.15+0.15 mg/kg + remi 6.53 ng/mL):
    pre-intubation MAP falls ~22-25% without collapse. Weiss-Bloom and Reich 1992 (N=29 CABG,
    replayed on an elderly non-CABG proxy, age 64-70, fentanyl 2.5/5/10 mcg/kg + etomidate
    0.3 mg/kg): pre-intubation MAP falls 14-27 mmHg."""
    hao = engine_factory(
        config=SimulationConfig(mode="awake", tci_enabled=True, maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True, age=70.0, weight=65.0, height=165.0, sex="male", baseline_map=105.0,
    )
    hao_m0 = hao.state.map
    hao.set_airway_mode("ETT")
    hao.set_vent_power(True)
    hao.enable_tci("remi", 6.53)
    advance_time(hao, 180.0, dt=2.0, monitors=False)
    hao.give_drug_bolus("etomidate", 0.15 * 65.0)
    advance_time(hao, 60.0, dt=2.0, monitors=False)
    hao.give_drug_bolus("etomidate", 0.15 * 65.0)
    advance_time(hao, 90.0, dt=2.0, monitors=False)
    hao_drop_pct = 100.0 * (hao.state.map - hao_m0) / hao_m0
    assert -28.0 <= hao_drop_pct <= -15.0
    assert hao.state.map > 72.0

    wb_drops = []
    for fent_mcg_kg in (2.5, 5.0, 10.0):
        wb = engine_factory(
            config=SimulationConfig(mode="awake", maintenance_fluid_ml_hr=0.0, rng_seed=1),
            start=True, age=67.0, weight=75.0, height=172.0, sex="male", baseline_map=95.0,
        )
        wb_m0 = wb.state.map
        wb.set_airway_mode("ETT")
        wb.set_vent_power(True)
        wb.give_drug_bolus("fentanyl", fent_mcg_kg * 75.0)
        advance_time(wb, 180.0, dt=2.0, monitors=False)
        wb.give_drug_bolus("etomidate", 0.3 * 75.0)
        advance_time(wb, 120.0, dt=2.0, monitors=False)
        wb_drops.append(wb.state.map - wb_m0)
    assert all(-32.0 <= d <= -10.0 for d in wb_drops)
    assert wb_drops[2] <= wb_drops[0]


@pytest.mark.clinical
def test_etomidate_and_midazolam_preserve_surgical_pressor_tone_during_tiva(engine_factory, advance_time):
    """Samuelson 1981, Stockham 1988, No 2015, Jiang 2023, and Hao 2025: etomidate and
    midazolam neither blunt sympathetic pressor tone nor potentiate opioid/volatile MAC-BAR
    suppression, while still providing sustained hypnosis for check_intubation."""
    from anasim.core.clinical_actions import check_intubation
    from anasim.core.projection import (
        cardiovascular_hypnotic_ce,
        cardiovascular_propofol_ce,
        cardiovascular_response_fractions,
    )

    base = engine_factory(
        config=SimulationConfig(
            mode="steady_state",
            maint_type="tiva",
            disturbance_profile="stim_sustained_surgery",
            rng_seed=1,
        ),
        start=True,
    )
    advance_time(base, 120.0, dt=1.0, monitors=False)

    ctrl = copy.deepcopy(base)
    eto = copy.deepcopy(base)
    midaz = copy.deepcopy(base)
    fent = copy.deepcopy(base)
    eto.give_drug_bolus("etomidate", 20.0)
    midaz.give_drug_bolus("midazolam", 2.0)
    fent.give_drug_bolus("fentanyl", 100.0)
    for eng in (ctrl, eto, midaz, fent):
        advance_time(eng, 180.0, dt=1.0, monitors=False)

    assert cardiovascular_propofol_ce(eto) == pytest.approx(eto._pk_propofol.state.ce, abs=1e-9)
    assert cardiovascular_propofol_ce(midaz) == pytest.approx(midaz._pk_propofol.state.ce, abs=1e-9)
    assert cardiovascular_hypnotic_ce(eto) > cardiovascular_propofol_ce(eto) + 1.0
    assert cardiovascular_hypnotic_ce(midaz) > cardiovascular_propofol_ce(midaz) + 0.5
    assert cardiovascular_response_fractions(eto, 1.25) == pytest.approx(
        cardiovascular_response_fractions(ctrl, 1.25), abs=0.01,
    )
    assert cardiovascular_response_fractions(midaz, 1.25) == pytest.approx(
        cardiovascular_response_fractions(ctrl, 1.25), abs=0.02,
    )
    assert abs(eto.state.map - ctrl.state.map) < 1.5
    assert abs(midaz.state.map - ctrl.state.map) < 1.5
    assert fent.state.map < ctrl.state.map - 2.5

    # Etomidate alone satisfies check_intubation depth gating without entering CV stimulus potentiation.
    ind = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    ind.give_drug_bolus("etomidate", 20.0)
    ind.give_drug_bolus("roc", 42.0)
    advance_time(ind, 90.0, dt=1.0, monitors=False)
    assert cardiovascular_hypnotic_ce(ind) > 2.5
    assert cardiovascular_propofol_ce(ind) == 0.0
    assert check_intubation(ind) is None
    ind.pk["remi"].state.ce = 4.0
    eto_p, eto_h = cardiovascular_response_fractions(ind, 1.64)
    assert (eto_p, eto_h) == ind.response.cardiovascular_response_fractions(0.0, 4.0, intensity=1.64)

    # Negative hypnotic_ce overrides clamp non-negatively in cardiovascular_propofol_ce.
    ind.state.hypnotic_ce = -3.0
    assert cardiovascular_propofol_ce(ind) == 0.0


@pytest.mark.clinical
def test_magnesium_sulfate_attenuates_intubation_pressor_surge(engine_factory, advance_time):
    """James 1989: IV MgSO4 60 mg/kg strongly blunts intubation MAP/pressor rise with milder HR effect."""
    base = _awake(engine_factory, advance_time)
    mg = copy.deepcopy(base)
    mg.give_magnesium_sulfate(0.06 * mg.patient.weight)
    for eng in (base, mg):
        advance_time(eng, 240.0, dt=2.0, monitors=False)
        eng.give_drug_bolus("propofol", 140.0)
        advance_time(eng, 90.0, dt=1.0, monitors=False)
        eng.give_drug_bolus("roc", 0.6 * eng.patient.weight)
        advance_time(eng, 90.0, dt=1.0, monitors=False)
        eng.set_airway_mode("ETT")
        eng.set_vent_power(True)
    hr0, map0, _ = _measure_intubation_peak(base, advance_time)
    hr_mg, map_mg, _ = _measure_intubation_peak(mg, advance_time)
    assert map_mg < 0.72 * map0
    assert (1.0 - map_mg / map0) > (1.0 - hr_mg / hr0)


@pytest.mark.clinical
def test_pregnancy_lowers_propofol_bis_and_loc_requirement(engine_factory, advance_time):
    """Term pregnancy modestly lowers propofol BIS and LOC requirement (~10%; extrapolated to
    term from early-pregnancy data in Mongardon 2009 and kept modest because Higuchi 2001 found
    no significant early-pregnancy C50 shift)."""
    nonpreg = engine_factory(
        config=SimulationConfig(mode="awake", tci_enabled=True, rng_seed=1), start=True,
        age=30.0, weight=70.0, height=165.0, sex="female",
    )
    preg = engine_factory(
        config=SimulationConfig(mode="awake", tci_enabled=True, rng_seed=1), start=True,
        age=30.0, weight=70.0, height=165.0, sex="female", gestational_age_weeks=38.0,
    )
    for eng in (nonpreg, preg):
        eng.set_airway_mode("ETT")
        eng.set_vent_power(True)
        eng.enable_tci("propofol", 2.8)
        advance_time(eng, 600.0, dt=2.0, monitors=False)
    assert preg.bis.c50 < nonpreg.bis.c50 * 0.94
    assert preg.state.bis < nonpreg.state.bis - 2.0
    assert preg.state.loc > nonpreg.state.loc + 0.05


@pytest.mark.clinical
def test_remimazolam_induction_hemodynamics_bis_thermoregulation_and_hepatic_pk(
    engine_factory, advance_time,
):
    """Eleveld 2025 / Doi 2020 / Chae 2022 / Itaya 2026 / Lee 2022b / Stöhr 2021:
    12 mg/kg/hr induction reaches LOC near 1 min; normocapnic solo maintenance shows mild MAP
    drop with cardiac vagal HR rise and preserved CO; BIS and vasoconstriction threshold stay
    higher than propofol TIVA; hepatic dysfunction slows clearance while renal dysfunction does
    not; MH is non-triggered."""
    from anasim.patient.pk_models import RemimazolamPK

    # 1. Solo 12 -> 1 mg/kg/hr normocapnic paralyzed induction & maintenance (Itaya 2026; Doi 2020).
    eng = _awake(engine_factory, advance_time, age=45.0, weight=70.0, height=172.0, sex="male")
    eng.set_airway_mode("ETT")
    eng.set_vent_settings(mode="VCV", vt=0.50, rr=12, peep=5.0, ie="1:2")
    eng.set_vent_power(True)
    eng.give_drug_bolus("roc", 50.0)
    advance_time(eng, 60.0, dt=1.0, monitors=False)
    m0, hr0, co0, svr0 = eng.state.map, eng.state.hr, eng.state.co, eng.state.svr
    eng.set_drug_rate("remimazolam", 12.0)
    t_loc = None
    for s in range(1, 181):
        advance_time(eng, 1.0, dt=1.0, monitors=False)
        if t_loc is None and eng.state.loc >= 0.5:
            t_loc = s
            eng.set_drug_rate("remimazolam", 1.0)
    assert t_loc is not None and 40 <= t_loc <= 110
    advance_time(eng, 480.0, dt=2.0, monitors=False)
    assert -18.0 <= 100.0 * (eng.state.map / m0 - 1.0) <= -1.0
    assert eng.state.hr > hr0 * 1.10
    assert eng.state.co >= co0 * 0.96
    assert eng.state.svr < svr0 * 0.92
    with pytest.raises(ValueError, match=r"sevoflurane|succinylcholine"):
        eng.start_malignant_hyperthermia()

    # 2. Remimazolam + remifentanil preserves higher MAP, BIS, and VC threshold than propofol TIVA (Lee 2022b).
    rmz = engine_factory(
        config=SimulationConfig(mode="awake", tci_enabled=True, rng_seed=1),
        start=True, age=45.0, weight=70.0, height=172.0, sex="male",
    )
    prop = copy.deepcopy(rmz)
    for e in (rmz, prop):
        e.set_airway_mode("ETT")
        e.set_vent_settings(mode="VCV", vt=0.50, rr=12, peep=5.0, ie="1:2")
        e.set_vent_power(True)
        e.enable_tci("remi", 3.5)
    rmz.set_drug_rate("remimazolam", 12.0)
    prop.enable_tci("propofol", 3.5)
    advance_time(rmz, 75.0, dt=1.0, monitors=False)
    rmz.set_drug_rate("remimazolam", 1.0)
    advance_time(rmz, 525.0, dt=2.0, monitors=False)
    advance_time(prop, 600.0, dt=2.0, monitors=False)
    assert rmz.state.map > prop.state.map + 2.0
    assert rmz.state.bis > prop.state.bis + 5.0
    assert rmz.thermal.vasoconstriction_threshold() > prop.thermal.vasoconstriction_threshold() + 0.25
    # Yarimizu 2026 (n=50): surgical remimazolam matches propofol resting VO2/VCO2 suppression
    # (~17-20% metabolic reduction) despite preserving higher vasoconstriction threshold.
    assert rmz.thermal.metabolic_factor == pytest.approx(prop.thermal.metabolic_factor, abs=0.04)
    assert rmz.thermal.metabolic_factor <= 0.85

    # 3. Stöhr 2021: hepatic impairment raises remimazolam exposure and slows washout; renal dysfunction does not.
    ces = {}
    wash = {}
    for label, pt in (
        ("normal", Patient()),
        ("hepatic", Patient(hepatic_function=0.5)),
        ("renal", Patient(renal_function=0.2)),
    ):
        pk = RemimazolamPK(pt)
        rate_mg_s = 1.0 * 70.0 / 3600.0
        for _ in range(360):
            pk.step(5.0, rate_mg_s)
        ces[label] = pk.state.ce
        for _ in range(180):
            pk.step(5.0, 0.0)
        wash[label] = pk.state.ce
    assert ces["hepatic"] > ces["normal"] * 1.08
    assert wash["hepatic"] > wash["normal"] * 1.15
    assert ces["renal"] == pytest.approx(ces["normal"], rel=1e-6)


@pytest.mark.clinical
def test_remimazolam_flumazenil_reversal_resedation_and_ringers_advisory(
    engine_factory, advance_time,
):
    """Oh 2023 / Li 2026 / Sasaki 2021: flumazenil promptly reverses remimazolam hypnosis,
    high-dose infusions can partially re-sedate as flumazenil washes out, and Ringer's/acetate-buffered
    crystalloid co-administration (Ringer's acetate in Sasaki 2021, tested via Plasma-Lyte)
    triggers a non-blocking precipitation advisory."""
    from anasim.core.clinical_actions import check_fluid_administration
    from anasim.core.projection import loss_of_response

    eng = _awake(engine_factory, advance_time, age=45.0, weight=70.0, height=172.0, sex="male")
    eng.set_airway_mode("ETT")
    eng.set_vent_settings(mode="VCV", vt=0.50, rr=12, peep=5.0, ie="1:2")
    eng.set_vent_power(True)
    eng.set_drug_rate("remimazolam", 12.0)
    advance_time(eng, 90.0, dt=5.0, monitors=False)
    eng.set_drug_rate("remimazolam", 2.0)
    pk_rem = eng.pk["remimazolam"]
    rem_rate = eng.infusion_rates["remimazolam"]
    for _ in range(174):
        pk_rem.step(10.0, rem_rate)
    advance_time(eng, 60.0, dt=5.0, monitors=False)
    assert eng.state.loc > 0.85
    # Balanced-crystalloid precipitation advisory (Ringer's acetate in Sasaki 2021, tested via Plasma-Lyte).
    fb_ringers = check_fluid_administration(eng, "plasmalyte")
    assert fb_ringers is not None and fb_ringers.code == "remimazolam_ringers_precipitation"
    assert fb_ringers.blocked is False
    assert check_fluid_administration(eng, "saline") is None

    eng.set_drug_rate("remimazolam", 0.0)
    eng.give_drug_bolus("flumazenil", 0.4)
    advance_time(eng, 180.0, dt=5.0, monitors=False)
    awake_loc = eng.state.loc
    awake_bis = eng.state.bis
    assert awake_loc < 0.25 and awake_bis > 75.0
    # After 25-40 min as flumazenil clears faster than residual deep-tissue remimazolam, LOC rises again.
    pk_flum = eng.pk["flumazenil"]
    peak_resed = awake_loc
    confirmed_engine_resed = False
    for _ in range(90):
        pk_rem.step(30.0, 0.0)
        pk_flum.step(30.0, 0.0)
        eng.state.remimazolam_ce = pk_rem.state.ce
        eng.state.flumazenil_ce = pk_flum.state.ce
        loc_now = loss_of_response(eng, dex_sedation=False)
        if loc_now > peak_resed:
            peak_resed = loc_now
        if not confirmed_engine_resed and loc_now > awake_loc + 0.04:
            advance_time(eng, 5.0, dt=5.0, monitors=False)
            confirmed_engine_resed = eng.state.loc > awake_loc + 0.04
            peak_resed = max(peak_resed, eng.state.loc)
            break
    assert confirmed_engine_resed
    assert peak_resed > awake_loc + 0.04


@pytest.mark.clinical
def test_remimazolam_vv_ecmo_sequestration(engine_factory, advance_time):
    """Nørholt 2026 (ex vivo ECMO circuit, applied to VV-ECMO): circuit sequestration lowers remimazolam Cp vs non-ECMO control."""
    ctrl = engine_factory(config=SimulationConfig(mode="steady_state", dt=2.0, rng_seed=1), start=True)
    ecmo = copy.deepcopy(ctrl)
    ecmo.start_vv_ecmo(blood_flow_l_min=4.0, sweep_gas_l_min=3.0, prime_volume_ml=0.0)
    for e in (ctrl, ecmo):
        e.set_drug_rate("remimazolam", 1.5)
        advance_time(e, 600.0, dt=5.0, monitors=False)
    assert ecmo.state.remimazolam_cp < ctrl.state.remimazolam_cp * 0.92


@pytest.mark.invariant
def test_remimazolam_cns7054_mass_conservation_and_ceiling_dt_invariance(engine_factory):
    """RemimazolamPK CNS7054 scales V1 in pregnancy, conserves metabolite mass across fluid volume shifts,
    and preserves auxiliary depot state across ceiling-crossing step sizes."""
    from anasim.patient.pk_models import RemimazolamPK

    rm_pk = RemimazolamPK(Patient())
    rm_preg = RemimazolamPK(Patient(sex="female", gestational_age_weeks=38.0))
    assert rm_preg._m_v1 > rm_pk._m_v1
    rm_pk._cns7054_c1 = 2.0
    m0 = rm_pk._cns7054_c1 * rm_pk._m_v1
    rm_pk.update_hemodynamics(1.25, 1.0, blood_volume_l=5.0)
    assert rm_pk._cns7054_c1 * rm_pk._m_v1 == pytest.approx(m0, rel=1e-9)

    rm_hem = RemimazolamPK(Patient())
    rm_hem.update_hemodynamics(0.45, 0.7, blood_volume_l=3.0)
    rm_hem._cns7054_c1 = 10.0
    rm_hem.remove_blood(1000.0, 4000.0)
    assert rm_hem._cns7054_c1 < 9.5

    rem_coarse = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    rem_fine = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    for eng in (rem_coarse, rem_fine):
        eng.give_drug_bolus("remimazolam", 171.0)
        eng.set_drug_rate("remimazolam", 200.0)
    rem_coarse._advance_step(2.0, update_monitors=False)
    for _ in range(20):
        rem_fine._advance_step(0.1, update_monitors=False)
    assert rem_coarse._pk_remimazolam._cns7054_depot == pytest.approx(
        rem_fine._pk_remimazolam._cns7054_depot, rel=0.05, abs=0.05,
    )


@pytest.mark.invariant
def test_flumazenil_opioid_wakefulness_and_pregnancy_remimazolam_isolation(engine_factory, advance_time):
    """Flumazenil reversal with residual fentanyl recovers LOC alongside BIS, and pregnancy
    propofol_c50_factor does not alter remimazolam LOC at matched Ce."""
    from anasim.core.projection import loss_of_response

    flum = engine_factory(config=SimulationConfig(mode="awake", dt=0.5, rng_seed=21), start=True)
    flum.give_drug_bolus("fentanyl", 100.0)
    flum.give_drug_bolus("remimazolam", 10.0)
    advance_time(flum, 180.0, dt=2.0, monitors=False)
    flum.give_drug_bolus("flumazenil", 0.5)
    advance_time(flum, 120.0, dt=2.0, monitors=False)
    assert flum.state.bis > 80.0 and loss_of_response(flum, dex_sedation=False) < 0.25

    np_eng = engine_factory(config=SimulationConfig(mode="awake"), start=True, sex="female", weight=70.0, height=165.0)
    pr_eng = engine_factory(
        config=SimulationConfig(mode="awake"), start=True, sex="female", weight=70.0, height=165.0, gestational_age_weeks=40.0,
    )
    for eng in (np_eng, pr_eng):
        eng.pk["remimazolam"].state.ce = 0.45
    assert loss_of_response(np_eng, dex_sedation=False) == pytest.approx(
        loss_of_response(pr_eng, dex_sedation=False), abs=1e-6,
    )
