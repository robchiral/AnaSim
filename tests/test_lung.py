"""Recruitment, expiratory flow limitation, oxygen reserve, and conservation across changing mechanics."""

import copy
import math
from itertools import pairwise

import pytest

from anasim.core.state import AirwayType, SimulationConfig
from anasim.machine.ventilator import AnesthesiaVentilator
from anasim.patient.patient import Patient
from anasim.physiology.lung import LungAeration
from anasim.physiology.pneumoperitoneum import PneumoperitoneumModel
from anasim.physiology.resp_mech import ExpiratorySegment, RespiratoryMechanics
from anasim.physiology.respiration import RespiratoryModel


@pytest.mark.invariant
def test_recruitment_changes_mechanics_and_oxygenation_across_step_sizes(engine_factory, advance_time):
    def _snapshot(engine, dt, seconds):
        advance_time(engine, float(seconds), dt=dt, monitors=False)
        aeration = engine.aeration
        return (
            aeration.recruited, aeration.frc, engine.resp_mech.compliance,
            engine.state.vt, engine.state.pao2,
        )

    base = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=123), start=True)
    traces = []
    for dt in (0.2, 1.0):
        engine = copy.deepcopy(base)
        engine.config.dt = dt
        engine.set_fgf(10.0, 0.0)

        engine.set_vent_settings(mode="VCV", vt=0.5, rr=12, peep=0, ie="1:2")
        collapsed = _snapshot(engine, dt, 240)
        engine.set_vent_settings(mode="PCV", vt=0.5, rr=3, peep=5, ie="1:1", p_insp=35)
        recruited = _snapshot(engine, dt, 40)
        engine.set_vent_settings(mode="VCV", vt=0.5, rr=12, peep=5, ie="1:2")
        maintained = _snapshot(engine, dt, 120)
        engine.set_vent_settings(mode="VCV", vt=0.5, rr=12, peep=0, ie="1:2")
        withdrawn = _snapshot(engine, dt, 240)

        assert collapsed[0] < 0.75 and recruited[0] > 0.95
        assert maintained[0] > 0.95 and withdrawn[0] < 0.75
        assert maintained[1] > collapsed[1] + 0.5
        assert maintained[2] > 1.25 * collapsed[2]
        # Atelectasis shunts about 5-7% at ZEEP (Gunnarsson 1991; Tokics 1996;
        # Rothen 1995); recruitment raises PaO2.
        assert maintained[4] > 1.15 * collapsed[4]
        assert withdrawn[4] < 0.9 * maintained[4]
        assert maintained[3] == pytest.approx(500.0, abs=2.0)
        traces.append((collapsed, recruited, maintained, withdrawn))
    for actual, reference in zip(traces[1], traces[0], strict=True):
        assert actual[:3] == pytest.approx(reference[:3], rel=0.005, abs=0.001)
        assert actual[3:] == pytest.approx(reference[3:], rel=0.01, abs=0.2)


@pytest.mark.clinical
def test_age_and_peep_set_anesthetized_oxygenation(engine_factory, advance_time):
    """Awake on room air, the A-a gradient is 12.6 mmHg at 65 (Crapo 1999).
    Under inhaled anesthesia at FiO2 0.4 without PEEP it is 52 mmHg at 25 and
    rises 1.35 mmHg/yr (Gunnarsson 1991). The test uses his patients' weight
    (75 kg), height (177 cm), and atropine 0.5 mg. At FiO2 0.4 the gradient is
    proportional to shunt, which was 4.8% in his patients, so the bound is
    scaled by the model's shunt.
    In VitalDB intraoperative blood gases at FiO2 0.36, PEEP 4-8 raised PaO2 by
    about 5 mmHg at 30 (95% CI -24 to +30) and 35 at 70 (+15 to +51)."""
    awake = engine_factory(config=SimulationConfig(mode="awake", rng_seed=123), start=True, age=65)
    advance_time(awake, 10.0, dt=1.0, monitors=False)
    assert awake.resp.state.p_alveolar_o2 - awake.state.pao2 == pytest.approx(12.6, abs=2.0)

    def settle(engine, seconds=600):
        advance_time(engine, float(seconds), dt=5.0, monitors=False)
        advance_time(engine, 20.0, dt=2.0, monitors=False)

    gradient, shunt = [], []
    for age in (25, 65):
        engine = engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=123),
            start=True, age=age, weight=75, height=177, sex="male",
        )
        engine.give_drug_bolus("atropine", 0.5)
        engine.set_fgf(2.5, 7.5)
        engine.set_vent_settings(mode="VCV", vt=0.5, rr=12, peep=0, ie="1:2")
        settle(engine, 600)
        assert engine.state.fio2 == pytest.approx(0.39, abs=0.01)
        gradient.append(engine.resp.state.p_alveolar_o2 - engine.state.pao2)
        shunt.append(engine.aeration.shunt_fraction)
    assert gradient[0] == pytest.approx(52.0 * shunt[0] / 0.048, abs=10.0)
    assert 1.0 < (gradient[1] - gradient[0]) / 40.0 < 1.8

    for age, low, high in ((30, -10.0, 15.0), (70, 15.0, 50.0)):
        base_tiva = engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=123),
            start=True, age=age,
        )
        pao2 = []
        for peep in (0, 5):
            engine = copy.deepcopy(base_tiva) if peep == 0 else base_tiva
            engine.set_fgf(2.0, 8.0)
            engine.set_vent_settings(mode="VCV", vt=0.5, rr=12, peep=peep, ie="1:2")
            settle(engine, 720)
            pao2.append(engine.state.pao2)
        assert low < pao2[1] - pao2[0] < high


@pytest.mark.clinical
@pytest.mark.invariant
def test_copd_and_airway_closure_have_separate_oxygen_responses_across_step_sizes():
    """Similar room-air hypoxemia can have different oxygen responses.

    COPD units have a V/Q near 0.1 (Wagner 1977, Figs. 3-4); units from
    airway closure under anesthesia have a V/Q of 0.05.
    """
    outcomes = []
    for copd, unconscious in ((0.55, 0.0), (0.0, 1.0)):
        model = RespiratoryModel(Patient(age=70, copd_severity=copd))
        values = []
        for fio2, pressure in ((0.21, 0), (0.28, 0), (0.4, 0), (1.0, 0), (0.4, 8)):
            for _ in range(600):
                state = model.step(
                    1.0, ce_prop=0, ce_remi=0, ce_roc=10, measured_breaths=True,
                    mech_rr=12, mech_vt_l=model.vt_0 / 1000.0, fio2=fio2,
                    unconscious=unconscious, airway_pressure=pressure,
                    cardiac_output=model.baseline_co_l_min,
                )
            values.append(state.p_arterial_o2)
        assert all(right > left for left, right in pairwise(values[:4]))
        assert values[3] > 450.0
        outcomes.append(values)
    copd_oxygen, airway_oxygen = outcomes
    assert copd_oxygen[0] == pytest.approx(airway_oxygen[0], abs=3.0)
    assert copd_oxygen[2] > airway_oxygen[2] + 15.0
    # PEEP opens anesthesia-related closure; the chronic COPD component persists.
    assert copd_oxygen[4] == pytest.approx(copd_oxygen[2], abs=1.0)
    assert airway_oxygen[4] > airway_oxygen[2] + 30.0

    step_check = []
    for dt in (0.2, 1.0):
        model = RespiratoryModel(Patient(age=70, copd_severity=0.55))
        for _ in range(round(240.0 / dt)):
            state = model.step(
                dt, ce_prop=0, ce_remi=0, ce_roc=10, measured_breaths=True,
                mech_rr=12, mech_vt_l=model.vt_0 / 1000.0, fio2=0.4,
                unconscious=0.0, airway_pressure=0,
                cardiac_output=model.baseline_co_l_min,
            )
        step_check.append(state.p_arterial_o2)
    assert step_check[1] == pytest.approx(step_check[0], abs=0.3)


@pytest.mark.parametrize(("fio2", "flow", "vco2", "vo2", "paco2", "shunt", "low_flow", "pao2", "sem"), [
    (0.21, 6.68, 224.0, 256.0, 36.8, 0.008, 0.116, 77.0, 8.1),
    (1.0, 6.44, 224.0, 256.0, 39.8, 0.021, 0.235, 487.0, 40.0),
])
@pytest.mark.clinical
def test_acute_asthma_oxygen_exchange_matches_ballester_1989(
    fio2, flow, vco2, vo2, paco2, shunt, low_flow, pao2, sem,
):
    """Table 5: five patients on air and after 20 min of 100% oxygen.

    Use the measured flow, air-breathing metabolism (VO2 and VCO2 were not
    reported on 100% O2), shunt, and low V/Q perfusion, with ventilation set
    for the measured PaCO2. Hb was not reported, so the default is used. Bands
    are 2 SEM.
    """
    model = RespiratoryModel(Patient(age=40, weight=62, height=157, sex="female"))
    model.vco2, model.rq = vco2, vco2 / vo2
    model.baseline_co_l_min = flow
    model.low_vq_awake = low_flow
    model.moderate_vq_awake = 0.0
    model.state.p_alveolar_co2 = paco2
    model.equilibrate_oxygen(fio2)
    model.equilibrate_blood_gases(flow, vco2 / 1000.0)
    tidal_volume = model.vd_deadspace + model.co2_constant * vco2 / paco2 / 12.0
    for _ in range(1200):
        state = model.step(
            1.0, ce_prop=0, ce_remi=0, ce_roc=10, measured_breaths=True,
            mech_rr=12, mech_vt_l=tidal_volume, fio2=fio2,
            cardiac_output=flow, shunt_fraction=shunt,
        )
    assert state.pa_co2 == pytest.approx(paco2, abs=0.5)
    assert state.p_arterial_o2 == pytest.approx(pao2, abs=2.0 * sem)


@pytest.mark.invariant
def test_low_vq_oxygen_gradient_matches_pressure_perturbation():
    model = RespiratoryModel(Patient(age=65, copd_severity=1))
    for rq in (0.7, 0.875, 1.0):
        model.rq = rq
        for pressure in (40.0, 100.0, 250.0, 700.0):
            low = model._low_vq_oxygen(pressure, 0.15, 14.0, 26.8)
            epsilon = 1e-3
            above = model._low_vq_oxygen(pressure + epsilon, 0.15, 14.0, 26.8)
            below = model._low_vq_oxygen(pressure - epsilon, 0.15, 14.0, 26.8)
            assert low is not None and above is not None and below is not None
            assert low[3:] == pytest.approx(
                ((above[1] - below[1]) / (2 * epsilon), (above[2] - below[2]) / (2 * epsilon)),
                rel=1e-5, abs=1e-8,
            )


@pytest.mark.clinical
@pytest.mark.invariant
def test_sustained_pressure_has_a_recruitment_ceiling_across_step_sizes():
    traces = []
    # Rothen 1993: normalized reduction in CT atelectatic area at 20, 30, 40.
    # CT area constrains pressure response, not absolute gas volume or shunt.
    for dt in (0.01, 0.1, 1.0):
        aeration = LungAeration(Patient(), recruited=0.65)
        aeration.unconscious = 1.0
        lung = RespiratoryMechanics(aeration=aeration)
        vent = AnesthesiaVentilator()
        vent.update_settings(mode="PCV", peep=5, p_insp=15, rr=3, ie="1:1")
        vent.step(0.1, lung, "vent")  # Establish the absolute-volume reference.
        recruited = []
        for pressure, seconds in ((20, 120), (30, 60), (40, 60), (5, 40)):
            vent.update_settings(mode="PCV", peep=5, p_insp=pressure - 5, rr=3, ie="1:1")
            for _ in range(round(seconds / dt)):
                before = vent.volume
                vent.step(dt, lung, "vent", collect_samples=True)
                assert vent.volume - before == pytest.approx(
                    sum(sample[1] for sample in vent.samples), abs=1e-11)
            recruited.append(aeration.recruited)
        opened = [(value - 0.65) / 0.35 for value in recruited[:3]]
        assert opened == pytest.approx((0.078, 0.453, 0.875), abs=0.04)
        assert recruited[3] == pytest.approx(recruited[2], abs=0.001)
        traces.append(recruited)
    for trace in traces[1:]:
        assert trace == pytest.approx(traces[0], abs=1e-10)


@pytest.mark.clinical
@pytest.mark.invariant
def test_inert_gas_slows_recollapse_without_changing_bulk_compliance():
    """Rothen 1995: nitrogen delays CT collapse recurrence after recruitment."""
    traces = []
    for dt in (0.05, 0.2, 1.0):
        outcomes = []
        for nitrogen in (0.0, 0.6):
            aeration = LungAeration(Patient(), recruited=0.65)
            aeration.unconscious = 1.0
            aeration.inert_fraction = nitrogen
            values = []
            for pressure, seconds in ((45.0, 40), (0.0, 300), (0.0, 2100)):
                for _ in range(round(seconds / dt)):
                    aeration.advance(dt, pressure * dt)
                values.append(aeration.atelectatic / 0.35)
            outcomes.append(values)
            if nitrogen == 0.0:
                oxygen_compliance = aeration.static_mechanics(aeration.relaxed_volume)[1]
            else:
                assert aeration.static_mechanics(aeration.relaxed_volume)[1] == pytest.approx(oxygen_compliance)
        oxygen, mixed = outcomes
        assert oxygen[0] < 0.05 and mixed[0] < 0.05
        assert oxygen[1] > 0.9
        assert 0.1 < mixed[2] < 0.3
        assert mixed[2] < 0.3 * oxygen[2]
        traces.append((*oxygen, *mixed))
    for trace in traces[1:]:
        assert trace == pytest.approx(traces[0], abs=1e-9)


@pytest.mark.invariant
def test_changing_aeration_and_peep_conserves_volume_and_stiffens_at_high_inflation():
    aeration = LungAeration(Patient(), recruited=0.7)
    aeration.unconscious = 1.0
    lung = RespiratoryMechanics(aeration=aeration)
    vent = AnesthesiaVentilator()
    vent.update_settings(mode="PCV", peep=5, p_insp=35, rr=6, ie="1:1")
    vent.step(0.1, lung, "vent", collect_samples=True)
    recruited_compliances = []
    for i in range(300):
        if i == 150:
            vent.update_settings(peep=10)
        before = vent.volume
        vent.step(0.1, lung, "vent", collect_samples=True)
        assert vent.volume - before == pytest.approx(sum(sample[1] for sample in vent.samples), abs=1e-12)
        if aeration.recruited > 0.95:
            recruited_compliances.append(lung.compliance)
    assert aeration.recruited > 0.95
    assert min(recruited_compliances) < 0.9 * max(recruited_compliances)


def test_patient_lung_volume_sets_apnea_reserve_and_shunt_limits_oxygen_rescue():
    def seconds_to_desaturation(weight):
        patient = Patient(weight=weight, height=170)
        model = RespiratoryModel(patient)
        model.equilibrate_oxygen(1.0)
        seconds = 0
        while model.state.sao2 >= 90.0:
            model.step(1.0, ce_prop=0, ce_remi=0, ce_roc=10, airway_patency=0,
                       blood_volume_ml=5000, metabolic_factor=70.0 / weight)
            seconds += 1
        return model.frc, seconds

    (lean_frc, lean_seconds), (heavier_frc, heavier_seconds) = (
        seconds_to_desaturation(55), seconds_to_desaturation(90))
    assert heavier_frc < lean_frc
    assert heavier_seconds < lean_seconds - 60

    saturation = []
    for shunt in (0.0, 0.4):
        model = RespiratoryModel(Patient())
        for _ in range(300):
            state = model.step(1.0, ce_prop=0, ce_remi=0, ce_roc=10, fio2=1.0,
                               mech_rr=12, mech_vt_l=0.5, measured_breaths=True, shunt_fraction=shunt)
        saturation.append(state.sao2)
    assert saturation[0] > 99.0 and saturation[1] < 95.0


@pytest.mark.invariant
def test_awake_atelectasis_clearance_gating_and_step_size_invariance():
    """Postoperative atelectasis does not clear while unconscious, apneic, or intubated,
    and awake clearance is invariant across step sizes."""
    traces = []
    for dt in (0.05, 0.2, 1.0):
        for unconscious, breathing, glottis in (
            (1.0, True, True),
            (0.0, False, True),
            (0.0, True, False),
        ):
            gated = LungAeration(Patient(surgical_site="other"), recruited=0.9, atelectatic=0.30)
            gated.unconscious = unconscious
            gated.spontaneous_breathing = breathing
            gated.glottic_intact = glottis
            for _ in range(round(60.0 / dt)):
                gated.advance(dt, 4.0 * dt)
            assert gated.atelectatic >= 0.30 - 1e-12

        step_row = []
        for site in ("other", "lower_abdominal", "upper_abdominal"):
            aeration = LungAeration(Patient(weight=70.0, height=170.0, surgical_site=site),
                                    recruited=0.9, atelectatic=0.30)
            aeration.spontaneous_breathing = True
            for _ in range(round(300.0 / dt)):
                aeration.advance(dt, 0.0)
            step_row.append(aeration.atelectatic)
        traces.append(tuple(step_row))

    for trace in traces[1:]:
        assert trace == pytest.approx(traces[0], abs=1e-10)


@pytest.mark.clinical
def test_strandberg_1986_and_eichenberger_2002_postoperative_atelectasis_clearance():
    """Strandberg 1986 Table 2 and Table 4 (~42% and ~11% left at 1 h and 24 h after hernia
    repair vs ~64% and ~19% after cholecystectomy), Putensen-Himmer 1992 (6 h), and
    Eichenberger 2002 (24 h persistence at BMI 46.5)."""
    site_1h, site_6h, site_24h = {}, {}, {}
    for site in ("other", "lower_abdominal", "upper_abdominal"):
        aeration = LungAeration(Patient(weight=70.0, height=170.0, surgical_site=site),
                                recruited=0.9, atelectatic=0.30)
        aeration.spontaneous_breathing = True
        for _ in range(60):
            aeration.advance(60.0, 0.0)
        site_1h[site] = aeration.atelectatic
        for _ in range(5 * 60):
            aeration.advance(60.0, 0.0)
        site_6h[site] = aeration.atelectatic
        for _ in range(18 * 60):
            aeration.advance(60.0, 0.0)
        site_24h[site] = aeration.atelectatic

    assert 0.34 * 0.30 < site_1h["other"] < 0.48 * 0.30
    assert 0.60 * 0.30 < site_1h["upper_abdominal"] < 0.78 * 0.30
    assert site_1h["other"] < site_1h["lower_abdominal"] < site_1h["upper_abdominal"]
    assert site_6h["other"] < site_6h["lower_abdominal"] < site_6h["upper_abdominal"] < 0.10

    assert site_24h["other"] / 0.30 == pytest.approx(0.11, abs=0.04)
    assert site_24h["upper_abdominal"] / 0.30 == pytest.approx(0.19, abs=0.05)
    assert site_24h["other"] < site_24h["lower_abdominal"] < site_24h["upper_abdominal"]

    recruited_residual = LungAeration(Patient(surgical_site="upper_abdominal"),
                                      recruited=0.9, atelectatic=site_24h["upper_abdominal"])
    recruited_residual.spontaneous_breathing = True
    for _ in range(40):
        recruited_residual.advance(1.0, 45.0)
    assert recruited_residual.atelectatic < 0.02

    # Strandberg 1986 Table 2: collapse formed during spontaneous unintubated anesthesia
    # populates the same 24-h persistent component as intubated paralyzed anesthesia.
    retained_24h = []
    for spont, glottis in ((False, False), (True, True)):
        formed = LungAeration(Patient(surgical_site="upper_abdominal"), recruited=1.0, atelectatic=0.0)
        formed.inert_fraction = 0.0
        formed.unconscious = 0.85
        formed.spontaneous_breathing = spont
        formed.glottic_intact = glottis
        for _ in range(30):
            formed.advance(10.0, 0.0)
        peak_formed = formed.atelectatic
        assert peak_formed > 0.25
        formed.unconscious = 0.0
        formed.spontaneous_breathing = True
        formed.glottic_intact = True
        formed.inert_fraction = 0.79
        for _ in range(24 * 60):
            formed.advance(60.0, 0.0)
        retained_24h.append(formed.atelectatic / peak_formed)
    assert retained_24h[1] == pytest.approx(retained_24h[0], abs=0.01)
    assert retained_24h[1] == pytest.approx(0.19, abs=0.05)

    # Eichenberger 2002: morbid obesity (BMI 46.5) retains postoperative atelectasis at 24 h.
    obese = LungAeration(Patient(weight=134.0, height=170.0, surgical_site="lower_abdominal"),
                         recruited=0.9, atelectatic=0.30)
    obese.spontaneous_breathing = True
    for _ in range(24 * 60):
        obese.advance(60.0, 0.0)
    assert obese.atelectatic == pytest.approx(0.30, abs=1e-6)


@pytest.mark.clinical
def test_ostberg_2019_nonabdominal_peep7_preserves_postop_oxygenation(engine_factory, advance_time):
    """Östberg 2019: nonabdominal surgery with intraoperative PEEP 7 (BMI < 25)
    preserves ~40-min room-air PaO2/FiO2 near awake baseline despite 100% O2 emergence."""
    awake = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1),
        start=True, age=50, weight=74, height=175, surgical_site="other",
    )
    advance_time(awake, 10.0, dt=1.0, monitors=False)
    awake_pf = awake.state.pao2 / 0.21

    postop = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", rng_seed=1),
        start=True, age=50, weight=74, height=175, surgical_site="other",
    )
    postop.set_vent_settings(mode="VCV", vt=0.50, rr=12, peep=7, ie="1:2")
    advance_time(postop, 360.0, dt=5.0, monitors=False)
    postop.set_fgf(10.0, 0.0)
    postop.set_drug_rate("propofol", 0.0)
    postop.set_drug_rate("remi", 0.0)
    for _ in range(240):
        if postop.state.bis > 70.0 and postop.resp.state.mv > 1.0:
            postop.set_vent_power(False)
        if postop.state.bis > 80.0 and postop.resp.state.mv > 3.0:
            break
        advance_time(postop, 5.0, dt=5.0, monitors=False)
    postop.set_airway_mode("None")
    advance_time(postop, 1800.0, dt=5.0, monitors=False)
    assert postop.state.pao2 / 0.21 == pytest.approx(awake_pf, abs=45.0)


@pytest.mark.invariant
def test_disconnected_spontaneous_effort_transmits_distending_pressure_to_aeration():
    """Unconnected spontaneous breathing transmits negative-pressure distension into LungAeration."""
    recruited = []
    for effort_rr, effort_vt in ((18.0, 1.4), (0.0, 0.0)):
        aeration = LungAeration(Patient(), recruited=0.65)
        aeration.unconscious = 1.0
        aeration.pressure_transmission = 0.0
        lung = RespiratoryMechanics(aeration=aeration)
        lung.effort.set_drive(effort_rr, effort_vt)
        vent = AnesthesiaVentilator()
        for _ in range(300):
            vent.step(0.1, lung, None)
        recruited.append(aeration.recruited)
    assert recruited[0] > recruited[1] + 0.02


@pytest.mark.clinical
def test_morbid_obesity_peep_atelectasis_and_compliance(engine_factory, advance_time):
    """Morbid obesity raises closing pressure so PEEP 5 on FiO2 1.0 still forms atelectasis,
    while preserving PEEP 5 reference compliance without double-applying collapse and staying
    within Behazin 2010 / Pelosi 1998 ZEEP compliance bounds (32 +/- 8 mL/cmH2O at BMI 48.5).
    """
    obese = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1),
        start=True, weight=130.0, height=170.0,
    )
    obese.set_fgf(10.0, 0.0)
    obese.set_vent_settings(mode="VCV", rr=12.0, vt=0.5, peep=5.0, ie="1:2")
    advance_time(obese, 300.0, dt=1.0, monitors=False)
    assert obese.aeration.atelectatic > 0.08
    assert obese.aeration.shunt_fraction > 0.015

    peep5 = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1),
        start=True, age=40, weight=140.0, height=170.0, sex="male",
    )
    zeep = copy.deepcopy(peep5)
    for eng, peep in ((peep5, 5.0), (zeep, 0.0)):
        eng.set_fgf(3.0, 7.0)
        eng.set_vent_settings(mode="VCV", rr=12.0, vt=0.5, peep=peep, ie="1:2", p_max=50.0)
        advance_time(eng, 300.0, dt=1.0, monitors=False)
    assert peep5.aeration.recruited >= 0.88
    assert 0.032 <= peep5.resp_mech.compliance <= 0.042
    assert 0.024 <= zeep.resp_mech.compliance <= 0.040
    assert zeep.resp_mech.compliance < peep5.resp_mech.compliance


@pytest.mark.clinical
def test_bronchospasm_hyperoxia_ballester_1989(engine_factory, advance_time):
    """Ballester 1989: moderate awake asthma on 100% O2 roughly doubles low-V/Q perfusion and raises shunt ~1%."""
    ballester = engine_factory(
        config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1),
        start=True, age=40, weight=62.0, height=157.0, sex="female",
    )
    ballester.set_bronchospasm(0.55)
    ballester.set_airway_mode(AirwayType.MASK)
    ballester.set_fgf(0.0, 15.0)
    advance_time(ballester, 300.0, dt=5.0, monitors=False)
    air_low_vq = ballester.resp.low_vq_fraction
    air_shunt = ballester.aeration.shunt_fraction
    air_paco2 = ballester.state.pa_co2

    ballester.set_fgf(15.0, 0.0)
    advance_time(ballester, 1200.0, dt=5.0, monitors=False)
    assert 0.09 <= air_low_vq <= 0.16
    assert ballester.resp.low_vq_fraction > 1.45 * air_low_vq
    assert 0.005 < ballester.aeration.shunt_fraction - air_shunt < 0.035
    assert 407.0 <= ballester.state.pao2 <= 567.0  # 487 +/- 2 SEM (40 mmHg)
    assert 1.5 <= ballester.state.pa_co2 - air_paco2 <= 5.5


@pytest.mark.clinical
def test_bronchospasm_hyperoxia_rodriguez_roisin_1989(engine_factory, advance_time):
    """Rodríguez-Roisin 1989: mechanically ventilated status asthmaticus on 100% O2 raises inert-gas shunt
    from ~1.5% to ~8.3% and PaCO2 by ~+4.9 mmHg, with slow clearance until bronchospasm resolves."""
    rr89 = engine_factory(
        config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1),
        start=True, age=45, weight=70.0, height=170.0, sex="male", baseline_rr=0.0,
    )
    rr89.set_airway_mode(AirwayType.ETT)
    rr89.set_bronchospasm(1.0)
    rr89.set_vent_settings(mode="VCV", rr=12.0, vt=0.55, peep=5.0, ie="1:3", p_max=60.0)
    rr89.set_vent_power(True)
    rr89.set_fgf(2.025, 7.975)
    advance_time(rr89, 300.0, dt=5.0, monitors=False)
    base_low_vq = rr89.resp.low_vq_fraction
    base_shunt = rr89.aeration.bronch_absorption_shunt
    ctrl = copy.deepcopy(rr89)

    rr89.set_fgf(10.0, 0.0)
    advance_time(rr89, 1800.0, dt=5.0, monitors=False)
    advance_time(ctrl, 1800.0, dt=5.0, monitors=False)
    assert rr89.resp.low_vq_fraction > base_low_vq + 0.04
    assert 0.045 <= rr89.aeration.bronch_absorption_shunt - base_shunt <= 0.085
    assert 2.0 <= rr89.state.pa_co2 - ctrl.state.pa_co2 <= 7.0

    # Lowering FiO2 alone behind persistent severe bronchospasm clears absorption shunt only slowly.
    shunt_peak = rr89.aeration.bronch_absorption_shunt
    rr89.set_fgf(2.025, 7.975)
    advance_time(rr89, 120.0, dt=5.0, monitors=False)
    for _ in range(180):
        rr89.aeration.advance(6.0, rr89.state.paw_mean * 6.0)
    assert rr89.aeration.bronch_absorption_shunt > 0.60 * shunt_peak

    # Relieving bronchospasm clears absorption shunt cleanly.
    rr89.set_bronchospasm(0.0)
    advance_time(rr89, 120.0, dt=5.0, monitors=False)
    for _ in range(180):
        rr89.aeration.advance(6.0, rr89.state.paw_mean * 6.0)
    assert rr89.aeration.bronch_absorption_shunt < 0.005


@pytest.mark.clinical
@pytest.mark.invariant
def test_low_pressure_peep_reopening_separates_small_airway_compliance_from_dense_ct_shunt(
    engine_factory, advance_time,
):
    """Maisch 2008 / Pelosi 1999 / Reinius 2009: moderate PEEP (5-10 cmH2O) reopens low-pressure
    small airways and raises respiratory compliance before any high-pressure recruitment
    maneuver without clearing dense CT atelectatic shunt; a 40 cmH2O RM still adds
    post-RM compliance hysteresis and clears dense shunt; step-size invariant.
    """
    # 1. Pre-RM PEEP 0 -> 5 vs post-RM PEEP 5 hysteresis (Maisch 2008)
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1),
        start=True, age=45, weight=75.0, height=175.0, sex="male",
    )
    eng.set_fgf(1.5, 3.5)
    eng.set_vent_settings(mode="VCV", rr=12.0, vt=0.50, peep=0.0, ie="1:2", p_max=50.0)
    advance_time(eng, 180.0, dt=1.0, monitors=False)
    c_zeep = eng.resp_mech.compliance
    s_zeep = eng.aeration.small_airway_open

    eng.set_vent_settings(mode="VCV", rr=12.0, vt=0.50, peep=5.0, ie="1:2", p_max=50.0)
    advance_time(eng, 180.0, dt=1.0, monitors=False)
    c_peep5_pre = eng.resp_mech.compliance
    shunt_peep5_pre = eng.aeration.shunt_fraction
    s_peep5 = eng.aeration.small_airway_open

    assert s_peep5 > s_zeep + 0.35
    assert c_peep5_pre > c_zeep * 1.12
    # Dense CT atelectasis persists until high-pressure RM (Rothen 1993 / Reinius 2009)
    assert eng.aeration.atelectatic > 0.15
    assert shunt_peep5_pre > 0.03

    # High-pressure RM (40 cmH2O for 20 s) recruits dense CT collapse and adds hysteresis at PEEP 5
    for _ in range(20):
        eng.aeration.advance(1.0, 40.0)
    eng.set_vent_settings(mode="VCV", rr=12.0, vt=0.50, peep=5.0, ie="1:2", p_max=50.0)
    advance_time(eng, 60.0, dt=1.0, monitors=False)
    assert eng.aeration.atelectatic < 0.05
    assert eng.aeration.shunt_fraction < shunt_peep5_pre * 0.4
    assert eng.resp_mech.compliance > c_peep5_pre

    # 2. Morbid obesity (Reinius 2009 / Pelosi 1999): PEEP 10 improves compliance but does not clear dense atelectasis
    obese = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1),
        start=True, age=42, weight=132.0, height=170.0, sex="male",
    )
    obese.set_fgf(2.0, 3.0)
    obese.set_vent_settings(mode="VCV", rr=12.0, vt=0.50, peep=0.0, ie="1:2", p_max=55.0)
    advance_time(obese, 180.0, dt=1.0, monitors=False)
    c_ob_zeep = obese.aeration.static_compliance
    r_ob_zeep = obese.resp_mech.resistance
    obese.set_vent_settings(mode="VCV", rr=12.0, vt=0.50, peep=10.0, ie="1:2", p_max=55.0)
    advance_time(obese, 180.0, dt=1.0, monitors=False)
    assert obese.aeration.static_compliance > c_ob_zeep * 1.10
    assert obese.aeration.atelectatic > 0.15
    assert obese.resp_mech.resistance < r_ob_zeep - 1.2

    # 3. Step-size invariance for small-airway opening and closure
    fine = LungAeration(Patient(), recruited=0.9, atelectatic=0.25)
    coarse = LungAeration(Patient(), recruited=0.9, atelectatic=0.25)
    fine.unconscious = coarse.unconscious = 1.0
    for dt_s, model in ((0.1, fine), (1.0, coarse)):
        for _ in range(int(120.0 / dt_s)):
            model.advance(dt_s, 1.0 * dt_s)
        for _ in range(int(60.0 / dt_s)):
            model.advance(dt_s, 18.0 * dt_s)
        for _ in range(int(60.0 / dt_s)):
            model.advance(dt_s, 1.0 * dt_s)
    assert fine.small_airway_open == pytest.approx(coarse.small_airway_open, abs=1e-4)
    assert fine.static_compliance == pytest.approx(coarse.static_compliance, rel=1e-4)


@pytest.mark.invariant
def test_chest_wall_stiffening_does_not_reopen_small_airways(engine_factory, advance_time):
    """Chest-wall stiffening (pneumoperitoneum, MH, opioid rigidity) must not reopen small airways."""
    base_v = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=1.0, rng_seed=1),
        start=True,
    )
    base_v.set_vent_settings(rr=12, vt=0.45, peep=0.0, ie="1:2", mode="VCV")
    advance_time(base_v, 180.0, dt=1.0, monitors=False)
    sao0 = base_v.aeration.small_airway_open
    rec0 = base_v.aeration.recruited
    assert sao0 < 0.80 and rec0 < 0.95
    for label, action in (
        ("pneumo", lambda e: e.start_pneumoperitoneum(15.0)),
        ("mh", lambda e: e.start_malignant_hyperthermia()),
        ("opioid", lambda e: e.give_drug_bolus("fentanyl", 1500.0)),
    ):
        ce = copy.deepcopy(base_v)
        action(ce)
        advance_time(ce, 90.0, dt=1.0, monitors=False)
        assert ce.state.paw_peak > base_v.state.paw_peak + 1.5, f"{label} did not raise Paw"
        assert ce.aeration.small_airway_open <= sao0 + 0.02, f"{label} reopened small airways"
        assert ce.aeration.recruited <= rec0 + 0.01, f"{label} recruited atelectasis"


@pytest.mark.invariant
def test_obstructed_expiration_is_scooped_and_flow_limited():
    # Negative expiratory pressure increases flow through a fixed resistance,
    # but cannot increase flow once the expiratory ceiling is reached.
    normal, obstructed = [], []
    for pressure in (0.0, -5.0, -10.0):
        lung = RespiratoryMechanics(compliance=0.05, resistance=30.0)
        lung.volume = 0.5
        normal.append(lung.pressure_segment((pressure, 0.0)).volume(0.05))
        lung.bronchospasm, lung.bronch_resistance = 1.0, 20.0
        parameters = lung.expiration_parameters((pressure, 0.0), (0.0, 0.0), 0.0)
        segment = ExpiratorySegment(lung, (pressure, 0.0), (0.0, 0.0), 0.0, parameters)
        obstructed.append(segment.volume(0.05))
        assert segment.paw(0.05) == pressure
    assert normal[2] < normal[1] < normal[0]
    assert obstructed == pytest.approx([obstructed[0]] * 3, abs=1e-12)

    # An effort drawing gas before the ventilator triggers uses inspiratory
    # resistance, rather than the additional narrowing of the expiratory limb.
    drive = (20.0, 0.0)
    parameters = lung.expiration_parameters((0.0, 0.0), drive, 1.0)
    incoming = ExpiratorySegment(lung, (0.0, 0.0), drive, 1.0, parameters)
    assert incoming.volume(0.05) == pytest.approx(lung.pressure_segment((0.0, 0.0), drive, 1.0).volume(0.05))

    lung = RespiratoryMechanics(compliance=0.05, resistance=30.0)
    lung.volume, lung.viscoelastic_ratio = 0.5, 0.0
    lung.bronchospasm, lung.bronch_resistance = 1.0, 20.0
    vent = AnesthesiaVentilator()
    samples = []
    for _ in range(1000):
        before = lung.volume
        vent.step(0.01, lung, "spontaneous", collect_samples=True)
        assert lung.volume - before == pytest.approx(sum(row[1] for row in vent.samples), abs=1e-12)
        samples.extend(vent.samples)
    flows = [-min(samples, key=lambda row: abs(row[4] - volume))[3] for volume in (0.1, 0.2, 0.4)]
    chord = flows[0] + (flows[2] - flows[0]) / 3.0
    assert flows[1] < 0.98 * chord


@pytest.mark.invariant
def test_longer_expiration_and_bronchospasm_relief_reduce_intrinsic_peep_across_step_sizes(
    engine_factory, advance_time,
):
    traces = []
    patient = Patient()
    for dt in (0.01, 0.1, 1.0):
        aeration = LungAeration(patient, recruited=0.9, atelectatic=LungAeration.INDUCTION_ATELECTASIS)
        aeration.unconscious = 1.0
        lung = RespiratoryMechanics(resistance=patient.airway_resistance(), aeration=aeration)
        vent = AnesthesiaVentilator()
        trace = []
        for rr, ie, bronch in ((24, "1:1", 1.0), (24, "1:4", 1.0), (8, "1:4", 1.0), (24, "1:1", 0.0)):
            lung.bronchospasm = bronch
            lung.bronch_resistance = 20.0 * bronch
            lung.resistance = patient.airway_resistance() + 20.0 * bronch
            vent.update_settings(mode="VCV", rr=rr, tv=500, ie=ie, peep=5, p_max=60)
            for _ in range(round(60 / dt)):
                vent.step(dt, lung, "vent")
            trace.append((vent.monitors.auto_peep, aeration.frc, vent.monitors.tv_exp))
        traces.append(trace)
    for trace in traces[1:]:
        for actual, reference in zip(trace, traces[0], strict=True):
            assert actual == pytest.approx(reference, abs=1e-8)

    engine = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=123), start=True)
    engine.give_drug_bolus("roc", 0.8 * engine.patient.weight)
    eng_trace = []
    for rr, ie, bronch in ((24, "1:1", 1.0), (24, "1:4", 1.0), (8, "1:4", 1.0), (24, "1:1", 0.0)):
        engine.set_bronchospasm(bronch)
        engine.set_vent_settings(mode="VCV", rr=rr, vt=0.5, ie=ie, peep=5, p_max=60)
        advance_time(engine, 60.0, dt=1.0, monitors=False)
        eng_trace.append((engine.vent.monitors.auto_peep, engine.aeration.frc, engine.state.vt))
    short, longer, slow, relieved = eng_trace
    assert short[0] > 5.0
    assert longer[0] < 0.75 * short[0]
    assert longer[1] < short[1] - 0.2
    assert slow[0] < 0.3 * longer[0]
    assert relieved[0] < 0.5 * short[0]
    assert relieved[1] < short[1] - 0.3
    assert all(endpoint[2] == pytest.approx(500.0, abs=2.0) for endpoint in eng_trace)


@pytest.mark.clinical
def test_copd_mechanics_match_lourens_2000_time_constants_and_passive_flow_limitation(engine_factory, advance_time):
    """Lourens 2000 and Jubran 1995: COPD keeps inspiratory RC moderate while dynamic
    expiratory collapse extends RCexp to ~1.1-1.6 s in moderate and >2.4 s in severe COPD,
    producing passive ZEEP expiratory flow limitation in severe disease.
    """
    results = {}
    for sev in (0.0, 0.5, 1.0):
        eng = engine_factory(
            config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1),
            start=True, age=65, weight=70.0, height=170.0, sex="male", copd_severity=sev,
        )
        eng.give_drug_bolus("roc", 70.0)
        eng.set_vent_settings(mode="VCV", rr=12.0, vt=0.5, peep=0.0, ie="1:2", p_max=60.0)
        advance_time(eng, 120.0, dt=1.0, monitors=False)
        lung = eng.resp_mech
        lung.volume = 0.5
        _, _, limited_high = lung.expiration_parameters((0.0, 0.0), (0.0, 0.0), 1.0)
        lung.volume = 0.1
        r_exp_low, r_ceil_low, _ = lung.expiration_parameters((0.0, 0.0), (0.0, 0.0), 1.0)
        results[sev] = (
            lung.compliance,
            lung.resistance * lung.compliance,
            r_exp_low * lung.compliance,
            r_ceil_low * lung.compliance,
            limited_high,
        )
    # Compliance rises modestly (+15% nominal) in severe COPD.
    assert 1.10 < results[1.0][0] / results[0.0][0] < 1.45
    assert results[0.5][1] < 0.90 and results[1.0][1] < 1.25
    assert 1.05 <= results[0.5][2] <= 1.75
    assert results[1.0][2] >= 2.40 and results[1.0][3] >= 3.0
    assert not results[0.0][4] and results[1.0][4]


@pytest.mark.clinical
def test_pregnancy_and_obesity_chest_wall_separation(engine_factory, advance_time):
    """Term pregnancy stiffens chest wall with unchanged static lung compliance (Gee 1967; Marx 1970);
    severe obesity preserves total reference_compliance while scaling distending recoil (Pelosi 1998;
    Behazin 2010)."""
    norm = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1),
        start=True, sex="female", weight=65.0, height=165.0,
    )
    preg = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1),
        start=True, sex="female", weight=65.0, height=165.0, gestational_age_weeks=38.0,
    )
    ob = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=1),
        start=True, sex="male", weight=140.0, height=170.0,
    )
    assert preg.aeration.baseline_chest_wall_stiffness > 1.15
    assert preg.aeration.distending_recoil_scale == pytest.approx(1.0)
    assert ob.aeration.baseline_chest_wall_stiffness > 1.10
    assert ob.aeration.distending_recoil_scale < 0.85
    assert ob.resp_mech.reference_compliance == pytest.approx(ob.patient.respiratory_compliance(), rel=1e-6)

    # Term pregnancy at ZEEP does not falsely boost small_airway_open above non-pregnant baseline.
    for e in (norm, preg):
        e.set_vent_settings(mode="VCV", rr=12.0, vt=0.45, peep=0.0, ie="1:2")
        advance_time(e, 90.0, dt=2.0, monitors=False)
    assert preg.aeration.small_airway_open <= norm.aeration.small_airway_open + 0.05


@pytest.mark.clinical
@pytest.mark.invariant
def test_loring_2014_and_fahy_1995_additive_pneumoperitoneum_elastance_across_bmi(engine_factory, advance_time):
    """Loring 2014 (Table 1, PEEP 7: +9.2 cmH2O/L Ecw at 15 mmHg IAP, EL unchanged) and Fahy 1995:
    pneumoperitoneum adds chest-wall elastance rather than multiplying obese baseline elastance,
    so obese patients experience a smaller relative compliance drop and non-inflated delta-Ers."""
    deltas_e = []
    rel_c = []
    for bmi_wt in (66.0, 125.0):
        eng = engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=1.0, rng_seed=1),
            start=True, age=45.0, weight=bmi_wt, height=170.0, sex="male",
        )
        eng.set_vent_settings(mode="VCV", vt=0.50, rr=12.0, peep=7.0, ie="1:2")
        advance_time(eng, 120.0, dt=2.0, monitors=False)
        c0 = eng.aeration.static_compliance
        eng.start_pneumoperitoneum(15.0)
        advance_time(eng, 240.0, dt=2.0, monitors=False)
        assert eng.aeration.chest_wall_elastance_add > 1.0
        c1 = eng.aeration.static_compliance
        deltas_e.append((1.0 / c1) - (1.0 / c0))
        rel_c.append(c1 / c0)
    assert deltas_e[0] == pytest.approx(deltas_e[1], rel=0.10)
    assert 6.5 <= deltas_e[1] <= 11.0
    assert rel_c[1] > rel_c[0] + 0.05

    # Loring 2014 / Valenza 2007 / Mazzinari 2020: higher PEEP partially unloads
    # pneumoperitoneum diaphragmatic elastance and raises compliance; supine pneumoperitoneum
    # also adds modest ohmic airway resistance (Fahy 1995; Valenza 2007; Sprung 2002),
    # and paused PEEP adjustments sync elastance immediately.
    eng_peep = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=1.0, rng_seed=1),
        start=True, age=45.0, weight=125.0, height=170.0, sex="male",
    )
    eng_peep.set_vent_settings(mode="VCV", vt=0.50, rr=12.0, peep=0.0, ie="1:2")
    advance_time(eng_peep, 90.0, dt=2.0, monitors=False)
    r_pre = eng_peep.resp_mech.reference_resistance
    eng_peep.start_pneumoperitoneum(15.0)
    advance_time(eng_peep, 242.0, dt=2.0, monitors=False)
    # Pause during expiration so set_vent_settings rebases PEEP immediately.
    while eng_peep.vent.inspiring:
        advance_time(eng_peep, 0.5, dt=0.5, monitors=False)
    e_zeep = eng_peep.aeration.chest_wall_elastance_add
    r_zeep = eng_peep.resp_mech.reference_resistance
    assert r_zeep > r_pre + 1.5
    eng_peep.running = False
    eng_peep.set_vent_settings(mode="VCV", vt=0.50, rr=12.0, peep=12.0, ie="1:2")
    assert eng_peep.aeration.chest_wall_elastance_add < e_zeep - 2.0
    assert eng_peep.resp_mech.reference_resistance < r_zeep
    # Concave PEEP unloading reduces elastance ~18-24% from ZEEP to PEEP 5 at 12 mmHg.
    pneumo_12 = PneumoperitoneumModel()
    pneumo_12.iap_mmhg = 12.0
    e_p0 = pneumo_12.chest_wall_elastance_add_for_peep(0.0)
    e_p5 = pneumo_12.chest_wall_elastance_add_for_peep(5.0)
    assert 0.18 <= (e_p0 - e_p5) / e_p0 <= 0.24
    # Paused esophageal intubation drops lung PEEP to 0 and immediately re-syncs elastance.
    eng_peep.set_esophageal_intubation(True)
    assert eng_peep.aeration.chest_wall_elastance_add == pytest.approx(e_zeep, abs=0.05)

    # Closing-pressure elevation from pneumoperitoneum drives gas-absorption atelectasis
    # without collapsing small-airway opening mechanics at matched airway pressure (Loring 2014).
    obese_pt = Patient(age=45.0, weight=125.0, height=170.0, sex="male")
    a_ctl, a_lap = LungAeration(obese_pt), LungAeration(obese_pt)
    for a in (a_ctl, a_lap):
        a.unconscious = 1.0
        a.inert_fraction = 0.0
    a_lap.closing_pressure_add = 4.0
    for _ in range(180):
        a_ctl.advance(1.0, 5.0)
        a_lap.advance(1.0, 5.0)
    assert a_lap.small_airway_open == pytest.approx(a_ctl.small_airway_open, abs=1e-9)
    assert a_lap.atelectatic > a_ctl.atelectatic + 0.01


@pytest.mark.clinical
def test_hedenstierna_2020_age_bmi_shunt_and_elderly_zeep_oxygenation(engine_factory, advance_time):
    """Hedenstierna 2020 (n=243 CT): atelectasis rises with BMI across 18-30 then plateaus,
    and peaks near middle age (~47-50 yr) before tapering in older adults whose small airways
    close early and retain nitrogen. Bergman and Tien 1983 / Hedenstierna and Edmark 2015: airway
    opening pressure rises with BMI above 25. Weingarten 2010 / Tusman 1999: elderly ZEEP PPV
    retains realistic oxygenation while still improving on PEEP 5."""
    lean_mid = LungAeration(Patient(age=47, weight=58.0, height=170.0, sex="male"))
    norm_mid = LungAeration(Patient(age=47, weight=72.0, height=170.0, sex="male"))
    obese_35 = LungAeration(Patient(age=47, weight=101.0, height=170.0, sex="male"))
    obese_42 = LungAeration(Patient(age=47, weight=121.0, height=170.0, sex="male"))
    elderly = LungAeration(Patient(age=75, weight=72.0, height=170.0, sex="male"))

    assert lean_mid.atelectasis_shunt < norm_mid.atelectasis_shunt < obese_35.atelectasis_shunt
    # Above BMI 30 the CT slope flattens sharply compared with BMI 20 -> 25.
    slope_low = (norm_mid.atelectasis_shunt - lean_mid.atelectasis_shunt) / 5.0
    slope_high = (obese_42.atelectasis_shunt - obese_35.atelectasis_shunt) / 7.0
    assert slope_high < 0.35 * slope_low
    assert elderly.atelectasis_shunt < norm_mid.atelectasis_shunt

    resp_norm = RespiratoryModel(Patient(age=50, weight=70.0, height=170.0, sex="male"))
    resp_obese = RespiratoryModel(Patient(age=50, weight=101.0, height=170.0, sex="male"))
    assert 6.0 <= resp_norm.airway_opening_pressure <= 8.0
    assert resp_obese.airway_opening_pressure > resp_norm.airway_opening_pressure + 3.0
    # Rothen 1998: obesity increases dependent low-V/Q airway closure.
    assert resp_obese.low_vq_closure > resp_norm.low_vq_closure + 0.015

    # Elderly ZEEP PPV at FiO2 0.5 preserves realistic P/F while responding to PEEP 5.
    base = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=123),
        start=True, age=75, weight=65.0, height=165.0, sex="male",
    )
    pao2_by_peep = []
    for peep in (0.0, 5.0):
        eng = copy.deepcopy(base) if peep == 0.0 else base
        eng.set_fgf(3.7, 6.3)
        eng.set_vent_settings(mode="VCV", vt=0.48, rr=12, peep=peep, ie="1:2")
        advance_time(eng, 600.0, dt=5.0, monitors=False)
        pao2_by_peep.append((eng.state.pao2, eng.state.fio2))
    pf_zeep = pao2_by_peep[0][0] / pao2_by_peep[0][1]
    pf_peep5 = pao2_by_peep[1][0] / pao2_by_peep[1][1]
    assert pf_zeep > 250.0
    assert pf_peep5 > pf_zeep + 30.0

    # Hedenstierna 2020 (Fig. 4): above BMI 30, P/F continues declining through BMI 45-50
    # from dependent airway closure and compressive atelectasis, and awake PaO2 is lower.
    awake_norm = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
        start=True, age=45.0, weight=72.0, height=170.0, sex="male",
    )
    awake_ob = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1),
        start=True, age=45.0, weight=130.0, height=170.0, sex="male",
    )
    advance_time(awake_norm, 30.0, dt=1.0, monitors=False)
    advance_time(awake_ob, 30.0, dt=1.0, monitors=False)
    assert awake_ob.state.pao2 < awake_norm.state.pao2 - 1.0

    pf_by_bmi = {}
    for wt in (101.0, 130.0):
        eng = engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=1.0, rng_seed=1),
            start=True, age=45.0, weight=wt, height=170.0, sex="male",
        )
        eng.set_fgf(2.4, 7.6)
        eng.set_vent_settings(mode="VCV", vt=0.50, rr=12.0, peep=0.0, ie="1:2")
        advance_time(eng, 1200.0, dt=5.0, monitors=False)
        pf_by_bmi[wt] = eng.state.pao2 / eng.state.fio2
    assert pf_by_bmi[130.0] < pf_by_bmi[101.0] - 25.0


@pytest.mark.clinical
@pytest.mark.invariant
def test_reinius_2009_and_talab_2009_morbid_obesity_recollapse_and_peep_protection(engine_factory, advance_time):
    """Reinius 2009 (n=30, BMI 45, FiO2 0.50): RM 55 cmH2O + ZEEP recollapses within 20 min
    (P/F 225 +/- 82) while RM + PEEP 10 preserves oxygenation (P/F 412 +/- 99). Talab 2009
    (n=58, BMI 38-45, FiO2 0.50, pneumoperitoneum): VCM + PEEP 5 recollapses near ZEEP while
    PEEP 10 holds recruitment open. Also checks dt-invariance of compressive recollapse."""
    def _post_rm_engine(weight_kg: float, dt: float = 1.0):
        eng = engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="tiva", dt=dt, rng_seed=1),
            start=True, age=40.0, weight=weight_kg, height=170.0, sex="male",
        )
        eng.set_fgf(3.7, 6.3)
        # Simulate recruitment maneuver clearing induction atelectasis.
        for _ in range(100):
            eng.aeration.advance(0.1, 5.5)
        return eng

    reinius_zeep = _post_rm_engine(130.0)
    reinius_peep10 = copy.deepcopy(reinius_zeep)
    reinius_zeep.set_vent_settings(mode="VCV", vt=0.55, rr=12.0, peep=0.0, ie="1:2")
    reinius_peep10.set_vent_settings(mode="VCV", vt=0.55, rr=12.0, peep=10.0, ie="1:2")
    advance_time(reinius_zeep, 900.0, dt=10.0, monitors=False)
    advance_time(reinius_peep10, 900.0, dt=10.0, monitors=False)
    assert reinius_zeep.aeration.atelectatic > 0.25
    assert reinius_zeep.state.pao2 / reinius_zeep.state.fio2 < 275.0
    assert reinius_peep10.aeration.atelectatic < 0.12
    assert reinius_peep10.state.pao2 / reinius_peep10.state.fio2 > 380.0

    # Talab 2009: under pneumoperitoneum on FiO2 0.50, PEEP 10 preserves recruitment much better than PEEP 5.
    talab_5 = _post_rm_engine(124.0)
    talab_10 = copy.deepcopy(talab_5)
    talab_5.set_vent_settings(mode="VCV", vt=0.50, rr=12.0, peep=5.0, ie="1:2")
    talab_10.set_vent_settings(mode="VCV", vt=0.50, rr=12.0, peep=10.0, ie="1:2")
    talab_5.start_pneumoperitoneum(13.0)
    talab_10.start_pneumoperitoneum(13.0)
    advance_time(talab_5, 900.0, dt=10.0, monitors=False)
    advance_time(talab_10, 900.0, dt=10.0, monitors=False)
    assert talab_5.aeration.atelectatic > talab_10.aeration.atelectatic + 0.10
    assert (talab_10.state.pao2 / talab_10.state.fio2) > (talab_5.state.pao2 / talab_5.state.fio2) + 80.0

    # Eichenberger 2002 / Reinius 2009 / Santesson 1976: steady_state post-induction atelectasis
    # scales upward above BMI 30, and post-RM PEEP 5 triggers end-expiratory compressive collapse
    # in class III obesity (BMI 42) even without pneumoperitoneum.
    assert LungAeration.induction_atelectasis(Patient(weight=70.0, height=170.0)) == pytest.approx(
        LungAeration.INDUCTION_ATELECTASIS
    )
    assert LungAeration.induction_atelectasis(Patient(weight=130.0, height=170.0)) > (
        LungAeration.INDUCTION_ATELECTASIS + 0.04
    )
    ob42_p5 = _post_rm_engine(121.4)
    ob42_p10 = copy.deepcopy(ob42_p5)
    ob42_p5.set_vent_settings(mode="VCV", vt=0.50, rr=12.0, peep=5.0, ie="1:2")
    ob42_p10.set_vent_settings(mode="VCV", vt=0.50, rr=12.0, peep=10.0, ie="1:2")
    advance_time(ob42_p5, 720.0, dt=10.0, monitors=False)
    advance_time(ob42_p10, 720.0, dt=10.0, monitors=False)
    assert ob42_p5.aeration.atelectatic > 0.18
    assert ob42_p10.aeration.atelectatic < 0.08
    assert (ob42_p10.state.pao2 / ob42_p10.state.fio2) > (ob42_p5.state.pao2 / ob42_p5.state.fio2) + 60.0

    # Step-size invariance for gas-independent compressive recollapse (dt = 0.05 vs 1.0 s)
    # including explicit end_expiratory_pressure sub-interval accumulation.
    pt = Patient(age=40.0, weight=130.0, height=170.0, sex="male")
    a_fine, a_coarse = LungAeration(pt, recruited=0.95, atelectatic=0.05), LungAeration(pt, recruited=0.95, atelectatic=0.05)
    for a in (a_fine, a_coarse):
        a.unconscious = 1.0
        a.inert_fraction = 0.50
    for _ in range(6000):
        a_fine.advance(0.05, 0.45, end_expiratory_pressure=5.0)
    for _ in range(300):
        a_coarse.advance(1.0, 9.0, end_expiratory_pressure=5.0)
    assert a_fine.atelectatic == pytest.approx(a_coarse.atelectatic, abs=1e-6)
    assert a_fine.atelectatic > 0.15


@pytest.mark.invariant
def test_trapped_collapse_static_recoil_stays_bounded():
    """Severe trapped volume above collapsed compliance produces finite, bounded static lung recoil."""
    aeration = LungAeration(Patient())
    # Collapse effective compliance via extreme chest-wall stiffness while large volume is trapped
    # above or below relaxed FRC.
    aeration.chest_wall_stiffness = 1e6
    recoil_hi, _ = aeration.static_mechanics(aeration.relaxed_volume + 1.8)
    recoil_lo, _ = aeration.static_mechanics(aeration.relaxed_volume - 0.5)
    assert math.isfinite(recoil_hi) and 20.0 < recoil_hi <= 66.0
    assert math.isfinite(recoil_lo) and -36.0 <= recoil_lo < -15.0


@pytest.mark.clinical
@pytest.mark.invariant
def test_loring_2014_transpulmonary_overdistension_and_smooth_ceiling():
    """Loring 2014: chest-wall stiffening raises static recoil linearly without adding
    parenchymal cubic overdistension, and tangent compliance stays continuous across
    the high-recoil ceiling."""
    aeration = LungAeration(Patient(age=45, weight=70.0, height=170.0, sex="male"))
    dv = 0.65
    v_test = aeration.relaxed_volume + dv
    aeration.chest_wall_stiffness = 1.0
    c_open = aeration.static_compliance
    r1, _ = aeration.static_mechanics(v_test)
    aeration.chest_wall_stiffness = 2.0
    c_stiff = aeration.static_compliance
    r2, _ = aeration.static_mechanics(v_test)
    expected_linear_delta = dv / c_stiff - dv / c_open
    assert (r2 - r1) == pytest.approx(expected_linear_delta, abs=0.25)

    # Sweep inflation well past the high-recoil bend and verify monotone recoil and smooth tangent compliance.
    sweep = [
        aeration.static_mechanics(aeration.relaxed_volume + 0.02 * step)
        for step in range(25, 110)
    ]
    assert sweep[-1][0] > 45.0
    for (r_prev, t_prev), (r_next, t_next) in pairwise(sweep):
        assert r_next > r_prev
        assert t_next > 0.0
        assert abs(t_next - t_prev) / max(t_prev, t_next) < 0.08


@pytest.mark.invariant
def test_obstructive_zeep_cpr_flow_clamps_to_zero():
    """Severe COPD under ZEEP and CPR clamps expiratory collapse flow smoothly to zero."""
    patient = Patient(age=65, weight=70.0, height=170.0, sex="male", copd_severity=1.0)
    aeration = LungAeration(patient)
    lung = RespiratoryMechanics(resistance=patient.airway_resistance(), aeration=aeration)
    lung.chronic_obstruction = 1.0
    lung.peep = 0.0
    lung.volume = -0.20
    params = lung.expiration_parameters(
        (0.0, 0.0), (0.0, 0.0), 1.0, cpr_pressure=40.0,
    )
    seg = ExpiratorySegment(
        lung, (0.0, 0.0), (0.0, 0.0), 1.0, params,
        cpr_pressure=(40.0, 0.0),
    )
    assert params[2]
    assert seg.flow(0.0) == pytest.approx(0.0, abs=1e-9)


def test_high_pressure_recruitment_clears_bronchospasm_absorption_shunt(engine_factory, advance_time):
    """High-pressure CPAP recruitment clears bronchospasm absorption shunt even on FiO2 1.0."""
    rec = engine_factory(config=SimulationConfig(mode="steady_state", dt=1.0, rng_seed=2), start=True)
    rec.set_fgf(10.0, 0.0, 0.0)
    rec.set_bronchospasm(0.85)
    advance_time(rec, 600.0, dt=1.0, monitors=False)
    shunt_before = rec.aeration.bronch_absorption_shunt
    assert shunt_before > 0.01
    rec.set_vent_settings(mode="CPAP", rr=0.0, vt=0.5, peep=40.0, ie="1:2")
    advance_time(rec, 30.0, dt=1.0, monitors=False)
    assert rec.aeration.bronch_absorption_shunt < shunt_before * 0.75


@pytest.mark.clinical
def test_pneumoperitoneum_atelectasis_andersson_2005(engine_factory, advance_time):
    """Andersson 2005: 14 mmHg pneumoperitoneum raises dependent airway closing pressure and
    absorption atelectasis at PEEP 5."""
    ctl = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    ctl.set_fgf(4.0, 0.0, 0.0)
    ctl.set_vent_settings(rr=12.0, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
    lap = copy.deepcopy(ctl)
    lap.start_pneumoperitoneum(14.0)
    advance_time(ctl, 1800.0, dt=5.0, monitors=False)
    advance_time(lap, 1800.0, dt=5.0, monitors=False)
    assert lap.aeration.closing_pressure_add > 2.5
    assert lap.aeration.atelectatic > ctl.aeration.atelectatic + 0.02


@pytest.mark.clinical
def test_volatile_and_milrinone_blunt_hpv_shunt(engine_factory, advance_time):
    """Lumb and Slinger 2015 / Beck 2001 / Kellow 1995 / Hedenstierna 2020: high-MAC
    sevoflurane and milrinone blunt HPV and raise parenchymal venous admixture, while basal
    induction atelectasis shunt stays invariant to volatile HPV inhibition."""
    # Basal atelectasis shunt is unaffected by HPV inhibition when extra/flooded shunt is absent.
    basal = LungAeration(Patient(age=45, weight=72.0, height=170.0, sex="male"))
    basal.atelectatic = 0.8
    basal.hpv_keep_factor = 1.0
    shunt_intact = basal.shunt_fraction
    basal.hpv_keep_factor = 0.65
    assert basal.shunt_fraction == pytest.approx(shunt_intact, abs=1e-9)

    base = engine_factory(config=SimulationConfig(mode="steady_state", rng_seed=1), start=True)
    base.set_fgf(4.0, 4.0, 0.0)
    base.aeration.extra_shunt = 0.20
    advance_time(base, 60.0, dt=2.0, monitors=False)
    tiva = copy.deepcopy(base)
    sevo = copy.deepcopy(base)
    milri = copy.deepcopy(base)
    sevo.set_vaporizer(6.0)
    milri.give_drug_bolus("milri", 50.0 * 70.0)
    milri.set_drug_rate("milri", 0.75)
    advance_time(tiva, 720.0, dt=5.0, monitors=False)
    advance_time(sevo, 720.0, dt=5.0, monitors=False)
    advance_time(milri, 720.0, dt=5.0, monitors=False)
    assert sevo.hemo.hpv_keep_factor < tiva.hemo.hpv_keep_factor - 0.15
    assert milri.hemo.hpv_keep_factor < tiva.hemo.hpv_keep_factor - 0.10
    assert sevo.aeration.shunt_fraction > tiva.aeration.shunt_fraction + 0.015
    assert milri.aeration.shunt_fraction > tiva.aeration.shunt_fraction + 0.010


@pytest.mark.clinical
@pytest.mark.invariant
def test_lundh_1984_dantzker_1975_high_fio2_closure_shunt_and_eep_absorption(engine_factory, advance_time):
    """Dantzker 1975 / Lundh and Hedenstierna 1984 / Edmark 2011: high FiO2 converts closing
    low-V/Q perfusion into reversible true shunt while conserving total impaired perfusion,
    halts during zero pulmonary perfusion, clears on recruitment, and evaluates gas-absorption
    atelectasis against end-expiratory pressure rather than mean airway pressure."""
    eng = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="balanced", dt=2.0, rng_seed=1),
        start=True, age=65.0, weight=70.0, height=172.5, sex="male",
    )
    eng.set_vent_settings(mode="VCV", vt=0.55, rr=11.0, peep=0.0, ie="1:2")
    stages = {}
    for label, o2_frac, dur_s in (("53", 0.53, 900.0), ("85", 0.85, 1200.0), ("29_ret", 0.29, 1200.0)):
        air = 12.0 * max(0.0, (1.0 - o2_frac) / 0.79)
        eng.set_fgf(12.0 - air, air, 0.0)
        advance_time(eng, dur_s, dt=5.0, monitors=False)
        stages[label] = (
            eng.aeration.shunt_fraction,
            eng.aeration.closure_absorption_shunt,
            eng.resp.low_vq_fraction,
            eng.state.pao2,
        )
    # Minimal closure shunt at FiO2 <= 0.53, reversible rise at FiO2 0.85 with conserved low-V/Q + shunt.
    assert stages["53"][1] < 0.002
    assert stages["85"][1] > 0.012
    assert stages["85"][0] > stages["53"][0] + 0.018
    assert stages["85"][2] < stages["53"][2] - 0.012
    assert (stages["85"][1] + stages["85"][2]) == pytest.approx(stages["53"][1] + stages["53"][2], abs=0.002)
    assert stages["29_ret"][1] < 0.002
    assert stages["29_ret"][0] < stages["85"][0] - 0.010

    # Standalone dt-invariance, zero-perfusion halt, and high-pressure recruitment clearance.
    vals_dt = []
    for dt in (0.05, 0.2, 1.0):
        ae = LungAeration(Patient(age=65.0, weight=70.0, height=172.5, sex="male"))
        ae.unconscious = 1.0
        ae.inert_fraction = 0.0
        for _ in range(round(600.0 / dt)):
            ae.advance(dt, 3.0 * dt, end_expiratory_pressure=0.0)
        vals_dt.append(ae.closure_absorption_shunt)
    assert vals_dt[0] > 0.02
    assert vals_dt[1] == pytest.approx(vals_dt[0], abs=1e-6)
    assert vals_dt[2] == pytest.approx(vals_dt[0], abs=1e-6)
    for _ in range(10):
        ae.advance(1.0, 45.0, end_expiratory_pressure=15.0)
    assert ae.closure_absorption_shunt < vals_dt[0] * 0.25

    ae_zero = LungAeration(Patient(age=65.0, weight=70.0, height=172.5, sex="male"))
    ae_zero.unconscious = 1.0
    ae_zero.inert_fraction = 0.0
    ae_zero.pulmonary_circulation = 0.0
    for _ in range(600):
        ae_zero.advance(1.0, 3.0, end_expiratory_pressure=0.0)
    assert ae_zero.closure_absorption_shunt == 0.0

    # End-expiratory pressure governs gas absorption: at PEEP 5 and FiO2 1.0, BMI 30
    # (closing_pressure 6.5 cmH2O) absorbs despite mean Paw ~8.2 cmH2O, whereas lean BMI 24 does not.
    lean_ae = LungAeration(Patient(age=40.0, weight=70.0, height=170.0, sex="male"), recruited=0.9, atelectatic=0.25)
    ob_ae = LungAeration(Patient(age=40.0, weight=87.0, height=170.0, sex="male"), recruited=0.9, atelectatic=0.25)
    for ae in (lean_ae, ob_ae):
        ae.unconscious = 1.0
        ae.inert_fraction = 0.0
        for _ in range(1200):
            ae.advance(1.0, 8.2, end_expiratory_pressure=5.0)
    assert lean_ae.atelectatic == pytest.approx(0.25, abs=1e-6)
    assert ob_ae.atelectatic > 0.32


@pytest.mark.clinical
@pytest.mark.invariant
def test_hyperoxic_absorption_shunt_transitions_and_emergence_recovery(engine_factory, advance_time):
    """Hyperoxic absorption shunt stays zero awake, builds smoothly under GA at high FiO2
    (attenuated by PEEP and age/BMI susceptibility), decays cleanly on FiO2 step-down, and
    clears back to zero on emergence while restoring awake PaO2."""
    # 1. Awake preoxygenation (FiO2 0.21 -> 1.0, unconscious = 0) produces zero hyperoxic shunt.
    ae_awake = LungAeration(Patient(age=65.0, weight=85.0, height=170.0, sex="male"))
    ae_awake.unconscious = 0.0
    ae_awake.inert_fraction = 0.0
    for _ in range(1200):
        ae_awake.advance(1.0, 2.0, end_expiratory_pressure=0.0)
    assert ae_awake.hyperoxic_absorption_shunt == 0.0

    # 2. Under GA at FiO2 1.0: susceptibility scales with age/BMI, PEEP 12 attenuates vs PEEP 5,
    #    zero perfusion halts growth, and dynamics are dt-invariant.
    ae_young = LungAeration(Patient(age=25.0, weight=64.0, height=170.0, sex="male"))
    ae_old_p5 = LungAeration(Patient(age=65.0, weight=85.0, height=170.0, sex="male"))
    ae_old_p12 = LungAeration(Patient(age=65.0, weight=85.0, height=170.0, sex="male"))
    ae_no_perf = LungAeration(Patient(age=65.0, weight=85.0, height=170.0, sex="male"))
    ae_no_perf.pulmonary_circulation = 0.0
    for ae, peep in ((ae_young, 5.0), (ae_old_p5, 5.0), (ae_old_p12, 12.0), (ae_no_perf, 5.0)):
        ae.unconscious = 1.0
        ae.inert_fraction = 0.0
        for _ in range(1800):
            ae.advance(1.0, (peep + 4.0), end_expiratory_pressure=peep)
    assert ae_no_perf.hyperoxic_absorption_shunt == 0.0
    assert ae_old_p5.hyperoxic_absorption_shunt > 0.045
    assert ae_young.hyperoxic_absorption_shunt < ae_old_p5.hyperoxic_absorption_shunt * 0.35
    assert ae_old_p12.hyperoxic_absorption_shunt < ae_old_p5.hyperoxic_absorption_shunt * 0.25

    dt_vals = []
    for dt in (0.05, 0.2, 1.0):
        ae_dt = LungAeration(Patient(age=65.0, weight=85.0, height=170.0, sex="male"))
        ae_dt.unconscious = 1.0
        ae_dt.inert_fraction = 0.0
        for _ in range(round(900.0 / dt)):
            ae_dt.advance(dt, 9.0 * dt, end_expiratory_pressure=5.0)
        dt_vals.append(ae_dt.hyperoxic_absorption_shunt)
    assert dt_vals[1] == pytest.approx(dt_vals[0], abs=1e-6)
    assert dt_vals[2] == pytest.approx(dt_vals[0], abs=1e-6)

    # 3. Intraoperative FiO2 step-down (1.0 -> 0.40 -> 0.21 under GA) decays smoothly with no NaN/overshoot.
    peak_ga = ae_old_p5.hyperoxic_absorption_shunt
    ae_old_p5.inert_fraction = 0.60  # FiO2 0.40
    for _ in range(1200):
        ae_old_p5.advance(1.0, 9.0, end_expiratory_pressure=5.0)
    after_040 = ae_old_p5.hyperoxic_absorption_shunt
    assert 0.0 < after_040 < peak_ga * 0.25
    ae_old_p5.inert_fraction = 0.79  # FiO2 0.21
    for _ in range(1200):
        ae_old_p5.advance(1.0, 9.0, end_expiratory_pressure=5.0)
    after_021_ga = ae_old_p5.hyperoxic_absorption_shunt
    assert 0.0 <= after_021_ga < after_040

    # 4. Emergence and awake recovery (unconscious 1 -> 0 on room air) clears hyperoxic shunt cleanly.
    ae_emerg = LungAeration(Patient(age=65.0, weight=85.0, height=170.0, sex="male"))
    ae_emerg.unconscious = 1.0
    ae_emerg.inert_fraction = 0.0
    for _ in range(1800):
        ae_emerg.advance(1.0, 9.0, end_expiratory_pressure=5.0)
    peak_emerg = ae_emerg.hyperoxic_absorption_shunt
    assert peak_emerg > 0.045
    ae_emerg.unconscious = 0.0
    ae_emerg.inert_fraction = 0.79
    for _ in range(1800):
        ae_emerg.advance(1.0, 1.0, end_expiratory_pressure=0.0)
    assert ae_emerg.hyperoxic_absorption_shunt < 1e-4

    # 5. Full engine integration: awake -> GA induction FiO2 1.0 -> step down to FiO2 0.40 -> awake recovery.
    eng = engine_factory(
        config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1),
        start=True, age=65.0, weight=85.0, height=170.0, sex="male",
    )
    advance_time(eng, 60.0, dt=5.0, monitors=False)
    pao2_awake = eng.state.pao2
    assert eng.aeration.hyperoxic_absorption_shunt == 0.0
    assert 65.0 < pao2_awake < 100.0
    eng.give_drug_bolus("propofol", 150.0)
    eng.set_vaporizer(2.0)
    eng.give_drug_bolus("roc", 50.0)
    eng.set_airway_mode("ETT")
    eng.set_vent_settings(mode="VCV", vt=0.52, rr=12.0, peep=5.0, ie="1:2")
    eng.set_vent_power(True)
    eng.set_fgf(12.0, 0.0, 0.0)  # FiO2 1.0
    advance_time(eng, 1800.0, dt=5.0, monitors=False)
    shunt_hi = eng.aeration.hyperoxic_absorption_shunt
    pao2_hi = eng.state.pao2
    assert shunt_hi > 0.040
    assert math.isfinite(pao2_hi) and 250.0 < pao2_hi < 520.0
    eng.set_fgf(3.0, 9.0, 0.0)  # FiO2 ~0.40
    advance_time(eng, 1200.0, dt=5.0, monitors=False)
    shunt_040 = eng.aeration.hyperoxic_absorption_shunt
    assert shunt_040 < shunt_hi * 0.35
    assert math.isfinite(eng.state.pao2) and 110.0 < eng.state.pao2 < 240.0
    # Emergence to room air clears hyperoxic absorption shunt back to zero.
    eng.set_vaporizer(0.0)
    eng.give_drug_bolus("sugammadex", 4.0 * 85.0)
    eng.set_fgf(0.0, 12.0, 0.0)
    advance_time(eng, 900.0, dt=5.0, monitors=False)
    eng.set_vent_power(False)
    eng.set_airway_mode("None")
    advance_time(eng, 1800.0, dt=5.0, monitors=False)
    assert eng.state.loc < 0.05
    assert eng.aeration.hyperoxic_absorption_shunt < 1e-3
    assert math.isfinite(eng.state.pao2) and eng.state.pao2 > pao2_awake - 15.0
    # Verify 3-unit V/Q distribution conservation (shares sum to _low_vq_share <= 1.0).
    assert len(eng.resp._low_vq_units) == 3
    assert sum(u.share for u in eng.resp._low_vq_units) == pytest.approx(eng.resp._low_vq_share, abs=1e-12)


@pytest.mark.clinical
@pytest.mark.invariant
def test_hyperoxic_shunt_copd_peep_anchor_rm_n2o_and_nan_sanitization(engine_factory, advance_time):
    """Hyperoxic absorption shunt reflects COPD obesity attenuation (ob_copd_keep), closing-pressure-
    anchored PEEP relief under morbid obesity + pneumoperitoneum, high-pressure recruitment clearance,
    zero-N2 N2O gas absorption, and NaN sanitization in shunt_fraction."""
    # 1. COPD hyperinflation attenuates obesity-driven hyperoxic susceptibility (ob_copd_keep).
    ae_ob = LungAeration(Patient(age=45.0, weight=130.0, height=170.0, sex="male", copd_severity=0.0))
    ae_ob_copd = LungAeration(Patient(age=45.0, weight=130.0, height=170.0, sex="male", copd_severity=1.0))
    assert ae_ob_copd._hyperox_suscept < ae_ob._hyperox_suscept - 0.15
    for ae in (ae_ob, ae_ob_copd):
        ae.unconscious = 1.0
        ae.inert_fraction = 0.0
        for _ in range(1800):
            ae.advance(1.0, 9.0, end_expiratory_pressure=5.0)
    assert ae_ob_copd.hyperoxic_absorption_shunt < ae_ob.hyperoxic_absorption_shunt * 0.70

    # 2. Closing-pressure-anchored PEEP relief under morbid obesity + pneumoperitoneum.
    ae_p10 = LungAeration(Patient(age=45.0, weight=130.0, height=170.0, sex="male"))
    ae_p18 = LungAeration(Patient(age=45.0, weight=130.0, height=170.0, sex="male"))
    for ae, peep in ((ae_p10, 10.0), (ae_p18, 18.0)):
        ae.unconscious = 1.0
        ae.inert_fraction = 0.0
        ae.closing_pressure_add = 4.5  # Pneumoperitoneum raises closing pressure
        for _ in range(1800):
            ae.advance(1.0, peep + 4.0, end_expiratory_pressure=peep)
    assert ae_p10.hyperoxic_absorption_shunt > 0.045
    assert ae_p18.hyperoxic_absorption_shunt < ae_p10.hyperoxic_absorption_shunt * 0.45

    # 3. High-pressure recruitment maneuver clears hyperoxic absorption shunt even at inert_fraction=0.0.
    before_rm = ae_p10.hyperoxic_absorption_shunt
    for _ in range(30):
        ae_p10.advance(1.0, 42.0, end_expiratory_pressure=15.0)
    assert ae_p10.hyperoxic_absorption_shunt < before_rm * 0.45

    # 4. Zero-N2 N2O/O2 (30% O2 + 70% N2O) builds hyperoxic absorption shunt unlike 30% O2 + Air.
    eng_n2o = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", dt=2.0, rng_seed=1),
        start=True, age=65.0, weight=85.0, height=170.0, sex="male",
    )
    eng_n2o.set_vent_settings(mode="VCV", vt=0.52, rr=12.0, peep=5.0, ie="1:2")
    eng_air = copy.deepcopy(eng_n2o)
    eng_n2o.set_fgf(3.0, 0.0, 7.0)  # 30% O2 + 70% N2O -> zero alveolar N2
    eng_air.set_fgf(1.2, 8.8, 0.0)  # ~30% O2 + Air -> ~70% alveolar N2
    advance_time(eng_n2o, 1800.0, dt=10.0, monitors=False)
    advance_time(eng_air, 1800.0, dt=10.0, monitors=False)
    assert eng_n2o.aeration.inert_fraction < 0.05
    assert eng_n2o.aeration.hyperoxic_absorption_shunt > 0.040
    assert eng_air.aeration.hyperoxic_absorption_shunt < 0.005

    # 5. shunt_fraction sanitizes NaN inputs cleanly.
    ae_nan = LungAeration(Patient())
    ae_nan.atelectatic = math.nan
    ae_nan.flooded = math.nan
    ae_nan.hpv_keep_factor = math.nan
    ae_nan.vasodilator_hpv_inhib = math.nan
    ae_nan.prone_vq_homogenization = math.nan
    shunt = ae_nan.shunt_fraction
    assert math.isfinite(shunt) and 0.0 <= shunt <= 0.95
