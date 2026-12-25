"""Carbon conservation and acute respiratory acid-base behavior."""

import copy
import math

import numpy as np
import pytest
from scipy.optimize import curve_fit

from anasim.physiology.respiration import RespiratoryModel


def _carbon_l(model):
    gas = model.gas_volume_l * model._gas_capacity_per_l * model.state.p_alveolar_co2
    return gas + model.gas_transport.co2_l


@pytest.mark.invariant
def test_apnea_and_ventilation_conserve_carbon_and_change_buffering(patient):
    model = RespiratoryModel(patient)
    model.step(0.0, ce_prop=0.0, ce_remi=0.0, airway_patency=0.0)
    initial_carbon = _carbon_l(model)
    initial_ph, initial_bicarbonate = model.state.ph, model.state.hco3
    initial_base = model.gas_transport.base_meq
    initial_oxygen = (model.gas_volume_l * model._gas_capacity_per_l * model.state.p_alveolar_o2
                      + model.gas_transport.oxygen_l)
    for _ in range(120):
        model.step(1.0, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0,
                   airway_patency=0.0, unconscious=1.0)
    acidotic_ph = model.state.ph
    assert acidotic_ph < initial_ph - 0.03
    assert model.state.pa_co2 > 45.0
    assert model.state.hco3 > initial_bicarbonate
    # Closed airway and falling oxygenation exercise Haldane redistribution.
    assert model.gas_transport.exhaled_l == 0.0
    assert _carbon_l(model) - initial_carbon == pytest.approx(model.gas_transport.produced_l, abs=1e-7)

    for _ in range(300):
        model.step(1.0, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0,
                   fio2=1.0, mech_rr=20.0, mech_vt_l=0.6, unconscious=1.0)
    assert model.state.ph > acidotic_ph
    assert model.gas_transport.exhaled_l > 0.0
    assert _carbon_l(model) - initial_carbon == pytest.approx(
        model.gas_transport.produced_l - model.gas_transport.exhaled_l, abs=1e-7,
    )
    equilibrium = model.chemistry.equilibrate(
        ph=model.state.ph, pco2_mmhg=model.state.pa_co2, oxygen_saturation=model.state.sao2 / 100.0,
    )
    assert equilibrium.buffer_base_meq_l == pytest.approx(model.buffer_base, abs=1e-7)
    assert model.gas_transport.base_meq == pytest.approx(initial_base, abs=1e-7)
    final_oxygen = (model.gas_volume_l * model._gas_capacity_per_l * model.state.p_alveolar_o2
                    + model.gas_transport.oxygen_l)
    assert final_oxygen - initial_oxygen == pytest.approx(
        model.gas_transport.oxygen_from_air_l - model.gas_transport.consumed_o2_l, abs=1e-8,
    )


_CONTROLLED_CACHE: dict[tuple[tuple[object, ...], float], tuple[RespiratoryModel, dict[str, object]]] = {}


def _controlled(patient, cardiac_output=3.0):
    from dataclasses import astuple

    key = (astuple(patient), float(cardiac_output))
    cached = _CONTROLLED_CACHE.get(key)
    if cached is not None:
        return copy.deepcopy(cached[0]), dict(cached[1])
    model = RespiratoryModel(patient)
    model.frc = 2.2
    model.equilibrate_oxygen(1.0)
    model.equilibrate_blood_gases(cardiac_output, model.vco2 * 0.8 / 1000.0)
    settings = dict(
        ce_prop=0.0, ce_remi=0.0, ce_roc=10.0, unconscious=1.0,
        fio2=1.0, cardiac_output=cardiac_output, metabolic_factor=0.8,
        measured_breaths=True, mech_rr=12.0,
        mech_vt_l=model.vd_deadspace + model.co2_constant * model.vco2 * 0.8 / 40.0 / 12.0,
    )
    for _ in range(300):
        model.step(1.0, **settings)
    _CONTROLLED_CACHE[key] = (copy.deepcopy(model), dict(settings))
    return model, settings


@pytest.mark.invariant
def test_ventilated_arrest_washes_out_lung_co2_and_isolates_arterial_blood(patient):
    model, settings = _controlled(patient, cardiac_output=5.0)
    fine = copy.deepcopy(model)
    initial_pressure, initial_ph = model.state.pa_co2, model.state.ph
    initial_tissue = model.gas_transport.tissue_co2_l
    initial_carbon = _carbon_l(model)
    produced = model.gas_transport.produced_l
    exhaled = model.gas_transport.exhaled_l
    settings["cardiac_output"] = 0.0
    for _ in range(60):
        model.step(1.0, **settings)
    for _ in range(600):
        fine.step(0.1, **settings)
    assert model.state.etco2 < 5.0
    assert fine.state.etco2 == pytest.approx(model.state.etco2, abs=0.25)
    assert fine.state.p_alveolar_co2 == pytest.approx(model.state.p_alveolar_co2, abs=0.25)
    assert fine.state.pa_co2 == pytest.approx(model.state.pa_co2, abs=1e-7)
    for _ in range(840):
        model.step(1.0, **settings)
    assert model.state.pa_co2 == pytest.approx(initial_pressure, abs=1e-7)
    assert model.state.ph == pytest.approx(initial_ph, abs=1e-9)
    # Systemic aerobic metabolism stops without delivery; preexisting tissue
    # CO2 remains. Lung tissue continues on alveolar O2.
    lung_l = model.LUNG_TISSUE_FRACTION * model.vco2 * 0.8 / 1000.0 * 15.0
    assert model.gas_transport.produced_l - produced == pytest.approx(lung_l, rel=1e-9)
    assert model.oxygen_deficit_l > 0.0
    assert model.gas_transport.tissue_co2_l == pytest.approx(initial_tissue, abs=1e-9)
    assert _carbon_l(model) - initial_carbon == pytest.approx(
        model.gas_transport.produced_l - produced - model.gas_transport.exhaled_l + exhaled, abs=1e-7,
    )
    retained = model.gas_transport.tissue_co2_l
    settings["cardiac_output"] = 5.0
    for _ in range(60):
        model.step(1.0, **settings)
    assert model.state.etco2 > 20.0
    assert model.state.pa_co2 > initial_pressure - 3.0
    assert model.gas_transport.tissue_co2_l < retained


@pytest.mark.invariant
def test_ventilated_arrest_with_hemodilution_equilibrates_alveolar_co2(patient):
    """During zero cardiac output, alveolar CO2 settles to the lung-tissue fraction of baseline."""
    hemodiluted, settings = _controlled(patient, cardiac_output=5.0)
    settings.update(
        cardiac_output=0.0,
        hb_g_dl=9.0,
        hematocrit=hemodiluted.baseline_hct * 9.0 / hemodiluted.baseline_hb,
    )
    for _ in range(1800):
        hemodiluted.step(1.0, **settings)
    assert hemodiluted.state.p_alveolar_co2 == pytest.approx(
        40.0 * hemodiluted.LUNG_TISSUE_FRACTION, rel=0.01,
    )
    assert hemodiluted.state.etco2 < 2.0


@pytest.mark.clinical
def test_low_flow_separates_venous_and_arterial_acid_base_status(patient):
    """Weil 1986: during CPR, mixed venous blood is more hypercarbic and acidotic than arterial blood."""
    model, settings = _controlled(patient, cardiac_output=5.0)
    initial_base_excess = model.state.base_excess
    settings["cardiac_output"] = 0.5
    for _ in range(300):
        model.step(1.0, **settings)
    assert model.state.pv_co2 > model.state.pa_co2 + 15.0
    assert model.state.venous_ph < model.state.ph - 0.1
    assert model.state.etco2 < 20.0
    assert model.state.base_excess == pytest.approx(initial_base_excess, abs=1e-7)


@pytest.mark.clinical
@pytest.mark.parametrize("target", [20.0, 80.0])
def test_whole_body_respiratory_buffering_matches_human_significance_bands(patient, target):
    """Brackett 1965 and Arbus 1969 report H+ bands about 7 and 6 nmol/L wide.

    Compare at the attained PaCO2, since slow tissue storage delays the
    ventilation target. Both bands describe acute extrarenal responses.
    """
    model, settings = _controlled(patient, cardiac_output=5.0)
    initial_carbon, initial_base = _carbon_l(model), model.gas_transport.base_meq
    initial_base_excess = model.state.base_excess
    produced, exhaled = model.gas_transport.produced_l, model.gas_transport.exhaled_l
    settings["mech_vt_l"] = model.vd_deadspace + model.co2_constant * model.vco2 * 0.8 / target / 12.0
    for _ in range(7200):
        model.step(1.0, **settings)
    state = model.state
    expected_hydrogen = 0.77 * state.pa_co2 + 8.0 if target > 40.0 else 0.74 * state.pa_co2 + 10.4
    assert 10.0**(9.0 - state.ph) == pytest.approx(expected_hydrogen, abs=3.5 if target > 40.0 else 3.0)
    if target > 40.0:
        assert 26.0 < state.hco3 < 29.5
    else:
        assert 17.7 < state.hco3 < 22.8
    assert model.gas_transport.base_meq == pytest.approx(initial_base, abs=1e-7)
    assert model.state.base_excess == pytest.approx(initial_base_excess, abs=1e-7)
    assert _carbon_l(model) - initial_carbon == pytest.approx(
        model.gas_transport.produced_l - produced - model.gas_transport.exhaled_l + exhaled, abs=1e-7,
    )


@pytest.mark.invariant
@pytest.mark.parametrize("gestation", [0.0, 30.0])
def test_base_excess_keeps_patient_reference_through_hemodilution(patient_factory, gestation):
    model = RespiratoryModel(patient_factory(sex="female", gestational_age_weeks=gestation))
    baseline = model.state.base_excess
    assert baseline == pytest.approx(-2.2 if gestation else 0.0, abs=0.1)
    for _ in range(120):
        model.step(1.0, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0, mech_rr=24.0, mech_vt_l=0.5,
                   hb_g_dl=8.0, hematocrit=0.24, blood_volume_ml=3000.0)
    assert model.state.base_excess == pytest.approx(baseline, abs=1e-7)


@pytest.mark.clinical
def test_preceding_hypocapnia_and_prolonged_apnea_depend_on_stored_co2(patient):
    """Gentz 1998 and Eger and Severinghaus 1961 used brief and sustained preceding hyperventilation."""
    base_model, base_settings = _controlled(patient)
    first_minutes = []
    for preparation in (0, 600, 4200):
        model = copy.deepcopy(base_model)
        settings = dict(base_settings)
        if preparation:
            settings["mech_vt_l"] = model.vd_deadspace + 1.6 * (settings["mech_vt_l"] - model.vd_deadspace)
            for _ in range(preparation):
                model.step(1.0, **settings)
        starting_co2 = model.state.pa_co2
        settings.update(mech_rr=0.0, mech_vt_l=0.0)
        for _ in range(60):
            model.step(1.0, **settings)
        first_minutes.append(model.state.pa_co2 - starting_co2)
        if preparation == 0:
            for _ in range(2640):
                model.step(1.0, **settings)
            # Frumin 1959 Table 1 reports average rises of 2.7-4.9 mmHg/min
            # over whole prolonged apneas.
            assert 2.7 < (model.state.pa_co2 - starting_co2) / 45.0 < 4.9
    assert first_minutes[1] > first_minutes[0] + 0.5
    assert first_minutes[2] < first_minutes[0] - 0.5


@pytest.mark.clinical
def test_taskar_1995_ventilation_step_co2_store_asymmetry(patient_factory):
    """Taskar 1995 (+/-10% VT): verify normalized VCO2 and PaCO2 trajectories and slower
    asymmetric 20-min vs 5-min equilibration during hypoventilation than hyperventilation.
    """
    patient = patient_factory(age=59, weight=76.0, height=174.0, sex="male")
    base = RespiratoryModel(patient)
    base.vco2 = 199.0
    base.paco2_setpoint = 37.5
    base.state.p_alveolar_co2 = base.state.pa_co2 = 37.5
    base.equilibrate_oxygen(0.40)
    base.equilibrate_blood_gases(base.baseline_co_l_min, 0.199)
    vt0 = base.vd_deadspace + base.co2_constant * 199.0 / 37.5 / 16.0
    for _ in range(300):
        base.step(
            1.0, ce_prop=3.0, ce_remi=2.0, ce_roc=5.0, fio2=0.40,
            mech_rr=16.0, mech_vt_l=vt0, measured_breaths=True,
            cardiac_output=base.baseline_co_l_min, unconscious=1.0,
        )

    ratios_20m = {}
    taus_20m = {}
    for sign, factor in ((1.0, 1.10), (-1.0, 0.90)):
        model = copy.deepcopy(base)
        paco2_0 = model.state.pa_co2
        dvt_pct = (factor - 1.0) * 100.0
        samples = {}
        times, elimination = [], []
        for sec in range(1, 1251):
            before = model.gas_transport.exhaled_l
            model.step(
                1.0, ce_prop=3.0, ce_remi=2.0, ce_roc=5.0, fio2=0.40,
                mech_rr=16.0, mech_vt_l=vt0 * factor, measured_breaths=True,
                cardiac_output=model.baseline_co_l_min, unconscious=1.0,
            )
            exhaled_step = model.gas_transport.exhaled_l - before
            times.append(sec / 60.0)
            elimination.append(exhaled_step * 60.0 - 0.199)
            if sec in (20, 300, 1200):
                vco2_ml = exhaled_step * 60000.0
                samples[sec] = (
                    (vco2_ml - 199.0) / 199.0 * 100.0 / dvt_pct,
                    (model.state.pa_co2 - paco2_0) / paco2_0 * 100.0 / dvt_pct,
                )
        times_array, elimination_array = np.array(times), np.array(elimination)
        start = 10.0 / 16.0
        fitted = []
        for duration in (5.0, 20.0):
            selected = (times_array >= start) & (times_array <= start + duration)
            parameters, _ = curve_fit(
                lambda time, amplitude, tau: amplitude * np.exp(-time / tau),
                times_array[selected] - start,
                elimination_array[selected],
                p0=(elimination_array[selected][0], 15.0),
                bounds=([-1.0, 0.01], [1.0, 1000.0]),
            )
            fitted.append(parameters[1])
        assert 5.0 < fitted[0] < fitted[1] < 60.0
        taus_20m[sign] = fitted[1]
        assert samples[20][0] > 0.9 > samples[1200][0] > 0.2
        assert samples[20][0] > samples[300][0] > samples[1200][0]
        assert -1.25 < samples[1200][1] < samples[300][1] < -0.35
        ratios_20m[sign] = samples[1200][0]
    assert ratios_20m[-1.0] > ratios_20m[1.0]
    assert taus_20m[-1.0] > taus_20m[1.0]


@pytest.mark.clinical
def test_henneberg_1987_co2_store_equilibration_and_apnea(patient_factory):
    """Henneberg 1987: +15% VT and -14% cooling take 25-50 min to settle within +/-5 mL/min,
    low cardiac output slows equilibration, and 6-min apnea from PaCO2 46 reaches 68-75 mmHg.
    """
    icu_patient = patient_factory(age=55, weight=70.0, height=175.0, sex="male")
    icu_ref = RespiratoryModel(icu_patient)
    vt_icu = icu_ref.vd_deadspace + icu_ref.co2_constant * 240.0 / 40.0 / 12.0

    def minutes_to_settle(vt_mult: float, met_factor: float, co: float) -> int:
        model = RespiratoryModel(icu_patient)
        model.vco2 = 240.0
        model.equilibrate_oxygen(0.40)
        model.equilibrate_blood_gases(co, 0.240)
        target_ml_min = 240.0 * met_factor
        for minute in range(1, 91):
            before = model.gas_transport.exhaled_l
            for _ in range(60):
                model.step(
                    1.0, ce_prop=3.0, ce_remi=2.0, ce_roc=5.0, fio2=0.40,
                    mech_rr=12.0, mech_vt_l=vt_icu * vt_mult, measured_breaths=True,
                    cardiac_output=co, metabolic_factor=met_factor, unconscious=1.0,
                )
            if abs((model.gas_transport.exhaled_l - before) * 1000.0 - target_ml_min) <= 5.0:
                return minute
        raise AssertionError("VCO2 did not equilibrate within 90 minutes")

    t_vent_norm = minutes_to_settle(1.15, 1.0, 5.0)
    t_vent_low = minutes_to_settle(1.15, 1.0, 3.0)
    t_cool = minutes_to_settle(1.0, 0.86, 5.0)
    assert 25 <= t_vent_norm <= 50
    assert t_vent_low > t_vent_norm
    assert 25 <= t_cool <= 50

    apneic = RespiratoryModel(icu_patient)
    apneic.state.p_alveolar_co2 = 46.0
    apneic.equilibrate_oxygen(1.0)
    apneic.equilibrate_blood_gases(5.0, apneic.vco2 / 1000.0)
    for _ in range(360):
        apneic.step(
            1.0, ce_prop=3.0, ce_remi=2.0, ce_roc=10.0, fio2=1.0,
            mech_rr=0.0, mech_vt_l=0.0, airway_patency=1.0, measured_breaths=True,
            cardiac_output=5.0, unconscious=1.0,
        )
    assert 68.0 <= apneic.state.pa_co2 <= 75.0


@pytest.mark.invariant
@pytest.mark.parametrize("dt", [0.1, 1.0])
def test_stagnant_blood_cannot_equilibrate_the_extravascular_pool(patient, dt):
    model = RespiratoryModel(patient)
    transport = model.gas_transport
    transport.extracellular_base -= 10.0
    carbon, base = transport.extracellular_co2, transport.extracellular_base
    initial_venous_o2 = model.state.pv_o2
    for _ in range(round(60.0 / dt)):
        model.step(dt, ce_prop=0.0, ce_remi=0.0, measured_breaths=True,
                   cardiac_output=0.0, airway_patency=0.0)
    # Neither blood oxygen nor acid in the extracellular pool moves without flow.
    assert model.state.pv_o2 == initial_venous_o2
    assert transport.extracellular_co2 == carbon
    assert transport.extracellular_base == base
    max_co2_shift = 0.0
    for _ in range(60):
        model.step(1.0, ce_prop=0.0, ce_remi=0.0, measured_breaths=True,
                   cardiac_output=5.0, airway_patency=0.0)
        max_co2_shift = max(max_co2_shift, abs(transport.extracellular_co2 - carbon))
    assert abs(transport.extracellular_base - base) > 1.0
    assert max_co2_shift > 0.05


@pytest.mark.invariant
@pytest.mark.parametrize("shunt", [0.0, 0.95])
@pytest.mark.parametrize("copd", [0.0, 1.0])
def test_fast_blood_turnover_preserves_nonnegative_stores_and_gas_balance(patient_factory, shunt, copd):
    model = RespiratoryModel(patient_factory(copd_severity=copd))
    settings = dict(ce_prop=0.0, ce_remi=0.0, ce_roc=10.0, unconscious=1.0,
                    cardiac_output=30.0, blood_volume_ml=1000.0, shunt_fraction=shunt,
                    fio2=0.0, mech_rr=12.0, mech_vt_l=0.5)
    # Deliberately stress transport with very short vascular transit and FiO2 0.
    # Resize before taking the conservation reference.
    model.step(0.0, **settings)
    transport = model.gas_transport
    carbon, base = _carbon_l(model), transport.base_meq
    oxygen = model.gas_volume_l * model._gas_capacity_per_l * model.state.p_alveolar_o2 + transport.oxygen_l
    for _ in range(90):
        model.step(1.0, **settings)
        assert min(transport.co2 + transport.oxygen + transport.tissue_co2) >= 0.0
    assert _carbon_l(model) - carbon == pytest.approx(transport.produced_l - transport.exhaled_l, abs=1e-7)
    assert transport.base_meq == pytest.approx(base, abs=1e-7)
    final_oxygen = model.gas_volume_l * model._gas_capacity_per_l * model.state.p_alveolar_o2 + transport.oxygen_l
    assert final_oxygen - oxygen == pytest.approx(
        transport.oxygen_from_air_l - transport.consumed_o2_l, abs=1e-8,
    )


@pytest.mark.clinical
def test_apneic_rise_matches_lyons_short_term_data(patient):
    """Lyons 2024 no-oxygen arm: 1.39 +/- 0.39 kPa, then 0.34 +/- 0.08 kPa/min.

    FRC 2.2 L follows Magor-Elliott 2021's comparison. Q 3 L/min and 80%
    basal metabolism are simulator anesthesia assumptions; Lyons reports neither.
    After ideal preoxygenation the open airway entrains room air, as in that arm.
    """
    model = RespiratoryModel(patient)
    model.frc = 2.2
    model.equilibrate_oxygen(1.0)
    model.equilibrate_blood_gases(3.0, model.vco2 * 0.8 / 1000.0)
    first_minute = 0.0
    for elapsed in range(240):
        model.step(1.0, ce_prop=0.0, ce_remi=0.0, cardiac_output=3.0,
                   ce_roc=10.0, fio2=0.21, metabolic_factor=0.8, unconscious=1.0)
        if elapsed == 59:
            first_minute = model.state.pa_co2
    assert first_minute - 40.0 == pytest.approx(1.39 * 7.5006, abs=0.39 * 7.5006)
    assert (model.state.pa_co2 - first_minute) / 3.0 == pytest.approx(0.34 * 7.5006, abs=0.08 * 7.5006)


@pytest.mark.invariant
def test_in_vivo_alveolar_co2_mass_balance_across_temperature(patient_factory):
    """Alveolar CO2 equilibrates at in-vivo PACO2 = 0.863 * VCO2 / VA across 30-41 C."""
    for temp_c in (30.0, 41.0):
        model = RespiratoryModel(patient_factory(baseline_temp=temp_c))
        met = 1.07 ** (temp_c - 37.0)
        va = 4.5
        vt = model.vd_deadspace + va / 12.0
        for _ in range(3600):
            st = model.step(
                1.0, ce_prop=0.0, ce_remi=0.0, ce_roc=10.0,
                measured_breaths=True, mech_rr=12.0, mech_vt_l=vt,
                fio2=1.0, cardiac_output=5.0, metabolic_factor=met,
                temp_c=temp_c, unconscious=1.0,
            )
        expected_in_vivo = model.co2_constant * model.vco2 * met / va
        expected_37 = expected_in_vivo / model._temperature_pco2_scale(temp_c)
        assert st.p_alveolar_co2 == pytest.approx(expected_in_vivo, abs=0.8)
        assert st.pa_co2_37 == pytest.approx(expected_37, abs=1.0)
        assert st.etco2 <= st.p_alveolar_co2 + 0.1


@pytest.mark.invariant
def test_fractional_venous_buffer_base_removal_respects_chemistry_floor(patient):
    """Fractional venous_only buffer-base removal clamps all pools above the chemistry floor."""
    rm_base = RespiratoryModel(patient)
    base0 = list(rm_base.gas_transport.base)
    rm_base.remove_buffer_base(5000.0, venous_only=0.2)
    st_base = rm_base.step(1.0, 0.0, 0.0, 0.0, fio2=0.21, fin2=0.79, cardiac_output=5.0)
    assert math.isfinite(st_base.ph_37) and math.isfinite(st_base.p_arterial_o2)
    assert 5.0 <= st_base.ph_37 < 6.0
    assert all(0.0 < b < b0 for b, b0 in zip(rm_base.gas_transport.base, base0, strict=True))
