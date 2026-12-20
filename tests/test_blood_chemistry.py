"""Rees 2010 reference chemistry; oxygen saturation is a supplied input."""

import math

import pytest

from anasim.physiology.blood_chemistry import BloodChemistry, extracellular_contents

MMHG_PER_KPA = 7.5006168270417


@pytest.mark.clinical
def test_rees_table_2_normal_oxygenated_blood():
    model = BloodChemistry(hemoglobin_mmol_l=9.3, hematocrit=9.3 / 21.0)
    state = model.equilibrate(ph=7.4, pco2_mmhg=5.33 * MMHG_PER_KPA, oxygen_saturation=1.0)
    # The printed parameters do not reproduce every rounded Table 2 value exactly.
    assert state.plasma_bicarbonate_mmol_l == pytest.approx(24.5, abs=0.05)
    assert state.rbc_bicarbonate_mmol_l == pytest.approx(12.8, abs=0.05)
    assert state.total_co2_mmol_l == pytest.approx(20.7, abs=0.05)
    assert state.plasma_buffer_base_meq_l == pytest.approx(41.7, abs=0.05)
    assert state.rbc_buffer_base_meq_l == pytest.approx(72.5, abs=0.35)
    assert state.buffer_base_meq_l == pytest.approx(55.3, abs=0.15)


@pytest.mark.clinical
@pytest.mark.parametrize(
    "pco2_kpa,saturation,buffer_base,expected_ph",
    [
        pytest.param(5.33, 0.982, 55.3, 7.400, id="normal"),
        pytest.param(6.0, 0.981, 55.3, 7.367, id="respiratory-acidosis"),
        pytest.param(6.0, 0.705, 55.3, 7.378, id="respiratory-acidosis-low-oxygen"),
        pytest.param(4.0, 0.985, 55.3, 7.480, id="respiratory-alkalosis"),
        pytest.param(4.0, 0.772, 55.3, 7.490, id="respiratory-alkalosis-low-oxygen"),
        pytest.param(5.33, 0.981, 52.8, 7.364, id="metabolic-acidosis"),
        pytest.param(5.33, 0.983, 57.8, 7.436, id="metabolic-alkalosis"),
        pytest.param(5.33, 0.743, 57.8, 7.444, id="metabolic-alkalosis-low-oxygen"),
    ],
)
def test_rees_table_6_acid_base_disturbances(pco2_kpa, saturation, buffer_base, expected_ph):
    """Test buffering independently of the paper's oxygen dissociation curve.

    The low-oxygen metabolic-acidosis row prints PCO2 6.0 kPa, inconsistent
    with the stated metabolic protocol and its displayed results; omit that row.
    """
    model = BloodChemistry(hemoglobin_mmol_l=9.3, hematocrit=9.3 / 21.0)
    state = model.solve_ph(
        pco2_mmhg=pco2_kpa * MMHG_PER_KPA, oxygen_saturation=saturation,
        buffer_base_meq_l=buffer_base,
    )
    assert state.ph == pytest.approx(expected_ph, abs=0.0025)


def test_hemoglobin_limits_the_ph_fall_during_acute_co2_retention():
    ph_falls = []
    for hb in (4.65, 9.3):
        model = BloodChemistry(hemoglobin_mmol_l=hb, hematocrit=hb / 21.0)
        baseline = model.equilibrate(ph=7.4, pco2_mmhg=40.0, oxygen_saturation=0.98)
        hypercapnic = model.solve_ph(
            pco2_mmhg=80.0, oxygen_saturation=0.98,
            buffer_base_meq_l=baseline.buffer_base_meq_l,
        )
        assert hypercapnic.plasma_bicarbonate_mmol_l > baseline.plasma_bicarbonate_mmol_l
        assert hypercapnic.total_co2_mmol_l > baseline.total_co2_mmol_l
        ph_falls.append(baseline.ph - hypercapnic.ph)
    assert 0.0 < ph_falls[1] < ph_falls[0]


@pytest.mark.invariant
def test_co2_capacity_matches_solved_buffering():
    model = BloodChemistry(hemoglobin_mmol_l=9.3, hematocrit=9.3 / 21.0)
    buffer_base = model.evaluate(7.4, 40.0, 0.98).buffer_base
    for pressure in (20.0, 40.0, 80.0):
        states = [model.solve(p, 0.98, buffer_base) for p in (pressure - 0.001, pressure, pressure + 0.001)]
        derivative = (states[2].total_co2 - states[0].total_co2) / 0.002
        assert states[1].co2_capacity == pytest.approx(derivative, rel=1e-6)


@pytest.mark.clinical
def test_haldane_effect_matches_independent_blood_transport_reference():
    """O'Neill and Robbins 2017 Table 3: 6.28 mL CO2/dL (Visser 1960, cited therein) and 6.34 model output at PCO2 40.

    Compare fully oxygenated and deoxygenated blood at fixed buffer base.
    The 5% tolerance allows for the different blood-chemistry parameterization.
    """
    model = BloodChemistry(hemoglobin_mmol_l=9.3, hematocrit=9.3 / 21.0)
    oxygenated = model.equilibrate(ph=7.4, pco2_mmhg=40.0, oxygen_saturation=1.0)
    deoxygenated = model.solve_ph(
        pco2_mmhg=40.0, oxygen_saturation=0.0,
        buffer_base_meq_l=oxygenated.buffer_base_meq_l,
    )
    difference_ml_dl = (deoxygenated.total_co2_mmol_l - oxygenated.total_co2_mmol_l) * 22.414 / 10.0
    assert difference_ml_dl == pytest.approx(6.28, rel=0.05)
    assert deoxygenated.ph > oxygenated.ph


@pytest.mark.invariant
@pytest.mark.parametrize("fluid_ratio", [1e-6, 2.5, 1e10])
def test_contact_equilibrium_is_stable_across_blood_aliquot_sizes(fluid_ratio):
    model = BloodChemistry(hemoglobin_mmol_l=9.3, hematocrit=9.3 / 21.0)
    blood = model.evaluate(7.23, 80.0, 0.4)
    carbon, base, _, _ = extracellular_contents(7.23, 80.0)
    result = model.solve_contents(
        blood.total_co2 + fluid_ratio * carbon,
        blood.buffer_base + fluid_ratio * base,
        0.4, 40.0, 7.4, fluid_ratio,
    )
    assert result.pco2 == pytest.approx(80.0, abs=1e-7)
    assert result.blood.ph == pytest.approx(7.23, abs=1e-9)


@pytest.mark.invariant
def test_solution_is_independent_of_initial_ph_including_search_limits():
    model = BloodChemistry(hemoglobin_mmol_l=9.3, hematocrit=9.3 / 21.0)
    for ph, pressure, saturation in ((6.0, 160.0, 0.1), (7.2, 80.0, 0.7), (7.6, 20.0, 0.98), (8.5, 5.0, 0.7)):
        target = model.evaluate(ph, pressure, saturation)
        for initial_ph in (6.0, 7.4, 8.5):
            state = model.solve(pressure, saturation, target.buffer_base, initial_ph)
            assert state.ph == pytest.approx(ph, abs=1e-10)
            assert state.total_co2 == pytest.approx(target.total_co2, abs=1e-9)
            assert state.co2_capacity == pytest.approx(target.co2_capacity, rel=1e-10)


@pytest.mark.invariant
def test_mixing_preserves_buffer_base_and_co2_for_different_cell_compositions():
    first = BloodChemistry(hemoglobin_mmol_l=7.0, hematocrit=0.45, plasma_buffer_mmol_l=18.0)
    second = BloodChemistry(hemoglobin_mmol_l=10.0, hematocrit=0.35, plasma_buffer_mmol_l=30.0)
    fraction = 0.4
    hct = fraction * first.hematocrit + (1.0 - fraction) * second.hematocrit
    mixed = BloodChemistry(
        hemoglobin_mmol_l=fraction * first.hemoglobin_mmol_l + (1.0 - fraction) * second.hemoglobin_mmol_l,
        hematocrit=hct,
        plasma_buffer_mmol_l=(
            fraction * (1.0 - first.hematocrit) * first.plasma_buffer_mmol_l
            + (1.0 - fraction) * (1.0 - second.hematocrit) * second.plasma_buffer_mmol_l
        ) / (1.0 - hct),
    )
    # Equal initial gases isolate component conservation from affinity changes.
    a, b, result = [model.equilibrate(ph=7.4, pco2_mmhg=40.0, oxygen_saturation=0.98)
                    for model in (first, second, mixed)]
    assert result.buffer_base_meq_l == pytest.approx(
        fraction * a.buffer_base_meq_l + (1.0 - fraction) * b.buffer_base_meq_l, abs=1e-12,
    )
    assert result.total_co2_mmol_l == pytest.approx(
        fraction * a.total_co2_mmol_l + (1.0 - fraction) * b.total_co2_mmol_l, abs=1e-12,
    )


def test_invalid_or_unsolvable_chemistry_is_rejected():
    with pytest.raises(ValueError, match="hematocrit"):
        BloodChemistry(hemoglobin_mmol_l=9.3, hematocrit=1.0)
    with pytest.raises(ValueError, match="hemoglobin_mmol_l"):
        BloodChemistry(hemoglobin_mmol_l=math.nan, hematocrit=0.45)
    model = BloodChemistry(hemoglobin_mmol_l=9.3, hematocrit=9.3 / 21.0)
    with pytest.raises(ValueError, match="initial_ph"):
        model.solve_ph(pco2_mmhg=40.0, oxygen_saturation=0.98,
                       buffer_base_meq_l=55.3, initial_ph=math.nan)
    with pytest.raises(ValueError, match="oxygen_saturation"):
        model.equilibrate(ph=7.4, pco2_mmhg=40.0, oxygen_saturation=98.0)
    with pytest.raises(ValueError, match="pco2_mmhg"):
        model.equilibrate(ph=7.4, pco2_mmhg=0.0, oxygen_saturation=0.98)
    with pytest.raises(ValueError, match="outside the solver range"):
        model.solve_ph(pco2_mmhg=40.0, oxygen_saturation=0.98, buffer_base_meq_l=0.0)
    severe = model.solve_ph(pco2_mmhg=120.0, oxygen_saturation=0.50, buffer_base_meq_l=5.0)
    assert 5.0 <= severe.ph < 6.0


@pytest.mark.clinical
def test_refsum_1997_extreme_acidemia_bohr_saturation():
    """Refsum 1997 (human n=4, 37 C): alkaline Bohr shift saturates near pH 6.4
    (P50 ~70 torr at pH 6.16-6.30) rather than extrapolating unboundedly below pH 6.4."""
    from anasim.physiology.blood_gas_math import acid_base_p50

    p50_74 = acid_base_p50(7.40, 40.0, 37.0)
    p50_68 = acid_base_p50(6.80, 40.0, 37.0)
    p50_63 = acid_base_p50(6.30, 30.0, 37.0)
    p50_616 = acid_base_p50(6.165, 90.0, 37.0)
    p50_59 = acid_base_p50(5.90, 90.0, 37.0)
    assert p50_74 < p50_68 < p50_63
    assert 50.0 <= p50_63 <= 75.0
    assert 60.0 <= p50_616 <= 75.0
    assert p50_59 == pytest.approx(p50_616, abs=1e-9)


@pytest.mark.invariant
def test_solve_contents_matches_evaluate_at_extreme_alkalosis():
    """Fast-convergence exit and Newton solve return exact rbc_bicarbonate, plasma_base, and rbc_base."""
    from anasim.physiology.blood_chemistry import extracellular_contents

    bc = BloodChemistry(13.5 / 1.6114, 0.405)
    target = bc.evaluate(9.5, 40.0, 0.98)
    fluid_co2, fluid_base, _, _ = extracellular_contents(9.5, 40.0, bc.extracellular_buffers)
    total_co2 = target.total_co2 + 3.0 * fluid_co2
    total_base = target.buffer_base + 3.0 * fluid_base
    for pco2_guess, ph_guess in ((40.0, 9.5), (39.9, 9.49)):
        solved = bc.solve_contents(
            total_co2, total_base, 0.98, pco2_guess, ph_guess, extracellular_ratio=3.0,
        )
        assert solved.blood.ph == pytest.approx(9.5, abs=1e-6)
        assert solved.pco2 == pytest.approx(40.0, abs=1e-4)
        exact = bc.evaluate(solved.blood.ph, solved.pco2, 0.98)
        assert solved.blood.plasma_base == pytest.approx(exact.plasma_base, abs=1e-9)
        assert solved.blood.rbc_base == pytest.approx(exact.rbc_base, abs=1e-9)
        assert solved.blood.rbc_bicarbonate == pytest.approx(exact.rbc_bicarbonate, abs=1e-9)
