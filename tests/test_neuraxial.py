"""Quantitative physiology tests for general neuraxial anesthesia and high/total spinal block."""

import copy

import pytest

from anasim.core.runtime import stimulus_effects
from anasim.core.state import AirwayType, SimulationConfig
from anasim.physiology.neuraxial import NeuraxialModel


@pytest.mark.clinical
def test_spinal_age_spread_and_hemodynamics_veering_1988_rooke_1997(engine_factory, advance_time):
    """15 mg hyperbaric bupivacaine spreads higher in elderly patients (Veering 1988) and
    causes larger SVR and MAP drops in elderly adults than young adults without ischemic coma (Ward 1965; Rooke 1997)."""
    young = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True, age=33)
    old = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True, age=73)
    very_old = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True, age=85)
    m_y0, svr_y0 = young.state.map, young.state.svr
    m_o0, svr_o0 = old.state.map, old.state.svr

    young.give_spinal("bupivacaine", 15.0, "hyperbaric")
    old.give_spinal("bupivacaine", 15.0, "hyperbaric")
    very_old.give_spinal("bupivacaine", 15.0, "hyperbaric")
    advance_time(young, 720.0, dt=2.0, monitors=False)
    advance_time(old, 720.0, dt=2.0, monitors=False)
    advance_time(very_old, 720.0, dt=2.0, monitors=False)

    # Elderly spread ~2+ segments higher (Veering 1988) and drop SVR/MAP more steeply than young (Rooke 1997).
    assert old.neuraxial.sensory_level > young.neuraxial.sensory_level + 1.5
    assert 2.0 <= young.neuraxial.sensory_level - young.neuraxial.motor_level <= 3.6
    young_map_drop = young.state.map / m_y0 - 1.0
    old_map_drop = old.state.map / m_o0 - 1.0
    young_svr_drop = young.state.svr / svr_y0 - 1.0
    old_svr_drop = old.state.svr / svr_o0 - 1.0
    assert young.state.map < m_y0 - 8.0
    assert old_map_drop < young_map_drop - 0.10
    assert old_svr_drop < young_svr_drop - 0.10
    assert -0.45 < old_map_drop < -0.25
    assert -0.35 < old_svr_drop < -0.18
    assert old.state.neuraxial_bromage == 3
    # Routine spinal in elderly 73-85 yr stays perfusing without myocardial ischemia or coma (Rooke 1997).
    for elderly in (old, very_old):
        assert elderly.state.map >= 48.0
        assert elderly.state.st_depression_mv < 0.05
        assert elderly.state.loc == 0.0
        assert not elderly.state.cardiac_arrest

    check = old.check_neuraxial_level()
    assert check.sensory_label == old.state.neuraxial_sensory_label
    assert check.bromage == 3


@pytest.mark.clinical
def test_epidural_plain_vs_epinephrine_matches_ward_1965(engine_factory, advance_time):
    """Plain epidural produces gentler MAP drop than spinal and wider sensory-motor gap (Freund 1967);
    adding 1:200,000 epinephrine raises CO and HR while lowering SVR (lidocaine in Ward 1965;
    tested here with bupivacaine)."""
    spinal = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True, age=33)
    plain = copy.deepcopy(spinal)
    epi = copy.deepcopy(spinal)
    map0, co0, svr0, hr0 = epi.state.map, epi.state.co, epi.state.svr, epi.state.hr

    spinal.give_spinal("bupivacaine", 15.0, "hyperbaric")
    plain.give_epidural_bolus("bupivacaine", 15.0, 0.5, with_epinephrine=False)
    epi.give_epidural_bolus("bupivacaine", 15.0, 0.5, with_epinephrine=True)
    advance_time(spinal, 600.0, dt=10.0, monitors=False)
    advance_time(plain, 600.0, dt=10.0, monitors=False)
    advance_time(epi, 600.0, dt=10.0, monitors=False)

    assert plain.neuraxial.sensory_level - plain.neuraxial.motor_level >= 3.5
    assert plain.state.map > spinal.state.map + 3.0  # Gentler plain epidural hypotension than spinal (Ward 1965)
    assert plain.state.map > map0 * 0.80
    # Absorbed epidural epinephrine raises CO and HR while dropping SVR (Ward 1965).
    assert epi.state.co > co0 * 1.10
    assert epi.state.hr > hr0 + 4.0
    assert epi.state.svr < svr0 * 0.85


def test_epidural_infusion_blocks_surgical_stimulus(engine_factory, advance_time):
    """Surgical stimulation under a continuous epidural infusion causes far less MAP surge than unblocked."""
    unblocked = engine_factory(
        config=SimulationConfig(mode="steady_state", rng_seed=1), start=True, age=40, surgical_site="lower_abdominal",
    )
    blocked = copy.deepcopy(unblocked)
    blocked.give_epidural_bolus("bupivacaine", 15.0, 0.5)
    blocked.set_epidural_infusion(10.0, drug="bupivacaine", concentration_pct=0.125)
    advance_time(blocked, 600.0, dt=5.0, monitors=False)
    m_u0, m_b0 = unblocked.state.map, blocked.state.map
    unblocked.start_disturbance("stim_sustained_surgery")
    blocked.start_disturbance("stim_sustained_surgery")
    advance_time(unblocked, 90.0, dt=1.0, monitors=False)
    advance_time(blocked, 90.0, dt=1.0, monitors=False)
    assert (blocked.state.map - m_b0) < (unblocked.state.map - m_u0) - 5.0


def test_epidural_bupivacaine_more_potent_than_lidocaine():
    """Lidocaine epidural infusion is less potent than bupivacaine at matched concentration."""
    bupi_nx = NeuraxialModel(age=40, weight_kg=70, height_cm=170)
    lido_nx = NeuraxialModel(age=40, weight_kg=70, height_cm=170)
    bupi_nx.set_epidural_infusion(10.0, drug="bupivacaine", concentration_pct=0.125)
    lido_nx.set_epidural_infusion(10.0, drug="lidocaine", concentration_pct=0.125)
    for _ in range(120):
        bupi_nx.step(10.0)
        lido_nx.step(10.0)
    assert bupi_nx.sensory_level > lido_nx.sensory_level + 2.0


@pytest.mark.clinical
def test_high_and_total_spinal_apnea_loc_bezold_jarisch_and_resuscitation(engine_factory, advance_time):
    """High thoracic spinal spares the diaphragm (Freund 1967); total spinal ascends past C4 -> phrenic apnea,
    brainstem LOC allowing intubation without extra propofol, and preload/vagal bradycardia reversible by
    atropine + fluids + pressors (Pollard 2001; Caplan 1988)."""
    # High thoracic spinal spares the diaphragm (Freund 1967: no apnea).
    thoracic = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True, age=40)
    thoracic.give_spinal("bupivacaine", 18.0)
    advance_time(thoracic, 600.0, dt=2.0, monitors=False)
    assert thoracic.neuraxial.sensory_level >= 18.5
    assert not thoracic.state.apnea and thoracic.state.vt > 250.0

    # Accidental intrathecal epidural bolus -> high/total spinal.
    hs = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1), start=True,
        age=31, weight=78, height=166, sex="female", gestational_age_weeks=39.0,
    )
    hs.trigger_high_spinal()
    advance_time(hs, 220.0, dt=1.0, monitors=False)
    assert hs.neuraxial.sensory_level >= 28.0
    assert hs.state.apnea is True
    assert hs.state.loc >= 0.85
    assert hs.state.hr < 50.0
    assert hs.state.map < 50.0

    # Total spinal unconsciousness permits intubation without extra hypnotic and without awareness warning.
    fb = hs.attempt_intubation("dl")
    assert fb is None
    assert hs.state.airway_mode == AirwayType.ETT
    hs.set_fgf(10.0, 0.0, 0.0)
    hs.set_vent_power(True)

    # Resuscitation: left lateral tilt, crystalloid preload, atropine for Bezold-Jarisch bradycardia, pressor.
    hr_nadir, map_nadir = hs.state.hr, hs.state.map
    hs.set_position("left_lateral")
    hs.give_fluid(1000.0)
    hs.give_drug_bolus("atropine", 1.0)
    hs.give_drug_bolus("ephedrine", 25.0)
    hs.set_drug_rate("nore", 10.0)
    advance_time(hs, 120.0, dt=1.0, monitors=False)
    assert hs.state.hr > hr_nadir + 15.0
    assert hs.state.map > map_nadir + 25.0 and hs.state.map >= 65.0
    assert hs.state.sao2 >= 96.0


@pytest.mark.invariant
def test_neuraxial_step_size_invariance(engine_factory, advance_time):
    """Spinal and high-spinal trajectories match across dt=0.1 and 0.5 s, and high-spinal
    event_active state survives step 1 at dt=0.05 and 2.0 s."""
    for high in (False, True):
        res = []
        for dt in (0.1, 0.5):
            e = engine_factory(config=SimulationConfig(mode="awake", dt=dt, rng_seed=1), start=True, age=50)
            if high:
                e.trigger_high_spinal()
            else:
                e.give_spinal("bupivacaine", 15.0)
            advance_time(e, 180.0, dt=dt, monitors=False)
            if high:
                assert e.event_active("high_spinal")
                assert e.neuraxial.last_mode == "high_spinal"
            res.append((e.neuraxial.sensory_level, e.state.map, e.state.hr, e.state.co))
        assert res[0][0] == pytest.approx(res[1][0], abs=0.1)
        assert res[0][1] == pytest.approx(res[1][1], abs=1.5)
        assert res[0][2] == pytest.approx(res[1][2], abs=1.5)
        assert res[0][3] == pytest.approx(res[1][3], abs=0.15)

    # High spinal last_mode and event_active survive step 1 at fine dt=0.05 s and coarse dt=2.0 s.
    for dt in (0.05, 2.0):
        e = engine_factory(config=SimulationConfig(mode="awake", dt=dt, rng_seed=1), start=True, age=40)
        e.trigger_high_spinal()
        advance_time(e, dt, dt=dt, monitors=False)
        assert e.neuraxial.last_mode == "high_spinal"
        assert e.event_active("high_spinal")


def test_epidural_infusion_ramps_smoothly_and_densifies_block():
    """Continuous infusion builds gradually rather than teleporting, and upgrading from a dilute
    bolus to a denser infusion increases block density and motor block."""
    inf = NeuraxialModel(age=40.0)
    inf.set_epidural_infusion(10.0, drug="bupivacaine", concentration_pct=0.125)
    inf.step(1.0, circulation=1.0)
    assert inf.sensory_level < 0.02
    for _ in range(240):
        inf.step(5.0, circulation=1.0)
    assert inf.sensory_level > 4.0

    up = NeuraxialModel(age=35.0)
    up.place_epidural(True)
    up.give_epidural_bolus("bupivacaine", 15.0, 0.1)
    for _ in range(60):
        up.step(5.0, circulation=1.0)
    d_dilute = up.density
    bromage_dilute = up.bromage_score
    up.set_epidural_infusion(10.0, drug="bupivacaine", concentration_pct=0.5)
    for _ in range(360):
        up.step(5.0, circulation=1.0)
    assert up.density > d_dilute + 0.05
    assert up.bromage_score > bromage_dilute


def test_repeated_neuraxial_boluses_accumulate_and_microdose_ramps_smoothly():
    """Repeated spinal and epidural boluses accumulate rather than saturating at max(), and
    a sub-clinical spinal micro-dose ramps smoothly below 6 dermatomes."""
    sp_one, sp_two = NeuraxialModel(age=40.0), NeuraxialModel(age=40.0)
    sp_one.give_spinal("bupivacaine", 12.5)
    sp_two.give_spinal("bupivacaine", 12.5)
    sp_two.give_spinal("bupivacaine", 12.5)
    for _ in range(60):
        sp_one.step(5.0, circulation=1.0)
        sp_two.step(5.0, circulation=1.0)
    assert sp_two.sensory_level > sp_one.sensory_level + 2.0

    ep_one, ep_two = NeuraxialModel(age=40.0), NeuraxialModel(age=40.0)
    ep_one.give_epidural_bolus("bupivacaine", 10.0, 0.5)
    ep_two.give_epidural_bolus("bupivacaine", 10.0, 0.5)
    ep_two.give_epidural_bolus("bupivacaine", 10.0, 0.5)
    for _ in range(80):
        ep_one.step(5.0, circulation=1.0)
        ep_two.step(5.0, circulation=1.0)
    assert ep_two.sensory_level > ep_one.sensory_level + 2.0

    micro = NeuraxialModel(age=40.0)
    micro.give_spinal(drug="bupivacaine", dose_mg=1.0, baricity="isobaric")
    for _ in range(60):
        micro.step(5.0, circulation=1.0)
    assert 0.0 < micro.sensory_level < 6.0


def test_unflagged_spinal_overdose_and_small_accidental_intrathecal_threshold(engine_factory, advance_time):
    """Intrathecal overdose (50 mg) reaches phrenic apnea and total spinal LOC without an explicit flag,
    whereas small accidental intrathecal doses (<15 mg bupi equivalent) do not flag high_spinal."""
    od = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True, age=40)
    od.give_spinal("bupivacaine", 50.0)
    advance_time(od, 240.0, dt=2.0, monitors=False)
    assert od.state.apnea is True
    assert od.neuraxial.unconsciousness >= 0.85

    small_it = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True)
    small_it.place_epidural(True)
    small_it.give_epidural_bolus(drug="bupivacaine", volume_ml=2.0, concentration_pct=0.25, accidental_intrathecal=True)
    assert small_it.neuraxial.active and small_it.neuraxial.last_mode == "spinal"


def test_neuraxial_block_spares_laryngoscopy_stimulus(engine_factory, advance_time):
    """Thoracic neuraxial block spares laryngoscopy airway stimulation."""
    air = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True, age=40, surgical_site="lower_abdominal",
    )
    air.start_disturbance("stim_intubation_pulse")
    air.state.time += 40.0
    eff_unblocked = stimulus_effects(air, 0.5)
    air.give_spinal("bupivacaine", 15.0)
    advance_time(air, 400.0, dt=2.0, monitors=False)
    assert air.neuraxial.sensory_level > 12.0
    air.start_disturbance("stim_intubation_pulse")
    air.state.time += 40.0
    eff_blocked = stimulus_effects(air, 0.5)
    assert eff_blocked.hr == pytest.approx(eff_unblocked.hr, rel=0.05)


@pytest.mark.invariant
def test_stop_neuraxial_clears_epidural_absorption_depots(engine_factory, advance_time):
    """stop_neuraxial clears the block and all epidural systemic LA absorption depots."""
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True)
    eng.place_epidural(True)
    eng.give_epidural_bolus(drug="bupivacaine", volume_ml=10.0, concentration_pct=0.5)
    eng.give_epidural_bolus(drug="ropivacaine", volume_ml=10.0, concentration_pct=0.5)
    eng.give_epidural_bolus(drug="lidocaine", volume_ml=10.0, concentration_pct=2.0)
    eng.stop_neuraxial()
    advance_time(eng, 300.0, dt=2.0, monitors=False)
    assert not eng.neuraxial.active
    assert eng.state.bupivacaine_ce == 0.0
    assert eng.state.ropivacaine_ce == 0.0
    assert eng.state.lidocaine_ce == 0.0


@pytest.mark.invariant
def test_epidural_concentration_caps_and_csht(engine_factory, advance_time, measure_decay):
    """Clinical 0.5%/0.75%/2.0% epidural concentration caps are enforced and CSHT includes epidural depot absorption."""
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=5), start=True)
    eng.place_epidural(True)

    with pytest.raises(ValueError, match="epidural concentration"):
        eng.give_epidural_bolus(drug="bupivacaine", volume_ml=10.0, concentration_pct=0.75)
    with pytest.raises(ValueError, match="epidural concentration"):
        eng.give_epidural_bolus(drug="ropivacaine", volume_ml=10.0, concentration_pct=1.0)
    with pytest.raises(ValueError, match="epidural concentration"):
        eng.set_epidural_infusion(8.0, drug="ropivacaine", concentration_pct=0.75)
    with pytest.raises(ValueError, match="epidural concentration"):
        eng.set_epidural_infusion(8.0, drug="bupivacaine", concentration_pct=0.75)
    with pytest.raises(ValueError, match="epidural concentration"):
        eng.give_epidural_bolus(drug="lidocaine", volume_ml=10.0, concentration_pct=2.5)
    eng.set_epidural_infusion(8.0, drug="ropivacaine", concentration_pct=0.5)
    eng.set_epidural_infusion(8.0, drug="bupivacaine", concentration_pct=0.5)
    assert eng.neuraxial.epidural_infusion_conc_pct == pytest.approx(0.5)
    eng.set_epidural_infusion(0.0)
    eng.give_epidural_bolus(drug="ropivacaine", volume_ml=10.0, concentration_pct=0.75)
    eng.give_epidural_bolus(drug="bupivacaine", volume_ml=10.0, concentration_pct=0.5)
    advance_time(eng, 120.0, dt=2.0, monitors=False)
    assert measure_decay(eng.pk["bupivacaine"], max_seconds=7200) > 5.0


def test_epidural_repeat_bolus_concentration_potency_scaling():
    """Repeat epidural top-up at higher concentration produces stronger motor block than a dilute top-up."""
    hi = NeuraxialModel(age=40.0)
    hi.place_epidural(True)
    hi.give_epidural_bolus(drug="bupivacaine", volume_ml=10.0, concentration_pct=0.25)
    for _ in range(60):
        hi.step(5.0, circulation=1.0)
    lo = copy.deepcopy(hi)
    hi.give_epidural_bolus(drug="bupivacaine", volume_ml=10.0, concentration_pct=0.5)
    lo.give_epidural_bolus(drug="bupivacaine", volume_ml=10.0, concentration_pct=0.1)
    for _ in range(120):
        hi.step(5.0, circulation=1.0)
        lo.step(5.0, circulation=1.0)
    assert hi.motor_level > lo.motor_level + 0.5


@pytest.mark.invariant
def test_paused_stop_neuraxial_clears_hemodynamic_and_bis_state(engine_factory, advance_time):
    """Paused stop_neuraxial clears sympathetic/HR block, disturbance suppression, and BIS cortical depression."""
    hs = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=5), start=True)
    hs.start_disturbance("stim_sustained_surgery")
    hs.place_epidural(True)
    hs.trigger_high_spinal()
    advance_time(hs, 150.0, dt=2.0, monitors=False)
    assert hs.hemo._neuraxial_hr_effect < 0.0
    assert hs.hemo._neuraxial_symp_vasc_block > 0.3
    assert hs.state.bis < 60.0
    dist_svr_blocked = hs.hemo.dist_svr
    hs.stop()
    hs.stop_neuraxial()
    assert hs.hemo._neuraxial_hr_effect == 0.0
    assert hs.hemo._neuraxial_svr_factor == 1.0
    assert hs.hemo._neuraxial_symp_vasc_block == 0.0
    assert hs.state.neuraxial_sensory_level == 0.0
    assert hs.hemo.dist_svr > dist_svr_blocked
    bis_paused = hs.state.bis
    assert bis_paused > 85.0
    hs.start()
    advance_time(hs, 2.0, dt=0.1, monitors=False)
    assert hs.state.bis >= bis_paused - 2.0


@pytest.mark.invariant
def test_cse_density_continuous_at_epidural_onset():
    """Pointwise-envelope CSE density stays continuous as epidural spread rises from 0."""
    nx = NeuraxialModel(age=40.0)
    nx._spinal_level = 0.25
    nx._epidural_density = 0.65
    nx._epidural_level = 0.0
    d0 = nx.density
    nx._epidural_level = 1e-6
    assert abs(nx.density - d0) < 1e-4


@pytest.mark.clinical
def test_spinal_baricity_covariates_schnider_1996_and_norris_1990():
    """Hyperbaric spinal is height/weight-agnostic (Norris 1990), whereas isobaric/plain spinal
    spread falls with greater height and rises with greater weight (Schnider 1996)."""
    short_heavy = NeuraxialModel(age=40.0, height_cm=155.0, weight_kg=95.0)
    tall_light = NeuraxialModel(age=40.0, height_cm=195.0, weight_kg=70.0)
    for model in (short_heavy, tall_light):
        model.give_spinal(drug="bupivacaine", dose_mg=12.5, baricity="isobaric")
        for _ in range(180):
            model.step(5.0)
    assert short_heavy.sensory_level > tall_light.sensory_level + 3.0

    h_short = NeuraxialModel(age=40.0, height_cm=155.0, weight_kg=95.0)
    h_tall = NeuraxialModel(age=40.0, height_cm=195.0, weight_kg=70.0)
    for model in (h_short, h_tall):
        model.give_spinal(drug="bupivacaine", dose_mg=12.5, baricity="hyperbaric")
        for _ in range(180):
            model.step(5.0)
    assert abs(h_short.sensory_level - h_tall.sensory_level) < 0.25


@pytest.mark.clinical
def test_multi_drug_epidural_independent_pools_preserve_mixed_kinetics():
    """Sequential epidural lidocaine + bupivacaine keeps independent drug pools, combining rapid
    lidocaine onset with longer duration than lidocaine alone (Seow 1982)."""
    lido_only = NeuraxialModel(age=40.0)
    lido_only.place_epidural(True)
    bupi_only = copy.deepcopy(lido_only)
    mixed = copy.deepcopy(lido_only)

    lido_only.give_epidural_bolus(drug="lidocaine", volume_ml=12.0, concentration_pct=2.0)
    bupi_only.give_epidural_bolus(drug="bupivacaine", volume_ml=12.0, concentration_pct=0.5)
    mixed.give_epidural_bolus(drug="lidocaine", volume_ml=8.0, concentration_pct=2.0)
    mixed.give_epidural_bolus(drug="bupivacaine", volume_ml=8.0, concentration_pct=0.5)

    for _ in range(72):
        lido_only.step(5.0, circulation=1.0)
        bupi_only.step(5.0, circulation=1.0)
        mixed.step(5.0, circulation=1.0)
    # Fast onset from lidocaine component outpaces bupivacaine alone early.
    assert mixed.sensory_level > bupi_only.sensory_level + 0.5

    for _ in range(720):
        lido_only.step(10.0, circulation=1.0)
        mixed.step(10.0, circulation=1.0)
    # Prolonged duration from bupivacaine pool outlasts lidocaine alone.
    assert mixed.sensory_level > lido_only.sensory_level + 0.75


@pytest.mark.clinical
@pytest.mark.invariant
def test_spinal_split_dose_additivity_badheka_2017():
    """Equal-total split spinal boluses match single-bolus sensory spread across micro, routine, and high doses (Badheka 2017)."""
    for single_dose, half_dose, duration_s, tol in (
        (10.0, 5.0, 900.0, 0.05),
        (0.2, 0.1, 600.0, 0.05),
        (40.0, 20.0, 300.0, 0.25),
    ):
        s_single = NeuraxialModel(age=40.0, height_cm=170.0, weight_kg=70.0)
        s_split = NeuraxialModel(age=40.0, height_cm=170.0, weight_kg=70.0)
        s_single.give_spinal(drug="bupivacaine", dose_mg=single_dose)
        s_split.give_spinal(drug="bupivacaine", dose_mg=half_dose)
        s_split.give_spinal(drug="bupivacaine", dose_mg=half_dose)
        for _ in range(int(duration_s // 5.0)):
            s_single.step(5.0)
            s_split.step(5.0)
        assert s_split.sensory_level == pytest.approx(s_single.sensory_level, abs=tol)


@pytest.mark.clinical
@pytest.mark.invariant
def test_sequential_epidural_topup_ramps_motor_density_and_zero_flow_slows_regression():
    """Sequential dilute-to-surgical epidural top-ups ramp motor density via depot kinetics (Allam 2008),
    and zero circulation slows epidural regression substantially."""
    ep = NeuraxialModel(age=40.0)
    ep.place_epidural(True)
    ep.give_epidural_bolus(drug="bupivacaine", volume_ml=12.0, concentration_pct=0.0625)
    for _ in range(180):
        ep.step(5.0, circulation=1.0)
    ep.give_epidural_bolus(drug="bupivacaine", volume_ml=15.0, concentration_pct=0.5)
    ep.step(1.0, circulation=1.0)
    assert ep.bromage_score < 2
    for _ in range(180):
        ep.step(5.0, circulation=1.0)
    assert ep.bromage_score >= 2

    # Zero-flow circulation slows epidural regression substantially relative to normal perfusion.
    ep_flow = copy.deepcopy(ep)
    ep_zero = copy.deepcopy(ep)
    for _ in range(360):
        ep_flow.step(10.0, circulation=1.0)
        ep_zero.step(10.0, circulation=0.0)
    assert ep_zero.sensory_level > ep_flow.sensory_level + 1.0


@pytest.mark.invariant
def test_high_spinal_retains_mode_then_steps_down_on_regression():
    """high_spinal retains its mode while depot stays high, then steps down cleanly on regression."""
    hs = NeuraxialModel(age=40.0)
    hs.give_epidural_bolus(
        drug="bupivacaine", volume_ml=15.0, concentration_pct=0.5, accidental_intrathecal=True,
    )
    for _ in range(120):
        hs.step(5.0, circulation=1.0)
    assert hs.last_mode == "high_spinal"
    for _ in range(1800):
        hs.step(10.0, circulation=1.0)
    assert hs.last_mode != "high_spinal"


@pytest.mark.clinical
def test_matsukawa_1995b_and_ozaki_1994_epidural_thermal_and_shivering(engine_factory, advance_time):
    """Matsukawa 1995b (n=6, T10 epidural): core temp drops 0.8 +/- 0.3 °C (SD) at 60 min;
    Ozaki 1994: T10 neuraxial block lowers shivering threshold ~0.5-0.7 °C and removes leg
    shivering capacity."""
    epi = engine_factory(
        config=SimulationConfig(mode="awake", dt=2.0, rng_seed=1, maintenance_fluid_ml_hr=0.0),
        start=True,
        age=35,
    )
    t0 = epi.state.temp_c
    epi.give_epidural_bolus("bupivacaine", 12.0, 0.5)
    # Verify full-engine epidural thermal wiring for 10 min, then continue NeuraxialModel + ThermalModel to 60 min.
    advance_time(epi, 600.0, dt=2.0, monitors=False)
    assert t0 - epi.state.temp_c > 0.08
    t_cur = epi.state.temp_c
    for _ in range(300):
        epi.neuraxial.step(10.0, circulation=1.0)
        epi.thermal.update_depth(t_cur, 0.0, 0.0)
        t_cur = float(epi.thermal.step_temperature(
            10.0, t_cur, 0.0, False,
            neuraxial_redistribution_depth=epi.neuraxial.thermal_redistribution_depth,
            neuraxial_vc_shift_c=epi.neuraxial.vasoconst_threshold_shift_c,
            neuraxial_sweat_shift_c=epi.neuraxial.sweat_threshold_shift_c,
            neuraxial_vasoconst_block=epi.neuraxial.blocked_vasoconst_fraction,
            circulation=1.0,
            brainstem_viability=1.0,
        ))
    assert 0.45 <= t0 - t_cur <= 1.15

    # Ozaki 1994: neuraxial block lowers shivering threshold and attenuates shivering at 35.0 °C.
    assert epi.neuraxial.shiver_threshold_shift_c >= 0.30
    shiver_awake = epi.thermal.target_shivering(35.0, 97.0, 0.0, 1.0)
    shiver_blocked = epi.thermal.target_shivering(
        35.0, 97.0, 0.0, 1.0,
        neuraxial_shiver_shift_c=epi.neuraxial.shiver_threshold_shift_c,
        neuraxial_muscle_keep=epi.neuraxial.shiver_muscle_keep,
    )
    assert shiver_awake > 0.20
    assert shiver_blocked < shiver_awake * 0.65


@pytest.mark.clinical
def test_comet_2001_dilute_labor_epidural_spares_motor():
    """COMET Study Group UK 2001 (n=1,054): 0.1% bupivacaine labor epidural provides thoracic analgesia
    while sparing motor function (89% no hip-flexion weakness at 30 min)."""
    labor = NeuraxialModel(age=30, weight_kg=75, height_cm=165, pregnant=True, gestational_age_weeks=39.0)
    labor.place_epidural(True)
    labor.give_epidural_bolus(drug="bupivacaine", volume_ml=15.0, concentration_pct=0.1)
    labor.set_epidural_infusion(10.0, drug="bupivacaine", concentration_pct=0.1)
    for _ in range(900):
        labor.step(2.0)
    assert labor.sensory_level >= 13.0  # >= T10
    assert labor.bromage_score == 0


@pytest.mark.clinical
def test_kurz_1993_vassilieff_1995_spinal_thermoregulation():
    """Kurz 1993 (n=7 T9-T10 spinal), Ozaki 1994, and Vassilieff 1995 (n=15 <80 yr vs n=10 >=80 yr):
    spinal anesthesia shifts VC/shivering/sweating thresholds preserving the VC-shivering interval,
    and age >=80 lowers the shivering threshold."""
    from anasim.patient.patient import Patient
    from anasim.physiology.thermal import ThermalModel

    young_nx = NeuraxialModel(age=35.0)
    elderly_nx = NeuraxialModel(age=84.0)
    for nx in (young_nx, elderly_nx):
        nx.give_spinal(drug="bupivacaine", dose_mg=12.5, baricity="hyperbaric")
        for _ in range(180):
            nx.step(5.0)
    young_th = ThermalModel(Patient(age=35.0))
    elderly_th = ThermalModel(Patient(age=84.0))
    assert 0.30 <= young_nx.vasoconst_threshold_shift_c <= 0.60
    assert 0.35 <= young_nx.shiver_threshold_shift_c <= 0.70
    assert 0.15 <= young_nx.sweat_threshold_shift_c <= 0.40
    vc_y = young_th.vasoconstriction_threshold(0.0, young_nx.vasoconst_threshold_shift_c)
    sh_y = young_th.shivering_threshold(0.0, young_nx.shiver_threshold_shift_c)
    sh_e = elderly_th.shivering_threshold(0.0, elderly_nx.shiver_threshold_shift_c)
    assert vc_y - sh_y >= 0.50
    assert sh_y - sh_e >= 0.55


@pytest.mark.invariant
def test_cross_drug_neuraxial_topup_stays_monotonic():
    """Cross-drug spinal/epidural top-ups preserve established block height and high-spinal depth."""
    for first_drug, second_drug in (
        ("bupivacaine", "lidocaine"),
        ("lidocaine", "bupivacaine"),
        ("ropivacaine", "bupivacaine"),
    ):
        nm_epi = NeuraxialModel(height_cm=170.0, age=40.0)
        nm_epi.give_epidural_bolus(first_drug, 15.0, 0.5 if first_drug != "lidocaine" else 2.0)
        for _ in range(180):
            nm_epi.step(5.0)
        before_epi = nm_epi.sensory_level
        nm_epi.give_epidural_bolus(second_drug, 10.0, 2.0 if second_drug == "lidocaine" else 0.5)
        nm_epi.step(0.1)
        assert nm_epi.sensory_level >= before_epi - 0.05

        nm_sp = NeuraxialModel(height_cm=170.0, age=40.0)
        nm_sp.give_spinal(first_drug, 12.5 if first_drug != "lidocaine" else 60.0)
        for _ in range(120):
            nm_sp.step(5.0)
        before_sp = nm_sp.sensory_level
        nm_sp.give_spinal(second_drug, 40.0 if second_drug == "lidocaine" else 10.0)
        nm_sp.step(0.1)
        assert nm_sp.sensory_level >= before_sp - 0.05

    hs = NeuraxialModel(height_cm=170.0, age=40.0)
    hs.give_spinal("bupivacaine", 15.0, high_spinal=True)
    for _ in range(120):
        hs.step(5.0)
    unc_before = hs.unconsciousness
    assert unc_before > 0.8
    hs.give_spinal("lidocaine", 40.0)
    hs.step(0.1)
    assert hs.unconsciousness >= unc_before - 0.02


@pytest.mark.clinical
def test_gestational_age_scales_neuraxial_spread_and_aortocaval_guidance(engine_factory):
    """Pregnancy neuraxial spread rises smoothly with gestational age (Fagraeus 1983;
    Hirabayashi 1995; Lee 2009b) without requiring left-lateral tilt at 8 wk."""
    from anasim.scenarios.neuraxial import create_high_spinal

    spinal_levels = []
    epi_levels = []
    for ga in (0.0, 4.0, 12.0, 16.0, 39.0):
        ms = NeuraxialModel(height_cm=165.0, age=30.0, pregnant=(ga > 0.0), gestational_age_weeks=ga)
        ms.give_spinal("bupivacaine", 10.0)
        for _ in range(180):
            ms.step(5.0)
        spinal_levels.append(ms.sensory_level)

        me = NeuraxialModel(height_cm=165.0, age=30.0, pregnant=(ga > 0.0), gestational_age_weeks=ga)
        me.give_epidural_bolus("lidocaine", 15.0, 2.0)
        for _ in range(180):
            me.step(5.0)
        epi_levels.append(me.sensory_level)
    assert spinal_levels[0] == pytest.approx(spinal_levels[1], abs=0.05)
    assert spinal_levels[1] < spinal_levels[2] < spinal_levels[3] < spinal_levels[4]
    assert epi_levels[0] < epi_levels[2] <= epi_levels[4]

    early_preg = engine_factory(
        config=SimulationConfig(mode="awake", dt=1.0, rng_seed=7),
        start=True, sex="female", gestational_age_weeks=8.0,
    )
    assert early_preg.patient.pregnancy.supine_output_loss == 0.0
    scen = create_high_spinal()
    step = next(s for s in scen.steps if s.id == "FLUID_O2")
    assert "left" not in step.instruction_for(early_preg).lower()


@pytest.mark.invariant
def test_neuraxial_and_propofol_venous_pooling_overlap_invariants(engine_factory, advance_time):
    """Neuraxial sympathetic block and propofol venous sympatholysis overlap sub-additively
    on splanchnic/lower-body capacitance while keeping single-agent behavior exact,
    monotonically non-increasing stressed volume, and C0 continuity across hemorrhage."""
    import itertools

    from anasim.patient.patient import Patient
    from anasim.physiology.hemodynamics import HemodynamicModel

    pt = Patient(age=40.0, weight=70.0, height=175.0, sex="male")

    def _sv(nx_frac: float, prop_depth: float, bv_delta: float = 0.0, *, signed: bool = True) -> float:
        hm = HemodynamicModel(pt)
        if bv_delta != 0.0:
            hm.add_volume(bv_delta)
        hm._neuraxial_venous_pool_frac = nx_frac
        hm._sympathetic_venous_depth = prop_depth
        hm._prop_symp_venous_depth = prop_depth
        return float(hm._calc_stressed_volume_impl(signed=signed))

    v0 = _sv(0.0, 0.0)
    v_nx = _sv(0.06, 0.0)
    v_prop = _sv(0.0, 0.8)
    v_both = _sv(0.06, 0.8)

    drop_nx = v0 - v_nx
    drop_prop = v0 - v_prop
    drop_both = v0 - v_both
    assert drop_nx > 0.0 and drop_prop > 0.0
    # Sub-additive overlap: strictly larger than either alone, strictly smaller than linear sum.
    assert max(drop_nx, drop_prop) < drop_both < drop_nx + drop_prop

    # Monotonic non-increasing in both neuraxial pool fraction and propofol sympathetic depth.
    nx_vals = [_sv(x, 0.7) for x in (0.0, 0.02, 0.04, 0.06, 0.09)]
    prop_vals = [_sv(0.05, p) for p in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert all(a >= b for a, b in itertools.pairwise(nx_vals))
    assert all(a >= b for a, b in itertools.pairwise(prop_vals))

    # C0 continuity of signed stressed volume across progressive hemorrhage through 0.
    bv_grid = [-50.0 * k for k in range(45)]
    sv_grid = [_sv(0.06, 0.8, bv, signed=True) for bv in bv_grid]
    assert sv_grid[0] > 0.0 and sv_grid[-1] < 0.0
    for a, b in itertools.pairwise(sv_grid):
        assert a >= b
        assert a - b <= 55.0

    # Engine-level: 15 mg hyperbaric bupivacaine during established TIVA lowers MAP without collapse.
    tiva = engine_factory(
        config=SimulationConfig(mode="steady_state", maint_type="tiva", maintenance_fluid_ml_hr=0.0, rng_seed=1),
        start=True, age=40.0, weight=70.0, height=175.0, sex="male",
    )
    advance_time(tiva, 300.0, dt=2.0, monitors=False)
    map_before = tiva.state.map
    tiva.give_spinal("bupivacaine", 15.0, "hyperbaric")
    nadir_map = map_before
    nadir_hr = tiva.state.hr
    for _ in range(450):
        advance_time(tiva, 2.0, dt=2.0, monitors=False)
        nadir_map = min(nadir_map, tiva.state.map)
        nadir_hr = min(nadir_hr, tiva.state.hr)
    assert map_before - nadir_map > 8.0
    assert nadir_map > 42.0 and nadir_hr > 42.0


@pytest.mark.clinical
def test_liu_1996_spinal_dose_dependent_regression_duration():
    """Liu 1996 / Langesæter 2008: higher intrathecal bupivacaine doses prolong 2-dermatome
    regression time and block duration rather than merely raising initial height."""
    def _peak_and_two_seg_min(dose_mg: float) -> tuple[float, int]:
        m = NeuraxialModel(age=35.0, height_cm=170.0, weight_kg=70.0)
        m.give_spinal("bupivacaine", dose_mg)
        peak = 0.0
        peak_min = 0
        two_seg_min: int | None = None
        for minute in range(1, 301):
            m.step(60.0)
            lvl = m.sensory_level
            if lvl > peak:
                peak = lvl
                peak_min = minute
            elif two_seg_min is None and minute > peak_min and lvl <= peak - 2.0:
                two_seg_min = minute
        assert two_seg_min is not None
        return peak, two_seg_min

    peak_lo, reg_lo = _peak_and_two_seg_min(3.75)
    peak_mid, reg_mid = _peak_and_two_seg_min(7.5)
    peak_hi, reg_hi = _peak_and_two_seg_min(11.25)
    assert peak_hi >= peak_mid > peak_lo > 0.0
    assert reg_hi > reg_mid > reg_lo


@pytest.mark.invariant
def test_high_spinal_preserves_brain_death_monotonicity_and_blocks_noxious_surge():
    """High spinal resting-tone withdrawal scales monotonically with brainstem viability
    (zero HR/MAP drop in brain death), while axonal sympathetic blockade still blunts
    noxious surgical surges."""
    from anasim.patient.patient import Patient
    from anasim.physiology.hemodynamics import HemodynamicModel

    pt = Patient(age=40.0, weight=70.0, height=175.0, sex="male")
    maps = []
    hrs = []
    for viability in (1.0, 0.5, 0.0):
        m = HemodynamicModel(pt)
        for _ in range(180):
            st = m.step(
                1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0,
                neuraxial_svr_factor=0.65,
                neuraxial_venous_pool_frac=0.14,
                neuraxial_symp_vasc_block=0.90,
                neuraxial_cardioaccel_block=0.90,
                neuraxial_vasomotor_frac=0.90,
                brainstem_viability=viability,
            )
        maps.append(st.map)
        hrs.append(st.hr)
    assert maps[0] < maps[1] < maps[2]
    assert hrs[0] < hrs[1] < hrs[2]

    # Brain death (viability=0) baseline vs high spinal has zero resting HR/MAP drop.
    bd_ctrl = HemodynamicModel(pt)
    bd_spin = HemodynamicModel(pt)
    for _ in range(180):
        st_c = bd_ctrl.step(1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0, brainstem_viability=0.0)
        st_s = bd_spin.step(
            1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0,
            neuraxial_svr_factor=0.65,
            neuraxial_venous_pool_frac=0.14,
            neuraxial_symp_vasc_block=0.90,
            neuraxial_cardioaccel_block=0.90,
            neuraxial_vasomotor_frac=0.90,
            brainstem_viability=0.0,
        )
    assert st_s.map == pytest.approx(st_c.map, abs=0.2)
    assert st_s.hr == pytest.approx(st_c.hr, abs=0.2)

    # Axonal sympathetic blockade still blunts a noxious surgical SVR surge during brain death.
    st_c_surge = bd_ctrl.step(
        1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0,
        dist_svr=6.0, brainstem_viability=0.0,
    )
    st_s_surge = bd_spin.step(
        1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0,
        dist_svr=6.0,
        neuraxial_svr_factor=0.65,
        neuraxial_venous_pool_frac=0.14,
        neuraxial_symp_vasc_block=0.90,
        neuraxial_cardioaccel_block=0.90,
        neuraxial_vasomotor_frac=0.90,
        brainstem_viability=0.0,
    )
    assert (st_s_surge.svr - st_s.svr) < 0.40 * (st_c_surge.svr - st_c.svr)


def test_total_spinal_overdose_sustains_apnea_and_unconsciousness():
    """Massive intrathecal overdose retains supra-ceiling CSF depot and sustains apnea past 45 min."""
    model = NeuraxialModel(
        age=32.0, height_cm=165.0, weight_kg=72.0, pregnant=True, gestational_age_weeks=39.0,
    )
    model.give_spinal("bupivacaine", 50.0, high_spinal=True)

    for _ in range(60):
        model.step(5.0)
    assert model.respiratory_muscle_strength == 0.0
    assert model.unconsciousness > 0.5

    for _ in range(45):
        model.step(60.0)
    assert model.respiratory_muscle_strength == 0.0
    assert model.unconsciousness > 0.5


@pytest.mark.clinical
def test_langesaeter_2008_dyer_2009_term_pregnancy_spinal_svr_and_t4_cesarean_threshold():
    """Langesæter 2008 / Dyer 2009: term cesarean spinal produces ~35% SVR fall and requires >=T4."""
    preg = NeuraxialModel(
        age=30.0, height_cm=165.0, weight_kg=75.0, pregnant=True, gestational_age_weeks=39.0,
    )
    nonpreg = NeuraxialModel(age=30.0, height_cm=165.0, weight_kg=75.0, pregnant=False)

    preg.give_spinal("bupivacaine", 10.0)
    nonpreg.give_spinal("bupivacaine", 10.0)
    for _ in range(60):
        preg.step(10.0)
        nonpreg.step(10.0)

    assert preg.svr_factor < nonpreg.svr_factor
    assert 0.55 <= preg.svr_factor <= 0.75

    t6 = NeuraxialModel(age=30.0, pregnant=True, gestational_age_weeks=39.0)
    t6._spinal_level = 17.0
    assert t6.surgical_analgesia("lower_abdominal") < 0.5

    t4 = NeuraxialModel(age=30.0, pregnant=True, gestational_age_weeks=39.0)
    t4._spinal_level = 19.5
    assert t4.surgical_analgesia("lower_abdominal") >= 0.90

    # Lower-abdominal dermatomal requirement ramps smoothly from T6 (16 w) to T4 (28 w) without a cliff.
    vals = {}
    prev = 1.0
    for ga in (15.5, 16.0, 16.01, 20.0, 24.0, 28.0):
        nm = NeuraxialModel(age=30.0, pregnant=ga > 0.0, gestational_age_weeks=ga)
        nm._spinal_level = 16.0
        analgesia = nm.surgical_analgesia("lower_abdominal")
        assert analgesia <= prev + 1e-9
        vals[ga] = analgesia
        prev = analgesia
    assert abs(vals[16.01] - vals[16.0]) < 0.02
    assert vals[16.0] > vals[20.0] > vals[28.0]


@pytest.mark.clinical
def test_ob_spinal_phenylephrine_reflex_bradycardia_and_co_drop(engine_factory, advance_time):
    """Dyer 2009 / Stewart 2010: prophylactic phenylephrine 100 mcg/min during cesarean spinal
    anesthesia maintains MAP near baseline while lowering HR and maternal cardiac output."""
    eng = engine_factory(
        config=SimulationConfig(mode="awake", rng_seed=1), start=True,
        age=30.0, weight=78.0, height=165.0, sex="female", gestational_age_weeks=39.0,
    )
    b_map, b_hr, b_co = eng.state.map, eng.state.hr, eng.state.co
    eng.give_spinal("bupivacaine", 12.0)
    eng.set_drug_rate("phenyl", 100.0)
    advance_time(eng, 600.0, dt=1.0, monitors=False)
    assert abs(eng.state.map - b_map) < 8.0
    assert eng.state.hr < b_hr - 12.0
    assert eng.state.co < b_co * 0.88


@pytest.mark.invariant
def test_epidural_validation_sub_epsilon_and_accidental_it_action_logging(engine_factory):
    """Sub-epsilon epidural rates without a catheter and bogus drug names at 0 mL/hr raise ValueError,
    and non-high-spinal accidental intrathecal boluses still record ACTION_NEURAXIAL."""
    from anasim.core.action_log import ACTION_NEURAXIAL

    eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=65), start=True)
    with pytest.raises(ValueError):
        eng.set_epidural_infusion(5e-10)
    eng.place_epidural()
    with pytest.raises(ValueError):
        eng.set_epidural_infusion(0.0, drug="bogus_drug")

    before_n = len(eng.actions.records)
    eng.give_epidural_bolus(drug="bupivacaine", volume_ml=2.0, concentration_pct=0.5, accidental_intrathecal=True)
    added = eng.actions.records[before_n:]
    assert any(r.action == ACTION_NEURAXIAL and "bupivacaine_it" in r.label for r in added)


@pytest.mark.invariant
def test_epidural_surgical_topup_is_monotone_in_block_density():
    """Topping up a dilute labor epidural with surgical-strength LA monotonically increases motor/surgical block."""
    nm = NeuraxialModel(age=30.0, gestational_age_weeks=39.0, height_cm=165.0, weight_kg=75.0)
    nm.place_epidural(True)
    nm.give_epidural_bolus(drug="bupivacaine", volume_ml=12.0, concentration_pct=0.125)
    for _ in range(90):
        nm.step(10.0)
    dens_before = nm.density
    surg_before = nm.surgical_analgesia("lower_abdominal")
    assert surg_before < 0.5
    nm.give_epidural_bolus(drug="lidocaine", volume_ml=15.0, concentration_pct=2.0)
    for _ in range(60):
        nm.step(10.0)
    assert nm.density > dens_before + 0.10
    assert nm.surgical_analgesia("lower_abdominal") > 0.7

    # Cross-drug lidocaine bolus + bupivacaine infusion shares the summed pool ceiling without double-stacking.
    cross = NeuraxialModel(age=40.0, height_cm=170.0, weight_kg=70.0)
    cross.place_epidural(True)
    cross.give_epidural_bolus(drug="lidocaine", volume_ml=15.0, concentration_pct=2.0)
    cross.set_epidural_infusion(10.0, drug="bupivacaine", concentration_pct=0.125)
    for _ in range(180):
        cross.step(10.0)
    assert cross.sensory_level < 21.0
    assert cross.unconsciousness == 0.0


def _run_spinal_fixation(
    baricity: str,
    tilt_at_s: float | None,
    *,
    return_supine_at_s: float | None = None,
    dt: float = 1.0,
) -> tuple[float, float]:
    nm = NeuraxialModel()
    nm.give_spinal("bupivacaine", 12.5, baricity=baricity)
    peak = 0.0
    level = 0.0
    n_steps = round(2400.0 / dt)
    for idx in range(n_steps):
        t = idx * dt
        if tilt_at_s is not None and t >= tilt_at_s and (return_supine_at_s is None or t < return_supine_at_s):
            level = 1.0
        else:
            level = 0.0
        nm.step(dt, circulation=1.0, trendelenburg_level=level)
        peak = max(peak, nm.sensory_level)
    return peak, nm.sensory_level


@pytest.mark.clinical
def test_hyperbaric_spinal_early_trendelenburg_spread_and_fixation(engine_factory, advance_time):
    """Early head-down Trendelenburg advances hyperbaric spinal cephalad spread ~1.5-2.3
    dermatomes and retains the gained level after returning supine (Sinclair 1982), tapers as
    CSF fixation progresses over 5-30 min (Kim 2007a; Ariyama 2009; Veering 1988), and leaves
    isobaric spinal unchanged."""
    sup_peak, sup_end = _run_spinal_fixation("hyperbaric", None)
    t0_peak, _ = _run_spinal_fixation("hyperbaric", 0.0)
    t0_ret_peak, _ = _run_spinal_fixation("hyperbaric", 0.0, return_supine_at_s=600.0)
    t5_peak, _ = _run_spinal_fixation("hyperbaric", 300.0)
    t30_peak, t30_end = _run_spinal_fixation("hyperbaric", 1800.0)

    assert 1.5 <= (t0_peak - sup_peak) <= 2.4
    assert t0_ret_peak == pytest.approx(t0_peak, abs=0.10)
    assert sup_peak + 0.6 < t5_peak < t0_peak - 0.5
    assert abs(t30_peak - sup_peak) < 0.05 and (t30_end - sup_end) < 0.25

    iso_sup_peak, iso_sup_end = _run_spinal_fixation("isobaric", None)
    iso_t0_peak, iso_t0_end = _run_spinal_fixation("isobaric", 0.0)
    assert iso_t0_peak == pytest.approx(iso_sup_peak, abs=1e-9)
    assert iso_t0_end == pytest.approx(iso_sup_end, abs=1e-9)

    # Full-engine position wiring: Trendelenburg advances hyperbaric spinal sensory spread.
    eng_sup = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    eng_tilt = copy.deepcopy(eng_sup)
    eng_sup.give_spinal("bupivacaine", 12.5, baricity="hyperbaric")
    eng_tilt.give_spinal("bupivacaine", 12.5, baricity="hyperbaric")
    eng_tilt.set_position("trendelenburg")
    advance_time(eng_sup, 600.0, dt=2.0, monitors=False)
    advance_time(eng_tilt, 600.0, dt=2.0, monitors=False)
    assert 1.2 <= (eng_tilt.neuraxial.sensory_level - eng_sup.neuraxial.sensory_level) <= 2.5


@pytest.mark.invariant
def test_hyperbaric_spinal_trendelenburg_dt_invariance_and_depot_cap():
    """Hyperbaric spinal Trendelenburg spread is dt-invariant and multi-drug top-ups respect the 54.0 ceiling."""
    t0_dt02_peak, _ = _run_spinal_fixation("hyperbaric", 0.0, dt=0.2)
    t0_dt20_peak, _ = _run_spinal_fixation("hyperbaric", 0.0, dt=2.0)
    assert t0_dt02_peak == pytest.approx(t0_dt20_peak, abs=0.05)

    nm = NeuraxialModel()
    nm.give_spinal("bupivacaine", 50.0, baricity="hyperbaric")
    nm.give_spinal("lidocaine", 200.0, baricity="hyperbaric")
    nm.step(600.0, circulation=0.0, trendelenburg_level=1.0)
    assert sum(nm._spinal_depots.values()) <= 54.0 + 1e-9


@pytest.mark.clinical
def test_neuraxial_epidural_plateau_epi_prolongation_sitting_spinal_and_topup(
    engine_factory, advance_time,
):
    """Epidural plateau & epinephrine prolongation (Seow 1982; Burm 1986, 1987; Abboud 1989),
    sitting hyperbaric spinal caudad bias (Alston 1988; Hajian 2017), IV dexmedetomidine
    spinal prolongation, surgical epidural top-up displacement, and Trendelenburg high-spinal
    promotion."""
    from anasim.core.action_log import ACTION_EVENT_START

    # 1. Epidural epinephrine prolongs lidocaine more strongly than bupivacaine (Burm 1986; Abboud 1989).
    def _two_seg_min(drug: str, conc: float, *, with_epi: bool) -> int:
        m = NeuraxialModel(age=35.0)
        m.give_epidural_bolus(drug, 15.0, conc, with_epinephrine=with_epi)
        peak, peak_m = 0.0, 0
        for minute in range(1, 360):
            m.step(60.0)
            if m.sensory_level > peak:
                peak, peak_m = m.sensory_level, minute
            elif minute > peak_m and m.sensory_level <= peak - 2.0:
                return minute - peak_m
        return 360

    lido_plain = _two_seg_min("lidocaine", 2.0, with_epi=False)
    lido_epi = _two_seg_min("lidocaine", 2.0, with_epi=True)
    bupi_plain = _two_seg_min("bupivacaine", 0.5, with_epi=False)
    bupi_epi = _two_seg_min("bupivacaine", 0.5, with_epi=True)
    assert lido_epi > lido_plain * 1.15
    assert bupi_epi > bupi_plain * 1.05
    assert (lido_epi / lido_plain) > (bupi_epi / bupi_plain)

    # 2. Sitting hyperbaric spinal spreads lower than supine, while isobaric spinal is unaffected.
    sup_h, sit_h, sup_i, sit_i = (NeuraxialModel(age=35.0) for _ in range(4))
    sup_h.give_spinal("bupivacaine", 12.5, baricity="hyperbaric")
    sit_h.give_spinal("bupivacaine", 12.5, baricity="hyperbaric")
    sup_i.give_spinal("bupivacaine", 12.5, baricity="isobaric")
    sit_i.give_spinal("bupivacaine", 12.5, baricity="isobaric")
    for _ in range(300):
        sup_h.step(2.0, sitting_level=0.0)
        sit_h.step(2.0, sitting_level=1.0)
        sup_i.step(2.0, sitting_level=0.0)
        sit_i.step(2.0, sitting_level=1.0)
    assert sit_h.sensory_level < sup_h.sensory_level - 1.5
    assert sit_i.sensory_level == pytest.approx(sup_i.sensory_level, abs=1e-6)

    # 3. IV dexmedetomidine prolongs spinal bupivacaine without changing peak dermatome.
    nx_ctl = NeuraxialModel(40)
    nx_dex = NeuraxialModel(40)
    nx_ctl.give_spinal("bupivacaine", 12.5, "hyperbaric")
    nx_dex.give_spinal("bupivacaine", 12.5, "hyperbaric")
    for _ in range(180):
        nx_ctl.step(60.0, ce_dex=0.0)
        nx_dex.step(60.0, ce_dex=0.8)
    assert nx_dex.sensory_level > nx_ctl.sensory_level + 1.5

    # 4. Cross-drug surgical top-up (2% lidocaine over dilute 0.1% bupivacaine) reaches surgical density.
    top = NeuraxialModel(age=32.0)
    top.give_epidural_bolus("bupivacaine", 15.0, 0.1)
    for _ in range(60):
        top.step(5.0)
    d_dilute = top.density
    top.give_epidural_bolus("lidocaine", 15.0, 2.0)
    for _ in range(120):
        top.step(5.0)
    assert top.density > d_dilute + 0.15

    # 5. Trendelenburg promotion to high spinal logs ACTION_EVENT_START("high_spinal").
    eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=19), start=True)
    eng.give_spinal("bupivacaine", 30.0, baricity="hyperbaric")
    eng.set_position("trendelenburg")
    advance_time(eng, 300.0, dt=2.0, monitors=False)
    assert eng.neuraxial.sensory_level >= 24.0 or eng.neuraxial._spinal_depot >= 26.0
    assert eng.neuraxial.last_mode == "high_spinal"
    assert any(r.action == ACTION_EVENT_START and r.label == "high_spinal" for r in eng.actions.records)


@pytest.mark.invariant
def test_neuraxial_epidural_dt_invariance_and_cross_drug_spinal_symmetry():
    """Epidural reserve plateau integral is dt-invariant across 1 s vs 3600 s steps, and
    cross-drug spinal administration preserves A+B == B+A symmetry and rescue bupivacaine floor."""
    m_fine, m_coarse = NeuraxialModel(age=35.0), NeuraxialModel(age=35.0)
    m_fine.give_epidural_bolus("bupivacaine", 15.0, 0.5)
    m_coarse.give_epidural_bolus("bupivacaine", 15.0, 0.5)
    for _ in range(7200):
        m_fine.step(1.0)
    for _ in range(2):
        m_coarse.step(3600.0)
    assert m_coarse.sensory_level == pytest.approx(m_fine.sensory_level, abs=0.05)

    ab, ba, b_only = NeuraxialModel(), NeuraxialModel(), NeuraxialModel()
    ab.give_spinal("lidocaine", 50.0, baricity="hyperbaric")
    ab.give_spinal("bupivacaine", 10.0, baricity="hyperbaric")
    ba.give_spinal("bupivacaine", 10.0, baricity="hyperbaric")
    ba.give_spinal("lidocaine", 50.0, baricity="hyperbaric")
    b_only.give_spinal("bupivacaine", 10.0, baricity="hyperbaric")
    for _ in range(60):
        ab.step(60.0)
        ba.step(60.0)
        b_only.step(60.0)
    assert ab.sensory_level == pytest.approx(ba.sensory_level, abs=0.05)
    assert ab.sensory_level >= b_only.sensory_level - 0.05


@pytest.mark.clinical
def test_neuraxial_vagal_bradycardia_stronger_in_younger_adults(engine_factory):
    """Spinal bradycardia reviews (Pollard 2001; Kinsella and Tuckey 2001; Campagna and Carter 2003):
    vagal bradycardia under matched sympathetic block and preload depletion is stronger in
    younger adults with higher vagal tone than in elderly patients."""
    effects = {}
    for age in (25, 75):
        eng = engine_factory(config=SimulationConfig(mode="awake", dt=1.0, rng_seed=1), start=True, age=age)
        eng.hemo.add_volume(-0.18 * eng.hemo.blood_volume_0)
        for _ in range(30):
            eng.hemo.step(
                1.0, 0.0, 0.0, 0.0, -2.0, 40.0, 95.0,
                neuraxial_svr_factor=0.72,
                neuraxial_venous_pool_frac=0.08,
                neuraxial_symp_vasc_block=0.80,
                neuraxial_cardioaccel_block=0.60,
                neuraxial_vasomotor_frac=0.80,
            )
        effects[age] = eng.hemo._neuraxial_hr_effect
    assert effects[25] < effects[75] - 8.0
