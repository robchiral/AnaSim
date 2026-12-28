import math

import numpy as np
import pytest

from anasim.core.enums import RhythmType
from anasim.core.state import SimulationConfig
from anasim.patient.pk_models import AmiodaronePK, LidocainePK
from anasim.physiology.arrhythmia import ArrhythmiaModel
from anasim.physiology.resuscitation import shock_outcome


def _step(model, dt, rhythm, **changes):
    inputs = dict(ischemia=0.0, hypoxia=0.0, energy_failure=0.0,
                  electrically_silent=False, perfusing=True, lidocaine=0.0, amiodarone=0.0)
    inputs.update(changes)
    return model.step(dt, rhythm, **inputs)


@pytest.mark.invariant
def test_severe_ischemia_can_initiate_a_ventricular_rhythm_independent_of_step_size():
    results: list[tuple[float, RhythmType]] = []
    for dt in (0.01, 0.1, 1.0):
        model = ArrhythmiaModel(np.random.default_rng(1))
        time, rhythm = 0.0, RhythmType.SINUS
        while rhythm == RhythmType.SINUS and time < 3000.0:
            rhythm = _step(model, dt, rhythm, ischemia=1)
            time += dt
        assert rhythm in (RhythmType.VTACH, RhythmType.VFIB)
        results.append((time, rhythm))
    times = [t for t, _ in results]
    rhythms = [r for _, r in results]
    assert len(set(rhythms)) == 1
    assert 30.0 <= min(times) <= 2000.0
    assert max(times) - min(times) <= 1.0 + 1e-6


def test_ischemic_vt_can_degenerate_to_vf_but_silent_myocardium_does_not():
    for silent in (False, True):
        model = ArrhythmiaModel(np.random.default_rng(1))
        rhythm = RhythmType.VTACH
        for _ in range(100):
            rhythm = _step(model, 1, rhythm, ischemia=1, electrically_silent=silent,
                           energy_failure=1 if silent else 0)
        assert rhythm == (RhythmType.VTACH if silent else RhythmType.VFIB)


def _vt_conversion_times(concs: list[float], drug: str, dt: float = 5.0, n: int = 400) -> list[float]:
    rng = np.random.default_rng(1)
    times: list[float] = []
    for _ in range(n):
        model = ArrhythmiaModel(rng)
        rhythm = RhythmType.VTACH
        for i, conc in enumerate(concs):
            rhythm = _step(model, dt, rhythm, **{drug: conc})
            if rhythm == RhythmType.SINUS:
                times.append((i + 1) * dt)
                break
    return times


def _effect_site_trace(pk, rate, site: str, duration_s: int, every_s: int = 5) -> list[float]:
    trace: list[float] = []
    for s in range(1, duration_s + 1):
        pk.step(1.0, rate(s))
        if s % every_s == 0:
            trace.append(getattr(pk.state, site))
    return trace


@pytest.mark.clinical
def test_vt_conversion_matches_somberg_and_scheinman_protocols(patient_factory):
    """Somberg 2002: immediate VT termination was 78% on amiodarone vs 27% on
    lidocaine (67% vs 9% alive and VT-free at 1 h). Scheinman 1995: median
    conversion was 0.85 h (51 min) at 1000 mg/24 h vs 0.94 h at 125 mg/24 h
    (1.42 vs 3.11 h in the pooled companion trial, P = 0.15); AnaSim separates the two doses.
    """
    def two_boluses(mg: float, maintenance_mg_min: float):
        return lambda s: maintenance_mg_min / 60.0 + (mg / 120.0 if s <= 120 or 600 < s <= 720 else 0.0)

    def load_then_infuse(load_mg: float, maintenance_mg_min: float):
        return lambda s: load_mg / 600.0 if s <= 600 else maintenance_mg_min / 60.0

    somberg_amio = _effect_site_trace(
        AmiodaronePK(patient_factory(age=68, weight=74, height=172)), two_boluses(150.0, 0.417), "ce", 3600,
    )
    somberg_lido = _effect_site_trace(
        LidocainePK(patient_factory(age=64, weight=85, height=175)), two_boluses(100.0, 2.0), "ce_cv", 3600,
    )
    assert 0.55 <= len(_vt_conversion_times(somberg_amio, "amiodarone")) / 400 <= 0.78
    assert 0.15 <= len(_vt_conversion_times(somberg_lido, "lidocaine")) / 400 <= 0.32

    scheinman = AmiodaronePK(patient_factory(age=65, weight=78, height=174))
    high_trace = _effect_site_trace(scheinman, load_then_infuse(150.0, 1.0), "ce", 7200, every_s=30)
    high_times = _vt_conversion_times(high_trace, "amiodarone", dt=30.0)
    high_censored = sorted(high_times + [7200.0] * (400 - len(high_times)))
    assert 35.0 <= float(np.median(high_censored)) / 60.0 <= 60.0

    scheinman = AmiodaronePK(patient_factory(age=65, weight=78, height=174))
    low_trace = _effect_site_trace(scheinman, load_then_infuse(18.75, 0.125), "ce", 14400, every_s=30)
    low_times = _vt_conversion_times(low_trace, "amiodarone", dt=30.0)
    low_censored = sorted(low_times + [14400.0] * (400 - len(low_times)))
    assert 1.1 <= float(np.median(low_censored)) / 3600.0 <= 2.8


@pytest.mark.parametrize("rhythm", [RhythmType.VFIB, RhythmType.ASYSTOLE, RhythmType.VTACH])
def test_drugs_do_not_replace_a_shock_for_pulseless_ventricular_rhythms(rhythm):
    model = ArrhythmiaModel(np.random.default_rng(1))
    for _ in range(600):
        assert _step(model, 1, rhythm, perfusing=False, lidocaine=30, amiodarone=30) == rhythm


def test_post_shock_bradycardia_recovers_but_manually_selected_bradycardia_persists():
    model = ArrhythmiaModel(np.random.default_rng(1))
    rhythm = model.after_shock(RhythmType.VFIB, RhythmType.SINUS,
                               ischemia=1, hypoxia=0, energy_failure=0)
    assert rhythm == RhythmType.SINUS_BRADY
    for _ in range(40):
        rhythm = _step(model, 1, rhythm)
    assert rhythm == RhythmType.SINUS
    model.reset()
    for _ in range(60):
        assert _step(model, 1, RhythmType.SINUS_BRADY) == RhythmType.SINUS_BRADY


def test_treating_intervening_vt_does_not_erase_recent_vf_substrate():
    model = ArrhythmiaModel(np.random.default_rng(2))
    rhythm = model.after_shock(RhythmType.VFIB, RhythmType.SINUS,
                               ischemia=1, hypoxia=0, energy_failure=0)
    for _ in range(10):
        rhythm = _step(model, 1, rhythm, ischemia=0.5)
    rhythm = model.after_shock(RhythmType.VTACH, RhythmType.SINUS,
                               ischemia=0.5, hypoxia=0, energy_failure=0)
    for _ in range(120):
        rhythm = _step(model, 1, rhythm, ischemia=0.5)
        if rhythm == RhythmType.VFIB:
            break
    assert rhythm == RhythmType.VFIB


@pytest.mark.clinical
def test_antiarrhythmic_does_not_guarantee_freedom_from_rearrest():
    """ALPS (Kudenchuk 2016): antiarrhythmics do not establish freedom from post-ROSC rearrest."""
    times = []
    for concentration in (0, 10):
        model = ArrhythmiaModel(np.random.default_rng(2))
        rhythm = model.after_shock(RhythmType.VFIB, RhythmType.SINUS,
                                   ischemia=1, hypoxia=0, energy_failure=0)
        for second in range(120):
            rhythm = _step(model, 1, rhythm, ischemia=0.5, amiodarone=concentration)
            if rhythm == RhythmType.VFIB:
                times.append(second)
                break
    # ALPS did not establish a reduction in rearrest with either drug.
    assert len(times) == 2 and times[0] == times[1]


@pytest.mark.invariant
def test_adding_vt_conversion_cannot_advance_the_degeneration_clock():
    horizon = 180
    stats: dict[float, tuple[int, list[float]]] = {}
    for concentration in (0.0, 10.0):
        vf_count = 0
        vf_times: list[float] = []
        for seed in range(200):
            model = ArrhythmiaModel(np.random.default_rng(seed))
            rhythm = RhythmType.VTACH
            vf_time = float(horizon)
            for second in range(1, horizon + 1):
                rhythm = _step(model, 1.0, rhythm, ischemia=1.0, amiodarone=concentration)
                if rhythm == RhythmType.VFIB:
                    vf_count += 1
                    vf_time = float(second)
                    break
                if rhythm != RhythmType.VTACH:
                    break
            vf_times.append(vf_time)
        stats[concentration] = (vf_count, vf_times)

    ctrl_vf, ctrl_times = stats[0.0]
    amio_vf, amio_times = stats[10.0]
    assert ctrl_vf > 100
    assert amio_vf <= ctrl_vf
    assert float(np.median(amio_times)) >= float(np.median(ctrl_times))


@pytest.mark.clinical
def test_post_shock_vf_recurrence_incidence_and_timing():
    """Koster 2008 and van Alem 2003: about half of shockable arrests refibrillate
    within 2 min of a shock, with biphasic recurrence median 36 s (IQR 17-77 s).
    """
    dt = 2.0
    rng = np.random.default_rng(1)
    recurrences: list[float] = []
    steps = round(180.0 / dt)
    for _ in range(400):
        model = ArrhythmiaModel(rng)
        rhythm = model.after_shock(
            RhythmType.VFIB, RhythmType.SINUS, ischemia=1.0, hypoxia=0.0, energy_failure=0.1,
        )
        for i in range(1, steps + 1):
            t = i * dt
            rhythm = _step(model, dt, rhythm, ischemia=math.exp(-t / 60.0), energy_failure=0.1)
            if rhythm == RhythmType.VFIB:
                recurrences.append(t)
                break

    assert 0.45 <= sum(t <= 120.0 for t in recurrences) / 400 <= 0.60
    q25, q50, q75 = np.percentile(recurrences, [25, 50, 75])
    assert 10.0 <= q25 <= 20.0
    assert 25.0 <= q50 <= 42.0
    assert 55.0 <= q75 <= 85.0


@pytest.mark.clinical
def test_post_shock_asystole_incidence_duration_and_competing_refibrillation():
    """Pierce 2015: post-shock asystole occurs in about half of OHCA shocks
    (27% in hospital-discharge survivors), lasting a median 20 s (IQR 36 s),
    with time to organized rhythm median 7 s (IQR 26 s) and VF recurring from
    both post-shock asystole and organized rhythms. Energy-dependent incidence
    and the absence of post-shock asystole after brief VF are calibrations.
    """
    dt = 2.0
    brief_rng = np.random.default_rng(11)
    brief = [
        shock_outcome(
            RhythmType.VFIB, synchronized=False, energy_failure=0.0,
            electrically_silent=False, vulnerable=False, antiarrhythmic=0.0,
            rng=brief_rng, perfusing=False, energy_reserve=0.90,
        )
        for _ in range(400)
    ]
    assert RhythmType.ASYSTOLE not in brief

    survivor_rng = np.random.default_rng(12)
    survivor = [
        shock_outcome(
            RhythmType.VFIB, synchronized=False, energy_failure=0.0,
            electrically_silent=False, vulnerable=False, antiarrhythmic=0.0,
            rng=survivor_rng, perfusing=False, energy_reserve=0.40,
        )
        for _ in range(400)
    ]
    assert 0.18 <= survivor.count(RhythmType.ASYSTOLE) / 400 <= 0.36

    rng = np.random.default_rng(19)
    shock_rng = np.random.default_rng(23)
    steps = round(240.0 / dt)
    asystole_shocks = 0
    asystole_durations: list[float] = []
    time_to_organized: list[float] = []
    refib_from_asystole = refib_from_organized = 0
    for _ in range(500):
        ef0 = float(shock_rng.uniform(0.0, 0.55))
        er0 = max(0.0, 1.0 - float(shock_rng.uniform(0.75, 1.4)))
        outcome = shock_outcome(
            RhythmType.VFIB, synchronized=False, energy_failure=ef0,
            electrically_silent=False, vulnerable=False, antiarrhythmic=0.0,
            rng=shock_rng, perfusing=False, energy_reserve=er0,
        )
        if outcome == RhythmType.VFIB:
            continue
        model = ArrhythmiaModel(rng)
        rhythm = model.after_shock(
            RhythmType.VFIB, outcome, ischemia=1.0, hypoxia=0.0,
            energy_failure=ef0, energy_reserve=er0,
        )
        started_asystole = rhythm == RhythmType.ASYSTOLE
        if started_asystole:
            asystole_shocks += 1
        else:
            time_to_organized.append(3.5)
        left_asystole = not started_asystole
        for i in range(1, steps + 1):
            t = i * dt
            ef = ef0 * math.exp(-t / 60.0)
            isch = max(0.2, math.exp(-t / 120.0))
            prev = rhythm
            rhythm = _step(
                model, dt, rhythm, ischemia=isch, energy_failure=ef,
                perfusing=False, energy_reserve=er0, compressions=True,
            )
            if not left_asystole and rhythm != RhythmType.ASYSTOLE:
                left_asystole = True
                asystole_durations.append(t)
                if rhythm != RhythmType.VFIB:
                    time_to_organized.append(3.5 + t)
            if rhythm == RhythmType.VFIB:
                if prev == RhythmType.ASYSTOLE:
                    refib_from_asystole += 1
                else:
                    refib_from_organized += 1
                break

    assert 0.45 <= asystole_shocks / 500 <= 0.62
    aq25, aq50, aq75 = np.percentile(asystole_durations, [25, 50, 75])
    oq25, oq50, oq75 = np.percentile(time_to_organized, [25, 50, 75])
    assert 15.0 <= aq50 <= 26.0 and 22.0 <= aq75 - aq25 <= 40.0
    assert 3.5 <= oq50 <= 11.0 and 16.0 <= oq75 - oq25 <= 32.0
    assert refib_from_asystole >= 40 and refib_from_organized >= 40


def test_engine_projects_automatic_rhythm_changes_to_ecg_and_circulation(engine_factory):
    engine = engine_factory(config=SimulationConfig(mode="awake", rng_seed=1), start=True)
    co0 = engine.state.co
    engine.hemo.coronary.ischemia = 1
    engine.arrhythmias._rhythm = RhythmType.SINUS
    engine.arrhythmias._remaining["onset"] = 0
    engine.step(0.01)
    assert engine.hemo.rhythm_type in (RhythmType.VFIB, RhythmType.VTACH)
    assert engine.cardiac_cycle.current.rhythm_type == engine.hemo.rhythm_type
    assert engine.state.rhythm_type == engine.hemo.rhythm_type
    assert engine.state.co < co0


@pytest.mark.invariant
def test_post_shock_escape_preserves_positive_remaining_recurrence_hazard():
    """Winning an escape event during post-shock asystole restores unelapsed recurrence hazard."""
    model = ArrhythmiaModel(np.random.default_rng(1))
    rhythm = model.after_shock(
        RhythmType.VFIB, RhythmType.ASYSTOLE, ischemia=1.0, hypoxia=0.0,
        energy_failure=0.2, energy_reserve=0.4,
    )
    model._remaining["escape"] = 0.001
    model._remaining["recurrence"] = 0.002
    model.step(
        10.0, rhythm, ischemia=1.0, hypoxia=0.0, energy_failure=0.2,
        electrically_silent=False, perfusing=False, lidocaine=0.0,
        amiodarone=0.0, energy_reserve=0.4,
    )
    assert "recurrence" in model._remaining and model._remaining["recurrence"] > 0.0


@pytest.mark.invariant
def test_exhausted_hyperkalemia_suppresses_vf_onset():
    """Severely energy-exhausted myocardium does not initiate hyperkalemic VT or VF,
    whereas viable myocardium reliably triggers hyperkalemic VT/VF."""
    viable = ArrhythmiaModel(np.random.default_rng(7))
    r_v = RhythmType.SINUS
    for _ in range(300):
        r_v = viable.step(
            1.0, r_v, ischemia=0.0, hypoxia=0.0,
            energy_failure=0.0, electrically_silent=False, perfusing=True,
            lidocaine=0.0, amiodarone=0.0, hyperkalemia=1.0, energy_reserve=1.0,
        )
        if r_v in (RhythmType.VTACH, RhythmType.VFIB):
            break
    assert r_v in (RhythmType.VTACH, RhythmType.VFIB)

    exhausted = ArrhythmiaModel(np.random.default_rng(7))
    r_e = RhythmType.SINUS
    for _ in range(300):
        r_e = exhausted.step(
            1.0, r_e, ischemia=1.0, hypoxia=1.0,
            energy_failure=1.0, electrically_silent=False, perfusing=False,
            lidocaine=0.0, amiodarone=0.0, hyperkalemia=1.0, energy_reserve=0.0,
        )
        assert r_e not in (RhythmType.VTACH, RhythmType.VFIB)


@pytest.mark.invariant
def test_spontaneous_rhythm_transition_syncs_pacemaker(engine_factory):
    """A spontaneous arrhythmia transition updates pacemaker capture and status on the same step."""
    eng = engine_factory(config=SimulationConfig(mode="awake", rng_seed=2), start=True)
    eng.set_pacing(mode="voo", route="epicardial", rate_bpm=90.0, output_ma=15.0)
    eng.step(0.1)
    assert eng.state.pacing_capture is True
    eng.hemo.coronary.ischemia = 1.0
    eng.arrhythmias._rhythm = RhythmType.SINUS
    eng.arrhythmias._remaining["onset"] = 0.0
    eng.step(0.01)
    assert eng.hemo.rhythm_type in (RhythmType.VFIB, RhythmType.VTACH)
    if eng.hemo.rhythm_type == RhythmType.VFIB:
        assert not eng.state.pacing_capture
    else:
        assert eng.pacemaker.status.async_competition or not eng.state.pacing_capture


@pytest.mark.clinical
def test_hypokalemia_and_severe_hypocalcemia_raise_vt_vf_risk_modulated_by_mg():
    """Severe hypokalemia (<3.2 mmol/L AnaSim cutoff; clinical risk in Nordrehaug 1985 and Goyal 2012)
    and severe hypocalcemia (<0.75 mmol/L AnaSim cutoff; citrate QTc prolongation in Laspina 2002)
    trigger VT/VF hazard, worsened by hypomagnesemia and blunted by MgSO4."""
    def _vt_fraction(*, k: float = 4.2, ica: float = 1.2, mg: float = 0.85, n: int = 80) -> float:
        hits = 0
        for seed in range(n):
            model = ArrhythmiaModel(np.random.default_rng(1000 + seed))
            rhythm = RhythmType.SINUS
            for _ in range(180):
                rhythm = model.step(
                    5.0, rhythm, ischemia=0.0, hypoxia=0.0, energy_failure=0.0,
                    electrically_silent=False, perfusing=True, lidocaine=0.0, amiodarone=0.0,
                    magnesium_mmol_l=mg, potassium_mmol_l=k, ionized_calcium_mmol_l=ica,
                )
                if rhythm in (RhythmType.VTACH, RhythmType.VFIB):
                    hits += 1
                    break
        return hits / n

    assert _vt_fraction(k=4.2, ica=1.2) == 0.0
    low_k = _vt_fraction(k=2.1, mg=0.85)
    low_k_hypomag = _vt_fraction(k=2.1, mg=0.40)
    low_k_mg_tx = _vt_fraction(k=2.1, mg=2.40)
    low_ca = _vt_fraction(ica=0.45, mg=0.85)
    assert low_k > 0.25
    assert low_k_hypomag > low_k
    assert low_k_mg_tx < low_k
    assert low_ca > 0.15


@pytest.mark.clinical
@pytest.mark.invariant
def test_adenosine_av_pause_route_potency_arrhythmia_selectivity_and_bronchospasm(
    engine_factory, advance_time, measure_decay,
):
    """Rapid IV adenosine produces a single dt-invariant AV pause without flagging arrest, with
    faster, stronger central-line block (McIntosh-Yellin 1993), dose-dependent SVT conversion
    sparing VT and leaving AFib unconverted with visible f-waves (DiMarco 1990; Rankin 1989),
    VVI pacing bypass, albuterol-reversible bronchospasm in COPD (extended from inhaled
    adenosine in asthma in Cushley 1983), and awake ventilatory stimulation (Burki 2005)."""
    import copy

    from anasim.core.action_log import ACTION_CIRCULATION_RESTORED
    from anasim.monitors.ecg import displayed_rhythm

    # 1. Single unbroken pause, dt-invariance (0.25 vs 0.05 s), and central vs peripheral route.
    route_stats = {}
    for label, dose, central, dt in (
        ("periph_6_025", 6.0, False, 0.25),
        ("periph_6_005", 6.0, False, 0.05),
        ("periph_12_025", 12.0, False, 0.25),
        ("central_3_025", 3.0, True, 0.25),
        ("central_6_025", 6.0, True, 0.25),
    ):
        eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=dt, rng_seed=0), start=True)
        if central:
            eng.set_central_line(True)
        advance_time(eng, 10.0, dt=dt, monitors=False)
        eng.give_drug_bolus("adenosine", dose)
        pauses, in_p, pause_s, t_peak, peak_ce = 0, False, 0.0, 0.0, 0.0
        saw_disp_pause = False
        for idx in range(round(35.0 / dt)):
            advance_time(eng, dt, dt=dt, monitors=False)
            t = (idx + 1) * dt
            if eng.state.adenosine_ce > peak_ce:
                peak_ce, t_peak = eng.state.adenosine_ce, t
            if eng.state.hr == 0.0:
                pause_s += dt
                if not in_p:
                    pauses += 1
                    in_p = True
            else:
                in_p = False
            if "pause" in displayed_rhythm(
                eng.state.rhythm_type, 0.0, hr=eng.state.hr, adenosine_av_block=eng.hemo.adenosine_av_block,
            ).lower():
                saw_disp_pause = True
            assert not eng.state.cardiac_arrest
            assert eng.state.rhythm_type != RhythmType.ASYSTOLE
        rosc_n = sum(1 for r in eng.actions.records if r.action == ACTION_CIRCULATION_RESTORED)
        route_stats[label] = (pauses, pause_s, t_peak, peak_ce, rosc_n, saw_disp_pause)

    assert route_stats["periph_6_025"][0] == 1 and route_stats["periph_6_005"][0] == 1
    assert route_stats["periph_6_025"][4] == 0 and route_stats["periph_6_005"][4] == 0
    assert route_stats["periph_6_025"][5] is True
    assert route_stats["periph_6_025"][1] == pytest.approx(route_stats["periph_6_005"][1], abs=0.25)
    assert route_stats["periph_12_025"][0] == 1 and route_stats["periph_12_025"][4] == 0
    assert route_stats["central_3_025"][0] == 1 and route_stats["central_6_025"][0] == 1
    assert route_stats["central_3_025"][2] < route_stats["periph_6_025"][2] - 4.0
    assert route_stats["central_3_025"][3] == pytest.approx(route_stats["periph_6_025"][3], rel=0.12)

    # 2. SVT conversion scales with dose; AFib shows f-waves during pause with 0% conversion; VT unaffected.
    class _NoConvertRng:
        def exponential(self) -> float:
            return math.inf

    class _AlwaysConvertRng:
        def exponential(self) -> float:
            return 0.0

    # Verify end-to-end engine wiring on 12 mg SVT conversion, then evaluate 25-seed Monte Carlo
    # on ArrhythmiaModel driven by each dose's exact engine adenosine_av_block trace.
    conv_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.25, rng_seed=100), start=True)
    conv_eng.set_rhythm("SVT")
    conv_eng.arrhythmias.rng = _AlwaysConvertRng()
    conv_eng.give_drug_bolus("adenosine", 12.0)
    advance_time(conv_eng, 30.0, dt=0.25, monitors=False)
    assert conv_eng.state.rhythm_type == RhythmType.SINUS

    conv_counts = {}
    for dose in (3.0, 12.0):
        trace_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.25, rng_seed=100), start=True)
        trace_eng.set_rhythm("SVT")
        trace_eng.arrhythmias.rng = _NoConvertRng()
        trace_eng.give_drug_bolus("adenosine", dose)
        av_trace: list[float] = []
        for _ in range(120):
            advance_time(trace_eng, 0.25, dt=0.25, monitors=False)
            av_trace.append(trace_eng.hemo.adenosine_av_block)
        conv = 0
        for seed in range(25):
            arr = ArrhythmiaModel(rng=np.random.default_rng(seed + 100))
            rhythm = RhythmType.SVT
            for av in av_trace:
                rhythm = arr.step(
                    0.25, rhythm,
                    ischemia=0.0, hypoxia=0.0, energy_failure=0.0,
                    electrically_silent=False, perfusing=True,
                    lidocaine=0.0, amiodarone=0.0, adenosine_av_block=av,
                )
                if rhythm == RhythmType.SINUS:
                    conv += 1
                    break
        conv_counts[dose] = conv
    assert conv_counts[12.0] > conv_counts[3.0] + 6 and conv_counts[12.0] >= 18

    af = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.08, rng_seed=1), start=True)
    af.set_rhythm("AFIB")
    advance_time(af, 5.0, dt=0.5, monitors=False)
    af.give_drug_bolus("adenosine", 6.0)
    af_pause_ecg = []
    for _ in range(250):
        af.step(0.08)
        if af.state.hr == 0.0:
            af_pause_ecg.append(af.state.ecg_voltage)
    assert af.state.rhythm_type == RhythmType.AFIB
    assert len(af_pause_ecg) > 10 and (max(af_pause_ecg) - min(af_pause_ecg)) > 0.05

    # Sinus and SVT adenosine complete AV block render non-conducted P waves (~0.08 mV Lead II,
    # scaled 0.6x in Lead V5 including paused lead switching) without QRS complexes
    # (Belardinelli 1989; DiMarco 1983, 1985; Rankin 1989; Glatter 1999).
    sinus_ad = engine_factory(config=SimulationConfig(mode="awake", dt=0.05, rng_seed=1), start=True)
    sinus_ad.give_drug_bolus("adenosine", 12.0)
    sinus_pause_ecg: list[float] = []
    lead_ratio: float | None = None
    for _ in range(320):
        sinus_ad.step(0.025)
        if sinus_ad.hemo.adenosine_av_block >= 0.72 and not sinus_ad.cardiac_cycle.current.organized:
            sinus_pause_ecg.append(sinus_ad.state.ecg_voltage)
            if lead_ratio is None and len(sinus_pause_ecg) == 30:
                sinus_ad.running = False
                saved_el = sinus_ad.ecg._adeno_p_elapsed_s
                sinus_ad.ecg._adeno_p_elapsed_s = 0.0
                sinus_ad.set_ecg_lead("II")
                ii_val = sinus_ad.state.ecg_voltage
                sinus_ad.set_ecg_lead("V5")
                v5_val = sinus_ad.state.ecg_voltage
                sinus_ad.set_ecg_lead("II")
                sinus_ad.ecg._adeno_p_elapsed_s = saved_el
                sinus_ad.running = True
                lead_ratio = v5_val / ii_val
    assert len(sinus_pause_ecg) > 40
    assert 0.06 < max(sinus_pause_ecg) < 0.14
    assert lead_ratio == pytest.approx(0.60, abs=0.02)

    # Unconverted SVT also renders non-conducted atrial P waves during adenosine AV block,
    # and explicit atrial_hr=0.0 produces flatline (no phantom 60 bpm P waves).
    svt_ad = engine_factory(config=SimulationConfig(mode="awake", dt=0.05, rng_seed=1), start=True)
    svt_ad.set_rhythm("SVT")
    svt_ad.arrhythmias.rng = _NoConvertRng()
    svt_ad.give_drug_bolus("adenosine", 12.0)
    svt_pause_ecg: list[float] = []
    for _ in range(320):
        svt_ad.step(0.025)
        if svt_ad.hemo.adenosine_av_block >= 0.72 and not svt_ad.cardiac_cycle.current.organized:
            svt_pause_ecg.append(svt_ad.state.ecg_voltage)
    assert len(svt_pause_ecg) > 20 and 0.06 < max(svt_pause_ecg) < 0.14
    zero_p = [
        svt_ad.ecg.step_raw(
            0.02, False, False, 0.0, 0.85, RhythmType.SINUS, 0.0, 0.0, 0.0,
            4.0, 0.0, 0.0, False, (), noise_u=0.5, adenosine_av_block=0.95, atrial_hr=0.0,
        )
        for _ in range(60)
    ]
    assert max(abs(v) for v in zero_p) < 1e-6

    vt = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.25, rng_seed=1), start=True)
    vt.set_rhythm("VTACH")
    advance_time(vt, 5.0, dt=0.25, monitors=False)
    vt_hr0 = vt.state.hr
    vt.give_drug_bolus("adenosine", 12.0)
    min_vt_hr = vt_hr0
    for _ in range(120):
        advance_time(vt, 0.25, dt=0.25, monitors=False)
        min_vt_hr = min(min_vt_hr, vt.state.hr)
    assert vt.state.rhythm_type == RhythmType.VTACH
    assert min_vt_hr >= vt_hr0 - 2.0

    # 3. Ventricular pacing bypasses adenosine AV block (including paused SVT), AAI fails during
    #    AV block, and PK decays cleanly to zero with mass conservation.
    paced = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.25, rng_seed=1), start=True)
    paced.set_pacing(mode="VVI", route="transcutaneous", rate_bpm=70.0, output_ma=100.0)
    advance_time(paced, 10.0, dt=0.25, monitors=False)
    paced.give_drug_bolus("adenosine", 12.0)
    for _ in range(120):
        advance_time(paced, 0.25, dt=0.25, monitors=False)
        assert paced.state.hr >= 69.0

    # VVI rescue-paces an adenosine AV pause during SVT; AAI loses ventricular capture during AV block.
    svt_vvi = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.25, rng_seed=1), start=True)
    svt_vvi.set_rhythm("SVT")
    svt_vvi.set_pacing(mode="VVI", route="epicardial", rate_bpm=70.0, output_ma=15.0)
    svt_vvi.give_drug_bolus("adenosine", 6.0)
    svt_vvi_zero_s = 0.0
    svt_vvi_captured_in_svt = False
    for _ in range(120):
        advance_time(svt_vvi, 0.25, dt=0.25, monitors=False)
        if svt_vvi.state.hr == 0.0:
            svt_vvi_zero_s += 0.25
        if svt_vvi.state.rhythm_type == RhythmType.SVT and svt_vvi.state.pacing_capture and svt_vvi.state.hr >= 69.0:
            svt_vvi_captured_in_svt = True
    assert svt_vvi_zero_s == 0.0 and svt_vvi_captured_in_svt

    aai = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.25, rng_seed=1), start=True)
    aai.set_pacing(mode="AAI", route="epicardial", rate_bpm=70.0, output_ma=15.0)
    advance_time(aai, 5.0, dt=0.25, monitors=False)
    aai.give_drug_bolus("adenosine", 12.0)
    aai_paused = False
    for _ in range(120):
        advance_time(aai, 0.25, dt=0.25, monitors=False)
        if aai.state.hr == 0.0 and not aai.state.pacing_capture:
            aai_paused = True
            break
    assert aai_paused

    # AdenosinePK clears cleanly to exact 0.0, simulates decay during zero-flow pause, and conserves
    # transit mass across blood loss and blood-volume shifts.
    pk_ad = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.25, rng_seed=1), start=True)
    pk_ad.set_central_line(True)
    pk_ad.give_drug_bolus("adenosine", 6.0)
    mass_before = pk_ad._pk_adenosine.total_bolus_concentration * pk_ad._pk_adenosine.v1
    pk_ad.hemo.add_volume(-1000.0)
    pk_ad.step(0.01)
    mass_after = pk_ad._pk_adenosine.total_bolus_concentration * pk_ad._pk_adenosine.v1
    assert mass_after < mass_before * 0.85
    pk_ad._pk_adenosine.update_hemodynamics(2.0, 1.0)
    v1_half_mass = pk_ad._pk_adenosine.total_bolus_concentration * pk_ad._pk_adenosine.v1
    pk_ad._pk_adenosine.update_hemodynamics(1.0, 1.0)
    assert pk_ad._pk_adenosine.total_bolus_concentration * pk_ad._pk_adenosine.v1 == pytest.approx(v1_half_mass, rel=1e-6)
    advance_time(pk_ad, 6.0, dt=0.25, monitors=False)
    assert pk_ad.state.adenosine_ce > 0.0
    pk_ad._pk_adenosine.circulation = 0.0
    assert measure_decay(pk_ad._pk_adenosine, 0.5) < 0.25
    pk_ad._pk_adenosine.circulation = 1.0
    advance_time(pk_ad, 120.0, dt=0.5, monitors=False)
    assert not pk_ad._pk_adenosine.has_mass()
    assert pk_ad.state.adenosine_ce == 0.0 and pk_ad.hemo.adenosine_av_block == 0.0

    # 4. COPD bronchospasm (reversible by albuterol, cleared by stop_events), normal-lung sparing, and awake hyperventilation.
    norm = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True)
    copd = engine_factory(
        config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=1), start=True, copd_severity=0.7,
    )
    norm.give_drug_bolus("adenosine", 12.0)
    copd.give_drug_bolus("adenosine", 12.0)
    advance_time(norm, 30.0, dt=0.25, monitors=False)
    advance_time(copd, 30.0, dt=0.25, monitors=False)
    assert norm._adenosine_bronch == 0.0
    assert copd._adenosine_bronch > 0.20
    copd_stop = copy.deepcopy(copd)
    copd_stop.stop_events()
    assert copd_stop._adenosine_bronch == 0.0 and copd_stop.state.bronchospasm == 0.0
    copd_alb = copy.deepcopy(copd)
    copd_alb.give_albuterol(4.0)
    advance_time(copd, 180.0, dt=1.0, monitors=False)
    advance_time(copd_alb, 180.0, dt=1.0, monitors=False)
    assert copd_alb.state.bronchospasm < copd.state.bronchospasm - 0.05
    assert copd_alb.state.paw_peak < copd.state.paw_peak - 0.5

    awake = engine_factory(config=SimulationConfig(mode="awake", dt=0.25, rng_seed=1), start=True)
    advance_time(awake, 15.0, dt=0.5, monitors=False)
    rr0, vt0 = awake.state.rr, awake.state.vt
    awake.give_drug_bolus("adenosine", 6.0)
    max_mv = rr0 * vt0
    for _ in range(120):
        advance_time(awake, 0.25, dt=0.25, monitors=False)
        max_mv = max(max_mv, awake.state.rr * awake.state.vt)
    assert max_mv > rr0 * vt0 * 1.05


@pytest.mark.invariant
def test_adenosine_route_potency_under_hypothermia_st_blanking_and_pea_to_vf_logging(
    engine_factory, advance_time,
):
    """Central adenosine retains >1.4x potency at 28 C/CPB, ST deviation blanks during adenosine pause,
    set_ecg_lead forwards adenosine_av_block, pre-existing VF blocks delivery, and PEA->VF <15 s logs arrest."""
    from anasim.core.action_log import ACTION_CIRCULATION_LOST
    from anasim.patient.patient import Patient
    from anasim.patient.pk_models import AdenosinePK

    # 1. Central > peripheral peak potency holds under normothermia, 28 C hypothermia, and CPB hemodilution.
    for v_ratio, temp_c in ((1.0, 37.0), (1.0, 28.0), (1.4, 28.0)):
        peaks = []
        for central in (False, True):
            pk = AdenosinePK(Patient())
            pk.update_hemodynamics(v_ratio, 1.0, temp_c=temp_c)
            if central:
                pk.give_central_bolus(6.0)
            else:
                pk.step(0.05, 6.0 / 0.05)
            peaks.append(max(pk.step(0.05, 0.0).ce for _ in range(700)))
        assert peaks[1] > peaks[0] * 1.4

    # 2. ST depression blanks to 0 during adenosine pause and set_ecg_lead forwards adenosine_av_block.
    st_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.25, rng_seed=4), start=True)
    st_eng.hemo.coronary.ischemia = 0.7
    assert st_eng.hemo.coronary.st_depression_mv > 0.15
    st_eng.give_drug_bolus("adenosine", 6.0)
    saw_blanked = False
    for _ in range(120):
        advance_time(st_eng, 0.25, dt=0.25, monitors=False)
        if st_eng.state.hr == 0.0 and st_eng.hemo.adenosine_av_block >= 0.72:
            assert st_eng.state.st_depression_mv == 0.0
            saw_blanked = True
            break
    assert saw_blanked
    # Partial AV block shifts P-wave PR interval in set_ecg_lead -> preview_voltage.
    pr_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.05, rng_seed=4), start=True)
    pr_eng.stop()
    pr_eng.cardiac_cycle._elapsed_s = pr_eng.cardiac_cycle.current.rr_interval_s - 0.17
    pr_eng.hemo._adenosine_av_block = 0.0
    pr_eng.set_ecg_lead("II")
    v_base = pr_eng.state.ecg_voltage
    pr_eng.hemo._adenosine_av_block = 0.55
    pr_eng.set_ecg_lead("II")
    assert pr_eng.state.ecg_voltage != pytest.approx(v_base, abs=1e-3)

    # 3. Pre-existing VF after prior normal flow still blocks adenosine arrival (av_block_pause=False).
    vf_eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.25, rng_seed=5), start=True)
    advance_time(vf_eng, 2.0, dt=0.25, monitors=False)
    vf_eng.set_rhythm("VFIB")
    vf_eng.give_drug_bolus("adenosine", 12.0)
    for _ in range(80):
        advance_time(vf_eng, 0.25, dt=0.25, monitors=False)
        assert vf_eng.state.adenosine_ce == 0.0

    # 4. PEA (<15 s) degenerating into VF logs ACTION_CIRCULATION_LOST once.
    pea = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.5, rng_seed=6), start=True)
    pea.hemo.blood_volume = 1200.0
    pea.hemo.invalidate_state_cache()
    advance_time(pea, 5.0, dt=0.5, monitors=False)
    assert not pea.state.cardiac_arrest
    pea.set_rhythm("VFIB")
    lost_n = sum(1 for r in pea.actions.records if r.action == ACTION_CIRCULATION_LOST)
    assert lost_n == 1


@pytest.mark.clinical
def test_severe_as_atrial_kick_afib_sv_cap_and_vvi_marching_p_waves(engine_factory, advance_time):
    """Severe AS incurs stiff-LV atrial-kick loss under VVI capture (28%), AFib rapid-rate VVI
    pacing never artificially boosts SV above intrinsic rapid-AFib SV, and VVI capture during
    sinus rhythm superimposes marching intrinsic P waves on the ECG trace."""
    from anasim.physiology.pacing import CardiacPacemaker

    # 1. Stiff-LV severe AS loses 28% atrial kick under VVI capture vs normal LV (15-20%).
    p_norm, p_as = CardiacPacemaker(), CardiacPacemaker()
    p_norm.configure(mode="vvi", route="epicardial", rate_bpm=80.0, output_ma=15.0)
    p_as.configure(mode="vvi", route="epicardial", rate_bpm=80.0, output_ma=15.0)
    st_norm = p_norm.evaluate(intrinsic_hr=50.0, intrinsic_rhythm=RhythmType.SINUS, lap=14.0, stiff_lv_atrial_kick=False)
    st_as = p_as.evaluate(intrinsic_hr=50.0, intrinsic_rhythm=RhythmType.SINUS, lap=14.0, stiff_lv_atrial_kick=True)
    assert st_norm.captured and st_as.captured
    assert st_as.sv_multiplier == pytest.approx(0.72, abs=0.01)
    assert st_as.sv_multiplier < st_norm.sv_multiplier - 0.03

    # 2. VVI overdrive pacing during rapid AFib never yields higher SV multiplier than unpaced AFib.
    p_af = CardiacPacemaker()
    p_af.configure(mode="vvi", route="epicardial", rate_bpm=140.0, output_ma=15.0)
    st_af_paced = p_af.evaluate(intrinsic_hr=120.0, intrinsic_rhythm=RhythmType.AFIB)
    assert st_af_paced.captured and st_af_paced.sv_multiplier <= 1.0

    # 3. VVI capture during sinus rhythm renders marching dissociated P waves on ECGMonitor.
    eng = engine_factory(config=SimulationConfig(mode="steady_state", dt=0.05, rng_seed=7), start=True)
    eng.set_rhythm("SINUS_BRADY")
    eng.set_pacing(mode="vvi", route="epicardial", rate_bpm=85.0, output_ma=15.0)
    advance_time(eng, 2.0, dt=0.05, monitors=True)
    assert eng.state.pacing_capture
    assert eng.ecg._dissoc_p_elapsed_s is not None
    # Preview voltage preserves dissociated P-wave contribution during lead switch while paused.
    eng.stop()
    eng.ecg._dissoc_p_elapsed_s = 0.0
    eng.cardiac_cycle._elapsed_s = 0.50
    eng.set_ecg_lead("II")
    v_with_p = eng.state.ecg_voltage
    eng.ecg._dissoc_p_elapsed_s = 0.40
    eng.set_ecg_lead("II")
    v_between_p = eng.state.ecg_voltage
    assert v_with_p > v_between_p + 0.04
