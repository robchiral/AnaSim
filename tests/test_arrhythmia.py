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


def test_antiarrhythmic_does_not_guarantee_freedom_from_rearrest():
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


@pytest.mark.parametrize(("model_type", "site"), [(AmiodaronePK, "ce"), (LidocainePK, "ce_cv")])
def test_cardiac_drug_exposure_waits_for_flow_then_increases_with_cpr(patient, model_type, site):
    model = model_type(patient)
    model.state.c1 = 100 / model.v1
    initial = model.state.c1
    model.circulation = 0
    for _ in range(120):
        model.step(1, 0)
    assert model.state.c1 == initial and getattr(model.state, site) == 0
    model.circulation = 2 / 3
    for _ in range(120):
        model.step(1, 0)
    assert getattr(model.state, site) > 0.5 and model.state.c1 < initial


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
    """Stiell 2007 and Koster 2008: first 200 J biphasic shocks terminate ~90%
    of VF. Pierce 2015: post-shock asystole occurs in about half of OHCA shocks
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
    assert 0.85 <= brief.count(RhythmType.SINUS) / 400 <= 0.94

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
