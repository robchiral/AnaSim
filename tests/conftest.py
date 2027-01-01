import copy
import hashlib
import sys
import weakref
from dataclasses import astuple, replace
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest

import anasim.cli as anasim_cli
import anasim.web as anasim_web
from anasim.core.engine import SimulationEngine
from anasim.core.state import SimulationConfig
from anasim.patient.patient import Patient
from anasim.physiology.disturbances import PROFILE_SPECS

DEFAULT_PATIENT: dict[str, Any] = dict(age=40, weight=70, height=170, sex="male")
_STEADY_STATE_CACHE: dict[tuple[Any, ...], SimulationEngine | None] = {}
_SCENARIO_PREPARE_CACHE: dict[tuple[Any, ...], tuple[SimulationEngine, tuple[tuple[str, bool, Any], ...]]] = {}
_SEED0_ARR_STATE = np.random.default_rng([0, 2]).bit_generator.state
_TEST_RNG_STATE: list[int] | None = None


def _next_test_seed() -> int | None:
    """Return the next deterministic per-test seed while a pytest test is active."""
    if _TEST_RNG_STATE is None:
        return None
    base_seed, offset = _TEST_RNG_STATE
    _TEST_RNG_STATE[1] = offset + 1
    return (base_seed + offset) & 0x7FFFFFFF


@pytest.fixture(autouse=True)
def _deterministic_test_rng_scope(request):
    """Give unseeded engines and WebSessions a reproducible per-test seed stream."""
    global _TEST_RNG_STATE
    digest = hashlib.blake2b(request.node.nodeid.encode("utf-8"), digest_size=4).digest()
    prev = _TEST_RNG_STATE
    _TEST_RNG_STATE = [int.from_bytes(digest, "little") & 0x7FFFFFFF, 0]
    try:
        yield
    finally:
        _TEST_RNG_STATE = prev


def _build_uncached_engine(patient: Patient, config: SimulationConfig) -> SimulationEngine:
    """Build an uncached engine using a deterministic test seed when rng_seed is None."""
    if config.rng_seed is not None:
        return SimulationEngine(patient, config)
    seed = _next_test_seed()
    if seed is None:
        return SimulationEngine(patient, config)
    engine = SimulationEngine(patient, replace(config, rng_seed=seed))
    engine.config = copy.deepcopy(config)
    return engine


def _reseed_engine_rngs(clone: SimulationEngine, seed: int | None = None) -> None:
    clone.rng = np.random.default_rng(seed)
    clone._ecg_rng = clone.ecg.rng = np.random.default_rng(clone.rng.integers(0, 2**32 - 1))
    clone._nibp_rng = clone.nibp.rng = np.random.default_rng(clone.rng.integers(0, 2**32 - 1))
    clone._cardiac_rng = clone.cardiac_cycle.rng = np.random.default_rng(clone.rng.integers(0, 2**32 - 1))
    clone._shock_rng = np.random.default_rng(None if seed is None else [seed, 3])
    clone.arrhythmias.rng = np.random.default_rng(None if seed is None else [seed, 2])
    clone.arrhythmias._remaining.clear()


def _build_engine(patient: Patient, config: SimulationConfig) -> SimulationEngine:
    """Build an engine, reusing cached deterministic baselines across seeds."""
    if (
        config.mode not in ("steady_state", "awake")
        or config.patient_variability
        or patient.baseline_temp < 29.5
    ):
        return _build_uncached_engine(patient, config)
    from anasim.core import monitors as monitor_core

    normalized = replace(
        config,
        dt=config.dt if (config.tci_enabled and config.mode == "steady_state") else 0.05,
        maintenance_fluid_ml_hr=None,
        arterial_line_enabled=True,
        central_line_enabled=False,
        tci_enabled=config.tci_enabled if config.mode == "steady_state" else False,
        maint_type=config.maint_type if config.mode == "steady_state" else "tiva",
        fluid_warmer_enabled=config.fluid_warmer_enabled if config.mode == "steady_state" else False,
        rng_seed=0,
    )
    key = (
        astuple(patient),
        repr(astuple(normalized)),
        repr(PROFILE_SPECS.get(config.disturbance_profile)) if config.disturbance_profile else None,
        repr(PROFILE_SPECS["stim_intubation_pulse"]),
    )
    if key in _STEADY_STATE_CACHE:
        template = _STEADY_STATE_CACHE[key]
        if template is None:
            return _build_uncached_engine(patient, config)
    else:
        template = SimulationEngine(copy.deepcopy(patient), copy.deepcopy(normalized))
        if template.arrhythmias.rng.bit_generator.state != _SEED0_ARR_STATE:
            _STEADY_STATE_CACHE[key] = None
            return _build_uncached_engine(patient, config)
        _STEADY_STATE_CACHE[key] = template
    clone = copy.deepcopy(template)
    clone.config = copy.deepcopy(config)
    clone._initial_config_fields = (
        bool(config.arterial_line_enabled),
        bool(config.central_line_enabled),
        str(config.arterial_transducer_level),
        config.disturbance_profile,
    )
    clone.state.fluid_warmer = bool(config.fluid_warmer_enabled)
    clone.set_continuous_fluid_rate(config.maintenance_fluid_ml_hr)
    clone._maintenance_fluid_explicit = False
    _reseed_engine_rngs(clone, config.rng_seed if config.rng_seed is not None else _next_test_seed())
    monitor_core.refresh_instant_alarms(clone)
    return clone


@pytest.fixture(scope="session", autouse=True)
def _cache_web_steady_state_engines():
    """Reuse cached steady-state and prepared scenario engines across tests."""
    from anasim.scenarios.base import Scenario

    orig_prepare = Scenario.prepare

    def _cached_prepare(self, engine: SimulationEngine) -> None:
        if (
            self.setup_engine is None
            or engine.running
            or engine.state.time != 0.0
            or engine.actions.records
            or engine.config.patient_variability
            or (engine.patient.baseline_temp < 29.5 and engine.config.rng_seed is None)
        ):
            orig_prepare(self, engine)
            return
        key = (
            self.name,
            getattr(self.setup_engine, "__qualname__", ""),
            astuple(engine.patient),
            repr(astuple(engine.config)),
            repr(PROFILE_SPECS.get(engine.config.disturbance_profile))
            if engine.config.disturbance_profile
            else None,
            repr(PROFILE_SPECS["stim_intubation_pulse"]),
        )
        template = _SCENARIO_PREPARE_CACHE.get(key)
        closure = getattr(self.setup_engine, "__closure__", None) or ()
        if template is None:
            if engine.config.rng_seed is None:
                _reseed_engine_rngs(engine, 0)
            orig_prepare(self, engine)
            closure_state = []
            for cell in closure:
                val = cell.cell_contents
                if isinstance(val, weakref.WeakKeyDictionary):
                    closure_state.append(
                        ("weakkey", engine in val, copy.deepcopy(val.get(engine)))
                    )
                else:
                    closure_state.append(("value", False, copy.deepcopy(val)))
            _SCENARIO_PREPARE_CACHE[key] = (copy.deepcopy(engine), tuple(closure_state))
            if engine.config.rng_seed is None:
                _reseed_engine_rngs(engine, _next_test_seed())
            return
        cached_engine, saved_closure = template
        clone = copy.deepcopy(cached_engine)
        if engine.config.rng_seed is None:
            _reseed_engine_rngs(clone, _next_test_seed())
        engine.__dict__.clear()
        engine.__dict__.update(clone.__dict__)
        engine._rebind_owners()
        for cell, (kind, present, saved) in zip(closure, saved_closure, strict=True):
            if kind == "weakkey":
                mapping = cell.cell_contents
                if isinstance(mapping, weakref.WeakKeyDictionary):
                    if present:
                        mapping[engine] = copy.deepcopy(saved)
                    else:
                        mapping.pop(engine, None)
            else:
                cur = cell.cell_contents
                restored = copy.deepcopy(saved)
                if isinstance(cur, list) and isinstance(restored, list):
                    cur[:] = restored
                elif isinstance(cur, dict) and isinstance(restored, dict):
                    cur.clear()
                    cur.update(restored)
                elif isinstance(cur, set) and isinstance(restored, set):
                    cur.clear()
                    cur.update(restored)
                elif hasattr(cur, "__dict__") and type(cur) is type(restored):
                    cur.__dict__.clear()
                    cur.__dict__.update(restored.__dict__)
                else:
                    cell.cell_contents = restored

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(anasim_web, "SimulationEngine", _build_engine)
        mp.setattr(anasim_cli, "SimulationEngine", _build_engine)
        mp.setattr(Scenario, "prepare", _cached_prepare)
        yield


@pytest.fixture
def patient():
    """Standard adult patient used across most tests."""
    return Patient(**DEFAULT_PATIENT)


@pytest.fixture
def patient_factory():
    """Factory for creating patients with default overrides."""
    def _factory(**overrides):
        params = DEFAULT_PATIENT.copy()
        params.update(overrides)
        return Patient(**params)

    return _factory


@pytest.fixture
def engine_factory(patient_factory):
    """Factory for creating engines with optional patient/config overrides."""
    def _factory(config=None, start=False, **patient_overrides):
        if config is None:
            config = SimulationConfig(mode="awake")
        engine = _build_engine(patient_factory(**patient_overrides), config)
        if start:
            engine.start()
        return engine

    return _factory


@pytest.fixture
def awake_engine(patient):
    """Engine initialized in the awake state."""
    config = SimulationConfig(mode="awake")
    engine = _build_engine(patient, config)
    engine.start()
    return engine


@pytest.fixture
def anesthetized_engine(patient):
    """Engine initialized in a steady-state anesthetized configuration."""
    config = SimulationConfig(mode="steady_state", maint_type="tiva")
    engine = _build_engine(patient, config)
    engine.start()
    return engine


@pytest.fixture
def advance_time():
    """Helper to advance simulations using consistent step handling.

    Note: ``monitors=False`` calls ``step_simulation`` directly, bypassing
    ``SimulationEngine.step()`` (so CSV recorder logging and the 12-hour limit
    only run when ``monitors=True`` or ``engine.step()`` is called).
    """
    from anasim.core import runtime as runtime_core

    def _step(engine: SimulationEngine, step_dt: float, monitors: bool) -> None:
        if monitors:
            engine.step(step_dt)
        elif step_dt > 0 and engine.running:
            runtime_core.step_simulation(engine, step_dt, update_monitors=False)
            engine.state.time = round(engine.state.time + step_dt, 9)

    def _advance(engine, seconds, dt=1.0, *, monitors=True):
        if seconds <= 0:
            return
        steps = int(seconds / dt + 1e-12)
        for _ in range(steps):
            _step(engine, dt, monitors)
        remainder = seconds - steps * dt
        if remainder > 1e-9:
            _step(engine, remainder, monitors)

    return _advance


class ShockSucceeds:
    """Deterministic RNG stub whose random() always succeeds on shock termination."""

    def random(self) -> float:
        return 0.0


@pytest.fixture
def shock_succeeds() -> ShockSucceeds:
    """Fixture providing a deterministic shock RNG that always terminates shockable rhythms."""
    return ShockSucceeds()


@pytest.fixture
def advance_web_session():
    """Advance a WebSession by `seconds` at 50x speed in 10 s simulation chunks."""
    import json

    def _advance_web(session, seconds: float) -> dict[str, Any]:
        session.command("speed", json.dumps({"value": 50}))
        session.command("run", json.dumps({"running": True}))
        remaining = float(seconds)
        if remaining <= 0.0:
            return json.loads(session.advance(0.0))
        snap: dict[str, Any] = {}
        while remaining > 0.0:
            chunk = min(10.0, remaining)
            snap = json.loads(session.advance(chunk / 50.0))
            remaining -= chunk
        return snap

    return _advance_web


@pytest.fixture
def advance_case(advance_time):
    """Advance a WebSession case loop cleanly without 100 Hz waveform rendering unless requested."""
    def _advance_case(
        session,
        seconds: float,
        *,
        dt: float = 2.0,
        monitors: bool = False,
        force: bool = False,
        until=None,
    ) -> None:
        assert session.case_run is not None
        if seconds <= 0.0:
            return
        was_running = session.engine.running
        if not was_running:
            session.engine.start()
        try:
            remaining = float(seconds)
            while remaining > 1e-9:
                step = min(dt, remaining)
                session.case_run.before_step()
                advance_time(session.engine, step, dt=step, monitors=monitors)
                session.case_run.observe(step, force=force)
                remaining -= step
                if until is not None and until(session):
                    break
        finally:
            if not was_running:
                session.engine.stop()

    return _advance_case


@pytest.fixture
def measure_decay():
    """Step a detached PK copy until active Ce falls to `target_fraction`, returning minutes."""
    from anasim.patient.pk_models import AdenosinePK

    def _active_ce(model) -> float:
        return float(model.state.ce) + float(getattr(model, "m6g_excess_ce", 0.0))

    def _measure(
        model, target_fraction: float = 0.5, max_seconds: int = 3600, *, step_s: float | None = None,
    ) -> float:
        ce_target = _active_ce(model) * target_fraction
        if ce_target <= 0.0 or max_seconds <= 0:
            return 0.0
        is_adenosine = isinstance(model, AdenosinePK)
        if not is_adenosine and getattr(model, "circulation", 1.0) == 0.0:
            return max_seconds / 60.0
        clone = copy.deepcopy(model)
        dt = (0.25 if is_adenosine else 1.0) if step_s is None else float(step_s)
        horizon = min(max_seconds, 120) if is_adenosine else max_seconds
        n_steps = round(horizon / dt)
        for idx in range(1, n_steps + 1):
            clone.step(dt, 0.0)
            if _active_ce(clone) <= ce_target:
                return (idx * dt) / 60.0
        return horizon / 60.0

    return _measure
