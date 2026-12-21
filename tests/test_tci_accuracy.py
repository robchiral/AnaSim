import copy
import math

import numpy as np
import pytest

from anasim.core.drug_registry import get_drug_spec
from anasim.core.runtime import step_simulation
from anasim.core.state import SimulationConfig
from anasim.core.tci import (
    PREDICTION_GRID_S,
    PREDICTION_HORIZON_S,
    TCIController,
    _discretize,
)
from anasim.patient.pk_models import (
    EpinephrinePK,
    NorepinephrinePK,
    PropofolPKEleveld,
    RemifentanilPKEleveld,
)


@pytest.mark.invariant
def test_effect_site_tci_infuses_through_arrest(engine_factory, advance_time):
    """The pump does not detect arrest. Propofol pools in plasma and reaches the
    effect site once compressions restore flow."""
    engine = engine_factory(config=SimulationConfig(tci_enabled=True), start=True)
    engine.enable_tci("propofol", 3.0)
    advance_time(engine, 300.0, dt=1.0, monitors=False)
    engine.set_rhythm("VFIB")
    advance_time(engine, 15.0, dt=1.0, monitors=False)
    propofol = engine.pk["propofol"]
    cp, ce = propofol.state.c1, propofol.state.ce
    advance_time(engine, 120.0, dt=1.0, monitors=False)
    assert propofol.state.c1 > cp + 1.0
    assert propofol.state.ce == pytest.approx(ce)
    engine.set_chest_compressions(True)
    advance_time(engine, 300.0, dt=1.0, monitors=False)
    assert propofol.state.ce > 1.2 * 3.0


@pytest.mark.clinical
@pytest.mark.parametrize(
    ("pk_cls", "compartment", "max_rate", "t90_limit_s", "sampling_time"),
    [
        (PropofolPKEleveld, "effect_site", 50.0, 180, 1.0),
        (PropofolPKEleveld, "plasma", 50.0, 30, 1.0),
        (RemifentanilPKEleveld, "effect_site", 500.0, 90, 1.0),
        (EpinephrinePK, "plasma", 100.0, 30, 1.5),
    ],
)
def test_controller_reaches_target_without_overshoot_and_follows_a_decrease(
    patient_factory, pk_cls, compartment, max_rate, t90_limit_s, sampling_time
):
    """Shafer and Gregg 1992: the peak-constrained controller never overshoots."""
    pk = pk_cls(patient_factory(age=45))
    tci = TCIController(
        pk_model=pk, target_compartment=compartment, max_rate=max_rate, sampling_time=sampling_time
    )

    def concentration():
        return pk.state.ce if compartment == "effect_site" else pk.state.c1

    target = 4.0
    history = []
    for _ in range(round(300 / sampling_time)):
        pk.step(sampling_time, tci.step(target))
        history.append(concentration())
    trace = np.asarray(history)

    reached = np.flatnonzero(trace >= 0.9 * target)
    assert reached.size > 0
    assert reached[0] * sampling_time < t90_limit_s
    assert trace.max() < 1.03 * target
    assert trace[-round(60 / sampling_time):].mean() == pytest.approx(target, rel=0.02)

    lower = 2.5
    for _ in range(round(600 / sampling_time)):
        pk.step(sampling_time, tci.step(lower))
    assert concentration() == pytest.approx(lower, rel=0.03)


def test_norepinephrine_tci_includes_secretion_and_propofol_clearance(patient_factory):
    pk = NorepinephrinePK(patient_factory(age=35))
    controller = TCIController(pk, target_compartment="plasma", sampling_time=1.0)
    controller.set_target(1.0)
    rates = []
    for propofol in (0.0, 3.53):
        pk.update_propofol(propofol)
        for _ in range(1800):
            pk.step(1.0, controller.step())
        assert pk.state.c1 == pytest.approx(1.0, abs=0.015)
        required_rate = (pk.elimination_clearance - pk.endogenous_ug_min) / 60.0
        assert controller.infusion_rate == pytest.approx(required_rate, rel=0.01)
        rates.append(controller.infusion_rate)
    assert rates[1] < 0.9 * rates[0]
    # A target below endogenous concentration stops exogenous input.
    controller.set_target(0.2)
    for _ in range(3600):
        pk.step(1.0, controller.step())
    assert controller.infusion_rate == 0.0
    assert pk.state.c1 == pytest.approx(pk.endogenous_ug_min / pk.elimination_clearance, rel=0.005)


def test_norepinephrine_tci_tracks_target_under_reduced_circulation(patient_factory):
    """Reduced circulation scales both norepinephrine clearance and endogenous spillover in TCI."""
    rates = {}
    for circulation in (1.0, 0.5):
        pk = NorepinephrinePK(patient_factory(age=35))
        pk.circulation = circulation
        controller = TCIController(pk, target_compartment="plasma", sampling_time=1.0)
        controller.set_target(2.0)
        for _ in range(1800):
            pk.step(1.0, controller.step())
        assert pk.state.c1 == pytest.approx(2.0, abs=0.03)
        rates[circulation] = controller.infusion_rate
    assert rates[0.5] == pytest.approx(0.5 * rates[1.0], rel=0.05)


def _stepwise_tables(model, controller):
    """Propagate free, pump-pulse, and basal states one prediction interval at a time."""
    a_min, b = model.get_ss_matrices()
    a = a_min / 60.0
    a_grid, b_grid = _discretize(a, b, PREDICTION_GRID_S)
    target = controller.target_id
    pulse_steps = math.floor(controller.control_time / PREDICTION_GRID_S)
    partial = controller.control_time - pulse_steps * PREDICTION_GRID_S
    free, pulse, basal = np.eye(len(a)), np.zeros_like(b), np.zeros_like(b)
    rows = []
    for k in range(int(PREDICTION_HORIZON_S / PREDICTION_GRID_S)):
        free = a_grid @ free
        pulse = a_grid @ pulse
        if k < pulse_steps:
            pulse += b_grid
        elif k == pulse_steps and partial > 0.0:
            pulse += _discretize(a, b, PREDICTION_GRID_S - partial)[0] @ _discretize(a, b, partial)[1]
        basal = a_grid @ basal + b_grid * model.basal_input_rate
        rows.append((free[target], pulse[target, 0], basal[target, 0]))
    if partial > 0.0:
        stop, stop_input = _discretize(a, b, controller.control_time)
        rows.append((stop[target], stop_input[target, 0], stop_input[target, 0] * model.basal_input_rate))
    return [np.array(column) for column in zip(*rows, strict=True)]


@pytest.mark.invariant
@pytest.mark.parametrize("drug_key", ["epi", "nore", "roc", "propofol"])
def test_prediction_tables_match_stepwise_propagation(patient_factory, drug_key):
    spec = get_drug_spec(drug_key)
    model = spec.pk_model(patient_factory(age=70, weight=55), SimulationConfig())
    # Whole, fractional, sub-grid, and longer-than-horizon pump pulses.
    for sampling, control in ((1.0, 10.0), (1.5, 10.0), (0.1, 0.3), (1.0, 900.0)):
        controller = TCIController(model, target_compartment=spec.fixed_tci_mode or "effect_site",
                                   sampling_time=sampling, control_time=control)
        tables = (controller._free_response, controller._unit_response, controller._basal_response)
        for table, expected in zip(tables, _stepwise_tables(model, controller), strict=True):
            np.testing.assert_allclose(table, expected, rtol=1e-12, atol=1e-12)


class TestEngineTCI:
    """Pump-limited TCI inside the engine."""

    def test_rocuronium_plasma_target_and_reversal_prediction(self, engine_factory, advance_time):
        engine = engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="balanced", tci_enabled=True), start=True,
        )
        engine.enable_tci("roc", 0.8)
        assert engine.infusion_rates["roc"] > 0.0
        assert engine.tci["roc"].target_compartment == "plasma"
        advance_time(engine, 900.0, dt=2.0, monitors=False)
        assert engine.pk["roc"].state.c1 == pytest.approx(0.8, rel=0.03)
        assert engine.state.mac_sevo > 0.5
        assert 0.0 < engine.state.roc_ce < engine.pk["roc"].state.c1
        active = copy.deepcopy(engine)
        maint_rate = active.infusion_rates["roc"]
        active.give_drug_bolus("sugammadex", 4.0 * active.patient.weight)
        advance_time(active, 60.0, dt=2.0, monitors=False)
        assert active.infusion_rates["roc"] == pytest.approx(maint_rate, rel=0.05)
        assert active.state.tof > 85.0
        engine.disable_tci("roc")
        engine.give_drug_bolus("sugammadex", 4.0 * engine.patient.weight)
        advance_time(engine, 60.0, dt=2.0, monitors=False)
        assert engine.state.tof > 90.0
        before = engine.get_latest_state()
        models = (engine.pk["roc"], engine.tof_pd.sugammadex, engine.tof_pd.complex)
        compartments = [model.state_vector() for model in models]
        predicted = engine.get_predicted_csht("roc")
        assert (engine.state.time, engine.state.roc_ce, engine.state.tof) == (before.time, before.roc_ce, before.tof)
        assert engine.tof_pd.ce == before.roc_ce
        for model, initial in zip(models, compartments, strict=True):
            assert model.state_vector() == pytest.approx(initial)
        target = before.roc_ce / 2.0
        while engine.state.roc_ce > target and engine.state.time < before.time + 600.0:
            step_simulation(engine, 1.0, update_monitors=False)
            engine.state.time += 1.0
        observed = (engine.state.time - before.time) / 60.0
        assert engine.state.roc_ce <= target
        assert predicted == pytest.approx(observed, abs=2.0 / 60.0)

    @pytest.mark.clinical
    def test_blood_loss_raises_concentrations_above_target(self, engine_factory, advance_time):
        """Clinical pumps know only age, weight, height, and sex. After a 30%
        blood loss, lower clearance raises propofol and remifentanil (porcine Johnson
        2001, 2003) while the pump's prediction stays at target."""
        engine = engine_factory(config=SimulationConfig(mode="steady_state", tci_enabled=True), start=True)
        assert engine.infusion_rates["propofol"] > 0.0 and engine.infusion_rates["remi"] > 0.0
        assert engine.get_predicted_csht("nore") == 0.0
        targets = {key: engine.tci[key].target for key in ("propofol", "remi")}
        bis = engine.state.bis
        engine.start_hemorrhage(100.0)
        while engine.hemo.total_blood_out_ml < 0.3 * engine.hemo.blood_volume_0:
            step_simulation(engine, 2.0, update_monitors=False)
            engine.state.time += 2.0
        engine.stop_hemorrhage()
        advance_time(engine, 600.0, dt=2.0, monitors=False)
        for key, target in targets.items():
            assert engine.prediction_model(key).state.ce == pytest.approx(target, rel=0.02)
            assert engine.pk[key].state.ce > 1.2 * target
        assert engine.state.bis < bis - 5.0

    @pytest.mark.clinical
    def test_propofol_rises_above_target_after_midazolam(self, engine_factory, advance_time):
        """Midazolam slows propofol clearance (Vuyk 2009), which the pump's model omits."""
        engine = engine_factory(config=SimulationConfig(mode="awake", tci_enabled=True), start=True)
        engine.set_airway_mode("ETT")
        engine.enable_tci("propofol", 2.0)
        advance_time(engine, 600.0, dt=2.0, monitors=False)
        engine.give_drug_bolus("midazolam", 3.0)
        peak = 0.0
        for _ in range(300):
            step_simulation(engine, 2.0, update_monitors=False)
            engine.state.time += 2.0
            peak = max(peak, engine.state.propofol_ce)
        assert engine.prediction_model("propofol").state.ce == pytest.approx(2.0, rel=0.03)
        assert peak > 1.05 * 2.0

    def test_effect_site_induction_reaches_hypnosis_without_overshoot(self, engine_factory):
        """Engine-level effect-site TCI induction achieves BIS hypnosis without overshooting Ce."""
        engine = engine_factory(config=SimulationConfig(mode="awake", tci_enabled=True, dt=1.0, rng_seed=123), start=True)
        engine.set_airway_mode("Mask")
        engine.set_fgf(6.0, 0.0)
        engine.enable_tci("propofol", 4.0)
        peak = 0.0
        for _ in range(300):
            step_simulation(engine, 1.0, update_monitors=False)
            engine.state.time += 1.0
            peak = max(peak, engine.state.propofol_ce)
        assert peak < 4.0 * 1.03
        assert engine.state.propofol_ce == pytest.approx(4.0, rel=0.03)
        assert engine.state.bis < 60.0
        assert engine.state.loc > 0.90

    @pytest.mark.invariant
    def test_plasma_controller_does_not_bolus_after_resync(self, engine_factory, advance_time):
        """Resyncing to live PK state must not trigger max-rate boluses."""
        engine = engine_factory(config=SimulationConfig(mode="steady_state", tci_enabled=True), start=True)
        engine.set_drug_rate("nore", 5.0)
        advance_time(engine, 300.0, dt=2.0, monitors=False)
        engine.enable_tci("nore", engine.pk["nore"].state.c1, mode="plasma")
        target = engine.tci["nore"].target
        peak = 0.0
        for _ in range(120):
            step_simulation(engine, 1.0, update_monitors=False)
            engine.state.time += 1.0
            peak = max(peak, engine.pk["nore"].state.c1)
        assert peak < target * 1.03
        assert engine.pk["nore"].state.c1 == pytest.approx(target, rel=0.03)

    @pytest.mark.parametrize("manual_rate", [0.0, 120.0])
    def test_manual_rate_remains_in_control_after_tci(self, engine_factory, advance_time, manual_rate):
        engine = engine_factory(config=SimulationConfig(tci_enabled=True), start=True)
        engine.enable_tci("propofol", 4.0)
        advance_time(engine, 0.1, dt=0.1, monitors=False)
        assert engine.infusion_rates["propofol"] > 0

        engine.set_drug_rate("propofol", manual_rate)
        for _ in range(24):
            advance_time(engine, 0.5, dt=0.5, monitors=False)
            assert engine.infusion_rates["propofol"] == pytest.approx(manual_rate * engine.patient.weight / 60000)
        assert not engine.get_drug_state("propofol")["is_tci"]

    @staticmethod
    def _ventilated(engine_factory):
        engine = engine_factory(config=SimulationConfig(mode="awake", tci_enabled=True), start=True)
        engine.set_airway_mode("ETT")
        engine.set_vent_settings(rr=12, vt=0.5, peep=5.0, ie="1:2", mode="VCV")
        engine.set_vent_power(True)
        return engine

    @staticmethod
    def _peak_propofol_ce(engine, seconds, dt=2.0):
        peak = 0.0
        for _ in range(round(seconds / dt)):
            step_simulation(engine, dt, update_monitors=False)
            engine.state.time += dt
            peak = max(peak, engine.state.propofol_ce)
        return peak

    @pytest.mark.parametrize("induction", ["hand bolus", "manual rate"])
    def test_new_tci_program_assumes_no_drug_on_board(self, engine_factory, induction):
        """The pump does not see hand boluses, and a TCI program started after a
        manual rate begins from zero. Either way TCI loads again after induction."""
        engine = self._ventilated(engine_factory)
        if induction == "hand bolus":
            engine.give_drug_bolus("propofol", 2.0 * engine.patient.weight)
            self._peak_propofol_ce(engine, 120)
        else:
            engine.set_drug_rate("propofol", 200.0)
            self._peak_propofol_ce(engine, 360)
        engine.enable_tci("propofol", 3.0)
        assert self._peak_propofol_ce(engine, 300) > 1.5 * 3.0
        assert engine.prediction_model("propofol").state.ce == pytest.approx(3.0, rel=0.03)

    def test_stopped_tci_program_resumes_without_reloading(self, engine_factory):
        engine = self._ventilated(engine_factory)
        engine.enable_tci("propofol", 3.0)
        self._peak_propofol_ce(engine, 360)
        engine.set_drug_rate("propofol", 0.0)
        self._peak_propofol_ce(engine, 240)
        engine.enable_tci("propofol", 3.0)
        assert self._peak_propofol_ce(engine, 300) < 1.03 * 3.0

    @pytest.mark.invariant
    def test_steady_state_tci_smooth_maintenance_and_obese_targets(self, engine_factory, advance_time):
        """Maintenance TCI holds nonzero infusion rates without bang-bang oscillation,
        including in obese steady-state startup and rocuronium/phenylephrine TCI.
        """
        for kwargs in ({}, {"age": 40, "weight": 150.0, "height": 168.0, "sex": "female"}):
            engine = engine_factory(
                config=SimulationConfig(mode="steady_state", tci_enabled=True, dt=1.0, rng_seed=1),
                start=True,
                **kwargs,
            )
            prop_rates, remi_rates = [], []
            for _ in range(120):
                step_simulation(engine, 1.0, update_monitors=False)
                engine.state.time += 1.0
                prop_rates.append(engine.infusion_rates["propofol"])
                remi_rates.append(engine.infusion_rates["remi"])
            assert min(prop_rates) > 0.0 and min(remi_rates) > 0.0
            assert max(prop_rates) < 2.5 * min(prop_rates)
            assert max(remi_rates) < 2.5 * min(remi_rates)
            if kwargs:
                engine.enable_tci("roc", 4.5)
                engine.enable_tci("phenyl", 100.0)
                advance_time(engine, 210.0, dt=1.0, monitors=False)
                assert engine.state.tof < 5.0
                assert engine.pk["phenyl"].state.c1 > 90.0

    @pytest.mark.invariant
    def test_tci_induction_is_step_size_invariant(self, engine_factory):
        """Propofol TCI induction plasma and effect-site trajectories match across divisor and non-divisor dt."""
        endpoints = []
        for step_dt in (0.05, 0.10, 1.9):
            eng = engine_factory(config=SimulationConfig(mode="awake", tci_enabled=True, dt=0.1, rng_seed=1), start=True)
            eng.enable_tci("propofol", 4.0)
            elapsed = 0.0
            while elapsed < 12.0 - 1e-9:
                step = min(step_dt, 12.0 - elapsed)
                step_simulation(eng, step, update_monitors=False)
                eng.state.time += step
                elapsed += step
            endpoints.append((eng.pk["propofol"].state.c1, eng.state.propofol_ce))
        assert endpoints[1][0] == pytest.approx(endpoints[0][0], abs=0.01)
        assert endpoints[2][0] == pytest.approx(endpoints[1][0], rel=1e-3)
        assert endpoints[1][1] == pytest.approx(endpoints[0][1], abs=0.01)
        assert endpoints[2][1] == pytest.approx(endpoints[1][1], rel=1e-2)

    def test_tci_bolus_override_retargeting_zero_target_and_pump_pk_isolation(self, engine_factory, advance_time):
        """Hand boluses pause TCI, retargeting preserves plasma mode, target=0 disables TCI,
        and manual dosing leaves pump_pk parameters unchanged."""
        ctrl_eng = engine_factory(config=SimulationConfig(mode="awake", tci_enabled=True, rng_seed=1), start=True)
        ctrl_eng.enable_tci("nore", 5.0, mode="plasma")
        advance_time(ctrl_eng, 0.1, dt=0.1, monitors=False)
        assert ctrl_eng.infusion_rates["nore"] > 0.0
        ctrl_eng.give_drug_bolus("nore", 20.0)
        assert ctrl_eng.infusion_rates["nore"] == 0.0

        ctrl_eng.enable_tci("propofol", 3.0, mode="plasma")
        assert ctrl_eng.get_drug_state("propofol")["is_tci"] is True
        ctrl_eng.set_drug_target("propofol", 4.5)
        assert ctrl_eng.tci["propofol"].target_compartment == "plasma"
        ctrl_eng.enable_tci("propofol", 0.0)
        assert ctrl_eng.get_drug_state("propofol") == {"rate": 0.0, "target": 0.0, "is_tci": False}

        k10_ref = ctrl_eng.pump_pk["fentanyl"].k10
        ctrl_eng.give_drug_bolus("fentanyl", 100.0)
        ctrl_eng.set_drug_rate("fentanyl", 0.0)
        ctrl_eng.enable_tci("fentanyl", 2.0)
        assert ctrl_eng.pump_pk["fentanyl"].k10 == pytest.approx(k10_ref, rel=1e-9)

    def test_manual_tiva_and_balanced_steady_state_startup(self, engine_factory, advance_time):
        """Manual TIVA steady-state holds propofol Ce; balanced startup leaves fentanyl pump_pk empty."""
        manual_tiva = engine_factory(
            config=SimulationConfig(mode="steady_state", maint_type="tiva", tci_enabled=False, rng_seed=1),
            start=True,
        )
        ce_start = manual_tiva.state.propofol_ce
        for _ in range(29):
            manual_tiva.pk["propofol"].step(60.0, manual_tiva.infusion_rates["propofol"])
        advance_time(manual_tiva, 60.0, dt=2.0, monitors=False)
        assert manual_tiva.state.propofol_ce == pytest.approx(ce_start, rel=0.10)

        bal = engine_factory(config=SimulationConfig(mode="steady_state", maint_type="balanced", rng_seed=1))
        assert bal.pump_pk["fentanyl"].state.c1 == 0.0 and bal.pump_pk["fentanyl"].state.ce == 0.0


def test_controller_rebuilds_on_pk_drift(patient):
    """TCIController tracks target on fractional control intervals and rebuilds only on PK or temperature drift."""
    pk_prop = PropofolPKEleveld(patient)
    ctrl = TCIController(pk_prop, target_compartment="effect_site", sampling_time=0.35, control_time=1.05)
    peak = 0.0
    for _ in range(round(300 / 0.35)):
        pk_prop.step(0.35, ctrl.step(3.0))
        peak = max(peak, pk_prop.state.ce)
    assert peak < 3.0 * 1.03
    assert pk_prop.state.ce == pytest.approx(3.0, rel=0.03)
    assert ctrl.infusion_rate > 0.0
    pk_prop.effect_input_fraction = 0.5
    assert ctrl.sync_from_pk_model(pk_prop) is True
    assert ctrl.sync_from_pk_model(pk_prop) is False

    pk_nore = NorepinephrinePK(patient)
    nore_ctrl = TCIController(pk_nore, target_compartment="plasma", sampling_time=1.0)
    pk_nore.update_hemodynamics(1.0, 1.0, 1.0, temp_c=31.0)
    assert nore_ctrl.sync_from_pk_model(pk_nore) is True


@pytest.mark.invariant
def test_manual_csht_uses_live_pk_without_polluting_pump_pk(engine_factory, advance_time):
    """Manual boluses and infusions report CSHT from live PK without polluting population pump_pk."""
    manual = engine_factory(config=SimulationConfig(mode="awake", tci_enabled=False, rng_seed=1), start=True)
    manual.set_airway_mode("ETT")
    manual.set_vent_power(True)
    manual.give_drug_bolus("propofol", 150.0)
    manual.give_drug_bolus("fentanyl", 200.0)
    advance_time(manual, 120.0, dt=1.0, monitors=False)
    assert manual.get_predicted_csht("propofol") > 1.0
    assert manual.get_predicted_csht("fentanyl") > 5.0

    manual.set_drug_rate("propofol", 10.0)
    advance_time(manual, 480.0, dt=2.0, monitors=False)
    assert 2.0 < manual.get_predicted_csht("propofol") < 30.0

    tci_eng = engine_factory(config=SimulationConfig(mode="awake", tci_enabled=True, rng_seed=1), start=True)
    tci_eng.set_drug_rate("propofol", 150.0)
    advance_time(tci_eng, 180.0, dt=1.0, monitors=False)
    assert tci_eng.pump_pk["propofol"].state.ce == 0.0
    assert tci_eng.get_predicted_csht("propofol") > 1.0


@pytest.mark.invariant
def test_tci_maintenance_concentrations_match_across_step_sizes(engine_factory, advance_time):
    """Effect-site TCI maintenance holds identical concentrations across dt=0.05, 0.1, and 1.0 s."""
    traces = []
    for dt in (0.05, 0.1, 1.0):
        engine = engine_factory(
            config=SimulationConfig(mode="steady_state", tci_enabled=True, dt=dt, rng_seed=1),
            start=True,
        )
        advance_time(engine, 120.0, dt=dt, monitors=False)
        traces.append((engine.state.propofol_ce, engine.state.remi_ce))
    for trace in traces[1:]:
        assert trace == pytest.approx(traces[0], rel=0.01)


@pytest.mark.invariant
def test_tci_long_control_time_avoids_effect_site_overshoot(patient_factory):
    """Direct TCIController with control_time > 20 s constrains post-stop peaks without Ce sag or bang-bang chattering."""
    for drug, target in (("propofol", 4.0), ("remi", 4.0)):
        for ct, steps, maint_start, ce_floor in ((120.0, 120, 60, 0.96), (900.0, 240, 180, 0.60)):
            model = get_drug_spec(drug).pk_model(patient_factory(age=40, weight=70), SimulationConfig())
            controller = TCIController(model, target_compartment="effect_site", sampling_time=10.0, control_time=ct)
            controller.set_target(target)
            max_ce = 0.0
            maint_rates = []
            maint_ces = []
            for i in range(steps):
                rate = controller.step(target=target, sim_time=i * 10.0)
                model.step(10.0, rate)
                max_ce = max(max_ce, model.state.ce)
                if i >= maint_start:
                    maint_rates.append(rate)
                    maint_ces.append(model.state.ce)
            assert max_ce <= target * 1.02
            assert min(maint_rates) > 0.0
            assert min(maint_ces) >= target * ce_floor
