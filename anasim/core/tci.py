"""Target-controlled infusion (Shafer and Gregg 1992)."""

import math

import numpy as np

from anasim.core.numerics import expm
from anasim.core.utils import clamp, fill_response_rows
from anasim.patient.domain import finite_number

PREDICTION_HORIZON_S = 600.0
PREDICTION_GRID_S = 1.0


def _discretize_augmented(A: np.ndarray, B: np.ndarray, dt: float) -> np.ndarray:
    """Exact zero-order-hold augmented transition matrix of dx/dt = A x + B u."""
    n = A.shape[0]
    if n == 1:
        a = float(A[0, 0]) * dt
        b = float(B[0, 0])
        ea = math.exp(a)
        b_term = (math.expm1(a) / a * dt if abs(a) > 1e-12 else dt) * b
        return np.array([[ea, b_term], [0.0, 1.0]], dtype=float)
    augmented = np.zeros((n + 1, n + 1))
    augmented[:n, :n] = A
    augmented[:n, n:] = B
    return expm(augmented * dt)


def _discretize(A: np.ndarray, B: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact zero-order-hold discretization of dx/dt = A x + B u."""
    n = A.shape[0]
    transition = _discretize_augmented(A, B, dt)
    return transition[:n, :n], transition[:n, n:]


def _mat_pow(mat: np.ndarray, power: int) -> np.ndarray:
    """Integer matrix power via binary exponentiation for power >= 1."""
    if power == 1:
        return mat
    result: np.ndarray | None = None
    base = mat
    exp = power
    while exp > 0:
        if exp & 1:
            result = base if result is None else result @ base
        exp >>= 1
        if exp > 0:
            base = base @ base
    assert result is not None
    return result


def _observable_indices(A: np.ndarray, seeds: tuple[int, ...]) -> list[int]:
    """Return sorted state indices that can influence any seed state under dx/dt = A x."""
    rows = A.tolist()
    n = len(rows)
    seen = set(seeds)
    stack = list(seen)
    while stack:
        row_vals = rows[stack.pop()]
        for col in range(n):
            if col not in seen and row_vals[col] != 0.0:
                seen.add(col)
                stack.append(col)
    return sorted(seen)


def _pk_signature(pk_model) -> tuple[float, ...]:
    return (
        float(pk_model.v1),
        float(pk_model.v2),
        float(pk_model.v3),
        float(pk_model.elimination_clearance),
        float(pk_model.cl2),
        float(pk_model.cl3),
        float(pk_model.ke0),
        float(pk_model.basal_input_rate),
        float(pk_model.circulation),
        float(pk_model.effect_input_fraction),
        float(pk_model.temp_dist_scale),
    )


class TCIController:
    """Plasma- or effect-site-targeted TCI with a pump rate limit.

    Each update selects the largest rate that keeps the predicted concentration
    at or below target over the horizon. Above target, the infusion pauses.
    """

    def __init__(
        self,
        pk_model,
        target_compartment: str = "effect_site",
        max_rate: float = 1200.0,
        sampling_time: float = 1.0,
        control_time: float = 10.0,
    ):
        """Build a controller for pk_model.

        Args:
            pk_model: PK model exposing get_ss_matrices() and state_vector().
            target_compartment: "plasma" or "effect_site".
            max_rate: Pump limit in model units per second.
            sampling_time: Interval between controller ticks (s).
            control_time: Interval between rate updates (s).
        """
        if not isinstance(target_compartment, str) or target_compartment not in ("plasma", "effect_site"):
            raise ValueError("target_compartment must be 'plasma' or 'effect_site'")
        max_rate = finite_number("max_rate", max_rate)
        if max_rate <= 0.0:
            raise ValueError("max_rate must be positive")
        sampling_time = finite_number("sampling_time", sampling_time)
        control_time = finite_number("control_time", control_time)
        if sampling_time <= 0.0:
            raise ValueError("sampling_time must be positive")
        if control_time <= 0.0:
            raise ValueError("control_time must be positive")
        if sampling_time > control_time:
            raise ValueError("Sampling time cannot be larger than control time")
        self.target_compartment = target_compartment
        self.pk_model = pk_model
        self.max_rate = max_rate
        self.sampling_time = sampling_time
        # Rate changes fall on sampling instants; prediction uses that same duration.
        self.control_time = math.ceil(control_time / sampling_time) * sampling_time
        self.target = 0.0
        self.infusion_rate = 0.0
        self._time = 0.0
        self._next_update = 0.0
        self._load_pk_model(pk_model)
        self.sync_state_estimate(pk_model)

    @property
    def next_update_time(self) -> float:
        """Simulation time (s) of the next scheduled TCI rate update."""
        return self._next_update

    def _load_pk_model(self, pk_model, signature: tuple[float, ...] | None = None) -> None:
        A_min, B = pk_model.get_ss_matrices()
        A = A_min / 60.0  # B already maps a per-second input to concentration per second.
        self.n_state = A.shape[0]
        self.target_id = 0 if self.target_compartment == "plasma" else self.n_state - 1
        obs = _observable_indices(A, (0, self.target_id))
        m = len(obs)
        reduced = m < self.n_state
        contiguous = reduced and obs == list(range(m))
        if contiguous:
            A_sub = A[:m, :m]
            B_sub = B[:m, :]
            sub_c1 = 0
            sub_target = self.target_id
        elif reduced:
            A_sub = A[np.ix_(obs, obs)]
            B_sub = B[obs, :]
            sub_c1 = obs.index(0)
            sub_target = obs.index(self.target_id)
        else:
            A_sub = A
            B_sub = B
            sub_c1 = 0
            sub_target = self.target_id

        M_grid = _discretize_augmented(A_sub, B_sub, PREDICTION_GRID_S)
        A_grid = M_grid[:m, :m]
        B_grid = M_grid[:m, m:]
        steps = int(PREDICTION_HORIZON_S / PREDICTION_GRID_S)
        pulse_steps = math.floor(self.control_time / PREDICTION_GRID_S)
        partial_time = self.control_time - pulse_steps * PREDICTION_GRID_S
        predictions = steps + int(partial_time > 0.0)
        self._free_response = np.zeros((predictions, self.n_state)) if reduced else np.empty((predictions, self.n_state))
        self._unit_response = np.zeros(predictions)
        self._basal_response = np.zeros(predictions)
        self.basal_input_rate = pk_model.effective_basal_input_rate
        response = np.empty((steps, m)) if reduced else self._free_response[:steps]
        if m == 1:
            response[:, 0] = float(A_grid[0, 0]) ** np.arange(1, steps + 1, dtype=float)
        else:
            fill_response_rows(response, A_grid, sub_target)
        if contiguous:
            self._free_response[:steps, :m] = response
        elif reduced:
            self._free_response[:steps, obs] = response

        # The pump pulse sums the impulse response C A^k B over its active steps.
        impulse = np.empty(steps)
        impulse[0] = B_grid[sub_target, 0]
        if steps > 1:
            impulse[1:] = response[:-1] @ B_grid[:, 0]
        unit = self._unit_response[:steps]
        cs: np.ndarray | None = None
        if pulse_steps:
            cs = np.cumsum(impulse)
            k = min(pulse_steps, steps)
            unit[:] = cs
            if k < steps:
                unit[k:] -= cs[:-k]
        M_partial: np.ndarray | None = None
        if partial_time > 0.0:
            M_partial = _discretize_augmented(A_sub, B_sub, partial_time)
            if pulse_steps < steps:
                B_partial = M_partial[:m, m:]
                partial_input = expm(A_sub * (PREDICTION_GRID_S - partial_time)) @ B_partial
                unit[pulse_steps] += partial_input[sub_target, 0]
                if pulse_steps + 1 < steps:
                    unit[pulse_steps + 1:] += response[:steps - pulse_steps - 1] @ partial_input[:, 0]
        if self.basal_input_rate:
            if cs is None:
                cs = np.cumsum(impulse)
            self._basal_response[:steps] = cs * self.basal_input_rate

        if M_partial is not None:
            M_stop = M_partial @ _mat_pow(M_grid, pulse_steps) if pulse_steps > 0 else M_partial
        else:
            M_stop = _mat_pow(M_grid, pulse_steps)
        A_stop = M_stop[:m, :m]
        B_stop = M_stop[:m, m:]

        def stop_terms(row: int) -> tuple[np.ndarray, float, float]:
            unit_stop = float(B_stop[row, 0])
            if reduced:
                full_free = np.zeros(self.n_state)
                full_free[obs] = A_stop[row]
            else:
                full_free = A_stop[row]
            return full_free, unit_stop, unit_stop * self.basal_input_rate

        self._stop_c1_free, self._stop_c1_unit, self._stop_c1_basal = stop_terms(sub_c1)
        self._stop_target_free, self._stop_target_unit, self._stop_target_basal = stop_terms(sub_target)
        if partial_time > 0.0:
            # A plasma peak at pump stop can lie between the one-second grid points.
            self._free_response[-1] = self._stop_target_free
            self._unit_response[-1] = self._stop_target_unit
            self._basal_response[-1] = self._stop_target_basal
        self._responsive = self._unit_response > 1e-6 * self._unit_response.max()
        sub_pulse_steps = pulse_steps if partial_time > 0.0 else pulse_steps - 1
        if self.target_compartment == "effect_site" and sub_pulse_steps > 0:
            # Effect-site peaks occur at or after pump stop; ignoring sub-pulse
            # decay steps prevents 1e-4 concentration noise from zeroing a 10 s step.
            post_pulse = self._responsive.copy()
            post_pulse[:min(sub_pulse_steps, steps)] = False
            if post_pulse.any():
                self._responsive = post_pulse
        self._resp_free = self._free_response[self._responsive]
        self._resp_basal = self._basal_response[self._responsive]
        self._resp_unit = self._unit_response[self._responsive]
        self._has_responsive = bool(self._resp_unit.size)
        self._signature = signature if signature is not None else _pk_signature(pk_model)

    def sync_from_pk_model(self, pk_model, rel_tol: float = 0.05, abs_tol: float = 1e-3) -> bool:
        """Reseed from live PK; return True if parameter drift required a model rebuild."""
        self.pk_model = pk_model
        signature = _pk_signature(pk_model)
        if rel_tol == 0.0 and abs_tol == 0.0:
            rebuilt = signature != self._signature
        else:
            rebuilt = any(
                abs(curr - prev) > max(abs(prev) * rel_tol, abs_tol)
                for prev, curr in zip(self._signature, signature, strict=True)
            )
        if rebuilt:
            self._load_pk_model(pk_model, signature)
        self.sync_state_estimate(pk_model)
        return rebuilt

    def sync_state_estimate(self, pk_model) -> None:
        """Seed the internal state estimate from the live PK compartments."""
        self.x = pk_model.state_vector().reshape(-1, 1)

    def set_target(self, target: float) -> None:
        """Change the target and recompute the rate at the next step."""
        self.target = max(0.0, finite_number("target", target))
        self._next_update = self._time

    def _control_rate(self) -> float:
        if self.target <= 0.0 or not self._has_responsive:
            return 0.0
        x = self.x[:, 0]
        free = self._resp_free @ x + self._resp_basal
        u_pulse = max(0.0, float(np.min((self.target - free) / self._resp_unit)))
        if self.target_compartment == "effect_site" and self._stop_c1_unit > 0.0:
            effect_frac = max(1e-6, float(self.pk_model.effect_input_fraction))
            c1_target = self.target / effect_frac
            u_c1 = max(0.0, (c1_target - float(self._stop_c1_free @ x) - self._stop_c1_basal) / self._stop_c1_unit)
            ce_at_stop = float(self._stop_target_free @ x) + self._stop_target_basal + self._stop_target_unit * u_c1
            blend = clamp((ce_at_stop / self.target - 0.98) / 0.018, 0.0, 1.0)
            rate = (1.0 - blend) * u_pulse + blend * min(u_pulse, u_c1)
        else:
            rate = u_pulse
        return clamp(rate, 0.0, self.max_rate)

    def recompute(self, sim_time: float) -> float:
        """Force an immediate control-rate update at sim_time."""
        if not math.isfinite(sim_time):
            return self.infusion_rate
        self._time = sim_time
        self._next_update = sim_time
        return self.step(sim_time=sim_time)

    def step(self, target: float | None = None, sim_time: float | None = None) -> float:
        """Advance one sampling interval and return the infusion rate (model units/s)."""
        if sim_time is not None:
            if not math.isfinite(sim_time):
                return self.infusion_rate
            self._time = sim_time
        if target is not None and target != self.target:
            self.set_target(target)
        time_eps = 1e-9 * max(1.0, abs(self._time))
        if self._time + time_eps >= self._next_update:
            self.sync_from_pk_model(self.pk_model, rel_tol=0.0, abs_tol=0.0)
            self.infusion_rate = self._control_rate()
            self._next_update = self._time + self.control_time
        if sim_time is None:
            self._time += self.sampling_time
        return self.infusion_rate
