"""Target-controlled infusion (Shafer and Gregg 1992)."""

import math
from functools import lru_cache

import numpy as np

from anasim.core.numerics import expm
from anasim.core.utils import clamp, fill_response_rows
from anasim.patient.domain import finite_number

PREDICTION_HORIZON_S = 600.0
PREDICTION_GRID_S = 1.0


def _phi1(z: float) -> float:
    if abs(z) > 1e-4:
        return math.expm1(z) / z
    return 1.0 + z * (0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0 + z / 120.0)))


def _phi1_diff_div(mu1: float, mu2: float, delta: float) -> float:
    if max(abs(mu1), abs(mu2)) <= 0.05:
        total = 0.5
        h = 1.0
        m2_pow = 1.0
        fact = 2.0
        for denom in (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0):
            m2_pow *= mu2
            h = mu1 * h + m2_pow
            fact *= denom
            total += h / fact
        return total
    return (_phi1(mu1) - _phi1(mu2)) / delta


def _discretize_augmented(A: np.ndarray, B: np.ndarray, dt: float) -> np.ndarray:
    """Exact zero-order-hold augmented transition matrix of dx/dt = A x + B u."""
    n = A.shape[0]
    if n == 1:
        a = float(A[0, 0]) * dt
        b = float(B[0, 0])
        ea = math.exp(a)
        b_term = _phi1(a) * dt * b
        return np.array([[ea, b_term], [0.0, 1.0]], dtype=float)
    if n == 2 and B.shape[1] == 1:
        a = float(A[0, 0]) * dt
        b = float(A[0, 1]) * dt
        c = float(A[1, 0]) * dt
        d = float(A[1, 1]) * dt
        diff = a - d
        bc = b * c
        disc = diff * diff + 4.0 * bc
        if disc > 0.0 and disc > 1e-6 * (diff * diff + 4.0 * abs(bc)):
            delta = math.sqrt(disc)
            mu1 = 0.5 * (a + d + delta)
            mu2 = 0.5 * (a + d - delta)
            max_abs = max(abs(mu1), abs(mu2))
            if (
                math.isfinite(mu1)
                and math.isfinite(mu2)
                and mu1 < 700.0
                and (max_abs <= 0.05 or delta > 1e-2 * max_abs)
            ):
                if diff >= 0.0:
                    u = 0.5 * (diff + delta)
                    p1_00 = u / delta
                    p2_00 = bc / (u * delta)
                else:
                    v = 0.5 * (delta - diff)
                    p2_00 = v / delta
                    p1_00 = bc / (v * delta)
                p1_01 = b / delta
                p1_10 = c / delta
                if max(abs(p1_00), abs(p2_00), abs(p1_01), abs(p1_10)) <= 1e3:
                    e1 = math.exp(mu1)
                    e2 = math.exp(mu2) if mu2 > -745.0 else 0.0
                    e_diff = e2 * math.expm1(delta) if (delta <= 1.0 and mu2 > -700.0) else (e1 - e2)
                    ea00 = e1 * p1_00 + e2 * p2_00
                    ea01 = e_diff * p1_01
                    ea10 = e_diff * p1_10
                    ea11 = e1 * p2_00 + e2 * p1_00
                    q1 = _phi1(mu1)
                    q2 = _phi1(mu2)
                    dq = _phi1_diff_div(mu1, mu2, delta)
                    phi00 = q1 * p1_00 + q2 * p2_00
                    phi01 = b * dq
                    phi10 = c * dq
                    phi11 = q1 * p2_00 + q2 * p1_00
                    g0 = float(B[0, 0]) * dt
                    g1 = float(B[1, 0]) * dt
                    b0 = phi00 * g0 + phi01 * g1
                    b1 = phi10 * g0 + phi11 * g1
                    return np.array(
                        [[ea00, ea01, b0], [ea10, ea11, b1], [0.0, 0.0, 1.0]],
                        dtype=float,
                    )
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


@lru_cache(maxsize=64)
def _observable_plan(
    n: int,
    target_id: int,
    pattern: bytes,
) -> tuple[tuple[int, ...], np.ndarray, np.ndarray, np.ndarray, bool, bool, int, int]:
    """Return cached observable index plan for an n x n nonzero pattern."""
    seen = {0, target_id}
    stack = list(seen)
    while stack:
        row = stack.pop()
        row_offset = row * n
        for col in range(n):
            if col not in seen and pattern[row_offset + col]:
                seen.add(col)
                stack.append(col)
    obs = tuple(sorted(seen))
    m = len(obs)
    reduced = m < n
    contiguous = reduced and obs == tuple(range(m))
    obs_idx = np.array(obs, dtype=np.intp)
    obs_idx.flags.writeable = False
    obs_rows = obs_idx[:, None]
    obs_cols = obs_idx[None, :]
    sub_c1 = 0 if (not reduced or contiguous) else obs.index(0)
    sub_target = target_id if (not reduced or contiguous) else obs.index(target_id)
    return obs, obs_idx, obs_rows, obs_cols, reduced, contiguous, sub_c1, sub_target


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
        self.control_time = max(1, math.ceil(control_time / sampling_time - 1e-9)) * sampling_time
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

    @property
    def _free_response(self) -> np.ndarray:
        if not self._obs_reduced:
            return self._free_base
        full = np.zeros((self._predictions, self.n_state), dtype=float)
        if self._obs_contiguous:
            full[:, : self._obs_m] = self._free_base
        else:
            full[:, self._obs_idx] = self._free_base
        return full

    @property
    def _unit_response(self) -> np.ndarray:
        return self._unit_base

    @property
    def _basal_response(self) -> np.ndarray:
        if self._basal_base is None:
            return np.zeros(self._predictions, dtype=float)
        return self._basal_base

    def _load_pk_model(self, pk_model, signature: tuple[float, ...] | None = None) -> None:
        A_min, B = pk_model.get_ss_matrices()
        A = A_min / 60.0  # B already maps a per-second input to concentration per second.
        self.n_state = A.shape[0]
        self.target_id = 0 if self.target_compartment == "plasma" else self.n_state - 1
        obs, obs_idx, obs_rows, obs_cols, reduced, contiguous, sub_c1, sub_target = _observable_plan(
            self.n_state, self.target_id, (A != 0.0).tobytes()
        )
        m = len(obs)
        self._obs_m = m
        self._obs_idx = obs_idx
        self._obs_reduced = reduced
        self._obs_contiguous = contiguous
        if contiguous:
            A_sub = A[:m, :m]
            B_sub = B[:m, :]
        elif reduced:
            A_sub = A[obs_rows, obs_cols]
            B_sub = B[obs_idx, :]
        else:
            A_sub = A
            B_sub = B

        M_grid = _discretize_augmented(A_sub, B_sub, PREDICTION_GRID_S)
        A_grid = M_grid[:m, :m]
        B_grid = M_grid[:m, m:]
        steps = int(PREDICTION_HORIZON_S / PREDICTION_GRID_S)
        pulse_steps = math.floor(self.control_time / PREDICTION_GRID_S)
        partial_time = self.control_time - pulse_steps * PREDICTION_GRID_S
        has_partial = partial_time > 0.0
        predictions = steps + (1 if has_partial else 0)
        self._predictions = predictions

        need_extra = self.target_compartment == "effect_site" and self.control_time > 0.0
        mid_count = ((pulse_steps - steps - 1) // 10) if (need_extra and pulse_steps > steps + 10) else 0
        post_start = max(0, steps - pulse_steps)
        post_count = (steps - post_start) if need_extra else 0
        extra = mid_count + post_count
        total = predictions + extra

        self.basal_input_rate = pk_model.effective_basal_input_rate
        free_all = np.empty((total, m), dtype=float)
        unit_all = np.zeros(total, dtype=float)
        basal_all = np.zeros(total, dtype=float) if self.basal_input_rate else None

        response = free_all[:steps]
        if m == 1:
            response[:, 0] = float(A_grid[0, 0]) ** np.arange(1, steps + 1, dtype=float)
        else:
            fill_response_rows(response, A_grid, sub_target)

        # The pump pulse sums the impulse response C A^k B over its active steps.
        impulse = np.empty(steps, dtype=float)
        impulse[0] = B_grid[sub_target, 0]
        if steps > 1:
            impulse[1:] = response[:-1] @ B_grid[:, 0]
        unit = unit_all[:steps]
        cs: np.ndarray | None = None
        if pulse_steps:
            cs = np.cumsum(impulse)
            k = min(pulse_steps, steps)
            unit[:] = cs
            if k < steps:
                unit[k:] -= cs[:-k]
        M_partial: np.ndarray | None = None
        if has_partial:
            M_partial = _discretize_augmented(A_sub, B_sub, partial_time)
            if pulse_steps < steps:
                B_partial = M_partial[:m, m:]
                partial_input = expm(A_sub * (PREDICTION_GRID_S - partial_time)) @ B_partial
                unit[pulse_steps] += partial_input[sub_target, 0]
                if pulse_steps + 1 < steps:
                    unit[pulse_steps + 1:] += response[:steps - pulse_steps - 1] @ partial_input[:, 0]
        if basal_all is not None:
            if cs is None:
                cs = np.cumsum(impulse)
            basal_all[:steps] = cs * self.basal_input_rate

        if M_partial is not None:
            M_stop = M_partial @ _mat_pow(M_grid, pulse_steps) if pulse_steps > 0 else M_partial
        else:
            M_stop = _mat_pow(M_grid, pulse_steps)
        A_stop = M_stop[:m, :m]
        B_stop = M_stop[:m, m:]

        self._stop_c1_free = A_stop[sub_c1]
        self._stop_c1_unit = float(B_stop[sub_c1, 0])
        self._stop_c1_basal = self._stop_c1_unit * self.basal_input_rate
        self._stop_target_free = A_stop[sub_target]
        self._stop_target_unit = float(B_stop[sub_target, 0])
        self._stop_target_basal = self._stop_target_unit * self.basal_input_rate

        if has_partial:
            # A plasma peak at pump stop can lie between the one-second grid points.
            free_all[steps] = self._stop_target_free
            unit_all[steps] = self._stop_target_unit
            if basal_all is not None:
                basal_all[steps] = self._stop_target_basal

        self._free_base = free_all[:predictions]
        self._unit_base = unit_all[:predictions]
        self._basal_base = basal_all[:predictions] if basal_all is not None else None

        base_max = float(self._unit_base.max())
        full_mask = np.empty(total, dtype=bool)
        base_mask = full_mask[:predictions]
        np.greater(self._unit_base, 1e-6 * base_max, out=base_mask)
        sub_pulse_steps = pulse_steps if has_partial else pulse_steps - 1
        if self.target_compartment == "effect_site" and sub_pulse_steps > 0 and self.control_time <= 20.0:
            # Effect-site peaks occur at or after pump stop; ignoring sub-pulse
            # decay steps prevents 1e-4 concentration noise from zeroing a 10 s step.
            cut = min(sub_pulse_steps, steps)
            if base_mask[cut:].any():
                base_mask[:cut] = False
        self._responsive = base_mask

        if extra > 0:
            # Cover any gap between PREDICTION_HORIZON_S and control_time for very long
            # control_time pulses, plus full post-stop decay up to PREDICTION_HORIZON_S
            # so slow effect-site drugs (e.g., rocuronium) never overshoot after pump stop.
            unit_scale = base_max
            row_idx = predictions
            if mid_count > 0:
                stride = 10
                M_stride = _mat_pow(M_grid, stride)
                M_cur = _mat_pow(M_grid, steps)
                for _t in range(steps + stride, pulse_steps, stride):
                    M_cur = M_stride @ M_cur
                    A_c = M_cur[:m, :m]
                    B_c = M_cur[:m, m:]
                    u_val = float(B_c[sub_target, 0])
                    free_all[row_idx] = A_c[sub_target]
                    unit_all[row_idx] = u_val
                    if basal_all is not None:
                        basal_all[row_idx] = u_val * self.basal_input_rate
                    row_idx += 1
                unit_scale = max(unit_scale, float(unit_all[predictions:row_idx].max()))
            if post_count > 0:
                post_resp = response[post_start:steps]
                post_unit = post_resp @ B_stop[:, 0]
                np.matmul(post_resp, A_stop, out=free_all[row_idx:total])
                unit_all[row_idx:total] = post_unit
                if basal_all is not None:
                    if cs is None:
                        cs = np.cumsum(impulse)
                    basal_all[row_idx:total] = (post_unit + cs[post_start:steps]) * self.basal_input_rate
                unit_scale = max(unit_scale, float(post_unit.max()))
            np.greater(unit_all[predictions:total], 1e-6 * unit_scale, out=full_mask[predictions:total])

        idx = np.flatnonzero(full_mask)
        if idx.size == 0:
            self._resp_free = free_all[:0]
            self._resp_unit = unit_all[:0]
            self._inv_resp_unit = unit_all[:0]
            self._resp_basal: np.ndarray | None = None
            self._has_responsive = False
        elif int(idx[-1]) - int(idx[0]) + 1 == idx.size:
            s0 = int(idx[0])
            s1 = int(idx[-1]) + 1
            self._resp_free = free_all[s0:s1]
            self._resp_unit = unit_all[s0:s1]
            self._inv_resp_unit = 1.0 / self._resp_unit
            self._resp_basal = basal_all[s0:s1] if basal_all is not None else None
            self._has_responsive = True
        else:
            self._resp_free = free_all[idx]
            self._resp_unit = unit_all[idx]
            self._inv_resp_unit = 1.0 / self._resp_unit
            self._resp_basal = basal_all[idx] if basal_all is not None else None
            self._has_responsive = True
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
        x_full = self.x[:, 0]
        if not self._obs_reduced:
            x = x_full
        elif self._obs_contiguous:
            x = x_full[: self._obs_m]
        else:
            x = x_full[self._obs_idx]
        free = self._resp_free @ x
        if self._resp_basal is not None:
            free = free + self._resp_basal
        u_pulse = max(0.0, float(np.min((self.target - free) * self._inv_resp_unit)))
        stop_target_free_x: float | None = None
        if self._stop_target_unit > 0.0:
            stop_target_free_x = float(self._stop_target_free @ x)
            u_stop = max(
                0.0,
                (self.target - stop_target_free_x - self._stop_target_basal) / self._stop_target_unit,
            )
            if u_stop < u_pulse:
                u_pulse = u_stop
        if self.target_compartment == "effect_site" and self._stop_c1_unit > 0.0:
            effect_frac = max(1e-6, float(self.pk_model.effect_input_fraction))
            c1_target = self.target / effect_frac
            u_c1 = max(0.0, (c1_target - float(self._stop_c1_free @ x) - self._stop_c1_basal) / self._stop_c1_unit)
            if stop_target_free_x is None:
                stop_target_free_x = float(self._stop_target_free @ x)
            ce_at_stop = stop_target_free_x + self._stop_target_basal + self._stop_target_unit * u_c1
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
            if self.target <= 0.0:
                self.infusion_rate = 0.0
            else:
                self.sync_from_pk_model(self.pk_model, rel_tol=0.0, abs_tol=0.0)
                self.infusion_rate = self._control_rate()
            self._next_update = self._time + self.control_time
        if sim_time is None:
            self._time += self.sampling_time
        return self.infusion_rate
