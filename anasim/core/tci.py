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
        if a < 700.0:
            ea = math.exp(a) if a > -745.0 else 0.0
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


_TWO_PI_OVER_3 = 2.0 * math.pi / 3.0
_OBS_IDX_BY_M = {
    m: np.arange(m, dtype=np.intp)
    for m in (1, 2, 3, 4)
}
for _arr in _OBS_IDX_BY_M.values():
    _arr.flags.writeable = False
_OBS_IDX_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _obs_idx_for(n_comp: int, target_id: int) -> np.ndarray:
    key = (n_comp, target_id)
    arr = _OBS_IDX_CACHE.get(key)
    if arr is None:
        arr = np.array((*range(n_comp), target_id), dtype=np.intp)
        arr.flags.writeable = False
        _OBS_IDX_CACHE[key] = arr
    return arr


_T_49 = np.concatenate(
    (np.arange(0, 600, 24, dtype=float), np.arange(1, 25, dtype=float))
)[:, None]
_T_49.flags.writeable = False
_EMPTY_BOOL = np.zeros(0, dtype=bool)
_EMPTY_BOOL.flags.writeable = False
_EMPTY_FLOAT = np.zeros(0, dtype=float)
_EMPTY_FLOAT.flags.writeable = False


def _phi_spectral(lam: float, dt: float) -> float:
    x = lam * dt
    if abs(x) < 1e-6:
        return (1.0 + x * (0.5 + x * (1.0 / 6.0 + x / 24.0))) * dt
    if x > -745.0:
        return (math.expm1(x) / x) * dt
    return (-1.0 / x) * dt


def _spectral_exp_steps(lams_arr: np.ndarray, steps: int) -> np.ndarray:
    """Compute E[k, j] = exp((k + 1) * PREDICTION_GRID_S * lams[j]) for k = 0..steps-1."""
    if steps == 600 and PREDICTION_GRID_S == 1.0:
        e49 = np.exp(_T_49 * lams_arr)
        ec = e49[:25]
        ef = e49[25:]
        return (ec[:, None, :] * ef[None, :, :]).reshape(600, lams_arr.size)
    t_grid = np.arange(1, steps + 1, dtype=float)[:, None] * PREDICTION_GRID_S
    return np.exp(t_grid * lams_arr)


def _materialize_factored_resp_free(
    spec: tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, int],
) -> np.ndarray:
    """Expand factored Kronecker spectral rows into a dense matrix for repeated solves."""
    ec, ef, exp_stop, post_start, post_count, sel_start, sel_stop = spec
    m = ec.shape[1]
    E_steps = (ec[:, None, :] * ef[None, :, :]).reshape(600, m)
    if sel_stop <= 600:
        return E_steps[sel_start:sel_stop]
    E_all = np.empty((600 + post_count, m), dtype=float)
    E_all[:600] = E_steps
    E_all[600:] = E_steps[post_start:600] * exp_stop
    return E_all[sel_start:sel_stop]


def _spectral_3comp(
    d0: float,
    d1: float,
    d2: float,
    a01: float,
    a10: float,
    a02: float,
    a20: float,
    b0: float,
    a30: float = 0.0,
    d3: float = 0.0,
    *,
    has_ce: bool = False,
) -> tuple[tuple[float, ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Closed-form real spectral projectors (c1 and target rows only) for 3-compartment PK (+ optional Ce)."""
    if b0 <= 0.0 or a01 <= 0.0 or a10 <= 0.0 or a02 <= 0.0 or a20 <= 0.0:
        return None
    if has_ce and (a30 <= 0.0 or d3 >= 0.0):
        return None
    g1_sq = a01 * a10
    g2_sq = a02 * a20
    g1 = math.sqrt(g1_sq)
    g2 = math.sqrt(g2_sq)
    inv_s1 = math.sqrt(a01 / a10)
    inv_s2 = math.sqrt(a02 / a20)
    q = (d0 + d1 + d2) / 3.0
    r0, r1, r2 = d0 - q, d1 - q, d2 - q
    p_coeff = -0.5 * (r0 * r0 + r1 * r1 + r2 * r2) - g1_sq - g2_sq
    if p_coeff >= 0.0:
        return None
    rho = math.sqrt(-p_coeff / 3.0)
    c_coeff = -r0 * r1 * r2 + g1_sq * r2 + g2_sq * r1
    arg = -c_coeff / (2.0 * rho * rho * rho)
    arg = -1.0 if arg < -1.0 else (1.0 if arg > 1.0 else arg)
    theta = math.acos(arg) / 3.0
    lams = [
        q + 2.0 * rho * math.cos(theta),
        q + 2.0 * rho * math.cos(theta + _TWO_PI_OVER_3),
        q + 2.0 * rho * math.cos(theta - _TWO_PI_OVER_3),
    ]
    # Scalar Newton steps on the exact factored characteristic polynomial
    # restore full float64 precision even for stiff 1e3-separated eigenvalues.
    for k in range(3):
        lam = lams[k]
        for _ in range(3):
            e0 = lam - d0
            e1 = lam - d1
            e2 = lam - d2
            f_val = e0 * e1 * e2 - g1_sq * e2 - g2_sq * e1
            df_val = e0 * e1 + e0 * e2 + e1 * e2 - g1_sq - g2_sq
            if df_val == 0.0:
                return None
            step = f_val / df_val
            lam -= step
            if abs(step) <= 1e-15 * max(1e-12, abs(lam)):
                break
        if lam >= -1e-9:
            return None
        lams[k] = lam
    scale = max(1e-12, abs(d0), abs(d1), abs(d2), g1, g2)
    if (
        abs(lams[0] - lams[1]) < 1e-6 * scale
        or abs(lams[0] - lams[2]) < 1e-6 * scale
        or abs(lams[1] - lams[2]) < 1e-6 * scale
    ):
        return None
    m = 4 if has_ce else 3
    p_c1 = np.empty((m, m), dtype=float)
    pb_c1 = np.empty(m, dtype=float)
    p_target = np.empty((m, m), dtype=float) if has_ce else p_c1
    pb_target = np.empty(m, dtype=float) if has_ce else pb_c1
    ce_sum0 = ce_sum1 = ce_sum2 = 0.0
    max_entry = 0.0
    for k in range(3):
        lam = lams[k]
        dm1 = lam - d1
        dm2 = lam - d2
        if abs(dm1) < 1e-9 * scale or abs(dm2) < 1e-9 * scale:
            return None
        u1 = g1 / dm1
        u2 = g2 / dm2
        inv_n2 = 1.0 / (1.0 + u1 * u1 + u2 * u2)
        p00 = inv_n2
        p01 = u1 * inv_n2 * inv_s1
        p02 = u2 * inv_n2 * inv_s2
        m_k = max(abs(p00), abs(p01), abs(p02))
        p_c1[k, 0] = p00
        p_c1[k, 1] = p01
        p_c1[k, 2] = p02
        pb_c1[k] = p00 * b0
        if has_ce:
            p_c1[k, 3] = 0.0
            diff_ce = lam - d3
            if abs(diff_ce) < 1e-4 * max(1e-9, abs(lam), abs(d3)):
                return None
            c_ce = a30 / diff_ce
            p30 = c_ce * p00
            p31 = c_ce * p01
            p32 = c_ce * p02
            ce_sum0 += p30
            ce_sum1 += p31
            ce_sum2 += p32
            m_k = max(m_k, abs(p30), abs(p31), abs(p32))
            p_target[k, 0] = p30
            p_target[k, 1] = p31
            p_target[k, 2] = p32
            p_target[k, 3] = 0.0
            pb_target[k] = p30 * b0
        if m_k > max_entry:
            max_entry = m_k
    if has_ce:
        if d3 >= -1e-9:
            return None
        p_c1[3, :] = 0.0
        pb_c1[3] = 0.0
        p_target[3, 0] = -ce_sum0
        p_target[3, 1] = -ce_sum1
        p_target[3, 2] = -ce_sum2
        p_target[3, 3] = 1.0
        pb_target[3] = -ce_sum0 * b0
        max_entry = max(max_entry, abs(ce_sum0), abs(ce_sum1), abs(ce_sum2), 1.0)
        lams.append(d3)
    if max_entry > 1e4:
        return None
    return tuple(lams), p_c1, p_target, pb_c1, pb_target


def _spectral_2comp(
    d0: float,
    d1: float,
    a01: float,
    a10: float,
    b0: float,
    a20: float = 0.0,
    d2: float = 0.0,
    *,
    has_ce: bool = False,
) -> tuple[tuple[float, ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Closed-form real spectral projectors (c1 and target rows only) for 2-compartment PK (+ optional Ce)."""
    if b0 <= 0.0 or a01 <= 0.0 or a10 <= 0.0:
        return None
    if has_ce and (a20 <= 0.0 or d2 >= -1e-9):
        return None
    diff = d0 - d1
    bc = a01 * a10
    disc = diff * diff + 4.0 * bc
    if disc <= 1e-12 * max(1.0, d0 * d0 + d1 * d1 + bc):
        return None
    delta = math.sqrt(disc)
    l0 = 0.5 * (d0 + d1 + delta)
    l1 = 0.5 * (d0 + d1 - delta)
    if l0 >= -1e-9 or l1 >= -1e-9:
        return None
    if diff >= 0.0:
        u = 0.5 * (diff + delta)
        p0_00 = u / delta
        p1_00 = bc / (u * delta)
    else:
        v = 0.5 * (delta - diff)
        p1_00 = v / delta
        p0_00 = bc / (v * delta)
    p0_01 = a01 / delta
    p0_10 = a10 / delta
    if not has_ce:
        if max(abs(p0_00), abs(p1_00), abs(p0_01), abs(p0_10)) > 1e4:
            return None
        p_c1 = np.array([[p0_00, p0_01], [p1_00, -p0_01]], dtype=float)
        pb_c1 = np.array([p0_00 * b0, p1_00 * b0], dtype=float)
        return (l0, l1), p_c1, p_c1, pb_c1, pb_c1
    if (
        abs(l0 - d2) < 1e-4 * max(1e-9, abs(l0), abs(d2))
        or abs(l1 - d2) < 1e-4 * max(1e-9, abs(l1), abs(d2))
    ):
        return None
    c0 = a20 / (l0 - d2)
    c1 = a20 / (l1 - d2)
    p0_20, p0_21 = c0 * p0_00, c0 * p0_01
    p1_20, p1_21 = c1 * p1_00, -c1 * p0_01
    p2_20, p2_21 = -(p0_20 + p1_20), -(p0_21 + p1_21)
    if max(
        abs(p0_00), abs(p1_00), abs(p0_01), abs(p0_10),
        abs(p0_20), abs(p0_21), abs(p1_20), abs(p1_21), abs(p2_20), abs(p2_21),
    ) > 1e4:
        return None
    p_c1 = np.array([[p0_00, p0_01, 0.0], [p1_00, -p0_01, 0.0], [0.0, 0.0, 0.0]], dtype=float)
    p_target = np.array([[p0_20, p0_21, 0.0], [p1_20, p1_21, 0.0], [p2_20, p2_21, 1.0]], dtype=float)
    pb_c1 = np.array([p0_00 * b0, p1_00 * b0, 0.0], dtype=float)
    pb_target = np.array([p0_20 * b0, p1_20 * b0, p2_20 * b0], dtype=float)
    return (l0, l1, d2), p_c1, p_target, pb_c1, pb_target


def _mammillary_spectral(
    A: np.ndarray, B: np.ndarray, sub_c1: int = 0, sub_target: int = 0,
) -> tuple[tuple[float, ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Closed-form real spectral projectors for 2- or 3-compartment mammillary PK (+ optional Ce)."""
    m = A.shape[0]
    if m not in (2, 3, 4) or B.shape[1] != 1 or sub_c1 != 0:
        return None
    b0 = float(B[0, 0])
    if b0 <= 0.0:
        return None
    for idx in range(1, m):
        if float(B[idx, 0]) != 0.0:
            return None
    if m == 2:
        if sub_target != 0:
            return None
        return _spectral_2comp(
            float(A[0, 0]), float(A[1, 1]), float(A[0, 1]), float(A[1, 0]), b0, has_ce=False,
        )
    if m == 4 or (float(A[0, 2]) > 0.0 and float(A[2, 0]) > 0.0):
        has_ce = m == 4
        if sub_target != (3 if has_ce else 0):
            return None
        if has_ce:
            if (
                float(A[0, 3]) != 0.0 or float(A[1, 3]) != 0.0 or float(A[2, 3]) != 0.0
                or float(A[3, 1]) != 0.0 or float(A[3, 2]) != 0.0
            ):
                return None
            a30 = float(A[3, 0])
            d3 = float(A[3, 3])
        else:
            a30 = d3 = 0.0
        if float(A[1, 2]) != 0.0 or float(A[2, 1]) != 0.0:
            return None
        return _spectral_3comp(
            float(A[0, 0]), float(A[1, 1]), float(A[2, 2]),
            float(A[0, 1]), float(A[1, 0]), float(A[0, 2]), float(A[2, 0]),
            b0, a30, d3, has_ce=has_ce,
        )
    if sub_target != 2 or float(A[0, 2]) != 0.0 or float(A[1, 2]) != 0.0 or float(A[2, 1]) != 0.0:
        return None
    return _spectral_2comp(
        float(A[0, 0]), float(A[1, 1]), float(A[0, 1]), float(A[1, 0]),
        b0, float(A[2, 0]), float(A[2, 2]), has_ce=True,
    )


def _extract_mammillary_fast(
    pk_model, target_compartment: str,
) -> tuple[int, int, int, np.ndarray, bool, bool, int, int, tuple[tuple[float, ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None:
    """Bypass get_ss_matrices() and observability BFS for standard MammillaryPK models (single or multi-effect-site)."""
    if not hasattr(pk_model, "_v1") or getattr(pk_model, "_ce_source_idx", -1) != 0:
        return None
    effect_sites = pk_model.effect_sites
    if not effect_sites or effect_sites[-1][0] != "ce":
        return None
    if pk_model._pending_hemo is not None:
        pk_model._flush_hemodynamics()
    has_v2 = pk_model.v2 > 0.0
    has_v3 = pk_model.v3 > 0.0
    if not has_v2:
        return None
    v1 = pk_model._v1
    if v1 <= 0.0:
        return None
    inv_v1 = 1.0 / v1
    circ = pk_model.circulation
    elim = pk_model._cl1 * pk_model.cl1_scale * (1.0 if pk_model.intravascular_clearance else circ)
    cl2 = pk_model._cl2 * circ
    a01 = (cl2 * inv_v1) / 60.0
    a10 = (cl2 * pk_model._inv_v2) / 60.0
    d1 = -a10
    want_ce = target_compartment == "effect_site"
    n_comp = 3 if has_v3 else 2
    n_state = n_comp + len(effect_sites)
    target_id = (n_state - 1) if want_ce else 0
    rate = effect_sites[-1][1] * circ * pk_model._temp_dist_scale
    a_ce_0 = (rate * pk_model.effect_input_fraction) / 60.0
    d_ce = -rate / 60.0
    if has_v3:
        cl3 = pk_model._cl3 * circ
        a02 = (cl3 * inv_v1) / 60.0
        a20 = (cl3 * pk_model._inv_v3) / 60.0
        d2 = -a20
        d0 = -((elim + cl2 + cl3) * inv_v1) / 60.0
        spectral = _spectral_3comp(d0, d1, d2, a01, a10, a02, a20, inv_v1, a_ce_0, d_ce, has_ce=want_ce)
        if spectral is None:
            return None
        m = 4 if want_ce else 3
    else:
        d0 = -((elim + cl2) * inv_v1) / 60.0
        spectral = _spectral_2comp(d0, d1, a01, a10, inv_v1, a_ce_0, d_ce, has_ce=want_ce)
        if spectral is None:
            return None
        m = 3 if want_ce else 2
    reduced = m < n_state
    if want_ce and len(effect_sites) > 1:
        contiguous = False
        obs_idx = _obs_idx_for(n_comp, target_id)
        sub_target = n_comp
    else:
        contiguous = reduced
        obs_idx = _OBS_IDX_BY_M[m]
        sub_target = target_id
    return n_state, target_id, m, obs_idx, reduced, contiguous, 0, sub_target, spectral


def _pk_signature(pk_model) -> tuple[float, ...]:
    flush = getattr(pk_model, "_flush_hemodynamics", None)
    if flush is not None and getattr(pk_model, "_pending_hemo", None) is not None:
        flush()
    if hasattr(pk_model, "_v1"):
        circ = pk_model.circulation
        elim = pk_model._cl1 * pk_model.cl1_scale * (1.0 if pk_model.intravascular_clearance else circ)
        return (
            pk_model._v1,
            pk_model.v2,
            pk_model.v3,
            elim,
            pk_model._cl2,
            pk_model._cl3,
            pk_model.ke0,
            pk_model.basal_input_rate,
            circ,
            pk_model.effect_input_fraction,
            pk_model._temp_dist_scale,
        )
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
        if self._resp_P_target is not None:
            if self._free_base_E is not None:
                base = self._free_base_E @ self._resp_P_target
            else:
                assert self._factored_base_ec_ef is not None
                ec, ef = self._factored_base_ec_ef
                E_steps = (ec[:, None, :] * ef[None, :, :]).reshape(600, ec.shape[1])
                base = E_steps @ self._resp_P_target
        else:
            base = self._free_base
        if not self._obs_reduced:
            return base
        full = np.zeros((self._predictions, self.n_state), dtype=float)
        if self._obs_contiguous:
            full[:, : self._obs_m] = base
        else:
            full[:, self._obs_idx] = base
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
        spectral: tuple[tuple[float, ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
        fast = _extract_mammillary_fast(pk_model, self.target_compartment)
        if fast is not None:
            self.n_state, self.target_id, m, obs_idx, reduced, contiguous, sub_c1, sub_target, spectral = fast
            self._obs_m = m
            self._obs_idx = obs_idx
            self._obs_reduced = reduced
            self._obs_contiguous = contiguous
            A_sub: np.ndarray | None = None
            B_sub: np.ndarray | None = None
        else:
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
            spectral = _mammillary_spectral(A_sub, B_sub, sub_c1, sub_target) if m in (2, 3, 4) else None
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
        unit_all = np.zeros(total, dtype=float)
        basal_all = np.zeros(total, dtype=float) if self.basal_input_rate else None
        self._resp_P_target: np.ndarray | None = None
        self._resp_basal: np.ndarray | None = None
        self._factored_spec: tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, int] | None = None
        self._factored_base_ec_ef: tuple[np.ndarray, np.ndarray] | None = None
        self._factored_calls: int = 0
        self._free_base_E: np.ndarray | None = None
        factored_fast = (
            spectral is not None
            and steps == 600
            and PREDICTION_GRID_S == 1.0
            and not has_partial
            and mid_count == 0
        )

        if factored_fast:
            assert spectral is not None
            lams, p_c1, p_target, pb_c1, pb_target = spectral
            lams_arr = np.asarray(lams, dtype=float)
            self._resp_P_target = p_target
            e49 = np.exp(_T_49 * lams_arr)
            ec = e49[:25]
            ef = e49[25:]
            self._factored_base_ec_ef = (ec, ef)

            exp_stop = np.array(
                [math.exp(lam * self.control_time) if lam * self.control_time > -745.0 else 0.0 for lam in lams],
                dtype=float,
            )
            phi_stop = np.array([_phi_spectral(lam, self.control_time) for lam in lams], dtype=float)
            w_stop = pb_target * phi_stop

            self._stop_c1_free = exp_stop @ p_c1
            self._stop_c1_unit = float(phi_stop @ pb_c1)
            self._stop_c1_basal = self._stop_c1_unit * self.basal_input_rate
            self._stop_target_free = exp_stop @ p_target
            self._stop_target_unit = float(w_stop.sum())
            self._stop_target_basal = self._stop_target_unit * self.basal_input_rate

            w_pre = pb_target / lams_arr
            w_pre_sum = float(w_pre.sum())
            k = min(pulse_steps, 600)
            if k > 0:
                if k <= 24:
                    unit_all[:k] = ef[:k] @ w_pre - w_pre_sum
                else:
                    n_rows = (k + 23) // 24
                    unit_all[:k] = np.matmul(ec[:n_rows], (ef * w_pre).T).ravel()[:k] - w_pre_sum
            if post_count > 0:
                # unit_all[k:600] and unit_all[600:600+post_count] concatenate into all 600 rows of E_steps @ w_stop.
                np.matmul(ec, (ef * w_stop).T, out=unit_all[k : k + 600].reshape(25, 24))
            elif k < 600:
                u_post_buf = np.empty((25, 24), dtype=float)
                np.matmul(ec, (ef * w_stop).T, out=u_post_buf)
                unit_all[k:600] = u_post_buf.ravel()[: 600 - k]

            if basal_all is not None:
                cs_basal = np.empty(600, dtype=float)
                np.matmul(ec, (ef * w_pre).T, out=cs_basal.reshape(25, 24))
                cs_basal -= w_pre_sum
                np.multiply(cs_basal, self.basal_input_rate, out=basal_all[:600])
                if post_count > 0:
                    basal_all[600:total] = (unit_all[600:total] + cs_basal[post_start:600]) * self.basal_input_rate

            self._free_base = _EMPTY_FLOAT
            self._unit_base = unit_all[:600]
            self._basal_base = basal_all[:600] if basal_all is not None else None

            base_max = float(self._unit_base.max())
            post_max = float(unit_all[600:total].max()) if extra > 0 else 0.0
            unit_scale = base_max if base_max >= post_max else post_max
            sub_pulse_steps = pulse_steps - 1
            cut = (
                min(sub_pulse_steps, 600)
                if (self.target_compartment == "effect_site" and sub_pulse_steps > 0 and self.control_time <= 20.0)
                else 0
            )
            thresh_base = 1e-6 * base_max
            thresh_post = 1e-6 * unit_scale
            sel: slice | np.ndarray | None
            sel_bounds: tuple[int, int] | None = None
            if (
                base_max > 0.0
                and float(unit_all[cut:600].min()) > thresh_base
                and (extra == 0 or float(unit_all[600:total].min()) > thresh_post)
            ):
                sel_bounds = (cut, total)
                sel = slice(cut, total)
            else:
                full_mask = np.empty(total, dtype=bool)
                base_mask = full_mask[:600]
                np.greater(self._unit_base, thresh_base, out=base_mask)
                if cut > 0 and base_mask[cut:].any():
                    base_mask[:cut] = False
                if extra > 0:
                    np.greater(unit_all[600:total], thresh_post, out=full_mask[600:total])
                idx = np.flatnonzero(full_mask)
                if idx.size == 0:
                    sel = None
                elif int(idx[-1]) - int(idx[0]) + 1 == idx.size:
                    sel_bounds = (int(idx[0]), int(idx[-1]) + 1)
                    sel = slice(sel_bounds[0], sel_bounds[1])
                else:
                    sel = idx

            if sel is None:
                self._resp_free = _EMPTY_FLOAT
                self._resp_unit = _EMPTY_FLOAT
                self._inv_resp_unit = _EMPTY_FLOAT
                self._resp_basal = None
                self._has_responsive = False
                self._has_sub_pulse = False
                self._sub_mask = _EMPTY_BOOL
                self._post_mask = _EMPTY_BOOL
                self._sub_inv_unit = _EMPTY_FLOAT
                self._post_inv_unit = _EMPTY_FLOAT
            else:
                if sel_bounds is not None:
                    self._resp_free = _EMPTY_FLOAT
                    self._factored_spec = (ec, ef, exp_stop, post_start, post_count, sel_bounds[0], sel_bounds[1])
                else:
                    E_steps = (ec[:, None, :] * ef[None, :, :]).reshape(600, m)
                    if extra > 0:
                        E_all_full = np.empty((total, m), dtype=float)
                        E_all_full[:600] = E_steps
                        E_all_full[600:total] = E_steps[post_start:600] * exp_stop
                        self._resp_free = E_all_full[sel]
                    else:
                        self._resp_free = E_steps[sel]
                self._resp_unit = unit_all[sel]
                self._inv_resp_unit = 1.0 / self._resp_unit
                self._resp_basal = basal_all[sel] if basal_all is not None else None
                self._has_responsive = True
                if self.target_compartment == "effect_site" and sub_pulse_steps > 0 and self.control_time > 20.0:
                    sub_full = np.zeros(total, dtype=bool)
                    sub_full[: min(sub_pulse_steps, 600)] = True
                    sub_slice = sub_full[sel]
                    self._has_sub_pulse = bool(sub_slice.any())
                    self._sub_mask = sub_slice
                    self._post_mask = ~sub_slice
                    self._sub_inv_unit = self._inv_resp_unit[sub_slice] if self._has_sub_pulse else _EMPTY_FLOAT
                    self._post_inv_unit = self._inv_resp_unit[self._post_mask] if self._has_sub_pulse else self._inv_resp_unit
                else:
                    self._has_sub_pulse = False
                    self._sub_mask = _EMPTY_BOOL
                    self._post_mask = _EMPTY_BOOL
                    self._sub_inv_unit = _EMPTY_FLOAT
                    self._post_inv_unit = self._inv_resp_unit
            self._signature = signature if signature is not None else _pk_signature(pk_model)
            return

        if spectral is not None:
            lams, p_c1, p_target, pb_c1, pb_target = spectral
            lams_arr = np.asarray(lams, dtype=float)
            self._resp_P_target = p_target
            E_all = np.empty((total, m), dtype=float)
            E_steps = _spectral_exp_steps(lams_arr, steps)
            E_all[:steps] = E_steps

            exp_stop = np.array(
                [math.exp(lam * self.control_time) if lam * self.control_time > -745.0 else 0.0 for lam in lams],
                dtype=float,
            )
            phi_stop = np.array([_phi_spectral(lam, self.control_time) for lam in lams], dtype=float)
            w_stop = pb_target * phi_stop

            self._stop_c1_free = exp_stop @ p_c1
            self._stop_c1_unit = float(phi_stop @ pb_c1)
            self._stop_c1_basal = self._stop_c1_unit * self.basal_input_rate
            self._stop_target_free = exp_stop @ p_target
            self._stop_target_unit = float(w_stop.sum())
            self._stop_target_basal = self._stop_target_unit * self.basal_input_rate

            # Compute unit pulse response directly in spectral coordinates without impulse/cumsum.
            w_pre = pb_target / lams_arr
            w_pre_sum = float(w_pre.sum())
            k = min(pulse_steps, steps)
            unit = unit_all[:steps]
            if k > 0:
                unit[:k] = E_steps[:k] @ w_pre - w_pre_sum
            if k < steps:
                if has_partial:
                    exp_rem = np.array(
                        [
                            math.exp(lam * (PREDICTION_GRID_S - partial_time))
                            if lam * (PREDICTION_GRID_S - partial_time) > -745.0
                            else 0.0
                            for lam in lams
                        ],
                        dtype=float,
                    )
                    w_post_partial = w_stop * exp_rem
                    unit[k] = float(w_post_partial.sum())
                    if k + 1 < steps:
                        unit[k + 1:] = E_steps[: steps - k - 1] @ w_post_partial
                else:
                    unit[k:] = E_steps[: steps - k] @ w_stop

            cs_basal_full: np.ndarray | None = None
            if basal_all is not None:
                cs_basal_full = E_steps @ w_pre - w_pre_sum
                basal_all[:steps] = cs_basal_full * self.basal_input_rate

            if has_partial:
                E_all[steps] = exp_stop
                unit_all[steps] = self._stop_target_unit
                if basal_all is not None:
                    basal_all[steps] = self._stop_target_basal

            self._free_base_E = E_all[:predictions]
            self._free_base = E_all[:0]
            self._unit_base = unit_all[:predictions]
            self._basal_base = basal_all[:predictions] if basal_all is not None else None

            base_max = float(self._unit_base.max())
            full_mask = np.empty(total, dtype=bool)
            base_mask = full_mask[:predictions]
            np.greater(self._unit_base, 1e-6 * base_max, out=base_mask)
            sub_pulse_steps = pulse_steps if has_partial else pulse_steps - 1
            if self.target_compartment == "effect_site" and sub_pulse_steps > 0 and self.control_time <= 20.0:
                cut = min(sub_pulse_steps, steps)
                if base_mask[cut:].any():
                    base_mask[:cut] = False

            if extra > 0:
                unit_scale = base_max
                row_idx = predictions
                if mid_count > 0:
                    stride = 10
                    t_mids = np.arange(steps + stride, pulse_steps, stride, dtype=float) * PREDICTION_GRID_S
                    E_mid = np.exp(t_mids[:, None] * lams_arr)
                    E_all[row_idx : row_idx + mid_count] = E_mid
                    u_mid = E_mid @ w_pre - w_pre_sum
                    unit_all[row_idx : row_idx + mid_count] = u_mid
                    if basal_all is not None:
                        basal_all[row_idx : row_idx + mid_count] = u_mid * self.basal_input_rate
                    row_idx += mid_count
                    unit_scale = max(unit_scale, float(u_mid.max()))
                if post_count > 0:
                    E_post = E_steps[post_start:steps]
                    E_all[row_idx:total] = E_post * exp_stop
                    post_unit = E_post @ w_stop
                    unit_all[row_idx:total] = post_unit
                    if basal_all is not None:
                        assert cs_basal_full is not None
                        basal_all[row_idx:total] = (post_unit + cs_basal_full[post_start:steps]) * self.basal_input_rate
                    unit_scale = max(unit_scale, float(post_unit.max()))
                np.greater(unit_all[predictions:total], 1e-6 * unit_scale, out=full_mask[predictions:total])

            free_all = E_all
        else:
            free_all = np.empty((total, m), dtype=float)
            response = free_all[:steps]
            assert A_sub is not None and B_sub is not None
            M_grid = _discretize_augmented(A_sub, B_sub, PREDICTION_GRID_S)
            A_grid = M_grid[:m, :m]
            B_grid = M_grid[:m, m:]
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
                        unit[pulse_steps + 1:] += response[: steps - pulse_steps - 1] @ partial_input[:, 0]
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
            self._free_base_E = free_all[:0]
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

            if extra > 0:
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

        sub_full = np.zeros(total, dtype=bool)
        if self.target_compartment == "effect_site" and sub_pulse_steps > 0 and self.control_time > 20.0:
            sub_full[: min(sub_pulse_steps, steps)] = True
            if mid_count > 0:
                sub_full[predictions : predictions + mid_count] = True

        idx = np.flatnonzero(full_mask)
        if idx.size == 0:
            self._resp_free = free_all[:0]
            self._resp_unit = unit_all[:0]
            self._inv_resp_unit = unit_all[:0]
            self._resp_basal = None
            self._has_responsive = False
            self._has_sub_pulse = False
            self._sub_mask = np.zeros(0, dtype=bool)
            self._post_mask = np.zeros(0, dtype=bool)
            self._sub_inv_unit = unit_all[:0]
            self._post_inv_unit = unit_all[:0]
        else:
            sel = slice(int(idx[0]), int(idx[-1]) + 1) if int(idx[-1]) - int(idx[0]) + 1 == idx.size else idx
            self._resp_free = free_all[sel]
            self._resp_unit = unit_all[sel]
            self._inv_resp_unit = 1.0 / self._resp_unit
            self._resp_basal = basal_all[sel] if basal_all is not None else None
            self._has_responsive = True
            sub_slice = sub_full[sel]
            self._has_sub_pulse = bool(sub_slice.any())
            self._sub_mask = sub_slice
            self._post_mask = ~sub_slice
            self._sub_inv_unit = self._inv_resp_unit[sub_slice] if self._has_sub_pulse else unit_all[:0]
            self._post_inv_unit = self._inv_resp_unit[self._post_mask] if self._has_sub_pulse else self._inv_resp_unit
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
        if self._factored_spec is not None:
            assert self._resp_P_target is not None
            z = self._resp_P_target @ x
            self._factored_calls += 1
            if self._factored_calls >= 2:
                self._resp_free = _materialize_factored_resp_free(self._factored_spec)
                self._factored_spec = None
                free = self._resp_free @ z
            else:
                ec, ef, exp_stop, post_start, post_count, sel_start, sel_stop = self._factored_spec
                if sel_stop <= 600:
                    free_600 = np.empty(600, dtype=float)
                    np.matmul(ec, (ef * z).T, out=free_600.reshape(25, 24))
                    free = free_600[sel_start:sel_stop]
                else:
                    free_buf = np.empty(600 + post_count, dtype=float)
                    np.matmul(ec, (ef * z).T, out=free_buf[:600].reshape(25, 24))
                    wz = exp_stop * z
                    if post_start >= 576:
                        free_buf[600:] = ef[post_start - 576 :] @ (ec[24] * wz)
                    else:
                        c0 = post_start // 24
                        r0 = post_start - 24 * c0
                        free_buf[600:] = np.matmul(ec[c0:], (ef * wz).T).ravel()[r0:]
                    free = free_buf[sel_start:sel_stop]
        elif self._resp_P_target is not None:
            free = self._resp_free @ (self._resp_P_target @ x)
        else:
            free = self._resp_free @ x
        if self._resp_basal is not None:
            free = free + self._resp_basal
        u_pulse = max(0.0, float(np.min((self.target - free) * self._inv_resp_unit)))
        if self._has_sub_pulse:
            u_post = (
                max(0.0, float(np.min((self.target - free[self._post_mask]) * self._post_inv_unit)))
                if self._post_inv_unit.size > 0
                else math.inf
            )
            # Allow a bounded 1.5% sub-pulse maintenance tolerance when control_time > 20 s
            # so tiny early-step free-response ripples do not zero the interval and cause chattering.
            u_sub_tol = max(0.0, float(np.min((self.target * 1.015 - free[self._sub_mask]) * self._sub_inv_unit)))
            u_maint_cap = min(u_post, u_sub_tol)
        else:
            u_maint_cap = u_pulse
        stop_target_free_x: float | None = None
        if self._stop_target_unit > 0.0:
            stop_target_free_x = float(self._stop_target_free @ x)
            u_stop = max(
                0.0,
                (self.target - stop_target_free_x - self._stop_target_basal) / self._stop_target_unit,
            )
            if u_stop < u_pulse:
                u_pulse = u_stop
            if u_stop < u_maint_cap:
                u_maint_cap = u_stop
        if self.target_compartment == "effect_site" and self._stop_c1_unit > 0.0:
            effect_frac = max(1e-6, float(self.pk_model.effect_input_fraction))
            c1_target = self.target / effect_frac
            u_c1 = max(0.0, (c1_target - float(self._stop_c1_free @ x) - self._stop_c1_basal) / self._stop_c1_unit)
            if stop_target_free_x is None:
                stop_target_free_x = float(self._stop_target_free @ x)
            ce_at_stop = stop_target_free_x + self._stop_target_basal + self._stop_target_unit * u_c1
            blend = clamp((ce_at_stop / self.target - 0.98) / 0.018, 0.0, 1.0)
            rate = (1.0 - blend) * u_pulse + blend * min(u_maint_cap, u_c1)
        else:
            rate = u_pulse
        return clamp(rate, 0.0, self.max_rate)

    def recompute(self, sim_time: float) -> float:
        """Force an immediate control-rate update at sim_time."""
        if isinstance(sim_time, bool) or not math.isfinite(sim_time):
            return self.infusion_rate
        self._time = float(sim_time)
        self._next_update = self._time
        return self.step(sim_time=self._time)

    def step(self, target: float | None = None, sim_time: float | None = None) -> float:
        """Advance one sampling interval and return the infusion rate (model units/s)."""
        clean_target: float | None = None
        if target is not None:
            clean_target = max(0.0, finite_number("target", target))
        clean_time: float | None = None
        if sim_time is not None:
            if isinstance(sim_time, bool):
                raise ValueError("sim_time must be a number")
            try:
                t_val = float(sim_time)
            except (TypeError, ValueError) as exc:
                raise ValueError("sim_time must be a number") from exc
            if not math.isfinite(t_val):
                return self.infusion_rate
            clean_time = t_val
        if clean_time is not None:
            self._time = clean_time
        if clean_target is not None and clean_target != self.target:
            self.set_target(clean_target)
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
