"""Pure Python/NumPy numerical primitives (matrix exponential, Brent root finder, bounded BFGS).

Keeps the anasim runtime free of scipy so browser/Pyodide bundles load only numpy.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

# Scaling-and-squaring Pade approximant thresholds and exact integer coefficients
# (Higham, SIAM J Matrix Anal Appl 2005; 26:1179-1193, Table 2.3).
_PADE_LOWER: tuple[tuple[int, float, tuple[float, ...]], ...] = (
    (3, 1.495585217958292e-2, (120.0, 60.0, 12.0, 1.0)),
    (5, 2.539398330063230e-1, (30240.0, 15120.0, 3360.0, 420.0, 30.0, 1.0)),
    (
        7,
        9.504178996162932e-1,
        (17297280.0, 8648640.0, 1995840.0, 277200.0, 25200.0, 1512.0, 56.0, 1.0),
    ),
    (
        9,
        2.097847961257068e0,
        (
            17643225600.0,
            8821612800.0,
            2075673600.0,
            302702400.0,
            30270240.0,
            2162160.0,
            110880.0,
            3960.0,
            90.0,
            1.0,
        ),
    ),
)
_PADE13_THETA = 5.371920351148152e0
_PADE13_B = (
    64764752532480000.0,
    32382376266240000.0,
    7771770303897600.0,
    1187353796428800.0,
    129060195264000.0,
    10559470521600.0,
    670442572800.0,
    33522128640.0,
    1323241920.0,
    40840800.0,
    960960.0,
    16380.0,
    182.0,
    1.0,
)
_EPS = 2.220446049250313e-16


def expm(a: np.ndarray) -> np.ndarray:
    """Compute the matrix exponential of a real square 2D array via scaling and squaring Pade [13/13]."""
    arr = np.asarray(a, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"expm requires a square 2D array, got shape {arr.shape}")
    n = arr.shape[0]
    if n == 0:
        return np.empty((0, 0), dtype=float)
    if n == 1:
        val = float(arr[0, 0])
        if not math.isfinite(val):
            raise ValueError("expm input contains non-finite values")
        return np.array([[math.inf if val >= 709.782712893384 else math.exp(val)]], dtype=float)

    norm1 = float(np.linalg.norm(arr, 1))
    if norm1 == 0.0:
        return np.eye(n, dtype=float)
    if not math.isfinite(norm1):
        raise ValueError("expm input contains non-finite values")

    diag = np.diagonal(arr)
    if np.count_nonzero(arr - np.diag(diag)) == 0:
        return np.diag(np.where(diag >= 709.782712893384, math.inf, np.exp(np.minimum(diag, 709.782712893383))))

    # Trace shift A -> A - mu*I reduces norm and cancellation on dissipative systems (Higham 2005).
    # Skip the shift when |mu| or ||A - mu*I||_1 is large enough that exp(mu) or exp(A - mu*I)
    # could overflow/underflow into 0*inf = NaN on stiff dissipative systems.
    eye = np.eye(n, dtype=float)
    mu = float(np.trace(arr)) / n
    shifted = arr - mu * eye
    shifted_norm1 = float(np.linalg.norm(shifted, 1))
    if shifted_norm1 < norm1 and abs(mu) <= 300.0 and shifted_norm1 <= 300.0:
        work = shifted
        work_norm1 = shifted_norm1
        scale_factor = math.exp(mu)
    else:
        work = arr
        work_norm1 = norm1
        scale_factor = 1.0

    if work_norm1 == 0.0:
        return eye * scale_factor

    for degree, theta, b in _PADE_LOWER:
        if work_norm1 <= theta:
            a2 = work @ work
            powers = [eye, a2]
            for _ in range(2, (degree + 1) // 2):
                powers.append(powers[-1] @ a2)
            u_inner = np.zeros((n, n), dtype=float)
            v = np.zeros((n, n), dtype=float)
            for idx, p in enumerate(powers):
                v += b[2 * idx] * p
                u_inner += b[2 * idx + 1] * p
            u = work @ u_inner
            return np.linalg.solve(v - u, v + u) * scale_factor

    s = max(0, math.ceil(math.log2(work_norm1 / _PADE13_THETA)))
    if s > 25:
        # Very stiff matrices lose precision under deep scaling-and-squaring; use well-conditioned
        # eigendecomposition when available.
        eigvals, eigvecs = np.linalg.eig(arr)
        if np.all(np.isfinite(eigvals)) and np.all(eigvals.real <= 709.78) and float(np.linalg.cond(eigvecs)) < 1e8:
            exp_eigs = np.exp(np.maximum(eigvals.real, -750.0)) * np.exp(1j * eigvals.imag)
            res_eig = np.linalg.solve(eigvecs.T, (eigvecs * exp_eigs).T).T
            if np.all(np.isfinite(res_eig)):
                return np.asarray(res_eig.real, dtype=float)
    a_s = work * math.ldexp(1.0, -s) if s > 0 else work
    a2 = a_s @ a_s
    a4 = a2 @ a2
    a6 = a2 @ a4
    b = _PADE13_B
    u = a_s @ (
        a6 @ (b[13] * a6 + b[11] * a4 + b[9] * a2)
        + b[7] * a6
        + b[5] * a4
        + b[3] * a2
        + b[1] * eye
    )
    v = (
        a6 @ (b[12] * a6 + b[10] * a4 + b[8] * a2)
        + b[6] * a6
        + b[4] * a4
        + b[2] * a2
        + b[0] * eye
    )
    res = np.linalg.solve(v - u, v + u)
    for _ in range(s):
        res = res @ res
        if not np.all(np.isfinite(res)):
            break
    return res * scale_factor


def brentq(
    f: Callable[[float], float],
    a: float,
    b: float,
    *,
    xtol: float = 2e-12,
    rtol: float = 4.0 * _EPS,
    maxiter: int = 100,
) -> float:
    """Find a root of scalar f in [a, b] using Brent's bracketed method (Brent 1973)."""
    xa = float(a)
    xb = float(b)
    if not (math.isfinite(xa) and math.isfinite(xb)):
        raise ValueError("brentq bracket endpoints must be finite")
    fa = float(f(xa))
    fb = float(f(xb))
    if not (math.isfinite(fa) and math.isfinite(fb)):
        raise ValueError("brentq endpoint evaluation returned non-finite value")
    if fa == 0.0:
        return xa
    if fb == 0.0:
        return xb
    if (fa > 0.0 and fb > 0.0) or (fa < 0.0 and fb < 0.0):
        raise ValueError("f(a) and f(b) must have different signs")

    xc = xa
    fc = fa
    d = xb - xa
    e = d
    for _ in range(maxiter):
        if (fb > 0.0 and fc > 0.0) or (fb < 0.0 and fc < 0.0):
            xc = xa
            fc = fa
            d = xb - xa
            e = d
        if abs(fc) < abs(fb):
            xa, xb, xc = xb, xc, xb
            fa, fb, fc = fb, fc, fb

        tol = 0.5 * xtol + rtol * abs(xb)
        xm = 0.5 * (xc - xb)
        if abs(xm) <= tol or fb == 0.0:
            return xb

        if abs(e) >= tol and abs(fa) > abs(fb):
            s = fb / fa
            if xa == xc:
                p = 2.0 * xm * s
                q = 1.0 - s
            else:
                q_ratio = fa / fc
                r_ratio = fb / fc
                p = s * (2.0 * xm * q_ratio * (q_ratio - r_ratio) - (xb - xa) * (r_ratio - 1.0))
                q = (q_ratio - 1.0) * (r_ratio - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            else:
                p = -p
            if 2.0 * p < min(3.0 * xm * q - abs(tol * q), abs(e * q)):
                e = d
                d = p / q
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d

        xa = xb
        fa = fb
        if abs(d) > tol:
            xb += d
        else:
            xb += math.copysign(tol, xm)
        fb = float(f(xb))
        if not math.isfinite(fb):
            raise RuntimeError("brentq encountered non-finite function value")

    raise RuntimeError(f"brentq failed to converge within {maxiter} iterations")


def minimize_bounded(
    f: Callable[[np.ndarray], float],
    x0: Sequence[float] | np.ndarray,
    bounds: Sequence[tuple[float, float]],
    *,
    ftol: float = 1e-14,
    gtol: float = 1e-12,
    eps: float = 1e-8,
    maxiter: int = 200,
) -> np.ndarray:
    """Minimize a smooth low-dimensional function over box bounds via projected BFGS."""
    lo = np.array([float(b[0]) for b in bounds], dtype=float)
    hi = np.array([float(b[1]) for b in bounds], dtype=float)
    if np.any(lo > hi):
        raise ValueError("Lower bound exceeds upper bound")
    x = np.clip(np.asarray(x0, dtype=float), lo, hi)
    n = x.size
    if n == 0:
        return x
    span_all = hi - lo
    finite_span = np.where(np.isfinite(span_all), span_all, 1.0)
    bound_tol = np.where(
        np.isfinite(span_all),
        np.minimum(1e-12 * np.maximum(1.0, finite_span), 0.1 * finite_span),
        1e-12,
    )

    def _grad(pt: np.ndarray, f_pt: float) -> np.ndarray:
        g = np.zeros(n, dtype=float)
        for i in range(n):
            span = hi[i] - lo[i]
            if span <= 0.0:
                continue
            step = min(eps * max(1.0, abs(float(pt[i]))), 0.5 * span) if math.isfinite(span) else eps * max(1.0, abs(float(pt[i])))
            if pt[i] + step <= hi[i]:
                trial = pt.copy()
                trial[i] = pt[i] + step
                g[i] = (float(f(trial)) - f_pt) / step
            else:
                trial = pt.copy()
                trial[i] = pt[i] - step
                g[i] = (f_pt - float(f(trial))) / step
        return g

    def _projected_grad(pt: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        at_lo = np.isfinite(lo) & (pt <= lo + bound_tol) & (g > 0.0)
        at_hi = np.isfinite(hi) & (pt >= hi - bound_tol) & (g < 0.0)
        free = (hi > lo) & ~(at_lo | at_hi)
        pg = np.where(free, g, 0.0)
        return pg, free

    fx = float(f(x))
    g = _grad(x, fx)
    eye = np.eye(n, dtype=float)
    inv_h = eye.copy()

    for _ in range(maxiter):
        pg, free = _projected_grad(x, g)
        if float(np.max(np.abs(pg))) <= gtol:
            break

        direction = np.zeros(n, dtype=float)
        if np.any(free):
            sub_h = inv_h[np.ix_(free, free)]
            direction[free] = -(sub_h @ g[free])
        if float(g @ direction) >= 0.0:
            inv_h = eye.copy()
            direction = -pg

        # Backtracking Armijo line search along the projected path; retry steepest descent once.
        improved = False
        for attempt in range(2):
            alpha = 1.0
            for _ in range(45):
                x_new = np.clip(x + alpha * direction, lo, hi)
                step_vec = x_new - x
                slope = float(g @ step_vec)
                if slope >= 0.0:
                    break
                f_new = float(f(x_new))
                if math.isfinite(f_new) and f_new <= fx + 1e-4 * slope:
                    g_new = _grad(x_new, f_new)
                    y_vec = g_new - g
                    sy = float(step_vec @ y_vec)
                    if sy > 1e-14 * float(np.linalg.norm(step_vec) * np.linalg.norm(y_vec)):
                        rho = 1.0 / sy
                        v_mat = eye - rho * np.outer(step_vec, y_vec)
                        inv_h = v_mat @ inv_h @ v_mat.T + rho * np.outer(step_vec, step_vec)
                    else:
                        inv_h = eye.copy()
                    f_drop = abs(fx - f_new)
                    x, fx, g = x_new, f_new, g_new
                    improved = True
                    if f_drop <= ftol * max(1.0, abs(fx)) and float(np.max(np.abs(_projected_grad(x, g)[0]))) <= 1e-7:
                        return x
                    break
                alpha *= 0.5
            if improved or attempt == 1:
                break
            inv_h = eye.copy()
            direction = -pg

        if not improved:
            break

    return x
