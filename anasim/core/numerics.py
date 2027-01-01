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
_PADE3_THETA = _PADE_LOWER[0][1]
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


def _build_eye_cache() -> dict[int, np.ndarray]:
    cache: dict[int, np.ndarray] = {}
    for size in range(1, 10):
        mat = np.eye(size, dtype=float)
        mat.flags.writeable = False
        cache[size] = mat
    return cache


_EYE_CACHE = _build_eye_cache()


def _norm1(mat: np.ndarray) -> float:
    return float(np.abs(mat).sum(axis=0).max())


def _balance_pow2(arr: np.ndarray, max_sweeps: int = 8) -> tuple[np.ndarray, list[int]]:
    """Apply exact power-of-2 Osborne diagonal similarity scaling D^-1 A D to reduce ||A||_1."""
    n = arr.shape[0]
    b = arr.copy()
    exps = [0] * n
    for _ in range(max_sweeps):
        converged = True
        for i in range(n):
            col_sum = float(np.sum(np.abs(b[:i, i])) + np.sum(np.abs(b[i + 1 :, i])))
            row_sum = float(np.sum(np.abs(b[i, :i])) + np.sum(np.abs(b[i, i + 1 :])))
            if col_sum == 0.0 or row_sum == 0.0 or not (math.isfinite(col_sum) and math.isfinite(row_sum)):
                continue
            k = round(0.5 * (math.log2(row_sum) - math.log2(col_sum)))
            if k == 0:
                continue
            new_exp = max(-510, min(510, exps[i] + k))
            k = new_exp - exps[i]
            if k == 0:
                continue
            f = math.ldexp(1.0, k)
            inv_f = math.ldexp(1.0, -k)
            scaled_sum = col_sum * f + row_sum * inv_f
            if not math.isfinite(scaled_sum):
                continue
            max_col = max(
                float(np.max(np.abs(b[:i, i]))) if i > 0 else 0.0,
                float(np.max(np.abs(b[i + 1 :, i]))) if i + 1 < n else 0.0,
            )
            max_row = max(
                float(np.max(np.abs(b[i, :i]))) if i > 0 else 0.0,
                float(np.max(np.abs(b[i, i + 1 :]))) if i + 1 < n else 0.0,
            )
            if not (math.isfinite(max_col * f) and math.isfinite(max_row * inv_f)):
                continue
            if scaled_sum < 0.95 * (col_sum + row_sum):
                b[i, :i] *= inv_f
                b[i, i + 1 :] *= inv_f
                b[:i, i] *= f
                b[i + 1 :, i] *= f
                exps[i] = new_exp
                converged = False
        if converged:
            break
    return b, exps


def expm(a: np.ndarray) -> np.ndarray:
    """Compute the matrix exponential of a real square 2D array via scaling-and-squaring Pade approximation (degrees 3, 5, 7, 9, and 13; Higham 2005)."""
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

    if not np.all(np.isfinite(arr)):
        raise ValueError("expm input contains non-finite values")
    norm1 = _norm1(arr)
    if norm1 == 0.0:
        return np.eye(n, dtype=float)
    if not math.isfinite(norm1):
        raise OverflowError("expm input L1 norm overflows float64")

    diag = np.diagonal(arr)
    if np.count_nonzero(arr) == np.count_nonzero(diag):
        return np.diag(np.where(diag >= 709.782712893384, math.inf, np.exp(np.minimum(diag, 709.782712893383))))

    # Balance poorly scaled high-norm matrices with exact power-of-2 similarity D^-1 A D so
    # fewer squarings are needed and V - U stays well conditioned without rounding error.
    bal_exps: list[int] | None = None
    if norm1 > _PADE13_THETA:
        bal, exps = _balance_pow2(arr)
        bal_norm1 = _norm1(bal)
        if bal_norm1 < 0.5 * norm1 and any(e != 0 for e in exps):
            arr = bal
            norm1 = bal_norm1
            bal_exps = exps

    # Trace shift A -> A - mu*I reduces norm and cancellation on dissipative systems (Higham 2005).
    # Skip when already within the Pade-3 threshold or when |mu| or ||A - mu*I||_1 is large enough
    # that exp(mu) or exp(A - mu*I) could overflow/underflow into 0*inf = NaN.
    eye = _EYE_CACHE.get(n)
    if eye is None:
        eye = np.eye(n, dtype=float)
    work = arr
    work_norm1 = norm1
    scale_mant = 1.0
    scale_exp = 0
    if norm1 > _PADE3_THETA:
        mu = float(diag.sum()) / n
        if mu != 0.0 and abs(mu) <= 300.0:
            shifted = arr.copy()
            shifted.flat[:: n + 1] -= mu
            shifted_norm1 = _norm1(shifted)
            if shifted_norm1 < norm1 and shifted_norm1 <= 300.0:
                work = shifted
                work_norm1 = shifted_norm1
                scale_mant, scale_exp = math.frexp(math.exp(mu))

    def _unbalance(mat: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            scaled = mat * scale_mant if scale_mant != 1.0 else mat
            if bal_exps is None:
                return np.ldexp(scaled, scale_exp) if scale_exp != 0 else scaled
            exp_arr = np.asarray(bal_exps, dtype=np.int64)
            return np.ldexp(scaled, (exp_arr[:, None] - exp_arr[None, :]) + scale_exp)

    if work_norm1 == 0.0:
        return _unbalance(eye)

    for degree, theta, b in _PADE_LOWER:
        if work_norm1 <= theta:
            a2 = work @ work
            if degree == 3:
                v = b[2] * a2 + b[0] * eye
                u = work @ (b[3] * a2 + b[1] * eye)
            elif degree == 5:
                a4 = a2 @ a2
                v = b[4] * a4 + b[2] * a2 + b[0] * eye
                u = work @ (b[5] * a4 + b[3] * a2 + b[1] * eye)
            elif degree == 7:
                a4 = a2 @ a2
                a6 = a4 @ a2
                v = b[6] * a6 + b[4] * a4 + b[2] * a2 + b[0] * eye
                u = work @ (b[7] * a6 + b[5] * a4 + b[3] * a2 + b[1] * eye)
            else:
                a4 = a2 @ a2
                a6 = a4 @ a2
                a8 = a4 @ a4
                v = b[8] * a8 + b[6] * a6 + b[4] * a4 + b[2] * a2 + b[0] * eye
                u = work @ (b[9] * a8 + b[7] * a6 + b[5] * a4 + b[3] * a2 + b[1] * eye)
            return _unbalance(np.linalg.solve(v - u, v + u))

    s = max(0, math.ceil(math.log2(work_norm1 / _PADE13_THETA)))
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
    # Propagate R = exp(A_s) - I = 2 (V - U)^-1 U via (I + R)^2 - I = 2R + R^2
    # while diagonal entries stay well above -1 so slow modes keep full precision;
    # switch to direct X = X^2 once any diagonal drops below -0.5 to prevent
    # catastrophic cancellation of exp(lam) - 1 rounding to -1.0 on stiff negative modes.
    r = np.linalg.solve(v - u, 2.0 * u)
    x: np.ndarray | None = None
    for step_idx in range(s):
        if x is None:
            if float(np.min(np.diagonal(r))) < -0.5:
                x = eye + r
            else:
                with np.errstate(over="ignore", invalid="ignore"):
                    r_next = 2.0 * r + r @ r
                if not np.all(np.isfinite(r_next)):
                    x = eye + r
                else:
                    r = r_next
                    continue
        with np.errstate(over="ignore", invalid="ignore"):
            x_next = x @ x
        if not np.all(np.isfinite(x_next)):
            # Finish all remaining squarings using finite/non-finite separation so
            # 0 * inf or 0 * nan does not corrupt decoupled or triangular finite blocks.
            x_work = x
            for _ in range(s - step_idx):
                bad = ~np.isfinite(x_work)
                x_fin = np.where(bad, 0.0, x_work)
                with np.errstate(over="ignore", invalid="ignore"):
                    prod = x_fin @ x_fin
                if np.any(bad):
                    pos = x_work > 0.0
                    neg = x_work < 0.0
                    pinf = np.isposinf(x_work)
                    ninf = np.isneginf(x_work)
                    isnan = np.isnan(x_work)
                    nz = pos | neg | isnan
                    has_pinf = (pinf @ pos) | (ninf @ neg) | (pos @ pinf) | (neg @ ninf) | np.isposinf(prod)
                    has_ninf = (pinf @ neg) | (ninf @ pos) | (pos @ ninf) | (neg @ pinf) | np.isneginf(prod)
                    has_nan = (isnan @ nz) | (nz @ isnan) | np.isnan(prod) | (has_pinf & has_ninf)
                    prod = np.where(has_pinf, math.inf, prod)
                    prod = np.where(has_ninf, -math.inf, prod)
                    prod = np.where(has_nan, math.nan, prod)
                x_work = prod
            x = x_work
            break
        x = x_next
    out = x if x is not None else (eye + r)
    return _unbalance(out)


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
    if isinstance(a, bool) or isinstance(b, bool):
        raise ValueError("brentq bracket endpoints must be finite numbers")
    xa = float(a)
    xb = float(b)
    if not (math.isfinite(xa) and math.isfinite(xb)):
        raise ValueError("brentq bracket endpoints must be finite")
    if isinstance(xtol, bool) or not math.isfinite(xtol) or xtol <= 0.0:
        raise ValueError("brentq xtol must be positive and finite")
    if isinstance(rtol, bool) or not math.isfinite(rtol) or rtol < 0.0:
        raise ValueError("brentq rtol must be non-negative and finite")
    eff_rtol = max(float(rtol), 4.0 * _EPS)
    if isinstance(maxiter, bool) or not isinstance(maxiter, int) or maxiter <= 0:
        raise ValueError("brentq maxiter must be a positive integer")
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
    if not math.isfinite(d):
        d = 0.5 * xb - 0.5 * xa
    e = d
    for _ in range(maxiter):
        if (fb > 0.0 and fc > 0.0) or (fb < 0.0 and fc < 0.0):
            xc = xa
            fc = fa
            d = xb - xa
            if not math.isfinite(d):
                d = 0.5 * xb - 0.5 * xa
            e = d
        if abs(fc) < abs(fb):
            xa, xb, xc = xb, xc, xb
            fa, fb, fc = fb, fc, fb

        tol = 0.5 * xtol + eff_rtol * abs(xb)
        xm = 0.5 * xc - 0.5 * xb
        if abs(xm) <= tol or fb == 0.0:
            return xb

        if abs(e) >= tol and abs(fa) > abs(fb) and math.isfinite(xb - xa):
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
            if math.isfinite(p) and math.isfinite(q) and q != 0.0 and 2.0 * p < min(3.0 * xm * q - abs(tol * q), abs(e * q)):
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
    if isinstance(ftol, bool) or not math.isfinite(ftol) or ftol < 0.0:
        raise ValueError("ftol must be non-negative and finite")
    if isinstance(gtol, bool) or not math.isfinite(gtol) or gtol < 0.0:
        raise ValueError("gtol must be non-negative and finite")
    if isinstance(eps, bool) or not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be positive and finite")
    if isinstance(maxiter, bool) or not isinstance(maxiter, int) or maxiter <= 0:
        raise ValueError("maxiter must be a positive integer")
    if isinstance(x0, np.ndarray):
        if x0.dtype == np.bool_:
            raise ValueError("x0 must not contain boolean values")
        x0_arr = np.asarray(x0, dtype=float)
    else:
        if any(isinstance(v, (bool, np.bool_)) for v in x0):
            raise ValueError("x0 must not contain boolean values")
        x0_arr = np.asarray(x0, dtype=float)
    if x0_arr.ndim != 1:
        raise ValueError("x0 must be a 1D sequence")
    if len(bounds) != x0_arr.size:
        raise ValueError("x0 and bounds must have the same length")
    lo_vals: list[float] = []
    hi_vals: list[float] = []
    for b in bounds:
        if len(b) != 2 or isinstance(b[0], (bool, np.bool_)) or isinstance(b[1], (bool, np.bool_)):
            raise ValueError("bounds must be (low, high) numeric pairs without booleans")
        lo_vals.append(float(b[0]))
        hi_vals.append(float(b[1]))
    lo = np.array(lo_vals, dtype=float)
    hi = np.array(hi_vals, dtype=float)
    if np.any(np.isnan(x0_arr)) or np.any(np.isnan(lo)) or np.any(np.isnan(hi)):
        raise ValueError("x0 and bounds must not contain NaN")
    if np.any(lo > hi):
        raise ValueError("Lower bound exceeds upper bound")
    if np.any((~np.isfinite(lo)) & (lo == hi)):
        raise ValueError("Degenerate infinite bounds are not supported")
    x = np.clip(x0_arr, lo, hi)
    if not np.all(np.isfinite(x)):
        raise ValueError("Initial point after clipping must be finite")
    n = x.size
    if n == 0:
        return x
    with np.errstate(invalid="ignore"):
        half_span_all = 0.5 * hi - 0.5 * lo
    finite_span = np.isfinite(half_span_all)
    finite_half = np.where(finite_span, half_span_all, 0.5)
    lo_tol_raw = np.where(np.isfinite(lo), 1e-12 * np.maximum(1.0, np.abs(lo)), 1e-12)
    hi_tol_raw = np.where(np.isfinite(hi), 1e-12 * np.maximum(1.0, np.abs(hi)), 1e-12)
    lo_tol = np.where(finite_span, np.minimum(lo_tol_raw, 2e-6 * finite_half), lo_tol_raw)
    hi_tol = np.where(finite_span, np.minimum(hi_tol_raw, 2e-6 * finite_half), hi_tol_raw)

    def _grad(pt: np.ndarray, f_pt: float) -> np.ndarray:
        g = np.zeros(n, dtype=float)
        for i in range(n):
            lo_i = float(lo[i])
            hi_i = float(hi[i])
            if hi_i <= lo_i:
                continue
            xi = float(pt[i])
            half_span = 0.5 * hi_i - 0.5 * lo_i
            scale_pt = max(1.0, abs(xi))
            if math.isfinite(half_span):
                if half_span > 0.0:
                    step = min(eps * scale_pt, 2e-3 * half_span)
                    # Floor scales with |pt[i]| rather than max(1, |pt[i]|) so tight boxes near zero keep small steps.
                    step = max(step, min(1e-14 * abs(xi), 0.5 * half_span))
                else:
                    step = hi_i - lo_i
            else:
                step = eps * scale_pt
            # Ensure perturbation resolves in float64 even when 0.25 * span < 0.5 * ulp(pt[i]).
            min_step = math.ulp(xi)
            if step < min_step:
                step = min_step
            x_fwd = xi + step
            if x_fwd == xi:
                x_fwd = math.nextafter(xi, math.inf)
            can_fwd = math.isfinite(x_fwd) and x_fwd <= hi_i and x_fwd > xi
            if not can_fwd and xi < hi_i and xi == lo_i and math.isfinite(hi_i):
                x_fwd = hi_i
                can_fwd = True
            if can_fwd:
                trial = pt.copy()
                trial[i] = x_fwd
                f_fwd = float(f(trial))
                if math.isfinite(f_fwd):
                    g[i] = (f_fwd - f_pt) / (x_fwd - xi)
                    continue
            x_bwd = xi - step
            if x_bwd == xi:
                x_bwd = math.nextafter(xi, -math.inf)
            if not math.isfinite(x_bwd) or x_bwd < lo_i:
                if math.isfinite(lo_i) and lo_i < xi:
                    x_bwd = lo_i
                else:
                    g[i] = math.nan
                    continue
            if x_bwd < xi:
                trial = pt.copy()
                trial[i] = x_bwd
                f_bwd = float(f(trial))
                if math.isfinite(f_bwd):
                    g[i] = (f_pt - f_bwd) / (xi - x_bwd)
                else:
                    g[i] = math.nan
            else:
                g[i] = math.nan
        return g

    def _projected_grad(pt: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        at_lo = np.isfinite(lo) & (pt <= lo + lo_tol) & (g > 0.0)
        at_hi = np.isfinite(hi) & (pt >= hi - hi_tol) & (g < 0.0)
        free = (hi > lo) & ~(at_lo | at_hi)
        pg = np.where(free, g, 0.0)
        return pg, free

    fx = float(f(x))
    if not math.isfinite(fx):
        return x
    g = _grad(x, fx)
    if not np.all(np.isfinite(g)):
        return x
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
        if not np.all(np.isfinite(direction)) or not (float(g @ direction) < 0.0):
            inv_h = eye.copy()
            direction = -pg

        # Backtracking Armijo line search along the projected path; retry steepest descent once.
        improved = False
        for attempt in range(2):
            # Cap initial alpha at the farthest active box face so narrow bounds do not exhaust
            # backtracking steps evaluating identical clipped corner points.
            alpha = 1.0
            max_box_alpha = 0.0
            all_finite_faces = True
            for i in range(n):
                di = float(direction[i])
                if di > 0.0:
                    if math.isfinite(hi[i]):
                        max_box_alpha = max(max_box_alpha, (float(hi[i]) - float(x[i])) / di)
                    else:
                        all_finite_faces = False
                elif di < 0.0:
                    if math.isfinite(lo[i]):
                        max_box_alpha = max(max_box_alpha, (float(lo[i]) - float(x[i])) / di)
                    else:
                        all_finite_faces = False
            if all_finite_faces and max_box_alpha > 0.0:
                alpha = min(1.0, max_box_alpha)
            with np.errstate(over="ignore"):
                cand = np.clip(x + alpha * direction, lo, hi)
            if np.array_equal(cand, x):
                min_move = math.inf
                for i in range(n):
                    di = abs(float(direction[i]))
                    if di > 0.0:
                        min_move = min(min_move, math.ulp(float(x[i])) / di)
                if math.isfinite(min_move) and min_move > alpha:
                    alpha = min(min_move, max_box_alpha) if (all_finite_faces and max_box_alpha > 0.0) else min_move
            for _ in range(45):
                with np.errstate(over="ignore"):
                    x_new = np.clip(x + alpha * direction, lo, hi)
                step_vec = x_new - x
                slope = float(g @ step_vec)
                if slope >= 0.0:
                    break
                f_new = float(f(x_new))
                if math.isfinite(f_new) and f_new <= fx + 1e-4 * slope:
                    g_new = _grad(x_new, f_new)
                    if not np.all(np.isfinite(g_new)):
                        alpha *= 0.5
                        continue
                    y_vec = g_new - g
                    sy = float(step_vec @ y_vec)
                    if sy > 1e-14 * float(np.linalg.norm(step_vec) * np.linalg.norm(y_vec)):
                        rho = 1.0 / sy
                        if math.isfinite(rho):
                            with np.errstate(over="ignore", invalid="ignore"):
                                v_mat = eye - rho * np.outer(step_vec, y_vec)
                                inv_h_cand = v_mat @ inv_h @ v_mat.T + rho * np.outer(step_vec, step_vec)
                            inv_h = inv_h_cand if np.all(np.isfinite(inv_h_cand)) else eye.copy()
                        else:
                            inv_h = eye.copy()
                    else:
                        inv_h = eye.copy()
                    f_drop = abs(fx - f_new)
                    x, fx, g = x_new, f_new, g_new
                    improved = True
                    if f_drop <= ftol * max(1.0, abs(fx)) and float(np.max(np.abs(_projected_grad(x, g)[0]))) <= max(gtol, 1e-15):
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
