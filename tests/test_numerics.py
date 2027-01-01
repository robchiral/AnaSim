"""Parity and zero-scipy-dependency tests for anasim.core.numerics."""

from __future__ import annotations

import ast
import math
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm as scipy_expm
from scipy.optimize import minimize as scipy_minimize
from scipy.optimize import root_scalar as scipy_root_scalar

from anasim.core.numerics import brentq, expm, minimize_bounded
from anasim.patient.patient import Patient
from anasim.patient.pk_models import (
    BupivacainePK,
    MorphinePK,
    PropofolPKEleveld,
    RemifentanilPKEleveld,
)

_AST_CACHE: dict[Path, ast.Module] = {}


def _parsed_tree(path: Path) -> ast.Module:
    tree = _AST_CACHE.get(path)
    if tree is None:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        _AST_CACHE[path] = tree
    return tree


@pytest.mark.invariant
def test_anasim_runtime_has_no_scipy_imports():
    """Runtime anasim package and browser worker must stay free of scipy imports."""
    root = Path(__file__).resolve().parents[1] / "anasim"
    offenders: list[str] = []
    for path in sorted(root.rglob("*.py")):
        tree = _parsed_tree(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "scipy" or alias.name.startswith("scipy."):
                        offenders.append(f"{path}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "scipy" or node.module.startswith("scipy."):
                    offenders.append(f"{path}:{node.lineno}")
    assert offenders == []
    worker_js = (root / "web_assets" / "worker.js").read_text(encoding="utf-8")
    assert '"scipy"' not in worker_js and "'scipy'" not in worker_js


@pytest.mark.invariant
def test_type_checking_annotations_are_py312_safe():
    """Enforce cross-version Python 3.12/3.13 typing and mypy safety across tracked code.

    1. Modules importing under TYPE_CHECKING without future annotations must not use
       unquoted TYPE_CHECKING-only symbols in annotations (Python 3.14 PEP 649 hides
       the NameError that fails on Python 3.12/3.13).
    2. Untyped conditional assignments must not join two distinct overloaded library
       attributes (e.g., `fn = np.mean if ... else np.median`), which newer mypy and
       numpy stub versions degrade to an uncallable unknown type.
    """
    repo = Path(__file__).resolve().parents[1]
    tc_offenders: list[str] = []
    callable_union_offenders: list[str] = []
    for folder in ("anasim", "tests", "validation", "scripts", "manuscript"):
        base = repo / folder
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            rel = path.relative_to(repo)
            if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
                continue
            tree = _parsed_tree(path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.IfExp):
                    b, o = node.value.body, node.value.orelse
                    if (
                        isinstance(b, ast.Attribute)
                        and isinstance(o, ast.Attribute)
                        and b.attr != o.attr
                        and isinstance(b.value, ast.Name)
                        and isinstance(o.value, ast.Name)
                        and b.value.id in ("np", "numpy", "scipy")
                        and o.value.id in ("np", "numpy", "scipy")
                    ):
                        callable_union_offenders.append(f"{rel}:{node.lineno}:{b.attr}/{o.attr}")
            has_future = any(
                isinstance(n, ast.ImportFrom)
                and n.module == "__future__"
                and any(a.name == "annotations" for a in n.names)
                for n in tree.body
            )
            if has_future:
                continue
            tc_names: set[str] = set()
            for n in tree.body:
                if isinstance(n, ast.If) and (
                    (isinstance(n.test, ast.Name) and n.test.id == "TYPE_CHECKING")
                    or (isinstance(n.test, ast.Attribute) and n.test.attr == "TYPE_CHECKING")
                ):
                    for sub in ast.walk(n):
                        if isinstance(sub, ast.ImportFrom):
                            tc_names.update(a.asname or a.name for a in sub.names)
                        elif isinstance(sub, ast.Import):
                            tc_names.update(a.asname or a.name.split(".")[0] for a in sub.names)
            if not tc_names:
                continue
            for node in ast.walk(tree):
                anns: list[ast.expr] = []
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.returns is not None:
                        anns.append(node.returns)
                    for arg in (
                        *node.args.posonlyargs,
                        *node.args.args,
                        *node.args.kwonlyargs,
                        *([node.args.vararg] if node.args.vararg else []),
                        *([node.args.kwarg] if node.args.kwarg else []),
                    ):
                        if arg.annotation is not None:
                            anns.append(arg.annotation)
                elif isinstance(node, ast.AnnAssign) and node.annotation is not None:
                    anns.append(node.annotation)
                for ann in anns:
                    for sub in ast.walk(ann):
                        if isinstance(sub, ast.Name) and sub.id in tc_names:
                            tc_offenders.append(f"{rel}:{sub.lineno}:{sub.id}")
    assert tc_offenders == []
    assert callable_union_offenders == []


@pytest.mark.invariant
def test_expm_matches_scipy_across_scales_and_pk_matrices():
    """Pure-NumPy Pade [13/13] expm matches scipy.linalg.expm across norms, stiffness, and PK systems."""
    assert expm(np.empty((0, 0))).shape == (0, 0)
    assert expm(np.array([[-0.25]])).item() == pytest.approx(math.exp(-0.25), rel=1e-15)
    np.testing.assert_allclose(expm(np.zeros((4, 4))), np.eye(4), atol=1e-15)

    rng = np.random.default_rng(12345)
    for scale in (1e-4, 1e-2, 0.15, 0.7, 1.8, 4.5, 18.0, 120.0):
        for n in (2, 3, 4, 5):
            mat = rng.normal(size=(n, n)) * (scale / n)
            if scale >= 18.0:
                mat -= np.eye(n) * (0.8 * scale)
            got = expm(mat)
            ref = scipy_expm(mat)
            np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-13)

    # Stiff augmented 3x3 arterial transducer systems and poorly scaled oscillators.
    for freq, zeta in ((20.0, 0.2), (50.0, 0.5)):
        omega = 2.0 * math.pi * freq
        art = np.array([[0.0, 1.0, 0.0], [-omega * omega, -2.0 * zeta * omega, omega * omega], [0.0, 0.0, 0.0]])
        for dt in (0.005, 0.05, 1.0):
            np.testing.assert_allclose(expm(art * dt), scipy_expm(art * dt), rtol=1e-11, atol=1e-11)
    poorly_scaled = np.array([[0.0, 1e-4], [-1e8, -20.0]])
    np.testing.assert_allclose(expm(poorly_scaled), scipy_expm(poorly_scaled), rtol=1e-11, atol=1e-11)
    extreme_offdiag = np.array([[0.0, 1e-320], [1e300, 0.0]])
    got_extreme = expm(extreme_offdiag)
    assert np.all(np.isfinite(got_extreme))
    assert got_extreme[0, 0] == pytest.approx(1.0, abs=1e-12)
    assert got_extreme[1, 1] == pytest.approx(1.0, abs=1e-12)
    assert expm(np.diag([709.5, 0.0]))[0, 0] == pytest.approx(math.exp(709.5), rel=1e-12)
    with np.errstate(over="ignore"):
        assert math.isinf(expm(np.array([[1e9, 1.0], [0.0, 0.0]]))[0, 0])

    patient = Patient(age=45.0, weight=75.0, height=175.0, sex="male")
    for model in (
        PropofolPKEleveld(patient),
        RemifentanilPKEleveld(patient),
        MorphinePK(patient),
        BupivacainePK(patient),
    ):
        a_mat, b_mat = model.get_ss_matrices()
        n = a_mat.shape[0]
        aug = np.zeros((n + 1, n + 1), dtype=float)
        aug[:n, :n] = a_mat / 60.0
        aug[:n, n:] = b_mat
        np.testing.assert_allclose(expm(aug * 10.0), scipy_expm(aug * 10.0), rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(expm(a_mat * 30.0), scipy_expm(a_mat * 30.0), rtol=1e-13, atol=1e-14)


@pytest.mark.invariant
def test_expm_scaling_trace_and_overflow_edge_cases():
    """expm guards large trace shifts, balances extreme off-diagonal scales, and avoids int8 overflow at N >= 256."""
    a_big = np.array([[-500.0, 1.0], [0.0, -500.0]])
    out_big = expm(a_big)
    assert np.all(np.isfinite(out_big))
    assert out_big[0, 0] == pytest.approx(0.0, abs=1e-12)

    out_1x1 = expm(np.array([[-800.0]]))
    assert np.all(np.isfinite(out_1x1)) and out_1x1[0, 0] == pytest.approx(0.0, abs=1e-12)

    a_ext = np.array([[-1.0, 1e12, 0.0], [1e-12, -2.0, 1e8], [0.0, 1e-8, -3.0]])
    np.testing.assert_allclose(expm(a_ext), scipy_expm(a_ext), rtol=1e-7, atol=1e-12)

    # Large off-diagonal nilpotent-shifted Jordan block does not underflow/overflow during squaring.
    a_jordan = np.array([[-100.0, 1e6], [0.0, -100.0]])
    np.testing.assert_allclose(expm(a_jordan), scipy_expm(a_jordan), rtol=1e-7, atol=1e-12)

    # Negative-trace balanced matrix must not prematurely underflow to 0.0 before unbalancing.
    a_bal = np.array([[-300.0, 1e12, 0.0], [0.0, -300.0, 1e12], [0.0, 0.0, -300.0]])
    got_b = expm(a_bal)
    ref_b = scipy_expm(a_bal)
    assert got_b[0, 2] > 0.0
    np.testing.assert_allclose(got_b, ref_b, rtol=1e-6, atol=0.0)

    # Overflow squaring keeps non-zero entries at N >= 256 without int8 wrap-around.
    big = np.full((256, 256), 0.01)
    big[0, 0] = 800.0
    exp_big = expm(big)
    assert not np.any(exp_big == 0.0) and np.isinf(exp_big[0, 0])


@pytest.mark.invariant
def test_brentq_matches_scipy_and_guards_invalid_inputs():
    """Brent root finder matches scipy.optimize.brentq and rejects invalid brackets or NaN inputs."""
    cases = [
        (lambda x: x**3 - 2.0 * x - 5.0, 1.0, 3.0),
        (lambda x: math.exp(-x) - x, 0.0, 2.0),
        (lambda x: 1.4 * (x ** -0.45) - x, 0.01, 5.0),
        (math.sin, 2.5, 4.0),
    ]
    for fn, lo, hi in cases:
        got = brentq(fn, lo, hi)
        ref = float(scipy_root_scalar(fn, bracket=[lo, hi], method="brentq").root)
        assert got == pytest.approx(ref, abs=1e-11)

    assert brentq(lambda x: x - 2.0, 2.0, 5.0) == 2.0
    assert brentq(lambda x: x - 5.0, 2.0, 5.0) == 5.0
    assert brentq(lambda x: x - 1.25, 0.0, 2.0, rtol=1e-15) == pytest.approx(1.25, abs=1e-12)
    with pytest.raises(ValueError, match="different signs"):
        brentq(lambda x: x * x + 1.0, 0.0, 2.0)
    with pytest.raises(RuntimeError, match="converge"):
        brentq(lambda x: x - 0.5, 0.0, 10.0, maxiter=1)
    with pytest.raises(ValueError):
        brentq(lambda x: x - 1.0, float("nan"), 2.0)
    with pytest.raises(ValueError):
        brentq(lambda x: x - 1.0, 0.0, float("inf"))
    with pytest.raises(ValueError):
        brentq(lambda x: x - 0.5, False, True)
    with pytest.raises(ValueError, match="endpoint"):
        brentq(lambda x: float("nan") if x > 0.5 else x - 1.0, 0.0, 2.0)
    with pytest.raises(RuntimeError, match="non-finite"):
        brentq(lambda x: float("nan") if 0.2 < x < 1.8 else x - 1.0, 0.0, 2.0)
    with pytest.raises(RuntimeError, match="non-finite"):
        brentq(lambda x: float("inf") if 0.2 < x < 1.8 else x - 1.0, 0.0, 2.0)
    for kw in ({"xtol": 0.0}, {"xtol": -1.0}, {"rtol": -1.0}, {"maxiter": 0}, {"maxiter": True}):
        with pytest.raises(ValueError):
            brentq(lambda x: x - 1.0, 0.0, 2.0, **kw)


@pytest.mark.invariant
def test_minimize_bounded_matches_lbfgsb_and_handles_edge_cases():
    """Projected BFGS matches L-BFGS-B on smooth 2D problems and guards empty, negative, large, narrow, and invalid inputs."""
    def bowl(x: np.ndarray) -> float:
        return 3.0 * (x[0] - 0.82) ** 2 + 1.5 * (x[1] - 1.35) ** 2 + 0.4 * (x[0] - 0.82) * (x[1] - 1.35)

    bounds = ((0.2, 1.5), (0.0, 2.5))
    got = minimize_bounded(bowl, (0.5, 0.5), bounds)
    ref = scipy_minimize(bowl, (0.5, 0.5), bounds=bounds, method="L-BFGS-B").x
    np.testing.assert_allclose(got, ref, atol=1e-7)

    # Optimum clipped onto box boundaries.
    bounds_clipped = ((0.9, 1.5), (0.0, 1.0))
    got_c = minimize_bounded(bowl, (1.2, 0.5), bounds_clipped)
    ref_c = scipy_minimize(bowl, (1.2, 0.5), bounds=bounds_clipped, method="L-BFGS-B").x
    np.testing.assert_allclose(got_c, ref_c, atol=1e-7)

    assert minimize_bounded(lambda x: 4.2, [], []).size == 0

    # Objective crosses zero toward a negative minimum; solver must not stop early at f(x) <= ftol.
    x_neg = minimize_bounded(lambda x: float((x[0] - 3.0) ** 2 - 10.0), [0.0], [(0.0, 10.0)])
    assert x_neg[0] == pytest.approx(3.0, abs=1e-5)

    # Large-coordinate objective uses scaled finite-difference steps.
    x_hi = minimize_bounded(lambda x: float(((x[0] - 1.25e5) / 1e3) ** 2), [1.0e5], [(0.5e5, 2.0e5)])
    assert x_hi[0] == pytest.approx(1.25e5, rel=1e-5)

    # Narrow box constraints (span <= 1e-8) still locate interior optima without boundary trapping.
    for span in (1e-8, 1e-12):
        target = 1.0 + 0.4 * span

        def _narrow_obj(x: np.ndarray, t: float = target, s: float = span) -> float:
            return float(((x[0] - t) / s) ** 2)

        x_narrow = minimize_bounded(
            _narrow_obj,
            [1.0 + 0.1 * span],
            [(1.0, 1.0 + span)],
        )
        assert abs(x_narrow[0] - target) < 0.05 * span

    x_nan = minimize_bounded(
        lambda x: float("nan") if x[0] > 1.5 else float((x[0] - 0.8) ** 2),
        [0.2],
        [(0.0, 2.0)],
    )
    assert math.isfinite(x_nan[0]) and x_nan[0] == pytest.approx(0.8, abs=1e-4)

    for bad_x0, bad_bounds in (
        ([True], [(0.0, 2.0)]),
        ([0.5], [(False, 2.0)]),
        ([float("nan")], [(0.0, 2.0)]),
        ([float("inf")], [(0.0, float("inf"))]),
        ([0.5], [(float("inf"), float("inf"))]),
        ([0.5], [(2.0, 1.0)]),
    ):
        with pytest.raises(ValueError):
            minimize_bounded(lambda x: float(x[0] ** 2), bad_x0, bad_bounds)


@pytest.mark.invariant
def test_expm_overflow_block_preserves_decoupled_finite_block_and_silent_unbalance():
    """Overflowing mixed-sign blocks do not halt squaring of decoupled finite blocks,
    and _unbalance suppresses RuntimeWarning on extreme scale ratios."""
    finite_block = np.array([[-0.5, 0.3], [0.2, -0.7]])
    block_diag = np.zeros((4, 4), dtype=float)
    block_diag[:2, :2] = np.array([[800.0, 800.0], [-800.0, 800.0]])
    block_diag[2:, 2:] = finite_block

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        got = expm(block_diag)
        scale_mat = np.array([[100.0, 1e300], [1e-300, 100.0]])
        got_scaled = expm(scale_mat)

    np.testing.assert_allclose(got[2:, 2:], scipy_expm(finite_block), rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(got[:2, 2:], 0.0)
    np.testing.assert_array_equal(got[2:, :2], 0.0)
    assert math.isinf(got_scaled[0, 1])
    assert got_scaled[0, 0] == pytest.approx(math.exp(100.0) * math.cosh(1.0), rel=1e-10)


@pytest.mark.invariant
def test_minimize_bounded_tight_and_extreme_boxes_converge_cleanly():
    """minimize_bounded handles sub-4e-14 boxes near zero, ULP-scale boxes at 1e10, and [-1e308, 1e308]."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Tight box near zero (span < 4e-14).
        span_zero = 2e-14
        target_zero = 1.1e-14
        x_zero = minimize_bounded(
            lambda x: float(((x[0] - target_zero) / span_zero) ** 2),
            [0.2e-14],
            [(0.0, span_zero)],
        )
        assert math.isfinite(x_zero[0])
        assert abs(x_zero[0] - target_zero) < 0.05 * span_zero

        # Tight box at 1e10 near float64 ULP resolution.
        base = 1e10
        ulp_base = math.ulp(base)
        span_hi = 20.0 * ulp_base
        target_hi = base + 0.6 * span_hi
        x_hi = minimize_bounded(
            lambda x: float(((x[0] - target_hi) / span_hi) ** 2),
            [base + 0.1 * span_hi],
            [(base, base + span_hi)],
        )
        assert math.isfinite(x_hi[0])
        assert abs(x_hi[0] - target_hi) <= 2.0 * ulp_base

        # Full-range finite box whose hi - lo would overflow float64.
        x_wide = minimize_bounded(
            lambda x: float((x[0] - 1.5) ** 2),
            [5.0],
            [(-1e308, 1e308)],
        )
        assert math.isfinite(x_wide[0])
        assert x_wide[0] == pytest.approx(1.5, abs=1e-6)


@pytest.mark.invariant
def test_expm_rejects_invalid_shapes_nonfinite_and_norm_overflow():
    """expm rejects non-square/non-2D arrays, NaN/Inf inputs, and float64 L1-norm overflow."""
    for bad_shape in (np.array([1.0, 2.0]), np.zeros((2, 3)), np.zeros((2, 2, 2))):
        with pytest.raises(ValueError, match="square 2D array"):
            expm(bad_shape)

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="non-finite"):
            expm(np.array([[bad_val]]))
        with pytest.raises(ValueError, match="non-finite"):
            expm(np.array([[0.0, bad_val], [0.0, 0.0]]))

    with np.errstate(over="ignore"), pytest.raises(OverflowError, match="L1 norm overflows"):
        expm(np.full((2, 2), 1e308))

    assert math.isinf(expm(np.array([[710.0]])).item())
    diag_over = expm(np.diag([710.0, -1.0]))
    assert math.isinf(diag_over[0, 0]) and diag_over[1, 1] == pytest.approx(math.exp(-1.0), rel=1e-15)


@pytest.mark.invariant
def test_minimize_bounded_fixed_and_asymmetric_bounds():
    """minimize_bounded handles fixed (lo == hi), wide asymmetric, semi-infinite, and unbounded boxes."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Fixed-bound 1D coordinate stays pinned whether x0 starts inside or outside [lo, hi].
        assert minimize_bounded(lambda x: float((x[0] - 5.0) ** 2), [2.0], [(2.0, 2.0)])[0] == 2.0
        assert minimize_bounded(lambda x: float((x[0] - 5.0) ** 2), [9.0], [(2.0, 2.0)])[0] == 2.0

        # Mixed fixed + free 2D box pins the fixed axis and minimizes the free axis cleanly.
        def quad_2d(x: np.ndarray) -> float:
            return float(2.0 * (x[0] - 0.5) ** 2 + (x[1] - 12.0) ** 2)

        mixed_bounds = ((2.0, 2.0), (-10.0, 25.0))
        got_mixed = minimize_bounded(quad_2d, (0.0, 0.0), mixed_bounds)
        ref_mixed = scipy_minimize(quad_2d, (0.0, 0.0), bounds=mixed_bounds, method="L-BFGS-B").x
        assert got_mixed[0] == 2.0
        np.testing.assert_allclose(got_mixed, ref_mixed, atol=1e-6)

        # Wide asymmetric finite box spanning 8 orders of magnitude across opposing signs.
        asym_bounds = ((-1e-2, 1e6), (-1e6, 1e2))
        got_asym = minimize_bounded(quad_2d, (5.0, -5.0), asym_bounds)
        ref_asym = scipy_minimize(quad_2d, (5.0, -5.0), bounds=asym_bounds, method="L-BFGS-B").x
        np.testing.assert_allclose(got_asym, ref_asym, atol=1e-5)

        # Semi-infinite asymmetric bounds (both interior optimum and finite-face clipping).
        semi_bounds = ((-math.inf, 10.0), (-5.0, math.inf))
        got_semi = minimize_bounded(quad_2d, (-20.0, 40.0), semi_bounds)
        ref_semi = scipy_minimize(quad_2d, (-20.0, 40.0), bounds=semi_bounds, method="L-BFGS-B").x
        np.testing.assert_allclose(got_semi, ref_semi, atol=1e-6)

        def clipped_obj(x: np.ndarray) -> float:
            return float((x[0] - 25.0) ** 2 + (x[1] + 20.0) ** 2)

        got_clip = minimize_bounded(clipped_obj, (0.0, 0.0), semi_bounds)
        np.testing.assert_allclose(got_clip, (10.0, -5.0), atol=1e-12)

        # Fully unbounded 1D optimization.
        got_unb = minimize_bounded(lambda x: float((x[0] - 3.0) ** 2), [0.0], [(-math.inf, math.inf)])
        assert got_unb[0] == pytest.approx(3.0, abs=1e-6)
