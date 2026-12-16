"""
This file contains tests for the ikpls package. Some of the tests are taken directly
from the test-suite for the scikit-learn PLSRegression class. Most of the tests are
written for this work specifically.

The tests are designed to check the consistency of the PLS algorithm implementations
across different shapes of input data. The tests also check for consistency between
the IKPLS implementations in the ikpls package and the scikit-learn NIPALS
implementation.

Author: Ole-Christian Galbo Engstrøm
E-mail: ole.e@di.ku.dk
"""

import os
import sys
import warnings
from collections.abc import Callable
from itertools import product
from typing import List, Literal, Optional, Tuple, Union

import jax
import numpy as np
import numpy.typing as npt
import pytest
from jax import numpy as jnp
from numpy.testing import assert_array_equal
from sklearn.cross_decomposition import PLSRegression as SkPLS
from sklearn.datasets import load_linnerud
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import cross_validate
from sklearn.utils._testing import assert_allclose

from ikpls._impl.jax_alg_1 import PLS as JAX_Alg_1
from ikpls._impl.jax_alg_2 import PLS as JAX_Alg_2
from ikpls.fast_cross_validation.jax import PLS as JaxFastCVPLS
from ikpls.fast_cross_validation.numpy import PLS as FastCVPLS
from ikpls.numpy import PLS as NpPLS
from ikpls.sklearn import PLS as SklearnPLS

from . import load_data

# Allow JAX to use 64-bit floating point precision.
jax.config.update("jax_enable_x64", True)

# Disable the JAX JIT compiler for all tests by default. This avoids issues with the
# GitHub-hosted Ubuntu runners that would otherwise run out of memory. Set the
# environment variable IKPLS_TEST_JIT=1 to run the suite WITH JIT enabled (e.g.
# locally, where more memory is available) to exercise the compiled JAX code paths.
jax.config.update("jax_disable_jit", os.environ.get("IKPLS_TEST_JIT", "0") != "1")


def test_y_weights_equal_y_loadings():
    """The native Y-weights ``C`` are exposed as the Y-loadings ``Q``.

    This matches scikit-learn's ``PLSRegression`` convention, where
    ``y_weights_ == y_loadings_``. ``C`` is a zero-cost alias of ``Q`` (no extra
    computation, so it never affects ``fit`` performance). This fast, network-free
    test covers the contract, not-fitted behaviour, dtype and the prefix property
    for the NumPy and both JAX implementations.
    """
    rng = np.random.default_rng(42)
    X = rng.standard_normal((30, 6))
    Y = rng.standard_normal((30, 3))
    A = 4

    # Before fit, C mirrors Q (both None); after fit, C IS Q (same object, alias).
    for cls in (NpPLS, JAX_Alg_1, JAX_Alg_2):
        m = cls()
        assert m.C is None
        m.fit(X, Y, A=A)
        assert m.C is m.Q
        assert np.asarray(m.C).shape == (Y.shape[1], A)

    # dtype follows the model dtype (numpy and jax, float64 and float32).
    for dtype in (np.float64, np.float32):
        assert NpPLS(dtype=dtype).fit(X, Y, A=A).C.dtype == dtype
        assert JAX_Alg_1(dtype=dtype).fit(X, Y, A=A).C.dtype == dtype
        assert JAX_Alg_2(dtype=dtype).fit(X, Y, A=A).C.dtype == dtype

    # Prefix property: because PLS components are computed sequentially, the first
    # k columns of an A-component fit equal a k-component fit (unlike R_Y, whose
    # pseudo-inverse couples columns across the requested number of components).
    m_full = NpPLS().fit(X, Y, A=A)
    for k in range(1, A + 1):
        m_k = NpPLS().fit(X, Y, A=k)
        assert_allclose(np.abs(m_full.C[:, :k]), np.abs(m_k.C), atol=1e-8, rtol=1e-6)

    # Refit invalidation: C tracks Q across a refit with a different component
    # count (it is an alias, not a fit-time snapshot).
    for cls in (NpPLS, JAX_Alg_1, JAX_Alg_2):
        m = cls().fit(X, Y, A=A)
        m.fit(X, Y, A=2)
        assert m.C is m.Q
        assert np.asarray(m.C).shape == (Y.shape[1], 2)


@pytest.mark.parametrize("copy", [True, False])
def test_numpy_fit_centers_and_scales_in_place_only_without_copy(copy):
    """With ``copy=False``, ``ikpls.numpy.PLS.fit`` centers and scales ``X`` and
    ``Y`` of its dtype in place, as documented; with ``copy=True``, it leaves them
    unchanged."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((20, 5)) + 3.0
    Y = rng.standard_normal((20, 2)) - 1.0
    X_fit, Y_fit = X.copy(), Y.copy()
    pls = NpPLS(copy=copy).fit(X_fit, Y_fit, A=2)
    if copy:
        assert_array_equal(X_fit, X)
        assert_array_equal(Y_fit, Y)
    else:
        assert_array_equal(X_fit, (X - pls.X_mean) / pls.X_std)
        assert_array_equal(Y_fit, (Y - pls.Y_mean) / pls.Y_std)


def test_sklearn_wrapper_forwards_params_to_inner():
    """The ikpls.sklearn.PLS wrapper forwards its constructor parameters to the
    inner ikpls.numpy.PLS and produces identical results.

    This catches a mismatch between the parameters supplied to the wrapper and
    those passed to the ikpls.numpy.PLS that it fits (e.g. a wrong ``algorithm`` or
    a center/scale flag not forwarded): for each algorithm and center/scale
    combination the wrapper's ``B_`` must equal the native model's ``B`` bit for
    bit, only Algorithm #2 may leave ``x_scores_`` None, and the wrapper's
    predictions must equal the native model's for the same number of components.
    """
    rng = np.random.default_rng(7)
    X = rng.standard_normal((40, 7))
    Y = rng.standard_normal((40, 3))
    A = 4
    combos = [
        (True, True, True, True),
        (False, False, False, False),
        (True, False, True, False),
        (False, True, False, True),
    ]
    for algorithm in (1, 2):
        for center_X, center_Y, scale_X, scale_Y in combos:
            kwargs = dict(
                algorithm=algorithm,
                center_X=center_X,
                center_Y=center_Y,
                scale_X=scale_X,
                scale_Y=scale_Y,
                ddof=1,
            )
            wrapper = SklearnPLS(n_components=A, **kwargs).fit(X, Y)
            native = NpPLS(**kwargs).fit(X, Y, A=A)

            assert_array_equal(wrapper.B_, native.B, strict=True)
            assert (wrapper.x_scores_ is None) is (algorithm == 2)

            assert_allclose(
                np.asarray(wrapper.predict(X)),
                np.asarray(native.predict(X, n_components=A)),
                atol=1e-12,
                rtol=1e-9,
            )

    # dtype must forward too: a float32 wrapper must build a float32 inner model
    # and expose float32 fitted attributes and transforms.
    wrapper32 = SklearnPLS(n_components=A, dtype=np.float32).fit(X, Y)
    assert wrapper32.B_.dtype == np.float32
    assert wrapper32.coef_.dtype == np.float32
    assert wrapper32.x_weights_.dtype == np.float32
    assert wrapper32.y_rotations_.dtype == np.float32
    assert wrapper32.transform(X).dtype == np.float32


def test_scale_and_stability():
    """Internal scaling on raw data is equivalent to no scaling on pre-standardized
    data, and all fitted quantities stay finite on degenerate inputs.

    Adapted from scikit-learn's ``test_scale_and_stability``. The datasets include a
    constant feature (``std == 0``), a huge-magnitude case, and a small
    rank-deficient case, which the well-conditioned spectra/Linnerud fixtures do not
    stress. Exercised for the NumPy and JAX native classes and the sklearn wrapper.
    """
    rng = np.random.default_rng(0)
    Xw = rng.standard_normal((60, 8))
    Yw = rng.standard_normal((60, 3))
    Xc = Xw.copy()
    Xc[:, 0] = 3.14  # a constant feature -> std == 0 (guarded to 1 internally)
    Xr = rng.standard_normal((8, 4))
    Yr = rng.standard_normal((8, 2))
    datasets = [
        ("well_conditioned", Xw, Yw, 5),
        ("huge_magnitude", Xw * 1000.0, Yw * 1000.0, 5),
        ("constant_feature", Xc, Yw, 5),
        ("rank_deficient", Xr, Yr, 3),
    ]
    for name, X, Y, A in datasets:
        jnp_X, jnp_Y = jnp.asarray(X), jnp.asarray(Y)
        # Every implementation must produce finite results on these inputs.
        for model, xx, yy in (
            (NpPLS(algorithm=1, ddof=1), X, Y),
            (NpPLS(algorithm=2, ddof=1), X, Y),
            (JAX_Alg_1(ddof=1), jnp_X, jnp_Y),
            (JAX_Alg_2(ddof=1), jnp_X, jnp_Y),
        ):
            model.fit(xx, yy, A=A)
            assert np.all(np.isfinite(np.asarray(model.W))), name
            assert np.all(np.isfinite(np.asarray(model.predict(xx, n_components=A)))), (
                name
            )
        wrapper = SklearnPLS(n_components=A, algorithm=1, ddof=1).fit(X, Y)
        assert np.all(np.isfinite(np.asarray(wrapper.predict(X)))), name

        # Equivalence: scaling internally on raw data equals no scaling on data
        # standardized with the same (ddof=1, eps-guarded) statistics. Both fit the
        # core algorithm on identical arrays, so the X-scores must agree (compared
        # over the numerically stable components, up to per-component sign).
        m_scaled = NpPLS(algorithm=1, ddof=1).fit(X, Y, A=A)
        Xs = (X - np.asarray(m_scaled.X_mean)) / np.asarray(m_scaled.X_std)
        Ys = (Y - np.asarray(m_scaled.Y_mean)) / np.asarray(m_scaled.Y_std)
        m_unscaled = NpPLS(
            algorithm=1,
            center_X=False,
            center_Y=False,
            scale_X=False,
            scale_Y=False,
            ddof=1,
        ).fit(Xs, Ys, A=A)
        n = m_scaled.max_stable_components
        Ts = np.asarray(m_scaled.transform(X, n_components=A))[:, :n]
        Tu = np.asarray(m_unscaled.transform(Xs, n_components=A))[:, :n]
        assert_allclose(np.abs(Ts), np.abs(Tu), atol=1e-4, rtol=1e-4, err_msg=name)


def test_constant_y_zero_x_rotations():
    """When Y is entirely constant there is no X-Y covariance, so the X-rotations
    collapse to zero (mirrors scikit-learn's ``test_pls_constant_y``).

    Verified for the NumPy and JAX native classes and the (NumPy-backed) sklearn
    wrapper: every backend degrades gracefully to finite zeros rather than NaN for
    this fully-degenerate input (max_stable_components == 0).
    """
    rng = np.random.default_rng(0)
    X = rng.standard_normal((30, 5))
    Y = np.ones((30, 2))  # entirely constant -> centered Y is zero
    jnp_X, jnp_Y = jnp.asarray(X), jnp.asarray(Y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # expected weight-underflow warning
        for model, xx, yy in (
            (NpPLS(ddof=1), X, Y),
            (JAX_Alg_1(ddof=1), jnp_X, jnp_Y),
            (JAX_Alg_2(ddof=1), jnp_X, jnp_Y),
        ):
            model.fit(xx, yy, A=3)
            R = np.asarray(model.R)
            assert np.all(np.isfinite(R))
            assert_allclose(R, 0.0, atol=1e-8)
        wrapper = SklearnPLS(n_components=3, ddof=1).fit(X, Y)
    assert_allclose(np.asarray(wrapper.x_rotations_), 0.0, atol=1e-8)


def test_jax_reverse_gradients_finite_on_degenerate_scaling_and_overextraction():
    """Reverse-mode (``jax.grad``) gradients through the JAX fit stay finite for a
    constant (zero-variance) feature with scaling on -- the standardization is
    guarded before its square root -- and for over-extracted components on
    rank-deficient data (whose residuals are tiny-but-nonzero, not exactly zero).

    (Reverse-mode gradients through a fully-degenerate, entirely-constant-Y fit are
    NOT finite -- the eigendecomposition VJP at repeated eigenvalues is undefined --
    so that pathological case is deliberately not asserted here.)
    """
    rng = np.random.default_rng(0)
    X = rng.standard_normal((30, 5))
    Y = jnp.asarray(rng.standard_normal((30, 3)))
    X_const_feature = X.copy()
    X_const_feature[:, 0] = 7.0  # zero-variance feature (scaling would sqrt(0))
    X_rank_deficient = X.copy()
    X_rank_deficient[:, 4] = X[:, 0]  # exact duplicate -> A=5 over-extracts

    for cls in (JAX_Alg_1, JAX_Alg_2):
        for Xnp in (X_const_feature, X_rank_deficient):

            def loss(X_in, _cls=cls):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = _cls(ddof=1)
                    model.fit(X_in, Y, A=5)
                return jnp.sum(model.B[-1] ** 2)

            grad = jax.grad(loss)(jnp.asarray(Xnp))
            assert bool(jnp.all(jnp.isfinite(grad)))
            # A finite-but-severed (all-zero) gradient would also pass isfinite;
            # assert the gradient actually flows through the fit.
            assert bool(jnp.any(grad != 0.0))


@pytest.mark.parametrize(
    "center, scale, ddof", [(False, False, 0), (True, False, 1), (True, True, 0)]
)
def test_jax_alg1_weight_gradients_finite_at_zero_weights(center, scale, ddof):
    """Gradients with respect to the sample weights are finite where a weight is
    exactly zero, and equal Algorithm #2's (the algorithms are mathematically
    equivalent), through both the fit and the JAX fast CV. Algorithm #1 used to scale
    the rows of X by sqrt(weights), whose infinite derivative at zero made them NaN."""
    rng = np.random.default_rng(3)
    N, K, M, A = 30, 8, 2, 4
    X = rng.standard_normal((N, K))
    Y = X @ rng.standard_normal((K, M)) + 0.1 * rng.standard_normal((N, M))
    w = rng.uniform(0.5, 2.0, size=N)
    zero = np.array([3, 7, 11])
    w[zero] = 0.0
    w = jnp.asarray(w)
    X_test = rng.standard_normal((5, K))
    val_idx = jnp.asarray(np.arange(N).reshape(5, 6))
    kwargs = dict(
        center_X=center, center_Y=center, scale_X=scale, scale_Y=scale, ddof=ddof
    )

    def fit_loss(cls):
        pls = cls(**kwargs)

        def loss(w):
            B, *_, X_mean, Y_mean, X_std, Y_std = pls.stateless_fit(X, Y, A, w)
            Y_pred = pls.stateless_predict(
                X_test, B, None, X_mean, X_std, Y_mean, Y_std
            )
            return jnp.sum(Y_pred**2)

        return loss

    def cv_loss(algorithm):
        pls = JaxFastCVPLS(algorithm=algorithm, **kwargs)

        def loss(w):
            mse = pls.stateless_cross_validate(
                X, Y, A, val_idx, _jax_mse_per_component, w
            )
            return jnp.sum(mse)

        return loss

    for loss_1, loss_2 in [
        (fit_loss(JAX_Alg_1), fit_loss(JAX_Alg_2)),
        (cv_loss(1), cv_loss(2)),
    ]:
        grad_1 = jax.grad(loss_1)(w)
        grad_2 = jax.grad(loss_2)(w)
        assert bool(jnp.all(jnp.isfinite(grad_1)))
        assert bool(jnp.all(grad_1[zero] != 0.0))
        assert_allclose(grad_1, grad_2, rtol=1e-9, atol=1e-12)

    # A sample's weighted scores sqrt(w_i) X_i R are not differentiable at w_i = 0;
    # that term's derivative is taken as zero, so gradients through T stay finite.
    pls = JAX_Alg_1(**kwargs)
    grad_T = jax.grad(lambda w: jnp.sum(pls.stateless_fit(X, Y, A, w)[5]))(w)
    assert bool(jnp.all(jnp.isfinite(grad_T)))


def test_jax_small_magnitude_unscaled_data_matches_numpy():
    """The JAX underflow guards must not fire on legitimately small-magnitude data.

    With scaling off, ``t^T t`` on small-magnitude X is tiny but nonzero and must
    be divided through exactly as NumPy does (NumPy has no ``t^T t`` guard at
    all). A guard keyed on a tolerance (``tTt <= eps``) instead of exact zero
    corrupted ``B`` by ~17 orders of magnitude on this input while
    ``max_stable_components`` still reported every component as stable.
    """
    rng = np.random.default_rng(0)
    X = 1e-9 * rng.standard_normal((10, 5))
    Y = rng.standard_normal((10, 3))
    A = 3
    kwargs = dict(center_X=False, center_Y=False, scale_X=False, scale_Y=False)
    for jax_cls in (JAX_Alg_1, JAX_Alg_2):
        np_pls = NpPLS(algorithm=1 if jax_cls is JAX_Alg_1 else 2, **kwargs)
        np_pls.fit(X, Y, A)
        jax_pls = jax_cls(**kwargs)
        jax_pls.fit(X, Y, A)
        assert jax_pls.max_stable_components == A
        # B entries are huge (~1e8: Y ~ 1 regressed on X ~ 1e-9); compare on a
        # normalized scale so the tolerance is magnitude-independent.
        scale = np.max(np.abs(np_pls.B))
        assert_allclose(
            np.asarray(jax_pls.B) / scale, np_pls.B / scale, atol=1e-10, rtol=0
        )


@pytest.mark.parametrize(
    "kind, A, expected",
    [
        # Wide p > n: centering removes one degree of freedom, so the numerical rank
        # is n - 1 = 14 while A = min(n, p) = 15 -- one component over the rank.
        ("wide", 15, 14),
        # A duplicated column drops the numerical rank to 5 while A = 6.
        ("collinear", 6, 5),
    ],
)
def test_max_stable_components_detects_rank_deficiency(kind, A, expected):
    """``max_stable_components`` must reflect the numerical rank of the (centered) X.

    When ``A`` exceeds that rank the extra components are null-space directions whose
    score norm ``t^T t`` collapses relative to the earlier components even though the
    X-weight norm does not underflow. NumPy stops before writing them (emitting a
    "X score norm is close to zero" warning); JAX -- which cannot ``break`` inside
    ``lax.scan`` -- flags them with the same relative test post-hoc. Both backends and
    both algorithms must report the same reduced count. The previous weight-norm-only
    check silently missed this and reported ``A``.
    """
    rng = np.random.default_rng(0)
    if kind == "wide":
        X = rng.standard_normal((15, 60))
    else:
        X = rng.standard_normal((30, 6))
        X[:, 5] = X[:, 0]  # exact duplicate -> rank deficient
    Y = rng.standard_normal((X.shape[0], 1))
    jnp_X, jnp_Y = jnp.asarray(X), jnp.asarray(Y)

    # NumPy stops at the collapse and warns; it reports the numerical rank.
    for algorithm in (1, 2):
        with pytest.warns(UserWarning, match="X score norm is close to zero"):
            m = NpPLS(algorithm=algorithm, ddof=1).fit(X, Y, A=A)
        assert int(m.max_stable_components) == expected

    # JAX cannot break inside lax.scan, so it is warning-free by construction; it must
    # still report the same reduced count.
    for jax_cls in (JAX_Alg_1, JAX_Alg_2):
        jm = jax_cls(ddof=1).fit(jnp_X, jnp_Y, A=A)
        assert int(jm.max_stable_components) == expected


def test_predictions_identical_past_max_stable_components():
    """Past ``max_stable_components`` the regression coefficients are carried forward,
    so predictions with more components are identical to predictions with exactly
    ``max_stable_components`` -- for both backends and algorithms. This is the
    guarantee the underflow/collapse warning states.
    """
    rng = np.random.default_rng(0)
    X = rng.standard_normal((15, 60))  # centered rank 14; A = 15 over-extracts
    Y = rng.standard_normal((15, 1))
    A = 15

    def _assert_carry_forward(model, xx):
        ms = int(model.max_stable_components)
        assert ms < A
        p_full = np.asarray(model.predict(xx, n_components=A))
        p_ms = np.asarray(model.predict(xx, n_components=ms))
        assert_allclose(p_full, p_ms, atol=1e-8, rtol=1e-8)

    # NumPy warns at the collapse; coefficients past max_stable are carried forward.
    for algorithm in (1, 2):
        with pytest.warns(UserWarning, match="X score norm is close to zero"):
            m = NpPLS(algorithm=algorithm, ddof=1).fit(X, Y, A=A)
        _assert_carry_forward(m, X)

    # JAX is warning-free by construction but carries coefficients forward identically.
    jnp_X, jnp_Y = jnp.asarray(X), jnp.asarray(Y)
    for jax_cls in (JAX_Alg_1, JAX_Alg_2):
        jm = jax_cls(ddof=1).fit(jnp_X, jnp_Y, A=A)
        _assert_carry_forward(jm, jnp_X)


def test_numpy_jax_agree_on_non_monotonic_score_norms():
    """NumPy and JAX must report the same ``max_stable_components`` (and matching
    predictions) even when the per-component score norms ``tTt`` are NON-monotonic --
    e.g. unscaled data where a high-covariance / low-X-variance component is extracted
    before a high-X-variance one, so a later component has a far larger score norm than
    an earlier one.

    Both backends use a RUNNING (cumulative) max for the relative score-collapse
    threshold. A global max (JAX's earlier behaviour) would flag the legitimate leading
    component -- because a much larger score appears later -- and diverge from NumPy on
    ``max_stable_components`` and on the carried-forward coefficients. Regression guard
    for that cross-backend divergence.
    """
    kwargs = dict(center_X=False, center_Y=False, scale_X=False, scale_Y=False)
    X = np.array([[1.0, 0.0], [0.0, 1e9]])  # tTt = [~1, ~1e18]: strongly non-monotonic
    Y = np.array([[1.0], [1e-20]])
    results = []
    for model, xx, yy in (
        (NpPLS(algorithm=1, **kwargs), X, Y),
        (NpPLS(algorithm=2, **kwargs), X, Y),
        (JAX_Alg_1(**kwargs), jnp.asarray(X), jnp.asarray(Y)),
        (JAX_Alg_2(**kwargs), jnp.asarray(X), jnp.asarray(Y)),
    ):
        # Neither component collapses (the running max keeps the legitimate leading
        # component), so max_stable stays 2 for every backend; the count assertion
        # below is the guard against a regression to the global-max behaviour.
        model.fit(xx, yy, A=2)
        results.append(
            (int(model.max_stable_components), np.asarray(model.predict(xx, n_components=2)))
        )
    counts = [r[0] for r in results]
    assert counts == [2, 2, 2, 2], f"backends disagree on max_stable_components: {counts}"
    for _, pred in results[1:]:
        assert_allclose(pred, results[0][1], atol=1e-4, rtol=1e-4)


def test_fast_cv_reused_instance_resets_stale_weights():
    """An unweighted cross_validate after a weighted one on the SAME instance must
    equal a fresh instance's result: Algorithm #1 stores sqrt-weights to weight
    its gathered training rows, and a stale value from the previous weighted call
    must not silently leak into the unweighted run."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 8))
    Y = rng.standard_normal((40, 2))
    sample_weight = rng.uniform(0.5, 2.0, size=40)
    folds = np.arange(40) % 4

    def mse(Y_true, Y_pred, sample_weight=None):
        return float(np.mean((Y_true - Y_pred) ** 2))

    reused = FastCVPLS(algorithm=1)
    reused.cross_validate(
        X, Y, 3, folds, mse, sample_weight=sample_weight, n_jobs=1, verbose=0
    )
    reused_res = reused.cross_validate(X, Y, 3, folds, mse, n_jobs=1, verbose=0)
    fresh_res = FastCVPLS(algorithm=1).cross_validate(
        X, Y, 3, folds, mse, n_jobs=1, verbose=0
    )
    for key in fresh_res:
        assert_allclose(reused_res[key], fresh_res[key], atol=0, rtol=0)


def test_fast_cv_verbose_zero_prints_nothing(capsys):
    """The NumPy fast CV prints its summary line only if `verbose` is non-zero."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 8))
    Y = rng.standard_normal((40, 2))
    folds = np.arange(40) % 4

    def mse(Y_true, Y_pred):
        return float(np.mean((Y_true - Y_pred) ** 2))

    pls = FastCVPLS(algorithm=1)
    pls.cross_validate(X, Y, 3, folds, mse, n_jobs=1, verbose=0)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""
    pls.cross_validate(X, Y, 3, folds, mse, n_jobs=1, verbose=1)
    assert "Cross-validating" in capsys.readouterr().out


def _jax_mse_per_component(Y_true, Y_pred, weights=None):
    """JAX-traceable per-component (A, M) MSE, optionally sample-weighted."""
    sq = (Y_true - Y_pred) ** 2
    if weights is None:
        return jnp.mean(sq, axis=-2)
    return jnp.sum(weights[:, None] * sq, axis=-2) / jnp.sum(weights)


def _np_mse_per_component(Y_true, Y_pred, weights=None):
    sq = (Y_true - Y_pred) ** 2
    if weights is None:
        return np.mean(sq, axis=-2)
    return np.sum(weights[:, None] * sq, axis=-2) / np.sum(weights)


def _labels_from_val_idx(val_idx, N):
    labels = np.empty(N, dtype=int)
    for f in range(val_idx.shape[0]):
        labels[val_idx[f]] = f
    return labels


@pytest.mark.parametrize("algorithm", [1, 2])
@pytest.mark.parametrize("center, scale", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("weighted", [False, True])
def test_jax_fast_cv_stateless_matches_cross_validate(algorithm, center, scale, weighted):
    """`stateless_cross_validate` (equal-size folds as a 2-D index array, stacked
    result) must agree with `cross_validate` (fold labels, dict result) fold-for-fold
    up to round-off -- they share the per-fold function -- and both must agree with the
    NumPy fast CV. A size-1 `jax.vmap` (which traces regardless of the module's
    jit-disabled default) is covered too, and, unweighted, a `jax.jit` call (which
    compiles only with IKPLS_TEST_JIT=1). The stateless call must leave the instance
    untouched."""
    rng = np.random.default_rng(1)
    N, K, M, A, n_folds = 60, 12, 2, 6, 6
    X = rng.standard_normal((N, K))
    Y = rng.standard_normal((N, M))
    folds = rng.permutation(N) % n_folds
    val_idx = np.stack([np.flatnonzero(folds == f) for f in range(n_folds)])
    sample_weight = rng.uniform(0.5, 2.0, size=N) if weighted else None
    kwargs = dict(center_X=center, center_Y=center, scale_X=scale, scale_Y=scale)

    jax_fcv = JaxFastCVPLS(algorithm=algorithm, **kwargs)
    ref = jax_fcv.cross_validate(
        X, Y, A, folds, _jax_mse_per_component, sample_weight=sample_weight,
        show_progress=False,
    )
    ref = np.stack([np.asarray(ref[f]) for f in range(n_folds)])  # (n_folds, A, M)
    cvm_from_cross_validate = jax_fcv._cvm
    stateless = np.asarray(
        jax_fcv.stateless_cross_validate(
            X, Y, A, val_idx, _jax_mse_per_component, sample_weight=sample_weight
        )
    )
    assert stateless.shape == (n_folds, A, M)
    assert_allclose(stateless, ref, rtol=1e-10, atol=1e-12)
    # Nothing is stored on the instance by the stateless call (cross_validate did set
    # the attributes; the stateless call must not have replaced them with its own).
    assert jax_fcv._cvm is cvm_from_cross_validate and jax_fcv.A == A
    fresh = JaxFastCVPLS(algorithm=algorithm, **kwargs)
    fresh.stateless_cross_validate(
        X, Y, A, val_idx, _jax_mse_per_component, sample_weight=sample_weight
    )
    assert fresh._cvm is None and fresh.A is None and fresh.N is None

    np_res = FastCVPLS(algorithm=algorithm, **kwargs).cross_validate(
        X, Y, A, folds, _np_mse_per_component, sample_weight=sample_weight,
        n_jobs=1, verbose=0,
    )
    assert_allclose(
        stateless, np.stack([np_res[f] for f in range(n_folds)]), rtol=1e-8, atol=1e-10
    )

    # Traced X/Y (and, unweighted, traced indices) via a size-1 vmap; a shared concrete
    # weight vector closed over under a plain vmap is supported.
    if weighted:
        vmapped = jax.vmap(
            lambda x, y: jax_fcv.stateless_cross_validate(
                x, y, A, val_idx, _jax_mse_per_component, sample_weight=sample_weight
            )
        )(X[None], Y[None])
    else:
        vmapped = jax.vmap(
            lambda x, y, vi: jax_fcv.stateless_cross_validate(
                x, y, A, vi, _jax_mse_per_component
            )
        )(X[None], Y[None], val_idx[None])
    assert_allclose(np.asarray(vmapped)[0], ref, rtol=1e-10, atol=1e-12)
    if not weighted:
        jitted = jax.jit(
            lambda x, y, vi: jax_fcv.stateless_cross_validate(
                x, y, A, vi, _jax_mse_per_component
            )
        )
        assert_allclose(np.asarray(jitted(X, Y, val_idx)), ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("algorithm", [1, 2])
@pytest.mark.parametrize("center, scale", [(True, False), (True, True)])
def test_jax_fast_cv_stateless_vmap_over_datasets(algorithm, center, scale):
    """jax.vmap of `stateless_cross_validate` over a stack of independent datasets
    (each with its own random equal-size folds, int32 indices, a dict-valued metric)
    must reproduce a Python loop of `cross_validate` over the datasets, and the NumPy
    fast CV serves as an independent oracle for the first dataset."""
    rng = np.random.default_rng(2)
    B, N, K, M, A, n_folds = 5, 40, 9, 2, 4, 5
    Xs = rng.standard_normal((B, N, K))
    Ys = rng.standard_normal((B, N, M))
    val_idx = np.stack(
        [rng.permutation(N).reshape(n_folds, -1) for _ in range(B)]
    ).astype(np.int32)
    kwargs = dict(center_X=center, center_Y=center, scale_X=scale, scale_Y=scale)
    jax_fcv = JaxFastCVPLS(algorithm=algorithm, **kwargs)

    def dict_metric(Y_true, Y_pred):
        return {"mse": _jax_mse_per_component(Y_true, Y_pred), "n": Y_true.shape[0]}

    batched = jax.jit(
        jax.vmap(
            lambda x, y, vi: jax_fcv.stateless_cross_validate(x, y, A, vi, dict_metric)
        )
    )
    out = batched(Xs, Ys, val_idx)
    assert set(out) == {"mse", "n"}
    mse = np.asarray(out["mse"])
    assert mse.shape == (B, n_folds, A, M)
    assert np.asarray(out["n"]).shape == (B, n_folds)
    assert (np.asarray(out["n"]) == N // n_folds).all()
    for b in range(B):
        labels = _labels_from_val_idx(val_idx[b], N)
        ref = jax_fcv.cross_validate(
            Xs[b], Ys[b], A, labels, _jax_mse_per_component, show_progress=False
        )
        ref = np.stack([np.asarray(ref[f]) for f in range(n_folds)])
        assert_allclose(mse[b], ref, rtol=1e-10, atol=1e-12)
    np_res = FastCVPLS(algorithm=algorithm, **kwargs).cross_validate(
        Xs[0], Ys[0], A, _labels_from_val_idx(val_idx[0], N), _np_mse_per_component,
        n_jobs=1, verbose=0,
    )
    assert_allclose(
        mse[0], np.stack([np_res[f] for f in range(n_folds)]), rtol=1e-8, atol=1e-10
    )


@pytest.mark.parametrize("algorithm", [1, 2])
def test_jax_fast_cv_stateless_1d_y_and_loo_match_numpy(algorithm):
    """1-D `Y` and leave-one-out (N_val = 1) equal-size folds match the NumPy fast CV."""
    rng = np.random.default_rng(5)
    N, K, A = 14, 6, 3
    X = rng.standard_normal((N, K))
    y = rng.standard_normal(N)
    val_idx = np.arange(N)[:, None]  # LOO: N folds of one sample
    jax_fcv = JaxFastCVPLS(algorithm=algorithm)
    out = np.asarray(jax_fcv.stateless_cross_validate(X, y, A, val_idx, _jax_mse_per_component))
    assert out.shape == (N, A, 1)
    np_res = FastCVPLS(algorithm=algorithm).cross_validate(
        X, y, A, np.arange(N), _np_mse_per_component, n_jobs=1, verbose=0
    )
    assert_allclose(out, np.stack([np_res[f] for f in range(N)]), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("center, scale", [(True, True), (False, False)])
def test_jax_fast_cv_cross_validate_alg1_imbalanced_folds_matches_numpy(weighted, center, scale):
    """Algorithm #1 gathers each fold's training rows and weights by the fold's
    training indices; size-imbalanced folds exercise one vmap group per size and must
    match the NumPy fast CV."""
    rng = np.random.default_rng(3)
    N, K, M, A = 60, 12, 2, 5
    X = rng.standard_normal((N, K))
    Y = rng.standard_normal((N, M))
    folds = np.array([0] * 7 + [1] * 13 + [2] * 40)
    sample_weight = None
    if weighted:
        sample_weight = rng.uniform(0.5, 2.0, size=N)
        sample_weight[[3, 20, 41]] = 0.0
    kwargs = dict(center_X=center, center_Y=center, scale_X=scale, scale_Y=scale)
    jax_res = JaxFastCVPLS(algorithm=1, **kwargs).cross_validate(
        X, Y, A, folds, _jax_mse_per_component, sample_weight=sample_weight,
        show_progress=False,
    )
    np_res = FastCVPLS(algorithm=1, **kwargs).cross_validate(
        X, Y, A, folds, _np_mse_per_component, sample_weight=sample_weight,
        n_jobs=1, verbose=0,
    )
    assert set(jax_res) == set(np_res) == {0, 1, 2}
    for f in np_res:
        assert_allclose(np.asarray(jax_res[f]), np_res[f], rtol=1e-8, atol=1e-10)


@pytest.mark.filterwarnings("ignore:X score norm is close to zero")
@pytest.mark.parametrize("algorithm", [1, 2])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("center, scale", [(False, False), (True, False), (True, True)])
def test_jax_fast_cv_carries_last_stable_component_forward(
    algorithm, weighted, center, scale
):
    """With more components than a fold's training X has numerical rank, the
    predictions for the excess components equal those with the fold's last stable
    component and match the NumPy fast CV, in `cross_validate` (folds of different
    sizes, hence different ranks) and `stateless_cross_validate`. They used to be built
    from round-off noise, giving MSEs of up to about 1e35."""
    rng = np.random.default_rng(8)
    N, K, M, A = 14, 20, 2, 14
    X = rng.standard_normal((N, K))
    Y = rng.standard_normal((N, M))
    sample_weight = rng.uniform(0.5, 2.0, size=N) if weighted else None
    kwargs = dict(center_X=center, center_Y=center, scale_X=scale, scale_Y=scale)

    def check(jax_mse, np_mse):
        jax_mse = np.asarray(jax_mse)
        assert_allclose(jax_mse, np_mse, rtol=1e-8, atol=1e-10)
        assert np.all(jax_mse < 1e3)
        assert_allclose(jax_mse[-1], jax_mse[-2], rtol=0, atol=0)  # carried forward

    # Training sets of 12, 11, 10 and 9 samples.
    folds = np.repeat(np.arange(4), [2, 3, 4, 5])
    jax_res = JaxFastCVPLS(algorithm=algorithm, **kwargs).cross_validate(
        X, Y, A, folds, _jax_mse_per_component, sample_weight=sample_weight,
        show_progress=False,
    )
    np_res = FastCVPLS(algorithm=algorithm, **kwargs).cross_validate(
        X, Y, A, folds, _np_mse_per_component, sample_weight=sample_weight,
        n_jobs=1, verbose=0,
    )
    for f in np_res:
        check(jax_res[f], np_res[f])

    val_idx = rng.permutation(N).reshape(7, 2)
    stateless = JaxFastCVPLS(algorithm=algorithm, **kwargs).stateless_cross_validate(
        X, Y, A, val_idx, _jax_mse_per_component, sample_weight
    )
    np_res = FastCVPLS(algorithm=algorithm, **kwargs).cross_validate(
        X, Y, A, _labels_from_val_idx(val_idx, N), _np_mse_per_component,
        sample_weight=sample_weight, n_jobs=1, verbose=0,
    )
    for f in range(val_idx.shape[0]):
        check(stateless[f], np_res[f])


def test_jax_fast_cv_reused_instance_has_no_stale_state():
    """A weighted `cross_validate` (Algorithm #1 gathers its training rows' weights)
    followed by an unweighted `stateless_cross_validate` and `cross_validate` on
    the SAME instance must equal a fresh instance's results."""
    rng = np.random.default_rng(6)
    N, K, M, A, n_folds = 40, 8, 2, 3, 4
    X = rng.standard_normal((N, K))
    Y = rng.standard_normal((N, M))
    folds = np.arange(N) % n_folds
    val_idx = np.stack([np.flatnonzero(folds == f) for f in range(n_folds)])
    w = rng.uniform(0.5, 2.0, size=N)
    reused = JaxFastCVPLS(algorithm=1)
    reused.cross_validate(X, Y, A, folds, _jax_mse_per_component, sample_weight=w, show_progress=False)
    reused_stateless = np.asarray(
        reused.stateless_cross_validate(X, Y, A, val_idx, _jax_mse_per_component)
    )
    reused_cv = reused.cross_validate(X, Y, A, folds, _jax_mse_per_component, show_progress=False)
    fresh = JaxFastCVPLS(algorithm=1)
    fresh_cv = fresh.cross_validate(X, Y, A, folds, _jax_mse_per_component, show_progress=False)
    for f in range(n_folds):
        assert_allclose(reused_stateless[f], np.asarray(fresh_cv[f]), rtol=1e-10, atol=1e-12)
        assert_allclose(np.asarray(reused_cv[f]), np.asarray(fresh_cv[f]), rtol=0, atol=0)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("center, scale", [(True, False), (True, True)])
def test_fast_cv_alg1_does_not_form_xtx(weighted, center, scale):
    """Fast cross-validation with Algorithm #1 downdates only X^T W Y and the statistics,
    so neither backend forms the dataset-wide (K, K) X^T W X; results still match the
    ordinary (non-fast) NumPy cross-validation."""
    rng = np.random.default_rng(7)
    N, K, M, A, n_folds = 30, 50, 2, 4, 5
    X = rng.standard_normal((N, K))
    Y = rng.standard_normal((N, M))
    folds = np.arange(N) % n_folds
    sample_weight = rng.uniform(0.5, 2.0, size=N) if weighted else None
    kwargs = dict(center_X=center, center_Y=center, scale_X=scale, scale_Y=scale)
    ref = NpPLS(algorithm=1, **kwargs).cross_validate(
        X, Y, A, folds, _np_mse_per_component, sample_weight=sample_weight, n_jobs=1, verbose=0
    )
    np_fcv = FastCVPLS(algorithm=1, **kwargs)
    np_res = np_fcv.cross_validate(
        X, Y, A, folds, _np_mse_per_component, sample_weight=sample_weight, n_jobs=1, verbose=0
    )
    jax_fcv = JaxFastCVPLS(algorithm=1, **kwargs)
    jax_res = jax_fcv.cross_validate(
        X, Y, A, folds, _jax_mse_per_component, sample_weight=sample_weight,
        show_progress=False,
    )
    assert np_fcv.cvm.XTX is None
    assert jax_fcv._cvm.XTX is None
    for f in range(n_folds):
        assert_allclose(np_res[f], ref[f], rtol=1e-8, atol=1e-10)
        assert_allclose(np.asarray(jax_res[f]), ref[f], rtol=1e-8, atol=1e-10)
    # Algorithm #2 still forms (and needs) X^T W X.
    np_fcv2 = FastCVPLS(algorithm=2, **kwargs)
    np_fcv2.cross_validate(
        X, Y, A, folds, _np_mse_per_component, sample_weight=sample_weight, n_jobs=1, verbose=0
    )
    assert np_fcv2.cvm.XTX is not None and np_fcv2.cvm.XTX.shape == (K, K)


def test_jax_fast_cv_stateless_picklable_and_follows_current_settings():
    """The internally compiled `stateless_cross_validate` is keyed by the instance's
    settings, not the instance: instances (fitted or not) pickle and deep-copy, and a
    copy or an instance whose settings change after a call uses the new settings. JIT
    is forced on, since this test module disables it by default."""
    import copy
    import pickle

    rng = np.random.default_rng(9)
    N, K, M, A = 40, 6, 1, 3
    X = rng.standard_normal((N, K))
    Y = rng.standard_normal((N, M))
    val_idx = rng.permutation(N).reshape(4, -1)
    with jax.disable_jit(False):

        def run(pls):
            return np.asarray(
                pls.stateless_cross_validate(X, Y, A, val_idx, _jax_mse_per_component)
            )

        unscaled = run(JaxFastCVPLS(algorithm=2, scale_X=False, scale_Y=False))
        pls = JaxFastCVPLS(algorithm=2)  # scales by default
        scaled = run(pls)
        assert not np.allclose(scaled, unscaled)
        unpickled = pickle.loads(pickle.dumps(pls))  # nosec B301
        assert_allclose(run(unpickled), scaled, rtol=0, atol=0)
        pls.cross_validate(X, Y, A, np.arange(N) % 4, _jax_mse_per_component,
                           show_progress=False)
        pickle.dumps(pls)  # also with a fitted CVMatrix
        for clone in (copy.copy(pls), copy.deepcopy(pls)):
            clone.scale_X = clone.scale_Y = False
            assert_allclose(run(clone), unscaled, rtol=1e-12, atol=1e-14)
        pls.scale_X = pls.scale_Y = False  # changed after a call
        assert_allclose(run(pls), unscaled, rtol=1e-12, atol=1e-14)


def test_jax_fast_cv_stateless_checks_closed_over_indices_under_jit():
    """Indices closed over inside the caller's jax.jit are concrete and must still be
    validated host-side (jnp.asarray would stage them into a tracer), and valid ones
    must give the eager result. JIT is forced on."""
    rng = np.random.default_rng(10)
    N, K, M, A = 40, 6, 1, 3
    X = rng.standard_normal((1, N, K))
    Y = rng.standard_normal((1, N, M))
    val_idx = rng.permutation(N).reshape(4, -1)
    jax_fcv = JaxFastCVPLS(algorithm=2)
    out_of_range = val_idx.copy()
    out_of_range[0, 0] = N
    duplicate = val_idx.copy()
    duplicate[0, 1] = duplicate[0, 0]
    with jax.disable_jit(False):
        for bad, fragment in ((out_of_range, "outside"), (duplicate, "distinct")):
            with pytest.raises(ValueError, match=fragment):
                jax.jit(
                    jax.vmap(
                        lambda x, y, bad=bad: jax_fcv.stateless_cross_validate(
                            x, y, A, bad, _jax_mse_per_component
                        )
                    )
                )(X, Y)
        jitted = jax.jit(
            jax.vmap(
                lambda x, y: jax_fcv.stateless_cross_validate(
                    x, y, A, val_idx, _jax_mse_per_component
                )
            )
        )(X, Y)
        eager = jax_fcv.stateless_cross_validate(
            X[0], Y[0], A, val_idx, _jax_mse_per_component
        )
    assert_allclose(np.asarray(jitted)[0], np.asarray(eager), rtol=1e-10, atol=1e-12)


def test_jax_fast_cv_stateless_unhashable_metric():
    """An unhashable metric callable is compiled like any other (the cache compares
    metric functions by identity, not by hash) and gives the same result."""
    import dataclasses

    @dataclasses.dataclass
    class Metric:  # dataclasses with eq=True are unhashable
        def __call__(self, Y_true, Y_pred):
            return _jax_mse_per_component(Y_true, Y_pred)

    rng = np.random.default_rng(11)
    N, K, M, A = 40, 6, 2, 3
    X = rng.standard_normal((N, K))
    Y = rng.standard_normal((N, M))
    val_idx = rng.permutation(N).reshape(4, -1)
    jax_fcv = JaxFastCVPLS(algorithm=1)
    with jax.disable_jit(False):
        out = jax_fcv.stateless_cross_validate(X, Y, A, val_idx, Metric())
        ref = jax_fcv.stateless_cross_validate(X, Y, A, val_idx, _jax_mse_per_component)
    assert_allclose(np.asarray(out), np.asarray(ref), rtol=1e-12, atol=1e-14)


class _ShrunkJaxFastCVPLS(JaxFastCVPLS):
    """A subclass with an extra constructor argument that changes predictions."""

    def __init__(self, shrink=0.0, **kwargs):
        super().__init__(**kwargs)
        self.shrink = shrink

    def _predict_on_val(self, *args):
        return (1 - self.shrink) * super()._predict_on_val(*args)


class _ListArgJaxFastCVPLS(JaxFastCVPLS):
    """A subclass with an unhashable constructor argument."""

    def __init__(self, tags=(), **kwargs):
        super().__init__(**kwargs)
        self.tags = list(tags)


def _small_jax_problem(seed=13, N=40, K=6, M=1, n_folds=4):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, K))
    Y = rng.standard_normal((N, M))
    val_idx = rng.permutation(N).reshape(n_folds, -1)
    labels = np.empty(N, dtype=int)
    for f in range(n_folds):
        labels[val_idx[f]] = f
    return X, Y, val_idx, labels, rng.uniform(0.5, 2.0, size=N)


def test_jax_fast_cv_stateless_subclass_and_changed_settings():
    """The internally compiled path rebuilds the instance from all its constructor
    arguments, so a subclass's own arguments take effect, and every path (compiled,
    un-jitted weighted, and `cross_validate`) honours an `algorithm` changed after
    construction. JIT is forced on."""
    X, Y, val_idx, labels, w = _small_jax_problem()
    A = 3
    with jax.disable_jit(False):
        shrunk = _ShrunkJaxFastCVPLS(0.5, algorithm=2)
        compiled = np.asarray(
            shrunk.stateless_cross_validate(X, Y, A, val_idx, _jax_mse_per_component)
        )
        via_cv = shrunk.cross_validate(
            X, Y, A, labels, _jax_mse_per_component, show_progress=False
        )
        plain = JaxFastCVPLS(algorithm=2).stateless_cross_validate(
            X, Y, A, val_idx, _jax_mse_per_component
        )
        assert not np.allclose(compiled, np.asarray(plain))
        for f in range(4):
            assert_allclose(compiled[f], np.asarray(via_cv[f]), rtol=1e-10, atol=1e-12)

        changed = JaxFastCVPLS(algorithm=1)
        changed.algorithm = 2
        fresh = JaxFastCVPLS(algorithm=2)
        for sw in (None, w):
            a = changed.stateless_cross_validate(
                X, Y, A, val_idx, _jax_mse_per_component, sample_weight=sw
            )
            b = fresh.stateless_cross_validate(
                X, Y, A, val_idx, _jax_mse_per_component, sample_weight=sw
            )
            assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-10, atol=1e-12)
        a = changed.cross_validate(
            X, Y, A, labels, _jax_mse_per_component, show_progress=False
        )
        b = fresh.cross_validate(X, Y, A, labels, _jax_mse_per_component, show_progress=False)
        for f in range(4):
            assert_allclose(np.asarray(a[f]), np.asarray(b[f]), rtol=1e-10, atol=1e-12)


def _counting_metric(n_traces, scale=1.0):
    """A new metric function, `scale` times the MSE, that appends to `n_traces`
    whenever it runs, which under JIT is only while it is traced."""

    def metric(Y_true, Y_pred, weights=None):
        n_traces.append(1)
        return scale * _jax_mse_per_component(Y_true, Y_pred, weights)

    return metric


def _mean_prediction(Y_true, Y_pred, weights=None):
    """A metric that exposes the predictions themselves: their mean per component."""
    return jnp.mean(Y_pred, axis=-2)


class _DoubledJaxFastCVPLS(JaxFastCVPLS):
    """A subclass with the same constructor arguments but other predictions."""

    def _predict_on_val(self, *args):
        return 2 * super()._predict_on_val(*args)


def _fast_cv_call(api, pls, X, Y, val_idx, labels, metric, sample_weight=None):
    if api == "stateless":
        return np.asarray(
            pls.stateless_cross_validate(X, Y, 3, val_idx, metric, sample_weight)
        )
    res = pls.cross_validate(
        X, Y, 3, labels, metric, sample_weight=sample_weight, show_progress=False
    )
    return np.stack([np.asarray(res[f]) for f in sorted(res)])


@pytest.mark.parametrize("api", ["stateless", "cross_validate"])
def test_jax_fast_cv_compile_cache_keeps_the_latest_metric_per_settings(api, monkeypatch):
    """The internal compile caches keep one program per settings, for the most recently
    used metric function: a new function per call compiles anew and is freed when the
    next call replaces it, switching functions recompiles (with the new function's
    results), and the same object or the same bound method reuses the program. An
    equal but distinct object compiles anew, so a mutated callable never leaks its
    old program into a new object, and no user ``__eq__`` is called. The most recently
    used settings are kept (least recently used evicted; 4 here instead of 64, so that
    the evicting `ddof` stays below the training-set size). JIT is forced on."""
    import dataclasses
    import gc
    import weakref

    from ikpls._impl import compile_cache

    monkeypatch.setattr(compile_cache, "_MAX_CACHED_SETTINGS", 4)

    X, Y, val_idx, labels, _ = _small_jax_problem()
    pls = JaxFastCVPLS(algorithm=2)
    n_traces = []

    def call(metric, instance=pls):
        return _fast_cv_call(api, instance, X, Y, val_idx, labels, metric)

    with jax.disable_jit(False):
        refs = []
        for _ in range(4):  # a new function per call
            metric = _counting_metric(n_traces)
            refs.append(weakref.ref(metric))
            call(metric)
            del metric
        gc.collect()
        assert len(n_traces) == 4
        assert [r() is not None for r in refs] == [False, False, False, True]
        mse = call(_jax_mse_per_component)  # replaces the last per-call function
        gc.collect()
        assert refs[-1]() is None

        once, twice = _counting_metric(n_traces), _counting_metric(n_traces, 2.0)
        expected = ((once, 5, 1.0), (once, 5, 1.0), (twice, 6, 2.0), (once, 7, 1.0))
        for metric, traces_after, scale in expected:
            assert_allclose(call(metric), scale * mse, rtol=1e-12, atol=1e-14)
            assert len(n_traces) == traces_after

        @dataclasses.dataclass
        class Power:  # unhashable; equal to another instance with the same power
            power: float

            def __call__(self, Y_true, Y_pred, weights=None):
                n_traces.append(1)
                return jnp.mean(jnp.abs(Y_true - Y_pred) ** self.power, axis=-2)

            def method(self, Y_true, Y_pred, weights=None):
                return self(Y_true, Y_pred, weights)

        class RaisingEq:  # an __eq__ that fails against another metric function
            def __eq__(self, other):
                # In older Pythons, e.g. 3.10, 3.11 and 3.12.3, inspect.signature
                # (called by typeguard) compares any callable with `type` and `object`.
                if other is type or other is object:
                    return NotImplemented
                return self.missing == other.missing

            __hash__ = object.__hash__

            def __call__(self, Y_true, Y_pred, weights=None):
                return _jax_mse_per_component(Y_true, Y_pred, weights)

        squared = Power(2.0)
        assert_allclose(call(squared), mse, rtol=1e-12, atol=1e-14)  # trace 8
        squared.power = 1.0  # mutating the same object: fixed at its first trace
        assert_allclose(call(squared), mse, rtol=1e-12, atol=1e-14)
        absolute = call(Power(1.0))  # equal to the mutated one, but compiled anew
        assert len(n_traces) == 9
        assert not np.allclose(absolute, mse)
        assert_allclose(call(RaisingEq()), mse, rtol=1e-12, atol=1e-14)
        for _ in range(2):
            call(squared.method)  # a new bound method object on every access
        assert len(n_traces) == 10

        # The least recently used settings are evicted beyond the 4 kept.
        n_kept = compile_cache._MAX_CACHED_SETTINGS
        metric = _counting_metric(n_traces)
        for ddof in range(n_kept):
            call(metric, JaxFastCVPLS(algorithm=2, ddof=ddof))
        traced = len(n_traces)
        call(metric, JaxFastCVPLS(algorithm=2, ddof=0))  # a hit refreshes its recency
        call(metric, JaxFastCVPLS(algorithm=2, ddof=n_kept))  # evicts ddof=1
        assert len(n_traces) == traced + 1
        call(metric, JaxFastCVPLS(algorithm=2, ddof=0))
        assert len(n_traces) == traced + 1
        call(metric, JaxFastCVPLS(algorithm=2, ddof=1))
        assert len(n_traces) == traced + 2


@pytest.mark.parametrize("api", ["stateless", "cross_validate"])
def test_jax_fast_cv_compile_cache_keeps_weighted_and_unweighted_apart(api):
    """Weighted and unweighted calls have their own cached programs, so alternating
    between an unweighted and a weighted metric function (which take different
    arguments) compiles each only once. JIT is forced on."""
    X, Y, val_idx, labels, w = _small_jax_problem()
    pls = JaxFastCVPLS(algorithm=2)
    n_traces = []
    mse, wmse = _counting_metric(n_traces), _counting_metric(n_traces)
    with jax.disable_jit(False):
        for _ in range(3):
            _fast_cv_call(api, pls, X, Y, val_idx, labels, mse)
            _fast_cv_call(api, pls, X, Y, val_idx, labels, wmse, sample_weight=w)
    assert len(n_traces) == 2


@pytest.mark.parametrize("api", ["stateless", "cross_validate"])
def test_jax_fast_cv_compile_cache_keys_class_and_all_settings(api):
    """Cached programs are keyed by the class and by all constructor arguments, also
    those a subclass forwards to the base class through ``**kwargs``: a subclass with
    the same arguments but other predictions, and a ``**kwargs`` subclass with
    non-default base arguments, get their own correct programs. JIT is forced on."""
    X, Y, val_idx, labels, _ = _small_jax_problem()
    base_kwargs = dict(algorithm=2, scale_X=False, scale_Y=False)

    def call(instance):
        return _fast_cv_call(api, instance, X, Y, val_idx, labels, _mean_prediction)

    with jax.disable_jit(False):
        base = call(JaxFastCVPLS(**base_kwargs))
        assert_allclose(call(_DoubledJaxFastCVPLS(**base_kwargs)), 2 * base, rtol=1e-12)
        assert_allclose(
            call(_ShrunkJaxFastCVPLS(0.5, **base_kwargs)), 0.5 * base, rtol=1e-12
        )
        scaled = call(JaxFastCVPLS(algorithm=2))
        assert not np.allclose(scaled, base)
        assert_allclose(call(_ShrunkJaxFastCVPLS(0.5, algorithm=2)), 0.5 * scaled)


def test_jax_fast_cv_compiled_metric_may_hold_tracers_of_the_callers_jit():
    """A metric object holding traced values of the caller's ``jax.jit`` (e.g. a pytree
    dataclass built inside it) is never compared with the cached one, so later traces
    (new shapes, another jit) work. JIT is forced on."""
    import dataclasses

    @dataclasses.dataclass
    class Scaled:
        c: jax.Array

        def __call__(self, Y_true, Y_pred):
            return self.c * _jax_mse_per_component(Y_true, Y_pred)

    jax.tree_util.register_dataclass(Scaled, data_fields=["c"], meta_fields=[])
    X, Y, val_idx, _, _ = _small_jax_problem()
    pls = JaxFastCVPLS(algorithm=2)
    with jax.disable_jit(False):
        mse = np.asarray(
            pls.stateless_cross_validate(X, Y, 3, val_idx, _jax_mse_per_component)
        )

        def run(x, y, c):
            return pls.stateless_cross_validate(x, y, 3, val_idx, Scaled(c))

        assert_allclose(np.asarray(jax.jit(run)(X, Y, 2.0)), 2 * mse, rtol=1e-12)
        assert jax.jit(run)(X[:, :5], Y, 2.0).shape == mse.shape  # a new trace
        assert_allclose(np.asarray(jax.jit(run)(X, Y, 3.0)), 3 * mse, rtol=1e-12)


def test_jax_fast_cv_stateless_unhashable_settings_run_unjitted():
    """An instance with an unhashable constructor argument (which cannot key the
    compile cache) runs un-jitted, so its metric runs on every call, and gives the
    same results."""
    X, Y, val_idx, _, _ = _small_jax_problem()
    pls = JaxFastCVPLS(algorithm=2)
    n_traces = []
    metric = _counting_metric(n_traces)
    with jax.disable_jit(False):
        ref = np.asarray(
            pls.stateless_cross_validate(X, Y, 3, val_idx, _jax_mse_per_component)
        )
        unhashable = _ListArgJaxFastCVPLS(tags=["a", "b"], algorithm=2)
        for calls in (1, 2):
            out = unhashable.stateless_cross_validate(X, Y, 3, val_idx, metric)
            assert_allclose(np.asarray(out), ref, rtol=1e-12, atol=1e-14)
            assert len(n_traces) == calls


@pytest.mark.parametrize("algorithm", [1, 2])
def test_jax_fast_cv_cross_validate_reuses_compiled_program(algorithm):
    """`cross_validate` passes the fitted matrices to a cached compiled program, so a
    repeated call with the same shapes, settings, `metric_function` and `A` reuses it
    without tracing again, also with new data and from a new instance, and gives the
    results of the uncached path that an instance with unhashable settings takes.
    Folds of two sizes and `batch_size` give several compiled shapes. JIT is forced
    on."""
    n_traces = []
    metric = _counting_metric(n_traces)
    rng = np.random.default_rng(14)
    N, K, M, A = 41, 6, 2, 4
    folds = np.arange(N) % 4  # validation sets of 11, 10, 10 and 10 samples
    with jax.disable_jit(False):
        for weighted in (False, True):
            for repeat in range(2):  # new data with the same shapes
                X = rng.standard_normal((N, K))
                Y = rng.standard_normal((N, M))
                w = rng.uniform(0.5, 2.0, size=N) if weighted else None
                kwargs = dict(sample_weight=w, batch_size=2, show_progress=False)
                traced = len(n_traces)
                res = JaxFastCVPLS(algorithm=algorithm).cross_validate(
                    X, Y, A, folds, metric, **kwargs
                )
                if repeat:
                    assert len(n_traces) == traced
                ref = _ListArgJaxFastCVPLS(
                    tags=["a"], algorithm=algorithm
                ).cross_validate(X, Y, A, folds, _jax_mse_per_component, **kwargs)
                for f in range(4):
                    assert_allclose(
                        np.asarray(res[f]), np.asarray(ref[f]), rtol=1e-10, atol=1e-12
                    )


@pytest.mark.parametrize("algorithm", [1, 2])
def test_jax_predict_uses_the_latest_fit(algorithm):
    """`ikpls.jax.PLS.predict` predicts with the instance's latest fit, also after the
    instance is fitted again with new data of the same shapes, for one and for all
    numbers of components. JIT is forced on."""
    from ikpls.jax import PLS as JaxPLS

    rng = np.random.default_rng(15)
    X1, X2, Xq = (rng.standard_normal((n, 8)) for n in (50, 50, 3))
    Y1, Y2 = rng.standard_normal((50, 2)), rng.standard_normal((50, 2))
    with jax.disable_jit(False):
        pls = JaxPLS(algorithm=algorithm)
        for n_components in (3, None):
            for X, Y in ((X1, Y1), (X2, Y2), (X1, Y1)):
                pls.fit(X, Y, 5)
                fresh = JaxPLS(algorithm=algorithm)
                fresh.fit(X, Y, 5)
                assert_allclose(
                    np.asarray(pls.predict(Xq, n_components)),
                    np.asarray(fresh.predict(Xq, n_components)),
                    rtol=1e-12,
                    atol=1e-14,
                )


class _DoubledJaxPLS(JAX_Alg_2):
    """A JAX PLS subclass with the same constructor arguments but other predictions."""

    def stateless_predict(self, *args, **kwargs):
        return 2 * super().stateless_predict(*args, **kwargs)


class _ShrunkJaxPLS(JAX_Alg_2):
    """A JAX PLS subclass forwarding the base constructor arguments via ``**kwargs``."""

    def __init__(self, shrink, **kwargs):
        super().__init__(**kwargs)
        self.shrink = shrink

    def stateless_predict(self, *args, **kwargs):
        return (1 - self.shrink) * super().stateless_predict(*args, **kwargs)


def _jax_cv_call(pls, X, Y, labels, metric, preprocessing=None, sample_weight=None):
    res = pls.cross_validate(
        X,
        Y,
        3,
        labels,
        metric,
        ["m"],
        preprocessing_function=preprocessing,
        sample_weight=sample_weight,
        show_progress=False,
    )
    return np.asarray(res["m"])


@pytest.mark.parametrize("algorithm", [1, 2])
def test_jax_cross_validate_reuses_compiled_program(algorithm):
    """`ikpls.jax.PLS.cross_validate` passes the data to a cached compiled program, so
    a repeated call with the same shapes, settings, functions and `A` reuses it
    without tracing again, also with new data and from a new instance, and gives the
    results of the uncached path, which an instance with unhashable settings takes
    and which traces on every call. Folds of two sizes and `batch_size` give several
    compiled shapes. JIT is forced on."""
    cls = {1: JAX_Alg_1, 2: JAX_Alg_2}[algorithm]

    class ListArg(cls):  # an unhashable constructor argument
        def __init__(self, tags=(), **kwargs):
            super().__init__(**kwargs)
            self.tags = list(tags)

    n_traces = []
    metric = _counting_metric(n_traces)
    uncached_traces = []
    uncached_metric = _counting_metric(uncached_traces)
    rng = np.random.default_rng(14)
    N, K, M, A = 41, 6, 2, 4
    folds = np.arange(N) % 4  # validation sets of 11, 10, 10 and 10 samples
    with jax.disable_jit(False):
        for weighted in (False, True):
            for repeat in range(2):  # new data with the same shapes
                X = rng.standard_normal((N, K))
                Y = rng.standard_normal((N, M))
                w = rng.uniform(0.5, 2.0, size=N) if weighted else None
                kwargs = dict(sample_weight=w, batch_size=2, show_progress=False)
                traced = len(n_traces)
                res = cls().cross_validate(X, Y, A, folds, metric, ["m"], **kwargs)
                if repeat:
                    assert len(n_traces) == traced
                uncached = len(uncached_traces)
                ref = ListArg(tags=["a"]).cross_validate(
                    X, Y, A, folds, uncached_metric, ["m"], **kwargs
                )
                assert len(uncached_traces) > uncached
                assert_allclose(
                    np.asarray(res["m"]), np.asarray(ref["m"]), rtol=1e-10, atol=1e-12
                )


def test_jax_cross_validate_compile_cache_keeps_the_latest_functions():
    """Per settings, `ikpls.jax.PLS.cross_validate` keeps the program for the most
    recently used metric and preprocessing functions, matched by identity: the same
    functions reuse it, a new or switched function recompiles with its own results,
    and a replaced function is freed. Unhashable functions work too. Weighted and
    unweighted calls have their own programs, so alternating between them compiles
    each once. JIT is forced on."""
    import dataclasses
    import gc
    import weakref

    X, Y, _, labels, w = _small_jax_problem()
    pls = JAX_Alg_2()
    n_traces = []

    def doubled_y(X_train, Y_train, X_val, Y_val, *weights):
        n_traces.append(1)
        return X_train, 2 * Y_train, X_val, 2 * Y_val

    with jax.disable_jit(False):
        refs = []
        for _ in range(3):  # a new function per call
            metric = _counting_metric(n_traces)
            refs.append(weakref.ref(metric))
            _jax_cv_call(pls, X, Y, labels, metric)
            del metric
        gc.collect()
        assert len(n_traces) == 3
        assert [r() is not None for r in refs] == [False, False, True]
        mse = _jax_cv_call(pls, X, Y, labels, _jax_mse_per_component)
        gc.collect()
        assert refs[-1]() is None

        @dataclasses.dataclass
        class Scaled:  # unhashable
            factor: float

            def __call__(self, Y_true, Y_pred):
                return self.factor * _jax_mse_per_component(Y_true, Y_pred)

            def preprocess(self, X_train, Y_train, X_val, Y_val):
                return X_train, self.factor * Y_train, X_val, self.factor * Y_val

        three = Scaled(3.0)
        out = _jax_cv_call(pls, X, Y, labels, three, three.preprocess)
        assert_allclose(out, 27 * mse, rtol=1e-12, atol=1e-14)

        metric = _counting_metric(n_traces)
        expected = (  # (preprocessing, traces after the call, MSE factor)
            (None, 4, 1.0),
            (None, 4, 1.0),
            (doubled_y, 6, 4.0),  # traces the metric and the preprocessing
            (doubled_y, 6, 4.0),
            (None, 7, 1.0),
        )
        for preprocessing, traces_after, factor in expected:
            out = _jax_cv_call(pls, X, Y, labels, metric, preprocessing)
            assert_allclose(out, factor * mse, rtol=1e-12, atol=1e-14)
            assert len(n_traces) == traces_after

        wmse = _counting_metric(n_traces)
        for _ in range(3):
            _jax_cv_call(pls, X, Y, labels, metric)
            _jax_cv_call(pls, X, Y, labels, wmse, sample_weight=w)
        assert len(n_traces) == 8


def test_jax_cross_validate_compile_cache_keys_class_and_all_settings():
    """`ikpls.jax.PLS.cross_validate`'s cached programs are keyed by the class and by
    all constructor arguments, also those a subclass forwards to the base class
    through ``**kwargs``: a subclass with the same arguments but other predictions,
    and a ``**kwargs`` subclass with non-default base arguments, get their own
    correct programs. JIT is forced on."""
    X, Y, _, labels, _ = _small_jax_problem()
    base_kwargs = dict(scale_X=False, scale_Y=False)

    def call(instance):
        return _jax_cv_call(instance, X, Y, labels, _mean_prediction)

    with jax.disable_jit(False):
        base = call(JAX_Alg_2(**base_kwargs))
        assert_allclose(call(_DoubledJaxPLS(**base_kwargs)), 2 * base, rtol=1e-12)
        assert_allclose(call(_ShrunkJaxPLS(0.5, **base_kwargs)), 0.5 * base, rtol=1e-12)
        scaled = call(JAX_Alg_2())
        assert not np.allclose(scaled, base)
        assert_allclose(call(_ShrunkJaxPLS(0.5)), 0.5 * scaled, rtol=1e-12)


def test_jax_compile_caches_key_settings_by_value_and_type():
    """Equal settings of different types, which can compute differently (e.g. through
    JAX's weak typing), key different compiled programs."""
    for base in (JAX_Alg_2, JaxFastCVPLS):

        class Factor(base):
            def __init__(self, factor=1, **kwargs):
                super().__init__(**kwargs)
                self.factor = factor

        assert Factor(1)._settings() == Factor(1)._settings()
        assert Factor(1)._settings() != Factor(1.0)._settings()
        assert Factor(1)._settings() != Factor(np.int64(1))._settings()
        assert Factor((1, 2))._settings() == Factor((1, 2))._settings()
        assert Factor((1, 2))._settings() != Factor((1.0, 2))._settings()


def _live_pls_counts(cls):
    """(instances of `cls`, other ``ikpls.jax`` PLS instances, e.g. the fast
    cross-validation's internal fitters) alive after a garbage collection."""
    import gc

    from ikpls._impl.jax_base import PLSBase

    gc.collect()
    objs = gc.get_objects()
    others = sum(isinstance(o, PLSBase) and not isinstance(o, cls) for o in objs)
    return sum(isinstance(o, cls) for o in objs), others


@pytest.mark.parametrize("api", ["jax", "fast"])
def test_jax_compile_cache_misses_reuse_the_cached_instance(api, monkeypatch):
    """A call that misses the compile cache, e.g. with a metric function created per
    call, builds its program from the instance already kept for the same settings, so
    JAX's caches, which keep every instance (or, for the fast cross-validation, its
    internal fitter) a jitted method was traced for, hold one per settings rather than
    one per call. That holds also after the settings were evicted, here by cycling
    through 3 settings with 2 kept. JIT is forced on."""
    from ikpls._impl import compile_cache

    base = JAX_Alg_2 if api == "jax" else JaxFastCVPLS

    class Counted(base):
        pass

    def call(pls, metric):
        if api == "jax":
            return _jax_cv_call(pls, X, Y, labels, metric)
        return pls.cross_validate(X, Y, 3, labels, metric, show_progress=False)

    X, Y, _, labels, _ = _small_jax_problem()
    _, others_before = _live_pls_counts(Counted)
    with jax.disable_jit(False):
        pls = Counted()
        for _ in range(4):
            call(pls, lambda Y_true, Y_pred: _jax_mse_per_component(Y_true, Y_pred))
        counted, others = _live_pls_counts(Counted)
        assert counted == 2  # pls + the cached one
        assert others - others_before <= 1  # at most one new (shared) fitter
        monkeypatch.setattr(compile_cache, "_MAX_CACHED_SETTINGS", 2)
        instances = [Counted(ddof=ddof) for ddof in range(3)]
        for _ in range(3):
            for instance in instances:
                call(instance, _jax_mse_per_component)
        counted, others = _live_pls_counts(Counted)
        assert counted <= 2 + 2 * len(instances)  # + one cached instance per settings
        assert others - others_before <= 1


class _TenfoldJaxPLS(JAX_Alg_2):
    """A JAX PLS subclass overriding the public per-fold method."""

    def stateless_fit_predict_eval(self, **kwargs):
        return 10 * super().stateless_fit_predict_eval(**kwargs)


def test_jax_cross_validate_calls_an_overridden_stateless_fit_predict_eval():
    """`ikpls.jax.PLS.cross_validate` calls a subclass's override of
    `stateless_fit_predict_eval` for every fold, with JIT on and off, and a method
    patched onto the base class."""
    X, Y, _, labels, _ = _small_jax_problem()
    base = _jax_cv_call(JAX_Alg_2(), X, Y, labels, _jax_mse_per_component)
    for disable_jit in (True, False):
        with jax.disable_jit(disable_jit):
            out = _jax_cv_call(_TenfoldJaxPLS(), X, Y, labels, _jax_mse_per_component)
        assert_allclose(out, 10 * base, rtol=1e-12)
    # A method patched onto the base class counts as an override too.
    from unittest import mock

    from ikpls._impl.jax_base import PLSBase

    original = PLSBase.stateless_fit_predict_eval
    calls = []

    def spy(self, **kwargs):
        calls.append(1)
        return original(self, **kwargs)

    def mse(Y_true, Y_pred):  # a new function: traced anew, also with JIT on
        return _jax_mse_per_component(Y_true, Y_pred)

    with mock.patch.object(PLSBase, "stateless_fit_predict_eval", spy):
        out = _jax_cv_call(JAX_Alg_2(), X, Y, labels, mse)
    assert calls
    assert_allclose(out, base, rtol=1e-12)


class _DoubledPredictJaxPLS(JAX_Alg_2):
    """A JAX PLS subclass overriding `stateless_predict`."""

    def stateless_predict(self, X, B, n_components=None, *stats):
        return 2 * super().stateless_predict(X, B, n_components, *stats)


def test_jax_predict_equals_stateless_predict_and_calls_an_override():
    """`ikpls.jax.PLS.predict`, which computes its product for all components as an
    einsum, gives the predictions of `stateless_predict` with the fitted matrices, for
    a few samples (centred) and for many (folded into B), and calls a subclass's
    override of `stateless_predict` instead, with JIT on and off."""
    X, Y, _, _, _ = _small_jax_problem()
    for disable_jit in (True, False):
        with jax.disable_jit(disable_jit):
            pls = JAX_Alg_2().fit(X, Y, 3)
            doubled = _DoubledPredictJaxPLS().fit(X, Y, 3)
            stats = (pls.X_mean, pls.X_std, pls.Y_mean, pls.Y_std)
            for X_pred in (X[:5], X):
                for n_components in (None, 2):
                    ref = np.asarray(
                        pls.stateless_predict(X_pred, pls.B, n_components, *stats)
                    )
                    out = np.asarray(pls.predict(X_pred, n_components))
                    assert_allclose(out, ref, rtol=1e-12, atol=1e-14)
                    out = np.asarray(doubled.predict(X_pred, n_components))
                    assert_allclose(out, 2 * ref, rtol=1e-12, atol=1e-14)


def test_jax_predict_with_symbolic_rows_and_undocumented_shapes():
    """`ikpls.jax.PLS.predict` and `stateless_predict` export with a symbolic number of
    samples, and predict for a 1-D X and with 1-D means and standard deviations, from
    centred X as before (none of them is folded into B; with K == M, a 1-D X_std
    folded into B would broadcast along M without an error). `predict` calls a
    `stateless_predict` patched onto the instance."""
    from unittest import mock

    from jax import export  # not loaded by `import jax` in older JAX, e.g. 0.6

    X, Y, _, _, _ = _small_jax_problem(N=100, K=3, M=3)  # enough rows to fold
    pls = JAX_Alg_2().fit(X, Y, 3)
    stats = (pls.X_mean, pls.X_std, pls.Y_mean, pls.Y_std)
    flat_stats = [s.reshape(-1) for s in stats]
    (n,) = export.symbolic_shape("n")
    rows = jax.ShapeDtypeStruct((n, X.shape[1]), X.dtype)
    for n_components in (None, 2):
        ref = np.asarray(pls.stateless_predict(X, pls.B, n_components, *stats))
        with jax.disable_jit(False):
            for f in (
                lambda x: pls.predict(x, n_components),
                lambda x: pls.stateless_predict(x, pls.B, n_components, *stats),
            ):
                exported = export.export(jax.jit(f))(rows)
                assert_allclose(np.asarray(exported.call(X)), ref, rtol=1e-12)
        out = pls.stateless_predict(X, pls.B, n_components, *flat_stats)
        assert_allclose(np.asarray(out), ref, rtol=1e-12, atol=1e-14)
        out = pls.predict(X[0], n_components)  # centred to a (1, K) row
        assert_allclose(np.asarray(out), ref[..., :1, :], rtol=1e-12, atol=1e-14)
    # Without X statistics, a 1-D X stays 1-D: (K,) @ (A, K, M) -> (A, M).
    raw = JAX_Alg_2(center_X=False, scale_X=False).fit(X, Y, 3)
    ref = X[0] @ np.asarray(raw.B) * np.asarray(raw.Y_std) + np.asarray(raw.Y_mean)
    assert_allclose(np.asarray(raw.predict(X[0])), ref, rtol=1e-12, atol=1e-14)
    # A 0-d statistic, and a 1-D B, broadcast as before.
    two = jnp.asarray(2.0)
    Xc = (X - np.asarray(pls.X_mean)) / 2.0
    ref = Xc @ np.asarray(pls.B[0]) * np.asarray(pls.Y_std) + np.asarray(pls.Y_mean)
    out = pls.stateless_predict(X, pls.B, 1, pls.X_mean, two, pls.Y_mean, pls.Y_std)
    assert_allclose(np.asarray(out), ref, rtol=1e-12, atol=1e-14)
    out = pls.stateless_predict(X, pls.B[0, :, 0], None, pls.X_mean, two, None, None)
    assert_allclose(np.asarray(out), Xc @ np.asarray(pls.B[0, :, 0]), rtol=1e-12)
    # A 1-D X of enough numbers to fold is centred to a (1, K) row, not folded.
    X, Y, _, _, _ = _small_jax_problem(N=40, K=30, M=1)  # K >= 8 * A * M
    wide = JAX_Alg_2().fit(X, Y, 2)
    for n_components in (None, 1):
        out = np.asarray(wide.predict(X[0], n_components))
        ref = np.asarray(wide.predict(X[:1], n_components))
        assert out.shape == ref.shape
        assert_allclose(out, ref, rtol=1e-12, atol=1e-14)
    patched = jnp.zeros(1)
    with mock.patch.object(pls, "stateless_predict", return_value=patched):
        assert pls.predict(X) is patched


def test_jax_fast_cv_stateless_rejects_invalid_inputs():
    rng = np.random.default_rng(4)
    N, K, M, A = 30, 6, 1, 3
    X = rng.standard_normal((N, K))
    Y = rng.standard_normal((N, M))
    val_idx = rng.permutation(N).reshape(5, -1)
    jax_fcv = JaxFastCVPLS(algorithm=2)
    with pytest.raises(ValueError, match="same number of rows"):
        jax_fcv.stateless_cross_validate(X, Y[:-2], A, val_idx, _jax_mse_per_component)
    cases = [
        (val_idx[0], "2-D"),  # 1-D
        (val_idx.astype(float), "integer"),  # non-integer dtype
        (np.arange(N)[None, :], "smaller"),  # N_val == N -> empty training set
        (np.zeros((3, 0), dtype=int), "at least one"),  # empty validation sets
        (np.zeros((0, 5), dtype=int), "at least one"),  # no folds
        (np.array([[0, 1, 2], [3, 4]], dtype=object), "rectangular"),  # ragged folds
        (np.array([[0, 0, 1]]), "distinct"),  # duplicate within a row
        (np.array([[0, 1, N]]), "outside"),  # out of range
    ]
    for bad, fragment in cases:
        with pytest.raises(ValueError, match=fragment):
            jax_fcv.stateless_cross_validate(X, Y, A, bad, _jax_mse_per_component)
    w = rng.uniform(0.5, 2.0, size=N)
    # Negative weights are rejected host-side, also when closed over inside the
    # caller's jax.jit, where they are still concrete NumPy arrays (jit forced on here).
    with pytest.raises(ValueError, match="non-negative"):
        jax_fcv.stateless_cross_validate(
            X, Y, A, val_idx, _jax_mse_per_component, sample_weight=-w
        )
    with jax.disable_jit(False):
        with pytest.raises(ValueError, match="non-negative"):
            jax.jit(
                lambda x, y, vi: jax_fcv.stateless_cross_validate(
                    x, y, A, vi, _jax_mse_per_component, sample_weight=-w
                )
            )(X, Y, val_idx)
    # A wrong weight shape is rejected, also when the weights are traced.
    for bad_w in (w[:-1], w[None]):
        with pytest.raises(ValueError, match="shape"):
            jax_fcv.stateless_cross_validate(
                X, Y, A, val_idx, _jax_mse_per_component, sample_weight=bad_w
            )
    with pytest.raises(ValueError, match="shape"):
        jax.vmap(
            lambda sw: jax_fcv.stateless_cross_validate(
                X, Y, A, val_idx, _jax_mse_per_component, sample_weight=sw
            )
        )(w[None, :-1])
    # Degenerate folds (too few training samples for the std with this ddof) are
    # rejected eagerly AND under tracing (the check depends on shapes only).
    degenerate = JaxFastCVPLS(algorithm=2, scale_X=True, ddof=5)
    vi8 = np.arange(8).reshape(2, 4)
    with pytest.raises(ValueError, match="ddof"):
        degenerate.stateless_cross_validate(X[:8], Y[:8], 2, vi8, _jax_mse_per_component)
    with pytest.raises(ValueError, match="ddof"):
        jax.vmap(
            lambda x, y, vi: degenerate.stateless_cross_validate(
                x, y, 2, vi, _jax_mse_per_component
            )
        )(X[None, :8], Y[None, :8], vi8[None])


def _per_dataset_problem(seed=21, B=4, N=40, K=7, M=2, n_folds=5):
    """Datasets with their own folds and weights, some of them zero."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((B, N, K))
    Y = rng.standard_normal((B, N, M))
    val_idx = np.stack([rng.permutation(N).reshape(n_folds, -1) for _ in range(B)])
    W = rng.uniform(0.2, 2.0, size=(B, N))
    W[rng.random((B, N)) < 0.15] = 0.0
    return X, Y, val_idx, W


@pytest.mark.parametrize("algorithm", [1, 2])
@pytest.mark.parametrize("center, scale, ddof", [(True, False, 0), (True, True, 1)])
def test_jax_fast_cv_stateless_per_dataset_weights(algorithm, center, scale, ddof):
    """Traced per-dataset weights (e.g. distance-weighted local PLS) under
    jax.jit(jax.vmap(...)) match a loop of weighted `cross_validate` and, for the first
    dataset, the NumPy fast CV. So do traced weights with concrete shared indices and
    concrete weights with traced indices. JIT is forced on."""
    X, Y, val_idx, W = _per_dataset_problem()
    B, N, _ = X.shape
    n_folds, A = val_idx.shape[1], 4
    kwargs = dict(
        center_X=center, center_Y=center, scale_X=scale, scale_Y=scale, ddof=ddof
    )
    pls = JaxFastCVPLS(algorithm=algorithm, **kwargs)
    pls.validate_folds(val_idx, N, W)

    def cv(x, y, vi, w):
        return pls.stateless_cross_validate(x, y, A, vi, _jax_mse_per_component, w)

    def loop_ref(b, vi):
        ref = pls.cross_validate(
            X[b], Y[b], A, _labels_from_val_idx(vi, N), _jax_mse_per_component,
            sample_weight=W[b], show_progress=False,
        )
        return np.stack([np.asarray(ref[f]) for f in range(n_folds)])

    with jax.disable_jit(False):
        out = np.asarray(jax.jit(jax.vmap(cv))(X, Y, val_idx, W))
        shared = np.asarray(
            jax.vmap(lambda x, y, w: cv(x, y, val_idx[0], w))(X, Y, W)
        )
        traced_idx = np.asarray(
            jax.vmap(lambda vi: cv(X[0], Y[0], vi, W[0]))(val_idx)
        )
        refs = [loop_ref(b, val_idx[b]) for b in range(B)]
        shared_refs = [loop_ref(b, val_idx[0]) for b in range(B)]
    assert out.shape == (B, n_folds, A, Y.shape[-1])
    for b in range(B):
        assert_allclose(out[b], refs[b], rtol=1e-10, atol=1e-12)
        assert_allclose(shared[b], shared_refs[b], rtol=1e-10, atol=1e-12)
        assert_allclose(traced_idx[b], loop_ref(0, val_idx[b]), rtol=1e-10, atol=1e-12)
    np_res = FastCVPLS(algorithm=algorithm, **kwargs).cross_validate(
        X[0], Y[0], A, _labels_from_val_idx(val_idx[0], N), _np_mse_per_component,
        sample_weight=W[0], n_jobs=1, verbose=0,
    )
    assert_allclose(
        out[0], np.stack([np_res[f] for f in range(n_folds)]), rtol=1e-8, atol=1e-10
    )


def test_jax_fast_cv_stateless_weighted_calls_compile_and_check_concrete_weights():
    """Weighted eager calls take the internally compiled path and match the un-jitted
    path and `cross_validate`; concrete weights closed over inside the caller's jax.jit
    work, and their degenerate folds are rejected there. JIT is forced on."""
    X, Y, val_idx, labels, w = _small_jax_problem()
    A = 3
    pls = JaxFastCVPLS(algorithm=1)
    n_traces = []
    metric = _counting_metric(n_traces)
    with jax.disable_jit(False):
        for _ in range(2):  # compiled once, then reused
            compiled = np.asarray(pls.stateless_cross_validate(X, Y, A, val_idx, metric, w))
        assert len(n_traces) == 1
        unjitted = np.asarray(
            _ListArgJaxFastCVPLS(tags=["a"], algorithm=1).stateless_cross_validate(
                X, Y, A, val_idx, _jax_mse_per_component, w
            )
        )
        via_cv = pls.cross_validate(
            X, Y, A, labels, _jax_mse_per_component, sample_weight=w,
            show_progress=False,
        )
        closed_over = np.asarray(
            jax.jit(
                lambda x, y: pls.stateless_cross_validate(
                    x, y, A, val_idx, _jax_mse_per_component, w
                )
            )(X, Y)
        )
        degenerate = w.copy()
        degenerate[np.setdiff1d(np.arange(len(w)), val_idx[1])] = 0.0
        for run in (
            lambda: pls.stateless_cross_validate(
                X, Y, A, val_idx, _jax_mse_per_component, degenerate
            ),
            lambda: jax.jit(
                lambda x, y: pls.stateless_cross_validate(
                    x, y, A, val_idx, _jax_mse_per_component, degenerate
                )
            )(X, Y),
        ):
            with pytest.raises(ValueError, match="Fold 1: the training set has no"):
                run()
    assert_allclose(unjitted, compiled, rtol=1e-12, atol=1e-14)
    assert_allclose(closed_over, compiled, rtol=1e-12, atol=1e-14)
    for f in range(val_idx.shape[0]):
        assert_allclose(compiled[f], np.asarray(via_cv[f]), rtol=1e-10, atol=1e-12)


def test_jax_fast_cv_validate_folds():
    """`validate_folds` checks a stack of datasets' concrete folds and weights,
    names the first failing dataset and fold, and agrees with cvmatrix's per-dataset
    `CVMatrix.validate_folds`."""
    from cvmatrix.cvmatrix import CVMatrix

    _, _, val_idx, W = _per_dataset_problem(B=6)
    B, n_folds, n_val = val_idx.shape
    N = n_folds * n_val
    pls = JaxFastCVPLS(scale_X=True, scale_Y=True, ddof=1)
    for weights in (None, W, W[0], W[..., None], W[0][:, None]):
        pls.validate_folds(val_idx, N, weights)
    pls.validate_folds(val_idx[0], N, W[0])
    pls.validate_folds(val_idx.reshape(2, 3, n_folds, n_val), N, W.reshape(2, 3, N))

    out_of_range = val_idx.copy()
    out_of_range[2, 1, 0] = N
    duplicate = val_idx.copy()
    duplicate[4, 3, 1] = duplicate[4, 3, 0]
    negative = W.copy()
    negative[3, 5] = -1.0
    empty = W.copy()
    empty[1] = 0.0
    empty[1, val_idx[1, 0]] = 1.0  # only fold 0's validation set has weight
    one_left = W.copy()
    one_left[5] = 0.0
    one_left[5, val_idx[5, 2]] = 1.0
    one_left[5, val_idx[5, 3, 0]] = 1.0  # fold 2 trains on one non-zero weight
    cases = [
        (out_of_range, None, "Dataset 2, fold 1: .*outside range"),
        (duplicate, None, "Dataset 4, fold 3: .*distinct"),
        (val_idx, negative, r"non-negative, but `sample_weight\[3\]`"),
        (
            val_idx.reshape(2, 3, n_folds, n_val),
            negative.reshape(2, 3, N),
            r"non-negative, but `sample_weight\[1, 0\]`",
        ),
        (val_idx, empty, "Dataset 1, fold 0: the training set has no non-zero"),
        (val_idx, one_left, r"Dataset 5, fold 2: .*too few non-zero weights \(=1\)"),
        (
            val_idx.reshape(2, 3, n_folds, n_val),
            empty.reshape(2, 3, N),
            r"Dataset \(0, 1\), fold 0: the training set has no non-zero",
        ),
        (val_idx, W[:, :-1], "shape"),
        (val_idx, W[:4], "broadcast"),
        (val_idx[0, 0], None, "integer array of shape"),
        (val_idx.astype(float), None, "integer array of shape"),
        (np.arange(N)[None], None, "smaller"),
    ]
    for vi, weights, match in cases:
        with pytest.raises(ValueError, match=match):
            pls.validate_folds(vi, N, weights)
    with pytest.raises(ValueError, match="ddof"):
        JaxFastCVPLS(scale_X=True, ddof=n_folds * n_val).validate_folds(val_idx, N)
    JaxFastCVPLS(
        center_X=False, center_Y=False, scale_X=False, scale_Y=False
    ).validate_folds(val_idx, N, empty)

    rng = np.random.default_rng(5)
    for settings in (
        dict(center_X=True, center_Y=False, scale_X=False, scale_Y=False, ddof=0),
        dict(center_X=True, center_Y=True, scale_X=True, scale_Y=True, ddof=2),
    ):
        pls = JaxFastCVPLS(**settings)
        cvm = CVMatrix(**settings)
        for _ in range(40):
            vi = rng.permutation(12).reshape(4, 3)
            w = rng.uniform(0.5, 1.0, 12) * (rng.random(12) < 0.4)
            try:
                cvm.validate_folds(vi, 12, w)
                expected_ok = True
            except ValueError:
                expected_ok = False
            try:
                pls.validate_folds(vi, 12, w)
                ok = True
            except ValueError:
                ok = False
            assert ok == expected_ok


def test_transform_and_inverse_transform_match_sklearn():
    """transform (X- and Y-scores) and inverse_transform of every implementation
    -- NumPy and JAX Algorithms #1/#2 and the ikpls.sklearn.PLS wrapper -- match
    scikit-learn's PLSRegression (NIPALS) on Linnerud.

    Scores are compared up to the per-component sign ambiguity (|T| vs |T_sk|);
    reconstructions are sign-invariant (the sign flips of T and P cancel in
    T @ P.T), so they are compared directly. sklearn's NIPALS always centers and
    scales X and Y with ddof=1 when scale=True, so the ikpls models are
    configured to match. At full rank (A == n_features) the reconstruction
    round-trips X exactly for both ikpls and scikit-learn.
    """
    data = load_linnerud()
    X = data.data.astype(np.float64)
    Y = data.target.astype(np.float64)
    A = 2  # Reducing (A < K = 3), so the reconstruction is a genuine projection.

    sk_pls = SkPLS(n_components=A, scale=True).fit(X, Y)
    sk_T, sk_U = sk_pls.transform(X, Y)
    sk_X_rec, sk_Y_rec = sk_pls.inverse_transform(sk_T, sk_U)

    kwargs = dict(center_X=True, center_Y=True, scale_X=True, scale_Y=True, ddof=1)
    np_alg_1 = NpPLS(algorithm=1, **kwargs)
    np_alg_2 = NpPLS(algorithm=2, **kwargs)
    jax_alg_1 = JAX_Alg_1(**kwargs)
    jax_alg_2 = JAX_Alg_2(**kwargs)
    for model in (np_alg_1, np_alg_2, jax_alg_1, jax_alg_2):
        model.fit(X, Y, A)
        T, U = model.transform(X=X, Y=Y, n_components=A)
        T, U = np.asarray(T), np.asarray(U)
        # Scores match NIPALS up to the per-component sign.
        assert_allclose(np.abs(T), np.abs(sk_T), atol=1e-4)
        assert_allclose(np.abs(U), np.abs(sk_U), atol=1e-4)
        # Reconstructions are sign-invariant and match NIPALS directly.
        X_rec, Y_rec = model.inverse_transform(T=T, U=U)
        assert_allclose(np.asarray(X_rec), sk_X_rec, atol=1e-4)
        assert_allclose(np.asarray(Y_rec), sk_Y_rec, atol=1e-4)

    # The sklearn wrapper: same guarantees through the sklearn-style API.
    wrapper = SklearnPLS(n_components=A, **kwargs).fit(X, Y)
    T_only = wrapper.transform(X)
    T, U = wrapper.transform(X, Y)
    assert_array_equal(T_only, T)
    assert_allclose(np.abs(T), np.abs(sk_T), atol=1e-4)
    assert_allclose(np.abs(U), np.abs(sk_U), atol=1e-4)
    X_rec_only = wrapper.inverse_transform(T)
    X_rec, Y_rec = wrapper.inverse_transform(T, U)
    assert_array_equal(X_rec_only, X_rec)
    assert_allclose(X_rec, sk_X_rec, atol=1e-4)
    assert_allclose(Y_rec, sk_Y_rec, atol=1e-4)

    # The wrapper delegates to the native NumPy model bit-for-bit.
    assert_array_equal(T, np.asarray(np_alg_1.transform(X=X, n_components=A)))
    assert_array_equal(X_rec, np.asarray(np_alg_1.inverse_transform(T=T)))

    # Full rank (A == K): transform/inverse_transform round-trips X exactly for
    # ikpls and scikit-learn alike.
    A_full = X.shape[1]
    sk_full = SkPLS(n_components=A_full, scale=True).fit(X, Y)
    for model in (NpPLS(algorithm=1, **kwargs), NpPLS(algorithm=2, **kwargs)):
        model.fit(X, Y, A_full)
        rt = np.asarray(
            model.inverse_transform(T=model.transform(X=X, n_components=A_full))
        )
        assert_allclose(rt, X, atol=1e-8)
    wrapper_full = SklearnPLS(n_components=A_full, **kwargs).fit(X, Y)
    assert_allclose(
        wrapper_full.inverse_transform(wrapper_full.transform(X)), X, atol=1e-8
    )
    assert_allclose(sk_full.inverse_transform(sk_full.transform(X)), X, atol=1e-8)


# Warning raised due to MathJax in some docstrins in the FastCVPLS class.
@pytest.mark.filterwarnings(
    "ignore", category=SyntaxWarning, match="Invalid escape sequence"
)
@pytest.mark.filterwarnings(
    "ignore", category=DeprecationWarning, match="Invalid escape sequence"
)
class TestClass:
    """
    Class for testing the IKPLS implementation.

    This class contains methods for testing the IKPLS implementation.

    Attributes
    ----------
    csv : DataFrame
        The CSV data containing target values.

    raw_spectra : npt.NDArray[np.float64]
        The raw spectral data.
    """

    csv = load_data.load_csv()
    raw_spectra = load_data.load_spectra()
    seed = 42
    rng = np.random.default_rng(seed)

    def load_X(self) -> npt.NDArray[np.float64]:
        """
        Description
        -----------
        Load the raw spectral data.

        Returns
        -------
        npt.NDArray[np.float64]
            The raw spectral data.
        """
        return np.copy(self.raw_spectra)

    def load_Y(self, values: list[str]) -> npt.NDArray[np.float64]:
        """
        Description
        -----------
        Load target values based on the specified column names.

        Parameters
        ----------
        values : list[str]
            List of column names to extract target values from the CSV data.

        Returns
        -------
        npt.NDArray[np.float64]
            Target values as a NumPy array.
        """
        target_values = self.csv[values].to_numpy()
        return target_values

    def load_weights(self, kind: Optional[float]) -> npt.NDArray[np.float64]:
        """
        Description
        -----------
        Load weights for the spectral data.

        Parameters
        ----------
        kind : Optional[float]
            The kind of weights to generate. If None, random weights are generated.
            Otherwise, constant weights are generated based on the specified value.

        Returns
        -------
        npt.NDArray[np.float64]
            Weights for the spectral data.
        """
        if kind is None:
            sample_weight = self.rng.uniform(
                low=0, high=3, size=self.raw_spectra.shape[0]
            )
            # reset the rng
            self.rng = np.random.default_rng(self.seed)
        else:
            sample_weight = np.full(self.raw_spectra.shape[0], kind, dtype=np.float64)
        return sample_weight

    def get_model_preds(
        self,
        X: np.ndarray,
        models: List[Union[NpPLS, JAX_Alg_1, JAX_Alg_2]],
        last_only=False,
    ):
        """
        Description
        -----------
        Get predictions from PLS models.

        Parameters
        ----------
        X : np.ndarray
            Input data.

        models : List of NpPLS, JAX_Alg_1, JAX_Alg_2 objects.
            List of PLS models.

        last_only : bool
            Whether to return predictions for the last component only.

        Returns
        -------
        List[np.ndarray], List[np.ndarray]
            Predictions and regression matrices.
        """
        preds = []
        for model in models:
            if last_only and model.max_stable_components is None:
                n_components = model.A
            else:
                n_components = model.max_stable_components if last_only else None
            preds.append(model.predict(X, n_components=n_components))
        Bs = [m.B for m in models]
        if last_only:
            Bs = [
                (
                    B[model.max_stable_components - 1]
                    if model.max_stable_components is not None
                    else B[-1]
                )
                for B, model in zip(Bs, models)
            ]
        return preds, Bs

    def fit_predict_wls(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        sample_weight: np.ndarray,
        center_X: bool,
        center_Y: bool,
        scale_X: bool,
        scale_Y: bool,
    ):
        """
        Description
        -----------
        Fit and predict using ordinary least squares regression.

        Parameters
        ----------
        X : np.ndarray
            Input data.

        Y : np.ndarray
            Target values.

        center_X : bool
            Center the input data.

        center_Y : bool
            Center the target values.

        scale_X : bool
            Scale the input data.

        scale_Y : bool
            Scale the target values.

        Returns
        -------
        np.ndarray, np.ndarray
            Predicted target values and regression matrix
        """
        weights_matrix = np.diag(np.sqrt(sample_weight))
        if center_X:
            X_mean = np.average(X, axis=0, weights=sample_weight)
            X = X - X_mean
        if center_Y:
            Y_mean = np.average(Y, axis=0, weights=sample_weight)
            Y = Y - Y_mean
        if scale_X or scale_Y:
            num_nonzero_weights = np.asarray(
                np.count_nonzero(sample_weight), dtype=np.float64
            )
            avg_non_zero_weights = np.sum(sample_weight) / num_nonzero_weights
            scale_dof = num_nonzero_weights - 1
        if scale_X:
            new_X_mean = 0 if center_X else np.average(X, axis=0, weights=sample_weight)
            X_std = np.sqrt(
                np.sum(
                    np.reshape(sample_weight, (-1, 1)) * (X - new_X_mean) ** 2,
                    axis=0,
                    keepdims=True,
                )
                / (scale_dof * avg_non_zero_weights)
            )
            X_std[np.abs(X_std) <= np.finfo(np.float64).eps] = 1
            X = X / X_std
        if scale_Y:
            new_Y_mean = 0 if center_Y else np.average(Y, axis=0, weights=sample_weight)
            Y_std = np.sqrt(
                np.sum(
                    np.reshape(sample_weight, (-1, 1)) * (Y - new_Y_mean) ** 2,
                    axis=0,
                    keepdims=True,
                )
                / (scale_dof * avg_non_zero_weights)
            )
            Y_std[np.abs(Y_std) <= np.finfo(np.float64).eps] = 1
            Y = Y / Y_std
        XW = weights_matrix @ X
        YW = weights_matrix @ Y
        wls_B = np.linalg.lstsq(XW, YW)[0]
        wls_pred = X @ wls_B
        if scale_Y:
            wls_pred *= Y_std
        if center_Y:
            wls_pred += Y_mean
        return wls_pred, wls_B

    def fit_predict_ols(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        center_X: bool,
        center_Y: bool,
        scale_X: bool,
        scale_Y: bool,
    ):
        """
        Description
        -----------
        Fit and predict using ordinary least squares regression.

        Parameters
        ----------
        X : np.ndarray
            Input data.

        Y : np.ndarray
            Target values.

        center_X : bool
            Center the input data.

        center_Y : bool
            Center the target values.

        scale_X : bool
            Scale the input data.

        scale_Y : bool
            Scale the target values.

        Returns
        -------
        np.ndarray, np.ndarray
            Predicted target values and regression matrix
        """
        if center_X:
            X_mean = np.mean(X, axis=0)
            X = X - X_mean
        if center_Y:
            Y_mean = np.mean(Y, axis=0)
            Y = Y - Y_mean
        if scale_X:
            X_std = np.std(X, axis=0, ddof=1)
            X_std[X_std <= np.finfo(np.float64).eps] = 1
            X = X / X_std
        if scale_Y:
            Y_std = np.std(Y, axis=0, ddof=1)
            Y_std[Y_std <= np.finfo(np.float64).eps] = 1
            Y = Y / Y_std
        ols_B = np.linalg.lstsq(X, Y)[0]
        ols_pred = X @ ols_B
        if scale_Y:
            ols_pred *= Y_std
        if center_Y:
            ols_pred += Y_mean
        return ols_pred, ols_B

    def get_models(
        self,
        center_X: bool,
        center_Y: bool,
        scale_X: bool,
        scale_Y: bool,
        fast_cv: bool,
        ddof=0,
        float_bits: Literal[32, 64] = 64,
    ):
        """
        Description
        -----------
        Get PLS models with different preprocessing settings.

        Parameters
        ----------
        center_X : bool
            Center the input data.

        center_Y : bool
            Center the target values.

        scale_X : bool
            Scale the input data.

        scale_Y : bool
            Scale the target values.

        fast_cv : bool
            Whether to return the fast cross-validation PLS model as well.

        float_bits : Literal int
            Number of floating point bits to use. Must be either 16, 32 or 64.

        Returns
        -------
        Tuple[NpPLS, NpPLS, JAX_Alg_1, JAX_Alg_2] or
        Tuple[NpPLS, NpPLS, JAX_Alg_1, JAX_Alg_2, FastCVPLS,
        FastCVPLS, JaxFastCVPLS, JaxFastCVPLS]
            PLS models with different preprocessing settings. When `fast_cv` is True, the
            tuple also contains the NumPy fast cross-validation models for Algorithm #1
            and #2 followed by the JAX fast cross-validation models for Algorithm #1
            and #2.
        """

        if float_bits == 32:
            np_dtype = np.float32
            jax_dtype = jnp.float32
        elif float_bits == 64:
            np_dtype = np.float64
            jax_dtype = jnp.float64
        else:
            raise ValueError(
                f"float_bits must be one of 32, or 64 but was {float_bits}"
            )

        np_pls_alg_1 = NpPLS(
            algorithm=1,
            center_X=center_X,
            center_Y=center_Y,
            scale_X=scale_X,
            scale_Y=scale_Y,
            ddof=ddof,
            dtype=np_dtype,
        )
        np_pls_alg_2 = NpPLS(
            algorithm=2,
            center_X=center_X,
            center_Y=center_Y,
            scale_X=scale_X,
            scale_Y=scale_Y,
            ddof=ddof,
            dtype=np_dtype,
        )
        jax_pls_alg_1 = JAX_Alg_1(
            center_X=center_X,
            center_Y=center_Y,
            scale_X=scale_X,
            scale_Y=scale_Y,
            ddof=ddof,
            verbose=True,
            dtype=jax_dtype,
        )
        jax_pls_alg_2 = JAX_Alg_2(
            center_X=center_X,
            center_Y=center_Y,
            scale_X=scale_X,
            scale_Y=scale_Y,
            ddof=ddof,
            verbose=True,
            dtype=jax_dtype,
        )

        if fast_cv:
            fast_cv_pls_alg_1 = FastCVPLS(
                algorithm=1,
                center_X=center_X,
                center_Y=center_Y,
                scale_X=scale_X,
                scale_Y=scale_Y,
                ddof=ddof,
                dtype=np_dtype,
            )
            fast_cv_pls_alg_2 = FastCVPLS(
                algorithm=2,
                center_X=center_X,
                center_Y=center_Y,
                scale_X=scale_X,
                scale_Y=scale_Y,
                ddof=ddof,
                dtype=np_dtype,
            )
            jax_fast_cv_pls_alg_1 = JaxFastCVPLS(
                algorithm=1,
                center_X=center_X,
                center_Y=center_Y,
                scale_X=scale_X,
                scale_Y=scale_Y,
                ddof=ddof,
                dtype=jax_dtype,
            )
            jax_fast_cv_pls_alg_2 = JaxFastCVPLS(
                algorithm=2,
                center_X=center_X,
                center_Y=center_Y,
                scale_X=scale_X,
                scale_Y=scale_Y,
                ddof=ddof,
                dtype=jax_dtype,
            )
            return (
                np_pls_alg_1,
                np_pls_alg_2,
                jax_pls_alg_1,
                jax_pls_alg_2,
                fast_cv_pls_alg_1,
                fast_cv_pls_alg_2,
                jax_fast_cv_pls_alg_1,
                jax_fast_cv_pls_alg_2,
            )

        return (
            np_pls_alg_1,
            np_pls_alg_2,
            jax_pls_alg_1,
            jax_pls_alg_2,
        )

    def fit_models(
        self,
        X: npt.NDArray,
        Y: npt.NDArray,
        n_components: int,
        center_X: bool = True,
        center_Y: bool = True,
        scale_X: bool = True,
        scale_Y: bool = True,
        sample_weight: Optional[npt.NDArray] = None,
        return_sk_pls: Optional[bool] = True,
        return_sklearn_pls: bool = False,
    ) -> Union[
        Tuple[SkPLS, npt.NDArray, NpPLS, NpPLS, JAX_Alg_1, JAX_Alg_2],
        Tuple[SkPLS, npt.NDArray, NpPLS, NpPLS, JAX_Alg_1, JAX_Alg_2, SklearnPLS],
        Tuple[NpPLS, NpPLS, JAX_Alg_1, JAX_Alg_2],
        Tuple[NpPLS, NpPLS, JAX_Alg_1, JAX_Alg_2, SklearnPLS],
    ]:
        """
        Description
        -----------

        Fit various PLS models using different implementations and preprocessing.

        Parameters
        ----------
        X : NDArray[float]
            Input data (spectra).

        Y : NDArray[float]
            Target values.

        n_components : int
            Number of PLS components.

        sample_weight : NDArray[float], optional
            Weights for the input data

        Returns
        -------
        tuple
            A tuple containing PLS models and their respective regression matrices.
        """
        jnp_X = jnp.asarray(X)
        jnp_Y = jnp.asarray(Y)

        (
            np_pls_alg_1,
            np_pls_alg_2,
            jax_pls_alg_1,
            jax_pls_alg_2,
        ) = self.get_models(
            center_X=center_X,
            center_Y=center_Y,
            scale_X=scale_X,
            scale_Y=scale_Y,
            # scikit-learn's PLSRegression scales with ddof=1; pin ddof=1 here to
            # match it in the SkPLS comparison (the repo default is now ddof=0).
            ddof=1,
            fast_cv=False,
        )

        np_pls_alg_1.fit(X=X, Y=Y, A=n_components, sample_weight=sample_weight)
        np_pls_alg_2.fit(X=X, Y=Y, A=n_components, sample_weight=sample_weight)
        jax_pls_alg_1.fit(X=jnp_X, Y=jnp_Y, A=n_components, sample_weight=sample_weight)
        jax_pls_alg_2.fit(X=jnp_X, Y=jnp_Y, A=n_components, sample_weight=sample_weight)

        # The scikit-learn-conformant wrapper (ikpls.sklearn.PLS). It takes
        # n_components at construction and fits with the sklearn signature
        # fit(X, y). algorithm=1 and ddof=1 so it is directly comparable to
        # np_pls_alg_1 above and to scikit-learn's SkPLS (which scales with
        # ddof=1). Only built for the unweighted case where SkPLS is built.
        sklearn_pls = None
        if sample_weight is None and return_sklearn_pls:
            sklearn_pls = SklearnPLS(
                n_components=n_components,
                algorithm=1,
                center_X=center_X,
                center_Y=center_Y,
                scale_X=scale_X,
                scale_Y=scale_Y,
                ddof=1,
                dtype=np.float64,
            )
            sklearn_pls.fit(X, Y)

        if sample_weight is None and return_sk_pls:
            if scale_X and scale_Y:
                sk_pls = SkPLS(n_components=n_components, scale=True)
            else:
                sk_pls = SkPLS(n_components=n_components, scale=False)
            sk_pls.fit(X=X, y=Y)
            # Reconstruct SkPLS regression matrix for all components
            sk_B = np.empty(np_pls_alg_1.B.shape)
            for i in range(sk_B.shape[0]):
                sk_B_at_component_i = np.dot(
                    sk_pls.x_rotations_[..., : i + 1],
                    sk_pls.y_loadings_[..., : i + 1].T,
                )
                sk_B[i] = sk_B_at_component_i
            result = (
                sk_pls,
                sk_B,
                np_pls_alg_1,
                np_pls_alg_2,
                jax_pls_alg_1,
                jax_pls_alg_2,
            )
            if return_sklearn_pls:
                result = result + (sklearn_pls,)
            return result
        result = (
            np_pls_alg_1,
            np_pls_alg_2,
            jax_pls_alg_1,
            jax_pls_alg_2,
        )
        if return_sklearn_pls and sample_weight is None:
            result = result + (sklearn_pls,)
        return result

    @staticmethod
    def jax_rmse_per_component(
        Y_true: jnp.ndarray,
        Y_pred: jnp.ndarray,
        sample_weight: Optional[jnp.ndarray] = None,
    ) -> jnp.ndarray:
        """
        Description
        -----------
        Compute the root mean squared error (RMSE) for each component using JAX.

        Parameters
        ----------
        Y_true : Array of shape (N, M) or (N,)
            True target values.

        Y_pred : Array of shape (A, N, M)
            Predicted target values.

        sample_weight : Optional[Array of shape (N,)]
            Weights for the true target values. If None, all samples are equally
            weighted.

        Returns
        -------
        Array of shape (A, M)
            RMSE for each component.
        """
        if Y_true.ndim == 1:
            Y_true = Y_true.reshape(-1, 1)
        e = Y_true - Y_pred
        se = e**2
        if sample_weight is not None:
            sample_weight = sample_weight.flatten()
        mse = jnp.average(se, axis=-2, weights=sample_weight)
        rmse = jnp.sqrt(mse)
        return rmse

    @staticmethod
    def rmse_per_component(
        Y_true: npt.NDArray,
        Y_pred: npt.NDArray,
        sample_weight: Optional[npt.NDArray] = None,
    ) -> npt.NDArray:
        """
        Description
        -----------
        Compute the root mean squared error (RMSE) for each component.

        Parameters
        ----------
        Y_true : Array of shape (N, M) or (N,)
            True target values.

        Y_pred : Array of shape (A, N, M)
            Predicted target values.

        sample_weight : Optional[Array of shape (N,)]
            Weights for the true target values. If None, all samples are equally
            weighted.

        Returns
        -------
        Array of shape (A, M)
            RMSE for each component.
        """
        if Y_true.ndim == 1:
            Y_true = Y_true.reshape(-1, 1)
        e = Y_true - Y_pred
        se = e**2
        if sample_weight is not None:
            sample_weight = sample_weight.flatten()
        mse = np.average(se, axis=-2, weights=sample_weight)
        rmse = np.sqrt(mse)
        return rmse

    @staticmethod
    def cv_splitter(splits: npt.NDArray):
        """
        Description
        -----------
        Generate train and validation indices for cross-validation.

        Parameters
        ----------
        splits : Array of shape (N,)
            Split indices.

        Yields
        ------
        Tuple[npt.NDArray, npt.NDArray]
            Train and validation indices.
        """
        uniq_splits = np.unique(splits)
        for split in uniq_splits:
            train_idxs = np.nonzero(splits != split)[0]
            val_idxs = np.nonzero(splits == split)[0]
            yield train_idxs, val_idxs

    @staticmethod
    def _snv(arr: npt.NDArray) -> npt.NDArray:
        """
        Description
        -----------
        Perform standard normal variate (SNV) scaling on the input array.

        Parameters
        ----------
        arr : Array of shape (N, K)
            Input data (spectra).

        Returns
        -------
        Array of shape (N, K)
            SNV-scaled data.
        """
        arr_mean = np.mean(arr, axis=1, keepdims=True)
        arr_std = np.std(arr, axis=1, ddof=1, keepdims=True)
        arr_std[arr_std <= np.finfo(np.float64).eps] = 1
        return (arr - arr_mean) / arr_std

    @staticmethod
    def _jax_snv(arr: jnp.ndarray) -> jnp.ndarray:
        """
        Description
        -----------
        Perform standard normal variate (SNV) scaling on the input array using JAX.

        Parameters
        ----------
        arr : Array of shape (N, K)
            Input data (spectra).

        Returns
        -------
        Array of shape (N, K)
            SNV-scaled data.
        """
        arr_mean = jnp.mean(arr, axis=1, keepdims=True)
        arr_std = jnp.std(arr, axis=1, ddof=1, keepdims=True)
        arr_std = jnp.where(arr_std <= np.finfo(np.float64).eps, 1, arr_std)
        return (arr - arr_mean) / arr_std

    @staticmethod
    def snv(
        X_train: npt.NDArray,
        Y_train: npt.NDArray,
        X_val: npt.NDArray,
        Y_val: npt.NDArray,
        train_weights: Optional[npt.NDArray] = None,
        val_weights: Optional[npt.NDArray] = None,
    ) -> npt.NDArray:
        """
        Description
        -----------
        Perform standard normal variate (SNV) scaling on the input data using JAX.

        Parameters
        ----------
        X_train : Array of shape (N_train, K)
            Training data (spectra).

        Y_train : Array of shape (N_train, M)
            Training target values.

        X_val : Array of shape (N_val, K)
            Validation data (spectra).

        Y_val : Array of shape (N_val, M)
            Validation target values.

        train_weights : Optional[Array of shape (N_train,)]
            Weights for the training data. Unused.

        val_weights : Optional[Array of shape (N_val,)]
            Weights for the validation data. Unused.

        Returns
        -------
        X_train_snv : Array of shape (N_train, K)
            SNV-scaled training data.

        Y_train : Array of shape (N_train, M)
            Unchanged training target values.

        X_val_snv : Array of shape (N_val, K)
            SNV-scaled validation data.

        Y_val : Array of shape (N_val, M)
            Unchanged validation target values.
        """
        X_train_snv = TestClass._snv(X_train)
        X_val_snv = TestClass._snv(X_val)
        return (
            X_train_snv,
            Y_train,
            X_val_snv,
            Y_val,
        )

    @staticmethod
    def jax_snv(
        X_train: jnp.ndarray,
        Y_train: jnp.ndarray,
        X_val: jnp.ndarray,
        Y_val: jnp.ndarray,
        train_weights: Optional[jnp.ndarray] = None,
        val_weights: Optional[jnp.ndarray] = None,
    ) -> jnp.ndarray:
        """
        Description
        -----------
        Perform standard normal variate (SNV) scaling on the input data using JAX.

        Parameters
        ----------
        X_train : Array of shape (N_train, K)
            Training data (spectra).

        Y_train : Array of shape (N_train, M)
            Training target values.

        X_val : Array of shape (N_val, K)
            Validation data (spectra).

        Y_val : Array of shape (N_val, M)
            Validation target values.

        train_weights : Optional[Array of shape (N_train,)]
            Weights for the training data. Unused.

        val_weights : Optional[Array of shape (N_val,)]
            Weights for the validation data. Unused.

        Returns
        -------
        X_train_snv : Array of shape (N_train, K)
            SNV-scaled training data.

        Y_train : Array of shape (N_train, M)
            Unchanged training target values.

        X_val_snv : Array of shape (N_val, K)
            SNV-scaled validation data.

        Y_val : Array of shape (N_val, M)
            Unchanged validation target values.
        """
        X_train_snv = TestClass._jax_snv(jnp.asarray(X_train))
        X_val_snv = TestClass._jax_snv(jnp.asarray(X_val))
        return X_train_snv, Y_train, X_val_snv, Y_val

    def assert_matrix_orthogonal(
        self, M: npt.NDArray, atol: float, rtol: float
    ) -> None:
        """
        Description
        -----------

        Check if a matrix is orthogonal.

        Parameters
        ----------
        M : NDArray[float]
            Matrix to check for orthogonality.

        atol : float
            Absolute tolerance for checking orthogonality.

        rtol : float
            Relative tolerance for checking orthogonality.

        Returns
        -------
        None

        Raises
        ------
        AssertionError
            If the matrix is not orthogonal within the specified tolerances.
        """
        MTM = np.dot(M.T, M)
        assert_allclose(MTM, np.diag(np.diag(MTM)), atol=atol, rtol=rtol)

    def check_regression_matrices(
        self,
        sk_B: npt.NDArray,
        np_pls_alg_1: NpPLS,
        np_pls_alg_2: NpPLS,
        jax_pls_alg_1: NpPLS,
        jax_pls_alg_2: NpPLS,
        atol: float,
        rtol: float,
        n_good_components: int = -1,
    ):
        """
        Description
        -----------

        Check regression matrices of different PLS models for consistency.

        Parameters
        ----------
        sk_B : NDArray[float]
            Sklearn PLS regression matrix.

        np_pls_alg_1
            Numpy-based PLS model using algorithm 1.

        np_pls_alg_2
            Numpy-based PLS model using algorithm 2.

        jax_pls_alg_1
            JAX-based PLS model using algorithm 1.

        jax_pls_alg_2
            JAX-based PLS model using algorithm 2.

        atol : float
            Absolute tolerance for checking equality.

        rtol : float
            Relative tolerance for checking equality.

        n_good_components : int, optional
            Number of components to check, or -1 to use all possible number of
            components.

        Returns
        -------
        None

        Raises
        ------
        AssertionError
            If the regression matrices are not consistent.
        """
        if n_good_components == -1:
            n_good_components = np_pls_alg_1.A
        assert_allclose(
            np_pls_alg_1.B[:n_good_components],
            sk_B[:n_good_components],
            atol=atol,
            rtol=rtol,
        )
        assert_allclose(
            np_pls_alg_2.B[:n_good_components],
            sk_B[:n_good_components],
            atol=atol,
            rtol=rtol,
        )
        assert_allclose(
            np.array(jax_pls_alg_1.B)[:n_good_components],
            sk_B[:n_good_components],
            atol=atol,
            rtol=rtol,
        )
        assert_allclose(
            np.array(jax_pls_alg_2.B)[:n_good_components],
            sk_B[:n_good_components],
            atol=atol,
            rtol=rtol,
        )

    def check_predictions(
        self,
        sk_pls: SkPLS,
        sk_B: npt.NDArray,
        np_pls_alg_1: NpPLS,
        np_pls_alg_2: NpPLS,
        jax_pls_alg_1: JAX_Alg_1,
        jax_pls_alg_2: JAX_Alg_2,
        X: npt.NDArray,
        atol: float,
        rtol: float,
        n_good_components: int = -1,
    ) -> None:
        """
        Description
        -----------
        Check predictions of different PLS models for consistency.

        Parameters
        ----------
        sk_pls : SkPLS
            Sklearn PLS model.

        sk_B : NDArray[float]
            Sklearn PLS regression matrix.

        np_pls_alg_1
            Numpy-based PLS model using algorithm 1.

        np_pls_alg_2
            Numpy-based PLS model using algorithm 2.

        jax_pls_alg_1
            JAX-based PLS model using algorithm 1.

        jax_pls_alg_2
            JAX-based PLS model using algorithm 2.

        X : NDArray[float]
            Input data (spectra) for making predictions.

        atol : float
            Absolute tolerance for checking equality.

        rtol : float
            Relative tolerance for checking equality.

        n_good_components : int, optional
            Number of components to check, or -1 to use all possible number of
            components.

        Returns
        -------
        None

        Raises
        ------
        AssertionError
            If the predictions are not consistent.
        """
        if n_good_components == -1:
            n_good_components = np_pls_alg_1.A
        sk_all_preds = (X - sk_pls._x_mean) / sk_pls._x_std @ (
            sk_B * sk_pls._y_std
        ) + sk_pls._y_mean
        assert_allclose(
            np_pls_alg_1.predict(X)[:n_good_components],
            sk_all_preds[:n_good_components],
            atol=atol,
            rtol=rtol,
        )
        assert_allclose(
            np_pls_alg_2.predict(X)[:n_good_components],
            sk_all_preds[:n_good_components],
            atol=atol,
            rtol=rtol,
        )
        assert_allclose(
            np.array(jax_pls_alg_1.predict(X))[:n_good_components],
            sk_all_preds[:n_good_components],
            atol=atol,
            rtol=rtol,
        )
        assert_allclose(
            np.array(jax_pls_alg_2.predict(X))[:n_good_components],
            sk_all_preds[:n_good_components],
            atol=atol,
            rtol=rtol,
        )

        # Check predictions using the largest good number of components.
        sk_final_pred = sk_all_preds[n_good_components - 1]
        assert_allclose(
            np_pls_alg_1.predict(X, n_components=n_good_components),
            sk_final_pred,
            atol=atol,
            rtol=rtol,
        )
        assert_allclose(
            np_pls_alg_2.predict(X, n_components=n_good_components),
            sk_final_pred,
            atol=atol,
            rtol=rtol,
        )
        assert_allclose(
            np.array(jax_pls_alg_1.predict(X, n_components=n_good_components)),
            sk_final_pred,
            atol=atol,
            rtol=rtol,
        )
        assert_allclose(
            np.array(jax_pls_alg_2.predict(X, n_components=n_good_components)),
            sk_final_pred,
            atol=atol,
            rtol=rtol,
        )

    def check_orthogonality_properties(
        self,
        np_pls_alg_1: NpPLS,
        np_pls_alg_2: NpPLS,
        jax_pls_alg_1: JAX_Alg_1,
        jax_pls_alg_2: JAX_Alg_2,
        atol: float,
        rtol: float,
        n_good_components: int = -1,
    ) -> None:
        """
        Check orthogonality properties of PLS algorithm results.

        Parameters
        ----------
        np_pls_alg_1
            Numpy-based PLS model using algorithm 1.

        np_pls_alg_2
            Numpy-based PLS model using algorithm 2.

        jax_pls_alg_1
            JAX-based PLS model using algorithm 1.

        jax_pls_alg_2
            JAX-based PLS model using algorithm 2.

        atol : float
            Absolute tolerance for checking equality.

        rtol : float
            Relative tolerance for checking equality.

        n_good_components : int, optional
            Number of components to check, or -1 to use all possible number of
            components.

        Returns
        -------
        None

        Raises
        ------
        AssertionError
            If either of the X weights or X scores are not orthogonal.
        """
        if n_good_components == -1:
            n_good_components = np_pls_alg_1.A
        # X weights should be orthogonal
        self.assert_matrix_orthogonal(
            np_pls_alg_1.W[..., :n_good_components], atol=atol, rtol=rtol
        )
        self.assert_matrix_orthogonal(
            np_pls_alg_2.W[..., :n_good_components], atol=atol, rtol=rtol
        )
        self.assert_matrix_orthogonal(
            np.array(jax_pls_alg_1.W)[..., :n_good_components], atol=atol, rtol=rtol
        )
        self.assert_matrix_orthogonal(
            np.array(jax_pls_alg_2.W)[..., :n_good_components], atol=atol, rtol=rtol
        )

        # X scores (only computed by algorithm 1) should be orthogonal
        self.assert_matrix_orthogonal(
            np_pls_alg_1.T[..., :n_good_components], atol=atol, rtol=rtol
        )
        self.assert_matrix_orthogonal(
            np.array(jax_pls_alg_1.T)[..., :n_good_components], atol=atol, rtol=rtol
        )

    def check_equality_properties(
        self,
        np_pls_alg_1: NpPLS,
        jax_pls_alg_1: JAX_Alg_1,
        X: npt.NDArray,
        atol: float,
        rtol: float,
        n_good_components: int = -1,
    ) -> None:
        """
        Check equality properties of PLS algorithm results.

        Parameters
        ----------
        np_pls_alg_1
            Numpy-based PLS model using algorithm 1.

        jax_pls_alg_1
            JAX-based PLS model using algorithm 1.

        X : ndarray
            Original input matrix.

        atol : float
            Absolute tolerance for comparing matrix values.

        rtol : float
            Relative tolerance for comparing matrix values.

        n_good_components : int, optional
            Number of components to check, or -1 to use all possible number of
            components.

        Returns
        -------
        None

        Raises
        ------
        AssertionError
            If the equality properties are not satisfied.
        """
        if n_good_components == -1:
            n_good_components = np_pls_alg_1.A

        # Assume that models are fitted on centered and scaled data
        X = (X - X.mean(axis=0, keepdims=True)) / X.std(axis=0, keepdims=True, ddof=1)

        # X can be reconstructed by multiplying X scores (T) and the transpose of X
        # loadings (P)
        assert_allclose(
            np.dot(
                np_pls_alg_1.T[..., :n_good_components],
                np_pls_alg_1.P[..., :n_good_components].T,
            ),
            X,
            atol=atol,
            rtol=rtol,
        )
        assert_allclose(
            np.dot(
                np.array(jax_pls_alg_1.T[..., :n_good_components]),
                np.array(jax_pls_alg_1.P[..., :n_good_components]).T,
            ),
            X,
            atol=atol,
            rtol=rtol,
        )

        # X multiplied by X rotations (R) should be equal to X scores (T)
        assert_allclose(
            np.dot(X, np_pls_alg_1.R[..., :n_good_components]),
            np_pls_alg_1.T[..., :n_good_components],
            atol=atol,
            rtol=rtol,
        )
        assert_allclose(
            np.dot(X, np.array(jax_pls_alg_1.R[..., :n_good_components])),
            np.array(jax_pls_alg_1.T[..., :n_good_components]),
            atol=atol,
            rtol=rtol,
        )

    def check_cpu_gpu_equality(
        self,
        np_pls_alg_1: NpPLS,
        np_pls_alg_2: NpPLS,
        jax_pls_alg_1: JAX_Alg_1,
        jax_pls_alg_2: JAX_Alg_2,
        n_good_components: int = -1,
    ) -> None:
        """
        Check equality properties between CPU and GPU implementations of PLS algorithm.

        Parameters
        ----------
        np_pls_alg_1
            Numpy-based PLS model using algorithm 1.

        np_pls_alg_2
            Numpy-based PLS model using algorithm 2.

        jax_pls_alg_1
            JAX-based PLS model using algorithm 1.

        jax_pls_alg_2
            JAX-based PLS model using algorithm 2.

        n_good_components : int, optional
            Number of components to check, or -1 to use all possible number of
            components.

        Returns
        -------
        None

        Raises
        ------
        AssertionError
            If the internal matrices are not consistent across NumPy and JAX
            implementations.
        """
        if n_good_components == -1:
            n_good_components = np_pls_alg_1.A

        try:
            atol = np.finfo(np_pls_alg_1.dtype).eps
        except AttributeError:
            atol = 0
        # Floor the absolute tolerance above machine epsilon. The matrices compared
        # here contain near-zero elements (e.g. small regression coefficients
        # ~1e-4) for which a pure relative tolerance is too strict: cross-backend
        # BLAS differences (notably macOS Accelerate vs XLA-CPU) perturb such
        # elements by a few 1e-8 in absolute terms, which exceeds rtol * |value|
        # while remaining numerically negligible. A 1e-6 floor absorbs this
        # platform round-off without masking meaningful divergences, which are
        # orders of magnitude larger. The dtype eps is kept as a lower bound so
        # wider-than-1e-6-eps dtypes (e.g. float16) are not tightened.
        atol = max(atol, 1e-6)
        rtol = 1e-4
        # Regression matrices
        assert_allclose(
            np_pls_alg_1.B[:n_good_components],
            np.array(jax_pls_alg_1.B[:n_good_components]),
            atol=atol,
            rtol=rtol,
        )
        assert_allclose(
            np_pls_alg_2.B[:n_good_components],
            np.array(jax_pls_alg_2.B[:n_good_components]),
            atol=atol,
            rtol=rtol,
        )

        # X weights
        assert_allclose(
            np.abs(np_pls_alg_1.W[..., :n_good_components]),
            np.abs(np.array(jax_pls_alg_1.W[..., :n_good_components])),
            atol=atol,
            rtol=rtol,
        )
        assert_allclose(
            np.abs(np_pls_alg_2.W[..., :n_good_components]),
            np.abs(np.array(jax_pls_alg_2.W[..., :n_good_components])),
            atol=atol,
            rtol=rtol,
        )

        # X loadings
        assert_allclose(
            np.abs(np_pls_alg_1.P[..., :n_good_components]),
            np.abs(np.array(jax_pls_alg_1.P[..., :n_good_components])),
            atol=atol,
            rtol=rtol,
        )
        assert_allclose(
            np.abs(np_pls_alg_2.P[..., :n_good_components]),
            np.abs(np.array(jax_pls_alg_2.P[..., :n_good_components])),
            atol=atol,
            rtol=rtol,
        )

        # Y loadings
        assert_allclose(
            np.abs(np_pls_alg_1.Q[..., :n_good_components]),
            np.abs(np.array(jax_pls_alg_1.Q[..., :n_good_components])),
            atol=atol,
            rtol=rtol,
        )
        assert_allclose(
            np.abs(np_pls_alg_2.Q[..., :n_good_components]),
            np.abs(np.array(jax_pls_alg_2.Q[..., :n_good_components])),
            atol=atol,
            rtol=rtol,
        )

        # Y weights (C). In Improved Kernel PLS the Y-weights equal the Y-loadings Q
        # (scikit-learn's PLSRegression convention), so C must equal Q for every
        # implementation and match across CPU/GPU just as Q does.
        assert_array_equal(np.asarray(np_pls_alg_1.C), np.asarray(np_pls_alg_1.Q))
        assert_array_equal(np.asarray(np_pls_alg_2.C), np.asarray(np_pls_alg_2.Q))
        assert_array_equal(np.asarray(jax_pls_alg_1.C), np.asarray(jax_pls_alg_1.Q))
        assert_array_equal(np.asarray(jax_pls_alg_2.C), np.asarray(jax_pls_alg_2.Q))
        assert_allclose(
            np.abs(np.asarray(np_pls_alg_1.C)[..., :n_good_components]),
            np.abs(np.asarray(jax_pls_alg_1.C)[..., :n_good_components]),
            atol=atol,
            rtol=rtol,
        )
        assert_allclose(
            np.abs(np.asarray(np_pls_alg_2.C)[..., :n_good_components]),
            np.abs(np.asarray(jax_pls_alg_2.C)[..., :n_good_components]),
            atol=atol,
            rtol=rtol,
        )

        # X rotations
        assert_allclose(
            np.abs(np_pls_alg_1.R[..., :n_good_components]),
            np.abs(np.array(jax_pls_alg_1.R[..., :n_good_components])),
            atol=atol,
            rtol=rtol,
        )
        assert_allclose(
            np.abs(np_pls_alg_2.R[..., :n_good_components]),
            np.abs(np.array(jax_pls_alg_2.R[..., :n_good_components])),
            atol=atol,
            rtol=rtol,
        )

        # X scores - only computed by Algorithm #1
        assert_allclose(
            np.abs(np_pls_alg_1.T[..., :n_good_components]),
            np.abs(np.array(jax_pls_alg_1.T[..., :n_good_components])),
            atol=atol,
            rtol=rtol,
        )

    def test_pls_1(self) -> None:
        """
        Description
        -----------
        Test PLS1 algorithm.

        This method performs testing of the PLS1 algorithm using various models and
        checks for equality, orthogonality, regression matrices, and predictions. It
        also validates the algorithm's numerical stability for the "Protein" dataset.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(["Protein"])
        n_components = 25
        assert Y.shape[1] == 1
        (
            sk_pls,
            sk_B,
            np_pls_alg_1,
            np_pls_alg_2,
            jax_pls_alg_1,
            jax_pls_alg_2,
        ) = self.fit_models(X=X, Y=Y, n_components=n_components)

        self.check_cpu_gpu_equality(
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
        )

        self.check_equality_properties(
            np_pls_alg_1=np_pls_alg_1,
            jax_pls_alg_1=jax_pls_alg_1,
            X=X,
            atol=1e-1,
            rtol=1e-5,
        )
        self.check_orthogonality_properties(
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
            atol=1e-1,
            rtol=0,
        )

        self.check_regression_matrices(
            sk_B=sk_B,
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
            atol=3e-8,
            rtol=2e-4,
        )

        self.check_predictions(
            sk_pls=sk_pls,
            sk_B=sk_B,
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
            X=X,
            atol=1e-8,
            rtol=1e-5,
        )  # PLS1 is very numerically stable for protein.

        # Remove the singleton dimension and check that the predictions are consistent.
        Y = Y.squeeze()
        assert Y.ndim == 1
        (
            sk_pls,
            sk_B,
            np_pls_alg_1,
            np_pls_alg_2,
            jax_pls_alg_1,
            jax_pls_alg_2,
        ) = self.fit_models(X=X, Y=Y, n_components=n_components)

        self.check_cpu_gpu_equality(
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
        )

        self.check_equality_properties(
            np_pls_alg_1=np_pls_alg_1,
            jax_pls_alg_1=jax_pls_alg_1,
            X=X,
            atol=1e-1,
            rtol=1e-5,
        )
        self.check_orthogonality_properties(
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
            atol=1e-1,
            rtol=0,
        )

        self.check_regression_matrices(
            sk_B=sk_B,
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
            atol=3e-8,
            rtol=2e-4,
        )

        self.check_predictions(
            sk_pls=sk_pls,
            sk_B=sk_B,
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
            X=X,
            atol=1e-8,
            rtol=1e-5,
        )  # PLS1 is very numerically stable for protein.

    def test_pls_2_m_less_k(self):
        """
        Description
        -----------
        Test PLS2 algorithm when the number of targets is less than the number of
        features (M < K).

        This method tests the PLS2 algorithm under the scenario where the number of
        target variables (M) is less than the number of features (K) in the dataset. It
        performs various tests on different PLS2 models, checks for equality,
        orthogonality, regression matrices, and predictions.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Rye_Midsummer",
                "Wheat_H1",
                "Wheat_H3",
                "Wheat_H4",
                "Wheat_H5",
                "Wheat_Halland",
                "Wheat_Oland",
                "Wheat_Spelt",
                "Moisture",
                "Protein",
            ]
        )
        assert Y.shape[1] > 1
        assert Y.shape[1] < X.shape[1]
        n_components = 25
        (
            sk_pls,
            sk_B,
            np_pls_alg_1,
            np_pls_alg_2,
            jax_pls_alg_1,
            jax_pls_alg_2,
        ) = self.fit_models(X=X, Y=Y, n_components=n_components)

        self.check_cpu_gpu_equality(
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
        )

        self.check_equality_properties(
            np_pls_alg_1=np_pls_alg_1,
            jax_pls_alg_1=jax_pls_alg_1,
            X=X,
            atol=1e-1,
            rtol=1e-5,
        )
        self.check_orthogonality_properties(
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
            atol=1e-1,
            rtol=0,
        )

        self.check_regression_matrices(
            sk_B=sk_B,
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
            atol=0.06,
            rtol=0,
        )
        self.check_predictions(
            sk_pls=sk_pls,
            sk_B=sk_B,
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
            X=X,
            atol=1.3e-2,
            rtol=0,
        )  # PLS2 is not as numerically stable as PLS1.

    def test_pls_2_m_eq_k(self) -> None:
        """
        Description
        -----------
        Test PLS2 algorithm where the number of targets is equal to the number of
        features (M = K).

        This method tests the PLS2 algorithm under the scenario where the number of
        target variables (M) is equal to the number of features (K) in the dataset. It
        performs various tests on different PLS2 models, checks for equality,
        orthogonality, regression matrices, and predictions.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        X = self.load_X()
        X = X[..., :10]
        Y = self.load_Y(
            [
                "Rye_Midsummer",
                "Wheat_H1",
                "Wheat_H3",
                "Wheat_H4",
                "Wheat_H5",
                "Wheat_Halland",
                "Wheat_Oland",
                "Wheat_Spelt",
                "Moisture",
                "Protein",
            ]
        )
        assert Y.shape[1] > 1
        assert Y.shape[1] == X.shape[1]
        n_components = 10
        (
            sk_pls,
            sk_B,
            np_pls_alg_1,
            np_pls_alg_2,
            jax_pls_alg_1,
            jax_pls_alg_2,
        ) = self.fit_models(X=X, Y=Y, n_components=n_components)

        self.check_cpu_gpu_equality(
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
        )

        self.check_equality_properties(
            np_pls_alg_1=np_pls_alg_1,
            jax_pls_alg_1=jax_pls_alg_1,
            X=X,
            atol=1e-1,
            rtol=1e-5,
        )
        self.check_orthogonality_properties(
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
            atol=1e-1,
            rtol=0,
        )

        self.check_regression_matrices(
            sk_B=sk_B,
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
            atol=1e-8,
            rtol=0.1,
        )
        self.check_predictions(
            sk_pls=sk_pls,
            sk_B=sk_B,
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
            X=X,
            atol=2.1e-3,
            rtol=0,
        )  # PLS2 is not as numerically stable as PLS1.

    def test_pls_2_m_greater_k(self) -> None:
        """
        Description
        -----------

        Test PLS2 algorithm where the number of targets is greater than the number of
        features (M > K).

        This method tests the PLS2 algorithm under the scenario where the number of
        target variables (M) is greater than the number of features (K) in the dataset.
        It performs various tests on different PLS2 models, checks for equality,
        orthogonality, regression matrices, and predictions.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        X = self.load_X()
        X = X[..., :9]
        Y = self.load_Y(
            [
                "Rye_Midsummer",
                "Wheat_H1",
                "Wheat_H3",
                "Wheat_H4",
                "Wheat_H5",
                "Wheat_Halland",
                "Wheat_Oland",
                "Wheat_Spelt",
                "Moisture",
                "Protein",
            ]
        )
        assert Y.shape[1] > 1
        assert Y.shape[1] > X.shape[1]
        n_components = 9
        (
            sk_pls,
            sk_B,
            np_pls_alg_1,
            np_pls_alg_2,
            jax_pls_alg_1,
            jax_pls_alg_2,
        ) = self.fit_models(X=X, Y=Y, n_components=n_components)

        self.check_cpu_gpu_equality(
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
        )

        self.check_equality_properties(
            np_pls_alg_1=np_pls_alg_1,
            jax_pls_alg_1=jax_pls_alg_1,
            X=X,
            atol=1e-1,
            rtol=1e-5,
        )
        self.check_orthogonality_properties(
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
            atol=1e-1,
            rtol=0,
        )

        self.check_regression_matrices(
            sk_B=sk_B,
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
            atol=1e-8,
            rtol=2e-2,
        )
        self.check_predictions(
            sk_pls=sk_pls,
            sk_B=sk_B,
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
            X=X,
            atol=2e-3,
            rtol=0,
        )  # PLS2 is not as numerically stable as PLS1.

    def check_attributes_vs_sklearn(
        self,
        X,
        sk_pls,
        np_pls_alg_1,
        np_pls_alg_2,
        jax_pls_alg_1,
        jax_pls_alg_2,
        sklearn_pls,
        n_components,
        atol,
        rtol,
        map_atol=1e-9,
        map_rtol=1e-7,
    ):
        """
        Assert that every ikpls implementation's fitted attributes match those of
        scikit-learn's NIPALS ``PLSRegression`` (``sk_pls``).

        scikit-learn's ``PLSRegression`` always centers X and Y and, with
        ``scale=True``, scales both with ``ddof=1``; the ikpls models here are fit
        to match (``center_X=center_Y=True`` and ``ddof=1`` via ``fit_models``).

        Weights, loadings and rotations are defined only up to a per-component
        sign, so they are compared with ``np.abs``. The regression map
        (``coef_`` / ``intercept_``, and hence the predictions) is unique, so it
        is compared directly. The NumPy and JAX native classes expose the same
        quantities under single-letter names (``W`` = x-weights, ``P`` =
        x-loadings, ``Q`` = y-loadings, ``R`` = x-rotations, ``R_Y[A]`` =
        y-rotations, ``C`` = y-weights); they are checked alongside the
        ``ikpls.sklearn.PLS`` wrapper.
        """
        A = n_components

        def _a(x):
            return np.abs(np.asarray(x))

        # (scikit-learn attribute, the same quantity from each ikpls model)
        sign_free = [
            (
                sk_pls.x_weights_,
                [
                    np_pls_alg_1.W,
                    np_pls_alg_2.W,
                    jax_pls_alg_1.W,
                    jax_pls_alg_2.W,
                    sklearn_pls.x_weights_,
                ],
            ),
            (
                sk_pls.x_loadings_,
                [
                    np_pls_alg_1.P,
                    np_pls_alg_2.P,
                    jax_pls_alg_1.P,
                    jax_pls_alg_2.P,
                    sklearn_pls.x_loadings_,
                ],
            ),
            (
                sk_pls.y_loadings_,
                [
                    np_pls_alg_1.Q,
                    np_pls_alg_2.Q,
                    jax_pls_alg_1.Q,
                    jax_pls_alg_2.Q,
                    sklearn_pls.y_loadings_,
                ],
            ),
            (
                sk_pls.y_weights_,
                [
                    np_pls_alg_1.C,
                    np_pls_alg_2.C,
                    jax_pls_alg_1.C,
                    jax_pls_alg_2.C,
                    sklearn_pls.y_weights_,
                ],
            ),
            (
                sk_pls.x_rotations_,
                [
                    np_pls_alg_1.R,
                    np_pls_alg_2.R,
                    jax_pls_alg_1.R,
                    jax_pls_alg_2.R,
                    sklearn_pls.x_rotations_,
                ],
            ),
            (
                sk_pls.y_rotations_,
                [
                    np_pls_alg_1.R_Y[A],
                    np_pls_alg_2.R_Y[A],
                    jax_pls_alg_1.R_Y[A],
                    jax_pls_alg_2.R_Y[A],
                    sklearn_pls.y_rotations_,
                ],
            ),
        ]
        for sk_attr, ikpls_attrs in sign_free:
            for attr in ikpls_attrs:
                assert_allclose(_a(attr), _a(sk_attr), atol=atol, rtol=rtol)

        # The wrapper follows scikit-learn's PLSRegression convention exactly:
        # coef_ and intercept_ (the Y-mean) match sk_pls directly. (Both predict by
        # effectively centering X, so this affine map is compared as-is.) Unlike the
        # sign-ambiguous weights/loadings/rotations above -- which differ at the
        # NIPALS-vs-Kernel-PLS iterative level -- the regression map is uniquely
        # determined and agrees to near machine precision, so it is checked at a
        # much tighter tolerance (map_atol/map_rtol) that a real coef_/prediction
        # regression could not slip through.
        assert_allclose(sklearn_pls.coef_, sk_pls.coef_, atol=map_atol, rtol=map_rtol)
        M = np.asarray(sk_pls.coef_).shape[0]
        assert_allclose(
            np.asarray(sklearn_pls.intercept_).reshape(M),
            np.asarray(sk_pls.intercept_).reshape(M),
            atol=map_atol,
            rtol=map_rtol,
        )
        # Every implementation's A-component predictions must match scikit-learn's.
        sk_pred = np.asarray(sk_pls.predict(X)).reshape(X.shape[0], M)
        ikpls_preds = [
            np.asarray(np_pls_alg_1.predict(X, n_components=A)),
            np.asarray(np_pls_alg_2.predict(X, n_components=A)),
            np.asarray(jax_pls_alg_1.predict(X, n_components=A)),
            np.asarray(jax_pls_alg_2.predict(X, n_components=A)),
            np.asarray(sklearn_pls.predict(X)),
        ]
        for pred in ikpls_preds:
            assert_allclose(
                pred.reshape(X.shape[0], M), sk_pred, atol=map_atol, rtol=map_rtol
            )

    def test_sanity_check_pls_regression(self) -> None:
        """
        Description
        -----------
        Taken from SkLearn's test suite and modified to include own algorithms. Test
        the PLS regression algorithm with a sanity check.

        This method performs a sanity check on the PLS regression algorithm. It loads
        the Linnerud dataset, fits the PLS regression models using various algorithms,
        and checks for equality between implemenetations' regression matrices,
        predictions, and for PLS properties. It also compares the results to expected
        values.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        d = load_linnerud()
        X = d.data  # Shape = (20,3)
        Y = d.target  # Shape = (20,3)
        n_components = X.shape[1]  # 3
        (
            sk_pls,
            sk_B,
            np_pls_alg_1,
            np_pls_alg_2,
            jax_pls_alg_1,
            jax_pls_alg_2,
            sklearn_pls,
        ) = self.fit_models(
            X=X, Y=Y, n_components=n_components, return_sklearn_pls=True
        )

        self.check_cpu_gpu_equality(
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
        )

        # Check for orthogonal X weights.
        self.assert_matrix_orthogonal(sk_pls.x_weights_, atol=1e-8, rtol=0)
        self.assert_matrix_orthogonal(np_pls_alg_1.W, atol=1e-8, rtol=0)
        self.assert_matrix_orthogonal(np_pls_alg_2.W, atol=1e-8, rtol=0)
        self.assert_matrix_orthogonal(jax_pls_alg_1.W, atol=1e-8, rtol=0)
        self.assert_matrix_orthogonal(jax_pls_alg_2.W, atol=1e-8, rtol=0)

        # Check for orthogonal X scores - not computed by Algorithm #2.
        self.assert_matrix_orthogonal(sk_pls.x_scores_, atol=1e-8, rtol=0)
        self.assert_matrix_orthogonal(np_pls_alg_1.T, atol=1e-8, rtol=0)
        self.assert_matrix_orthogonal(jax_pls_alg_1.T, atol=1e-8, rtol=0)

        # Check invariants.
        self.check_equality_properties(
            np_pls_alg_1=np_pls_alg_1,
            jax_pls_alg_1=jax_pls_alg_1,
            X=X,
            atol=1e-8,
            rtol=1e-5,
        )

        expected_x_weights = np.array(
            [
                [-0.61330704, -0.00443647, 0.78983213],
                [-0.74697144, -0.32172099, -0.58183269],
                [-0.25668686, 0.94682413, -0.19399983],
            ]
        )

        expected_x_loadings = np.array(
            [
                [-0.61470416, -0.24574278, 0.78983213],
                [-0.65625755, -0.14396183, -0.58183269],
                [-0.51733059, 1.00609417, -0.19399983],
            ]
        )

        expected_y_loadings = np.array(
            [
                [+0.32456184, 0.29892183, 0.20316322],
                [+0.42439636, 0.61970543, 0.19320542],
                [-0.13143144, -0.26348971, -0.17092916],
            ]
        )

        # In scikit-learn's PLSRegression (and Improved Kernel PLS) the Y-weights
        # equal the Y-loadings, so the expected Y-weights are the same array. Our
        # ``C`` (== ``Q``) reproduces them, matching sklearn's ``y_weights_``.
        expected_y_weights = expected_y_loadings

        # Check for expected X weights
        assert_allclose(
            np.abs(sk_pls.x_weights_), np.abs(expected_x_weights), atol=1e-8, rtol=0
        )
        assert_allclose(
            np.abs(np_pls_alg_1.W), np.abs(expected_x_weights), atol=2e-6, rtol=0
        )
        assert_allclose(
            np.abs(np_pls_alg_2.W), np.abs(expected_x_weights), atol=2e-6, rtol=0
        )
        assert_allclose(
            np.abs(jax_pls_alg_1.W), np.abs(expected_x_weights), atol=2e-6, rtol=0
        )
        assert_allclose(
            np.abs(jax_pls_alg_2.W), np.abs(expected_x_weights), atol=2e-6, rtol=0
        )

        # Check for expected X loadings
        assert_allclose(
            np.abs(sk_pls.x_loadings_), np.abs(expected_x_loadings), atol=1e-8, rtol=0
        )
        assert_allclose(
            np.abs(np_pls_alg_1.P), np.abs(expected_x_loadings), atol=2e-6, rtol=0
        )
        assert_allclose(
            np.abs(np_pls_alg_2.P), np.abs(expected_x_loadings), atol=2e-6, rtol=0
        )
        assert_allclose(
            np.abs(jax_pls_alg_1.P), np.abs(expected_x_loadings), atol=2e-6, rtol=0
        )
        assert_allclose(
            np.abs(jax_pls_alg_2.P), np.abs(expected_x_loadings), atol=2e-6, rtol=0
        )

        # Check for expected Y loadings
        assert_allclose(
            np.abs(sk_pls.y_loadings_), np.abs(expected_y_loadings), atol=1e-8, rtol=0
        )
        assert_allclose(
            np.abs(np_pls_alg_1.Q), np.abs(expected_y_loadings), atol=2e-6, rtol=0
        )
        assert_allclose(
            np.abs(np_pls_alg_2.Q), np.abs(expected_y_loadings), atol=2e-6, rtol=0
        )
        assert_allclose(
            np.abs(jax_pls_alg_1.Q), np.abs(expected_y_loadings), atol=2e-6, rtol=0
        )
        assert_allclose(
            np.abs(jax_pls_alg_2.Q), np.abs(expected_y_loadings), atol=2e-6, rtol=0
        )

        # Check for expected Y weights (C). sklearn's PLSRegression exposes
        # y_weights_ == y_loadings_; our C (== Q) matches both.
        assert_allclose(
            np.abs(sk_pls.y_weights_), np.abs(expected_y_weights), atol=1e-8, rtol=0
        )
        assert_allclose(
            np.abs(np_pls_alg_1.C), np.abs(expected_y_weights), atol=2e-6, rtol=0
        )
        assert_allclose(
            np.abs(np_pls_alg_2.C), np.abs(expected_y_weights), atol=2e-6, rtol=0
        )
        assert_allclose(
            np.abs(np.asarray(jax_pls_alg_1.C)),
            np.abs(expected_y_weights),
            atol=2e-6,
            rtol=0,
        )
        assert_allclose(
            np.abs(np.asarray(jax_pls_alg_2.C)),
            np.abs(expected_y_weights),
            atol=2e-6,
            rtol=0,
        )

        # Check that sign flip is consistent and exact across loadings and weights
        sk_x_loadings_sign_flip = np.sign(sk_pls.x_loadings_ / expected_x_loadings)
        sk_x_weights_sign_flip = np.sign(sk_pls.x_weights_ / expected_x_weights)
        sk_y_loadings_sign_flip = np.sign(sk_pls.y_loadings_ / expected_y_loadings)
        sk_y_weights_sign_flip = np.sign(sk_pls.y_weights_ / expected_y_weights)
        assert_allclose(sk_x_loadings_sign_flip, sk_x_weights_sign_flip, atol=0, rtol=0)
        assert_allclose(
            sk_x_loadings_sign_flip, sk_y_loadings_sign_flip, atol=0, rtol=0
        )
        assert_allclose(sk_y_loadings_sign_flip, sk_y_weights_sign_flip, atol=0, rtol=0)

        np_alg_1_x_loadings_sign_flip = np.sign(np_pls_alg_1.P / expected_x_loadings)
        np_alg_1_x_weights_sign_flip = np.sign(np_pls_alg_1.W / expected_x_weights)
        np_alg_1_y_loadings_sign_flip = np.sign(np_pls_alg_1.Q / expected_y_loadings)
        np_alg_1_y_weights_sign_flip = np.sign(np_pls_alg_1.C / expected_y_weights)
        assert_allclose(
            np_alg_1_x_loadings_sign_flip, np_alg_1_x_weights_sign_flip, atol=0, rtol=0
        )
        assert_allclose(
            np_alg_1_x_loadings_sign_flip, np_alg_1_y_loadings_sign_flip, atol=0, rtol=0
        )
        assert_allclose(
            np_alg_1_y_loadings_sign_flip, np_alg_1_y_weights_sign_flip, atol=0, rtol=0
        )

        np_alg_2_x_loadings_sign_flip = np.sign(np_pls_alg_2.P / expected_x_loadings)
        np_alg_2_x_weights_sign_flip = np.sign(np_pls_alg_2.W / expected_x_weights)
        np_alg_2_y_loadings_sign_flip = np.sign(np_pls_alg_2.Q / expected_y_loadings)
        np_alg_2_y_weights_sign_flip = np.sign(np_pls_alg_2.C / expected_y_weights)
        assert_allclose(
            np_alg_2_x_loadings_sign_flip, np_alg_2_x_weights_sign_flip, atol=0, rtol=0
        )
        assert_allclose(
            np_alg_2_x_loadings_sign_flip, np_alg_2_y_loadings_sign_flip, atol=0, rtol=0
        )
        assert_allclose(
            np_alg_2_y_loadings_sign_flip, np_alg_2_y_weights_sign_flip, atol=0, rtol=0
        )

        jax_alg_1_x_loadings_sign_flip = np.sign(jax_pls_alg_1.P / expected_x_loadings)
        jax_alg_1_x_weights_sign_flip = np.sign(jax_pls_alg_1.W / expected_x_weights)
        jax_alg_1_y_loadings_sign_flip = np.sign(jax_pls_alg_1.Q / expected_y_loadings)
        jax_alg_1_y_weights_sign_flip = np.sign(
            np.asarray(jax_pls_alg_1.C) / expected_y_weights
        )
        assert_allclose(
            jax_alg_1_x_loadings_sign_flip,
            jax_alg_1_x_weights_sign_flip,
            atol=0,
            rtol=0,
        )
        assert_allclose(
            jax_alg_1_x_loadings_sign_flip,
            jax_alg_1_y_loadings_sign_flip,
            atol=0,
            rtol=0,
        )
        assert_allclose(
            jax_alg_1_y_loadings_sign_flip,
            jax_alg_1_y_weights_sign_flip,
            atol=0,
            rtol=0,
        )

        jax_alg_2_x_loadings_sign_flip = np.sign(jax_pls_alg_2.P / expected_x_loadings)
        jax_alg_2_x_weights_sign_flip = np.sign(jax_pls_alg_2.W / expected_x_weights)
        jax_alg_2_y_loadings_sign_flip = np.sign(jax_pls_alg_2.Q / expected_y_loadings)
        jax_alg_2_y_weights_sign_flip = np.sign(
            np.asarray(jax_pls_alg_2.C) / expected_y_weights
        )
        assert_allclose(
            jax_alg_2_x_loadings_sign_flip,
            jax_alg_2_x_weights_sign_flip,
            atol=0,
            rtol=0,
        )
        assert_allclose(
            jax_alg_2_x_loadings_sign_flip,
            jax_alg_2_y_loadings_sign_flip,
            atol=0,
            rtol=0,
        )
        assert_allclose(
            jax_alg_2_y_loadings_sign_flip,
            jax_alg_2_y_weights_sign_flip,
            atol=0,
            rtol=0,
        )

        # Compare weights/loadings/rotations/coef/intercept and predictions of the
        # NumPy, JAX and scikit-learn-wrapper implementations against scikit-learn's
        # NIPALS PLSRegression fitted on the same data.
        self.check_attributes_vs_sklearn(
            X,
            sk_pls,
            np_pls_alg_1,
            np_pls_alg_2,
            jax_pls_alg_1,
            jax_pls_alg_2,
            sklearn_pls,
            n_components,
            atol=1e-5,
            rtol=1e-5,
        )

    def test_sanity_check_pls_regression_constant_column_Y(
        self,
    ) -> (
        None
    ):  # Taken from SkLearn's test suite and modified to include own algorithms.
        """
        Description
        -----------

        Test the PLS regression algorithm with a sanity check and a constant column in
        Y.

        This method performs a sanity check on the PLS regression algorithm using a
        dataset that includes a constant column in the target (Y) data. It loads the
        Linnerud dataset, sets the first column of Y to a constant, and fits the PLS
        regression models using various algorithms. The test checks for equality
        between implemenetations' regression matrices, predictions, and for PLS
        properties. It also compares the results to expected values.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """

        d = load_linnerud()
        X = d.data  # Shape = (20,3)
        Y = d.target  # Shape = (20,3)
        Y[:, 0] = 1  # Set the first column to a constant
        n_components = X.shape[1]  # 3
        (
            sk_pls,
            _sk_B,
            np_pls_alg_1,
            np_pls_alg_2,
            jax_pls_alg_1,
            jax_pls_alg_2,
            sklearn_pls,
        ) = self.fit_models(
            X=X, Y=Y, n_components=n_components, return_sklearn_pls=True
        )

        self.check_cpu_gpu_equality(
            np_pls_alg_1=np_pls_alg_1,
            np_pls_alg_2=np_pls_alg_2,
            jax_pls_alg_1=jax_pls_alg_1,
            jax_pls_alg_2=jax_pls_alg_2,
        )

        expected_x_weights = np.array(
            [
                [-0.6273573, 0.007081799, 0.7786994],
                [-0.7493417, -0.277612681, -0.6011807],
                [-0.2119194, 0.960666981, -0.1794690],
            ]
        )

        expected_x_loadings = np.array(
            [
                [-0.6273512, -0.22464538, 0.7786994],
                [-0.6643156, -0.09871193, -0.6011807],
                [-0.5125877, 1.01407380, -0.1794690],
            ]
        )

        expected_y_loadings = np.array(
            [
                [0.0000000, 0.0000000, 0.0000000],
                [0.4357300, 0.5828479, 0.2174802],
                [-0.1353739, -0.2486423, -0.1810386],
            ]
        )

        # Check for expected X weights
        assert_allclose(
            np.abs(sk_pls.x_weights_), np.abs(expected_x_weights), atol=5e-8, rtol=0
        )
        assert_allclose(
            np.abs(np_pls_alg_1.W), np.abs(expected_x_weights), atol=3e-6, rtol=0
        )
        assert_allclose(
            np.abs(np_pls_alg_2.W), np.abs(expected_x_weights), atol=3e-6, rtol=0
        )
        assert_allclose(
            np.abs(jax_pls_alg_1.W), np.abs(expected_x_weights), atol=3e-6, rtol=0
        )
        assert_allclose(
            np.abs(jax_pls_alg_2.W), np.abs(expected_x_weights), atol=3e-6, rtol=0
        )

        # Check for expected X loadings
        assert_allclose(
            np.abs(sk_pls.x_loadings_), np.abs(expected_x_loadings), atol=5e-8, rtol=0
        )
        assert_allclose(
            np.abs(np_pls_alg_1.P), np.abs(expected_x_loadings), atol=3e-6, rtol=0
        )
        assert_allclose(
            np.abs(np_pls_alg_2.P), np.abs(expected_x_loadings), atol=3e-6, rtol=0
        )
        assert_allclose(
            np.abs(jax_pls_alg_1.P), np.abs(expected_x_loadings), atol=3e-6, rtol=0
        )
        assert_allclose(
            np.abs(jax_pls_alg_2.P), np.abs(expected_x_loadings), atol=3e-6, rtol=0
        )

        # Check for expected Y loadings
        assert_allclose(
            np.abs(sk_pls.y_loadings_), np.abs(expected_y_loadings), atol=5e-8, rtol=0
        )
        assert_allclose(
            np.abs(np_pls_alg_1.Q), np.abs(expected_y_loadings), atol=3e-6, rtol=0
        )
        assert_allclose(
            np.abs(np_pls_alg_2.Q), np.abs(expected_y_loadings), atol=3e-6, rtol=0
        )
        assert_allclose(
            np.abs(jax_pls_alg_1.Q), np.abs(expected_y_loadings), atol=3e-6, rtol=0
        )
        assert_allclose(
            np.abs(jax_pls_alg_2.Q), np.abs(expected_y_loadings), atol=3e-6, rtol=0
        )

        # Check for expected Y weights (C == Q; sklearn y_weights_ == y_loadings_).
        # The constant Y column yields an all-zero first weight column, as for Q.
        expected_y_weights = expected_y_loadings
        assert_allclose(
            np.abs(sk_pls.y_weights_), np.abs(expected_y_weights), atol=5e-8, rtol=0
        )
        assert_allclose(
            np.abs(np_pls_alg_1.C), np.abs(expected_y_weights), atol=3e-6, rtol=0
        )
        assert_allclose(
            np.abs(np_pls_alg_2.C), np.abs(expected_y_weights), atol=3e-6, rtol=0
        )
        assert_allclose(
            np.abs(np.asarray(jax_pls_alg_1.C)),
            np.abs(expected_y_weights),
            atol=3e-6,
            rtol=0,
        )
        assert_allclose(
            np.abs(np.asarray(jax_pls_alg_2.C)),
            np.abs(expected_y_weights),
            atol=3e-6,
            rtol=0,
        )

        # Check for orthogonal X weights.
        self.assert_matrix_orthogonal(sk_pls.x_weights_, atol=1e-8, rtol=0)
        self.assert_matrix_orthogonal(np_pls_alg_1.W, atol=1e-8, rtol=0)
        self.assert_matrix_orthogonal(np_pls_alg_2.W, atol=1e-8, rtol=0)
        self.assert_matrix_orthogonal(jax_pls_alg_1.W, atol=1e-8, rtol=0)
        self.assert_matrix_orthogonal(jax_pls_alg_2.W, atol=1e-8, rtol=0)

        # Check for orthogonal X scores - not computed by Algorithm #2.
        self.assert_matrix_orthogonal(sk_pls.x_scores_, atol=1e-8, rtol=0)
        self.assert_matrix_orthogonal(np_pls_alg_1.T, atol=1e-8, rtol=0)
        self.assert_matrix_orthogonal(jax_pls_alg_1.T, atol=1e-8, rtol=0)

        # Check that sign flip is consistent and exact across loadings and weights.
        # Ignore the first column of Y which will be a column of zeros (due to mean
        # centering of its constant value).
        sk_x_loadings_sign_flip = np.sign(sk_pls.x_loadings_ / expected_x_loadings)
        sk_x_weights_sign_flip = np.sign(sk_pls.x_weights_ / expected_x_weights)
        sk_y_loadings_sign_flip = np.sign(
            sk_pls.y_loadings_[1:] / expected_y_loadings[1:]
        )
        sk_y_weights_sign_flip = np.sign(sk_pls.y_weights_[1:] / expected_y_weights[1:])
        assert_allclose(sk_x_loadings_sign_flip, sk_x_weights_sign_flip, atol=0, rtol=0)
        assert_allclose(
            sk_x_loadings_sign_flip[1:], sk_y_loadings_sign_flip, atol=0, rtol=0
        )
        assert_allclose(sk_y_loadings_sign_flip, sk_y_weights_sign_flip, atol=0, rtol=0)

        np_alg_1_x_loadings_sign_flip = np.sign(np_pls_alg_1.P / expected_x_loadings)
        np_alg_1_x_weights_sign_flip = np.sign(np_pls_alg_1.W / expected_x_weights)
        np_alg_1_y_loadings_sign_flip = np.sign(
            np_pls_alg_1.Q[1:] / expected_y_loadings[1:]
        )
        np_alg_1_y_weights_sign_flip = np.sign(
            np_pls_alg_1.C[1:] / expected_y_weights[1:]
        )
        assert_allclose(
            np_alg_1_x_loadings_sign_flip, np_alg_1_x_weights_sign_flip, atol=0, rtol=0
        )
        assert_allclose(
            np_alg_1_x_loadings_sign_flip[1:],
            np_alg_1_y_loadings_sign_flip,
            atol=0,
            rtol=0,
        )
        assert_allclose(
            np_alg_1_y_loadings_sign_flip,
            np_alg_1_y_weights_sign_flip,
            atol=0,
            rtol=0,
        )

        np_alg_2_x_loadings_sign_flip = np.sign(np_pls_alg_2.P / expected_x_loadings)
        np_alg_2_x_weights_sign_flip = np.sign(np_pls_alg_2.W / expected_x_weights)
        np_alg_2_y_loadings_sign_flip = np.sign(
            np_pls_alg_2.Q[1:] / expected_y_loadings[1:]
        )
        np_alg_2_y_weights_sign_flip = np.sign(
            np_pls_alg_2.C[1:] / expected_y_weights[1:]
        )
        assert_allclose(
            np_alg_2_x_loadings_sign_flip, np_alg_2_x_weights_sign_flip, atol=0, rtol=0
        )
        assert_allclose(
            np_alg_2_x_loadings_sign_flip[1:],
            np_alg_2_y_loadings_sign_flip,
            atol=0,
            rtol=0,
        )
        assert_allclose(
            np_alg_2_y_loadings_sign_flip,
            np_alg_2_y_weights_sign_flip,
            atol=0,
            rtol=0,
        )

        jax_alg_1_x_loadings_sign_flip = np.sign(jax_pls_alg_1.P / expected_x_loadings)
        jax_alg_1_x_weights_sign_flip = np.sign(jax_pls_alg_1.W / expected_x_weights)
        jax_alg_1_y_loadings_sign_flip = np.sign(
            jax_pls_alg_1.Q[1:] / expected_y_loadings[1:]
        )
        jax_alg_1_y_weights_sign_flip = np.sign(
            np.asarray(jax_pls_alg_1.C)[1:] / expected_y_weights[1:]
        )
        assert_allclose(
            jax_alg_1_x_loadings_sign_flip,
            jax_alg_1_x_weights_sign_flip,
            atol=0,
            rtol=0,
        )
        assert_allclose(
            jax_alg_1_x_loadings_sign_flip[1:],
            jax_alg_1_y_loadings_sign_flip,
            atol=0,
            rtol=0,
        )
        assert_allclose(
            jax_alg_1_y_loadings_sign_flip,
            jax_alg_1_y_weights_sign_flip,
            atol=0,
            rtol=0,
        )

        jax_alg_2_x_loadings_sign_flip = np.sign(jax_pls_alg_2.P / expected_x_loadings)
        jax_alg_2_x_weights_sign_flip = np.sign(jax_pls_alg_2.W / expected_x_weights)
        jax_alg_2_y_loadings_sign_flip = np.sign(
            jax_pls_alg_2.Q[1:] / expected_y_loadings[1:]
        )
        jax_alg_2_y_weights_sign_flip = np.sign(
            np.asarray(jax_pls_alg_2.C)[1:] / expected_y_weights[1:]
        )
        assert_allclose(
            jax_alg_2_x_loadings_sign_flip,
            jax_alg_2_x_weights_sign_flip,
            atol=0,
            rtol=0,
        )
        assert_allclose(
            jax_alg_2_x_loadings_sign_flip[1:],
            jax_alg_2_y_loadings_sign_flip,
            atol=0,
            rtol=0,
        )
        assert_allclose(
            jax_alg_2_y_loadings_sign_flip,
            jax_alg_2_y_weights_sign_flip,
            atol=0,
            rtol=0,
        )

        # Compare weights/loadings/rotations/coef/intercept and predictions of the
        # NumPy, JAX and scikit-learn-wrapper implementations against scikit-learn's
        # NIPALS PLSRegression fitted on the same data.
        # Looser sign-free tolerance than the regular sanity check: the constant Y
        # column makes the Y-rotations a pseudo-inverse of a rank-deficient matrix,
        # so IKPLS and scikit-learn's NIPALS differ by ~2e-5 there (weights/loadings/
        # rotations only). coef_/intercept_/predictions still use the tight default
        # map tolerance below, as they remain unique and agree near machine epsilon.
        self.check_attributes_vs_sklearn(
            X,
            sk_pls,
            np_pls_alg_1,
            np_pls_alg_2,
            jax_pls_alg_1,
            jax_pls_alg_2,
            sklearn_pls,
            n_components,
            atol=1e-4,
            rtol=1e-4,
        )

    def _helper_check_pls_constant_y(
        self,
        pls_model: Union[SkPLS, NpPLS, JAX_Alg_1, JAX_Alg_2, FastCVPLS, JaxFastCVPLS],
        X: npt.NDArray,
        Y: npt.NDArray,
        n_components: int,
        folds: Optional[npt.NDArray] = None,
    ) -> None:
        """
        Description
        -----------
        Check that every call to PLS fit correctly raises a warning when Y is constant.

        This method checks that every call to the PLS fit method raises a warning when
        the target data (Y) is constant. It fits the PLS regression models using
        various algorithms and checks for warnings related to weights being close to
        zero.

        Parameters
        ----------
        pls_model : Union[SkPLS, NpPLS, JAX_Alg_1, JAX_Alg_2, FastCVPLS, JaxFastCVPLS]
            The PLS regression model to test.
        X : numpy.ndarray
            The predictor variables.
        Y : numpy.ndarray
            The target variables.
        n_components : int
            The number of components to extract.

        Returns
        -------
        None
        """
        if isinstance(pls_model, SkPLS):
            msg = "y residual is constant at iteration"
            with pytest.warns(UserWarning, match=msg) as record:
                for _ in range(2):
                    pls_model.fit(X=X, y=Y)
                    assert_allclose(pls_model.x_rotations_, 0)
                assert len(record) == 2

        elif isinstance(pls_model, FastCVPLS):
            msg = "X weight is close to zero."
            with pytest.warns(UserWarning, match=msg) as record:
                pls_model.cross_validate(
                    X=X,
                    Y=Y,
                    A=n_components,
                    folds=folds,
                    metric_function=lambda x, y: 0,
                    n_jobs=1,
                )
                assert len(record) == 2
        elif isinstance(pls_model, JaxFastCVPLS):
            # The JAX implementations emit no "weight close to zero" underflow warning
            # (it relied on an ordered io_callback that was removed -- the JAX fit is
            # warning-free for vmap-safety and fast execution). We only assert that the
            # constant-Y cross-validation completes without raising. Components past the
            # underflow point are numerically unreliable -- their loadings and regression
            # coefficients can be NaN and/or very large (divisions by a near-zero score
            # norm, with inf/NaN then propagating) -- but the computation does not raise.
            pls_model.cross_validate(
                X=X,
                Y=Y,
                A=n_components,
                folds=folds,
                metric_function=self.jax_rmse_per_component,
                show_progress=False,
            )
        elif isinstance(pls_model, (JAX_Alg_1, JAX_Alg_2)):
            # The JAX fit emits no underflow warning, but it still tracks
            # `max_stable_components` on-device (computed without a host callback). For
            # constant Y the residual underflows immediately, so fewer than `A`
            # components are numerically stable.
            for _ in range(2):
                with warnings.catch_warnings(record=True) as record:
                    warnings.simplefilter("always")
                    pls_model.fit(X=X, Y=Y, A=n_components)
                # The "weight close to zero" underflow warning must NOT be emitted by
                # the JAX fit (other incidental numerical warnings are allowed).
                assert not any(
                    "X weight is close to zero" in str(w.message) for w in record
                )
                assert pls_model.A > pls_model.max_stable_components
        elif isinstance(pls_model, NpPLS):
            msg = "X weight is close to zero."
            with pytest.warns(UserWarning, match=msg) as record:
                for _ in range(2):
                    pls_model.fit(X=X, Y=Y, A=n_components)
                    assert_allclose(pls_model.R, 0)
                    assert pls_model.A > pls_model.max_stable_components
                assert len(record) >= 2
        else:
            raise ValueError("Invalid PLS model.")

    def check_pls_constant_y(
        self, X: npt.NDArray, Y: npt.NDArray
    ) -> (
        None
    ):  # Taken from SkLearn's test suite and modified to include own algorithms.
        """
        Description
        -----------
        Check PLS regression behavior when Y is constant.

        This method checks the behavior of PLS regression when the target data (Y) is
        constant. It first pre-processes the input data by centering and scaling it.
        Then, it fits PLS regression models using different algorithms, including the
        sklearn, NumPy-based, and JAX-based implementations. It checks for warnings
        related weights being close to zero during the fitting process.

        Parameters
        ----------
        X : numpy.ndarray
            The predictor variables.
        Y : numpy.ndarray
            The target variables.

        Returns
        -------
        None

        Raises
        ------
        AssertionError
            If the warnings for weights being close to zero are not raised for all
            implementations.
        """
        n_components = 2
        sk_pls = SkPLS(n_components=n_components)  # Do not rescale again.
        np_pls_alg_1 = NpPLS(algorithm=1)
        np_pls_alg_2 = NpPLS(algorithm=2)
        jax_pls_alg_1 = JAX_Alg_1(verbose=True)
        jax_pls_alg_2 = JAX_Alg_2(verbose=True)
        fast_cv_alg_1 = FastCVPLS(algorithm=1)
        fast_cv_alg_2 = FastCVPLS(algorithm=2)
        jax_fast_cv_alg_1 = JaxFastCVPLS(algorithm=1)
        jax_fast_cv_alg_2 = JaxFastCVPLS(algorithm=2)
        folds = np.zeros(shape=(X.shape[0],), dtype=int)
        folds[: X.shape[0] // 2] = 1

        self._helper_check_pls_constant_y(
            pls_model=sk_pls, X=X, Y=Y, n_components=n_components
        )
        self._helper_check_pls_constant_y(
            pls_model=np_pls_alg_1, X=X, Y=Y, n_components=n_components
        )
        self._helper_check_pls_constant_y(
            pls_model=np_pls_alg_2, X=X, Y=Y, n_components=n_components
        )
        self._helper_check_pls_constant_y(
            pls_model=jax_pls_alg_1, X=X, Y=Y, n_components=n_components
        )
        self._helper_check_pls_constant_y(
            pls_model=jax_pls_alg_2, X=X, Y=Y, n_components=n_components
        )
        self._helper_check_pls_constant_y(
            pls_model=fast_cv_alg_1,
            X=X,
            Y=Y,
            n_components=n_components,
            folds=folds,
        )
        self._helper_check_pls_constant_y(
            pls_model=fast_cv_alg_2,
            X=X,
            Y=Y,
            n_components=n_components,
            folds=folds,
        )
        self._helper_check_pls_constant_y(
            pls_model=jax_fast_cv_alg_1,
            X=X,
            Y=Y,
            n_components=n_components,
            folds=folds,
        )
        self._helper_check_pls_constant_y(
            pls_model=jax_fast_cv_alg_2,
            X=X,
            Y=Y,
            n_components=n_components,
            folds=folds,
        )

    def test_pls_1_constant_y(self):
        """
        Description
        -----------
        Test PLS regression when Y is constant with single target variable.

        This test generates random predictor variables (X) and a target variable (Y)
        where Y is a constant array with a single column. It ensures that Y has only
        one column and calls the 'check_pls_constant_y' method to validate the behavior
        of PLS regression in this scenario.

        Returns
        -------
        None
        """
        rng = np.random.RandomState(42)
        X = rng.rand(100, 3)
        Y = np.zeros(shape=(100, 1))
        assert Y.shape[1] == 1
        self.check_pls_constant_y(X, Y)

    def test_pls_2_m_less_k_constant_y(self):
        """
        Description
        -----------
        Test PLS regression when Y is constant with m < k target variables.

        This test generates random predictor variables (X) and a target variable (Y)
        where Y is a constant array with fewer columns (m) than the number of columns
        in X (k). It ensures that Y has more than one column but less than the number
        of columns in X and calls the 'check_pls_constant_y' method to validate the
        behavior of PLS regression in this scenario.

        Returns
        -------
        None
        """
        rng = np.random.RandomState(42)
        X = rng.rand(100, 3)
        Y = np.zeros(shape=(100, 2))
        assert Y.shape[1] > 1
        assert Y.shape[1] < X.shape[1]
        self.check_pls_constant_y(X, Y)

    def test_pls_2_m_eq_k_constant_y(self):
        """
        Description
        -----------
        Test PLS regression when Y is constant with m = k target variables.

        This test generates random predictor variables (X) and a target variable (Y)
        where Y is a constant array with the same number of columns (m) as the number
        of columns in X (k). It ensures that Y has more than one column and the same
        number of columns as X, and calls the 'check_pls_constant_y' method to validate
        the behavior of PLS regression in this scenario.

        Returns
        -------
        None
        """
        rng = np.random.RandomState(42)
        X = rng.rand(100, 3)
        Y = np.zeros(shape=(100, 3))
        assert Y.shape[1] > 1
        assert Y.shape[1] == X.shape[1]
        self.check_pls_constant_y(X, Y)

    def test_pls_2_m_greater_k_constant_y(self):
        """
        Description
        -----------
        Test PLS regression when Y is constant with m > k target variables.

        This test generates random predictor variables (X) and a target variable (Y)
        where Y is a constant array with more columns (M) than the number of columns in
        X (K). It ensures that Y has more than one column and more columns than X, and
        calls the 'check_pls_constant_y' method to validate the behavior of PLS
        regression in this scenario.

        Returns
        -------
        None
        """
        rng = np.random.RandomState(42)
        X = rng.rand(100, 3)
        Y = np.zeros(shape=(100, 4))
        assert Y.shape[1] > 1
        assert Y.shape[1] > X.shape[1]
        self.check_pls_constant_y(X, Y)

    def check_gradient_pls(
        self,
        X: npt.NDArray,
        Y: npt.NDArray,
        num_components: int,
        filter_size: int,
        val_atol: float,
        val_rtol: float,
        grad_atol: float,
        grad_rtol: float,
    ) -> None:
        """
        Description
        -----------
        This method tests the gradient propagation for differentiable JAX PLS. It
        convolves the input spectra with a filter, computes the gradients of the RMSE
        loss with respect to the parameters of the preprocessing filter, and verifies
        the correctness of gradient values and numerical stability.

        Parameters:
        X : numpy.ndarray:
            The input predictor variables.

        Y : numpy.ndarray
            The target variables.

        num_components : int
            The number of PLS components.

        filter_size (int):
            The size of the convolution filter.

        val_atol : float
            Absolute tolerance for value comparisons.

        val_rtol : float
            Relative tolerance for value comparisons.

        grad_atol : float
            Absolute tolerance for gradient comparisons.

        grad_rtol : float
            Relative tolerance for gradient comparisons.

        Returns
        -------
        None

        Raises
        ------
        AssertionError
            If the gradients are not computed, if the gradients are not equal across
            Improved Kernel PLS Algorithm #1 and #2, or if the output values are not
            consistent across all JAX implementations.
        """
        jnp_X = jnp.array(X, dtype=jnp.float64)
        jnp_Y = jnp.array(Y, dtype=jnp.float64)

        pls_alg_1 = JAX_Alg_1(verbose=True)
        pls_alg_2 = JAX_Alg_2(verbose=True)

        uniform_filter = jnp.ones(filter_size) / filter_size

        # Preprocessing convolution filter for which we will obtain the gradients.
        @jax.jit
        def apply_1d_convolution(
            matrix: jnp.ndarray, conv_filter: jnp.ndarray
        ) -> jnp.ndarray:
            convolved_rows = jax.vmap(
                lambda row: jnp.convolve(row, conv_filter, "valid")
            )(matrix)
            return convolved_rows

        # Loss function which we want to minimize.
        @jax.jit
        def rmse(Y_true: jnp.ndarray, Y_pred: jnp.ndarray) -> float:
            e = Y_true - Y_pred
            se = e**2
            mse = jnp.mean(se)
            rmse = jnp.sqrt(mse)
            return rmse

        # Function to differentiate.
        def preprocess_fit_rmse(
            X: jnp.ndarray, Y: jnp.ndarray, pls_alg, A: int
        ) -> Callable[[jnp.ndarray], float]:
            @jax.jit
            def helper(conv_filter):
                filtered_X = apply_1d_convolution(X, conv_filter)
                matrices = pls_alg.stateless_fit(filtered_X, Y, A)
                B = matrices[0]
                Y_pred = pls_alg.stateless_predict(filtered_X, B, A)
                rmse_loss = rmse(Y, Y_pred)
                return jnp.squeeze(rmse_loss)

            return helper

        # Compute values and gradients for algorithm #1
        grad_fun = jax.value_and_grad(
            preprocess_fit_rmse(jnp_X, jnp_Y, pls_alg_1, num_components), argnums=0
        )
        output_val_alg_1, grad_alg_1 = grad_fun(uniform_filter)

        # Compute the gradient and output value for a single number of components
        grad_fun = jax.value_and_grad(
            preprocess_fit_rmse(jnp_X, jnp_Y, pls_alg_2, num_components), argnums=0
        )
        output_val_alg_2, grad_alg_2 = grad_fun(uniform_filter)

        # Check that outputs and gradients of algorithm 1 and 2 are identical
        assert_allclose(
            np.array(grad_alg_1), np.array(grad_alg_2), atol=grad_atol, rtol=grad_rtol
        )
        assert_allclose(
            np.array(output_val_alg_1),
            np.array(output_val_alg_2),
            atol=val_atol,
            rtol=val_rtol,
        )

        # Check that no NaNs are encountered in the gradient
        assert jnp.all(~jnp.isnan(grad_alg_1))
        assert jnp.all(~jnp.isnan(grad_alg_2))

        # Check that the gradient actually flows all the way through
        zeros = jnp.zeros(filter_size, dtype=jnp.float64)
        assert jnp.any(jnp.not_equal(grad_alg_1, zeros))
        assert jnp.any(jnp.not_equal(grad_alg_2, zeros))

    def test_gradient_pls_1(self):
        """
        Description
        -----------
        This test loads input predictor variables and a target variable with a single
        column and calls the 'check_gradient_pls' method to validate the gradient
        propagation for differentiable JAX PLS.

        Returns:
        None
        """
        X = self.load_X()
        Y = self.load_Y(["Protein"])
        num_components = 25
        filter_size = 7
        assert Y.shape[1] == 1
        self.check_gradient_pls(
            X=X,
            Y=Y,
            num_components=num_components,
            filter_size=filter_size,
            val_atol=0,
            val_rtol=1e-5,
            grad_atol=0,
            grad_rtol=1e-5,
        )

    def test_gradient_pls_2_m_less_k(self):
        """
        Description
        -----------
        This test loads input predictor variables and multiple target variables with
        M < K, and calls the 'check_gradient_pls' method to validate the gradient
        propagation for differentiable JAX PLS.

        Returns:
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Rye_Midsummer",
                "Wheat_H1",
                "Wheat_H3",
                "Wheat_H4",
                "Wheat_H5",
                "Wheat_Halland",
                "Wheat_Oland",
                "Wheat_Spelt",
                "Moisture",
                "Protein",
            ]
        )
        num_components = 25
        filter_size = 7
        assert Y.shape[1] > 1

        # The output of the convolution preprocessing is what is actually fed as input
        # to the PLS algorithms.
        assert Y.shape[1] < X.shape[1] - filter_size + 1
        self.check_gradient_pls(
            X=X,
            Y=Y,
            num_components=num_components,
            filter_size=filter_size,
            val_atol=0,
            val_rtol=1e-5,
            grad_atol=0,
            grad_rtol=1e-5,
        )

    def test_gradient_pls_2_m_eq_k(self):
        """
        Description
        -----------
        This test loads input predictor variables and multiple target variables with
        M = K, and calls the 'check_gradient_pls' method to validate the gradient
        propagation for differentiable JAX PLS.

        Returns:
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Rye_Midsummer",
                "Wheat_H1",
                "Wheat_H3",
                "Wheat_H4",
                "Wheat_H5",
                "Wheat_Halland",
                "Wheat_Oland",
                "Wheat_Spelt",
                "Moisture",
                "Protein",
            ]
        )
        filter_size = 7
        X = X[..., : 10 + filter_size - 1]
        num_components = 10
        assert Y.shape[1] > 1

        # The output of the convolution preprocessing is what is actually fed as input
        # to the PLS algorithms.
        assert Y.shape[1] == X.shape[1] - filter_size + 1
        self.check_gradient_pls(
            X=X,
            Y=Y,
            num_components=num_components,
            filter_size=filter_size,
            val_atol=0,
            val_rtol=1e-5,
            grad_atol=0,
            grad_rtol=1e-5,
        )

    def test_gradient_pls_2_m_greater_k(self):
        """
        Description
        -----------
        This test loads input predictor variables and multiple target variables with
        M > K, and calls the 'check_gradient_pls' method to validate the gradient
        propagation for differentiable JAX PLS.

        Returns:
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Rye_Midsummer",
                "Wheat_H1",
                "Wheat_H3",
                "Wheat_H4",
                "Wheat_H5",
                "Wheat_Halland",
                "Wheat_Oland",
                "Wheat_Spelt",
                "Moisture",
                "Protein",
            ]
        )
        filter_size = 7
        X = X[..., : 9 + filter_size - 1]
        num_components = 9
        assert Y.shape[1] > 1

        # The output of the convolution preprocessing is what is actually fed as input
        # to the PLS algorithms.
        assert Y.shape[1] > X.shape[1] - filter_size + 1
        self.check_gradient_pls(
            X=X,
            Y=Y,
            num_components=num_components,
            filter_size=filter_size,
            val_atol=0,
            val_rtol=1e-5,
            grad_atol=0,
            grad_rtol=1e-5,
        )

    def check_cross_val_pls(
        self,
        X: npt.NDArray,
        Y: npt.NDArray,
        splits: npt.NDArray,
        atol: float,
        rtol: float,
    ) -> None:
        """
        Description
        -----------
        This method tests the ability to perform cross-validation to obtain the root
        mean square error (RMSE) and the best number of components for each target
        variable and each split.

        Parameters:
        X : numpy.ndarray
            The input predictor variables.
        Y : numpy.ndarray
            The target variables.
        splits : numpy.ndarray
            Split indices for cross-validation.

        atol : float
            Absolute tolerance for value comparisons.

        rtol : float
            Relative tolerance for value comparisons.

        Returns:
        None

        Raises
        ------
        AssertionError
            If the best number of components found by cross validation with is not
            exactly equal across each different PLS implementation.

            If the output RMSEs for the best number of components are not equal down to
            the specified tolerance across each different PLS implementation.
        """

        try:
            M = Y.shape[1]
        except IndexError:
            M = 1

        n_components = X.shape[1]

        sk_pls = SkPLS(n_components=n_components)
        # scikit-learn's PLSRegression scales with ddof=1; the repo default is now
        # ddof=0, so pin ddof=1 on the ikpls models compared against SkPLS here.
        jax_pls_alg_1 = JAX_Alg_1(verbose=True, ddof=1)
        jax_pls_alg_2 = JAX_Alg_2(verbose=True, ddof=1)

        jnp_splits = jnp.array(splits)

        # Calibrate SkPLS
        sk_results = cross_validate(
            sk_pls, X, Y, cv=self.cv_splitter(splits), return_estimator=True, n_jobs=-1
        )
        sk_models = sk_results["estimator"]

        # Extract regression matrices for SkPLS for all possible number of components
        # and make a prediction with the regression matrices at all possible number of
        # components.
        sk_Bs = np.empty((len(sk_models), n_components, X.shape[1], M))
        sk_preds = np.empty((len(sk_models), n_components, X.shape[0], M))
        for i, sk_model in enumerate(sk_models):
            for j in range(sk_Bs.shape[1]):
                sk_B_at_component_j = np.dot(
                    sk_model.x_rotations_[..., : j + 1],
                    sk_model.y_loadings_[..., : j + 1].T,
                )
                sk_Bs[i, j] = sk_B_at_component_j
            sk_pred = (X - sk_model._x_mean) / sk_model._x_std @ (
                sk_Bs[i] * sk_model._y_std
            ) + sk_model._y_mean
            sk_preds[i] = sk_pred

            # Sanity check. SkPLS also uses the maximum number of components in its
            # predict method.
            assert_allclose(
                sk_pred[-1],
                sk_models[i].predict(X).reshape(X.shape[0], M),
                atol=0,
                rtol=1e-7,
            )

        # Compute RMSE on the validation predictions
        sk_pls_rmses = np.empty((len(sk_models), n_components, M))
        for i in range(len(sk_models)):
            val_idxs = val_idxs = np.nonzero(splits == i)[0]
            Y_true = Y[val_idxs]
            Y_pred = sk_preds[i, :, val_idxs, ...].swapaxes(0, 1)
            val_rmses = self.rmse_per_component(Y_true, Y_pred)
            sk_pls_rmses[i] = val_rmses

        # Calibrate the scikit-learn-conformant wrapper the SAME way as SkPLS: drive
        # it through scikit-learn's cross_validate, then per fold obtain predictions
        # at every number of components via predict_all_components (the (A, N, M)
        # escape hatch) and compute RMSE-per-component. ddof=1 to match SkPLS;
        # center/scale default True, matching SkPLS's always-center + scale=True.
        sklearn_pls = SklearnPLS(n_components=n_components, algorithm=1, ddof=1)
        sklearn_results = cross_validate(
            sklearn_pls,
            X,
            Y,
            cv=self.cv_splitter(splits),
            return_estimator=True,
            n_jobs=-1,
        )
        sklearn_models = sklearn_results["estimator"]
        sklearn_preds = np.empty((len(sklearn_models), n_components, X.shape[0], M))
        for i, sklearn_model in enumerate(sklearn_models):
            sklearn_preds[i] = np.asarray(
                sklearn_model.predict_all_components(X)
            ).reshape(n_components, X.shape[0], M)
        sklearn_pls_rmses = np.empty((len(sklearn_models), n_components, M))
        for i in range(len(sklearn_models)):
            val_idxs = np.nonzero(splits == i)[0]
            Y_true = Y[val_idxs]
            Y_pred = sklearn_preds[i, :, val_idxs, ...].swapaxes(0, 1)
            sklearn_pls_rmses[i] = self.rmse_per_component(Y_true, Y_pred)

        # Calibrate NumPy PLS (ddof=1 to match SkPLS; repo default is now ddof=0)
        np_pls_alg_1 = NpPLS(algorithm=1, ddof=1)
        np_pls_alg_2 = NpPLS(algorithm=2, ddof=1)
        np_pls_alg_1_rmses = np_pls_alg_1.cross_validate(
            X, Y, n_components, splits.flatten(), self.rmse_per_component
        )
        np_pls_alg_2_rmses = np_pls_alg_2.cross_validate(
            X, Y, n_components, splits.flatten(), self.rmse_per_component
        )

        # Calibrate FastCV NumPy PLS (ddof=1 to match SkPLS; repo default now ddof=0)
        fast_cv_np_pls_alg_1 = FastCVPLS(algorithm=1, ddof=1)
        fast_cv_np_pls_alg_2 = FastCVPLS(algorithm=2, ddof=1)
        jax_fast_cv_pls_alg_1 = JaxFastCVPLS(algorithm=1, ddof=1)
        jax_fast_cv_pls_alg_2 = JaxFastCVPLS(algorithm=2, ddof=1)
        fast_cv_np_pls_alg_1_results = fast_cv_np_pls_alg_1.cross_validate(
            X, Y, n_components, splits.flatten(), self.rmse_per_component
        )
        fast_cv_np_pls_alg_2_results = fast_cv_np_pls_alg_2.cross_validate(
            X, Y, n_components, splits.flatten(), self.rmse_per_component
        )

        # Convert the results from dict to list for easier comparison
        fast_cv_np_pls_alg_1_results = [
            np.asarray(value) for value in fast_cv_np_pls_alg_1_results.values()
        ]
        fast_cv_np_pls_alg_2_results = [
            np.asarray(value) for value in fast_cv_np_pls_alg_2_results.values()
        ]

        # Sort fast cv results according to the unique splits for comparison with the
        # other algorithms
        unique_splits, sort_indices = np.unique(splits, return_index=True)
        unique_splits = unique_splits.astype(int)
        fast_cv_order = np.argsort(sort_indices)
        other_alg_order = np.argsort(fast_cv_order)
        fast_cv_np_pls_alg_1_results = np.array(fast_cv_np_pls_alg_1_results)[
            other_alg_order
        ]
        fast_cv_np_pls_alg_2_results = np.array(fast_cv_np_pls_alg_2_results)[
            other_alg_order
        ]

        # JAX fast cross-validation (numerically equivalent to the NumPy fast CV).
        jax_fast_cv_pls_alg_1_results = jax_fast_cv_pls_alg_1.cross_validate(
            X,
            Y,
            n_components,
            splits.flatten(),
            self.jax_rmse_per_component,
            show_progress=False,
        )
        jax_fast_cv_pls_alg_2_results = jax_fast_cv_pls_alg_2.cross_validate(
            X,
            Y,
            n_components,
            splits.flatten(),
            self.jax_rmse_per_component,
            show_progress=False,
        )
        jax_fast_cv_pls_alg_1_results = [
            np.asarray(value) for value in jax_fast_cv_pls_alg_1_results.values()
        ]
        jax_fast_cv_pls_alg_2_results = [
            np.asarray(value) for value in jax_fast_cv_pls_alg_2_results.values()
        ]
        jax_fast_cv_pls_alg_1_results = np.array(jax_fast_cv_pls_alg_1_results)[
            other_alg_order
        ]
        jax_fast_cv_pls_alg_2_results = np.array(jax_fast_cv_pls_alg_2_results)[
            other_alg_order
        ]

        # Calibrate JAX PLS
        jax_pls_alg_1_results = jax_pls_alg_1.cross_validate(
            X,
            Y,
            n_components,
            jnp_splits,
            self.jax_rmse_per_component,
            ["RMSE"],
        )
        jax_pls_alg_2_results = jax_pls_alg_2.cross_validate(
            X,
            Y,
            n_components,
            jnp_splits,
            self.jax_rmse_per_component,
            ["RMSE"],
        )

        # Get the best number of components in terms of minimizing validation RMSE for
        # each split is equal among all algorithms
        unique_splits = np.unique(splits).astype(int)
        sk_best_num_components = [
            [np.argmin(sk_pls_rmses[split][..., i]) for split in unique_splits]
            for i in range(M)
        ]
        sklearn_pls_best_num_components = [
            [np.argmin(sklearn_pls_rmses[split][..., i]) for split in unique_splits]
            for i in range(M)
        ]
        np_pls_alg_1_best_num_components = [
            [np.argmin(np_pls_alg_1_rmses[split][..., i]) for split in unique_splits]
            for i in range(M)
        ]
        np_pls_alg_2_best_num_components = [
            [np.argmin(np_pls_alg_2_rmses[split][..., i]) for split in unique_splits]
            for i in range(M)
        ]
        fast_cv_np_pls_alg_1_best_num_components = [
            [
                np.argmin(fast_cv_np_pls_alg_1_results[split][..., i])
                for split in unique_splits
            ]
            for i in range(M)
        ]
        fast_cv_np_pls_alg_2_best_num_components = [
            [
                np.argmin(fast_cv_np_pls_alg_2_results[split][..., i])
                for split in unique_splits
            ]
            for i in range(M)
        ]
        jax_fast_cv_pls_alg_1_best_num_components = [
            [
                np.argmin(jax_fast_cv_pls_alg_1_results[split][..., i])
                for split in unique_splits
            ]
            for i in range(M)
        ]
        jax_fast_cv_pls_alg_2_best_num_components = [
            [
                np.argmin(jax_fast_cv_pls_alg_2_results[split][..., i])
                for split in unique_splits
            ]
            for i in range(M)
        ]
        jax_pls_alg_1_best_num_components = [
            [
                np.argmin(jax_pls_alg_1_results["RMSE"][split][..., i])
                for split in unique_splits
            ]
            for i in range(M)
        ]
        jax_pls_alg_2_best_num_components = [
            [
                np.argmin(jax_pls_alg_2_results["RMSE"][split][..., i])
                for split in unique_splits
            ]
            for i in range(M)
        ]

        # Check that the RMSE achieved by the best number of components is similar
        sk_best_rmses = [
            [
                sk_pls_rmses[split][sk_best_num_components[i][split], i]
                for split in unique_splits
            ]
            for i in range(M)
        ]
        sklearn_pls_best_rmses = [
            [
                sklearn_pls_rmses[split][sklearn_pls_best_num_components[i][split], i]
                for split in unique_splits
            ]
            for i in range(M)
        ]
        np_pls_alg_1_best_rmses = [
            [
                np_pls_alg_1_rmses[split][np_pls_alg_1_best_num_components[i][split], i]
                for split in unique_splits
            ]
            for i in range(M)
        ]
        np_pls_alg_2_best_rmses = [
            [
                np_pls_alg_2_rmses[split][np_pls_alg_2_best_num_components[i][split], i]
                for split in unique_splits
            ]
            for i in range(M)
        ]
        fast_cv_np_pls_alg_1_best_rmses = [
            [
                fast_cv_np_pls_alg_1_results[split][
                    fast_cv_np_pls_alg_1_best_num_components[i][split], i
                ]
                for split in unique_splits
            ]
            for i in range(M)
        ]
        fast_cv_np_pls_alg_2_best_rmses = [
            [
                fast_cv_np_pls_alg_2_results[split][
                    fast_cv_np_pls_alg_2_best_num_components[i][split], i
                ]
                for split in unique_splits
            ]
            for i in range(M)
        ]
        jax_fast_cv_pls_alg_1_best_rmses = [
            [
                jax_fast_cv_pls_alg_1_results[split][
                    jax_fast_cv_pls_alg_1_best_num_components[i][split], i
                ]
                for split in unique_splits
            ]
            for i in range(M)
        ]
        jax_fast_cv_pls_alg_2_best_rmses = [
            [
                jax_fast_cv_pls_alg_2_results[split][
                    jax_fast_cv_pls_alg_2_best_num_components[i][split], i
                ]
                for split in unique_splits
            ]
            for i in range(M)
        ]
        jax_pls_alg_1_best_rmses = [
            [
                jax_pls_alg_1_results["RMSE"][split][
                    jax_pls_alg_1_best_num_components[i][split], i
                ]
                for split in unique_splits
            ]
            for i in range(M)
        ]
        jax_pls_alg_2_best_rmses = [
            [
                jax_pls_alg_2_results["RMSE"][split][
                    jax_pls_alg_2_best_num_components[i][split], i
                ]
                for split in unique_splits
            ]
            for i in range(M)
        ]

        assert_allclose(sklearn_pls_best_rmses, sk_best_rmses, atol=atol, rtol=rtol)
        assert_allclose(np_pls_alg_1_best_rmses, sk_best_rmses, atol=atol, rtol=rtol)
        assert_allclose(np_pls_alg_2_best_rmses, sk_best_rmses, atol=atol, rtol=rtol)
        assert_allclose(
            fast_cv_np_pls_alg_1_best_rmses, sk_best_rmses, atol=atol, rtol=rtol
        )
        assert_allclose(
            fast_cv_np_pls_alg_2_best_rmses, sk_best_rmses, atol=atol, rtol=rtol
        )
        assert_allclose(
            jax_fast_cv_pls_alg_1_best_rmses, sk_best_rmses, atol=atol, rtol=rtol
        )
        assert_allclose(
            jax_fast_cv_pls_alg_2_best_rmses, sk_best_rmses, atol=atol, rtol=rtol
        )
        assert_allclose(jax_pls_alg_1_best_rmses, sk_best_rmses, atol=atol, rtol=rtol)
        assert_allclose(jax_pls_alg_2_best_rmses, sk_best_rmses, atol=atol, rtol=rtol)

    # JAX will issue a warning if os.fork() is called as JAX is incompatible with
    # multi-threaded code. os.fork() is called by the  other cross-validation
    # algorithms. However, there is no interaction between the JAX and the other
    # algorithms, so we can safely ignore this warning.
    @pytest.mark.filterwarnings(
        "ignore",
        category=RuntimeWarning,
        message="os.fork() was called. os.fork() is"
        " incompatible with multithreaded code, and JAX is"
        " multithreaded, so this will likely lead to a"
        " deadlock.",
    )
    def test_cross_val_pls_1(self):
        """
        Description
        -----------
        This test loads input predictor variables, a single target variable, and split
        indices for cross-validation. It then calls the 'check_cross_val_pls' method to
        validate the cross-validation results, specifically for a single target
        variable.

        Returns:
        None
        """
        X = self.load_X()
        X = X[..., :3]
        Y = self.load_Y(["Protein"])
        splits = self.load_Y(["split"])  # Contains 3 splits of different sizes
        assert Y.shape[1] == 1
        self.check_cross_val_pls(X, Y, splits, atol=0, rtol=1e-5)

        # Remove the singleton dimension and check that the predictions are consistent.
        Y = Y.squeeze()
        assert Y.ndim == 1
        self.check_cross_val_pls(X, Y, splits, atol=0, rtol=1e-5)

    # JAX will issue a warning if os.fork() is called as JAX is incompatible with
    # multi-threaded code. os.fork() is called by the  other cross-validation
    # algorithms. However, there is no interaction between the JAX and the other
    # algorithms, so we can safely ignore this warning.
    @pytest.mark.filterwarnings(
        "ignore",
        category=RuntimeWarning,
        message="os.fork() was called. os.fork() is"
        " incompatible with multithreaded code, and JAX is"
        " multithreaded, so this will likely lead to a"
        " deadlock.",
    )
    def test_cross_val_pls_2_m_less_k(self):
        """
        Description
        -----------
        This test loads input predictor variables, multiple target variables (where M
        is less than K), and split indices for cross-validation. It then calls the
        'check_cross_val_pls' method to validate the cross-validation results for this
        scenario.

        Returns:
        None
        """
        X = self.load_X()
        X = X[..., :3]
        Y = self.load_Y(
            [
                "Moisture",
                "Protein",
            ]
        )
        splits = self.load_Y(["split"])  # Contains 3 splits of different sizes
        assert Y.shape[1] > 1
        assert Y.shape[1] < X.shape[1]
        self.check_cross_val_pls(X, Y, splits, atol=0, rtol=2e-4)

    # JAX will issue a warning if os.fork() is called as JAX is incompatible with
    # multi-threaded code. os.fork() is called by the  other cross-validation
    # algorithms. However, there is no interaction between the JAX and the other
    # algorithms, so we can safely ignore this warning.
    @pytest.mark.filterwarnings(
        "ignore",
        category=RuntimeWarning,
        message="os.fork() was called. os.fork() is"
        " incompatible with multithreaded code, and JAX is"
        " multithreaded, so this will likely lead to a"
        " deadlock.",
    )
    def test_cross_val_pls_2_m_eq_k(self):
        """
        Description
        -----------
        This test loads input predictor variables, multiple target variables (where M
        is equal to K), and split indices for cross-validation. It then calls the
        'check_cross_val_pls' method to validate the cross-validation results for this
        scenario.

        Returns:
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Moisture",
                "Protein",
            ]
        )
        splits = self.load_Y(["split"])  # Contains 3 splits of different sizes
        X = X[..., :2]
        assert Y.shape[1] > 1
        assert Y.shape[1] == X.shape[1]
        self.check_cross_val_pls(X, Y, splits, atol=0, rtol=3.4e-5)

    # JAX will issue a warning if os.fork() is called as JAX is incompatible with
    # multi-threaded code. os.fork() is called by the  other cross-validation
    # algorithms. However, there is no interaction between the JAX and the other
    # algorithms, so we can safely ignore this warning.
    @pytest.mark.filterwarnings(
        "ignore",
        category=RuntimeWarning,
        message="os.fork() was called. os.fork() is"
        " incompatible with multithreaded code, and JAX is"
        " multithreaded, so this will likely lead to a"
        " deadlock.",
    )
    def test_cross_val_pls_2_m_greater_k(self):
        """
        Description
        -----------
        This test loads input predictor variables, multiple target variables (where M
        is greater than K), and split indices for cross-validation. It then calls the
        'check_cross_val_pls' method to validate the cross-validation results for this
        scenario.

        Returns:
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Rye_Midsummer",
                "Wheat_H1",
                "Wheat_H3",
                "Wheat_H4",
            ]
        )
        splits = self.load_Y(["split"])  # Contains 3 splits of different sizes
        X = X[..., :3]
        assert Y.shape[1] > 1
        assert Y.shape[1] > X.shape[1]
        self.check_cross_val_pls(X, Y, splits, atol=0, rtol=3e-5)

    def check_fast_cross_val_pls(self, X, Y, splits, center, scale, atol, rtol):
        """
        Description
        -----------
        This method tests the ability to perform cross-validation to obtain the root
        mean square error (RMSE) and the best number of components for each target
        variable and each split. It tests the fast cross-validation algorithm against
        the ordinary cross-validation algorithm.

        Parameters:
        X : numpy.ndarray
            The input predictor variables.
        Y : numpy.ndarray
            The target variables.
        splits : numpy.ndarray
            Split indices for cross-validation.

        center : bool
            Whether or not to center the data before performing PLS.

        scale : bool
            Whether or not to scale the data before performing PLS.

        atol : float
            Absolute tolerance for value comparisons.

        rtol : float
            Relative tolerance for value comparisons.

        Returns:
        None

        Raises
        ------
        AssertionError
            If the best number of components found by cross validation with is not
            exactly equal across each different PLS implementation.

            If the output RMSEs for the best number of components are not equal down to
            the specified tolerance across each different PLS implementation.
        """

        try:
            M = Y.shape[1]
        except IndexError:
            M = 1

        np_pls_alg_1 = NpPLS(
            algorithm=1, center_X=center, center_Y=center, scale_X=scale, scale_Y=scale
        )
        np_pls_alg_2 = NpPLS(
            algorithm=2, center_X=center, center_Y=center, scale_X=scale, scale_Y=scale
        )
        fast_cv_np_pls_alg_1 = FastCVPLS(
            algorithm=1, center_X=center, center_Y=center, scale_X=scale, scale_Y=scale
        )
        fast_cv_np_pls_alg_2 = FastCVPLS(
            algorithm=2, center_X=center, center_Y=center, scale_X=scale, scale_Y=scale
        )

        n_components = X.shape[1]

        np_pls_alg_1_rmses = np_pls_alg_1.cross_validate(
            X, Y, n_components, splits.flatten(), self.rmse_per_component
        )

        np_pls_alg_2_rmses = np_pls_alg_2.cross_validate(
            X, Y, n_components, splits.flatten(), self.rmse_per_component
        )

        # Compute RMSE on the validation predictions using the fast cross-validation
        # algorithm
        fast_cv_np_pls_alg_1_results = fast_cv_np_pls_alg_1.cross_validate(
            X=X,
            Y=Y,
            A=n_components,
            folds=splits.flatten(),
            metric_function=self.rmse_per_component,
            n_jobs=-1,
            verbose=0,
        )
        fast_cv_np_pls_alg_2_results = fast_cv_np_pls_alg_2.cross_validate(
            X=X,
            Y=Y,
            A=n_components,
            folds=splits.flatten(),
            metric_function=self.rmse_per_component,
            n_jobs=-1,
            verbose=0,
        )

        # Convert the results from dict to list for easier comparison
        fast_cv_np_pls_alg_1_results = [
            np.asarray(value) for value in fast_cv_np_pls_alg_1_results.values()
        ]
        fast_cv_np_pls_alg_2_results = [
            np.asarray(value) for value in fast_cv_np_pls_alg_2_results.values()
        ]

        # Sort fast cv results according to the unique splits for comparison with the
        # other algorithms
        unique_splits, sort_indices = np.unique(splits, return_index=True)
        unique_splits = unique_splits.astype(int)
        fast_cv_order = np.argsort(sort_indices)
        other_alg_order = np.argsort(fast_cv_order)
        fast_cv_np_pls_alg_1_results = np.array(fast_cv_np_pls_alg_1_results)[
            other_alg_order
        ]
        fast_cv_np_pls_alg_2_results = np.array(fast_cv_np_pls_alg_2_results)[
            other_alg_order
        ]

        # Check that best number of components in terms of minimizing validation RMSE
        # for each split is equal among all algorithms
        np_pls_alg_1_best_num_components = [
            [np.argmin(np_pls_alg_1_rmses[split][..., i]) for split in unique_splits]
            for i in range(M)
        ]
        np_pls_alg_2_best_num_components = [
            [np.argmin(np_pls_alg_2_rmses[split][..., i]) for split in unique_splits]
            for i in range(M)
        ]
        fast_cv_np_pls_alg_1_best_num_components = [
            [
                np.argmin(np.array(fast_cv_np_pls_alg_1_results)[split][..., i])
                for split in unique_splits
            ]
            for i in range(M)
        ]
        fast_cv_np_pls_alg_2_best_num_components = [
            [
                np.argmin(np.array(fast_cv_np_pls_alg_2_results)[split][..., i])
                for split in unique_splits
            ]
            for i in range(M)
        ]

        assert np_pls_alg_1_best_num_components == np_pls_alg_2_best_num_components
        assert (
            np_pls_alg_1_best_num_components == fast_cv_np_pls_alg_1_best_num_components
        )
        assert (
            np_pls_alg_2_best_num_components == fast_cv_np_pls_alg_2_best_num_components
        )

        # Check that the RMSE achieved is similar
        np_pls_alg_1_best_rmses = [
            [np.amin(np_pls_alg_1_rmses[split][..., i]) for split in unique_splits]
            for i in range(M)
        ]
        np_pls_alg_2_best_rmses = [
            [np.amin(np_pls_alg_2_rmses[split][..., i]) for split in unique_splits]
            for i in range(M)
        ]
        fast_cv_np_pls_alg_1_best_rmses = [
            [
                np.amin(np.array(fast_cv_np_pls_alg_1_results)[split][..., i])
                for split in unique_splits
            ]
            for i in range(M)
        ]
        fast_cv_np_pls_alg_2_best_rmses = [
            [
                np.amin(np.array(fast_cv_np_pls_alg_2_results)[split][..., i])
                for split in unique_splits
            ]
            for i in range(M)
        ]

        assert_allclose(
            np_pls_alg_1_best_rmses, np_pls_alg_2_best_rmses, atol=atol, rtol=rtol
        )
        assert_allclose(
            np_pls_alg_1_best_rmses,
            fast_cv_np_pls_alg_1_best_rmses,
            atol=atol,
            rtol=rtol,
        )
        assert_allclose(
            np_pls_alg_2_best_rmses,
            fast_cv_np_pls_alg_2_best_rmses,
            atol=atol,
            rtol=rtol,
        )

        # JAX fast cross-validation (cvmatrix JAX backend + jax.vmap over folds), for
        # both Improved Kernel PLS Algorithm #1 (X-based) and #2 (XTX-based). Both yield
        # the same regression coefficients and are compared against the references.
        for jax_fast_cv_algorithm in (1, 2):
            jax_fast_cv_pls = JaxFastCVPLS(
                algorithm=jax_fast_cv_algorithm,
                center_X=center,
                center_Y=center,
                scale_X=scale,
                scale_Y=scale,
            )
            jax_fast_cv_results = jax_fast_cv_pls.cross_validate(
                X=X,
                Y=Y,
                A=n_components,
                folds=splits.flatten(),
                metric_function=self.jax_rmse_per_component,
                show_progress=False,
            )
            jax_fast_cv_results = [
                np.asarray(value) for value in jax_fast_cv_results.values()
            ]
            jax_fast_cv_results = np.array(jax_fast_cv_results)[other_alg_order]
            jax_fast_cv_best_num_components = [
                [
                    np.argmin(np.array(jax_fast_cv_results)[split][..., i])
                    for split in unique_splits
                ]
                for i in range(M)
            ]
            jax_fast_cv_best_rmses = [
                [
                    np.amin(np.array(jax_fast_cv_results)[split][..., i])
                    for split in unique_splits
                ]
                for i in range(M)
            ]
            assert np_pls_alg_1_best_num_components == jax_fast_cv_best_num_components
            assert_allclose(
                np_pls_alg_1_best_rmses, jax_fast_cv_best_rmses, atol=atol, rtol=rtol
            )

    # JAX will issue a warning if os.fork() is called as JAX is incompatible with
    # multi-threaded code. os.fork() is called by the  other cross-validation
    # algorithms. However, there is no interaction between the JAX and the other
    # algorithms, so we can safely ignore this warning.
    @pytest.mark.filterwarnings(
        "ignore",
        category=RuntimeWarning,
        message="os.fork() was called. os.fork() is"
        " incompatible with multithreaded code, and JAX is"
        " multithreaded, so this will likely lead to a"
        " deadlock.",
    )
    def test_fast_cross_val_pls_1(self):
        """
        Description
        -----------
        This test loads input predictor variables, a single target variable, and split
        indices for cross-validation. It then calls the 'check_fast_cross_val_pls'
        method to validate the cross-validation results, specifically for a single
        target variable.

        Returns:
        None
        """
        X = self.load_X()
        X = X[..., :3]
        Y = self.load_Y(["Protein"])
        splits = self.load_Y(["split"])
        assert Y.shape[1] == 1
        self.check_fast_cross_val_pls(
            X, Y, splits, center=False, scale=False, atol=0, rtol=1e-7
        )
        self.check_fast_cross_val_pls(
            X, Y, splits, center=True, scale=False, atol=0, rtol=1e-7
        )
        self.check_fast_cross_val_pls(
            X, Y, splits, center=True, scale=True, atol=0, rtol=1e-7
        )

        # Remove the singleton dimension and check that the predictions are consistent.
        Y = Y.squeeze()
        assert Y.ndim == 1
        self.check_fast_cross_val_pls(
            X, Y, splits, center=False, scale=False, atol=0, rtol=1e-7
        )

    # JAX will issue a warning if os.fork() is called as JAX is incompatible with
    # multi-threaded code. os.fork() is called by the  other cross-validation
    # algorithms. However, there is no interaction between the JAX and the other
    # algorithms, so we can safely ignore this warning.
    @pytest.mark.filterwarnings(
        "ignore",
        category=RuntimeWarning,
        message="os.fork() was called. os.fork() is"
        " incompatible with multithreaded code, and JAX is"
        " multithreaded, so this will likely lead to a"
        " deadlock.",
    )
    def test_fast_cross_val_pls_2_m_less_k(self):
        """
        Description
        -----------
        This test loads input predictor variables, multiple target variables (where M
        is less than K), and split indices for cross-validation. It then calls the
        'check_fast_cross_val_pls' method to validate the cross-validation results for
        this scenario.

        Returns:
        None
        """
        X = self.load_X()
        X = X[..., :3]
        Y = self.load_Y(
            [
                "Moisture",
                "Protein",
            ]
        )
        splits = self.load_Y(["split"])
        assert Y.shape[1] > 1
        assert Y.shape[1] < X.shape[1]
        self.check_fast_cross_val_pls(
            X, Y, splits, center=False, scale=False, atol=0, rtol=1e-6
        )
        self.check_fast_cross_val_pls(
            X, Y, splits, center=True, scale=False, atol=0, rtol=1e-6
        )
        self.check_fast_cross_val_pls(
            X, Y, splits, center=True, scale=True, atol=0, rtol=1e-6
        )

    # JAX will issue a warning if os.fork() is called as JAX is incompatible with
    # multi-threaded code. os.fork() is called by the  other cross-validation
    # algorithms. However, there is no interaction between the JAX and the other
    # algorithms, so we can safely ignore this warning.
    @pytest.mark.filterwarnings(
        "ignore",
        category=RuntimeWarning,
        message="os.fork() was called. os.fork() is"
        " incompatible with multithreaded code, and JAX is"
        " multithreaded, so this will likely lead to a"
        " deadlock.",
    )
    def test_fast_cross_val_pls_2_m_eq_k(self):
        """
        Description
        -----------
        This test loads input predictor variables, multiple target variables (where M
        is equal to K), and split indices for cross-validation. It then calls the
        'check_fast_cross_val_pls' method to validate the cross-validation results for
        this scenario.

        Returns:
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Moisture",
                "Protein",
            ]
        )
        splits = self.load_Y(["split"])
        X = X[..., :2]
        assert Y.shape[1] > 1
        assert Y.shape[1] == X.shape[1]
        self.check_fast_cross_val_pls(
            X, Y, splits, center=False, scale=False, atol=0, rtol=2e-8
        )
        self.check_fast_cross_val_pls(
            X, Y, splits, center=True, scale=False, atol=0, rtol=2e-8
        )
        self.check_fast_cross_val_pls(
            X, Y, splits, center=True, scale=True, atol=0, rtol=2e-8
        )

    # JAX will issue a warning if os.fork() is called as JAX is incompatible with
    # multi-threaded code. os.fork() is called by the  other cross-validation
    # algorithms. However, there is no interaction between the JAX and the other
    # algorithms, so we can safely ignore this warning.
    @pytest.mark.filterwarnings(
        "ignore",
        category=RuntimeWarning,
        message="os.fork() was called. os.fork() is"
        " incompatible with multithreaded code, and JAX is"
        " multithreaded, so this will likely lead to a"
        " deadlock.",
    )
    def test_fast_cross_val_pls_2_m_greater_k(self):
        """
        Description
        -----------
        This test loads input predictor variables, multiple target variables (where M
        is greater than K), and split indices for cross-validation. It then calls the
        'check_fast_cross_val_pls' method to validate the cross-validation results for
        this scenario.

        Returns:
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Rye_Midsummer",
                "Wheat_H1",
                "Wheat_H3",
                "Wheat_H4",
            ]
        )
        splits = self.load_Y(["split"])
        X = X[..., :3]
        assert Y.shape[1] > 1
        assert Y.shape[1] > X.shape[1]
        self.check_fast_cross_val_pls(
            X, Y, splits, center=False, scale=False, atol=0, rtol=1e-8
        )
        self.check_fast_cross_val_pls(
            X, Y, splits, center=True, scale=False, atol=0, rtol=1e-8
        )
        self.check_fast_cross_val_pls(
            X, Y, splits, center=True, scale=True, atol=0, rtol=1e-8
        )

    # JAX will issue a warning if os.fork() is called as JAX is incompatible with
    # multi-threaded code. os.fork() is called by the  other cross-validation
    # algorithms. However, there is no interaction between the JAX and the other
    # algorithms, so we can safely ignore this warning.
    @pytest.mark.filterwarnings(
        "ignore",
        category=RuntimeWarning,
        message="os.fork() was called. os.fork() is"
        " incompatible with multithreaded code, and JAX is"
        " multithreaded, so this will likely lead to a"
        " deadlock.",
    )
    def check_center_scale_combinations(self, X, Y, sample_weight, splits, atol, rtol):
        """
        Description
        -----------
        This method tests the ability to perform cross-validation to obtain the root
        mean square error (RMSE) and the best number of components for each target
        variable and each split. It tests the fast cross-validation algorithm against
        the ordinary cross-validation algorithm for all possible combinations of
        centering and scaling.

        Parameters:
        X : numpy.ndarray
            The input predictor variables.
        Y : numpy.ndarray
            The target variables.
        splits : numpy.ndarray
            Split indices for cross-validation.

        atol : float
            Absolute tolerance for value comparisons.

        rtol : float
            Relative tolerance for value comparisons.

        Returns:
        None

        Raises
        ------
        AssertionError
            If the best number of components found by cross validation with is not
            exactly equal across each different PLS implementation.

            If the output RMSEs for the best number of components are not equal down to
            the specified tolerance across each different PLS implementation.
        """

        center_Xs = [False, True]
        center_Ys = [False, True]
        scale_Xs = [False, True]
        scale_Ys = [False, True]
        use_weights = [False, True]
        ddofs = [0, 1]

        center_scale_use_weights_ddofs_combinations = product(
            center_Xs, center_Ys, scale_Xs, scale_Ys, use_weights, ddofs
        )

        try:
            M = Y.shape[1]
        except IndexError:
            M = 1

        jnp_splits = jnp.array(splits)
        # Sort fast cv results according to the unique splits for comparison with
        # the other algorithms
        unique_splits, sort_indices = np.unique(splits, return_index=True)
        unique_splits = unique_splits.astype(int)
        fast_cv_order = np.argsort(sort_indices)
        other_alg_order = np.argsort(fast_cv_order)

        largest_split = np.max(
            [np.count_nonzero(splits == split) for split in unique_splits]
        )
        # Never fit more components than the SMALLEST training fold can support.
        # When the largest fold is held out, its training set has only
        # (n_samples - largest_split) rows, and column-centering removes one more
        # degree of freedom, so that fold's design matrix has rank at most
        # (n_samples - largest_split - 1). Components beyond this rank are
        # numerically undefined: their validation RMSE is pure round-off that
        # differs across BLAS backends (notably unstable on OpenBLAS when n < k),
        # so argmin over them selects platform-dependent garbage and the
        # best-RMSE comparison between implementations becomes flaky. Capping here
        # keeps every cross-validated component well-defined on all platforms.
        max_supportable_components = X.shape[0] - int(largest_split) - 1
        n_components = min(X.shape[1], int(largest_split), max_supportable_components)

        for (
            center_X,
            center_Y,
            scale_X,
            scale_Y,
            use_w,
            ddof,
        ) in center_scale_use_weights_ddofs_combinations:
            (
                np_pls_alg_1,
                np_pls_alg_2,
                jax_pls_alg_1,
                jax_pls_alg_2,
                fast_cv_np_pls_alg_1,
                fast_cv_np_pls_alg_2,
                jax_fast_cv_pls_alg_1,
                jax_fast_cv_pls_alg_2,
            ) = self.get_models(
                center_X=center_X,
                center_Y=center_Y,
                scale_X=scale_X,
                scale_Y=scale_Y,
                ddof=ddof,
                fast_cv=True,
            )

            if use_w:
                cur_weights = sample_weight
            else:
                cur_weights = None

            np_pls_alg_1_results = np_pls_alg_1.cross_validate(
                X=X,
                Y=Y,
                A=n_components,
                folds=splits,
                metric_function=self.rmse_per_component,
                sample_weight=cur_weights,
                n_jobs=2,
            )
            np_pls_alg_2_results = np_pls_alg_2.cross_validate(
                X=X,
                Y=Y,
                A=n_components,
                folds=splits,
                metric_function=self.rmse_per_component,
                sample_weight=cur_weights,
                n_jobs=2,
            )

            # Compute RMSE on the validation predictions using the fast cross-validation
            # algorithm
            fast_cv_np_pls_alg_1_results = fast_cv_np_pls_alg_1.cross_validate(
                X=X,
                Y=Y,
                A=n_components,
                folds=splits,
                metric_function=self.rmse_per_component,
                sample_weight=cur_weights,
                n_jobs=2,
                verbose=0,
            )
            fast_cv_np_pls_alg_2_results = fast_cv_np_pls_alg_2.cross_validate(
                X=X,
                Y=Y,
                A=n_components,
                folds=splits,
                metric_function=self.rmse_per_component,
                sample_weight=cur_weights,
                n_jobs=2,
                verbose=0,
            )

            # Convert the results from dict to list for easier comparison
            fast_cv_np_pls_alg_1_results = [
                np.asarray(value) for value in fast_cv_np_pls_alg_1_results.values()
            ]
            fast_cv_np_pls_alg_2_results = [
                np.asarray(value) for value in fast_cv_np_pls_alg_2_results.values()
            ]

            fast_cv_np_pls_alg_1_results = np.array(fast_cv_np_pls_alg_1_results)[
                other_alg_order
            ]
            fast_cv_np_pls_alg_2_results = np.array(fast_cv_np_pls_alg_2_results)[
                other_alg_order
            ]

            # Compute RMSE on the validation predictions using the JAX fast
            # cross-validation algorithm (numerically equivalent to the NumPy fast CV).
            jax_fast_cv_pls_alg_1_results = jax_fast_cv_pls_alg_1.cross_validate(
                X=X,
                Y=Y,
                A=n_components,
                folds=splits,
                metric_function=self.jax_rmse_per_component,
                sample_weight=cur_weights,
                show_progress=False,
            )
            jax_fast_cv_pls_alg_2_results = jax_fast_cv_pls_alg_2.cross_validate(
                X=X,
                Y=Y,
                A=n_components,
                folds=splits,
                metric_function=self.jax_rmse_per_component,
                sample_weight=cur_weights,
                show_progress=False,
            )
            jax_fast_cv_pls_alg_1_results = [
                np.asarray(value) for value in jax_fast_cv_pls_alg_1_results.values()
            ]
            jax_fast_cv_pls_alg_2_results = [
                np.asarray(value) for value in jax_fast_cv_pls_alg_2_results.values()
            ]
            jax_fast_cv_pls_alg_1_results = np.array(jax_fast_cv_pls_alg_1_results)[
                other_alg_order
            ]
            jax_fast_cv_pls_alg_2_results = np.array(jax_fast_cv_pls_alg_2_results)[
                other_alg_order
            ]

            # Calibrate JAX PLS
            jax_pls_alg_1_results = jax_pls_alg_1.cross_validate(
                X=X,
                Y=Y,
                A=n_components,
                folds=jnp_splits,
                metric_function=self.jax_rmse_per_component,
                metric_names=["RMSE"],
                sample_weight=cur_weights,
            )
            jax_pls_alg_2_results = jax_pls_alg_2.cross_validate(
                X=X,
                Y=Y,
                A=n_components,
                folds=jnp_splits,
                metric_function=self.jax_rmse_per_component,
                metric_names=["RMSE"],
                sample_weight=cur_weights,
            )

            # Get the best number of components in terms of minimizing validation RMSE
            # for each split is equal among all algorithms
            unique_splits = np.unique(splits).astype(int)
            np_pls_alg_1_best_num_components = [
                [
                    np.argmin(np_pls_alg_1_results[split][..., i])
                    for split in unique_splits
                ]
                for i in range(M)
            ]
            np_pls_alg_2_best_num_components = [
                [
                    np.argmin(np_pls_alg_2_results[split][..., i])
                    for split in unique_splits
                ]
                for i in range(M)
            ]
            fast_cv_np_pls_alg_1_best_num_components = [
                [
                    np.argmin(fast_cv_np_pls_alg_1_results[split][..., i])
                    for split in unique_splits
                ]
                for i in range(M)
            ]
            fast_cv_np_pls_alg_2_best_num_components = [
                [
                    np.argmin(fast_cv_np_pls_alg_2_results[split][..., i])
                    for split in unique_splits
                ]
                for i in range(M)
            ]
            jax_fast_cv_pls_alg_1_best_num_components = [
                [
                    np.argmin(jax_fast_cv_pls_alg_1_results[split][..., i])
                    for split in unique_splits
                ]
                for i in range(M)
            ]
            jax_fast_cv_pls_alg_2_best_num_components = [
                [
                    np.argmin(jax_fast_cv_pls_alg_2_results[split][..., i])
                    for split in unique_splits
                ]
                for i in range(M)
            ]
            jax_pls_alg_1_best_num_components = [
                [
                    np.argmin(jax_pls_alg_1_results["RMSE"][split][..., i])
                    for split in unique_splits
                ]
                for i in range(M)
            ]
            jax_pls_alg_2_best_num_components = [
                [
                    np.argmin(jax_pls_alg_2_results["RMSE"][split][..., i])
                    for split in unique_splits
                ]
                for i in range(M)
            ]
            np_pls_alg_1_best_rmses = [
                [
                    np_pls_alg_1_results[split][
                        np_pls_alg_1_best_num_components[i][split], i
                    ]
                    for split in unique_splits
                ]
                for i in range(M)
            ]
            np_pls_alg_2_best_rmses = [
                [
                    np_pls_alg_2_results[split][
                        np_pls_alg_2_best_num_components[i][split], i
                    ]
                    for split in unique_splits
                ]
                for i in range(M)
            ]
            fast_cv_np_pls_alg_1_best_rmses = [
                [
                    fast_cv_np_pls_alg_1_results[split][
                        fast_cv_np_pls_alg_1_best_num_components[i][split], i
                    ]
                    for split in unique_splits
                ]
                for i in range(M)
            ]
            fast_cv_np_pls_alg_2_best_rmses = [
                [
                    fast_cv_np_pls_alg_2_results[split][
                        fast_cv_np_pls_alg_2_best_num_components[i][split], i
                    ]
                    for split in unique_splits
                ]
                for i in range(M)
            ]
            jax_fast_cv_pls_alg_1_best_rmses = [
                [
                    jax_fast_cv_pls_alg_1_results[split][
                        jax_fast_cv_pls_alg_1_best_num_components[i][split], i
                    ]
                    for split in unique_splits
                ]
                for i in range(M)
            ]
            jax_fast_cv_pls_alg_2_best_rmses = [
                [
                    jax_fast_cv_pls_alg_2_results[split][
                        jax_fast_cv_pls_alg_2_best_num_components[i][split], i
                    ]
                    for split in unique_splits
                ]
                for i in range(M)
            ]
            jax_pls_alg_1_best_rmses = [
                [
                    jax_pls_alg_1_results["RMSE"][split][
                        jax_pls_alg_1_best_num_components[i][split], i
                    ]
                    for split in unique_splits
                ]
                for i in range(M)
            ]
            jax_pls_alg_2_best_rmses = [
                [
                    jax_pls_alg_2_results["RMSE"][split][
                        jax_pls_alg_2_best_num_components[i][split], i
                    ]
                    for split in unique_splits
                ]
                for i in range(M)
            ]

            err_msg = (
                f"Use sample_weight: {use_w}, Ddof: {ddof}, Center_X: {center_X}, "
                f"Center_Y: {center_Y}, Scale_X: {scale_X}, Scale_Y: {scale_Y}"
            )
            assert_allclose(
                np_pls_alg_2_best_rmses,
                np_pls_alg_1_best_rmses,
                atol=atol,
                rtol=rtol,
                err_msg=err_msg,
            )
            assert_allclose(
                fast_cv_np_pls_alg_1_best_rmses,
                np_pls_alg_1_best_rmses,
                atol=atol,
                rtol=rtol,
                err_msg=err_msg,
            )
            assert_allclose(
                fast_cv_np_pls_alg_2_best_rmses,
                np_pls_alg_1_best_rmses,
                atol=atol,
                rtol=rtol,
                err_msg=err_msg,
            )
            assert_allclose(
                jax_fast_cv_pls_alg_1_best_rmses,
                np_pls_alg_1_best_rmses,
                atol=atol,
                rtol=rtol,
                err_msg=err_msg,
            )
            assert_allclose(
                jax_fast_cv_pls_alg_2_best_rmses,
                np_pls_alg_1_best_rmses,
                atol=atol,
                rtol=rtol,
                err_msg=err_msg,
            )
            assert_allclose(
                jax_pls_alg_1_best_rmses,
                np_pls_alg_1_best_rmses,
                atol=atol,
                rtol=rtol,
                err_msg=err_msg,
            )
            assert_allclose(
                jax_pls_alg_2_best_rmses,
                np_pls_alg_1_best_rmses,
                atol=atol,
                rtol=rtol,
                err_msg=err_msg,
            )

    # JAX will issue a warning if os.fork() is called as JAX is incompatible with
    # multi-threaded code. os.fork() is called by the  other cross-validation
    # algorithms. However, there is no interaction between the JAX and the other
    # algorithms, so we can safely ignore this warning.
    @pytest.mark.filterwarnings(
        "ignore",
        category=RuntimeWarning,
        message="os.fork() was called. os.fork() is"
        " incompatible with multithreaded code, and JAX is"
        " multithreaded, so this will likely lead to a"
        " deadlock.",
    )
    def test_center_scale_combinations_pls_1(self):
        """
        Description
        -----------
        This test loads input predictor variables, a single target variable, and split
        indices for cross-validation. It then calls the
        `check_center_scale_combinations` method to validate the cross-validation
        results for all possible combinations of centering and scaling.

        Returns:
        None
        """
        X = self.load_X()
        X = X[..., :3]  # Decrease the amount of features in the interest of time.
        Y = self.load_Y(["Protein"])
        sample_weight = self.load_weights(None)
        splits = (
            self.load_Y(["split"]).flatten().astype(np.int64)
        )  # Contains 3 splits of different sizes
        # Decrease the amount of samples in the interest of time.
        X = X[::50]
        Y = Y[::50]
        sample_weight = sample_weight[::50]
        splits = splits[::50]
        assert Y.shape[1] == 1
        self.check_center_scale_combinations(
            X, Y, sample_weight, splits, atol=0, rtol=1e-8
        )

    # JAX will issue a warning if os.fork() is called as JAX is incompatible with
    # multi-threaded code. os.fork() is called by the  other cross-validation
    # algorithms. However, there is no interaction between the JAX and the other
    # algorithms, so we can safely ignore this warning.
    @pytest.mark.filterwarnings(
        "ignore",
        category=RuntimeWarning,
        message="os.fork() was called. os.fork() is"
        " incompatible with multithreaded code, and JAX is"
        " multithreaded, so this will likely lead to a"
        " deadlock.",
    )
    def test_center_scale_combinations_pls_1_n_less_k(self):
        """
        Description
        -----------
        This test loads input predictor variables, a single target variable, and split
        indices for cross-validation. It uses a quadratic X matrix. It then calls the
        `check_center_scale_combinations` method to validate the cross-validation
        results for all possible combinations of centering and scaling.

        Returns:
        None
        """
        X = self.load_X()
        Y = self.load_Y(["Protein"])
        sample_weight = self.load_weights(None)
        splits = (
            self.load_Y(["split"]).flatten().astype(np.int64)
        )  # Contains 3 splits of different sizes
        step_size_row = 1000
        X = X[::step_size_row]
        Y = Y[::step_size_row]
        sample_weight = sample_weight[::step_size_row]
        splits = splits[::step_size_row]
        assert Y.shape[1] == 1
        assert X.shape[0] < X.shape[1]
        self.check_center_scale_combinations(
            X, Y, sample_weight, splits, atol=0, rtol=1e-7
        )

    # JAX will issue a warning if os.fork() is called as JAX is incompatible with
    # multi-threaded code. os.fork() is called by the  other cross-validation
    # algorithms. However, there is no interaction between the JAX and the other
    # algorithms, so we can safely ignore this warning.
    @pytest.mark.filterwarnings(
        "ignore",
        category=RuntimeWarning,
        message="os.fork() was called. os.fork() is"
        " incompatible with multithreaded code, and JAX is"
        " multithreaded, so this will likely lead to a"
        " deadlock.",
    )
    def test_center_scale_combinations_pls_1_n_eq_k(self):
        """
        Description
        -----------
        This test loads input predictor variables, a single target variable, and split
        indices for cross-validation. It uses a quadratic X matrix. It then calls the
        `check_center_scale_combinations` method to validate the cross-validation
        results for all possible combinations of centering and scaling.

        Returns:
        None
        """
        X = self.load_X()
        Y = self.load_Y(["Protein"])
        sample_weight = self.load_weights(None)
        splits = (
            self.load_Y(["split"]).flatten().astype(np.int64)
        )  # Contains 3 splits of different sizes
        min_x_dim = min(X.shape)
        min_x_dim = min(min_x_dim, 50)
        step_size_row = X.shape[0] // min_x_dim
        step_size_col = X.shape[1] // min_x_dim
        X = X[
            : step_size_row * min_x_dim : step_size_row,
            : step_size_col * min_x_dim : step_size_col,
        ]
        Y = Y[: step_size_row * min_x_dim : step_size_row]
        sample_weight = sample_weight[: step_size_row * min_x_dim : step_size_row]
        splits = splits[: step_size_row * min_x_dim : step_size_row]
        assert Y.shape[1] == 1
        assert X.shape[0] == X.shape[1]
        self.check_center_scale_combinations(
            X, Y, sample_weight, splits, atol=0, rtol=1e-6
        )

    # JAX will issue a warning if os.fork() is called as JAX is incompatible with
    # multi-threaded code. os.fork() is called by the  other cross-validation
    # algorithms. However, there is no interaction between the JAX and the other
    # algorithms, so we can safely ignore this warning.
    @pytest.mark.filterwarnings(
        "ignore",
        category=RuntimeWarning,
        message="os.fork() was called. os.fork() is"
        " incompatible with multithreaded code, and JAX is"
        " multithreaded, so this will likely lead to a"
        " deadlock.",
    )
    def test_center_scale_combinations_pls_2_m_less_k(self):
        """
        Description
        -----------
        This test loads input predictor variables, multiple target variables (where M
        is less than K), and split indices for cross-validation. It then calls the
        `check_center_scale_combinations` method to validate the cross-validation
        results for all possible combinations of centering and scaling.

        Returns:
        None
        """
        X = self.load_X()
        X = X[..., :3]  # Decrease the amount of features in the interest of time.
        Y = self.load_Y(
            [
                "Moisture",
                "Protein",
            ]
        )
        sample_weight = self.load_weights(None)
        splits = (
            self.load_Y(["split"]).flatten().astype(np.int64)
        )  # Contains 3 splits of different sizes
        # Decrease the amount of samples in the interest of time.
        X = X[::50]
        Y = Y[::50]
        sample_weight = sample_weight[::50]
        splits = splits[::50]
        assert Y.shape[1] > 1
        assert Y.shape[1] < X.shape[1]
        self.check_center_scale_combinations(
            X, Y, sample_weight, splits, atol=0, rtol=1e-7
        )

    # JAX will issue a warning if os.fork() is called as JAX is incompatible with
    # multi-threaded code. os.fork() is called by the  other cross-validation
    # algorithms. However, there is no interaction between the JAX and the other
    # algorithms, so we can safely ignore this warning.
    @pytest.mark.filterwarnings(
        "ignore",
        category=RuntimeWarning,
        message="os.fork() was called. os.fork() is"
        " incompatible with multithreaded code, and JAX is"
        " multithreaded, so this will likely lead to a"
        " deadlock.",
    )
    def test_center_scale_combinations_pls_2_m_eq_k(self):
        """
        Description
        -----------
        This test loads input predictor variables, multiple target variables (where M
        is equal to K), and split indices for cross-validation. It then calls the
        `check_center_scale_combinations` method to validate the cross-validation
        results for all possible combinations of centering and scaling.

        Returns:
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Moisture",
                "Protein",
            ]
        )
        X = X[..., :2]
        sample_weight = self.load_weights(None)
        splits = (
            self.load_Y(["split"]).flatten().astype(np.int64)
        )  # Contains 3 splits of different sizes
        # Decrease the amount of samples in the interest of time.
        X = X[::50]
        Y = Y[::50]
        sample_weight = sample_weight[::50]
        splits = splits[::50]
        assert Y.shape[1] > 1
        assert Y.shape[1] == X.shape[1]
        self.check_center_scale_combinations(
            X, Y, sample_weight, splits, atol=0, rtol=3e-8
        )

    # JAX will issue a warning if os.fork() is called as JAX is incompatible with
    # multi-threaded code. os.fork() is called by the  other cross-validation
    # algorithms. However, there is no interaction between the JAX and the other
    # algorithms, so we can safely ignore this warning.
    @pytest.mark.filterwarnings(
        "ignore",
        category=RuntimeWarning,
        message="os.fork() was called. os.fork() is"
        " incompatible with multithreaded code, and JAX is"
        " multithreaded, so this will likely lead to a"
        " deadlock.",
    )
    def test_center_scale_combinations_pls_2_m_greater_k(self):
        """
        Description
        -----------
        This test loads input predictor variables, multiple target variables (where M
        is greater than K), and split indices for cross-validation. It then calls the
        `check_center_scale_combinations` method to validate the cross-validation
        results for all possible combinations of centering and scaling.

        Returns:
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Rye_Midsummer",
                "Wheat_H1",
                "Wheat_H3",
                "Wheat_H4",
            ]
        )
        X = X[..., :3]
        sample_weight = self.load_weights(None)
        splits = (
            self.load_Y(["split"]).flatten().astype(np.int64)
        )  # Contains 3 splits of different sizes
        # Decrease the amount of samples in the interest of time.
        X = X[::50]
        Y = Y[::50]
        sample_weight = sample_weight[::50]
        splits = splits[::50]
        assert Y.shape[1] > 1
        assert Y.shape[1] > X.shape[1]
        self.check_center_scale_combinations(
            X, Y, sample_weight, splits, atol=0, rtol=1e-8
        )

    def check_wpls_max_components_eq_to_wls(
        self,
        pls_preds,
        wls_pred,
        pls_Bs,
        wls_B,
        pred_atol,
        pred_rtol,
        B_atol,
        B_rtol,
        **kwargs,
    ):
        """
        Description
        -----------
        This method checks whether weighted PLS with the maximum number of components
        yields the same results as weighted least squares.

        Parameters
        ----------
        X : numpy.ndarray
            The input predictor variables.
        Y : numpy.ndarray
            The target variables.
        pls_preds : list[numpy.ndarray]
            The predictions from the weighted PLS algorithms.
        wls_pred : numpy.ndarray
            The predictions from the weighted least squares
        atol : float
            Absolute tolerance for value comparisons.
        rtol : float
            Relative tolerance for value comparisons.
        **kwargs : dict
            Additional keyword arguments. Will be printed in the error message if the
            test fails.

        Returns
        -------
        None
        """
        err_msg = f"Additional keyword arguments: {kwargs}"
        for i, pred in enumerate(pls_preds):
            local_err_msg = f"Model: {i}, {err_msg}"
            assert_allclose(
                pred,
                wls_pred,
                atol=pred_atol,
                rtol=pred_rtol,
                err_msg=local_err_msg,
            )
        for B in pls_Bs:
            assert_allclose(B, wls_B, atol=B_atol, rtol=B_rtol, err_msg=err_msg)

    def check_wpls_constant_weights(
        self,
        X,
        Y,
        pred_atol,
        pred_rtol,
        B_atol,
        B_rtol,
        wls_pred_atol,
        wls_pred_rtol,
        wls_B_atol,
        wls_B_rtol,
    ):
        center_Xs = [False, True]
        center_Ys = [False, True]
        scale_Xs = [False, True]
        scale_Ys = [False, True]
        center_scale_combinations = product(center_Xs, center_Ys, scale_Xs, scale_Ys)
        n_components = min(X.shape[0], X.shape[1])
        for center_X, center_Y, scale_X, scale_Y in center_scale_combinations:
            weights_one = np.ones(X.shape[0])
            weights_point_five = np.full(X.shape[0], 0.5)
            weights_one_pls_models = self.fit_models(
                X=X,
                Y=Y,
                n_components=n_components,
                center_X=center_X,
                center_Y=center_Y,
                scale_X=scale_X,
                scale_Y=scale_Y,
                sample_weight=weights_one,
            )
            weights_point_five_pls_models = self.fit_models(
                X=X,
                Y=Y,
                n_components=n_components,
                center_X=center_X,
                center_Y=center_Y,
                scale_X=scale_X,
                scale_Y=scale_Y,
                sample_weight=weights_point_five,
            )
            no_weights_pls_models = self.fit_models(
                X=X,
                Y=Y,
                n_components=n_components,
                center_X=center_X,
                center_Y=center_Y,
                scale_X=scale_X,
                scale_Y=scale_Y,
                sample_weight=None,
                return_sk_pls=False,
            )
            weights_one_preds, weights_one_Bs = self.get_model_preds(
                X, weights_one_pls_models, last_only=True
            )
            weights_point_five_preds, weights_point_five_Bs = self.get_model_preds(
                X, weights_point_five_pls_models, last_only=True
            )
            no_weights_preds, no_weights_Bs = self.get_model_preds(
                X, no_weights_pls_models, last_only=True
            )
            weights_one_wls_pred, weights_one_wls_B = self.fit_predict_wls(
                X=X,
                Y=Y,
                sample_weight=weights_one,
                center_X=center_X,
                center_Y=center_Y,
                scale_X=scale_X,
                scale_Y=scale_Y,
            )
            weights_point_five_wls_pred, weights_point_five_wls_B = (
                self.fit_predict_wls(
                    X=X,
                    Y=Y,
                    sample_weight=weights_point_five,
                    center_X=center_X,
                    center_Y=center_Y,
                    scale_X=scale_X,
                    scale_Y=scale_Y,
                )
            )
            ols_pred, ols_B = self.fit_predict_ols(
                X=X,
                Y=Y,
                center_X=center_X,
                center_Y=center_Y,
                scale_X=scale_X,
                scale_Y=scale_Y,
            )

            # Check that all are equal
            err_msg = (
                f"Center_X: {center_X}, Center_Y: {center_Y}, "
                f"Scale_X: {scale_X}, Scale_Y: {scale_Y}"
            )
            assert_allclose(
                weights_one_wls_pred,
                ols_pred,
                atol=pred_atol,
                rtol=pred_rtol,
                err_msg=err_msg,
            )
            assert_allclose(
                weights_one_wls_B,
                ols_B,
                atol=pred_atol,
                rtol=pred_rtol,
                err_msg=err_msg,
            )
            assert_allclose(
                weights_point_five_wls_pred,
                ols_pred,
                atol=pred_atol,
                rtol=pred_rtol,
                err_msg=err_msg,
            )
            assert_allclose(
                weights_point_five_wls_B,
                ols_B,
                atol=pred_atol,
                rtol=pred_rtol,
                err_msg=err_msg,
            )

            for pred, B in zip(weights_one_preds, weights_one_Bs):
                assert_allclose(
                    pred, ols_pred, atol=pred_atol, rtol=pred_rtol, err_msg=err_msg
                )
                assert_allclose(B, ols_B, atol=B_atol, rtol=B_rtol, err_msg=err_msg)
            for pred, B in zip(weights_point_five_preds, weights_point_five_Bs):
                assert_allclose(
                    pred, ols_pred, atol=pred_atol, rtol=pred_rtol, err_msg=err_msg
                )
                assert_allclose(B, ols_B, atol=B_atol, rtol=B_rtol, err_msg=err_msg)
            for pred, B in zip(no_weights_preds, no_weights_Bs):
                assert_allclose(
                    pred, ols_pred, atol=pred_atol, rtol=pred_rtol, err_msg=err_msg
                )
                assert_allclose(B, ols_B, atol=B_atol, rtol=B_rtol, err_msg=err_msg)

            self.check_wpls_max_components_eq_to_wls(
                pls_preds=weights_one_preds,
                wls_pred=weights_one_wls_pred,
                pls_Bs=weights_one_Bs,
                wls_B=weights_one_wls_B,
                pred_atol=wls_pred_atol,
                pred_rtol=wls_pred_rtol,
                B_atol=wls_B_atol,
                B_rtol=wls_B_rtol,
                center_X=center_X,
                center_Y=center_Y,
                scale_X=scale_X,
                scale_Y=scale_Y,
            )

    def check_wpls_zero_weights(
        self,
        X,
        Y,
        sample_weight,
        pred_atol,
        pred_rtol,
        B_atol,
        B_rtol,
        wls_pred_atol,
        wls_pred_rtol,
        wls_B_atol,
        wls_B_rtol,
    ):
        center_Xs = [False, True]
        center_Ys = [False, True]
        scale_Xs = [False, True]
        scale_Ys = [False, True]
        center_scale_combinations = product(center_Xs, center_Ys, scale_Xs, scale_Ys)
        # Set every 10th weight to zero
        weights_zero = sample_weight.copy()
        weights_zero[::10] = 0

        reduced_X = X[weights_zero != 0]
        reduced_Y = Y[weights_zero != 0]
        reduced_weights = sample_weight[weights_zero != 0]
        n_components = min(X.shape[0], X.shape[1])
        for center_X, center_Y, scale_X, scale_Y in center_scale_combinations:
            pls_models_reduced_input = self.fit_models(
                X=reduced_X,
                Y=reduced_Y,
                n_components=n_components,
                center_X=center_X,
                center_Y=center_Y,
                scale_X=scale_X,
                scale_Y=scale_Y,
                sample_weight=reduced_weights,
            )
            pls_preds_reduced_input, pls_Bs_reduced_input = self.get_model_preds(
                X, pls_models_reduced_input
            )
            pls_models = self.fit_models(
                X=X,
                Y=Y,
                n_components=n_components,
                center_X=center_X,
                center_Y=center_Y,
                scale_X=scale_X,
                scale_Y=scale_Y,
                sample_weight=weights_zero,
            )
            pls_preds, pls_Bs = self.get_model_preds(X, pls_models)

            # Check that the predictions are equal
            for i, (pred_reduced_input, pred) in enumerate(
                zip(pls_preds_reduced_input, pls_preds)
            ):
                err_msg = (
                    f"Model {i}, Center_X: {center_X}, Center_Y: "
                    f"{center_Y}, Scale_X: {scale_X}, Scale_Y: {scale_Y}"
                )
                assert_allclose(
                    pred_reduced_input,
                    pred,
                    atol=pred_atol,
                    rtol=pred_rtol,
                    err_msg=err_msg,
                )

            # Check that the B matrices are equal
            for B_reduced_input, B in zip(pls_Bs_reduced_input, pls_Bs):
                assert_allclose(
                    B_reduced_input,
                    B,
                    atol=B_atol,
                    rtol=B_rtol,
                    err_msg=err_msg,
                )

            last_pls_preds, last_pls_Bs = self.get_model_preds(
                X, pls_models, last_only=True
            )
            wls_pred, wls_B = self.fit_predict_wls(
                X=X,
                Y=Y,
                sample_weight=weights_zero,
                center_X=center_X,
                center_Y=center_Y,
                scale_X=scale_X,
                scale_Y=scale_Y,
            )
            self.check_wpls_max_components_eq_to_wls(
                pls_preds=last_pls_preds,
                wls_pred=wls_pred,
                pls_Bs=last_pls_Bs,
                wls_B=wls_B,
                pred_atol=wls_pred_atol,
                pred_rtol=wls_pred_rtol,
                B_atol=wls_B_atol,
                B_rtol=wls_B_rtol,
                center_X=center_X,
                center_Y=center_Y,
                scale_X=scale_X,
                scale_Y=scale_Y,
            )

    def test_wpls_1(self):
        """
        Description
        -----------
        This test loads input predictor variables, a single target variable, and weights
        for the weighted PLS algorithm. It then calls the `check_wpls_zero_weights` and
        `check_wpls_constant_weights` methods, both of which call
        `check_wpls_max_components_eq_to_wls`. All three methods validate the results
        of the weighted PLS algorithms.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(["Protein"])
        random_weights = self.load_weights(None)
        # Decrease the amount of samples and features in the interest of time.
        step = 100
        cutoff = 10
        X = X[::step, :cutoff]
        Y = Y[::step]
        random_weights = random_weights[::step]

        assert Y.shape[1] == 1

        self.check_wpls_zero_weights(
            X,
            Y,
            random_weights,
            pred_atol=1e-5,
            pred_rtol=1e-5,
            B_atol=5e-3,
            B_rtol=5e-3,
            wls_pred_atol=5e-3,
            wls_pred_rtol=5e-4,
            wls_B_atol=0.85,
            wls_B_rtol=0.02,
        )

        self.check_wpls_constant_weights(
            X,
            Y,
            pred_atol=5e-3,
            pred_rtol=5e-4,
            B_atol=0.85,
            B_rtol=0.02,
            wls_pred_atol=5e-3,
            wls_pred_rtol=5e-4,
            wls_B_atol=0.85,
            wls_B_rtol=0.02,
        )

    # JAX will issue a warning if os.fork() is called as JAX is incompatible with
    # multi-threaded code. os.fork() is called by the  other cross-validation
    # algorithms. However, there is no interaction between the JAX and the other
    # algorithms, so we can safely ignore this warning.
    @pytest.mark.filterwarnings(
        "ignore",
        category=RuntimeWarning,
        message="os.fork() was called. os.fork() is"
        " incompatible with multithreaded code, and JAX is"
        " multithreaded, so this will likely lead to a"
        " deadlock.",
    )
    def test_wpls_2_m_less_k(self):
        """
        Description
        -----------
        This test loads input predictor variables, multiple target variables (where M
        is less than K), and weights for the weighted PLS algorithm. It then calls the
        `check_wpls_zero_weights` and `check_wpls_constant_weights` methods, both of
        which call `check_wpls_max_components_eq_to_wls`. All three methods validate
        the results of the weighted PLS algorithms.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Moisture",
                "Protein",
            ]
        )
        random_weights = self.load_weights(None)
        step = 100
        cutoff = 10
        X = X[::step, :cutoff]
        Y = Y[::step]
        random_weights = random_weights[::step]

        assert Y.shape[1] > 1
        assert Y.shape[1] < X.shape[1]

        self.check_wpls_zero_weights(
            X,
            Y,
            random_weights,
            pred_atol=1e-3,
            pred_rtol=5e-5,
            B_atol=5e-3,
            B_rtol=5e-3,
            wls_pred_atol=5e-3,
            wls_pred_rtol=5e-4,
            wls_B_atol=0.85,
            wls_B_rtol=0.02,
        )

        self.check_wpls_constant_weights(
            X,
            Y,
            pred_atol=5e-3,
            pred_rtol=5e-4,
            B_atol=0.85,
            B_rtol=0.02,
            wls_pred_atol=5e-3,
            wls_pred_rtol=5e-4,
            wls_B_atol=0.85,
            wls_B_rtol=0.02,
        )

    def test_wpls_2_m_eq_k(self):
        """
        Description
        -----------
        This test loads input predictor variables, multiple target variables (where M
        is equal to K), and weights for the weighted PLS algorithm. It then calls the
        `check_wpls_zero_weights` and `check_wpls_constant_weights` methods, both of
        which call `check_wpls_max_components_eq_to_wls`. All three methods validate
        the results of the weighted PLS algorithms.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Moisture",
                "Protein",
            ]
        )
        random_weights = self.load_weights(None)
        # Decrease the amount of samples in the interest of time.
        step = 100
        X = X[::step, :2]
        Y = Y[::step]
        random_weights = random_weights[::step]

        assert Y.shape[1] > 1
        assert Y.shape[1] == X.shape[1]

        self.check_wpls_zero_weights(
            X,
            Y,
            random_weights,
            pred_atol=1e-5,
            pred_rtol=1e-5,
            B_atol=5e-3,
            B_rtol=5e-3,
            wls_pred_atol=5e-3,
            wls_pred_rtol=5e-4,
            wls_B_atol=0.85,
            wls_B_rtol=0.02,
        )

        self.check_wpls_constant_weights(
            X,
            Y,
            pred_atol=5e-3,
            pred_rtol=5e-4,
            B_atol=0.85,
            B_rtol=0.02,
            wls_pred_atol=5e-3,
            wls_pred_rtol=5e-4,
            wls_B_atol=0.85,
            wls_B_rtol=0.02,
        )

    def test_wpls_2_m_greater_k(self):
        """
        Description
        -----------
        This test loads input predictor variables, multiple target variables (where M
        is greater than K), and weights for the weighted PLS algorithm. It then calls
        the `check_wpls_zero_weights` and `check_wpls_constant_weights` methods, both
        of which call `check_wpls_max_components_eq_to_wls`. All three methods validate
        the results of the weighted PLS algorithms.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Rye_Midsummer",
                "Wheat_H1",
                "Wheat_H3",
                "Wheat_H4",
            ]
        )
        random_weights = self.load_weights(None)
        # Decrease the amount of samples in the interest of time
        step = 100
        cutoff = 3
        X = X[::step, :cutoff]
        Y = Y[::step]
        random_weights = random_weights[::step]

        assert Y.shape[1] > 1
        assert Y.shape[1] > X.shape[1]

        self.check_wpls_zero_weights(
            X,
            Y,
            random_weights,
            pred_atol=1e-5,
            pred_rtol=1e-5,
            B_atol=5e-3,
            B_rtol=5e-3,
            wls_pred_atol=5e-3,
            wls_pred_rtol=5e-4,
            wls_B_atol=0.85,
            wls_B_rtol=0.02,
        )

        self.check_wpls_constant_weights(
            X,
            Y,
            pred_atol=5e-3,
            pred_rtol=5e-4,
            B_atol=0.85,
            B_rtol=0.02,
            wls_pred_atol=5e-3,
            wls_pred_rtol=5e-4,
            wls_B_atol=0.85,
            wls_B_rtol=0.02,
        )

    def check_weighted_cross_val_with_preprocessing(
        self, X, Y, sample_weight, splits, atol, rtol
    ):
        center_Xs = [False, True]
        center_Ys = [False, True]
        scale_Xs = [False, True]
        scale_Ys = [False, True]
        center_scale_combinations = product(center_Xs, center_Ys, scale_Xs, scale_Ys)
        n_components = min(X.shape[0], X.shape[1])
        unique_splits = np.unique(splits)
        for center_X, center_Y, scale_X, scale_Y in center_scale_combinations:
            models = self.get_models(
                center_X=center_X,
                center_Y=center_Y,
                scale_X=scale_X,
                scale_Y=scale_Y,
                fast_cv=True,
            )

            nppls_alg_1_rmses_per_component = None
            nppls_alg_2_rmses_per_component = None
            fast_cv_nppls_alg_1_rmses_per_component = None
            fast_cv_nppls_alg_2_rmses_per_component = None
            jax_fast_cv_nppls_alg_1_rmses_per_component = None
            jax_fast_cv_nppls_alg_2_rmses_per_component = None
            nppls_alg_1_max_stable_components = []
            nppls_alg_2_max_stable_components = []
            for model in models:
                if isinstance(model, (JAX_Alg_1, JAX_Alg_2)):
                    results = model.cross_validate(
                        X=X,
                        Y=Y,
                        A=n_components,
                        folds=splits,
                        preprocessing_function=self.jax_snv,
                        metric_function=self.jax_rmse_per_component,
                        metric_names=["RMSE"],
                        sample_weight=sample_weight,
                    )
                    cv_rmses_per_component = [
                        results["RMSE"][split] for split in unique_splits
                    ]
                elif isinstance(model, NpPLS):
                    results = model.cross_validate(
                        X=X,
                        Y=Y,
                        A=n_components,
                        folds=splits,
                        preprocessing_function=self.snv,
                        metric_function=self.rmse_per_component,
                        sample_weight=sample_weight,
                        n_jobs=2,
                    )
                    cv_rmses_per_component = [results[split] for split in unique_splits]
                    if model.algorithm == 1:
                        nppls_alg_1_rmses_per_component = cv_rmses_per_component
                    elif model.algorithm == 2:
                        nppls_alg_2_rmses_per_component = cv_rmses_per_component
                elif isinstance(model, FastCVPLS):
                    snv_X = self._snv(X)
                    results = model.cross_validate(
                        X=snv_X,
                        Y=Y,
                        A=n_components,
                        folds=splits,
                        metric_function=self.rmse_per_component,
                        sample_weight=sample_weight,
                        n_jobs=-2,
                    )
                    cv_rmses_per_component = [results[split] for split in unique_splits]
                    if model.algorithm == 1:
                        fast_cv_nppls_alg_1_rmses_per_component = cv_rmses_per_component
                    elif model.algorithm == 2:
                        fast_cv_nppls_alg_2_rmses_per_component = cv_rmses_per_component
                    continue
                elif isinstance(model, JaxFastCVPLS):
                    # Fast CV does not take a preprocessing_function; SNV is row-wise, so
                    # pre-apply it (as for the NumPy fast CV). Metric must be JAX-traceable.
                    snv_X = self._snv(X)
                    results = model.cross_validate(
                        X=snv_X,
                        Y=Y,
                        A=n_components,
                        folds=splits,
                        metric_function=self.jax_rmse_per_component,
                        sample_weight=sample_weight,
                        show_progress=False,
                    )
                    cv_rmses_per_component = [
                        np.asarray(results[split]) for split in unique_splits
                    ]
                    if model.algorithm == 1:
                        jax_fast_cv_nppls_alg_1_rmses_per_component = (
                            cv_rmses_per_component
                        )
                    elif model.algorithm == 2:
                        jax_fast_cv_nppls_alg_2_rmses_per_component = (
                            cv_rmses_per_component
                        )
                    continue
                else:
                    raise ValueError(f"Model {model} not recognized.")

                for i, split in enumerate(unique_splits):
                    X_train = X[splits != split]
                    Y_train = Y[splits != split]
                    X_val = X[splits == split]
                    Y_val = Y[splits == split]
                    X_train, Y_train, X_val, Y_val = self.snv(
                        X_train, Y_train, X_val, Y_val
                    )
                    weights_train = sample_weight[splits != split]
                    weights_val = sample_weight[splits == split]
                    model.fit(X_train, Y_train, n_components, weights_train)
                    direct_preds = model.predict(X_val)
                    if isinstance(model, (JAX_Alg_1, JAX_Alg_2)):
                        direct_rmses_per_component = self.jax_rmse_per_component(
                            Y_val, direct_preds, weights_val
                        )
                    else:
                        direct_rmses_per_component = self.rmse_per_component(
                            Y_val, direct_preds, weights_val
                        )
                    max_stable_components = model.max_stable_components
                    # SNV removes the mean, so we are losing one component
                    if (
                        max_stable_components is None
                        or max_stable_components == model.A
                    ):
                        max_stable_components = model.A - 1

                    if isinstance(model, NpPLS):
                        if model.algorithm == 1:
                            nppls_alg_1_max_stable_components.append(
                                max_stable_components
                            )
                        elif model.algorithm == 2:
                            nppls_alg_2_max_stable_components.append(
                                max_stable_components
                            )

                    err_msg = (
                        f"Model {model}, split_idx: {i}, Center_X: {center_X},"
                        f"Center_Y: {center_Y}, Scale_X: {scale_X}, Scale_Y: {scale_Y}"
                    )

                    assert_allclose(
                        cv_rmses_per_component[i][:max_stable_components],
                        direct_rmses_per_component[:max_stable_components],
                        atol=atol,
                        rtol=rtol,
                        err_msg=err_msg,
                    )

            nppls_alg_1_max_stable_components = np.array(
                nppls_alg_1_max_stable_components
            )
            nppls_alg_2_max_stable_components = np.array(
                nppls_alg_2_max_stable_components
            )
            fast_cv_nppls_alg_1_rmses_per_component = np.array(
                fast_cv_nppls_alg_1_rmses_per_component
            )
            fast_cv_nppls_alg_2_rmses_per_component = np.array(
                fast_cv_nppls_alg_2_rmses_per_component
            )
            jax_fast_cv_nppls_alg_1_rmses_per_component = np.array(
                jax_fast_cv_nppls_alg_1_rmses_per_component
            )
            jax_fast_cv_nppls_alg_2_rmses_per_component = np.array(
                jax_fast_cv_nppls_alg_2_rmses_per_component
            )

            for i in range(len(unique_splits)):
                assert_allclose(
                    nppls_alg_1_rmses_per_component[i][
                        : nppls_alg_1_max_stable_components[i]
                    ],
                    fast_cv_nppls_alg_1_rmses_per_component[i][
                        : nppls_alg_1_max_stable_components[i]
                    ],
                )
                assert_allclose(
                    nppls_alg_2_rmses_per_component[i][
                        : nppls_alg_2_max_stable_components[i]
                    ],
                    fast_cv_nppls_alg_2_rmses_per_component[i][
                        : nppls_alg_2_max_stable_components[i]
                    ],
                )
                assert_allclose(
                    nppls_alg_1_rmses_per_component[i][
                        : nppls_alg_1_max_stable_components[i]
                    ],
                    fast_cv_nppls_alg_2_rmses_per_component[i][
                        : nppls_alg_2_max_stable_components[i]
                    ],
                )
                assert_allclose(
                    nppls_alg_1_rmses_per_component[i][
                        : nppls_alg_1_max_stable_components[i]
                    ],
                    jax_fast_cv_nppls_alg_1_rmses_per_component[i][
                        : nppls_alg_1_max_stable_components[i]
                    ],
                )
                assert_allclose(
                    nppls_alg_2_rmses_per_component[i][
                        : nppls_alg_2_max_stable_components[i]
                    ],
                    jax_fast_cv_nppls_alg_2_rmses_per_component[i][
                        : nppls_alg_2_max_stable_components[i]
                    ],
                )
                assert_allclose(
                    nppls_alg_1_rmses_per_component[i][
                        : nppls_alg_1_max_stable_components[i]
                    ],
                    jax_fast_cv_nppls_alg_2_rmses_per_component[i][
                        : nppls_alg_2_max_stable_components[i]
                    ],
                )

    # We are probably fitting too many components here. But we do not care.
    @pytest.mark.filterwarnings(
        "ignore", category=UserWarning, match="X weight is close to zero"
    )
    def test_weighted_cross_val_with_preprocessing_pls_1(self):
        """
        Description
        -----------
        This test loads input predictor variables, a single target variable, weights,
        and split indices for cross-validation. It then calls the
        `check_weighted_cross_val_with_preprocessing` method to validate the
        cross-validation results for the PLS algorithms with preprocessing.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(["Protein"])
        splits = self.load_Y(["split"]).squeeze().astype(np.int64)
        # Check that split contains integers from 0 to n_splits - 1. This is not
        # necessary for the cross validation methods but it is necessary for the check
        # we are performing.
        assert np.all(np.unique(splits) == np.arange(splits.max() + 1))
        random_weights = self.load_weights(None)
        # Decrease the amount of samples and features in the interest of time.
        step = 100
        cutoff = 10
        X = X[::step, :cutoff]
        Y = Y[::step]
        splits = splits[::step]
        random_weights = random_weights[::step]
        assert Y.shape[1] == 1
        self.check_weighted_cross_val_with_preprocessing(
            X, Y, random_weights, splits, atol=1e-8, rtol=1e-7
        )

    # We are probably fitting too many components here. But we do not care.
    @pytest.mark.filterwarnings(
        "ignore", category=UserWarning, match="X weight is close to zero"
    )
    def test_weighted_cross_val_with_preprocessing_pls_2_m_less_k(self):
        """
        Description
        -----------
        This test loads input predictor variables, multiple target variables (where M
        is less than K), weights, and split indices for cross-validation. It then calls
        the `check_weighted_cross_val_with_preprocessing` method to validate the
        cross-validation results for the PLS algorithms with preprocessing.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Moisture",
                "Protein",
            ]
        )
        splits = self.load_Y(["split"]).squeeze().astype(np.int64)
        # Check that split contains integers from 0 to n_splits - 1. This is not
        # necessary for the cross validation methods but it is necessary for the check
        # we are performing.
        assert np.all(np.unique(splits) == np.arange(splits.max() + 1))
        random_weights = self.load_weights(None)
        # Decrease the amount of samples and features in the interest of time.
        step = 100
        cutoff = 10
        X = X[::step, :cutoff]
        Y = Y[::step]
        splits = splits[::step]
        random_weights = random_weights[::step]
        assert Y.shape[1] > 1
        assert Y.shape[1] < X.shape[1]
        self.check_weighted_cross_val_with_preprocessing(
            X, Y, random_weights, splits, atol=1e-7, rtol=1e-7
        )

    # We are probably fitting too many components here. But we do not care.
    @pytest.mark.filterwarnings(
        "ignore", category=UserWarning, match="X weight is close to zero"
    )
    def test_weighted_cross_val_with_preprocessing_pls_2_m_eq_k(self):
        """
        Description
        -----------
        This test loads input predictor variables, multiple target variables (where M
        is equal to K), weights, and split indices for cross-validation. It then calls
        the `check_weighted_cross_val_with_preprocessing` method to validate the
        cross-validation results for the PLS algorithms with preprocessing.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Moisture",
                "Protein",
            ]
        )
        splits = self.load_Y(["split"]).squeeze().astype(np.int64)
        # Check that split contains integers from 0 to n_splits - 1. This is not
        # necessary for the cross validation methods but it is necessary for the check
        # we are performing.
        assert np.all(np.unique(splits) == np.arange(splits.max() + 1))
        random_weights = self.load_weights(None)
        # Decrease the amount of samples and features in the interest of time.
        step = 100
        cutoff = 2
        X = X[::step, :cutoff]
        Y = Y[::step]
        splits = splits[::step]
        random_weights = random_weights[::step]
        assert Y.shape[1] > 1
        assert Y.shape[1] == X.shape[1]
        self.check_weighted_cross_val_with_preprocessing(
            X, Y, random_weights, splits, atol=1e-7, rtol=1e-7
        )

    @pytest.mark.filterwarnings(
        "ignore", category=UserWarning, match="X weight is close to zero"
    )
    def test_weighted_cross_val_with_preprocessing_pls_2_m_greater_k(self):
        """
        Description
        -----------
        This test loads input predictor variables, multiple target variables (where M
        is greater than K), weights, and split indices for cross-validation. It then
        calls the `check_weighted_cross_val_with_preprocessing` method to validate the
        cross-validation results for the PLS algorithms with preprocessing.

        Returns
        -------
        None
        """

        X = self.load_X()
        Y = self.load_Y(
            [
                "Rye_Midsummer",
                "Wheat_H1",
                "Wheat_H3",
                "Wheat_H4",
            ]
        )
        splits = self.load_Y(["split"]).squeeze().astype(np.int64)
        # Check that split contains integers from 0 to n_splits - 1. This is not
        # necessary for the cross validation methods but it is necessary for the check
        # we are performing.
        assert np.all(np.unique(splits) == np.arange(splits.max() + 1))
        random_weights = self.load_weights(None)
        # Decrease the amount of samples and features in the interest of time.
        step = 100
        cutoff = 3
        X = X[::step, :cutoff]
        Y = Y[::step]
        splits = splits[::step]
        random_weights = random_weights[::step]
        assert Y.shape[1] > 1
        assert Y.shape[1] > X.shape[1]
        self.check_weighted_cross_val_with_preprocessing(
            X, Y, random_weights, splits, atol=1e-7, rtol=1e-7
        )

    def check_nonnegative_weights(self, X, Y, sample_weight, splits):
        models = self.get_models(
            center_X=True,
            center_Y=True,
            scale_X=True,
            scale_Y=True,
            fast_cv=True,
        )

        match_str = "Weights must be non-negative."

        for model in models:
            if isinstance(model, (FastCVPLS, JaxFastCVPLS)):
                # The fast cross-validation classes have no fit method
                continue
            # Assert that a ValueError is raised when sample_weight are negative
            with pytest.raises(ValueError, match=match_str):
                model.fit(
                    X=X,
                    Y=Y,
                    A=min(X.shape[0], X.shape[1]),
                    sample_weight=sample_weight,
                )

        for model in models:
            with pytest.raises(ValueError, match=match_str):
                if isinstance(model, (JAX_Alg_1, JAX_Alg_2)):
                    model.cross_validate(
                        X=X,
                        Y=Y,
                        A=min(X.shape[0], X.shape[1]),
                        folds=splits,
                        metric_function=self.jax_rmse_per_component,
                        metric_names=["RMSE"],
                        sample_weight=sample_weight,
                    )
                elif isinstance(model, JaxFastCVPLS):
                    model.cross_validate(
                        X=X,
                        Y=Y,
                        A=min(X.shape[0], X.shape[1]),
                        folds=splits,
                        metric_function=self.jax_rmse_per_component,
                        sample_weight=sample_weight,
                        show_progress=False,
                    )
                else:
                    model.cross_validate(
                        X=X,
                        Y=Y,
                        A=min(X.shape[0], X.shape[1]),
                        folds=splits,
                        metric_function=self.rmse_per_component,
                        sample_weight=sample_weight,
                    )

    def test_nonnegative_weights(self):
        """
        Description
        -----------
        This test loads input predictor variables, a single target variable, weights,
        and split indices for cross-validation. It then calls the
        `check_nonnegative_weights` method to validate that the PLS algorithms raise a
        ValueError when negative weights are provided.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(["Protein"])
        splits = self.load_Y(["split"]).squeeze().astype(np.int64)
        # Check that split contains integers from 0 to n_splits - 1. This is not
        # necessary for the cross validation methods but it is necessary for the check
        # we are performing.
        assert np.all(np.unique(splits) == np.arange(splits.max() + 1))
        random_weights = self.load_weights(None)

        # Set the last weight to a negative value and check that it raises an error.
        step = 100
        cutoff = 10
        X = X[::step, :cutoff]
        Y = Y[::step]
        splits = splits[::step]
        random_weights = random_weights[::step]
        random_weights[-1] = -1
        assert Y.shape[1] == 1

        self.check_nonnegative_weights(X, Y, random_weights, splits)

    def check_transform(self, X, Y, sample_weight, fit_transform, atol, rtol):
        center_Xs = [False, True]
        center_Ys = [False, True]
        scale_Xs = [False, True]
        scale_Ys = [False, True]
        center_scale_combinations = product(center_Xs, center_Ys, scale_Xs, scale_Ys)
        n_components = min(X.shape[0], X.shape[1])
        for center_X, center_Y, scale_X, scale_Y in center_scale_combinations:
            if fit_transform:
                (
                    np_pls_alg_1,
                    np_pls_alg_2,
                    jax_pls_alg_1,
                    jax_pls_alg_2,
                ) = self.get_models(
                    center_X=center_X,
                    center_Y=center_Y,
                    scale_X=scale_X,
                    scale_Y=scale_Y,
                    # Match scikit-learn PLSRegression (ddof=1) for the SkPLS
                    # comparison; the repo default is now ddof=0.
                    ddof=1,
                    fast_cv=False,
                )
            else:
                (
                    np_pls_alg_1,
                    np_pls_alg_2,
                    jax_pls_alg_1,
                    jax_pls_alg_2,
                ) = self.fit_models(
                    X=X,
                    Y=Y,
                    n_components=n_components,
                    center_X=center_X,
                    center_Y=center_Y,
                    scale_X=scale_X,
                    scale_Y=scale_Y,
                    sample_weight=sample_weight,
                    return_sk_pls=False,
                )
            use_sk = (
                center_X
                and center_Y
                and (scale_X == scale_Y)
                and (sample_weight is None)
            )

            for nc in range(1, n_components + 1):
                if fit_transform:
                    np_pls_alg_1_transformed_X, np_pls_alg_1_transformed_Y = (
                        np_pls_alg_1.fit_transform(
                            X=X, Y=Y, A=nc, sample_weight=sample_weight
                        )
                    )
                else:
                    np_pls_alg_1_transformed_X, np_pls_alg_1_transformed_Y = (
                        np_pls_alg_1.transform(X=X, Y=Y, n_components=nc)
                    )

                if use_sk:
                    sk_pls = SkPLS(n_components=nc, scale=scale_X)
                    sk_transformed_X, sk_transformed_Y = sk_pls.fit_transform(X, Y)
                    assert_allclose(
                        np.abs(np_pls_alg_1_transformed_X),
                        np.abs(sk_transformed_X),
                        atol=atol,
                        rtol=rtol,
                        err_msg=f"Model NpPLS Alg 1, Center_X: {center_X}, Center_Y: "
                        f"{center_Y}, Scale_X: {scale_X}, Scale_Y: {scale_Y}"
                        f", n_components: {nc}",
                    )
                    assert_allclose(
                        np.abs(np_pls_alg_1_transformed_Y),
                        np.abs(sk_transformed_Y),
                        atol=atol,
                        rtol=rtol,
                        err_msg=f"Model NpPLS Alg 1, Center_X: {center_X}, Center_Y: "
                        f"{center_Y}, Scale_X: {scale_X}, Scale_Y: {scale_Y}"
                        f", n_components: {nc}",
                    )

                for model in [
                    np_pls_alg_2,
                    jax_pls_alg_1,
                    jax_pls_alg_2,
                ]:
                    if fit_transform:
                        transformed_X, transformed_Y = model.fit_transform(
                            X=X, Y=Y, A=nc, sample_weight=sample_weight
                        )
                    else:
                        transformed_X, transformed_Y = model.transform(
                            X=X, Y=Y, n_components=nc
                        )

                    err_msg = (
                        f"Model {model}, Center_X: {center_X}, Center_Y: "
                        f"{center_Y}, Scale_X: {scale_X}, Scale_Y: {scale_Y}"
                        f", n_components: {nc}"
                    )

                    assert_allclose(
                        np.abs(transformed_X),
                        np.abs(np_pls_alg_1_transformed_X),
                        atol=atol,
                        rtol=rtol,
                        err_msg=err_msg,
                    )
                    assert_allclose(
                        np.abs(transformed_Y),
                        np.abs(np_pls_alg_1_transformed_Y),
                        atol=atol,
                        rtol=rtol,
                        err_msg=err_msg,
                    )

    def test_transform_pls_1(self):
        """
        Description
        -----------
        This test loads input predictor variables and a single target variable. It then
        calls the `check_transform` method to validate the transform method of the PLS
        algorithms.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(["Protein"])
        sample_weight = self.load_weights(None)
        # Decrease the amount of samples and features in the interest of time.
        step = 100
        cutoff = 10
        X = X[::step, :cutoff]
        Y = Y[::step]
        sample_weight = sample_weight[::step]

        assert Y.shape[1] == 1

        self.check_transform(X, Y, None, fit_transform=False, atol=1e-6, rtol=1e-6)
        self.check_transform(X, Y, None, fit_transform=True, atol=1e-6, rtol=1e-6)
        self.check_transform(
            X, Y, sample_weight, fit_transform=False, atol=1e-6, rtol=1e-6
        )
        self.check_transform(
            X, Y, sample_weight, fit_transform=True, atol=1e-6, rtol=1e-6
        )

    def test_transform_pls_2_m_less_k(self):
        """
        Description
        -----------
        This test loads input predictor variables and multiple target variables (where M
        is less than K). It then calls the `check_transform` method to validate the
        transform method of the PLS algorithms.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Moisture",
                "Protein",
            ]
        )
        sample_weight = self.load_weights(None)
        step = 100
        cutoff = 10
        X = X[::step, :cutoff]
        Y = Y[::step]
        sample_weight = sample_weight[::step]

        assert Y.shape[1] > 1
        assert Y.shape[1] < X.shape[1]

        self.check_transform(X, Y, None, fit_transform=False, atol=5e-4, rtol=5e-4)
        self.check_transform(X, Y, None, fit_transform=True, atol=5e-4, rtol=5e-4)
        self.check_transform(
            X, Y, sample_weight, fit_transform=False, atol=5e-4, rtol=5e-4
        )
        self.check_transform(
            X, Y, sample_weight, fit_transform=True, atol=5e-4, rtol=5e-4
        )

    def test_transform_pls_2_m_eq_k(self):
        """
        Description
        -----------
        This test loads input predictor variables and multiple target variables (where M
        is equal to K). It then calls the `check_transform` method to validate the
        transform method of the PLS algorithms.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Moisture",
                "Protein",
            ]
        )
        sample_weight = self.load_weights(None)
        step = 100
        cutoff = 2
        X = X[::step, :cutoff]
        Y = Y[::step]
        sample_weight = sample_weight[::step]

        assert Y.shape[1] > 1
        assert Y.shape[1] == X.shape[1]

        self.check_transform(X, Y, None, fit_transform=False, atol=1e-6, rtol=1e-6)
        self.check_transform(X, Y, None, fit_transform=True, atol=1e-6, rtol=1e-6)
        self.check_transform(
            X, Y, sample_weight, fit_transform=False, atol=1e-6, rtol=1e-6
        )
        self.check_transform(
            X, Y, sample_weight, fit_transform=True, atol=1e-6, rtol=1e-6
        )

    def test_transform_pls_2_m_greater_k(self):
        """
        Description
        -----------
        This test loads input predictor variables and multiple target variables (where M
        is greater than K). It then calls the `check_transform` method to validate the
        transform method of the PLS algorithms.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Rye_Midsummer",
                "Wheat_H1",
                "Wheat_H3",
                "Wheat_H4",
            ]
        )
        sample_weight = self.load_weights(None)
        step = 100
        cutoff = 3
        X = X[::step, :cutoff]
        Y = Y[::step]
        sample_weight = sample_weight[::step]

        assert Y.shape[1] > 1
        assert Y.shape[1] > X.shape[1]

        self.check_transform(X, Y, None, fit_transform=False, atol=1e-6, rtol=1e-6)
        self.check_transform(X, Y, None, fit_transform=True, atol=1e-6, rtol=1e-6)
        self.check_transform(
            X, Y, sample_weight, fit_transform=False, atol=1e-6, rtol=1e-6
        )
        self.check_transform(
            X, Y, sample_weight, fit_transform=True, atol=1e-6, rtol=1e-6
        )

    def check_inverse_transform(self, X, Y, sample_weight, atol, rtol):
        center_Xs = [False, True]
        center_Ys = [False, True]
        scale_Xs = [False, True]
        scale_Ys = [False, True]
        center_scale_combinations = product(center_Xs, center_Ys, scale_Xs, scale_Ys)
        n_components = min(X.shape[0], X.shape[1])
        for center_X, center_Y, scale_X, scale_Y in center_scale_combinations:
            (
                np_pls_alg_1,
                np_pls_alg_2,
                jax_pls_alg_1,
                jax_pls_alg_2,
            ) = self.fit_models(
                X=X,
                Y=Y,
                n_components=n_components,
                center_X=center_X,
                center_Y=center_Y,
                scale_X=scale_X,
                scale_Y=scale_Y,
                sample_weight=sample_weight,
                return_sk_pls=False,
            )

            use_sk = (
                center_X
                and center_Y
                and (scale_X == scale_Y)
                and (sample_weight is None)
            )

            for nc in range(1, n_components + 1):
                np_pls_alg_1_transformed_X, np_pls_alg_1_transformed_Y = (
                    np_pls_alg_1.transform(X=X, Y=Y, n_components=nc)
                )
                (
                    np_pls_alg_1_inverse_transformed_X,
                    np_pls_alg_1_inverse_transformed_Y,
                ) = np_pls_alg_1.inverse_transform(
                    T=np_pls_alg_1_transformed_X,
                    U=np_pls_alg_1_transformed_Y,
                )

                if use_sk:
                    sk_pls = SkPLS(n_components=nc, scale=scale_X)
                    sk_transformed_X, sk_transformed_Y = sk_pls.fit_transform(X, Y)
                    sk_inverse_transformed_X, sk_inverse_transformed_Y = (
                        sk_pls.inverse_transform(X=sk_transformed_X, y=sk_transformed_Y)
                    )
                    assert_allclose(
                        np_pls_alg_1_inverse_transformed_X,
                        sk_inverse_transformed_X,
                        atol=atol,
                        rtol=rtol,
                        err_msg=f"Model NpPLS Alg 1, Center_X: {center_X}, Center_Y: "
                        f"{center_Y}, Scale_X: {scale_X}, Scale_Y: {scale_Y}"
                        f", n_components: {nc}",
                    )
                    assert_allclose(
                        np_pls_alg_1_inverse_transformed_Y,
                        sk_inverse_transformed_Y,
                        atol=atol,
                        rtol=rtol,
                        err_msg=f"Model NpPLS Alg 1, Center_X: {center_X}, Center_Y: "
                        f"{center_Y}, Scale_X: {scale_X}, Scale_Y: {scale_Y}"
                        f", n_components: {nc}",
                    )

                for model in [
                    np_pls_alg_2,
                    jax_pls_alg_1,
                    jax_pls_alg_2,
                ]:
                    transformed_X, transformed_Y = model.transform(
                        X=X, Y=Y, n_components=nc
                    )
                    inverse_transformed_X, inverse_transformed_Y = (
                        model.inverse_transform(T=transformed_X, U=transformed_Y)
                    )

                    err_msg = (
                        f"Model {model}, Center_X: {center_X}, Center_Y: "
                        f"{center_Y}, Scale_X: {scale_X}, Scale_Y: {scale_Y}"
                        f", n_components: {nc}"
                    )

                    assert_allclose(
                        inverse_transformed_X,
                        np_pls_alg_1_inverse_transformed_X,
                        atol=atol,
                        rtol=rtol,
                        err_msg=err_msg,
                    )
                    assert_allclose(
                        inverse_transformed_Y,
                        np_pls_alg_1_inverse_transformed_Y,
                        atol=atol,
                        rtol=rtol,
                        err_msg=err_msg,
                    )

    def test_inverse_transform_pls_1(self):
        """
        Description
        -----------
        This test loads input predictor variables and a single target variable. It then
        calls the `check_inverse_transform` method to validate the inverse_transform
        method of the PLS algorithms.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(["Protein"])
        sample_weight = self.load_weights(None)
        # Decrease the amount of samples and features in the interest of time.
        step = 100
        cutoff = 10
        X = X[::step, :cutoff]
        Y = Y[::step]
        sample_weight = sample_weight[::step]

        assert Y.shape[1] == 1

        self.check_inverse_transform(X, Y, None, atol=1e-6, rtol=1e-6)
        self.check_inverse_transform(X, Y, sample_weight, atol=1e-6, rtol=1e-6)

    def test_inverse_transform_pls_2_m_less_k(self):
        """
        Description
        -----------
        This test loads input predictor variables and multiple target variables (where M
        is less than K). It then calls the `check_inverse_transform` method to validate
        the inverse_transform method of the PLS algorithms.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Moisture",
                "Protein",
            ]
        )
        sample_weight = self.load_weights(None)
        step = 100
        cutoff = 10
        X = X[::step, :cutoff]
        Y = Y[::step]
        sample_weight = sample_weight[::step]

        assert Y.shape[1] > 1
        assert Y.shape[1] < X.shape[1]

        self.check_inverse_transform(X, Y, None, atol=1e-5, rtol=1e-5)
        self.check_inverse_transform(X, Y, sample_weight, atol=1e-5, rtol=1e-5)

    def test_inverse_transform_pls_2_m_eq_k(self):
        """
        Description
        -----------
        This test loads input predictor variables and multiple target variables (where M
        is equal to K). It then calls the `check_inverse_transform` method to validate
        the inverse_transform method of the PLS algorithms.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Moisture",
                "Protein",
            ]
        )
        sample_weight = self.load_weights(None)
        step = 100
        cutoff = 2
        X = X[::step, :cutoff]
        Y = Y[::step]
        sample_weight = sample_weight[::step]

        assert Y.shape[1] > 1
        assert Y.shape[1] == X.shape[1]

        self.check_inverse_transform(X, Y, None, atol=1e-6, rtol=1e-6)
        self.check_inverse_transform(X, Y, sample_weight, atol=1e-6, rtol=1e-6)

    def test_inverse_transform_pls_2_m_greater_k(self):
        """
        Description
        -----------
        This test loads input predictor variables and multiple target variables (where M
        is greater than K). It then calls the `check_inverse_transform` method to validate
        the inverse_transform method of the PLS algorithms.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Rye_Midsummer",
                "Wheat_H1",
                "Wheat_H3",
                "Wheat_H4",
            ]
        )
        sample_weight = self.load_weights(None)
        step = 100
        cutoff = 3
        X = X[::step, :cutoff]
        Y = Y[::step]
        sample_weight = sample_weight[::step]

        assert Y.shape[1] > 1
        assert Y.shape[1] > X.shape[1]

        self.check_inverse_transform(X, Y, None, atol=1e-6, rtol=1e-6)
        self.check_inverse_transform(X, Y, sample_weight, atol=1e-6, rtol=1e-6)

    def check_transform_inverse_transform_different_shapes_X_Y(
        self, X, Y, sample_weight, atol, rtol
    ):
        center_Xs = [False, True]
        center_Ys = [False, True]
        scale_Xs = [False, True]
        scale_Ys = [False, True]
        center_scale_combinations = product(center_Xs, center_Ys, scale_Xs, scale_Ys)
        n_components = min(X.shape[0], X.shape[1])
        for center_X, center_Y, scale_X, scale_Y in center_scale_combinations:
            (
                np_pls_alg_1,
                np_pls_alg_2,
                jax_pls_alg_1,
                jax_pls_alg_2,
            ) = self.fit_models(
                X=X,
                Y=Y,
                n_components=n_components,
                center_X=center_X,
                center_Y=center_Y,
                scale_X=scale_X,
                scale_Y=scale_Y,
                sample_weight=sample_weight,
                return_sk_pls=False,
            )

            # Check that full reconstruction is flawless
            for model in [
                np_pls_alg_1,
                np_pls_alg_2,
                jax_pls_alg_1,
                jax_pls_alg_2,
            ]:
                err_msg = err_msg = (
                    f"Model {model}, Center_X: {center_X}, Center_Y: "
                    f"{center_Y}, Scale_X: {scale_X}, Scale_Y: {scale_Y}"
                )
                T, U = model.transform(X=X, Y=Y)
                reconstructed_X, reconstructed_Y = model.inverse_transform(T=T, U=U)
                assert_allclose(
                    reconstructed_X, X, atol=atol, rtol=rtol, err_msg=err_msg
                )
                if (
                    Y.shape[1] > X.shape[1]
                ):  # M > K. We can not reconstruct Y fully if it has full rank.
                    continue
                assert_allclose(
                    reconstructed_Y, Y, atol=atol, rtol=rtol, err_msg=err_msg
                )

            for X_components, Y_components in [(1, 2), (2, 1)]:
                np_pls_alg_1_transformed_X = np_pls_alg_1.transform(
                    X=X, n_components=X_components
                )
                np_pls_alg_1_transformed_Y = np_pls_alg_1.transform(
                    Y=Y, n_components=Y_components
                )
                (
                    np_pls_alg_1_inverse_transformed_X,
                    np_pls_alg_1_inverse_transformed_Y,
                ) = np_pls_alg_1.inverse_transform(
                    T=np_pls_alg_1_transformed_X,
                    U=np_pls_alg_1_transformed_Y,
                )
                for model in [
                    np_pls_alg_2,
                    jax_pls_alg_1,
                    jax_pls_alg_2,
                ]:
                    transformed_X = model.transform(X=X, n_components=X_components)
                    transformed_Y = model.transform(Y=Y, n_components=Y_components)
                    inverse_transformed_X, inverse_transformed_Y = (
                        model.inverse_transform(T=transformed_X, U=transformed_Y)
                    )

                    err_msg = (
                        f"Model {model}, Center_X: {center_X}, Center_Y: "
                        f"{center_Y}, Scale_X: {scale_X}, Scale_Y: {scale_Y}"
                    )

                    assert_allclose(
                        inverse_transformed_X,
                        np_pls_alg_1_inverse_transformed_X,
                        atol=atol,
                        rtol=rtol,
                        err_msg=err_msg,
                    )
                    assert_allclose(
                        inverse_transformed_Y,
                        np_pls_alg_1_inverse_transformed_Y,
                        atol=atol,
                        rtol=rtol,
                        err_msg=err_msg,
                    )

    def test_transform_inverse_transform_different_shapes_X_Y_pls_1(self):
        """
        Description
        -----------
        This test loads input predictor variables and multiple target variables with
        different number of features. It then calls the
        `check_transform_inverse_transform_different_shapes_X_Y` method to validate the
        transform and inverse_transform methods of the PLS algorithms.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(["Protein"])
        sample_weight = self.load_weights(None)
        # Decrease the amount of samples and features in the interest of time.
        step = 100
        cutoff = 10
        X = X[::step, :cutoff]
        Y = Y[::step]
        sample_weight = sample_weight[::step]

        assert Y.shape[1] == 1

        self.check_transform_inverse_transform_different_shapes_X_Y(
            X, Y, None, atol=1e-6, rtol=1e-6
        )
        self.check_transform_inverse_transform_different_shapes_X_Y(
            X, Y, sample_weight, atol=1e-6, rtol=1e-6
        )

    def test_transform_inverse_transform_different_shapes_X_Y_pls_2_m_less_k(self):
        """
        Description
        -----------
        This test loads input predictor variables and multiple target variables with
        different number of features. It then calls the
        `check_transform_inverse_transform_different_shapes_X_Y` method to validate the
        transform and inverse_transform methods of the PLS algorithms.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Moisture",
                "Protein",
            ]
        )
        sample_weight = self.load_weights(None)
        step = 100
        cutoff = 10
        X = X[::step, :cutoff]
        Y = Y[::step]
        sample_weight = sample_weight[::step]

        assert Y.shape[1] > 1
        assert Y.shape[1] < X.shape[1]

        self.check_transform_inverse_transform_different_shapes_X_Y(
            X, Y, None, atol=1e-5, rtol=1e-5
        )
        self.check_transform_inverse_transform_different_shapes_X_Y(
            X, Y, sample_weight, atol=1e-5, rtol=1e-5
        )

    def test_transform_inverse_transform_different_shapes_X_Y_pls_2_m_eq_k(self):
        """
        Description
        -----------
        This test loads input predictor variables and multiple target variables with
        different number of features. It then calls the
        `check_transform_inverse_transform_different_shapes_X_Y` method to validate the
        transform and inverse_transform methods of the PLS algorithms.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Moisture",
                "Protein",
            ]
        )
        sample_weight = self.load_weights(None)
        step = 100
        cutoff = 2
        X = X[::step, :cutoff]
        Y = Y[::step]
        sample_weight = sample_weight[::step]

        assert Y.shape[1] > 1
        assert Y.shape[1] == X.shape[1]

        self.check_transform_inverse_transform_different_shapes_X_Y(
            X, Y, None, atol=1e-6, rtol=1e-6
        )
        self.check_transform_inverse_transform_different_shapes_X_Y(
            X, Y, sample_weight, atol=1e-6, rtol=1e-6
        )

    def test_transform_inverse_transform_different_shapes_X_Y_pls_2_m_greater_k(self):
        """
        Description
        -----------
        This test loads input predictor variables and multiple target variables with
        different number of features. It then calls the
        `check_transform_inverse_transform_different_shapes_X_Y` method to validate the
        transform and inverse_transform methods of the PLS algorithms.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Rye_Midsummer",
                "Wheat_H1",
                "Wheat_H3",
                "Wheat_H4",
            ]
        )
        sample_weight = self.load_weights(None)
        step = 100
        cutoff = 3
        X = X[::step, :cutoff]
        Y = Y[::step]
        sample_weight = sample_weight[::step]

        assert Y.shape[1] > 1
        assert Y.shape[1] > X.shape[1]

        self.check_transform_inverse_transform_different_shapes_X_Y(
            X, Y, None, atol=1e-6, rtol=1e-6
        )
        self.check_transform_inverse_transform_different_shapes_X_Y(
            X, Y, sample_weight, atol=1e-6, rtol=1e-6
        )

    def check_transform_inverse_transform_refit_transform_inverse_transform(
        self, X, Y, atol, rtol
    ):
        center_X = center_Y = scale_X = scale_Y = True
        n_components = min(X.shape[0], X.shape[1])
        (
            np_pls_alg_1,
            np_pls_alg_2,
            jax_pls_alg_1,
            jax_pls_alg_2,
        ) = self.get_models(
            center_X=center_X,
            center_Y=center_Y,
            scale_X=scale_X,
            scale_Y=scale_Y,
            # Match scikit-learn PLSRegression (ddof=1) for the SkPLS comparison;
            # the repo default is now ddof=0.
            ddof=1,
            fast_cv=False,
        )
        for X_to_use, Y_to_use, n_components_to_use in [
            (X, Y, n_components),
            (X[::2, :], Y[::2, :], n_components // 2),
        ]:
            sk_pls = SkPLS(n_components=n_components_to_use, scale=scale_X)
            sk_pls.fit(X_to_use, Y_to_use)
            sk_transformed_X, sk_transformed_Y = sk_pls.transform(X_to_use, Y_to_use)
            sk_inverse_transformed_X, sk_inverse_transformed_Y = (
                sk_pls.inverse_transform(X=sk_transformed_X, y=sk_transformed_Y)
            )
            for model in [
                np_pls_alg_1,
                np_pls_alg_2,
                jax_pls_alg_1,
                jax_pls_alg_2,
            ]:
                transformed_X, transformed_Y = model.fit_transform(
                    X=X_to_use, Y=Y_to_use, A=n_components_to_use
                )
                inverse_transformed_X, inverse_transformed_Y = model.inverse_transform(
                    T=transformed_X, U=transformed_Y
                )

                err_msg = f"Model {model}, fit with n_components: {n_components_to_use}"

                assert_allclose(
                    np.abs(transformed_X),
                    np.abs(sk_transformed_X),
                    atol=atol,
                    rtol=rtol,
                    err_msg=err_msg,
                )

                assert_allclose(
                    np.abs(transformed_Y),
                    np.abs(sk_transformed_Y),
                    atol=atol,
                    rtol=rtol,
                    err_msg=err_msg,
                )

                assert_allclose(
                    inverse_transformed_X,
                    sk_inverse_transformed_X,
                    atol=atol,
                    rtol=rtol,
                    err_msg=err_msg,
                )
                assert_allclose(
                    inverse_transformed_Y,
                    sk_inverse_transformed_Y,
                    atol=atol,
                    rtol=rtol,
                    err_msg=err_msg,
                )

    def test_transform_inverse_transform_refit_transform_inverse_transform_pls_1(self):
        """
        Description
        -----------
        This test loads input predictor variables and a single target variable. It then
        calls the `check_transform_inverse_transform_refit_transform_inverse_transform`
        method to validate that refitting the model and performing transform and
        inverse_transform works as expected.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(["Protein"])
        # Decrease the amount of samples and features in the interest of time.
        step = 100
        cutoff = 10
        X = X[::step, :cutoff]
        Y = Y[::step]

        assert Y.shape[1] == 1

        self.check_transform_inverse_transform_refit_transform_inverse_transform(
            X, Y, atol=1e-6, rtol=1e-6
        )

    def check_no_predict_no_transform_no_inverse_transform_before_fit(self, X, Y):
        center_X = center_Y = scale_X = scale_Y = True
        n_components = min(X.shape[0], X.shape[1])
        (
            np_pls_alg_1,
            np_pls_alg_2,
            jax_pls_alg_1,
            jax_pls_alg_2,
        ) = self.get_models(
            center_X=center_X,
            center_Y=center_Y,
            scale_X=scale_X,
            scale_Y=scale_Y,
            fast_cv=False,
        )
        for model in [
            np_pls_alg_1,
            np_pls_alg_2,
            jax_pls_alg_1,
            jax_pls_alg_2,
        ]:
            with pytest.raises(NotFittedError, match="This model is not fitted yet."):
                model.predict(X=X)
            with pytest.raises(NotFittedError, match="This model is not fitted yet."):
                model.transform(X=X, Y=Y, n_components=n_components)
            with pytest.raises(NotFittedError, match="This model is not fitted yet."):
                model.inverse_transform(T=X, U=Y)

    def test_no_predict_no_transform_no_inverse_transform_before_fit_pls_1(self):
        """
        Description
        -----------
        This test loads input predictor variables and a single target variable. It then
        calls the `check_no_predict_no_transform_no_inverse_transform_before_fit` method
        to validate that calling predict, transform, or inverse_transform before fitting
        raises a NotFittedError.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(["Protein"])
        # Decrease the amount of samples and features in the interest of time.
        step = 100
        cutoff = 10
        X = X[::step, :cutoff]
        Y = Y[::step]

        assert Y.shape[1] == 1

        self.check_no_predict_no_transform_no_inverse_transform_before_fit(X, Y)

    def check_R_Y_access(self, X, Y):
        center_X = center_Y = scale_X = scale_Y = False
        n_components = min(X.shape[0], X.shape[1])
        models = self.fit_models(
            X=X,
            Y=Y,
            n_components=n_components,
            center_X=center_X,
            center_Y=center_Y,
            scale_X=scale_X,
            scale_Y=scale_Y,
            return_sk_pls=False,
        )
        for m in models:
            for nc in range(1, n_components + 1):
                _ = m.R_Y[nc]
            with pytest.raises(KeyError):
                _ = m.R_Y[0]
            with pytest.raises(KeyError):
                _ = m.R_Y[n_components + 1]

    def test_R_Y_access(self):
        """
        Description
        -----------
        This test loads input predictor variables and a single target variable. It then
        calls the `check_R_Y_access` method to validate that R_Y can be accessed for
        valid number of components and raises KeyError for invalid number of components.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(["Protein"])
        # Decrease the amount of samples and features in the interest of time.
        step = 100
        cutoff = 10
        X = X[::step, :cutoff]
        Y = Y[::step]

        assert Y.shape[1] == 1

        self.check_R_Y_access(X, Y)

    def check_copy(self, X, Y, sample_weight, splits):
        center_X = center_Y = scale_X = scale_Y = True
        n_components = min(X.shape[0], X.shape[1])
        X_copy = np.copy(X)
        Y_copy = np.copy(Y)
        if sample_weight is not None:
            weights_copy = np.copy(sample_weight)
        (
            np_pls_alg_1,
            np_pls_alg_2,
            jax_pls_alg_1,
            jax_pls_alg_2,
            fast_cv_pls_alg_1,
            fast_cv_pls_alg_2,
            jax_fast_cv_pls_alg_1,
            jax_fast_cv_pls_alg_2,
        ) = self.get_models(
            center_X=center_X,
            center_Y=center_Y,
            scale_X=scale_X,
            scale_Y=scale_Y,
            fast_cv=True,
        )
        for model in [
            np_pls_alg_1,
            np_pls_alg_2,
            jax_pls_alg_1,
            jax_pls_alg_2,
        ]:
            model.fit(X=X, Y=Y, A=n_components, sample_weight=sample_weight)
            assert_allclose(X, X_copy, atol=0, rtol=0)
            assert_allclose(Y, Y_copy, atol=0, rtol=0)
            if sample_weight is not None:
                assert_allclose(sample_weight, weights_copy, atol=0, rtol=0)

            model.predict(X=X)
            assert_allclose(X, X_copy, atol=0, rtol=0)
            assert_allclose(Y, Y_copy, atol=0, rtol=0)
            if sample_weight is not None:
                assert_allclose(sample_weight, weights_copy, atol=0, rtol=0)

            model.transform(X=X, Y=Y, n_components=n_components)
            assert_allclose(X, X_copy, atol=0, rtol=0)
            assert_allclose(Y, Y_copy, atol=0, rtol=0)
            if sample_weight is not None:
                assert_allclose(sample_weight, weights_copy, atol=0, rtol=0)

            model.fit_transform(X=X, Y=Y, A=n_components, sample_weight=sample_weight)
            assert_allclose(X, X_copy, atol=0, rtol=0)
            assert_allclose(Y, Y_copy, atol=0, rtol=0)
            if sample_weight is not None:
                assert_allclose(sample_weight, weights_copy, atol=0, rtol=0)

        for model in [fast_cv_pls_alg_1, fast_cv_pls_alg_2]:
            model.cross_validate(
                X=X,
                Y=X,
                A=n_components,
                folds=splits,
                metric_function=self.rmse_per_component,
                sample_weight=sample_weight,
            )
            assert_allclose(X, X_copy, atol=0, rtol=0)
            assert_allclose(Y, Y_copy, atol=0, rtol=0)
            if sample_weight is not None:
                assert_allclose(sample_weight, weights_copy, atol=0, rtol=0)
            model.cross_validate(
                X=X,
                Y=X,
                A=n_components,
                folds=splits,
                metric_function=self.rmse_per_component,
                sample_weight=sample_weight,
                n_jobs=1,
            )
            assert_allclose(X, X_copy, atol=0, rtol=0)
            assert_allclose(Y, Y_copy, atol=0, rtol=0)
            if sample_weight is not None:
                assert_allclose(sample_weight, weights_copy, atol=0, rtol=0)

        for model in [jax_fast_cv_pls_alg_1, jax_fast_cv_pls_alg_2]:
            # Both a single vmap batch (None) and a chunked batch must leave inputs intact.
            for batch_size in (None, 1):
                model.cross_validate(
                    X=X,
                    Y=X,
                    A=n_components,
                    folds=splits,
                    metric_function=self.jax_rmse_per_component,
                    sample_weight=sample_weight,
                    batch_size=batch_size,
                    show_progress=False,
                )
                assert_allclose(X, X_copy, atol=0, rtol=0)
                assert_allclose(Y, Y_copy, atol=0, rtol=0)
                if sample_weight is not None:
                    assert_allclose(sample_weight, weights_copy, atol=0, rtol=0)

    def test_copy_pls_1(self):
        """
        Description
        -----------
        This test loads input predictor variables and a single target variable. It then
        checks that original arrays are left unchanged when applying centering and
        scaling through `fit`, `predict`, `transform`, and `fit_transform`.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(["Protein"])
        sample_weight = self.load_weights(None)
        splits = self.load_Y(["split"]).squeeze().astype(np.int64)
        # Decrease the amount of samples and features in the interest of time.
        step = 100
        cutoff = 10
        X = X[::step, :cutoff]
        Y = Y[::step]
        sample_weight = sample_weight[::step]
        splits = splits[::step]

        assert Y.shape[1] == 1
        self.check_copy(X, Y, None, splits)
        self.check_copy(X, Y, sample_weight, splits)

    def test_copy_pls_2_m_less_k(self):
        """
        Description
        -----------
        This test loads input predictor variables and a multiple target variables
        (where M is less than K). It then checks that original arrays are left
        unchanged when applying centering and scaling through `fit`, `predict`,
        `transform`, and `fit_transform`.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Moisture",
                "Protein",
            ]
        )
        sample_weight = self.load_weights(None)
        splits = self.load_Y(["split"]).squeeze().astype(np.int64)
        step = 100
        cutoff = 10
        X = X[::step, :cutoff]
        Y = Y[::step]
        sample_weight = sample_weight[::step]
        splits = splits[::step]

        assert Y.shape[1] > 1
        assert Y.shape[1] < X.shape[1]
        self.check_copy(X, Y, None, splits)
        self.check_copy(X, Y, sample_weight, splits)

    def test_copy_pls_2_m_greater_k(self):
        """
        Description
        -----------
        This test loads input predictor variables and multiple target variables (where M
        is greater than K). It then checks that original arrays are left unchanged when
        applying centering and scaling through `fit`, `predict`, `transform`, and
        `fit_transform`.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Rye_Midsummer",
                "Wheat_H1",
                "Wheat_H3",
                "Wheat_H4",
            ]
        )
        sample_weight = self.load_weights(None)
        splits = self.load_Y(["split"]).squeeze().astype(np.int64)
        step = 100
        cutoff = 3
        X = X[::step, :cutoff]
        Y = Y[::step]
        sample_weight = sample_weight[::step]
        splits = splits[::step]

        assert Y.shape[1] > 1
        assert Y.shape[1] > X.shape[1]
        self.check_copy(X, Y, None, splits)
        self.check_copy(X, Y, sample_weight, splits)

    def check_dtype(self, X, Y, sample_weight, splits):
        center_Xs = [False, True]
        center_Ys = [False, True]
        scale_Xs = [False, True]
        scale_Ys = [False, True]
        float_bits = [32, 64]
        for center_X, center_Y, scale_X, scale_Y, fb in product(
            center_Xs, center_Ys, scale_Xs, scale_Ys, float_bits
        ):
            n_components = min(X.shape[0], X.shape[1])
            (
                np_pls_alg_1,
                np_pls_alg_2,
                jax_pls_alg_1,
                jax_pls_alg_2,
                fast_cv_pls_alg_1,
                fast_cv_pls_alg_2,
                jax_fast_cv_pls_alg_1,
                jax_fast_cv_pls_alg_2,
            ) = self.get_models(
                center_X=center_X,
                center_Y=center_Y,
                scale_X=scale_X,
                scale_Y=scale_Y,
                fast_cv=True,
                float_bits=fb,
            )
            # Skip NumPy PLS on macOS with float32 due to SVD convergence issues
            # in the Accelerate framework's LAPACK implementation.
            if not (sys.platform == "darwin" and fb == 32 and Y.shape[1] >= X.shape[1]):
                for model in [
                    np_pls_alg_1,
                    np_pls_alg_2,
                ]:
                    err_msg = f"model: {model}, center_X: {center_X}, center_Y: {center_Y}, scale_X: {scale_X}, scale_Y: {scale_Y}, fb: {fb}"
                    if fb == 32:
                        dtype = np.float32
                    elif fb == 64:
                        dtype = np.float64
                    else:
                        raise ValueError(f"Invalid number of float bits: {fb}")

                    model.fit(X=X, Y=Y, A=n_components, sample_weight=sample_weight)
                    assert model.B.dtype == dtype, err_msg

                    res = model.predict(X=X)
                    assert res.dtype == dtype, err_msg

                    T, U = model.transform(X=X, Y=Y, n_components=n_components)
                    assert T.dtype == dtype, err_msg
                    assert U.dtype == dtype, err_msg

                    rX, rY = model.inverse_transform(T, U)
                    assert rX.dtype == dtype, err_msg
                    assert rY.dtype == dtype, err_msg

                    intX = np.arange(9)
                    intY = np.arange(9)
                    riX, riY = model.inverse_transform(intX, intY)
                    assert riX.dtype == dtype, err_msg
                    assert riY.dtype == dtype, err_msg

                    T, U = model.fit_transform(
                        X=X, Y=Y, A=n_components, sample_weight=sample_weight
                    )
                    assert T.dtype == dtype, err_msg
                    assert U.dtype == dtype, err_msg

            for model in [
                jax_pls_alg_1,
                jax_pls_alg_2,
            ]:
                err_msg = f"model: {model}, center_X: {center_X}, center_Y: {center_Y}, scale_X: {scale_X}, scale_Y: {scale_Y}, fb: {fb}"
                if fb == 32:
                    dtype = jnp.float32
                elif fb == 64:
                    dtype = jnp.float64
                else:
                    raise ValueError(f"Invalid number of float bits: {fb}")

                model.fit(X=X, Y=Y, A=n_components, sample_weight=sample_weight)
                assert model.B.dtype == dtype, err_msg

                res = model.predict(X=X)
                assert res.dtype == dtype, err_msg

                T, U = model.transform(X=X, Y=Y, n_components=n_components)
                assert T.dtype == dtype, err_msg
                assert U.dtype == dtype, err_msg

                rX, rY = model.inverse_transform(T, U)
                assert rX.dtype == dtype, err_msg
                assert rY.dtype == dtype, err_msg

                intX = np.arange(9)
                intY = np.arange(9)
                riX, riY = model.inverse_transform(intX, intY)
                assert riX.dtype == dtype, err_msg
                assert riY.dtype == dtype, err_msg

                T, U = model.fit_transform(
                    X=X, Y=Y, A=n_components, sample_weight=sample_weight
                )
                assert T.dtype == dtype, err_msg
                assert U.dtype == dtype, err_msg

            for model in [fast_cv_pls_alg_1, fast_cv_pls_alg_2]:
                err_msg = f"model: {model}, center_X: {center_X}, center_Y: {center_Y}, scale_X: {scale_X}, scale_Y: {scale_Y}, fb: {fb}"
                if fb == 32:
                    dtype = np.float32
                elif fb == 64:
                    dtype = np.float64
                else:
                    raise ValueError(f"Invalid number of float bits: {fb}")
                res = model.cross_validate(
                    X=X,
                    Y=X,
                    A=n_components,
                    folds=splits,
                    metric_function=self.rmse_per_component,
                    sample_weight=sample_weight,
                )
                for fold in res:
                    assert res[fold].dtype == dtype, err_msg

            for model in [jax_fast_cv_pls_alg_1, jax_fast_cv_pls_alg_2]:
                err_msg = f"model: {model}, center_X: {center_X}, center_Y: {center_Y}, scale_X: {scale_X}, scale_Y: {scale_Y}, fb: {fb}"
                if fb == 32:
                    dtype = np.float32
                elif fb == 64:
                    dtype = np.float64
                else:
                    raise ValueError(f"Invalid number of float bits: {fb}")
                res = model.cross_validate(
                    X=X,
                    Y=X,
                    A=n_components,
                    folds=splits,
                    metric_function=self.jax_rmse_per_component,
                    sample_weight=sample_weight,
                    show_progress=False,
                )
                for fold in res:
                    assert np.asarray(res[fold]).dtype == dtype, err_msg

    def test_dtype_pls_1(self):
        """
        Description
        -----------
        This test loads input predictor variables and a single target variable. It then
        checks that the dtype is correct through `fit`, `predict`, `transform`, and
        `fit_transform`.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(["Protein"])
        sample_weight = self.load_weights(None)
        splits = self.load_Y(["split"]).squeeze().astype(np.int64)
        # Decrease the amount of samples and features in the interest of time.
        step = 100
        cutoff = 10
        X = X[::step, :cutoff]
        Y = Y[::step]
        sample_weight = sample_weight[::step]
        splits = splits[::step]

        assert Y.shape[1] == 1
        self.check_dtype(X, Y, None, splits)
        self.check_dtype(X, Y, sample_weight, splits)

    def test_dtype_pls_2_m_less_k(self):
        """
        Description
        -----------
        This test loads input predictor variables and a multiple target variables
        (where M is less than K). It then checks that the dtype is correct through
        `fit`, `predict`, `transform`, and `fit_transform`.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Moisture",
                "Protein",
            ]
        )
        sample_weight = self.load_weights(None)
        splits = self.load_Y(["split"]).squeeze().astype(np.int64)
        step = 100
        cutoff = 10
        X = X[::step, :cutoff]
        Y = Y[::step]
        sample_weight = sample_weight[::step]
        splits = splits[::step]

        assert Y.shape[1] > 1
        assert Y.shape[1] < X.shape[1]
        self.check_dtype(X, Y, None, splits)
        self.check_dtype(X, Y, sample_weight, splits)

    def test_dtype_pls_2_m_greater_k(self):
        """
        Description
        -----------
        This test loads input predictor variables and multiple target variables (where
        M is greater than K). It then checks that the dtype is correct through `fit`,
        `predict`, `transform`, and `fit_transform`.

        Returns
        -------
        None
        """
        X = self.load_X()
        Y = self.load_Y(
            [
                "Rye_Midsummer",
                "Wheat_H1",
                "Wheat_H3",
                "Wheat_H4",
            ]
        )
        sample_weight = self.load_weights(None)
        splits = self.load_Y(["split"]).squeeze().astype(np.int64)
        step = 100
        cutoff = 3
        X = X[::step, :cutoff]
        Y = Y[::step]
        sample_weight = sample_weight[::step]
        splits = splits[::step]

        assert Y.shape[1] > 1
        assert Y.shape[1] > X.shape[1]
        self.check_dtype(X, Y, None, splits)
        self.check_dtype(X, Y, sample_weight, splits)
