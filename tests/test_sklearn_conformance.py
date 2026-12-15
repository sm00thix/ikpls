"""
scikit-learn API conformance tests for ``ikpls.sklearn.PLS``.

The main test verifies that ``SklearnPLS`` passes scikit-learn's estimator check
suite. The only expected failures are the two transformer-consistency checks:
``fit_transform`` returns the ``(X-scores, Y-scores)`` tuple (like sklearn's own
``PLSRegression``), which scikit-learn special-cases only for its hard-coded
``CROSS_DECOMPOSITION`` class names -- and ours is named ``PLS`` (see
``_EXPECTED_FAILED_CHECKS``). With the repo-wide default ``ddof=0`` the weighted
standard deviation is row-repetition equivalent, so the frequency-weight
``sample_weight``-equivalence check passes.

The remaining tests confirm the performance-preserving guarantees: the
all-components ``(A, N, M)`` prediction stays bit-identical to the inner ``PLS``,
and ``n_components`` is validated with a clean ``ValueError``.

The tests at the end guard the public fitted state (issue #54): inference from
``get_params()`` plus the public fitted attributes, the lazy ``y_rotations_``,
pickling, estimators pickled by ikpls < 6.4.0, and the deprecated ``inner_``.

Author: Ole-Christian Galbo Engstrøm
E-mail: ocge@foss.dk
"""

import copy
import gc
import io
import pickle  # nosec B403 # round-trips estimators these tests create
import warnings
import weakref
from itertools import product

import joblib
import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.metrics import r2_score
from sklearn.utils._testing import assert_allclose
from sklearn.utils.estimator_checks import check_estimator

import ikpls.sklearn
from ikpls._impl.prediction import fold_into_coefficients_is_cheaper
from ikpls.numpy import PLS as NpPLS
from ikpls.sklearn import PLS as SklearnPLS


# The transformer-consistency checks compare fit_transform(X, y) against
# transform(X). PLS.fit_transform returns the (X-scores, Y-scores) tuple --
# matching sklearn.cross_decomposition.PLSRegression.fit_transform and
# ikpls.numpy.PLS.fit_transform -- but scikit-learn only compares tuple-to-tuple
# for a hard-coded set of class NAMES (CROSS_DECOMPOSITION = "PLSRegression",
# "PLSCanonical", "CCA", "PLSSVD"). For any other name it compares the tuple to
# the X-only transform(X) and fails. Our class is named "PLS", so these are
# expected failures, NOT a real conformance defect: sklearn's own PLSRegression
# has identical tuple behaviour and only passes by virtue of its name.
_EXPECTED_FAILED_CHECKS = {
    "check_transformer_general": (
        "PLS.fit_transform returns the (X-scores, Y-scores) tuple like sklearn's "
        "PLSRegression; sklearn only special-cases tuple-returning fit_transform "
        "for its hard-coded CROSS_DECOMPOSITION class names, and 'PLS' is not one."
    ),
    "check_transformer_data_not_an_array": (
        "Same cause as check_transformer_general: the tuple-returning "
        "fit_transform is only special-cased by sklearn for its hard-coded "
        "CROSS_DECOMPOSITION class names."
    ),
}


def _make_xy(rng, n_samples, n_features, y_kind):
    """X with columns off zero and of unequal spread, so that every centering and
    scaling statistic changes the results, and y that is 1D (``"1d"``) or has three
    targets (``"multi"``)."""
    X = rng.standard_normal((n_samples, n_features)) * rng.uniform(
        0.5, 3.0, n_features
    ) + rng.uniform(-5.0, 5.0, n_features)
    Y = rng.standard_normal((n_samples, 3 if y_kind == "multi" else 1)) * 2.0 + 1.0
    return X, (Y.ravel() if y_kind == "1d" else Y)


def _public_fitted_attributes(est):
    """The entries of ``vars(est)`` whose names end, but do not start, with ``_``:
    what a tool that saves estimators without pickle (e.g. openmodels) saves,
    besides ``get_params()``."""
    return {
        name: value
        for name, value in vars(est).items()
        if name.endswith("_") and not name.startswith("_")
    }


def _rebuild_from_public_state(est):
    """A new estimator built from ``est.get_params()`` and deep copies of only the
    public fitted attributes of `est`, as such a tool restores it."""
    rebuilt = type(est)(**est.get_params())
    for name, value in _public_fitted_attributes(est).items():
        setattr(rebuilt, name, copy.deepcopy(value))
    return rebuilt


def _inference_outputs(est, X, y):
    """Every inference output of the fitted `est` on (X, y), by name."""
    T, U = est.transform(X, y)
    X_hat, Y_hat = est.inverse_transform(T, U)
    return {
        "predict": est.predict(X),
        "predict_all_components": est.predict_all_components(X),
        "transform(X)": est.transform(X),
        "transform(X, y)[0]": T,
        "transform(X, y)[1]": U,
        "inverse_transform(T)": est.inverse_transform(T),
        "inverse_transform(T, U)[0]": X_hat,
        "inverse_transform(T, U)[1]": Y_hat,
        "y_rotations_": est.y_rotations_,
        "score": np.asarray(est.score(X, y)),
        "get_feature_names_out": est.get_feature_names_out(),
    }


def _assert_bit_identical(actual, expected):
    """`actual` and `expected` (dicts of arrays by name) are equal bit for bit: the
    same dtypes, shapes and bytes. Arrays of objects (the feature names) are compared
    by their elements."""
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert actual[name].dtype == value.dtype, name
        assert actual[name].shape == value.shape, name
        if value.dtype == object:
            assert actual[name].tolist() == value.tolist(), name
        else:
            assert actual[name].tobytes() == value.tobytes(), name


def _assert_same_x_scores(actual, expected):
    """`actual` and `expected` are both None or bit-identical arrays."""
    if expected is None:
        assert actual is None
    else:
        _assert_bit_identical({"x_scores_": actual}, {"x_scores_": expected})


def _assert_both_prediction_paths(est, n_small, n_large):
    """`n_small` rows take the shared prediction's centred path and `n_large` rows
    its folded path (``X @ B' + b0``), for ``predict`` and ``predict_all_components``
    alike."""
    for B_shape in (est.B_.shape, est.B_.shape[1:]):
        assert not fold_into_coefficients_is_cheaper(n_small, B_shape)
        assert fold_into_coefficients_is_cheaper(n_large, B_shape)


def _joblib_dump(est):
    """The bytes that ``joblib.dump`` writes for `est`."""
    buffer = io.BytesIO()
    joblib.dump(est, buffer)
    return buffer.getvalue()


def _round_trips(est):
    """Copies of `est` by pickle, joblib, ``copy.copy`` and ``copy.deepcopy``."""
    return [
        pickle.loads(pickle.dumps(est)),  # nosec B301
        joblib.load(io.BytesIO(_joblib_dump(est))),
        copy.copy(est),
        copy.deepcopy(est),
    ]


def test_sklearn_pls_passes_check_estimator():
    """SklearnPLS conforms to the scikit-learn estimator API.

    ``check_estimator`` runs the full suite; the only expected failures are the
    two transformer-consistency checks (see ``_EXPECTED_FAILED_CHECKS``), which
    fail solely because ``fit_transform`` returns the ``(X-scores, Y-scores)``
    tuple and scikit-learn special-cases tuple ``fit_transform`` only for its
    hard-coded ``CROSS_DECOMPOSITION`` class names. With the default ``ddof=0``
    the weighted ``sample_weight``-equivalence check passes.
    """
    check_estimator(SklearnPLS(), expected_failed_checks=_EXPECTED_FAILED_CHECKS)


@pytest.mark.parametrize("algorithm", [1, 2])
@pytest.mark.parametrize("n_components", [1, 3, 5])
def test_fit_transform_returns_xy_scores_tuple(algorithm, n_components):
    """fit_transform returns the (X-scores, Y-scores) tuple -- matching
    ikpls.numpy.PLS.fit_transform and sklearn's PLSRegression -- rather than
    TransformerMixin's X-only default, and is consistent with
    fit(...).transform(...)."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 8))
    Y = rng.standard_normal((40, 3))

    out = SklearnPLS(n_components=n_components, algorithm=algorithm).fit_transform(X, Y)
    assert isinstance(out, tuple) and len(out) == 2
    T, U = out
    assert T.shape == (40, n_components)
    assert U.shape == (40, n_components)

    # Consistent with fit followed by transform (the two agree to ~1e-15).
    T2, U2 = (
        SklearnPLS(n_components=n_components, algorithm=algorithm)
        .fit(X, Y)
        .transform(X, Y)
    )
    assert_allclose(T, T2)
    assert_allclose(U, U2)


def test_multi_output_tag_matches_plsregression():
    """PLS supports multiple targets, so it is tagged multi-output like PLSRegression."""
    from sklearn.cross_decomposition import PLSRegression

    tags = SklearnPLS().__sklearn_tags__()
    assert tags.target_tags.multi_output is True
    assert (
        tags.target_tags.multi_output
        == PLSRegression().__sklearn_tags__().target_tags.multi_output
    )


@pytest.mark.parametrize("algorithm", [1, 2])
@pytest.mark.parametrize("n_components", [1, 5])
def test_predict_all_components_bit_identical_to_inner(algorithm, n_components):
    """The (A, N, M) fast path survives the wrapper bit-for-bit."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 12))
    Y = rng.standard_normal((40, 3))

    wrapper = SklearnPLS(
        n_components=n_components,
        algorithm=algorithm,
        center_X=True,
        center_Y=True,
        scale_X=True,
        scale_Y=True,
        ddof=1,
    ).fit(X, Y)
    inner = NpPLS(
        algorithm=algorithm,
        center_X=True,
        center_Y=True,
        scale_X=True,
        scale_Y=True,
        ddof=1,
    ).fit(X, Y, A=n_components)

    np.testing.assert_array_equal(
        wrapper.predict_all_components(X), inner.predict(X, n_components=None)
    )
    np.testing.assert_array_equal(
        wrapper.predict(X), inner.predict(X, n_components=n_components)
    )


# ``True`` is intentionally omitted: ``Interval(Integral, ...)`` accepts bool
# (a ``True`` is an ``Integral`` equal to 1), matching scikit-learn's own
# ``PLSRegression``, which likewise accepts ``n_components=True``. The other
# values are rejected by ``_validate_params`` with an ``InvalidParameterError``
# (a ``ValueError``).
@pytest.mark.parametrize("bad", [0, -1, 1.5, "2", None])
def test_n_components_validation(bad):
    """Invalid n_components raises a clean ValueError (not a deep IndexError)."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((10, 4))
    y = rng.standard_normal(10)
    with pytest.raises(ValueError):
        SklearnPLS(n_components=bad).fit(X, y)


def test_fitted_attribute_shapes():
    """The exposed PLSRegression-style fitted attributes have sklearn shapes."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 10))
    Y = rng.standard_normal((40, 3))
    A = 4
    est = SklearnPLS(n_components=A).fit(X, Y)
    assert est.x_weights_.shape == (10, A)
    assert est.y_weights_.shape == (3, A)
    assert est.x_loadings_.shape == (10, A)
    assert est.y_loadings_.shape == (3, A)
    assert est.x_rotations_.shape == (10, A)
    assert est.y_rotations_.shape == (3, A)
    assert est.coef_.shape == (3, 10)
    assert est.intercept_.shape == (3,)
    assert est.n_features_in_ == 10
    assert est.n_components_ == A
    assert est.B_.shape == (A, 10, 3)
    assert est.x_mean_.shape == est.x_std_.shape == (10,)
    assert est.y_mean_.shape == est.y_std_.shape == (3,)


@pytest.mark.parametrize("m", [1, 3])
@pytest.mark.parametrize("scale", [True, False])
def test_y_weights_equals_y_loadings(m, scale):
    """The exposed ``y_weights_`` is exactly ``y_loadings_`` (its value, not just
    its shape), matching scikit-learn's PLSRegression convention.

    This is a value check that catches a wrong inner attribute being assigned
    (e.g. ``x_weights_``, which has a different shape) or a dtype/reshape mishap,
    and holds for any data and any center/scale configuration.
    """
    rng = np.random.default_rng(1)
    X = rng.standard_normal((50, 6))
    Y = rng.standard_normal((50, m))
    est = SklearnPLS(n_components=3, scale_X=scale, scale_Y=scale).fit(X, Y)
    assert_allclose(est.y_weights_, est.y_loadings_, atol=0, rtol=0)


def test_y_weights_match_sklearn_on_linnerud():
    """The wrapper's ``y_weights_`` reproduces scikit-learn PLSRegression's
    ``y_weights_`` on the Linnerud sanity-check dataset.

    Random, structureless data is avoided on purpose: Improved Kernel PLS and
    PLSRegression pick different (equally valid) directions for components past
    the true rank, so their weights only agree on data with real latent
    structure -- exactly the Linnerud case used by the sanity-check tests.
    """
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.datasets import load_linnerud

    d = load_linnerud()
    X = d.data
    Y = d.target
    A = X.shape[1]
    est = SklearnPLS(n_components=A).fit(X, Y)
    skl = PLSRegression(n_components=A).fit(X, Y)
    assert_allclose(
        np.abs(est.y_weights_), np.abs(skl.y_weights_), atol=1e-6, rtol=1e-5
    )


def test_lazy_attributes_absent_before_fit():
    """``y_weights_`` and the lazy ``y_rotations_`` property honor the fitted-attr
    contract: absent (``hasattr`` is False) before fit, present after.

    ``NotFittedError`` subclasses ``AttributeError``, so accessing the lazy
    ``y_rotations_`` before fit makes ``hasattr`` return False, matching an
    ordinary fitted attribute such as the eager ``y_weights_``.
    """
    est = SklearnPLS(n_components=2)
    assert not hasattr(est, "y_weights_")
    assert not hasattr(est, "y_rotations_")

    rng = np.random.default_rng(2)
    X = rng.standard_normal((20, 5))
    Y = rng.standard_normal((20, 2))
    est.fit(X, Y)
    assert hasattr(est, "y_weights_")
    assert hasattr(est, "y_rotations_")


@pytest.mark.parametrize("algorithm", [1, 2])
# All 16 center/scale combinations. Note the mixed cases (e.g. center_X=False with
# scale_X=True) where the inner X_mean is computed but must be treated as 0 in the
# reconstruction (predict does not subtract it when center_X is False).
@pytest.mark.parametrize(
    "center_X,center_Y,scale_X,scale_Y",
    list(product([True, False], repeat=4)),
)
@pytest.mark.parametrize("m", [1, 3])
def test_coef_intercept_reproduce_predict(
    algorithm, center_X, center_Y, scale_X, scale_Y, m
):
    """coef_/intercept_ are the affine map predict applies (all center/scale combos).

    Following scikit-learn's PLSRegression convention, predict centers X, so the
    reconstruction is ``(X - X_mean) @ coef_.T + intercept_`` (intercept_ is the
    Y-mean), not ``X @ coef_.T + intercept_``.
    """
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 8))
    Y = rng.standard_normal((50, m))
    est = SklearnPLS(
        n_components=4,
        algorithm=algorithm,
        center_X=center_X,
        center_Y=center_Y,
        scale_X=scale_X,
        scale_Y=scale_Y,
        ddof=1,
    ).fit(X, Y)
    x_mean = X.mean(axis=0) if center_X else np.zeros(X.shape[1])
    manual = (X - x_mean) @ est.coef_.T + est.intercept_  # (N, m)
    pred = est.predict(X)
    pred_2d = pred.reshape(-1, 1) if pred.ndim == 1 else pred
    assert_allclose(manual, pred_2d, atol=1e-9, rtol=1e-7)
    assert est.coef_.shape == (m, 8)
    assert est.intercept_.shape == (m,)


def test_dual_transform_and_inverse_transform():
    """transform/inverse_transform handle both X and Y, matching PLSRegression."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 6))
    Y = rng.standard_normal((40, 2))
    A = 3
    est = SklearnPLS(n_components=A).fit(X, Y)

    T = est.transform(X)
    assert T.shape == (40, A)
    T2, U2 = est.transform(X, Y)
    assert T2.shape == (40, A) and U2.shape == (40, A)
    assert_allclose(T, T2, atol=1e-12)

    X_rec = est.inverse_transform(T)
    assert X_rec.shape == (40, 6)
    X_rec2, Y_rec2 = est.inverse_transform(T2, U2)
    assert X_rec2.shape == (40, 6) and Y_rec2.shape == (40, 2)
    assert_allclose(X_rec, X_rec2, atol=1e-12)


def test_inverse_transform_roundtrip_full_rank():
    """At n_components == n_features, transform/inverse_transform round-trips X."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((30, 5))
    Y = rng.standard_normal((30, 2))
    est = SklearnPLS(n_components=5, algorithm=1).fit(X, Y)  # A == n_features
    X_rec = est.inverse_transform(est.transform(X))
    assert_allclose(X_rec, X, atol=1e-8, rtol=1e-6)


def test_score_matches_r2_with_sample_weight():
    """score(X, y, sample_weight) equals sklearn r2_score on predict(X)."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 6))
    y = rng.standard_normal(40)
    est = SklearnPLS(n_components=3).fit(X, y)
    sw = rng.uniform(0.5, 2.0, size=40)
    assert_allclose(est.score(X, y), r2_score(y, est.predict(X)))
    assert_allclose(
        est.score(X, y, sample_weight=sw),
        r2_score(y, est.predict(X), sample_weight=sw),
    )


def test_get_params_set_params_clone_round_trip():
    """get_params exposes every constructor param; set_params and clone round-trip.

    Guards the param<->attribute-name contract (including the class-object ``dtype``
    param) and that ``clone`` yields an equivalent, unfitted estimator.
    """
    from sklearn.base import clone

    non_defaults = dict(
        n_components=3,
        algorithm=2,
        center_X=False,
        scale_Y=False,
        ddof=1,
        dtype=np.float32,
    )
    est = SklearnPLS(**non_defaults)
    params = est.get_params()
    for key, value in non_defaults.items():
        assert params[key] == value

    round_tripped = SklearnPLS().set_params(**params)
    assert round_tripped.get_params() == params

    cloned = clone(est)
    assert cloned.get_params() == params
    assert not hasattr(cloned, "B_")  # clone is unfitted


def test_refit_overwrites_state_and_is_deterministic():
    """Refitting overwrites fitted state (no stale attrs), and refitting on identical
    data is deterministic."""
    rng = np.random.default_rng(0)
    X1 = rng.standard_normal((40, 10))
    Y1 = rng.standard_normal((40, 2))
    X2 = rng.standard_normal((30, 6))
    Y2 = rng.standard_normal((30, 3))

    est = SklearnPLS(n_components=3).fit(X1, Y1)
    assert est.n_features_in_ == 10
    assert est.coef_.shape == (2, 10)
    est.fit(X2, Y2)
    assert est.n_features_in_ == 6
    assert est.coef_.shape == (3, 6)

    first = SklearnPLS(n_components=3).fit(X2, Y2).coef_
    second = SklearnPLS(n_components=3).fit(X2, Y2).coef_
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize(
    "n_components, sample_weight",
    [(3, -np.ones(20)), (6, None)],
    ids=["in-the-inner-fit", "before-the-inner-fit"],
)
def test_failed_refit_leaves_previous_fit_intact(n_components, sample_weight):
    """A refit that raises must not corrupt the surviving fitted state.

    scikit-learn defines no contract for estimator state after a failed fit (and
    check_estimator never exercises fit-success -> fit-failure -> keep using), but
    this estimator guarantees the stronger property: a failed refit leaves the
    estimator behaving exactly as the previous successful fit. Regression test for
    the 1D-y bookkeeping, which used to be recorded before the inner fit could
    fail: a failed 1D-y refit then made predict silently ravel the surviving
    multi-target predictions to the wrong shape.
    """
    rng = np.random.default_rng(0)
    X = rng.standard_normal((20, 5))
    Y = rng.standard_normal((20, 3))
    y_1d = rng.standard_normal(20)

    est = SklearnPLS(n_components=2).fit(X, Y)
    fitted_before = _public_fitted_attributes(est)
    preds_before = est.predict(X).copy()
    coef_before = est.coef_.copy()

    # Negative sample weights make the inner fit raise (after the flag used to
    # be set), and an n_components above min(n_samples, n_features) makes fit raise
    # before it, aborting the refit, with another n_components, partway through.
    est.set_params(n_components=n_components)
    with pytest.raises(ValueError):
        est.fit(X, y_1d, sample_weight=sample_weight)

    # The estimator must behave exactly as the previous successful fit: same
    # fitted attributes, same (N, 3) prediction shape (no 1D ravel), same values.
    assert _public_fitted_attributes(est).keys() == fitted_before.keys()
    for name, value in fitted_before.items():
        if isinstance(value, np.ndarray):
            assert vars(est)[name] is value, name
        else:
            assert vars(est)[name] == value, name
    preds_after = est.predict(X)
    assert preds_after.shape == (20, 3)
    np.testing.assert_array_equal(preds_after, preds_before)
    np.testing.assert_array_equal(est.coef_, coef_before)


def test_fit_returns_self():
    """fit returns the estimator instance (sklearn contract)."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((20, 5))
    y = rng.standard_normal(20)
    est = SklearnPLS(n_components=2)
    assert est.fit(X, y) is est


def test_feature_names_in_from_dataframe():
    """A pandas DataFrame input records feature_names_in_ (env-independent check)."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    X = rng.standard_normal((30, 5))
    Y = rng.standard_normal((30, 2))
    cols = [f"f{i}" for i in range(5)]
    est = SklearnPLS(n_components=3).fit(pd.DataFrame(X, columns=cols), Y)
    np.testing.assert_array_equal(
        est.feature_names_in_, np.asarray(cols, dtype=object)
    )
    assert est.n_features_in_ == 5


def test_set_output_pandas_transform():
    """set_output(transform='pandas') makes transform(X) return a named DataFrame."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    X = rng.standard_normal((30, 5))
    Y = rng.standard_normal((30, 2))
    A = 3
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
    est = SklearnPLS(n_components=A).set_output(transform="pandas").fit(df, Y)
    out = est.transform(df)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == [f"pls{i}" for i in range(A)]


def test_univariate_1d_y_equivalence():
    """A 1D y yields the same coef_ as an equivalent (n, 1) column y."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 6))
    y = rng.standard_normal(40)
    est_1d = SklearnPLS(n_components=3).fit(X, y)
    est_2d = SklearnPLS(n_components=3).fit(X, y.reshape(-1, 1))
    assert_allclose(est_1d.coef_, est_2d.coef_, atol=1e-12, rtol=1e-9)
    assert est_1d.coef_.shape == est_2d.coef_.shape == (1, 6)


def test_1d_y_predict_shape_and_voting_regressor():
    """A 1D y gives a 1D predict, and the wrapper works inside a VotingRegressor."""
    from sklearn.ensemble import VotingRegressor
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 5))
    coef = rng.standard_normal(5)
    y = X @ coef
    est = SklearnPLS(n_components=3).fit(X, y)
    pred = est.predict(X)
    assert pred.ndim == 1 and pred.shape == (40,)

    voting = VotingRegressor(
        [("pls", SklearnPLS(n_components=3)), ("lr", LinearRegression())]
    ).fit(X, y)
    assert voting.predict(X).shape == (40,)


def test_scaling_coef_recovers_true_coefficient():
    """With scaling, coef_ recovers the true generating coefficient (both X- and
    Y-std applied), reproducing scikit-learn's scaling_coef ground-truth check."""
    rng = np.random.default_rng(0)
    n, p = 500, 5
    X = rng.standard_normal((n, p)) * 10.0
    coef = rng.uniform(size=(3, p))
    Y = X @ coef.T
    # ddof does not affect this test: it only rescales the standardized space by a
    # single factor sqrt(n / (n - ddof)) that is common to every X and Y column, and
    # that factor cancels when coef_ is mapped back to the original space. So the
    # recovered coef_ is identical for any ddof; ddof=1 here mirrors scikit-learn's
    # PLSRegression scaling convention.
    est = SklearnPLS(n_components=p, scale_X=True, scale_Y=True, ddof=1).fit(X, Y)
    assert_allclose(est.coef_, coef, atol=1e-6, rtol=1e-4)
    assert_allclose(est.predict(X), Y, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("shape,bad_n_components", [((10, 5), 6), ((20, 64), 21)])
def test_n_components_upper_bound_raises(shape, bad_n_components):
    """n_components exceeding min(n_samples, n_features) raises ValueError, matching
    scikit-learn's PLSRegression (which bounds n_components by min(n_samples,
    n_features))."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal(shape)
    y = rng.standard_normal(shape[0])
    with pytest.raises(ValueError):
        SklearnPLS(n_components=bad_n_components).fit(X, y)


# --- Public fitted state (issue #54) ----------------------------------------------


@pytest.mark.parametrize("algorithm", [1, 2])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("y_kind", ["1d", "multi"])
def test_inference_needs_only_public_fitted_state(algorithm, weighted, y_kind):
    """An estimator rebuilt from ``get_params()`` and the public fitted attributes,
    which hold plain types, infers bit-identically (issue #54), with every
    combination of centering and scaling."""
    rng = np.random.default_rng(54)
    n_small, n_large = 3, 100
    X, y = _make_xy(rng, 40, 6, y_kind)
    sample_weight = rng.uniform(0.2, 2.0, 40) if weighted else None
    for flags in product([True, False], repeat=4):
        kwargs = dict(zip(("center_X", "center_Y", "scale_X", "scale_Y"), flags))
        est = SklearnPLS(n_components=3, algorithm=algorithm, **kwargs).fit(
            X, y, sample_weight=sample_weight
        )
        _assert_both_prediction_paths(est, n_small, n_large)
        for name, value in _public_fitted_attributes(est).items():
            assert isinstance(value, (np.ndarray, int, bool, type(None))), name
            if isinstance(value, np.ndarray):
                assert value.dtype.kind in "biuf", name
        rebuilt = _rebuild_from_public_state(est)
        for n_samples in (n_small, n_large):
            X_test, y_test = _make_xy(rng, n_samples, 6, y_kind)
            _assert_bit_identical(
                _inference_outputs(rebuilt, X_test, y_test),
                _inference_outputs(est, X_test, y_test),
            )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("y_kind", ["1d", "multi"])
def test_inference_bit_identical_to_numpy_pls(dtype, weighted, y_kind):
    """``B_``, the statistics (None exactly when not applied), ``y_rotations_`` and
    inference are those of ``ikpls.numpy.PLS``, bit for bit."""
    rng = np.random.default_rng(4)
    A, n_small, n_large = 3, 3, 100
    X, Y = _make_xy(rng, 50, 6, y_kind)
    sample_weight = rng.uniform(0.2, 2.0, 50) if weighted else None
    test_data = [_make_xy(rng, n, 6, y_kind) for n in (n_small, n_large)]
    # All 16 center/scale combinations: with center_X=False and scale_X=True, the
    # inner model computes X_mean, but x_mean_ is None.
    for flags in product([True, False], repeat=4):
        kwargs = dict(zip(("center_X", "center_Y", "scale_X", "scale_Y"), flags))
        est = SklearnPLS(n_components=A, ddof=1, dtype=dtype, **kwargs).fit(
            X, Y, sample_weight=sample_weight
        )
        native = NpPLS(ddof=1, dtype=dtype, **kwargs).fit(
            X, Y, A=A, sample_weight=sample_weight
        )
        _assert_both_prediction_paths(est, n_small, n_large)
        statistics = {
            "x_mean_": (kwargs["center_X"], native.X_mean),
            "x_std_": (kwargs["scale_X"], native.X_std),
            "y_mean_": (kwargs["center_Y"], native.Y_mean),
            "y_std_": (kwargs["scale_Y"], native.Y_std),
        }
        for name, (applied, native_stat) in statistics.items():
            if applied:
                _assert_bit_identical(
                    {name: getattr(est, name)}, {name: native_stat.ravel()}
                )
            else:
                assert getattr(est, name) is None, name
        _assert_bit_identical(
            {"B_": est.B_, "y_rotations_": est.y_rotations_},
            {"B_": native.B, "y_rotations_": native.R_Y[A]},
        )
        # Each test set is passed as float64 and as float32: once in the dtype of the
        # model and once in the other, which the estimator must convert. The scores
        # passed to inverse_transform are cast the same way.
        for (X_test, Y_test), input_dtype in product(
            test_data, (np.float64, np.float32)
        ):
            Xt, Yt = X_test.astype(input_dtype), Y_test.astype(input_dtype)
            T, U = (s.astype(input_dtype) for s in native.transform(Xt, Yt))
            native_predict = native.predict(Xt, n_components=A)
            actual = {
                "predict": est.predict(Xt),
                "predict_all_components": est.predict_all_components(Xt),
                "transform(X)": est.transform(Xt),
                "inverse_transform(T)": est.inverse_transform(T),
            }
            expected = {
                "predict": (
                    native_predict.ravel() if y_kind == "1d" else native_predict
                ),
                "predict_all_components": native.predict(Xt),
                "transform(X)": native.transform(Xt, n_components=A),
                "inverse_transform(T)": native.inverse_transform(T),
            }
            for name, ours, theirs in (
                ("transform(X, y)", est.transform(Xt, Yt), native.transform(Xt, Yt)),
                (
                    "inverse_transform(T, U)",
                    est.inverse_transform(T, U),
                    native.inverse_transform(T, U),
                ),
            ):
                for i in range(2):
                    actual[f"{name}[{i}]"] = ours[i]
                    expected[f"{name}[{i}]"] = theirs[i]
            _assert_bit_identical(actual, expected)


@pytest.mark.parametrize("algorithm", [1, 2])
def test_x_scores_are_the_training_scores_of_an_unweighted_algorithm_1_fit(
    algorithm,
):
    """``x_scores_`` is the ``T`` of ``ikpls.numpy.PLS`` after a fit with Algorithm
    #1 without sample weights, and None otherwise."""
    rng = np.random.default_rng(33)
    X, y = _make_xy(rng, 40, 6, "multi")
    sample_weight = rng.uniform(0.2, 2.0, 40)
    est = SklearnPLS(n_components=3, algorithm=algorithm)
    # The refits switch between the two cases.
    for weights in (None, sample_weight, None):
        est.fit(X, y, sample_weight=weights)
        if algorithm == 2 or weights is not None:
            assert est.x_scores_ is None
        else:
            _assert_same_x_scores(est.x_scores_, NpPLS().fit(X, y, A=3).T)
            assert_allclose(est.x_scores_, est.transform(X), atol=1e-10)


def test_predict_1d_records_whether_y_was_1d():
    """``predict_1d_`` is True for a 1D ``y``, whose predictions are then 1D, and
    False for an (n, 1) column, whose predictions keep that shape."""
    rng = np.random.default_rng(5)
    X, y = _make_xy(rng, 30, 5, "1d")
    for y_fit, is_1d, shape in ((y, True, (30,)), (y[:, None], False, (30, 1))):
        est = SklearnPLS(n_components=2).fit(X, y_fit)
        assert est.predict_1d_ is is_1d
        assert est.predict(X).shape == shape


def test_max_stable_components_matches_numpy_pls():
    """``max_stable_components_`` is the inner model's ``max_stable_components`` as
    an int."""
    rng = np.random.default_rng(17)
    X_rank_2 = rng.standard_normal((20, 2)) @ rng.standard_normal((2, 6))
    Y = rng.standard_normal((20, 2))
    X_full_rank = rng.standard_normal((20, 6))
    # Four components are requested: only two are stable with the X of rank 2 (the fit
    # warns), and all four with the X of full rank.
    for X, expected in ((X_rank_2, 2), (X_full_rank, 4)):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "X score norm is close to zero")
            est = SklearnPLS(n_components=4).fit(X, Y)
        assert type(est.max_stable_components_) is int
        assert est.max_stable_components_ == expected


def test_feature_names_out_name_the_fitted_components():
    """``get_feature_names_out`` names the ``n_components_`` outputs after fit, and
    raises ``NotFittedError`` before."""
    rng = np.random.default_rng(11)
    X, Y = _make_xy(rng, 30, 5, "multi")
    est = SklearnPLS(n_components=3)
    with pytest.raises(NotFittedError):
        est.get_feature_names_out()
    est.fit(X, Y)
    assert est.get_feature_names_out().tolist() == ["pls0", "pls1", "pls2"]


def test_y_rotations_computed_once_at_first_use_after_each_fit(monkeypatch):
    """``fit`` does not compute ``y_rotations_``; their first use after each fit
    does, once, without changing ``vars()`` of the estimator."""
    rng = np.random.default_rng(8)
    X, Y = _make_xy(rng, 30, 5, "multi")
    Y_refit = _make_xy(rng, 30, 5, "multi")[1]
    expected = []
    for y in (Y, Y_refit):
        native = NpPLS().fit(X, y, A=3)
        expected.append({"U": native.transform(X, y)[1], "y_rotations_": native.R_Y[3]})
    pinv = np.linalg.pinv
    calls = []

    def counting_pinv(*args, **kwargs):
        calls.append(None)
        return pinv(*args, **kwargs)

    monkeypatch.setattr(np.linalg, "pinv", counting_pinv)
    est = SklearnPLS(n_components=3)
    for y, outputs in zip((Y, Y_refit), expected):
        est.fit(X, y)
        assert not calls
        state = dict(vars(est))
        actual = {"U": est.transform(X, y)[1], "y_rotations_": est.y_rotations_}
        _assert_bit_identical(actual, outputs)
        assert len(calls) == 1
        assert vars(est).keys() == state.keys()
        assert all(vars(est)[name] is value for name, value in state.items())
        calls.clear()


def test_y_rotations_cache_keeps_no_estimator_alive():
    """The cache of the Y-rotations neither keeps an estimator alive nor keeps its
    entry after the estimator is gone."""
    rng = np.random.default_rng(29)
    X, Y = _make_xy(rng, 30, 5, "multi")
    cache = ikpls.sklearn._Y_ROTATIONS
    gc.collect()
    keys_before = set(cache)
    est = SklearnPLS(n_components=3).fit(X, Y)
    est.transform(X, Y)
    assert id(est) in cache
    est_ref = weakref.ref(est)
    del est
    gc.collect()
    assert est_ref() is None
    assert set(cache) == keys_before


@pytest.mark.parametrize("y_kind", ["1d", "multi"])
def test_inference_does_not_modify_its_input(y_kind):
    """No inference method modifies ``X``, ``y`` or the scores, in the model's dtype
    or in another one."""
    rng = np.random.default_rng(20)
    n_small, n_large = 3, 100
    X, y = _make_xy(rng, 40, 6, y_kind)
    est = SklearnPLS(n_components=3).fit(X, y)
    _assert_both_prediction_paths(est, n_small, n_large)
    for n_samples, input_dtype in product((n_small, n_large), (np.float64, np.float32)):
        X_test, y_test = (
            a.astype(input_dtype) for a in _make_xy(rng, n_samples, 6, y_kind)
        )
        T, U = (
            s.astype(input_dtype) for s in est.transform(X_test.copy(), y_test.copy())
        )
        inputs = {"X": X_test, "y": y_test, "T": T, "U": U}
        inputs_before = {name: value.copy() for name, value in inputs.items()}
        est.predict(X_test)
        est.predict_all_components(X_test)
        est.transform(X_test, y_test)
        est.inverse_transform(T, U)
        _assert_bit_identical(inputs, inputs_before)


@pytest.mark.parametrize("algorithm", [1, 2])
@pytest.mark.parametrize("weighted", [False, True])
def test_round_trips_keep_inference_and_x_scores(algorithm, weighted):
    """Round trips by pickle, joblib, ``copy.copy`` and ``copy.deepcopy`` keep
    inference bit-identical and keep ``x_scores_``, also of unfitted and rebuilt
    estimators."""
    rng = np.random.default_rng(10)
    X, y = _make_xy(rng, 30, 5, "1d")
    X_test, y_test = _make_xy(rng, 100, 5, "1d")
    sample_weight = rng.uniform(0.2, 2.0, 30) if weighted else None
    est = SklearnPLS(n_components=3, algorithm=algorithm).fit(
        X, y, sample_weight=sample_weight
    )
    for original in (est, _rebuild_from_public_state(est)):
        expected = _inference_outputs(original, X_test, y_test)
        for restored in _round_trips(original):
            _assert_bit_identical(
                _inference_outputs(restored, X_test, y_test), expected
            )
            _assert_same_x_scores(restored.x_scores_, est.x_scores_)
    unfitted = SklearnPLS(n_components=4, dtype=np.float32)
    for restored in _round_trips(unfitted):
        assert restored.get_params() == unfitted.get_params()
        with pytest.raises(NotFittedError):
            restored.predict(X_test)


# --- Remove in 7.0.0: deprecated inner_ and upgrade of pickles from ikpls < 6.4.0 ---


class _ChemotoolsStylePLS(SklearnPLS):
    """Laid out like chemotools 0.5.0's ``PLSRegression``: one ``scale`` parameter
    instead of the centering and scaling flags, which (with ``ddof``) are read-only
    properties, and a ``fit`` that reads the deprecated ``inner_`` to set its own
    ``x_scores_``."""

    def __init__(
        self, n_components=2, *, scale=True, algorithm=1, copy=True, dtype=np.float64
    ):
        self.n_components = n_components
        self.scale = scale
        self.algorithm = algorithm
        self.copy = copy
        self.dtype = dtype

    center_X = center_Y = property(lambda self: True)
    scale_X = scale_Y = property(lambda self: self.scale)
    ddof = property(lambda self: 1)

    def fit(self, X, y):
        super().fit(X, y)
        if self.algorithm == 2:
            X = np.asarray(X, dtype=self.dtype)
            self.x_scores_ = self.inner_.transform(X, n_components=self.n_components_)
        else:
            self.x_scores_ = np.copy(self.inner_.T)
        return self


# The fitted attributes that ikpls 6.3.0 pickled, besides inner_, _y_1d and
# _n_features_out.
_FITTED_BY_6_3 = (
    "n_features_in_",
    "n_components_",
    "max_stable_components_",
    "x_weights_",
    "y_weights_",
    "x_loadings_",
    "y_loadings_",
    "x_rotations_",
    "coef_",
    "intercept_",
)


def _pre_6_4_state(est):
    """The state that ikpls < 6.4.0 pickled for the fitted `est`, with the
    ``x_scores_`` that the ``fit`` of ``_ChemotoolsStylePLS`` sets."""
    state = {name: vars(est)[name] for name in (*est.get_params(), *_FITTED_BY_6_3)}
    state["inner_"] = vars(est)["_inner"]
    state["_y_1d"] = est.predict_1d_
    state["_n_features_out"] = est.n_components_
    if isinstance(est, _ChemotoolsStylePLS):
        state["x_scores_"] = est.x_scores_
    return state


@pytest.mark.parametrize("cls", [SklearnPLS, _ChemotoolsStylePLS])
def test_pre_6_4_pickles_are_upgraded(cls):
    """An estimator pickled by ikpls < 6.4.0 is upgraded when unpickled and infers as
    before."""
    rng = np.random.default_rng(9)
    X, y = _make_xy(rng, 30, 5, "1d")
    X_test, y_test = _make_xy(rng, 100, 5, "1d")
    # x_mean_ is None, although the inner model computes X_mean to scale X.
    params = {"center_X": False} if cls is SklearnPLS else {}
    with warnings.catch_warnings():
        # The subclass's fit reads inner_.
        warnings.filterwarnings("ignore", "`inner_` is deprecated", FutureWarning)
        est = cls(n_components=3, **params).fit(X, y)
    legacy = cls.__new__(cls)
    vars(legacy).update(_pre_6_4_state(est))
    unpickled = pickle.loads(pickle.dumps(legacy))  # nosec B301
    assert not {"inner_", "_y_1d", "_n_features_out"} & vars(unpickled).keys()
    _assert_bit_identical(
        _inference_outputs(unpickled, X_test, y_test),
        _inference_outputs(est, X_test, y_test),
    )
    # A PLS gets None: its inner model does not record whether it was fitted with
    # sample weights. The subclass keeps the x_scores_ that its fit set.
    _assert_same_x_scores(
        unpickled.x_scores_, None if cls is SklearnPLS else est.x_scores_
    )


def test_inner_is_deprecated():
    """``inner_`` warns with a ``FutureWarning`` and returns the fitted
    ``ikpls.numpy.PLS``; unfitted and rebuilt estimators have none."""
    rng = np.random.default_rng(6)
    X, Y = _make_xy(rng, 30, 5, "multi")
    est = SklearnPLS(n_components=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not hasattr(est, "inner_")
        est.fit(X, Y)
        assert not hasattr(_rebuild_from_public_state(est), "inner_")
    with pytest.warns(FutureWarning, match="`inner_` is deprecated"):
        inner = est.inner_
    assert isinstance(inner, NpPLS)
    np.testing.assert_array_equal(inner.predict(X, n_components=3), est.predict(X))


@pytest.mark.parametrize("algorithm", [1, 2])
@pytest.mark.parametrize("weighted", [False, True])
def test_pickles_store_B_and_x_scores_once_and_restore_the_inner_model(
    algorithm, weighted
):
    """pickle and joblib store ``B_`` and ``x_scores_`` once, although ``inner_``
    holds them too, and round trips restore its ``B`` and ``T``."""
    rng = np.random.default_rng(15)
    X, y = _make_xy(rng, 60, 40, "multi")
    sample_weight = rng.uniform(0.2, 2.0, 60) if weighted else None
    est = SklearnPLS(n_components=10, algorithm=algorithm).fit(
        X, y, sample_weight=sample_weight
    )
    with pytest.warns(FutureWarning, match="`inner_` is deprecated"):
        inner = est.inner_
    # T is x_scores_, or with sample weights the weighted scores; None with
    # Algorithm #2.
    arrays = [array for array in (inner.B, inner.T) if array is not None]
    for blob, array in product((pickle.dumps(est), _joblib_dump(est)), arrays):
        # order="A": as pickle and joblib store it (T is Fortran-ordered).
        assert blob.count(array.tobytes(order="A")) == 1
    for restored in _round_trips(est):
        with pytest.warns(FutureWarning, match="`inner_` is deprecated"):
            restored_inner = restored.inner_
        assert restored_inner.B is restored.B_
        _assert_same_x_scores(restored_inner.T, inner.T)
    # Pickling left the estimator's own inner model as it was.
    assert inner.B is est.B_
    assert (inner.T is None) is (algorithm == 2)


@pytest.mark.parametrize("algorithm", [1, 2])
def test_chemotools_style_subclass_fits_and_round_trips(algorithm):
    """A subclass like chemotools 0.5.0's ``PLSRegression`` fits, reading ``inner_``,
    and round trips keep its inference and its own ``x_scores_``."""
    rng = np.random.default_rng(7)
    X, y = _make_xy(rng, 30, 5, "1d")
    X_test, y_test = _make_xy(rng, 100, 5, "1d")
    est = _ChemotoolsStylePLS(n_components=3, algorithm=algorithm)
    with pytest.warns(FutureWarning, match="`inner_` is deprecated"):
        est.fit(X, y)
    assert_allclose(est.x_scores_, est.transform(X), atol=1e-10)
    expected = _inference_outputs(est, X_test, y_test)
    for restored in [*_round_trips(est), _rebuild_from_public_state(est)]:
        _assert_bit_identical(_inference_outputs(restored, X_test, y_test), expected)
        _assert_same_x_scores(restored.x_scores_, est.x_scores_)
