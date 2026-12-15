"""
This file contains the ``PLS`` class: a thin, scikit-learn-conformant
wrapper around ikpls's NumPy ``PLS`` (``ikpls.numpy.PLS``), mirroring
``sklearn.cross_decomposition.PLSRegression``.

The wrapper performs ONLY input validation and plumbing; all PLS math is
delegated unchanged to the inner ``PLS`` (``fit``) and to the code that it uses for
inference (``ikpls._impl``), so the native fast API
(``PLS.fit(X, Y, A)`` / ``PLS.predict`` returning all component counts /
``PLS.cross_validate``) is untouched. ``PLS`` exists to make the NumPy
IKPLS usable inside the scikit-learn ecosystem (``Pipeline``, ``cross_validate``,
``GridSearchCV``).

``PLS`` is conformant both as a *regressor* (``predict`` / ``score``) and
as a dimensionality-reducing *transformer* (``transform`` / ``inverse_transform``,
each supporting both ``X`` and ``Y``), and exposes the standard ``PLSRegression``
fitted attributes (``x_weights_``, ``y_weights_``, ``x_loadings_``,
``y_loadings_``, ``x_rotations_``, ``y_rotations_``, ``coef_``, ``intercept_``).
The vectorized
all-components prediction (shape ``(A, N, M)``) remains available via
``predict_all_components``.

Author: Ole-Christian Galbo Engstrøm
E-mail: ocge@foss.dk
"""

import copy
import warnings
import weakref
from numbers import Integral
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
from sklearn.base import (
    BaseEstimator,
    ClassNamePrefixFeaturesOutMixin,
    MultiOutputMixin,
    RegressorMixin,
    TransformerMixin,
)
from sklearn.metrics import r2_score
from sklearn.utils import Tags
from sklearn.utils._param_validation import Interval, Options
from sklearn.utils.validation import check_array, check_is_fitted, validate_data

from ikpls._impl.prediction import as_row as _as_row
from ikpls._impl.prediction import predict as _predict
from ikpls._impl.r_y_mapping import _R_Y_Mapping
from ikpls._impl.transformation import inverse_transform as _inverse_transform
from ikpls._impl.transformation import transform as _transform
from ikpls.numpy import PLS as _NumpyPLS

# Array-like data arguments to the public methods (``X`` / ``y`` /
# ``sample_weight``) are typed ``Any`` rather than ``npt.ArrayLike`` on purpose.
# Each public method is a validation boundary: it delegates to scikit-learn's
# ``validate_data`` / ``check_array``, which raise the sklearn-conformant errors
# for unsupported input (e.g. sparse matrices rejected because
# ``input_tags.sparse`` is False). The test suite runs with typeguard
# (``--typeguard-packages=ikpls``); a strict ``npt.ArrayLike`` annotation would
# make typeguard raise a ``TypeCheckError`` on such adversarial input *before* the
# body runs, pre-empting that validation and breaking ``check_estimator``. The
# honest array-like shapes are documented in each method's docstring instead.
_ArrayLikeInput = Any

# Return type of the score-producing methods: the X-scores alone, or the
# (X-scores, Y-scores) tuple when Y is supplied.
_Scores = Union[
    npt.NDArray[np.floating],
    Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]],
]

# A fitted centering or scaling statistic (``x_mean_`` etc.): an array of shape (n,),
# or None if inference does not apply it.
_Statistic = Optional[npt.NDArray[np.floating]]

# The Y-rotations of each estimator that has used them (see PLS._cached_y_rotations),
# kept outside the estimators so that inference never changes their attributes and
# the cache is neither pickled nor copied.
_YRotationsEntry = Tuple["weakref.ReferenceType[PLS]", _R_Y_Mapping]
_Y_ROTATIONS: Dict[int, _YRotationsEntry] = {}

# The arrays that a fitted estimator can share with its inner model, as (attribute of
# the inner model, public fitted attribute of the estimator).
# Remove _SHARED_WITH_INNER in 7.0.0, with inner_.
_SHARED_WITH_INNER = (("B", "B_"), ("T", "x_scores_"))

# Remove _INNER_DEPRECATION in 7.0.0, with inner_.
_INNER_DEPRECATION = (
    "`inner_` is deprecated in ikpls 6.4.0 and will be removed in 7.0.0. Its fitted "
    "state is in the estimator's public attributes `B_`, `x_mean_`, `x_std_`, "
    "`y_mean_`, `y_std_`, `x_weights_`, `x_loadings_`, `y_loadings_`, "
    "`x_rotations_`, `y_rotations_`, `max_stable_components_` and `x_scores_` (the "
    "training X-scores, None with `algorithm=2` or `sample_weight`); for the "
    "predictions with every number of components, use `predict_all_components(X)`, "
    "and for the X-scores of any data, `transform(X)`."
)


def _inference_state(inner: _NumpyPLS) -> Dict[str, _Statistic]:
    """
    The public fitted attributes ``B_``, ``x_mean_``, ``x_std_``, ``y_mean_`` and
    ``y_std_`` of a ``PLS`` whose fitted ``ikpls.numpy.PLS`` is `inner`. Used by
    ``PLS.fit`` and by ``PLS.__setstate__`` to upgrade states pickled by ikpls < 6.4.0.

    A statistic is None if inference does not apply it, even if `inner` computed it
    (`inner` computes the mean of X whenever it scales X, as the standard deviation
    is taken about it). Whether a statistic is applied is read from `inner`'s own
    flags, which always describe its fit, never from the estimator's parameters: a
    subclass may define those as read-only properties, which a pickled state then
    does not contain.
    """
    # B is not copied: it can be large, and the deprecated inner_ holds it too (so
    # PLS.__getstate__ pickles the inner model without B, and it is pickled once).
    # The statistics are 1D views of `inner`'s (1, n) arrays, neither copied nor
    # cast: inference must apply exactly these numbers to stay bit-identical to
    # ikpls.numpy.PLS, and with dtype=float32 and sample weights, a standard
    # deviation can be float64.
    return {
        "B_": inner.B,
        "x_mean_": inner.X_mean.ravel() if inner.center_X else None,
        "x_std_": inner.X_std.ravel() if inner.scale_X else None,
        "y_mean_": inner.Y_mean.ravel() if inner.center_Y else None,
        "y_std_": inner.Y_std.ravel() if inner.scale_Y else None,
    }


class PLS(
    ClassNamePrefixFeaturesOutMixin,
    TransformerMixin,
    RegressorMixin,
    MultiOutputMixin,
    BaseEstimator,
):
    """scikit-learn-conformant transformer + regressor wrapping ikpls's PLS.

    Mixin order mirrors sklearn's own ``_PLS`` base
    (``ClassNamePrefixFeaturesOutMixin, TransformerMixin, RegressorMixin,
    MultiOutputMixin, BaseEstimator``):

    * ``ClassNamePrefixFeaturesOutMixin`` provides ``get_feature_names_out``
      from ``_n_features_out``, a property that returns ``n_components_`` (output
      names like ``pls0 .. pls{A-1}``).
    * ``TransformerMixin`` provides ``fit_transform`` (fit then transform) and
      sets the ``transformer_tags``.
    * ``RegressorMixin`` provides the regressor tags; ``score`` is overridden
      below for an explicit signature.
    * ``MultiOutputMixin`` marks the estimator as natively multi-output
      (``target_tags.multi_output = True``), matching ``PLSRegression``: PLS
      handles a 2D ``Y`` with multiple targets directly.
    * ``BaseEstimator`` is last, as required.

    Parameters mirror ``ikpls.numpy.PLS`` plus ``n_components`` (which
    maps to the inner ``A``). The constructor stores parameters verbatim and
    performs no validation, as required by the sklearn estimator contract.

    Parameters
    ----------
    n_components : int, default=1
        Number of PLS components (latent variables). Maps to the inner ``A``.

    algorithm : int, default=1
        Improved Kernel PLS algorithm to use, either 1 or 2.

    center_X, center_Y, scale_X, scale_Y : bool, default=True
        Whether to (training-set) center / scale the predictors / responses.

    ddof : int, default=0
        Delta degrees of freedom for the (weighted) standard deviation used in
        scaling.

    copy : bool, default=True
        Whether to copy the input arrays.

    dtype : type, default=numpy.float64
        Floating point dtype used for the computations.

    Attributes
    ----------
    n_components_ : int
        The number of components fitted, ``n_components``.

    B_ : ndarray of shape (n_components, n_features, n_targets)
        The regression coefficients (inner ``PLS.B``) for ``X`` and ``Y`` centered
        and scaled as ``center_X``, ``center_Y``, ``scale_X`` and ``scale_Y``
        select: ``B_[a - 1]`` for ``a`` components.

    x_mean_ : ndarray of shape (n_features,) or None
        The (weighted) mean of the training ``X``, which centers ``X``. None if
        ``center_X=False``.

    x_std_ : ndarray of shape (n_features,) or None
        The (weighted) standard deviation of the training ``X``, with ``ddof``,
        which scales ``X``; values at or below the machine epsilon of ``dtype``
        are 1. None if ``scale_X=False``.

    y_mean_ : ndarray of shape (n_targets,) or None
        As ``x_mean_``, for ``Y``. None if ``center_Y=False``.

    y_std_ : ndarray of shape (n_targets,) or None
        As ``x_std_``, for ``Y``. None if ``scale_Y=False``.

    predict_1d_ : bool
        Whether ``y`` was 1D at :meth:`fit`, in which case :meth:`predict`
        returns a 1D array.

    x_weights_ : ndarray of shape (n_features, n_components)
        The PLS weights for ``X`` (inner ``PLS.W``).

    y_weights_ : ndarray of shape (n_targets, n_components)
        The PLS weights for ``Y`` (inner ``PLS.C``). In Improved Kernel PLS these
        equal ``y_loadings_``, matching ``sklearn.cross_decomposition.PLSRegression``
        (whose ``y_weights_`` equals its ``y_loadings_``).

    x_loadings_ : ndarray of shape (n_features, n_components)
        The PLS loadings for ``X`` (inner ``PLS.P``).

    y_loadings_ : ndarray of shape (n_targets, n_components)
        The PLS loadings for ``Y`` (inner ``PLS.Q``).

    x_rotations_ : ndarray of shape (n_features, n_components)
        The rotations mapping ``X`` directly to its scores (inner ``PLS.R``).

    y_rotations_ : ndarray of shape (n_targets, n_components)
        The rotations mapping ``Y`` directly to its scores (inner ``PLS.R_Y``).
        Exposed as a lazy property: it requires a pseudo-inverse that is computed
        (and cached) on first access rather than during :meth:`fit`.

    x_scores_ : ndarray of shape (n_samples, n_components) or None
        The X-scores of the training samples, which Improved Kernel PLS Algorithm #1
        computes during :meth:`fit` (inner ``PLS.T``); they equal ``transform(X)``
        of the training ``X`` up to rounding. None if ``algorithm=2`` or if
        :meth:`fit` was given ``sample_weight``; ``transform(X)`` then gives them.

    coef_ : ndarray of shape (n_targets, n_features)
        Regression coefficients, matching ``sklearn.cross_decomposition.
        PLSRegression.coef_``. As in scikit-learn, ``predict`` effectively centers
        ``X``, so ``predict(X) == (X - X_mean) @ coef_.T + intercept_`` (not
        ``X @ coef_.T + intercept_``).

    intercept_ : ndarray of shape (n_targets,)
        Intercept term. Following ``sklearn.cross_decomposition.PLSRegression``,
        this is the (weighted) mean of ``Y`` used for centering (zeros when
        ``center_Y=False``).

    n_features_in_ : int
        Number of features seen during :meth:`fit`.

    max_stable_components_ : int
        Number of leading, numerically stable components determined during
        :meth:`fit` (from the inner ``ikpls.numpy.PLS.max_stable_components``).
        Equals ``n_components`` unless a component is detected as unstable -- when an
        X-weight norm underflows below machine epsilon (the X-Y cross-covariance is
        exhausted) or a component's score norm ``t^T t`` collapses relative to the
        largest score norm seen so far (a null-space direction past the numerical rank
        of ``X``). Components past this count carry no predictive information: the
        coefficients are carried forward, so ``predict`` with more components returns
        the same result as with ``max_stable_components_``.

    inner_ : ikpls.numpy.PLS
        The ``ikpls.numpy.PLS`` that :meth:`fit` fitted.

        .. deprecated:: 6.4.0
            ``inner_`` will be removed in 7.0.0, and every access that returns it
            emits a ``FutureWarning``. Use the public fitted attributes above,
            :meth:`predict_all_components` for the predictions with every number of
            components, and :meth:`transform` for the X-scores of any data. An
            estimator rebuilt from its public fitted attributes has no ``inner_``.

    Notes
    -----
    Improved Kernel PLS does not form a separate Y-weights matrix in its inner
    loop (it computes the Y *loadings* ``y_loadings_`` directly). Following
    ``sklearn.cross_decomposition.PLSRegression`` -- whose ``y_weights_`` equals
    its ``y_loadings_`` -- ``y_weights_`` (inner ``PLS.C``, which equals inner
    ``PLS.Q``) holds the same values as ``y_loadings_``.

    Inference uses only the constructor parameters and the public fitted
    attributes (those whose names end in ``_``), so a fitted estimator can be
    rebuilt from ``get_params()`` plus those attributes, e.g. by tools that save
    estimators without pickle.

    For the fast native API -- fitting once and predicting with every number of
    components ``1..A`` in a single call (shape ``(A, N, M)``), and the built-in
    fast ``cross_validate`` -- use :class:`ikpls.numpy.PLS` directly. This
    wrapper exposes the all-components prediction via
    :meth:`predict_all_components`.

    ``X`` scores and ``Y`` scores can be obtained via the `transform` method.
    """

    # scikit-learn parameter constraints, validated at fit by _validate_params.
    _parameter_constraints: dict = {
        "n_components": [Interval(Integral, 1, None, closed="left")],
        "algorithm": [Options(Integral, {1, 2})],
        "center_X": ["boolean"],
        "center_Y": ["boolean"],
        "scale_X": ["boolean"],
        "scale_Y": ["boolean"],
        "ddof": [Interval(Integral, 0, None, closed="left")],
        "copy": ["boolean"],
        "dtype": "no_validation",
    }

    def __init__(
        self,
        # The constructor parameters are intentionally left unannotated: the
        # scikit-learn contract requires __init__ to store them verbatim and defer
        # validation to fit (via _parameter_constraints / _validate_params).
        # Annotating them would make typeguard (which the test suite runs via
        # --typeguard-packages=ikpls) reject non-conforming values at construction
        # instead of the clean fit-time InvalidParameterError. The expected
        # types/values are documented in the Parameters section above.
        n_components=1,
        algorithm=1,
        center_X=True,
        center_Y=True,
        scale_X=True,
        scale_Y=True,
        ddof=0,
        copy=True,
        dtype=np.float64,
    ) -> None:
        self.n_components = n_components
        self.algorithm = algorithm
        self.center_X = center_X
        self.center_Y = center_Y
        self.scale_X = scale_X
        self.scale_Y = scale_Y
        self.ddof = ddof
        self.copy = copy
        self.dtype = dtype

    def fit(
        self,
        X: _ArrayLikeInput,
        y: Optional[_ArrayLikeInput],
        sample_weight: Optional[_ArrayLikeInput] = None,
    ) -> "PLS":
        """Fit the PLS model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Predictor variables.

        y : array-like of shape (n_samples,) or (n_samples, n_targets)
            Response variables.

        sample_weight : array-like of shape (n_samples,), optional
            Per-sample weights passed to the inner PLS.

        Returns
        -------
        self : object
            The fitted estimator.
        """
        # Validate all constructor parameters against _parameter_constraints
        # first, so a bad value raises a clean InvalidParameterError before any
        # data work (sklearn-style fail-fast).
        self._validate_params()

        # y is required to fit (supervised), even though the transformer side of the
        # API does not require it (target_tags.required is False). Raise a clear
        # message: with required=False, validate_data would otherwise route the
        # fit-only kwargs below into check_array and fail with an opaque TypeError.
        if y is None:
            raise ValueError(
                f"{self.__class__.__name__} is a supervised estimator: fit requires "
                "y, but y is None."
            )

        # Validate + record n_features_in_. reset=True because fit defines it.
        # multi_output=True lets (N, M) y through; 1D y stays 1D. ensure_min_samples=2
        # because PLS needs variance to fit (a single sample makes the scaled std
        # degenerate); validate_data then raises scikit-learn's standard
        # too-few-samples message, which the estimator checks accept.
        X, y = validate_data(
            self,
            X,
            y,
            reset=True,
            multi_output=True,
            y_numeric=True,
            dtype="numeric",
            ensure_min_samples=2,
        )

        # n_components cannot exceed the rank bound, matching scikit-learn's
        # PLSRegression, which requires 1 <= n_components <= min(n_samples,
        # n_features). Checked here (after validate_data) because the bound needs
        # the validated shapes.
        rank_upper_bound = min(X.shape[0], X.shape[1])
        if self.n_components > rank_upper_bound:
            raise ValueError(
                f"n_components={self.n_components} must be <= "
                f"min(n_samples, n_features)={rank_upper_bound}."
            )

        # A (N, 1) column-vector y is first-class here (multi-output estimator with
        # M = 1, like PLSRegression) -- no DataConversionWarning; predictions simply
        # keep the 2D shape. Whether the user gave 1D y is recorded, like all fitted
        # state except what validate_data set above (n_features_in_ and
        # feature_names_in_), only AFTER inner.fit succeeds (below), so a failed refit
        # leaves the rest of the previous fit intact.
        y_1d = y.ndim == 1

        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight, dtype=self.dtype)

        inner = _NumpyPLS(
            algorithm=self.algorithm,
            center_X=self.center_X,
            center_Y=self.center_Y,
            scale_X=self.scale_X,
            scale_Y=self.scale_Y,
            ddof=self.ddof,
            copy=self.copy,
            dtype=self.dtype,
        )
        # The inner PLS reshapes a 1D y to a 2D column (and casts to self.dtype).
        inner.fit(X, y, A=self.n_components, sample_weight=sample_weight)

        # Everything that inference reads is a public fitted attribute, set below. The
        # inner model is kept only for the deprecated inner_ property.
        # Remove _inner in 7.0.0, with inner_.
        self._inner = inner
        # Whether the user gave 1D y, so that predict can match its shape.
        self.predict_1d_ = y_1d
        self.n_components_ = self.n_components
        # B_ and the centering and scaling statistics that inference applies.
        for name, value in _inference_state(inner).items():
            setattr(self, name, value)
        # Number of leading, numerically stable components reported by the inner PLS
        # (see ikpls.numpy.PLS.max_stable_components): the count before an X-weight
        # norm underflowed or a component's score norm collapsed relative to the
        # largest seen so far (a null-space direction past the numerical rank of X).
        # Coefficients past this count are carried forward, so predicting with more
        # components returns the same result as with max_stable_components_.
        self.max_stable_components_ = int(inner.max_stable_components)
        # The X-scores of the training data, which Algorithm #1 computes during the
        # fit: the inner model's T, not a copy. None for Algorithm #2, whose T is None,
        # and with sample weights, as T then holds the weighted scores (the rule of
        # ikpls.numpy.PLS.fit_transform).
        self.x_scores_ = inner.T if sample_weight is None else None

        # --- Fitted attributes mirroring sklearn.cross_decomposition.PLSRegression.
        # These are the inner PLS matrices; their shapes already follow sklearn's
        # (n_features/n_targets, n_components) convention, so no recomputation is
        # needed. (y_rotations_ is exposed as a lazy property; y_weights_ == Q.)
        # ``np.array`` (not ``np.asarray``) copies, so these attributes share no
        # memory with the inner model or with each other (y_weights_ and y_loadings_
        # are equal but distinct arrays). The copies are tiny ((K, A)/(M, A)) and
        # one-off per fit.
        K = X.shape[1]
        M = 1 if y_1d else y.shape[1]
        self.x_weights_ = np.array(inner.W, dtype=self.dtype)  # (K, A)
        self.y_weights_ = np.array(inner.C, dtype=self.dtype)  # (M, A) == Q
        self.x_loadings_ = np.array(inner.P, dtype=self.dtype)  # (K, A)
        self.y_loadings_ = np.array(inner.Q, dtype=self.dtype)  # (M, A)
        self.x_rotations_ = np.array(inner.R, dtype=self.dtype)  # (K, A)
        # y_rotations_ is intentionally NOT materialized here: it requires the
        # pseudo-inverse of y_loadings_.T, which most callers never touch, so it is
        # exposed as a lazy property below and computed on first access instead.
        self.coef_, self.intercept_ = self._coef_and_intercept(inner, K, M)
        # The fit succeeded: drop the cached Y-rotations of the previous fit, so that
        # the next use computes those of this fit (see _cached_y_rotations).
        _Y_ROTATIONS.pop(id(self), None)
        return self

    def _coef_and_intercept(
        self, inner: _NumpyPLS, K: int, M: int
    ) -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        """``coef_`` of shape (M, K) and ``intercept_`` of shape (M,) of the fitted
        `inner`, for `K` features and `M` targets."""
        # Regression coefficients and intercept follow scikit-learn's PLSRegression
        # convention exactly: coef_ (M, K) is the original-space coefficient and
        # intercept_ is the Y-mean. As in sklearn, predict effectively centers X, so
        # predict(X) == (X - X_mean) @ coef_.T + intercept_ (NOT X @ coef_.T +
        # intercept_). Bp is the preprocessed-space coefficient for A components;
        # predict computes ((X - X_mean)/X_std) @ Bp * Y_std + Y_mean.
        A = self.n_components_
        Bp = np.asarray(inner.B[A - 1], dtype=self.dtype)  # (K, M)
        inv_x_std = (
            1.0 / np.asarray(inner.X_std, dtype=self.dtype).ravel()
            if (self.scale_X and inner.X_std is not None)
            else np.ones(K, dtype=self.dtype)
        )
        y_std = (
            np.asarray(inner.Y_std, dtype=self.dtype).ravel()
            if (self.scale_Y and inner.Y_std is not None)
            else np.ones(M, dtype=self.dtype)
        )
        # ``np.array`` (copy), so intercept_ shares no memory with y_mean_ (a view of
        # the inner Y_mean).
        y_mean = (
            np.array(inner.Y_mean, dtype=self.dtype).ravel()
            if (self.center_Y and inner.Y_mean is not None)
            else np.zeros(M, dtype=self.dtype)
        )
        coef_original_space = (inv_x_std[:, None] * Bp) * y_std[None, :]  # (K, M)
        # coef_ (M, K), sklearn convention; intercept_ (M,) == scikit-learn
        # PLSRegression's intercept_.
        return coef_original_space.T, y_mean

    def fit_transform(
        self, X: _ArrayLikeInput, y: Optional[_ArrayLikeInput] = None, **fit_params
    ) -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        """Fit the model, then return the training scores.

        The default ``TransformerMixin.fit_transform`` calls ``transform(X)`` and
        thus returns only the X-scores. This override instead fits and returns
        ``transform(X, y)`` -- i.e. the ``(x_scores, y_scores)`` tuple, matching
        ``ikpls.numpy.PLS.fit_transform`` and
        ``sklearn.cross_decomposition.PLSRegression.fit_transform``. It goes
        through :meth:`fit` (so a subclass overriding ``fit`` still runs) and
        then :meth:`transform`, so ``fit_transform`` stays consistent with
        ``fit(...).transform(...)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Predictor variables.

        y : array-like of shape (n_samples,) or (n_samples, n_targets)
            Response variables. Required (PLS is supervised).

        **fit_params : dict
            Extra keyword arguments forwarded to :meth:`fit` (e.g.
            ``sample_weight``).

        Returns
        -------
        (x_scores, y_scores) : tuple of ndarray
            The training X-scores and Y-scores, each of shape
            ``(n_samples, n_components)``.
        """
        return self.fit(X, y, **fit_params).transform(X, y)

    @property
    def y_rotations_(self) -> npt.NDArray[np.floating]:
        """The rotations mapping ``Y`` directly to its scores.

        Computed lazily on first access, because it requires a pseudo-inverse
        (the inner ``PLS.R_Y[n_components_]``) that ``fit`` would otherwise pay
        for on every call even though most callers never read it. The
        pseudo-inverse is cached until the next ``fit``, so repeated access
        returns the cached array.

        Returns
        -------
        ndarray of shape (n_targets, n_components)

        Raises
        ------
        NotFittedError
            If the estimator has not been fitted yet. As ``NotFittedError``
            subclasses ``AttributeError``, ``hasattr(est, "y_rotations_")`` is
            ``False`` before fitting, matching the behaviour of a regular fitted
            attribute.
        """
        check_is_fitted(self)
        return self._cached_y_rotations()[self.n_components_]

    def _cached_y_rotations(self) -> _R_Y_Mapping:
        """The ``R_Y`` of ``ikpls.numpy.PLS`` for ``y_loadings_``, cached in
        ``_Y_ROTATIONS`` until :meth:`fit` succeeds or the estimator is garbage
        collected. Keyed by ``id(self)``, so that estimators are never hashed or
        compared; an entry is used only if its weak reference returns this
        estimator, as a dead estimator's id() can be reused."""
        key = id(self)
        entry = _Y_ROTATIONS.get(key)
        if entry is not None and entry[0]() is self:
            return entry[1]
        mapping = _R_Y_Mapping(self.y_loadings_, backend="numpy")
        # The callback binds pop and key, so that it works also at interpreter
        # shutdown, when globals can be gone.
        owner = weakref.ref(
            self, lambda _, pop=_Y_ROTATIONS.pop, key=key: pop(key, None)
        )
        _Y_ROTATIONS[key] = (owner, mapping)
        return mapping

    # Remove inner_ in 7.0.0.
    @property
    def inner_(self) -> _NumpyPLS:
        """Deprecated: the ``ikpls.numpy.PLS`` that :meth:`fit` fitted.

        .. deprecated:: 6.4.0
            ``inner_`` will be removed in 7.0.0. See the class docstring for the
            public fitted attributes that hold its state.

        Raises
        ------
        NotFittedError
            If the estimator has not been fitted yet (without a warning; as
            ``NotFittedError`` subclasses ``AttributeError``,
            ``hasattr(est, "inner_")`` is then ``False``).
        AttributeError
            If the estimator was rebuilt from its public fitted attributes, which
            do not include the inner model.

        Warns
        -----
        FutureWarning
            On every access that returns the inner model.
        """
        check_is_fitted(self)
        inner = self.__dict__.get("_inner")
        if inner is None:
            raise AttributeError(
                f"This {type(self).__name__} has no 'inner_': its fitted state was "
                "restored from its public fitted attributes, which hold all of it. "
                + _INNER_DEPRECATION
            )
        # FutureWarning (stacklevel=2, pointing at the caller): scikit-learn's
        # category for deprecated fitted attributes, which its HTML repr (reading
        # every attribute) and BaseEstimator.__dir__ suppress.
        warnings.warn(_INNER_DEPRECATION, FutureWarning, stacklevel=2)
        return inner

    @property
    def _n_features_out(self) -> Integral:
        """Number of output features of :meth:`transform`, i.e. ``n_components_``;
        read by ``ClassNamePrefixFeaturesOutMixin.get_feature_names_out``. A property
        (as in scikit-learn's ``PCA``) rather than a stored attribute, so that all
        fitted state is in public attributes. Before fit, reading it raises
        ``AttributeError``, so ``get_feature_names_out`` raises ``NotFittedError``.
        """
        return self.n_components_

    # Remove __getstate__ in 7.0.0, with inner_.
    def __getstate__(self) -> Dict[str, Any]:
        """The state to pickle (and to copy with ``copy.copy`` or ``copy.deepcopy``).

        ``B_`` and ``x_scores_``, which can be large, are the inner model's ``B`` and
        ``T``, unless :meth:`fit` had ``sample_weight`` (``x_scores_`` is then None).
        Pickle stores an object that occurs twice only once, but ``joblib.dump``
        stores every occurrence of an array, so it would store them twice. So the
        state holds, instead of the inner model, a shallow copy of it without each
        of ``B`` and ``T`` that is not None and is (the same object as) ``B_`` or
        ``x_scores_``, respectively, and :meth:`__setstate__` sets it to the restored
        public attribute. The inner model's ``T`` of a fit with ``sample_weight`` is
        pickled as it is, as are ``x_scores_`` and ``T`` of a subclass that sets its
        own ``x_scores_``, as chemotools' ``PLSRegression`` does. Neither the
        estimator nor its inner model is modified. As ``B_`` and ``x_scores_`` are
        in the state, a subclass whose ``__setstate__`` does not call this class's
        restores every public fitted attribute; only its deprecated ``inner_`` then
        lacks what was left out.
        """
        state = super().__getstate__()
        inner = state.get("_inner")
        if inner is None:
            return state
        shared = [
            name
            for name, public in _SHARED_WITH_INNER
            if vars(inner).get(name) is not None
            and vars(inner).get(name) is state.get(public)
        ]
        if shared:
            # Copies: on Python >= 3.11, the state can be the estimator's own
            # __dict__, and the inner model is the estimator's own.
            state = dict(state)
            inner = copy.copy(inner)
            for name in shared:
                delattr(inner, name)
            state["_inner"] = inner
        return state

    # Remove __setstate__ in 7.0.0, with inner_: 7.0.0 does not load states pickled
    # by ikpls < 6.4.0.
    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Restore a pickled state, upgrading one pickled by ikpls < 6.4.0.

        Those versions kept fitted state that inference needs in ``inner_`` (the
        fitted ``ikpls.numpy.PLS``), ``_y_1d`` and ``_n_features_out``, and had
        none of ``B_``, ``x_mean_``, ``x_std_``, ``y_mean_``, ``y_std_``,
        ``predict_1d_`` and ``x_scores_``. Such a state is converted to the current
        one, so the restored estimator predicts as before instead of failing. Its
        ``x_scores_`` is None: the inner model does not record whether it was fitted
        with ``sample_weight``, so its ``T`` may hold weighted scores. An
        ``x_scores_`` that a subclass set in its own ``fit``, as chemotools'
        ``PLSRegression`` does, is kept. Otherwise, each of ``B`` and ``T`` that the
        state's inner model lacks, as :meth:`__getstate__` leaves them, is set to the
        state's ``B_`` or ``x_scores_``, respectively. The dict `state` is not
        modified.
        """
        if "inner_" in state:
            state = dict(state)
            inner = state.pop("inner_")
            state["_inner"] = inner
            state["predict_1d_"] = state.pop("_y_1d")
            # Now a property derived from n_components_.
            state.pop("_n_features_out", None)
            state.update(_inference_state(inner))
            # Not the inner model's T: it does not record whether it was fitted with
            # sample weights, with which T holds the weighted scores. A subclass may
            # have set its own x_scores_ (chemotools does), which is kept.
            state.setdefault("x_scores_", None)
        else:
            # Set the inner model's B and T that __getstate__ left out.
            inner = state.get("_inner")
            if inner is not None:
                for name, public in _SHARED_WITH_INNER:
                    if name not in vars(inner) and public in state:
                        setattr(inner, name, state[public])
        super().__setstate__(state)

    def _predict_with_coefficients(
        self, X: npt.NDArray, B: npt.NDArray[np.floating]
    ) -> npt.NDArray[np.floating]:
        """The prediction for the validated `X` with the coefficients `B`, of shape
        (K, M) for one number of components or (A, K, M) for all, computed in the
        dtype of `B` with the same call as ``ikpls.numpy.PLS.predict``."""
        X_validated = X
        X = np.asarray(X, dtype=B.dtype)
        return _predict(
            X,
            B,
            _as_row(self.x_mean_),
            _as_row(self.x_std_),
            _as_row(self.y_mean_),
            _as_row(self.y_std_),
            in_place=True,
            # A converted copy is our own. (`is` first: the common case, and cheaper.)
            overwrite_X=X is not X_validated
            and not np.may_share_memory(X, X_validated),
        )

    def predict(self, X: _ArrayLikeInput) -> npt.NDArray[np.floating]:
        """Predict using ``n_components`` components.

        Returns an array of shape ``(n_samples,)`` if ``y`` was 1D at fit time,
        else ``(n_samples, n_targets)``.
        """
        check_is_fitted(self)
        # reset=False: verify n_features_in_ consistency, reject bad input.
        X = validate_data(self, X, reset=False, dtype="numeric")
        # The coefficients for n_components_ components, as ikpls.numpy.PLS.predict
        # selects them for n_components=n_components_.
        B = self.B_[self.n_components_ - 1]
        preds = self._predict_with_coefficients(X, B)
        # preds is (N, M). Match the y shape the user trained with.
        if self.predict_1d_:
            return preds.ravel()
        return preds

    def predict_all_components(self, X: _ArrayLikeInput) -> npt.NDArray[np.floating]:
        """Fast all-components prediction: returns shape ``(A, N, M)``.

        Preserves ikpls's vectorized feature of predicting with every number
        of components ``1..A`` in a single call.
        """
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype="numeric")
        return self._predict_with_coefficients(X, self.B_)

    def transform(
        self, X: _ArrayLikeInput, y: Optional[_ArrayLikeInput] = None
    ) -> _Scores:
        """Project ``X`` (and optionally ``Y``) onto the latent component space.

        Returns the X-scores ``T`` of shape ``(n_samples, n_components)``. If
        ``y`` is provided, also returns the Y-scores and yields
        ``(x_scores, y_scores)``, matching scikit-learn's
        ``PLSRegression.transform(X, y)``. Computed by the same code as
        ``ikpls.numpy.PLS.transform``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Predictor variables to project.

        y : array-like of shape (n_samples,) or (n_samples, n_targets), optional
            Response variables to project. If given, Y-scores are also returned.

        Returns
        -------
        x_scores : ndarray of shape (n_samples, n_components)
            Returned when ``y`` is None.
        (x_scores, y_scores) : tuple of ndarray
            Returned when ``y`` is given; ``y_scores`` has shape
            ``(n_samples, n_components)``.
        """
        check_is_fitted(self)
        # reset=False: enforce the n_features_in_ established at fit.
        X = validate_data(self, X, reset=False, dtype="numeric")
        # The shared transform casts y and turns a 1D y into a 2D column, so only
        # validation is needed here.
        if y is not None:
            y = check_array(y, dtype="numeric", ensure_2d=False)
        x_scores, y_scores = _transform(
            X,
            y,
            self.x_rotations_,
            None if y is None else self._cached_y_rotations(),
            self.n_components_,
            self.x_mean_,
            self.x_std_,
            self.y_mean_,
            self.y_std_,
            self.B_.dtype,
        )
        return x_scores if y is None else (x_scores, y_scores)

    def inverse_transform(
        self, X: _ArrayLikeInput, y: Optional[_ArrayLikeInput] = None
    ) -> _Scores:
        """Map scores back to the original space.

        ``X`` is the X-scores (as returned by :meth:`transform`); the predictors
        are reconstructed via the X-loadings. If ``y`` (the Y-scores) is given,
        the responses are also reconstructed and ``(X_hat, Y_hat)`` is returned,
        matching scikit-learn's ``PLSRegression.inverse_transform(X, y)``. The
        round trip is exact only when ``n_components`` equals ``n_features`` (for
        ``X``) / ``n_targets`` (for ``Y``); the sklearn transformer test-suite
        does not require an exact round trip for dimensionality-reducing
        transformers, so exposing this is safe.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_components)
            X-scores produced by :meth:`transform`.

        y : array-like of shape (n_samples, n_components), optional
            Y-scores produced by :meth:`transform`.

        Returns
        -------
        X_original : ndarray of shape (n_samples, n_features_in_)
            Reconstructed predictors. Returned alone when ``y`` is None.
        (X_original, Y_original) : tuple of ndarray
            Returned when ``y`` is given; ``Y_original`` has shape
            ``(n_samples, n_targets)``.
        """
        check_is_fitted(self)
        # Scores live in component space, not feature space, so we do NOT validate
        # against n_features_in_. But like PLSRegression's inverse_transform, the
        # scores are check_array-validated: a 1D score vector is REJECTED (sklearn's
        # 'Expected 2D array' message) rather than silently reinterpreted as
        # n_components one-component samples, and non-finite scores are rejected.
        # check_array also casts to the dtype of B_, so the shared inverse_transform's
        # own 2D/dtype coercion is a no-op afterwards.
        dtype = self.B_.dtype
        X = check_array(X, dtype=dtype, input_name="X")
        if y is not None:
            y = check_array(y, dtype=dtype, input_name="y")
        X_original, Y_original = _inverse_transform(
            X,
            y,
            self.x_loadings_,
            self.y_loadings_,
            self.x_mean_,
            self.x_std_,
            self.y_mean_,
            self.y_std_,
            dtype,
        )
        return X_original if y is None else (X_original, Y_original)

    def score(
        self,
        X: _ArrayLikeInput,
        y: _ArrayLikeInput,
        sample_weight: Optional[_ArrayLikeInput] = None,
    ) -> float:
        """Coefficient of determination R^2 of the prediction.

        Predicts with ``n_components`` components and scores against ``y`` with
        scikit-learn's ``r2_score`` (``multioutput='uniform_average'``), matching
        the regressor ``score`` contract, with optional per-sample
        ``sample_weight``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test predictors.

        y : array-like of shape (n_samples,) or (n_samples, n_targets)
            True responses for ``X``.

        sample_weight : array-like of shape (n_samples,), optional
            Per-sample weights.

        Returns
        -------
        score : float
            The R^2 score.
        """
        check_is_fitted(self)
        return r2_score(y, self.predict(X), sample_weight=sample_weight)

    def __sklearn_tags__(self) -> Tags:
        tags = super().__sklearn_tags__()
        # PLS is a poor generic regressor on arbitrary data; sklearn's own
        # PLSRegression sets the same flag so the regressor checks do not
        # demand a good R^2 on the synthetic check datasets.
        tags.regressor_tags.poor_score = True
        # y is required at fit (supervised), but is NOT required by transform.
        tags.target_tags.required = False
        return tags
