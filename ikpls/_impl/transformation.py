"""
Contains the transformation shared by ``ikpls.numpy.PLS`` and ``ikpls.sklearn.PLS``:
the conversion of inputs, their centering and scaling, the scores of X and Y, and the
reconstruction of X and Y from their scores.

Author: Ole-Christian Galbo Engstrøm
E-mail: ocge@foss.dk
"""

from collections.abc import Mapping
from typing import Optional, Tuple

import numpy as np
import numpy.typing as npt

_Array = npt.NDArray[np.floating]


def as_2d_array(
    arr: Optional[npt.ArrayLike], dtype: npt.DTypeLike
) -> Optional[npt.NDArray]:
    """`arr` as an array of `dtype`, a 1D one as a column. None stays None."""
    if arr is not None:
        arr = np.asarray(arr, dtype=dtype)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
    return arr


def copy_if_shared(
    arr: Optional[npt.NDArray], original: Optional[npt.ArrayLike], copy: bool
) -> Optional[npt.NDArray]:
    """
    `arr`, which `as_2d_array` converted from `original`, ready to be centered and
    scaled in place: if `copy` (a statistic will be applied, and `original` must not
    be modified), a copy of `arr` if it may share memory with `original`, else `arr`.
    """
    if copy and np.may_share_memory(arr, original):
        return arr.copy()
    return arr


def center_scale(arr: _Array, mean: Optional[_Array], std: Optional[_Array]) -> _Array:
    """``(arr - mean) / std`` in place; a statistic that is None is not applied."""
    if mean is not None:
        arr -= mean
    if std is not None:
        arr /= std
    return arr


def undo_center_scale(
    arr: _Array, mean: Optional[_Array], std: Optional[_Array]
) -> _Array:
    """``arr * std + mean`` in place; a statistic that is None is not applied."""
    if std is not None:
        arr *= std
    if mean is not None:
        arr += mean
    return arr


def _centered_scaled(
    arr: npt.ArrayLike,
    mean: Optional[_Array],
    std: Optional[_Array],
    dtype: npt.DTypeLike,
) -> _Array:
    """`arr` converted, centered and scaled, without modifying `arr`."""
    converted = as_2d_array(arr, dtype)
    converted = copy_if_shared(converted, arr, mean is not None or std is not None)
    return center_scale(converted, mean, std)


def transform(
    X: Optional[npt.ArrayLike],
    Y: Optional[npt.ArrayLike],
    R: _Array,
    R_Y: Optional[Mapping],
    n_components: int,
    X_mean: Optional[_Array],
    X_std: Optional[_Array],
    Y_mean: Optional[_Array],
    Y_std: Optional[_Array],
    dtype: npt.DTypeLike,
) -> Tuple[Optional[_Array], Optional[_Array]]:
    """
    The scores ``T = ((X - X_mean) / X_std) @ R[:, :n_components]`` and
    ``U = ((Y - Y_mean) / Y_std) @ R_Y[n_components]``, computed in `dtype`; a
    statistic that is None is not applied. A score is None if its input is, and
    `R_Y` is indexed only if `Y` is not None. `X` and `Y` are not modified.
    """
    T = U = None
    if X is not None:
        T = _centered_scaled(X, X_mean, X_std, dtype) @ R[:, :n_components]
    if Y is not None:
        U = _centered_scaled(Y, Y_mean, Y_std, dtype) @ R_Y[n_components]
    return T, U


def inverse_transform(
    T: Optional[npt.ArrayLike],
    U: Optional[npt.ArrayLike],
    P: _Array,
    Q: _Array,
    X_mean: Optional[_Array],
    X_std: Optional[_Array],
    Y_mean: Optional[_Array],
    Y_std: Optional[_Array],
    dtype: npt.DTypeLike,
) -> Tuple[Optional[_Array], Optional[_Array]]:
    """
    ``X = T @ P[:, :a].T * X_std + X_mean`` and ``Y = U @ Q[:, :b].T * Y_std + Y_mean``
    for scores `T` with ``a`` and `U` with ``b`` columns, converted to `dtype`; a
    statistic that is None is not applied. A reconstruction is None if its scores are.
    """
    X = Y = None
    if T is not None:
        T = as_2d_array(T, dtype)
        X = undo_center_scale(T @ P[:, : T.shape[1]].T, X_mean, X_std)
    if U is not None:
        U = as_2d_array(U, dtype)
        Y = undo_center_scale(U @ Q[:, : U.shape[1]].T, Y_mean, Y_std)
    return X, Y
