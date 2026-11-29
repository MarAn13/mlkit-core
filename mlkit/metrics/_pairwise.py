import numpy as np
from numba import njit, prange
from numpy.typing import ArrayLike

from mlkit.utils._typing import Float1D, Float2D, MetricType
from mlkit.utils._validation import _check_array, _check_array_dtype, validate_params


@validate_params({"metric": (MetricType,)})
def pairwise_distances(
    x: ArrayLike,
    y: ArrayLike | None = None,
    metric: MetricType = "euclidean",
    **kwargs,
) -> Float2D:
    """Compute the distance matrix from a feature array `x` and optional `y`.

    Args:
        x: Feature matrix of shape `(n_samples_x, n_features)`, or a precomputed pairwise distance matrix of shape `(n_samples_x, n_samples_x)` when `metric="precomputed"`.
        y: Feature matrix of shape `(n_samples_y, n_features)`. Ignored when `metric="precomputed"`.
        metric: Distance metric to use.
        **kwargs: Additional metric parameters (e.g. `p` for `"minkowski"`).

    Returns:
        Distance matrix of shape `(n_samples_x, n_samples_x)` if `y is None` or `(n_samples_x, n_samples_y)` otherwise.
    """
    x_arr = _check_array_dtype(_check_array(x, ndim=2), dtype=np.float64)
    y_arr = (
        _check_array_dtype(_check_array(y, ndim=2), dtype=np.float64)
        if y is not None
        else None
    )

    if metric == "precomputed":
        if x_arr.shape[0] != x_arr.shape[1]:
            raise ValueError(
                f"Expected square distance matrix for metric='precomputed', got {x_arr.shape} shape"
            )
        return np.array(x_arr, dtype=np.float64, copy=True)

    if y_arr is not None and x_arr.shape[1] != y_arr.shape[1]:
        raise ValueError(
            f"Expected x and y to have the same number of features, got {x_arr.shape[1]} and {y_arr.shape[1]} respectively"
        )

    if callable(metric):
        distances = metric(x_arr, y_arr, **kwargs)

        if y_arr is None:
            if distances.shape != (len(x_arr), len(x_arr)):
                raise ValueError(
                    f"Expected distance matrix with shape (n_samples_x, n_samples_x) to be returned for custom metric callable with y=None, got {distances.shape} shape"
                )
        else:
            if distances.shape != (len(x_arr), len(y_arr)):
                raise ValueError(
                    f"Expected distance matrix with shape (n_samples_x, n_samples_y) to be returned for custom metric callable, got {distances.shape} shape"
                )

        return distances

    match metric:
        case "manhattan":
            _p = 1.0
        case "euclidean":
            _p = 2.0
        case "minkowski":
            _p = float(kwargs.get("p", 2.0))
            if _p <= 0:
                raise ValueError(f"Expected p > 0 for Minkowski metric, got {_p}")

    if y_arr is None:
        return _pairwise_distances_symmetric(x_arr, _p)
    else:
        return _pairwise_distances_general(x_arr, y_arr, _p)


@njit(parallel=True, fastmath=True)
def _pairwise_distances_symmetric(x: Float2D, p: float) -> Float2D:
    n_samples = len(x)
    distance = np.zeros((n_samples, n_samples), dtype=np.float64)

    for i in prange(n_samples):
        for j in range(i + 1, n_samples):
            dist = _minkowski_dist(x[i], x[j], p)
            distance[i, j] = dist
            # symmetric matrix
            distance[j, i] = dist

    return distance


@njit(parallel=True, fastmath=True)
def _pairwise_distances_general(x: Float2D, y: Float2D, p: float) -> Float2D:
    n_samples_x, n_samples_y = len(x), len(y)
    distance = np.zeros((n_samples_x, n_samples_y), dtype=np.float64)

    for i in prange(n_samples_x):
        for j in range(n_samples_y):
            distance[i, j] = _minkowski_dist(x[i], y[j], p)

    return distance


@njit(fastmath=True)
def _minkowski_dist(v1: Float1D, v2: Float1D, p: float) -> float:
    n_features = len(v1)
    dist = 0.0
    for k in range(n_features):
        dist += abs(v1[k] - v2[k]) ** p
    return dist ** (1.0 / p)
