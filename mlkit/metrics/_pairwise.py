import logging

import numpy as np
from numba import njit, prange

from mlkit.utils._typing import (
    Features,
    MetricType,
    Samples2D,
)

logger = logging.getLogger(__name__)


def pairwise_distances(
    x: Features,
    y: Features | None = None,
    metric: MetricType = "euclidean",
    **kwargs,
) -> Samples2D:
    """
    Compute the distance matrix from a feature array x and optional y.
    This function takes one or two feature arrays or a distance matrix, and returns a distance matrix.

    For more info: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise_distances.html

    Args:
        x: features; shape (n_samples_x, n_features)
        y: features; shape (n_samples_y, n_features)
        metric: distance metric
        kwargs: other parameters (e.g. power parameter for Minkowski metric)

    Returns:
        Distance matrix; shape (n_samples_x, n_samples_x) or (n_samples_x, n_samples_y)
    """
    if callable(metric):
        return metric(x, x if y is None else y)

    match metric:
        case "manhattan":
            _p = 1.0
        case "euclidean":
            _p = 2.0
        case "minkowski":
            p = kwargs.get("p", 2.0)
            _p = float(p)
        case "precomputed":
            return x.copy()

    if y is None:
        return _pairwise_distances_symmetric(x, _p)
    else:
        return _pairwise_distances_general(x, y, _p)


@njit(parallel=True, fastmath=True)
def _pairwise_distances_symmetric(x, p):
    n_samples = len(x)
    distance = np.zeros((n_samples, n_samples))

    for i in prange(n_samples):
        for j in range(i + 1, n_samples):
            dist = _minkowski_dist(x[i], x[j], p)
            distance[i][j] = dist
            # symmetric matrix
            distance[j][i] = dist

    return distance


@njit(parallel=True, fastmath=True)
def _pairwise_distances_general(x, y, p):
    n_samples_x, n_samples_y = len(x), len(y)
    distance = np.zeros((n_samples_x, n_samples_y))

    for i in prange(n_samples_x):
        for j in range(n_samples_y):
            dist = _minkowski_dist(x[i], y[j], p)
            distance[i][j] = dist

    return distance


@njit(fastmath=True)
def _minkowski_dist(v1, v2, p):
    n_features = len(v1)
    dist = 0.0
    for k in range(n_features):
        dist += abs(v1[k] - v2[k]) ** p
    return dist ** (1.0 / p)
