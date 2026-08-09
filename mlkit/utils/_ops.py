import heapq
from collections.abc import Hashable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ._typing import NonNegativeFloat


@dataclass(slots=True, frozen=True)
class EPSILON:
    # float64 machine epsilon
    # best used for zero division
    SMOOTH: float = 1e-15

    # often used to prevent matrix singularity
    # hence use for regularization
    REG: float = 1e-12

    # numerically stable computations involving exponent
    # [-20,20] or [-50,50] are commonly used
    EXP_MIN: float = -50.0
    EXP_MAX: float = 50.0

    # common convergence tolerance
    # used in optimization stopping criteria
    CONVERGE: float = 1e-4


EPS = EPSILON()


def logit(x):
    """Computes logits (log-odds) for probabilities.

    Args:
        x: continuous values in range [0.0, 1.0]

    Returns:
        Continuous values in range (-inf, inf)
    """
    x_clip = np.clip(x, EPS.SMOOTH, 1.0 - EPS.SMOOTH)
    return np.log(x_clip / (1.0 - x_clip))


def expit(x):
    """Numerically stable sigmoid function (probabilities from logits).

    Args:
        x: continuous values in range (-inf, inf)

    Returns:
        Continuous values in range [0.0, 1.0]
    """
    x_clip = np.clip(x, EPS.EXP_MIN, None)
    return 1.0 / (1.0 + np.exp(-x_clip))


def softmax(x, axis=-1):
    """Numerically stable softmax function to prevent overflow.

    Args:
        x: continuous values in range (-inf, inf)

    Returns:
        Continuous values in range [0.0, 1.0]
    """
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shift)
    return exp_x / exp_x.sum(axis=axis, keepdims=True)


def log_softmax(x, axis=-1):
    """Computes log(softmax(x)) without underflow/overflow.

    Args:
        x: continuous values in range (-inf, inf)

    Returns:
        Continuous values in range (-inf, 0.0]
    """
    x_max = np.max(x, axis=axis, keepdims=True)
    # log-sum-exp trick
    log_sum_exp = x_max + np.log(np.sum(np.exp(x - x_max), axis=axis, keepdims=True))
    return x - log_sum_exp


def weighted_median(
    y: np.ndarray, sample_weight: np.ndarray, axis: int | None = None
) -> float | np.ndarray:
    """
    Computes the weighted median along a specified axis.
    """
    match axis:
        case None:
            sort_idx = np.argsort(y)
            y_sorted = y[sort_idx]
            w_sorted = sample_weight[sort_idx]
            cum_weights = np.cumsum(w_sorted)
            cutoff = cum_weights[-1] / 2.0
            median_idx = np.searchsorted(cum_weights, cutoff, side="left")
            return float(y_sorted[median_idx])
        case _:
            n_samples = y.shape[0]
            sort_idx = np.argsort(y, axis=axis)
            y_sorted = np.take_along_axis(y, sort_idx, axis=axis)

            if sample_weight.ndim == 1:
                w_broadcast = np.broadcast_to(sample_weight, y.shape)
            else:
                w_broadcast = sample_weight

            w_sorted = np.take_along_axis(w_broadcast, sort_idx, axis=axis)
            w_sorted = np.maximum(w_sorted, 1e-15)
            w_sorted_norm = w_sorted / w_sorted.sum(axis=axis, keepdims=True)
            cum_weights = np.cumsum(w_sorted_norm, axis=axis)

            preds = np.zeros(n_samples, dtype=np.float64)
            for i in range(n_samples):
                median_idx = np.searchsorted(cum_weights[i], 0.5, side="left")
                median_idx = min(median_idx, y.shape[1] - 1)
                preds[i] = y_sorted[i, median_idx]
            return preds


def safe_divide(numer: npt.ArrayLike, denom: npt.ArrayLike, fill_val: float = 0.0):
    """
    Safely process zero division case (if any).
    """
    numer_ = np.asarray(numer, dtype=np.float64)
    denom_ = np.asarray(denom, dtype=np.float64)
    return np.divide(
        numer_,
        denom_,
        out=np.full_like(numer_, fill_val, dtype=np.float64),
        where=denom_ != 0,
    )


def dijkstra(
    root: Hashable, adj_list: dict[Hashable, list[tuple[NonNegativeFloat, Hashable]]]
) -> dict[Hashable, NonNegativeFloat]:
    """
    Computes the shortest paths from a single source node using Dijkstra's algorithm.

    Args:
        root: the starting node for the pathfinding
        adj_list: an adjacency list representing the graph

    Returns:
        A dictionary mapping each reachable node to its minimum distance from the root
    """
    min_distance = {}
    min_heap = [(0.0, root)]

    while min_heap:
        weight, node = heapq.heappop(min_heap)
        if node in min_distance:
            continue

        min_distance[node] = weight
        if node not in adj_list:
            continue

        for neighbor_w, neighbor in adj_list[node]:
            if neighbor not in min_distance:
                heapq.heappush(min_heap, (weight + neighbor_w, neighbor))

    return min_distance
