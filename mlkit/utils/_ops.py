import heapq
from collections.abc import Hashable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ._typing import ClassLabels1D, Float1D, FloatND, Int1D


@dataclass(slots=True, frozen=True)
class EPSILON:
    """Numerical stability constants and optimization tolerances."""

    # float64 machine epsilon
    # best used for zero division
    SMOOTH: float = 1e-15

    # often used to prevent matrix singularity
    # hence use for regularization
    REG: float = 1e-12

    # numerical stability for linalg solvers
    # used in inversion, solve
    LINALG_REG: float = 1e-6

    # numerically stable computations involving exponent
    # for float32 and float64
    EXP_MIN_32: float = -88.0
    EXP_MAX_32: float = 88.0
    EXP_MIN_64: float = -700.0
    EXP_MAX_64: float = 700.0

    # common convergence tolerance
    # used in optimization stopping criteria
    CONVERGE: float = 1e-4

    # safety margin for floating-point comparisons
    FLOAT_64: float = 1e-12
    FLOAT_32: float = 1e-7


EPS = EPSILON()


def logit(x: FloatND) -> FloatND:
    """Computes logits (log-odds) for probabilities.

    Args:
        x: Continuous values in range `[0.0, 1.0]`.

    Returns:
        Continuous values in range `(-inf, inf)`.
    """
    x_clip = np.clip(x, EPS.SMOOTH, 1.0 - EPS.SMOOTH)
    return np.log(x_clip / (1.0 - x_clip))


def expit(x: FloatND) -> FloatND:
    """Numerically stable sigmoid function (probabilities from logits).

    Args:
        x: Continuous values in range `(-inf, inf)`.

    Returns:
        Continuous values in range `[0.0, 1.0]`.
    """
    # guard against positive overflow (-x_clip)
    x_clip = np.clip(x, EPS.EXP_MIN_64, None)
    return 1.0 / (1.0 + np.exp(-x_clip))


def log_expit(x: FloatND) -> FloatND:
    """Computes log(expit(x)) without underflow/overflow.

    Args:
        x: Continuous values in range `(-inf, inf)`.

    Returns:
        Continuous values in range `(-inf, 0.0]`.
    """
    # equivalent to np.where(x >= 0, -np.log1p(np.exp(-x)), x - np.log1p(np.exp(x)))
    return np.minimum(0.0, x) - np.log1p(np.exp(-np.abs(x)))


def softmax(x: FloatND, axis: int = -1) -> FloatND:
    """Numerically stable softmax function to prevent overflow.

    Args:
        x: Continuous values in range `(-inf, inf)`.

    Returns:
        Continuous values in range `[0.0, 1.0]`.
    """
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shift)
    return exp_x / exp_x.sum(axis=axis, keepdims=True)


def log_softmax(x: FloatND, axis: int = -1) -> FloatND:
    """Computes log(softmax(x)) without underflow/overflow.

    Args:
        x: Continuous values in range `(-inf, inf)`.

    Returns:
        Continuous values in range `(-inf, 0.0]`.
    """
    x_max = np.max(x, axis=axis, keepdims=True)
    # log-sum-exp trick
    log_sum_exp = x_max + np.log(np.sum(np.exp(x - x_max), axis=axis, keepdims=True))
    return x - log_sum_exp


def weighted_median(x: Float1D, sample_weight: Float1D) -> float:
    """
    Computes the weighted median.
    """
    sort_idx = np.argsort(x)
    x_sorted = x[sort_idx]
    w_sorted = sample_weight[sort_idx]
    cum_weights = np.cumsum(w_sorted)
    cutoff = cum_weights[-1] / 2.0
    median_idx = np.searchsorted(cum_weights, cutoff, side="left")
    return float(x_sorted[median_idx])


def safe_divide(
    numer: ArrayLike, denom: ArrayLike, fill_val: float = 0.0, atol: float = 0.0
) -> FloatND:
    """Safely divide arrays or scalars, replacing near-zero denominators.

    Args:
        numer: Numerator array or scalar.
        denom: Denominator array or scalar, broadcast-compatible with `numer`.
        fill_val: Value used where `denom` is zero (or within `atol` of zero).
        atol: Absolute tolerance for treating `denom` elements as zero.

    Returns:
        Divided array of shape `np.broadcast_shapes(numer.shape, denom.shape)`.
    """
    numer_ = np.asarray(numer, dtype=np.float64)
    denom_ = np.asarray(denom, dtype=np.float64)
    shape_ = np.broadcast_shapes(numer_.shape, denom_.shape)

    is_zero = np.isclose(denom_, 0.0, rtol=0.0, atol=atol)

    return np.divide(
        numer_, denom_, out=np.full(shape_, fill_val, dtype=np.float64), where=~is_zero
    )


def dijkstra(
    root: Hashable, adj_list: dict[Hashable, list[tuple[float, Hashable]]]
) -> dict[Hashable, float]:
    """
    Computes the shortest paths from a single source node using Dijkstra's algorithm.

    Args:
        root : The starting node for the pathfinding.
        adj_list : An adjacency list representing the graph.

    Returns:
        A dictionary mapping each reachable node to its minimum distance from the root.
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


def encode_class_labels(
    y: ClassLabels1D, expected_classes: ClassLabels1D | None = None
) -> tuple[ClassLabels1D, int, Int1D]:
    """Encode arbitrary class labels into 0-indexed contiguous integers.

    Args:
        y: Class labels to encode of shape `(n_samples,)`.
        expected_classes: Unique class labels. If provided, `y` is validated and encoded against these labels.

    Returns:
        Unique sorted class labels of shape `(n_classes)`.
        The number of classes.
        Encoded class labels of shape `(n_samples,)`.
    """
    if expected_classes is not None:
        mask_unknown = ~np.isin(y, expected_classes)
        if np.any(mask_unknown):
            raise ValueError(
                f"Found unknown class labels {y[mask_unknown]!r}, expected {expected_classes!r}"
            )

        sorter = np.argsort(expected_classes)
        y_enc = sorter[np.searchsorted(expected_classes, y, sorter=sorter)]
        return expected_classes, len(expected_classes), y_enc

    classes, y_enc = np.unique(y, return_inverse=True)
    return classes, len(classes), y_enc


def compute_class_weight(
    class_weight_meta: dict[int, float] | Literal["balanced"] | None,
    y: Int1D,
    classes: Int1D,
    return_sample_weight: bool = True,
) -> Float1D:
    """Compute class weights or mapped sample weights.

    Args:
        class_weight_meta: Weights associated with classes.
            - if `dict`, `{class_label: weight}`
            - if `None`, all classes are supposed to have weight one
            - if `"balanced"`, uses the values of `y` to automatically adjust weights inversely proportional to class frequencies in the input data as `n_samples / (n_classes * np.bincount(y))`
        y: Original (unencoded) target labels of shape `(n_samples,)`.
        classes: Unique sorted class labels.
        return_sample_weight: If `True`, returns an array of shape `(n_samples,)` mapped to each sample. If `False`, returns an array of shape `(n_classes,)`.

    Returns:
        Weights of shape `(n_samples,)` or `(n_classes,)`.
    """
    n_samples = len(y)
    n_classes = len(classes)

    match class_weight_meta:
        case None:
            weights = np.ones(n_classes, dtype=np.float64)
        case "balanced":
            bincount = np.bincount(y)
            weights = n_samples / (n_classes * bincount[classes])
        case dict():
            weights = np.array(
                [class_weight_meta.get(cls_name, 1.0) for cls_name in classes],
                dtype=np.float64,
            )

    if not return_sample_weight:
        return weights

    class_to_weight_map = dict(zip(classes, weights))
    return np.array([class_to_weight_map[val] for val in y], dtype=np.float64)
