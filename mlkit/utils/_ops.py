import heapq
from collections.abc import Hashable
from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from ._typing import Float1D, Float2D, FloatND, Int1D, Int2D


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


def safe_divide(numer: ArrayLike, denom: ArrayLike, fill_val: float = 0.0) -> FloatND:
    """
    Safely process zero division case (if any).
    """
    numer_ = np.asarray(numer, dtype=np.float64)
    denom_ = np.asarray(denom, dtype=np.float64)
    shape_ = np.broadcast_shapes(numer_.shape, denom_.shape)

    return np.divide(
        numer_,
        denom_,
        out=np.full(shape_, fill_val, dtype=np.float64),
        where=denom_ != 0,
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


class Binner:
    """Transform 2D floating-valued arrays into integer-valued bins.

    Args:
        max_bins: The maximum number of bins allowed. If the number of unique values is less than max_bins then they are used as the number of bins.
        method: Method to calculate the bins edges. `"linear"` divides the space linearly while `"quantile"` divides according to the data density.
    """

    bins_edges_: list[Float1D]
    bins_values_: list[Float1D]
    n_bins_per_feature_: list[int]
    n_features_in_: int

    def __init__(self, max_bins: int, method: Literal["linear", "quantile"]) -> None:
        self.max_bins = max_bins
        self.method = method

    def fit_transform(self, x: Float2D) -> Int2D:
        self.fit(x)
        return self.transform(x)

    def fit(self, x: Float2D) -> Self:
        self._fit(x)
        return self

    def _fit(self, x: Float2D) -> None:
        n_features = x.shape[1]

        self.bins_edges_ = []
        match self.method:
            case "linear":
                edges = np.linspace(x.min(axis=0), x.max(axis=0), self.max_bins + 1)
                for i in range(n_features):
                    self.bins_edges_.append(np.unique(edges[:, i]))
            case "quantile":
                p = np.linspace(0, 100, self.max_bins + 1)
                percentiles = np.percentile(x, p, axis=0)
                for i in range(n_features):
                    edges = np.unique(percentiles[:, i])
                    self.bins_edges_.append(edges)

        self.n_bins_per_feature_ = []
        for i in range(n_features):
            edges = self.bins_edges_[i]
            available_intervals = max(1, len(edges) - 1)
            n_bins = min(available_intervals, self.max_bins)
            self.n_bins_per_feature_.append(max(1, n_bins))

        bins_indices = self._transform(x)
        self.bins_values_ = []
        for i in range(n_features):
            edges = self.bins_edges_[i]
            n_bins = self.n_bins_per_feature_[i]

            # sum of values in each bin
            sum_x = np.bincount(bins_indices[:, i], weights=x[:, i], minlength=n_bins)
            # number of samples in each bin
            count_x = np.bincount(bins_indices[:, i], minlength=n_bins)

            mean_values = safe_divide(sum_x, count_x, fill_val=np.nan)
            # fill empty bins with bin-interval center value
            mask_nan = np.isnan(mean_values)
            if np.any(mask_nan):
                if len(edges) > 1:
                    bin_centers = (edges[:-1] + edges[1:]) / 2
                    mean_values[mask_nan] = bin_centers[mask_nan]
                else:
                    mean_values[mask_nan] = edges[0]

            self.bins_values_.append(mean_values)

        self.n_features_in_ = n_features

    def transform(self, x: Float2D) -> Int2D:
        n_features = x.shape[1]
        if n_features != self.n_features_in_:
            raise RuntimeError(
                f"Expected {self.n_features_in_}, got 'x' with {n_features}"
            )

        return self._transform(x)

    def _transform(self, x: Float2D) -> Int2D:
        n_samples, n_features = x.shape

        bins_indices = np.zeros((n_samples, n_features), dtype=np.uint8)
        for i in range(n_features):
            edges = self.bins_edges_[i]
            # [0, n_bins-1]
            bins = np.digitize(x[:, i], edges) - 1
            n_bins = self.n_bins_per_feature_[i]

            bins_indices[:, i] = np.clip(bins, 0, n_bins - 1)

        return bins_indices

    def inverse_transform(self, x: Int2D) -> Float2D:
        x = x.astype(np.uint8)
        n_features = x.shape[1]

        if n_features != self.n_features_in_:
            raise RuntimeError(
                f"Expected {self.n_features_in_}, got 'x' with {n_features}"
            )

        return self._inverse_transform(x)

    def _inverse_transform(self, x: Int2D) -> Float2D:
        x_real = np.stack(
            [self.bins_values_[i][x[:, i]] for i in range(self.n_features_in_)], axis=1
        )
        return x_real


def encode_target(
    y: Int1D, expected_classes: Int1D | None = None
) -> tuple[Int1D, int, Int1D]:
    """Encode arbitrary targets into 0-indexed contiguous integers.

    Args:
        y: The target labels to encode of shape (n_samples,)
        expected_classes: Pre-defined classes from the previous training iteration. If provided, `y` will be encoded using these classes.
    """
    if expected_classes is not None:
        if not np.all(np.isin(y, expected_classes)):
            raise ValueError("Expected no new labels in the target")

        y_enc = np.searchsorted(expected_classes, y)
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
