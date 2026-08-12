import heapq
from collections.abc import Hashable
from dataclasses import dataclass
from typing import Self

import numpy as np
import numpy.typing as npt

from ._typing import Features, Int2D, Literal, NonNegativeFloat, PositiveInt
from ._validation import _check_array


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


class Binarizer:
    def __init__(
        self, max_bins: PositiveInt, method: Literal["linear", "quantile"]
    ) -> None:
        # internal
        self.bins_edges_ = None
        self.bins_values_ = None
        self.n_bins_per_feature_ = None

        # ui
        self.max_bins = max_bins
        self.method = method

    def fit_transform(self, x: Features) -> Int2D:
        self.fit(x)
        return self.transform(x)

    def fit(self, x: Features) -> Self:
        self._fit(x)
        return self

    def _fit(self, x: Features) -> None:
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
            unique_vals_count = len(edges)

            if unique_vals_count <= self.max_bins:
                # avoid loosing information by unnecessarily squeezing bins
                n_bins = unique_vals_count
            else:
                n_bins = unique_vals_count - 1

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

    def transform(self, x: Features) -> Int2D:
        n_features = x.shape[1]
        if n_features != self.n_features_in_:
            raise RuntimeError(
                f"The passed x with {n_features} features is not compatible with trained data of {self.n_features_in_} features."
            )

        return self._transform(x)

    def _transform(self, x: Features) -> Int2D:
        n_samples, n_features = x.shape

        bins_indices = np.zeros((n_samples, n_features), dtype=np.uint8)
        for i in range(n_features):
            edges = self.bins_edges_[i]
            # [0, n_bins-1]
            bins = np.digitize(x[:, i], edges) - 1
            n_bins = self.n_bins_per_feature_[i]

            bins_indices[:, i] = np.clip(bins, 0, n_bins - 1)

        return bins_indices

    def inverse_transform(self, x: Int2D) -> Features:
        x = x.astype(np.uint8)
        n_features = x.shape[1]

        if n_features != self.n_features_in_:
            raise RuntimeError(
                f"The passed x with {n_features} features is not compatible with trained data of {self.n_features_in_} features."
            )

        return self._inverse_transform(x)

    def _inverse_transform(self, x: Int2D) -> Features:
        x_real = np.stack(
            [self.bins_values_[i][x[:, i]] for i in range(self.n_features_in_)], axis=1
        )
        return x_real
