import heapq
from collections.abc import Hashable, Mapping
from typing import Literal, Never

import numpy as np
from numpy.typing import ArrayLike

from ._typing import ClassLabel, ClassLabels1D, Float1D, FloatND, Int1D


class NumericalConstants:
    """Numerical stability constants and optimization tolerances."""

    # zero-division and clipping guards
    EPS_32 = 1e-7
    EPS_64 = 1e-15

    # prevent singularity
    JITTER_32 = 1e-6
    JITTER_64 = 1e-12
    JITTER_STRONG = 1e-6

    # exponentiation bounds to prevent underflow/overflow
    EXP_MIN_32: float = -87.0
    EXP_MAX_32: float = 88.0
    EXP_MIN_64: float = -700.0
    EXP_MAX_64: float = 700.0

    # absolute tolerance for floating-point equality checks
    ATOL_32 = 1e-6
    ATOL_64 = 1e-12

    # optimization tolerence
    OPT_TOL = 1e-4

    def __new__(cls) -> Never:
        raise TypeError(
            f"{cls.__name__} is a static namespace and can't be instantiated"
        )


def logit(x: FloatND) -> FloatND:
    """Computes logits (log-odds) for probabilities.

    Args:
        x: Continuous values in range `[0.0, 1.0]`.

    Returns:
        Continuous values in range `(-inf, inf)`.
    """
    x_clip = np.clip(x, NumericalConstants.EPS_64, 1.0 - NumericalConstants.EPS_64)
    return np.log(x_clip / (1.0 - x_clip))


def expit(x: FloatND) -> FloatND:
    """Numerically stable sigmoid function (probabilities from logits).

    Args:
        x: Continuous values in range `(-inf, inf)`.

    Returns:
        Continuous values in range `[0.0, 1.0]`.
    """
    # guard against positive overflow (-x_clip)
    x_clip = np.clip(x, NumericalConstants.EXP_MIN_64, None)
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
        axis: Dimension along which the function operates.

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
        axis: Dimension along which the function operates.

    Returns:
        Continuous values in range `(-inf, 0.0]`.
    """
    x_max = np.max(x, axis=axis, keepdims=True)
    # log-sum-exp trick
    log_sum_exp = x_max + np.log(np.sum(np.exp(x - x_max), axis=axis, keepdims=True))
    return x - log_sum_exp


def weighted_median(x: Float1D, sample_weight: Float1D) -> float:
    """Compute the weighted median of a 1D array.

    Args:
        x: Continuous values in shape `(n_samples,)`.
        sample_weight: Sample weights of shape `(n_samples,)`.

    Returns:
        Weighted median value.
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


def dijkstra[Node: Hashable](
    root: Node, adj_list: dict[Node, list[tuple[float, Node]]]
) -> dict[Node, float]:
    """Compute shortest-path distances from a source node using Dijkstra's algorithm.

    Args:
        root: Starting node in the graph.
        adj_list: Adjacency mapping where each key is a node and its value is a sequence of `(edge_weight, neighbor)` pairs with non-negative weights.

    Returns:
        Mapping from each reachable node to its minimum distance from `root`.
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
        - Unique sorted class labels of shape `(n_classes,)`.
        - The number of classes.
        - Encoded class labels of shape `(n_samples,)`.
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
    class_weight_meta: Mapping[ClassLabel, float] | Literal["balanced"] | None,
    y: ClassLabels1D,
    classes: ClassLabels1D,
) -> Float1D:
    """Compute mapped sample weights from class weight specifications.

    Args:
        class_weight_meta: Weights associated with classes.
            - `None`: All classes have weight `1.0`.
            - `Mapping`: `{class_label: weight}` with unlisted classes defaulting to `1.0`.
            - `"balanced"`: Uses the values of `y` to automatically adjust weights inversely proportional to class frequencies in the input data as `n_samples / (n_classes * np.bincount(y))`.
        y: Original (unencoded) target labels of shape `(n_samples,)`.
        classes: Unique sorted unencoded class labels of shape `(n_classes,)`.

    Returns:
        Per-sample weights of shape `(n_samples,)`.
    """
    n_samples = len(y)
    n_classes = len(classes)

    if class_weight_meta is None:
        return np.ones(n_samples, dtype=np.float64)

    y_enc = np.searchsorted(classes, y)

    match class_weight_meta:
        case "balanced":
            counts = np.bincount(y_enc, minlength=n_classes)
            class_weights = safe_divide(n_samples, n_classes * counts, fill_val=0.0)
        case Mapping():
            class_weights = np.array(
                [class_weight_meta.get(c, 1.0) for c in classes.tolist()],
                dtype=np.float64,
            )

    return class_weights[y_enc]
