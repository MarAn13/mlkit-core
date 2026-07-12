import numpy as np
import numpy.typing as npt
import heapq
from collections.abc import Hashable
from typing import Any, Callable, Literal
from typing_utils import NonNegativeFloat, Features, PositiveInt, Samples1D
from functools import wraps
from numbers import Integral, Real

from numba import njit, prange


class Interval:
    """
    Numeric interval for parameter validation.

    Args:
        type_: allowed data type
        left: left interval bound
        right: right interval bound
        closed: defines the interval type
            - "both": [left, right]
            - "left": [left, right)
            - "right": (left, right]
            - "neither": (left, right)
    """

    def __init__(
        self,
        type_: Any,
        left: int | float | None,
        right: int | float | None,
        closed: Literal["left", "right", "both", "neither"] = "both",
    ):
        self.type_ = type_
        self.left = left
        self.right = right
        self.closed = closed

    def __contains__(self, val: Any) -> bool:
        if not isinstance(val, self.type_):
            return False

        # check left bound
        if self.left is not None:
            if self.closed in ("both", "left") and val < self.left:
                return False
            if self.closed in ("neither", "right") and val <= self.left:
                return False

        # check right bound
        if self.right is not None:
            if self.closed in ("both", "right") and val > self.right:
                return False
            if self.closed in ("neither", "left") and val >= self.right:
                return False

        return True


def _validate_params(func):
    """
    Decorator for parameter validation.

    Works by indexing '_parameter_constraints' dictionary.
    """

    @wraps(func)
    def wrapper(self, *args, **kwargs):
        constraints = getattr(self, "_parameter_constraints", {})

        for param_name, valid_options in constraints.items():
            val = getattr(self, param_name)

            # check whether any valid option is satisfied
            is_valid = False
            for option in valid_options:
                if val == option:
                    is_valid = True
                    break
                elif isinstance(option, Interval) and val in option:
                    is_valid = True
                    break
                elif isinstance(option, type) and isinstance(val, option):
                    is_valid = True
                    break

            if not is_valid:
                raise ValueError(
                    f"Parameter '{param_name}' of {self.__class__.__name__} has unsupported value {repr(val)}."
                )

        return func(self, *args, **kwargs)

    return wrapper


def _check_sample_weight(sample_weight: Any, n_samples: PositiveInt) -> Samples1D:
    """
    Validates sample weights against the number of samples.
    """
    try:
        sw_arr = np.asarray(sample_weight, dtype=np.float64)
    except (ValueError, TypeError) as e:
        msg = "Expected numeric array for sample weights."
        raise TypeError(msg) from e

    if not np.isfinite(sw_arr).all():
        msg = "Sample weights contain nan or inf."
        raise ValueError(msg)

    if sw_arr.ndim != 1:
        msg = f"Expected 1D sample weight array; got {sw_arr.ndim} instead."
        raise ValueError(msg)

    if len(sw_arr) != n_samples:
        msg = f"Sample weight length mismatch: data has {n_samples} samples, weights have {len(sw_arr)}."
        raise ValueError(msg)

    if np.any(sw_arr < 0):
        msg = "Sample weights cannot contain negative values."
        raise ValueError(msg)

    if np.sum(sw_arr) == 0:
        msg = "The sum of sample weights cannot be zero."
        raise ValueError(msg)

    return sw_arr


def _check_array(x: Any, ensure_2d: bool = True) -> Features:
    try:
        x_arr = np.asarray(x, dtype=np.float64)
    except (ValueError, TypeError) as e:
        msg = "Expected float 2D array of features."
        raise TypeError(msg) from e

    if not np.isfinite(x_arr).all():
        msg = "Feature array contains nan or inf."
        raise ValueError(msg)

    if ensure_2d and x_arr.ndim != 2:
        msg = f"Expected 2D feature array; got {x_arr.ndim} instead."
        raise ValueError(msg)

    return x_arr


def _check_x_y(x: Any, y: Any, ensure_2d: bool = True) -> tuple[np.ndarray, np.ndarray]:
    x_arr = _check_array(x, ensure_2d=ensure_2d)
    try:
        y_arr = np.asarray(y)
    except (ValueError, TypeError) as e:
        msg = "Expected numeric array target variable."
        raise TypeError(msg) from e

    if not np.isfinite(y_arr).all():
        msg = "Target variable array contains nan or inf."
        raise ValueError(msg)

    if len(x_arr) != len(y_arr):
        msg = (
            f"Object number missmatch: x has length {len(x_arr)}, and y - {len(y_arr)}."
        )
        raise ValueError(msg)

    return x_arr, y_arr


def _validate_input(
    ensure_2d: bool = True, requires_y: bool = False, requires_sw: bool = False
) -> Callable:
    """
    Decorator for automatic parameter validation.
    Handles methods accepting x and optional y, sample_weight.
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(self, x: Any, y: Any = None, *args: Any, **kwargs: Any) -> Any:
            if requires_y:
                x, y = _check_x_y(x, y, ensure_2d=ensure_2d)
            else:
                x = _check_array(x, ensure_2d=ensure_2d)

            if requires_sw:
                n_samples = len(x)

                if "sample_weight" in kwargs:
                    if kwargs["sample_weight"] is not None:
                        kwargs["sample_weight"] = _check_sample_weight(
                            kwargs["sample_weight"], n_samples
                        )

                elif len(args) > 0 and args[0] is not None:
                    args_list = list(args)
                    args_list[0] = _check_sample_weight(args_list[0], n_samples)
                    args = tuple(args_list)

            return func(self, x, y, *args, **kwargs)

        return wrapper

    return decorator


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


def zero_divide(
    numer: npt.ArrayLike, denom: npt.ArrayLike, fill_val: int | float = 0.0
):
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
    min_distance = dict()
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


# ====================================================================================
# NUMBA FUNCTIONS
# ====================================================================================


@njit(parallel=True, fastmath=True)
def _tsne_optimize_sigma(distances, perplexity):
    """
    t-SNE.
    Rewritten optimize loop with adherance to Numba.
    Primarily the usage of iterative loops as vectorized numpy doesn't parallelize well with numba.
    """
    n_samples = distances.shape[0]
    p_ji = np.zeros((n_samples, n_samples), dtype=np.float32)
    target_entropy = np.log2(perplexity)

    g_ij_all = np.zeros((n_samples, n_samples), dtype=np.float32)

    # optimize sigma based on perplexity
    for i in prange(n_samples):
        dist_i_sq = distances[i] ** 2

        sigma_min_i = 0.0
        sigma_max_i = 1e7

        g_ij = g_ij_all[i]
        p_ji_sample = p_ji[i]

        for _ in range(50):
            sigma_i = sigma_min_i + (sigma_max_i - sigma_min_i) / 2

            # Gaussian scaled pairwise distances
            _denom = 2 * sigma_i**2
            if _denom < 1e-12:
                _denom = 1e-12

            sum_g = 0.0
            for j in range(n_samples):
                if i == j:
                    g_ij[j] = 0.0
                else:
                    g_val = np.exp(-dist_i_sq[j] / _denom)
                    g_ij[j] = g_val
                    sum_g += g_val

            if sum_g == 0.0:
                sum_g = 1e-12

            # conditional assignment probability
            for j in range(n_samples):
                p_ji_sample[j] = g_ij[j] / sum_g

            # entropy calculation
            entropy = 0.0
            for j in range(n_samples):
                p_val = p_ji_sample[j]
                if p_val > 1e-12:
                    entropy -= p_val * np.log2(p_val)

            if entropy > target_entropy:
                sigma_max_i = sigma_i
            else:
                sigma_min_i = sigma_i

    # symmetrize probabilities
    p_ij = (p_ji + p_ji.T) / (2.0 * n_samples)
    for i in range(n_samples):
        p_ij[i, i] = 0.0
        for j in range(n_samples):
            if p_ij[i, j] < 1e-12:
                p_ij[i, j] = 1e-12

    return p_ij


@njit(parallel=True, fastmath=True)
def _tsne_compute_gradient_step(y, p_ij):
    """
    t-SNE.
    t-Student & grad computation with adherence to Numba.
    Primarily the usage of iterative loops as vectorized numpy doesn't parallelize well with numba.
    """
    n_samples, n_components = y.shape
    grad = np.zeros_like(y)

    t_ij = np.zeros((n_samples, n_samples), dtype=np.float32)
    total_sum_t = 0.0

    # compute distances (Euclidean) &
    # t-Student distribution
    for i in prange(n_samples):
        row_sum = 0.0
        for j in range(n_samples):
            if i == j:
                continue
            dist_sq = 0.0
            for d in range(n_components):
                diff = y[i, d] - y[j, d]
                dist_sq += diff**2

            t_val = 1.0 / (1.0 + dist_sq)
            t_ij[i, j] = t_val
            row_sum += t_val
        total_sum_t += row_sum

    if total_sum_t == 0.0:
        total_sum_t = 1e-12

    q_ij = np.zeros((n_samples, n_samples), dtype=np.float32)

    for i in prange(n_samples):
        local_grad = np.zeros(n_components, dtype=np.float32)

        # compute stiffness &
        # accumulate grad
        for j in range(n_samples):
            if i == j:
                continue

            q_ij_val = t_ij[i, j] / total_sum_t
            if q_ij_val < 1e-12:
                q_ij_val = 1e-12

            q_ij[i, j] = q_ij_val

            # S_ij = (p_ij - q_ij) * t_ij
            s_ij = (p_ij[i, j] - q_ij_val) * t_ij[i, j]

            for d in range(n_components):
                local_grad[d] += s_ij * (y[i, d] - y[j, d])

        for d in range(n_components):
            grad[i, d] = 4.0 * local_grad[d]

    return grad, q_ij


@njit(parallel=True, fastmath=True)
def _umap_optimize_sigma(distances, n_neighbors):
    """
    UMAP.
    Hihg-dimensional optimization loop with adherence to Numba.
    """
    n_samples = distances.shape[0]
    p_ji = np.zeros((n_samples, n_samples), dtype=np.float32)
    target_neighbors = np.log2(n_neighbors)

    for i in prange(n_samples):
        dist_i = distances[i]
        neighbor_indices = np.argsort(dist_i)[:n_neighbors]
        nonzero_dists = distances[i][neighbor_indices]
        nonzero_dists = nonzero_dists[nonzero_dists > 1e-8]
        rho_i = np.min(nonzero_dists) if len(nonzero_dists) > 0 else 0.0

        sigma_min_i = 0.0
        sigma_max_i = 1000.0
        p_ji_sample = p_ji[i]

        for _ in range(50):
            sigma_i = sigma_min_i + (sigma_max_i - sigma_min_i) / 2.0
            if sigma_i < 1e-12:
                sigma_i = 1e-12

            sum_p = 0.0
            for idx in range(n_neighbors):
                j = neighbor_indices[idx]
                if i == j:
                    p_ji_sample[j] = 0.0
                else:
                    similarity = dist_i[j] - rho_i
                    if similarity < 0.0:
                        similarity = 0.0

                    val = np.exp(-similarity / sigma_i)
                    p_ji_sample[j] = val
                    sum_p += val

            # stopping criterion
            if np.abs(sum_p - target_neighbors) < 1e-5:
                break

            if sum_p > target_neighbors:
                sigma_max_i = sigma_i
            else:
                sigma_min_i = sigma_i

    # symmetrize probabilities
    p_ij = p_ji + p_ji.T - p_ji * p_ji.T
    for i in prange(n_samples):
        p_ij[i, i] = 0.0
        for j in range(n_samples):
            if p_ij[i, j] < 1e-12:
                p_ij[i, j] = 1e-12

    return p_ij


@njit(parallel=True, fastmath=True)
def _umap_compute_gradient_step(y, p_ij, a, b, n_negative_samples):
    """
    UMAP.
    Low-dimensional Fuzzy Cross-Entropy gradient computation via Numba.
    """
    n_samples, n_components = y.shape
    eps = 0.001

    total_grad = np.zeros((n_samples, n_components), dtype=np.float32)

    for i in prange(n_samples):
        local_grad = np.zeros(n_components, dtype=np.float32)

        for j in range(n_samples):
            p_val = p_ij[i, j]
            if p_val <= 1e-12:
                continue

            # Euclidean distance computation
            dist_sq = 0.0
            for d in range(n_components):
                diff = y[i, d] - y[j, d]
                dist_sq += diff**2
            dist_val = np.sqrt(dist_sq)

            dist_safe = dist_val + 1e-12
            q_val = 1.0 / (1.0 + a * (dist_safe ** (2.0 * b)))

            # attractive force
            psi_attr_coef = (
                p_val * (2.0 * b * a * (dist_safe ** (2.0 * b - 2.0))) * q_val
            )

            for d in range(n_components):
                local_grad[d] += psi_attr_coef * (y[i, d] - y[j, d])

        # negative sampling
        for _ in range(n_negative_samples):
            neg_j = np.random.randint(0, n_samples)

            if neg_j == i or p_ij[i, neg_j] > 1e-12:
                continue

            dist_neg_sq = 0.0
            for d in range(n_components):
                diff = y[i, d] - y[neg_j, d]
                dist_neg_sq += diff**2
            dist_neg_val = np.sqrt(dist_neg_sq)

            dist_safe = dist_neg_val + 1e-12
            q_neg_val = 1.0 / (1.0 + a * (dist_safe ** (2.0 * b)))

            # repulsive force
            psi_rep_coef = (2.0 * b) / (eps + dist_neg_sq) * q_neg_val

            for d in range(n_components):
                local_grad[d] -= psi_rep_coef * (y[i, d] - y[neg_j, d])

        for d in range(n_components):
            total_grad[i, d] = local_grad[d]

    return total_grad
