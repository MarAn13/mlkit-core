from typing_utils import NonNegativeFloat

import numpy as np
import numpy.typing as npt
import heapq
from collections.abc import Hashable


from numba import njit, prange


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
