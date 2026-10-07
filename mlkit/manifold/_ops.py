import numpy as np
from numba import njit, prange





@njit(parallel=True, fastmath=True)
def _umap_optimize_sigma(distances, n_neighbors):
    """UMAP.

    High-dimensional optimization loop with adherence to Numba.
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
    """UMAP.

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
