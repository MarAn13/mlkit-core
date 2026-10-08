from typing import Literal

import numpy as np
import scipy
from numba import njit, prange
from numpy.typing import ArrayLike
from scipy.optimize import curve_fit
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from tqdm.auto import tqdm

from mlkit.base import BaseProjection
from mlkit.decomposition import PCA
from mlkit.metrics import pairwise_distances
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._ops import EPS
from mlkit.utils._typing import (
    Float2D,
    MetricType,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval


class UMAP(BaseProjection):
    """Uniform Manifold Approximation and Projection (UMAP) implementation.

    A non-linear dimensionality reduction technique developed for embedding high-dimensional data for visualization in a low-dimensional space (typically 2D or 3D).
    Works by modeling the data's hidden geometric structure as a high-dimensional fuzzy graph and then optimizing a low-dimensional layout to mirror that structure.
    Balances the preservation of both local relationships and broader global patterns within the data.

    Args:
        n_components: Dimension of the embedded space.
        n_neighbors: The size of local neighborhood used. Larger values focus on global structure, while smaller values preserve local detail.
        min_dist: The effective minimum distance between embedded points. Controls how tightly UMAP packs points together.
        init_lr: The initial learning rate.
        max_iter: The maximum number of iterations for the optimization. Should be at least `200`.
        n_iter_without_progress: The maximum number of iterations without progress before we abort the optimization. Note that progress is only checked every `50` iterations so this value is rounded to the next multiple of `50`.
        min_grad_norm: If the gradient norm is below this threshold, the optimization will be stopped.
        metric: The metric to use when calculating distance between instances in a feature array.
        metric_params: Additional keyword arguments for the metric function.
        init: Initialization of embedding. PCA initialization cannot be used with precomputed distances and is usually more globally stable than random initialization.
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.

    Attributes:
        embedding_: Stores the embedding vectors. Has shape `(n_samples, n_components)`.
        cross_entropy_: Fuzzy Cross-Entropy after optimization.
        learning_rate_: Effective learning rate.
        n_iter_: Number of iterations run.

    References:
        - McInnes, L., Healy, J., & Melville, J. (2020). UMAP: Uniform manifold approximation and projection for dimension reduction.
          https://arxiv.org/abs/1802.03426
    """

    _parameter_constraints = {
        "n_components": [Interval(int, 1, None, "left"), None],
        "n_neighbors": [Interval(int, 1, None, "left")],
        "min_dist": [Interval(float, 0.0, None, "left")],
        "init_lr": [Interval(float, 0.0, None, "neither")],
        "max_iter": [Interval(int, 1, None, "left")],
        "n_iter_without_progress": [Interval(int, 1, None, "left")],
        "min_grad_norm": [Interval(float, 0.0, None, "left")],
        "metric": [MetricType],
        "metric_params": [dict, None],
        "init": ["random", "pca", "spectral", Float2D],
        "random_state": [RandomStateType],
        "verbose": [VerboseType],
    }

    embedding_: Float2D
    cross_entropy_: float
    learning_rate_: float
    n_iter_: int

    def __init__(
        self,
        n_components: int = 2,
        n_neighbors: int = 15,
        min_dist: float = 0.1,
        init_lr: float = 1.0,
        max_iter: int = 300,
        n_iter_without_progress: int = 100,
        min_grad_norm: float = 1e-5,
        metric: MetricType = "euclidean",
        metric_params: dict | None = None,
        init: Literal["random", "pca", "spectral"] | Float2D = "spectral",
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        super().__init__(random_state=random_state, verbose=verbose)

        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.init_lr = init_lr
        self.max_iter = max_iter
        self.n_iter_without_progress = n_iter_without_progress
        self.min_grad_norm = min_grad_norm
        self.metric = metric
        self.metric_params = metric_params
        self.init = init
        self.random_state = random_state
        self.verbose = verbose

    def _fit(self, x: Float2D) -> None:
        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
            n_samples = x.shape[0]

            if self.n_components >= n_samples:
                raise ValueError(
                    f"n_components={self.n_components} must be less than n_samples={n_samples}"
                )

            if self.metric_params is None:
                metric_params = {}
            else:
                metric_params = self.metric_params

            distance = pairwise_distances(
                x, y=None, metric=self.metric, **metric_params
            )
            distance = distance.astype(np.float32)

            p_ij = _optimize_sigma(distance, self.n_neighbors)

            scope_logger.debug("Initializing low-dimensional feature-space")
            eps = 1e-4
            match self.init:
                case "random":
                    y = (
                        self._rng.standard_t(df=10, size=(n_samples, self.n_components))
                        * eps
                    )
                case "pca":
                    pca = PCA(
                        self.n_components,
                        whiten=True,
                        verbose=VerboseLevel.SILENT,
                    )
                    y = pca.fit_transform(x)
                    # add jitter to guard against identical points
                    y += self._rng.normal(loc=0.0, scale=eps, size=y.shape)
                case "spectral":
                    y = self._init_spectral(p_ij, self.n_components)

                    if y is None:
                        pca = PCA(
                            self.n_components,
                            whiten=True,
                            verbose=VerboseLevel.SILENT,
                        )
                        y = pca.fit_transform(x)
                        # add jitter to guard against identical points
                        y += self._rng.normal(loc=0.0, scale=eps, size=y.shape)
                case _ if isinstance(self.init, np.ndarray):
                    if self.init.shape != (
                        n_samples,
                        self.n_components,
                    ):
                        raise ValueError(
                            f"Expected 'init' of shape (n_samples, n_components), got {self.init.shape}"
                        )

                    y = self.init.copy()

            y = y.astype(np.float32)

            scope_logger.debug("Fitting parameters to the curve")
            a, b = self._fit_parameters()

            # exponential decay
            steps = np.arange(self.max_iter, dtype=np.float32)
            lr = self.init_lr * (0.985**steps)

            pbar = tqdm(
                desc="Running low-dimensional distribution optimization...",
                total=self.max_iter,
                mininterval=0.5,
                disable=self._verbose == VerboseLevel.SILENT,
            )

            iter_idx = 0
            cost = np.inf
            _iter_no_progress = 0
            # low-dimensional distribution optimization
            for iter_idx in range(self.max_iter):
                total_grad = _compute_gradient_step(
                    y, p_ij, a, b, n_negative_samples=5, _rng=self._rng
                )
                y -= lr[iter_idx] * total_grad

                pbar.update(1)

                # stopping criteria check
                if iter_idx % 50 == 0:
                    distance_y = pairwise_distances(
                        y, y=None, metric="euclidean", **metric_params
                    )
                    distance_y = distance.astype(np.float32)
                    q_ij = 1.0 / (1.0 + a * (distance_y + 0.001) ** (2.0 * b))

                    prev_cost = cost
                    cost = self._cost_fn(p_ij, q_ij) / n_samples

                    scope_logger.debug(
                        f"Iteration: {iter_idx} | Cost: {cost:.4f} | Cost-diff: {(prev_cost - cost):.4f}"
                    )

                    if prev_cost - cost < 1e-6:
                        _iter_no_progress += 50
                    else:
                        _iter_no_progress = 0

                    if _iter_no_progress == self.n_iter_without_progress:
                        scope_logger.warning(
                            "Stopping criterion reached. Optimization stopped progressing (low or negative cost difference). Stopping the optimization..."
                        )
                        break

                    if np.linalg.norm(total_grad) < self.min_grad_norm:
                        scope_logger.warning(
                            "Stopping criterion is reached. Gradient norm is below the threshold. Stopping the optimization..."
                        )
                        break

            pbar.close()

            self.embedding_ = y
            self.cross_entropy_ = self._cost_fn(p_ij, q_ij) / n_samples
            self.n_iter_ = iter_idx

    def fit_transform(self, x: ArrayLike, y: None = None) -> Float2D:
        self.fit(x)
        return self.embedding_

    def _cost_fn(self, p: Float2D, q: Float2D) -> float:
        """Computes the Fuzzy Cross-Entropy.

        UMAP's fuzzy cross-entropy penalizes both false negatives (via the attractive term) and false positives (via the repulsive term).

        Args:
            p: Symmetrized high-dimensional joint probabilities of shape `(n_samples, n_samples)`.
            q: Low-dimensional joint probabilities of shape `(n_samples, n_samples)`.

        Returns:
            Fuzzy Cross-Entropy cost.
        """
        q_safe = np.clip(q, EPS.REG, 1.0 - EPS.REG)

        nonzero1 = p > EPS.REG
        log_ratio1 = np.zeros_like(p)
        log_ratio1[nonzero1] = np.log(p[nonzero1] / q_safe[nonzero1])

        nonzero2 = (1.0 - p) > EPS.REG
        log_ratio2 = np.zeros_like(p)
        log_ratio2[nonzero2] = np.log((1.0 - p[nonzero2]) / (1.0 - q_safe[nonzero2]))

        return float(np.sum(p * log_ratio1 + (1.0 - p) * log_ratio2))

    def _fit_parameters(self) -> tuple[float, float]:
        """Fits the UMAP non-linear curve to the desired step function to find `a` and `b`."""

        def target_curve(x, a, b):
            return 1.0 / (1.0 + a * x ** (2.0 * b))

        x_data = np.linspace(0, 3, 300)
        y_data = np.zeros_like(x_data)

        # model the step function
        y_data[x_data <= self.min_dist] = 1.0
        y_data[x_data > self.min_dist] = np.exp(
            -(x_data[x_data > self.min_dist] - self.min_dist)
        )

        # get 'a' and 'b'
        popt, _ = curve_fit(target_curve, x_data, y_data, p0=[1.0, 1.0])
        a, b = float(popt[0]), float(popt[1])

        return a, b

    def _init_spectral(self, p_ij: Float2D, n_components: int) -> Float2D | None:
        """Spectral initialization for better local structure preservation.

        Optimized via sparse solver for large datasets.

        References:
            - MetricGate. (n.d.). Laplacian Eigenmaps.
              https://metricgate.com/docs/laplacian-eigenmaps/
        """
        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
            n_samples = p_ij.shape[0]

            w_ij = p_ij.copy()
            w_ij[w_ij < EPS.LINALG_REG] = 0.0
            W_sparse = coo_matrix(w_ij).tocsr()

            I_sparse = scipy.sparse.eye(n_samples, format="csr")
            d = np.sum(w_ij, axis=1)
            d_safe = np.maximum(d, EPS.REG)
            d_inv_sqrt = 1.0 / np.sqrt(d_safe)
            D_inv_sparse = scipy.sparse.diags(d_inv_sqrt)
            L_sparse = I_sparse - (D_inv_sparse @ W_sparse @ D_inv_sparse)

            k_eigen = n_components + 1
            eig_val, eig_vec = eigsh(L_sparse, k=k_eigen, which="SM")

            idx = np.argsort(eig_val)
            eig_val = eig_val[idx]
            eig_vec = eig_vec[:, idx]

            nonzero = eig_val > EPS.LINALG_REG

            if nonzero.sum() < n_components:
                scope_logger.warning(
                    "Spectral initialization failed. Falling back to PCA..."
                )
                return None

            y = eig_vec[:, nonzero][:, :n_components]

            # expansion to prevent small gradients
            expansion = 10.0
            max_val = np.max(np.abs(y))
            if max_val > EPS.REG:
                y = (y / max_val) * expansion

            return y


@njit(parallel=True, fastmath=True)
def _optimize_sigma(distances, n_neighbors):
    """Computes optimal sigma and rho parameters for high-dimensional UMAP.

    Find the local smoothing parameter (sigma) and a distance-to-first-neighbor offset (rho) to ensure local connectivity of the data manifold.

    Args:
        distances: Pairwise distance matrix of shape `(n_samples, n_samples)`.
        n_neighbors: The number of nearest neighbors to consider for building the local fuzzy graph.

    Returns:
        Symmetrized high-dimensional joint probabilities of shape `(n_samples, n_samples)`.
    """
    n_samples = distances.shape[0]
    p_ji = np.zeros((n_samples, n_samples), dtype=np.float32)
    target_neighbors = np.log2(n_neighbors)

    for i in prange(n_samples):
        dist_i = distances[i]
        neighbor_indices = np.argsort(dist_i)[:n_neighbors]

        rho_i = np.float32(np.inf)
        for idx in range(n_neighbors):
            j_idx = neighbor_indices[idx]
            val = dist_i[j_idx]

            # filter out identical points and invalid distances
            if val > 1e-8:
                rho_i = min(rho_i, val)

        if rho_i == np.float32(np.inf):
            rho_i = 0.0

        sigma_min_i = 0.0
        sigma_max_i = 1000.0
        p_ji_sample = p_ji[i]

        for _ in range(50):
            sigma_i = sigma_min_i + (sigma_max_i - sigma_min_i) / 2.0
            sigma_i = max(sigma_i, 1e-12)

            sum_p = 0.0
            for idx in range(n_neighbors):
                j = neighbor_indices[idx]

                if i == j:
                    p_ji_sample[j] = 0.0
                else:
                    similarity = dist_i[j] - rho_i
                    similarity = max(similarity, 0.0)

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
        for j in range(n_samples):
            if i == j:
                p_ij[i, j] = 0.0
            else:
                p_ij[i, j] = max(p_ij[i, j], 1e-12)

    return p_ij


@njit(parallel=True, fastmath=True)
def _compute_gradient_step(y, p_ij, a, b, n_negative_samples, _rng):
    """Computes UMAP low-dimensional gradient step via Fuzzy Cross-Entropy.

    Args:
        y: Low-dimensional embedding coordinates of shape `(n_samples, n_components)`.
        p_ij: Symmetrized high-dimensional joint probabilities of shape `(n_samples, n_samples)`.
        a: UMAP curve-fitting parameter `a`.
        b: UMAP curve-fitting parameter `b`.
        n_negative_samples: Number of negative samples per attractive edge.
        _rng: NumPy random generator object for reproducible sampling.

    Returns:
        Gradient of shape `(n_samples, n_components)`.
    """
    n_samples, n_components = y.shape
    eps = 0.001

    neg_indices = _rng.integers(
        0, n_samples, size=(n_samples, n_negative_samples), dtype=np.int32
    )
    total_grad = np.zeros((n_samples, n_components), dtype=np.float32)

    for i in prange(n_samples):
        local_grad = total_grad[i]
        neg_samples_i = neg_indices[i]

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

            dist_safe = dist_val + EPS.REG
            q_val = 1.0 / (1.0 + a * (dist_safe ** (2.0 * b)))

            # attractive force
            psi_attr_coef = (
                p_val * (2.0 * b * a * (dist_safe ** (2.0 * b - 2.0))) * q_val
            )

            for d in range(n_components):
                local_grad[d] += psi_attr_coef * (y[i, d] - y[j, d])

        # negative sampling
        for idx in range(n_negative_samples):
            neg_j = neg_samples_i[idx]

            if neg_j == i or p_ij[i, neg_j] > 1e-12:
                continue

            dist_neg_sq = 0.0
            for d in range(n_components):
                diff = y[i, d] - y[neg_j, d]
                dist_neg_sq += diff**2
            dist_neg_val = np.sqrt(dist_neg_sq)

            dist_safe = dist_neg_val + EPS.REG
            q_neg_val = 1.0 / (1.0 + a * (dist_safe ** (2.0 * b)))

            # repulsive force
            psi_rep_coef = (2.0 * b) / (eps + dist_neg_sq) * q_neg_val

            for d in range(n_components):
                local_grad[d] -= psi_rep_coef * (y[i, d] - y[neg_j, d])

        for d in range(n_components):
            total_grad[i, d] = local_grad[d]

    return total_grad
