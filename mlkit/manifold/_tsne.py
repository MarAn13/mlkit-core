from typing import ClassVar, Literal

import numpy as np
from numba import njit, prange
from numpy.typing import ArrayLike
from tqdm.auto import tqdm

from mlkit.base import BaseProjection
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

from ._ops import init_pca, init_random


class TSNE(BaseProjection):
    """t-Distributed Stochastic Neighbor Embedding (t-SNE) implementation.

    A non-linear dimensionality reduction technique developed for embedding high-dimensional data for visualization in a low-dimensional space (typically 2D or 3D).
    Calculates probability distributions to capture similarities between data points in the original space and optimizes the lower-dimensional layout to match those probabilities.
    Heavily prioritizes preserving local clusters and close neighbor relationships.

    Args:
        n_components: Dimension of the embedded space.
        perplexity: The perplexity is related to the number of nearest neighbors that is used in other manifold learning algorithms. Larger datasets usually require a larger perplexity. Consider selecting a value between `5` and `50`. Different values can result in significantly different results. The perplexity must be less than the number of samples.
        early_exaggeration: Controls how tight natural clusters in the original space are in the embedded space and how much space will be between them. For larger values, the space between natural clusters will be larger in the embedded space. Again, the choice of this parameter is not very critical. If the cost function increases during initial optimization, the early exaggeration factor or the learning rate might be too high.
        learning_rate: The learning rate for t-SNE is usually in the range `[10.0, 1000.0]`. If the learning rate is too high, the data may look like a 'ball' with any point approximately equidistant from its nearest neighbours. If the learning rate is too low, most points may look compressed in a dense cloud with few outliers.
        max_iter: The maximum number of iterations for the optimization. Should be at least `200`.
        n_iter_without_progress: The maximum number of iterations without progress before we abort the optimization, used after initial iterations with early exaggeration. Note that progress is only checked every `50` iterations so this value is rounded to the next multiple of `50`.
        min_grad_norm: If the gradient norm is below this threshold, the optimization will be stopped.
        metric: The metric to use when calculating distance between instances in a feature array.
        metric_params: Additional keyword arguments for the metric function.
        init: Initialization of embedding. PCA initialization cannot be used with precomputed distances and is usually more globally stable than random initialization.
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.

    Attributes:
        perplexity_: Effective perplexity.
        embedding_: Stores the embedding vectors. Has shape `(n_samples, n_components)`.
        kl_divergence_: Kullback-Leibler divergence after optimization.
        learning_rate_: Effective learning rate.
        n_iter_: Number of iterations run.

    References:
        - van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. Journal of Machine Learning Research, 9(86), 2579--2605.
          http://jmlr.org/papers/v9/vandermaaten08a.html
    """

    _parameter_constraints: ClassVar[dict] = {
        "n_components": (Interval(int, 1, None, "left"), None),
        "perplexity": (Interval(float, 0.0, None, "neither"),),
        "early_exaggeration": (Interval(float, 0.0, None, "neither"),),
        "learning_rate": (Interval(float, 0.0, None, "neither"), "auto"),
        "max_iter": (Interval(int, 1, None, "left"),),
        "n_iter_without_progress": (Interval(int, 1, None, "left"),),
        "min_grad_norm": (Interval(float, 0.0, None, "left"),),
        "metric": (MetricType,),
        "metric_params": (dict, None),
        "init": ("random", "pca", Float2D),
        "random_state": (RandomStateType,),
        "verbose": (VerboseType,),
    }

    perplexity_: float
    embedding_: Float2D
    kl_divergence_: float
    learning_rate_: float
    n_iter_: int

    def __init__(
        self,
        n_components: int = 2,
        perplexity: float = 30.0,
        early_exaggeration: float = 12.0,
        learning_rate: float | Literal["auto"] = "auto",
        max_iter: int = 300,
        n_iter_without_progress: int = 100,
        min_grad_norm: float = 1e-7,
        metric: MetricType = "euclidean",
        metric_params: dict | None = None,
        init: Literal["random", "pca"] | Float2D = "pca",
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        super().__init__(random_state=random_state, verbose=verbose)

        self.n_components = n_components
        self.perplexity = perplexity
        self.early_exaggeration = early_exaggeration
        self.learning_rate = learning_rate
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
            n_samples, n_features = x.shape

            if self.n_components >= n_samples:
                raise ValueError(
                    f"n_components={self.n_components} must be less than n_samples={n_samples}"
                )

            if self.perplexity > n_samples:
                scope_logger.warning(
                    "Perplexity is set higher than 'n_samples'. Setting the perplexity equal to 'n_samples'..."
                )
            self.perplexity_ = float(min(n_samples, self.perplexity))

            match self.learning_rate:
                case "auto":
                    self.learning_rate_ = max(
                        n_samples / self.early_exaggeration / 4.0, 50.0
                    )
                case float():
                    self.learning_rate_ = self.learning_rate

            if self.metric_params is None:
                metric_params = {}
            else:
                metric_params = self.metric_params

            distance = pairwise_distances(
                x, y=None, metric=self.metric, **metric_params
            )
            distance = distance.astype(np.float32)

            p_ij = _optimize_sigma(distance, self.perplexity_)

            init_method = self.init
            if self.init == "pca" and self.n_components > min(n_samples, n_features):
                scope_logger.warning(
                    "PCA initialization can't be applied when n_components > min(n_samples, n_features). Falling back to init='random'..."
                )
                init_method = "random"

            match init_method:
                case "random":
                    y = init_random(
                        n_samples=n_samples,
                        n_components=self.n_components,
                        rng=self._rng,
                    )
                case "pca":
                    y = init_pca(x=x, n_components=self.n_components, rng=self._rng)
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

            p_ij *= self.early_exaggeration
            _exaggeration_removed = False
            cost = np.inf
            _iter_no_progress = 0

            pbar = tqdm(
                desc="Running distribution optimization...",
                total=self.max_iter,
                mininterval=0.5,
                disable=self.verbose == VerboseLevel.SILENT,
            )

            velocity = np.zeros_like(y)
            iter_idx = 0
            # low-dimensional distribution optimization
            for iter_idx in range(self.max_iter):
                if not _exaggeration_removed and iter_idx > self.max_iter * 0.2:
                    p_ij /= self.early_exaggeration
                    _exaggeration_removed = True

                grad, q_ij = _compute_gradient_step(y, p_ij)

                momentum = 0.5 if iter_idx < self.max_iter * 0.7 else 0.8
                velocity = momentum * velocity - self.learning_rate_ * grad
                y += velocity

                pbar.update(1)

                # stopping criteria check
                if iter_idx % 50 == 0:
                    prev_cost = cost
                    cost = self._cost_fn(p_ij, q_ij) / n_samples

                    scope_logger.debug(
                        f"Iteration: {iter_idx} | Cost: {cost:.4f} | Cost-diff: {(prev_cost - cost):.4f}"
                    )

                    if _exaggeration_removed and prev_cost - cost < 1e-6:
                        _iter_no_progress += 50
                    else:
                        _iter_no_progress = 0

                    if _iter_no_progress == self.n_iter_without_progress:
                        scope_logger.warning(
                            "Stopping criterion reached. Optimization stopped progressing (low or negative cost difference). Stopping the optimization..."
                        )
                        break

                    if np.linalg.norm(grad) < self.min_grad_norm:
                        scope_logger.warning(
                            "Stopping criterion is reached. Gradient norm is below the threshold. Stopping the optimization..."
                        )
                        break

            pbar.close()

            self.embedding_ = y
            self.kl_divergence_ = self._cost_fn(p_ij, q_ij) / n_samples
            self.n_iter_ = iter_idx

            scope_logger.info(
                f"Iterations: {self.n_iter_} | Final cost: {self.kl_divergence_:.4f}"
            )

    def _cost_fn(self, p: Float2D, q: Float2D) -> float:
        """The Kullback-Leibler (KL) divergence.

        The KL-divergence measures how much the low-dimensional embedding distribution `Q` deviates from the high-dimensional joint probability distribution `P`.
        Minimizing this objective function ensures that the local structure of the data is preserved during t-SNE optimization.

        Args:
            p: High-dimensional joint probability matrix of shape `(n_samples, n_samples)`.
            q: Low-dimensional joint probability matrix of shape `(n_samples, n_samples)`.

        Returns:
            The KL-divergence cost.
        """
        q_safe = np.clip(q, EPS.REG, None)

        nonzero = p > EPS.REG
        log_ratio = np.zeros_like(p)
        log_ratio[nonzero] = np.log(p[nonzero] / q_safe[nonzero])

        return float(np.sum(p * log_ratio))

    def fit_transform(self, x: ArrayLike, y: None = None) -> Float2D:
        self.fit(x)
        return self.embedding_


@njit(parallel=True, fastmath=True)
def _optimize_sigma(distances, perplexity):
    """Performs binary search to find optimal sigma (variance of the Gaussian) for t-SNE.

    This function determines the conditional probabilities `P_{j|i}` in the high-dimensional space by matching the Shannon entropy of each conditional distribution to a user-defined target perplexity.

    Args:
        distances: Pairwise distance matrix of shape `(n_samples, n_samples)`.
        perplexity: Target perplexity value.

    Returns:
        Symmetrized joint probability matrix of shape `(n_samples, n_samples)`.
    """
    n_samples = distances.shape[0]
    p_ji = np.empty((n_samples, n_samples), dtype=np.float32)
    g_ij_all = np.empty((n_samples, n_samples), dtype=np.float32)
    target_entropy = np.log2(perplexity)

    # optimize sigma based on perplexity
    for i in prange(n_samples):
        dist_i_sq = distances[i] ** 2

        sigma_min_i = 0.0
        sigma_max_i = 1e7

        g_ij = g_ij_all[i]
        p_ji_sample = p_ji[i]

        for _ in range(50):
            sigma_i = sigma_min_i + (sigma_max_i - sigma_min_i) / 2.0

            # Gaussian scaled pairwise distances
            _denom = 2.0 * sigma_i**2
            _denom = max(_denom, 1e-12)

            # find the max value to regularize exp later
            max_minus_dist = np.float32(-np.inf)
            for j in range(n_samples):
                if i != j:
                    val = -dist_i_sq[j] / _denom
                    max_minus_dist = max(max_minus_dist, val)

            sum_g = 0.0
            for j in range(n_samples):
                if i == j:
                    g_ij[j] = 0.0
                else:
                    # apply exp regularization to guard against random neighbors geometry
                    # when exp rounds to zero on all iterations
                    g_val = np.exp(-dist_i_sq[j] / _denom - max_minus_dist)
                    g_ij[j] = g_val
                    sum_g += g_val

            sum_g = max(sum_g, 1e-12)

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
        for j in range(n_samples):
            if i == j:
                p_ij[i, j] = 0.0
            elif p_ij[i, j] < 1e-12:
                p_ij[i, j] = 1e-12

    return p_ij


@njit(parallel=True, fastmath=True)
def _compute_gradient_step(y, p_ij):
    """Computes the t-SNE gradient step and low-dimensional probabilities.

    Args:
        y: Low-dimensional embedding coordinates of shape `(n_samples, n_components)`.
        p_ij: Symmetrized high-dimensional joint probability matrix of shape `(n_samples, n_samples)`.

    Returns:
        Gradient of shape `(n_samples, n_components)`.
        Low-dimensional joint probabilities of shape `(n_samples, n_samples)`.
    """
    n_samples, n_components = y.shape
    grad = np.empty((n_samples, n_components), dtype=np.float32)
    t_ij = np.empty((n_samples, n_samples), dtype=np.float32)
    total_sum_t = 0.0

    # compute distances (Euclidean) &
    # t-Student distribution
    for i in prange(n_samples):
        row_sum = 0.0

        for j in range(n_samples):
            if i == j:
                t_ij[i, j] = 0.0
                continue

            dist_sq = 0.0
            for d in range(n_components):
                diff = y[i, d] - y[j, d]
                dist_sq += diff**2

            t_val = 1.0 / (1.0 + dist_sq)
            t_ij[i, j] = t_val
            row_sum += t_val

        total_sum_t += row_sum

    total_sum_t = max(total_sum_t, 1e-12)

    local_grad_all = np.empty((n_samples, n_components), dtype=np.float32)
    q_ij = np.empty((n_samples, n_samples), dtype=np.float32)
    for i in prange(n_samples):
        local_grad = local_grad_all[i]

        # zero the reusable variable
        for d in range(n_components):
            local_grad[d] = 0.0

        # accumulate grad
        for j in range(n_samples):
            if i == j:
                q_ij[i, j] = 0.0
                continue

            q_ij_val = t_ij[i, j] / total_sum_t
            q_ij_val = max(q_ij_val, 1e-12)

            q_ij[i, j] = q_ij_val

            # compute stiffness
            s_ij = (p_ij[i, j] - q_ij_val) * t_ij[i, j]

            for d in range(n_components):
                local_grad[d] += s_ij * (y[i, d] - y[j, d])

        for d in range(n_components):
            grad[i, d] = 4.0 * local_grad[d]

    return grad, q_ij
