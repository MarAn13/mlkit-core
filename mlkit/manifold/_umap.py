from typing import Literal, Self

import numpy as np
import scipy
from scipy.optimize import curve_fit
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from tqdm.auto import tqdm

from mlkit.base import BaseProjection
from mlkit.decomposition import PCA
from mlkit.metrics import pairwise_distances
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._typing import (
    Features,
    Float2D,
    MetricType,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    ProjectedFeatures,
    RandomStateType,
    Samples2D,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval, _validate_params

from ._ops import (
    _umap_compute_gradient_step,
    _umap_optimize_sigma,
)


class UMAP(BaseProjection):
    """
    Uniform Manifold Approximation and Projection (UMAP) implementation.

    Args:
        n_components: dimension of the embedded space.
        n_neighbors: the size of local neighborhood used. Larger values focus on global structure, while smaller values preserve local detail.
        min_dist: the effective minimum distance between embedded points. Controls how tightly UMAP packs points together.
        init_lr: the initial learning rate.
        max_iter: maximum number of iterations for the optimization. Should be at least 150.
        n_iter_without_progress: maximum number of iterations without progress before we abort the optimization. Note that progress is only checked every 50 iterations so this value is rounded to the next multiple of 50.
        min_grad_norm: if the gradient norm is below this threshold, the optimization will be stopped.
        metric: the metric to use when calculating distance between instances in a feature array.
        metric_params: additional keyword arguments for the metric function.
        init: Initialization of embedding. PCA initialization cannot be used with precomputed distances and is usually more globally stable than random initialization.
        random_state: controls the randomness of the estimator
        verbose: verbosity level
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
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        n_components: PositiveInt = 2,
        n_neighbors: PositiveInt = 15,
        min_dist: NonNegativeFloat = 0.1,
        init_lr: PositiveFloat = 1.0,
        max_iter: PositiveInt = 300,
        n_iter_without_progress: PositiveInt = 100,
        min_grad_norm: NonNegativeFloat = 1e-5,
        metric: MetricType = "euclidean",
        metric_params: dict | None = None,
        init: Literal["random", "pca", "spectral"] | Float2D = "spectral",
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ) -> None:
        super().__init__(verbose, random_state)
        # internally created
        self.embedding_ = None
        self.cross_entropy_ = None
        self.n_features_in_ = None
        self.learning_rate_ = None
        self.n_iter_ = None
        # ui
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

    @_validate_params
    def fit(self, x: Features, y: None = None) -> Self:
        x, y, _ = self._validate_data(x, y, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            self._fit(x)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(self, x: Features, y: None = None) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_samples, n_features = x.shape

            if self.metric_params is None:
                metric_params = {}
            else:
                metric_params = self.metric_params

            distance = pairwise_distances(
                x, y=None, metric=self.metric, **metric_params
            )
            distance = distance.astype(np.float32)

            p_ij = _umap_optimize_sigma(distance, self.n_neighbors)

            scope_logger.debug("Initializing low-dimensional feature-space.")
            eps = 1e-4  # t-Student grad stability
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
                    y = pca.fit_transform(x) * eps
                case "spectral":
                    y = self._init_spectral(p_ij, self.n_components)
                    if y is None:
                        pca = PCA(
                            self.n_components,
                            whiten=True,
                            verbose=VerboseLevel.SILENT,
                        )
                        y = pca.fit_transform(x) * eps
                case np.ndarray():
                    y = self.init.copy()

            y = y.astype(np.float32)

            scope_logger.debug("Fitting parameters to the curve.")
            a, b = self._fit_parameters()

            # exponential decay
            steps = np.arange(self.max_iter, dtype=np.float32)
            lr = self.init_lr * (0.985**steps)

            pbar = tqdm(
                desc="Running distribution optimization...",
                total=self.max_iter,
                mininterval=0.5,
                disable=self.verbose == VerboseLevel.SILENT,
            )

            iter_idx = 0
            cost = np.inf
            _iter_no_progress = 0
            # low-dimensional distribution optimization
            for iter_idx in range(self.max_iter):
                total_grad = _umap_compute_gradient_step(
                    y, p_ij, a, b, n_negative_samples=5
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
            self.cross_entropy_ = cost
            self.n_features_in_ = n_features
            self.n_iter_ = iter_idx

    def fit_transform(self, x: Features, y: None = None) -> ProjectedFeatures:
        self.fit(x)
        return self.embedding_

    def _cost_fn(self, p: Samples2D, q: Samples2D) -> float:
        q_safe = np.clip(q, 1e-12, 1.0 - 1e-12)

        nonzero1 = p > 1e-12
        log_ratio1 = np.zeros_like(p)
        log_ratio1[nonzero1] = np.log(p[nonzero1] / q_safe[nonzero1])

        nonzero2 = (1 - p) > 1e-12
        log_ratio2 = np.zeros_like(p)
        log_ratio2[nonzero2] = np.log((1.0 - p[nonzero2]) / (1.0 - q_safe[nonzero2]))

        return float(np.sum(p * log_ratio1 + (1.0 - p) * log_ratio2))

    def _fit_parameters(self) -> tuple[float, float]:
        """
        Fits the UMAP non-linear curve to the desired step function to find 'a' and 'b'.
        """

        def target_curve(x, a, b):
            return 1.0 / (1.0 + a * x ** (2 * b))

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

    def _init_spectral(
        self, p_ij: Samples2D, n_components: NonNegativeInt
    ) -> ProjectedFeatures | None:
        """
        Spectral initialization for better local structure preservance.
        Optimized via sparse solver for large datasets.
        Using https://metricgate.com/docs/laplacian-eigenmaps
        """
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_samples = p_ij.shape[0]

            w_ij = p_ij.copy()
            w_ij[w_ij < 1e-6] = 0.0
            W_sparse = coo_matrix(w_ij).tocsr()

            I_sparse = scipy.sparse.eye(n_samples, format="csr")
            d = np.sum(w_ij, axis=1)
            d_safe = np.maximum(d, 1e-12)
            d_inv_sqrt = 1.0 / np.sqrt(d_safe)
            D_inv_sparse = scipy.sparse.diags(d_inv_sqrt)
            L_sparse = I_sparse - (D_inv_sparse @ W_sparse @ D_inv_sparse)

            k_eigen = n_components + 1
            eig_val, eig_vec = eigsh(L_sparse, k=k_eigen, which="SM")

            idx = np.argsort(eig_val)
            eig_val = eig_val[idx]
            eig_vec = eig_vec[:, idx]

            nonzero = eig_val > 1e-6

            if nonzero.sum() < n_components:
                scope_logger.warning(
                    "Spectral initialization failed. Falling back to PCA."
                )
                return None

            y = eig_vec[:, nonzero][:, :n_components]

            # expansion to prevent small gradients
            expansion = 10.0
            max_val = np.max(np.abs(y))
            if max_val > 1e-12:
                y = (y / max_val) * expansion

            return y
