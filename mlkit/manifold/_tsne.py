from typing import Literal, Self

import numpy as np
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
    _tsne_compute_gradient_step,
    _tsne_optimize_sigma,
)


class TSNE(BaseProjection):
    """
    t-Distributed Stochastic Neighbor Embedding (t-SNE) implementation.
    Does adhere to sklearn's API (except 'method', 'angle' and 'n_jobs'; also momentum usage is incorporated for faster convergence).

    Args:
        n_components: dimension of the embedded space.
        perplexity: the perplexity is related to the number of nearest neighbors that is used in other manifold learning algorithms. Larger datasets usually require a larger perplexity. Consider selecting a value between 5 and 50. Different values can result in significantly different results. The perplexity must be less than the number of samples.
        early_exaggeration: controls how tight natural clusters in the original space are in the embedded space and how much space will be between them. For larger values, the space between natural clusters will be larger in the embedded space. Again, the choice of this parameter is not very critical. If the cost function increases during initial optimization, the early exaggeration factor or the learning rate might be too high.
        learning_rate: the learning rate for t-SNE is usually in the range [10.0, 1000.0]. If the learning rate is too high, the data may look like a 'ball' with any point approximately equidistant from its nearest neighbours. If the learning rate is too low, most points may look compressed in a dense cloud with few outliers.
        max_iter: maximum number of iterations for the optimization. Should be at least 150.
        n_iter_without_progress: maximum number of iterations without progress before we abort the optimization, used after 250 initial iterations with early exaggeration. Note that progress is only checked every 50 iterations so this value is rounded to the next multiple of 50.
        min_grad_norm: if the gradient norm is below this threshold, the optimization will be stopped.
        metric: the metric to use when calculating distance between instances in a feature array.
        metric_params: additional keyword arguments for the metric function.
        init: Initialization of embedding. PCA initialization cannot be used with precomputed distances and is usually more globally stable than random initialization.
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    _parameter_constraints = {
        "n_components": [Interval(int, 1, None, "left"), None],
        "perplexity": [Interval(float, 0.0, None, "neither")],
        "early_exaggeration": [Interval(float, 0.0, None, "neither")],
        "learning_rate": [Interval(float, 0.0, None, "neither"), "auto"],
        "max_iter": [Interval(int, 1, None, "left")],
        "n_iter_without_progress": [Interval(int, 1, None, "left")],
        "min_grad_norm": [Interval(float, 0.0, None, "left")],
        "metric": [MetricType],
        "metric_params": [dict, None],
        "init": ["random", "pca", Float2D],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        n_components: PositiveInt = 2,
        perplexity: PositiveFloat = 30.0,
        early_exaggeration: PositiveFloat = 12.0,
        learning_rate: PositiveFloat | Literal["auto"] = "auto",
        max_iter: PositiveInt = 300,
        n_iter_without_progress: PositiveInt = 100,
        min_grad_norm: NonNegativeFloat = 1e-7,
        metric: MetricType = "euclidean",
        metric_params: dict | None = None,
        init: Literal["random", "pca"] | Float2D = "pca",
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ) -> None:
        super().__init__(verbose)
        # internally created
        self.perplexity_ = None
        self.embedding_ = None
        self.kl_divergence_ = None
        self.n_features_in_ = None
        self.learning_rate_ = None
        self.n_iter_ = None
        # ui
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

    @_validate_params
    def fit(self, x: Features, y: None = None) -> Self:
        x, y, _ = self._validate_data(x, y, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            n_samples = x.shape[0]

            if self.perplexity > n_samples:
                scope_logger.warning(
                    "Perplexity is set higher than n_samples. Settring the perplexity equal to n_samples..."
                )
            self.perplexity_ = min(n_samples, self.perplexity)

            match self.learning_rate:
                case "auto":
                    self.learning_rate_ = max(
                        n_samples / self.early_exaggeration / 4, 50
                    )
                case float():
                    self.learning_rate_ = self.learning_rate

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

            p_ij = _tsne_optimize_sigma(distance, self.perplexity_)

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
                case np.ndarray():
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

                grad, q_ij = _tsne_compute_gradient_step(y, p_ij)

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

                    if prev_cost - cost < 1e-6:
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
            self.kl_divergence_ = cost
            self.n_features_in_ = n_features
            self.n_iter_ = iter_idx

            scope_logger.info(
                f"Iterations: {self.n_iter_} | Cost: {self.kl_divergence_:.4f}"
            )

    def fit_transform(self, x: Features, y: None = None) -> ProjectedFeatures:
        self.fit(x)
        return self.embedding_

    def _cost_fn(self, p: Samples2D, q: Samples2D) -> float:
        q_safe = np.clip(q, 1e-12, None)

        nonzero = p > 1e-12
        log_ratio = np.zeros_like(p)
        log_ratio[nonzero] = np.log(p[nonzero] / q_safe[nonzero])

        return float(np.sum(p * log_ratio))
