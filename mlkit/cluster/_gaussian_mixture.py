import copy
import time
from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from mlkit.base import BaseClusterer
from mlkit.metrics import pairwise_distances
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._ops import EPS, safe_divide
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval, _validate_params

from ._kmeans import KMeans


class GaussianMixture(BaseClusterer):
    """Mixture of Gaussians implementation via EM algorithm.

    Args:
        n_components: The number of mixture components.
        covariance_type: The type of covariance parameters to use.
            - `"full"`: Each component has its own general covariance matrix
            - `"tied"`: All components share the same general covariance matrix
            - `"diag"`: Each component has its own diagonal covariance matrix
            - `"spherical"`: Each component has its own single variance
        tol: The convergence threshold for EM.
        reg_covar: Regularization added to the diagonal of covariance.
        max_iter: The number of EM iterations to perform.
        n_init: The number of initializations to perform (the best results are kept).
        init_params: The method used to initialize the weights, the means and the precisions.
            - `"kmeans"`: Responsibilities are initialized using kmeans
            - `"k-means++"`: Use the k-means++ method to initialize
            - `"random"`: Responsibilities are initialized randomly
            - `"random_from_data"`: Initial means are randomly selected data points
        weights_init: The user-provided initial weights; if `None`, weights are initialized using the 'init_params' method.
        means_init: The user-provided initial means; if `None`, means are initialized using the 'init_params' method.
        precisions_init: The user-provided initial precisions (inverse of the covariance matrices); if `None`, precisions are initialized using the 'init_params' method. The shape depends on 'covariance_type'.
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.
        verbose_interval: The number of iterations done before the next logging.
    """

    @dataclass(slots=True, frozen=True)
    class FitIter:
        lower_bound_: float = -np.inf
        lower_bounds_: list[float] | None = None
        converged: bool | None = None
        means: Float2D | None = None
        weights: Float1D | None = None
        covariances: np.ndarray | None = None
        precisions: np.ndarray | None = None
        precisions_cholesky: np.ndarray | None = None
        n_iter: int | None = None

    _parameter_constraints = {
        "n_components": [Interval(int, 1, None, "left")],
        "covariance_type": ["full", "tied", "diag", "spherical"],
        "tol": [Interval(float, 0.0, None, "left")],
        "reg_covar": [Interval(float, 0.0, None, "neither")],
        "max_iter": [Interval(int, 1, None, "left")],
        "n_init": [Interval(int, 1, None, "left")],
        "init_params": ["kmeans", "k-means++", "random", "random_from_data"],
        "weights_init": [Float1D, None],
        "means_init": [Float2D, None],
        "precisions_init": [np.ndarray, None],
        "random_state": [RandomStateType],
        "verbose": [VerboseType],
        "verbose_interval": [Interval(int, 1, None, "left")],
    }

    def __init__(
        self,
        n_components: int = 1,
        covariance_type: Literal["full", "tied", "diag", "spherical"] = "full",
        tol: float = 1e-3,
        reg_covar: float = 1e-6,
        max_iter: int = 100,
        n_init: int = 1,
        init_params: Literal[
            "kmeans", "k-means++", "random", "random_from_data"
        ] = "kmeans",
        weights_init: Float1D | None = None,
        means_init: Float2D | None = None,
        precisions_init: np.ndarray | None = None,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
        verbose_interval: int = 10,
    ) -> None:
        super().__init__(verbose, random_state)
        # internally created
        self.weights_ = None
        self.means_ = None
        self.covariances_ = None
        self.precisions_ = None
        self.precisions_cholesky_ = None
        self.converged_ = None
        self.n_iter_ = None
        self.lower_bound_ = None
        self.lower_bounds_ = None
        # ui
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.tol = tol
        self.reg_covar = reg_covar
        self.max_iter = max_iter
        self.n_init = n_init
        self.init_params = init_params
        self.weights_init = weights_init
        self.means_init = means_init
        self.precisions_init = precisions_init
        self.verbose_interval = verbose_interval
        self.verbose = verbose
        self.random_state = random_state

    def _init_fn(
        self, x: Float2D
    ) -> tuple[Float2D, Float1D, np.ndarray, np.ndarray, np.ndarray]:
        n_samples, n_features = x.shape

        means = None
        if self.means_init is not None:
            means = self.means_init
        elif self.init_params in ["kmeans", "k-means++"]:
            kmeans = KMeans(
                self.n_components,
                init="k-means++",
                random_state=self._rng,
                verbose=VerboseLevel.SILENT,
            )

            means = None
            match self.init_params:
                case "kmeans":
                    kmeans.fit(x)
                    means = kmeans.cluster_centers_
                case "k-means++":
                    means = kmeans._init_kmeans_pp(
                        x, np.ones(n_samples, dtype=np.float64)
                    )

        elif self.init_params == "random_from_data":
            indices = self._rng.choice(n_samples, replace=False, size=self.n_components)
            means = x[indices]

        distance = pairwise_distances(x, means, metric="euclidean")
        labels = np.argmin(distance, axis=1)

        weights = None
        if self.weights_init is not None:
            weights = self.weights_init
        else:
            priors = np.array([(labels == j).sum() for j in range(self.n_components)])
            weights = priors / priors.sum()

        covariances = np.zeros((self.n_components, n_features, n_features))
        if self.covariance_type == "tied":
            # shared covariance
            if n_samples < 2:
                cov = np.eye(n_features)
            else:
                cov = np.cov(x.T)

            cov += np.eye(n_features) * self.reg_covar
            covariances = np.tile(cov, (self.n_components, 1, 1))
        else:
            for j in range(self.n_components):
                points = x[labels == j]
                if points.shape[0] < 2:
                    cov = np.eye(n_features)
                else:
                    cov = np.cov(points.T)

                cov += np.eye(n_features) * self.reg_covar
                if self.covariance_type == "diag":
                    cov = np.diag(np.diag(cov))
                elif self.covariance_type == "spherical":
                    var = np.trace(cov) / n_features
                    cov = np.eye(n_features) * var
                covariances[j] = cov

        precisions = None
        if self.precisions_init is not None:
            precisions = self.precisions_init
        else:
            precisions = np.zeros_like(covariances)

        precisions_cholesky = np.zeros_like(precisions)
        for k in range(self.n_components):
            if self.precisions_init is None:
                precisions[k] = np.linalg.inv(covariances[k])
            precisions_cholesky[k] = np.linalg.cholesky(precisions[k])

        return means, weights, covariances, precisions, precisions_cholesky

    def predict(self, x: ArrayLike) -> Int1D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self._predict(x)

    def _predict(self, x: Float2D) -> Int1D:
        log_joint = self._predict_joint_log_proba(x)
        preds = log_joint.argmax(axis=1)

        return preds

    def predict_proba(self, x: ArrayLike) -> Float2D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self._predict_proba(x)

    def _predict_proba(self, x: Float2D) -> Float2D:
        """Returns cluster assignment probabilities (soft labels); shape (n_samples, n_clusters)."""
        log_joint = self._predict_joint_log_proba(x)
        log_marginal = np.logaddexp.reduce(log_joint, axis=1)
        log_posterior = log_joint - log_marginal[:, np.newaxis]
        proba = np.exp(log_posterior)

        return proba

    def _predict_joint_log_proba(self, x: Float2D) -> Float2D:
        log_gaussians = self._get_log_gaussian(
            x, self.means_, self.precisions_cholesky_
        )
        eps = 1e-10  # numerical stability
        log_weights = np.log(self.weights_ + eps)
        log_joint = log_gaussians + log_weights[np.newaxis, :]

        return log_joint

    @_validate_params({"n_samples": [Interval(int, 1, None, "left")]})
    def sample(self, n_samples: int = 1) -> tuple[Float2D, Int1D]:
        """Generate random samples from the fitted Gaussian distribution.

        Returns:
          x: randomly generated features.
          labels: component labels (hard labels); shape (n_samples,).
        """
        self._check_is_fitted()

        n_features = self.means_.shape[1]
        labels = self._rng.choice(
            np.arange(self.n_components), p=self.weights_, size=n_samples
        )
        x = np.zeros((n_samples, n_features))
        for k in range(self.n_components):
            mask_k = labels == k
            if mask_k.any():
                x[mask_k] = self._rng.multivariate_normal(
                    mean=self.means_[k], cov=self.covariances_[k], size=mask_k.sum()
                )

        return x, labels

    def fit_predict(self, x: ArrayLike, y: None = None) -> Int1D:
        self.fit(x, y)
        return self._predict(x)

    @_validate_params
    def fit(self, x: ArrayLike, y: None = None) -> Self:
        x_arr, _, _ = self._validate_data(x, reset=True)

        self._fit(x_arr)
        self.is_fitted_ = True
        return self

    def _fit(self, x: Float2D) -> None:
        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
            n_samples, n_features = x.shape

            best_iter = self.FitIter()  # tracks the best across runs
            for i in range(self.n_init):
                time_init_start = time.perf_counter()

                means, weights, covariances, precisions, precisions_cholesky = (
                    self._init_fn(x)
                )

                scope_logger.debug(f"Initialization {i}")

                best_local_iter = self.FitIter()  # tracks the best within the run

                # run iteration
                converged = False
                lower_bounds = []
                prev_log_ll = -np.inf
                cur_iter = self.FitIter()
                for j in range(self.max_iter):
                    time_iter_start = time.perf_counter()
                    # E-step
                    log_gaussians = self._get_log_gaussian(
                        x, means, precisions_cholesky
                    )
                    ## logs and eps for numerical stability
                    eps = 1e-10
                    log_joint = log_gaussians + np.log(weights[np.newaxis, :] + eps)
                    log_marginal = np.logaddexp.reduce(log_joint, axis=1)
                    log_posterior = log_joint - log_marginal[:, np.newaxis]
                    sample_weights = np.exp(log_posterior)
                    # M-step
                    col_sums = sample_weights.sum(axis=0, keepdims=True).T
                    weights = col_sums.ravel() / n_samples
                    means = safe_divide(sample_weights.T @ x, col_sums)

                    for k in range(self.n_components):
                        x_centered = x - means[k]
                        nk = sample_weights[:, k].sum() + eps

                        # compute weighted covariance matrix
                        cov_matrix = (
                            sample_weights[:, k][:, np.newaxis] * x_centered
                        ).T @ x_centered
                        covariances[k] = safe_divide(cov_matrix, nk)
                        covariances[k] += np.eye(n_features) * self.reg_covar

                        # compute precisions
                        precisions[k] = np.linalg.inv(covariances[k])
                        precisions_cholesky[k] = np.linalg.cholesky(precisions[k])

                    # convergence check
                    log_likelihood = log_marginal.sum() / n_samples  # per sample
                    lower_bounds.append(log_likelihood)

                    ll_change = log_likelihood - prev_log_ll
                    # ensure that check is robust to numerical approximations
                    if abs(ll_change) < self.tol:
                        converged = True

                    prev_log_ll = log_likelihood

                    cur_iter = self.FitIter(
                        log_likelihood,
                        lower_bounds,
                        converged,
                        means,
                        weights,
                        covariances,
                        precisions,
                        precisions_cholesky,
                        j + 1,
                    )
                    time_iter_end = time.perf_counter()

                    if cur_iter.lower_bound_ > best_local_iter.lower_bound_:
                        best_local_iter = copy.deepcopy(cur_iter)

                    if (j + 1) % self.verbose_interval == 0:
                        tab_short = "  "
                        log = f"{tab_short}Iteration: {j + 1} | Duration: {(time_iter_end - time_iter_start):.4f}s | Log-likelihood: {log_likelihood:.4f} | Log-likelihood change: {ll_change:.4f}"
                        scope_logger.debug(log)

                    if converged:
                        break

                time_init_end = time.perf_counter()

                log = (
                    "Initialization converged"
                    if best_local_iter.converged
                    else "Initialization did not converge"
                )
                log += f" | Duration: {(time_init_end - time_init_start):.4f}s | Lower bound: {best_local_iter.lower_bound_:.4f}"
                scope_logger.info(log)

                if best_local_iter.lower_bound_ > best_iter.lower_bound_:
                    best_iter = copy.deepcopy(best_local_iter)

            if not best_iter.converged:
                scope_logger.warning(
                    "Best performing initialization did not converge. Try different init parameters, or increase 'max_iter', 'tol', or check for degenerate data"
                )

            self.lower_bound_ = best_iter.lower_bound_
            self.lower_bounds_ = best_iter.lower_bounds_
            self.converged_ = best_iter.converged
            self.means_ = best_iter.means
            self.weights_ = best_iter.weights
            self.covariances_ = best_iter.covariances
            self.precisions_ = best_iter.precisions
            self.precisions_cholesky_ = best_iter.precisions_cholesky
            self.n_iter_ = best_iter.n_iter

    def _get_log_gaussian(
        self, x: Float2D, means: Float2D, precisions_cholesky: np.ndarray
    ) -> Float2D:
        """Logarithmic implementation of Gaussian PDF.

        Returns:
            Per component log-likelihood/densities; shape (n_samples, n_components).
        """
        n_samples, n_features = x.shape
        log_gaussians = np.zeros((self.n_components, n_samples))
        for k in range(self.n_components):
            x_centered = x - means[k]
            # it's inv_L, given, that precisions are inv_cov
            inv_L = precisions_cholesky[k]
            # efficient det computation for Cholesky
            # non-log variant: np.prod(L_ii ** 2)
            log_det = 2 * np.sum(np.log(np.diag(inv_L)))
            # Mahalanobis distance for Cholesky (log)
            mhd = np.sum((x_centered @ inv_L.T) ** 2, axis=1)
            norm_const = -0.5 * n_features * np.log(2 * np.pi) + 0.5 * log_det
            log_gaussians[k] = norm_const - 0.5 * mhd
        return log_gaussians.T

    def _score(self, x: Float2D, y: None = None) -> float:
        """Compute the per-sample average log-likelihood of the given data `x`.

        Returns:
            Log-likelihood of `x` under the Gaussian mixture model.
        """
        n_samples = len(x)
        log_gaussians = self._get_log_gaussian(
            x, self.means_, self.precisions_cholesky_
        )
        # logs and eps for numerical stability
        eps = 1e-10
        log_joint = log_gaussians + np.log(self.weights_[np.newaxis, :] + eps)
        log_marginal = np.logaddexp.reduce(log_joint, axis=1)
        log_likelihood = log_marginal.sum() / n_samples
        return log_likelihood
