import copy
import logging
import time
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from mlkit.base import BaseClusterer, _fit_context, _RandomStateMixin, _VerboseMixin
from mlkit.metrics import pairwise_distances
from mlkit.utils._logging import log_estimator_scope
from mlkit.utils._ops import NumericalConstants, safe_divide
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    FloatND,
    Int1D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval, _validate_array, validate_params

from ._kmeans import KMeans, init_kmeans_pp

logger = logging.getLogger(__name__)


class GaussianMixture(BaseClusterer, _RandomStateMixin, _VerboseMixin):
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
        weights_init: The user-provided initial weights, array-like of shape `(n_components,)`; if `None`, weights are initialized using the `init_params` method.
        means_init: The user-provided initial means, array-like of shape `(n_components, n_features)`; if `None`, means are initialized using the `init_params` method.
        precisions_init: The user-provided initial precisions (inverse of the covariance matrices); if `None`, precisions are initialized using the `init_params` method. The shape depends on `covariance_type`.
            - `(n_components,)` if `'spherical'`
            - `(n_features, n_features)` if `'tied'`
            - `(n_components, n_features)` if `'diag'`
            - `(n_components, n_features, n_features)` if `'full'`
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.
        verbose_interval: The number of iterations done before the next logging.

    Attributes:
        weights_: The weights of each mixture components of shape `(n_components,)`.
        means_: The mean of each mixture component of shape `(n_components, n_features)`.
        covariances_: The covariance of each mixture component. The shape depends on `covariance_type`:
            - `(n_components,)` if `'spherical'`
            - `(n_features, n_features)` if `'tied'`
            - `(n_components, n_features)` if `'diag'`
            - `(n_components, n_features, n_features)` if `'full'`
        precisions_: The precision matrices for each component in the mixture. A precision matrix is the inverse of a covariance matrix. A covariance matrix is symmetric positive definite so the mixture of Gaussian can be equivalently parameterized by the precision matrices. Storing the precision matrices instead of the covariance matrices makes it more efficient to compute the log-likelihood of new samples at test time. The shape depends on `covariance_type`:
            - `(n_components,)` if `'spherical'`
            - `(n_features, n_features)` if `'tied'`
            - `(n_components, n_features)` if `'diag'`
            - `(n_components, n_features, n_features)` if `'full'`
        precisions_cholesky_: The Cholesky decomposition of the precision matrices of each mixture component. A precision matrix is the inverse of a covariance matrix. A covariance matrix is symmetric positive definite so the mixture of Gaussian can be equivalently parameterized by the precision matrices. Storing the precision matrices instead of the covariance matrices makes it more efficient to compute the log-likelihood of new samples at test time. The shape depends on `covariance_type`:
            - `(n_components,)` if `'spherical'`
            - `(n_features, n_features)` if `'tied'`
            - `(n_components, n_features)` if `'diag'`
            - `(n_components, n_features, n_features)` if `'full'`
        converged_: `True` when convergence of the best fit of EM was reached, `False` otherwise.
        n_iter_: Number of step used by the best fit of EM to reach the convergence.
        lower_bound_: Lower bound value on the log-likelihood (of the training data with respect to the model) of the best fit of EM.
        lower_bounds_: The list of lower bound values on the log-likelihood from each iteration of the best fit of EM.
    """

    @dataclass(slots=True, frozen=True)
    class _FitIter:
        lower_bound_: float
        lower_bounds_: list[float]
        converged: bool
        means: Float2D
        weights: Float1D
        covariances: FloatND
        precisions: FloatND
        precisions_cholesky: FloatND
        n_iter: int

        @classmethod
        def make_empty(cls) -> Self:
            """Create a default iteration placeholder."""
            empty_1d, empty_2d = np.empty(0), np.empty((0, 0))
            return cls(
                lower_bound_=-np.inf,
                lower_bounds_=field(default_factory=list),
                converged=False,
                means=empty_2d,
                weights=empty_1d,
                covariances=empty_2d,
                precisions=empty_2d,
                precisions_cholesky=empty_2d,
                n_iter=0,
            )

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        "n_components": [Interval(int, 1, None, "left")],
        "covariance_type": ["full", "tied", "diag", "spherical"],
        "tol": [Interval(float, 0.0, None, "left")],
        "reg_covar": [Interval(float, 0.0, None, "neither")],
        "max_iter": [Interval(int, 1, None, "left")],
        "n_init": [Interval(int, 1, None, "left")],
        "init_params": ["kmeans", "k-means++", "random", "random_from_data"],
        "weights_init": [ArrayLike, None],
        "means_init": [ArrayLike, None],
        "precisions_init": [ArrayLike, None],
        "random_state": [RandomStateType],
        "verbose": [VerboseType],
        "verbose_interval": [Interval(int, 1, None, "left")],
    }

    weights_: Float1D
    means_: Float2D
    covariances_: FloatND
    precisions_: FloatND
    precisions_cholesky_: FloatND
    converged_: bool
    n_iter_: int
    lower_bound_: float
    lower_bounds_: list[float]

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
        weights_init: ArrayLike | None = None,
        means_init: ArrayLike | None = None,
        precisions_init: ArrayLike | None = None,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
        verbose_interval: int = 10,
    ) -> None:
        super().__init__()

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

    @_fit_context
    def fit(self, x: ArrayLike, y: None = None) -> Self:
        x_arr, _, _ = self._validate_data(x, reset=True)

        self._fit(x_arr)
        self._is_fitted = True
        return self

    @log_estimator_scope
    def _fit(self, x: Float2D) -> None:
        n_samples, n_features = x.shape

        if self.n_components > n_samples:
            raise ValueError(
                f"n_components={self.n_components} cannot be greater than the number of samples (n_samples={n_samples})"
            )

        # tracks the best iteration across runs
        best_iter = self._FitIter.make_empty()
        for i in range(self.n_init):
            time_init_start = time.perf_counter()

            means, weights, covariances, precisions, precisions_cholesky = (
                self._init_fn(x)
            )

            logger.debug(f"Initialization {i}")

            # tracks the best iteration within the run
            best_local_iter = self._FitIter.make_empty()

            # run iteration
            converged = False
            lower_bounds = []
            prev_log_ll = -np.inf
            for j in range(self.max_iter):
                time_iter_start = time.perf_counter()
                # E-step
                log_gaussians = self._get_log_gaussian(x, means, precisions_cholesky)
                ## use logs and clipping for numerical stability
                weights_clip = np.clip(weights, NumericalConstants.EPS_64, None)
                log_joint = log_gaussians + np.log(weights_clip[np.newaxis, :])
                log_marginal = np.logaddexp.reduce(log_joint, axis=1)
                log_posterior = log_joint - log_marginal[:, np.newaxis]
                sample_weights = np.exp(log_posterior)
                # M-step
                col_sums = sample_weights.sum(axis=0, keepdims=True).T
                weights = col_sums.ravel() / n_samples
                means = safe_divide(sample_weights.T @ x, col_sums)

                match self.covariance_type:
                    case "full":
                        for k in range(self.n_components):
                            x_centered = x - means[k]
                            # nk = sample_weights[:, k].sum()
                            nk = col_sums[k, 0]

                            # compute weighted covariance matrix
                            cov_matrix = (
                                sample_weights[:, k][:, np.newaxis] * x_centered
                            ).T @ x_centered
                            covariances[k] = safe_divide(cov_matrix, nk)
                            covariances[k] += np.eye(n_features) * self.reg_covar

                            # compute precisions
                            precisions[k] = np.linalg.inv(covariances[k])
                            precisions_cholesky[k] = np.linalg.cholesky(precisions[k])
                    case "tied":
                        cov_matrix = np.zeros(
                            (n_features, n_features), dtype=np.float64
                        )
                        for k in range(self.n_components):
                            x_centered = x - means[k]
                            cov_matrix += (
                                sample_weights[:, k][:, np.newaxis] * x_centered
                            ).T @ x_centered

                        covariances = safe_divide(cov_matrix, col_sums.sum())
                        covariances += np.eye(n_features) * self.reg_covar

                        precisions = np.linalg.inv(covariances)
                        precisions_cholesky = np.linalg.cholesky(precisions)
                    case "diag":
                        for k in range(self.n_components):
                            x_centered = x - means[k]
                            nk = col_sums[k, 0]

                            # diagonal elements are variance per feature
                            cov_diag = (sample_weights[:, k] * (x_centered**2).T).sum(
                                axis=1
                            )
                            covariances[k] = safe_divide(cov_diag, nk)
                            covariances[k] += self.reg_covar

                            precisions[k] = 1.0 / covariances[k]
                            precisions_cholesky[k] = np.sqrt(precisions[k])
                    case "spherical":
                        for k in range(self.n_components):
                            x_centered = x - means[k]
                            nk = col_sums[k, 0]

                            # avg variance across all features
                            cov_spherical = (
                                sample_weights[:, k] * (x_centered**2).sum(axis=1)
                            ).sum()
                            covariances[k] = safe_divide(cov_spherical, nk * n_features)
                            covariances[k] += self.reg_covar

                            precisions[k] = 1.0 / covariances[k]
                            precisions_cholesky[k] = np.sqrt(precisions[k])

                # convergence check
                log_likelihood = log_marginal.sum() / n_samples  # per sample
                lower_bounds.append(log_likelihood)

                ll_change = log_likelihood - prev_log_ll
                # ensure that check is robust to numerical approximations
                if abs(ll_change) < self.tol:
                    converged = True

                prev_log_ll = log_likelihood

                time_iter_end = time.perf_counter()

                if log_likelihood > best_local_iter.lower_bound_:
                    best_local_iter = self._FitIter(
                        log_likelihood,
                        lower_bounds.copy(),
                        converged,
                        means.copy(),
                        weights.copy(),
                        covariances.copy(),
                        precisions.copy(),
                        precisions_cholesky.copy(),
                        j + 1,
                    )

                if (j + 1) % self.verbose_interval == 0:
                    tab_short = "  "
                    log = f"{tab_short}Iteration: {j + 1} | Duration: {(time_iter_end - time_iter_start):.4f}s | Log-likelihood: {log_likelihood:.4f} | Log-likelihood change: {ll_change:.4f}"
                    logger.debug(log)

                if converged:
                    break

            time_init_end = time.perf_counter()

            log = (
                "Initialization converged"
                if best_local_iter.converged
                else "Initialization did not converge"
            )
            log += f" | Duration: {(time_init_end - time_init_start):.4f}s | Lower bound: {best_local_iter.lower_bound_:.4f}"
            logger.info(log)

            if best_local_iter.lower_bound_ > best_iter.lower_bound_:
                best_iter = copy.deepcopy(best_local_iter)

        if not best_iter.converged:
            logger.warning(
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

    def fit_predict(self, x: ArrayLike, y: None = None) -> Int1D:
        self.fit(x, y)
        return self.predict(x)

    def _init_fn(
        self, x: Float2D
    ) -> tuple[Float2D, Float1D, FloatND, FloatND, FloatND]:
        """Initialize the learned attributes."""
        n_samples, n_features = x.shape

        if self.means_init is not None:
            means = _validate_array(
                self.means_init, ndim=2, dtype=np.float64, allow_nan=False
            )
            if means.shape != (self.n_components, n_features):
                raise ValueError(
                    f"Expected means_init of shape (n_components, n_features), got {means.shape}"
                )
        else:
            match self.init_params:
                case "kmeans":
                    kmeans = KMeans(
                        self.n_components,
                        init="k-means++",
                        random_state=self._rng,
                        verbose=VerboseLevel.SILENT,
                    )
                    kmeans.fit(x)
                    means = kmeans.cluster_centers_
                case "k-means++":
                    means = init_kmeans_pp(
                        x=x, n_clusters=self.n_components, random_state=self._rng
                    )
                case "random_from_data":
                    indices = self._rng.choice(
                        n_samples, replace=False, size=self.n_components
                    )
                    means = x[indices]
                case "random":
                    # compute responsibilities
                    resp = self._rng.uniform(size=(n_samples, self.n_components))
                    resp /= resp.sum(axis=1, keepdims=True)
                    means = safe_divide(resp.T @ x, resp.sum(axis=0, keepdims=True).T)

        distance = pairwise_distances(x, means, metric="euclidean")
        labels = np.argmin(distance, axis=1)

        if self.weights_init is not None:
            weights = _validate_array(
                self.weights_init, ndim=1, dtype=np.float64, allow_nan=False
            )
            if weights.shape != (self.n_components,):
                raise ValueError(
                    f"Expected weights_init of shape (n_components,), got {weights.shape}"
                )
        else:
            priors = np.bincount(labels, minlength=self.n_components)
            weights = priors / priors.sum()

        match self.covariance_type:
            case "full":
                # covariance matrix for each component
                covariances = np.zeros(
                    (self.n_components, n_features, n_features), dtype=np.float64
                )
                for j in range(self.n_components):
                    points = x[labels == j]
                    cov = (
                        np.cov(points.T) if points.shape[0] >= 2 else np.eye(n_features)
                    )
                    covariances[j] = cov + np.eye(n_features) * self.reg_covar
            case "tied":
                # one covariance matrix for all
                cov = np.cov(x.T) if n_samples >= 2 else np.eye(n_features)
                covariances = cov + np.eye(n_features) * self.reg_covar
            case "diag":
                # diagonal covariance for each component
                covariances = np.zeros(
                    (self.n_components, n_features), dtype=np.float64
                )
                for j in range(self.n_components):
                    points = x[labels == j]
                    cov = (
                        np.cov(points.T) if points.shape[0] >= 2 else np.eye(n_features)
                    )
                    covariances[j] = np.diag(cov) + self.reg_covar
            case "spherical":
                # variance scalar for each component
                covariances = np.zeros(self.n_components, dtype=np.float64)
                for j in range(self.n_components):
                    points = x[labels == j]
                    cov = (
                        np.cov(points.T) if points.shape[0] >= 2 else np.eye(n_features)
                    )
                    covariances[j] = np.trace(cov) / n_features + self.reg_covar

        if self.precisions_init is not None:
            match self.covariance_type:
                case "full":
                    precisions_ndim = 3
                case "tied":
                    precisions_ndim = 2
                case "diag":
                    precisions_ndim = 2
                case "spherical":
                    precisions_ndim = 1

            precisions = _validate_array(
                self.precisions_init,
                ndim=precisions_ndim,
                dtype=np.float64,
                allow_nan=False,
            )
            if precisions.shape != covariances.shape:
                raise ValueError(
                    f"Expected precisions_init of shape {covariances.shape}, got {precisions.shape}"
                )
        else:
            match self.covariance_type:
                case "full":
                    precisions = np.empty(
                        (self.n_components, n_features, n_features), dtype=np.float64
                    )
                    for j in range(self.n_components):
                        precisions[j] = np.linalg.inv(covariances[j])
                case "tied":
                    precisions = np.linalg.inv(covariances)
                case "diag" | "spherical":
                    precisions = 1.0 / covariances

        match self.covariance_type:
            case "full":
                precisions_cholesky = np.empty_like(precisions)
                for j in range(self.n_components):
                    precisions_cholesky[j] = np.linalg.cholesky(precisions[j])
            case "tied":
                precisions_cholesky = np.linalg.cholesky(precisions)
            case "diag" | "spherical":
                precisions_cholesky = np.sqrt(precisions)

        return means, weights, covariances, precisions, precisions_cholesky

    def _get_log_gaussian(
        self, x: Float2D, means: Float2D, precisions_cholesky: FloatND
    ) -> Float2D:
        """Logarithmic implementation of Gaussian PDF.

        Returns:
            Per component log-likelihood/densities; shape `(n_samples, n_components)`.
        """
        n_samples, n_features = x.shape
        log_gaussians = np.zeros((self.n_components, n_samples), dtype=np.float64)
        norm_const_base = -0.5 * n_features * np.log(2 * np.pi)
        for k in range(self.n_components):
            x_centered = x - means[k]

            match self.covariance_type:
                case "full":
                    # it's inv_L, given, that precisions are inv_cov
                    inv_L = precisions_cholesky[k]
                    # efficient det computation for Cholesky
                    # non-log variant: np.prod(L_ii ** 2)
                    log_det = 2.0 * np.sum(np.log(np.diag(inv_L)))
                    # Mahalanobis distance for Cholesky (log)
                    mhd = np.sum((x_centered @ inv_L.T) ** 2, axis=1)
                case "tied":
                    # (n_features, n_features)
                    inv_L = precisions_cholesky
                    log_det = 2.0 * np.sum(np.log(np.diag(inv_L)))
                    mhd = np.sum((x_centered @ inv_L.T) ** 2, axis=1)
                case "diag":
                    # n_features
                    inv_L = precisions_cholesky[k]
                    log_det = 2.0 * np.sum(np.log(inv_L))
                    mhd = np.sum((x_centered * inv_L) ** 2, axis=1)
                case "spherical":
                    # scalar
                    inv_L = precisions_cholesky[k]
                    log_det = 2.0 * n_features * np.log(inv_L)
                    mhd = (inv_L**2) * np.sum(x_centered**2, axis=1)

            norm_const = norm_const_base + 0.5 * log_det
            log_gaussians[k] = norm_const - 0.5 * mhd

        return log_gaussians.T

    def predict(self, x: ArrayLike) -> Int1D:
        """Predict the cluster labels for the data.

        Returns:
            Cluster labels of shape `(n_samples,)`.
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x, copy_x=False)

        return self._predict(x_arr)

    def _predict(self, x: Float2D) -> Int1D:
        log_joint = self._predict_joint_log_proba(x)
        preds = log_joint.argmax(axis=1)

        return preds

    def predict_proba(self, x: ArrayLike) -> Float2D:
        """Compute cluster assignment probabilities (soft labels).

        Returns:
            Assignment probabilities of shape `(n_samples, n_clusters)`.
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x, copy_x=False)

        return self._predict_proba(x_arr)

    def _predict_proba(self, x: Float2D) -> Float2D:
        log_joint = self._predict_joint_log_proba(x)
        log_marginal = np.logaddexp.reduce(log_joint, axis=1)
        log_posterior = log_joint - log_marginal[:, np.newaxis]
        proba = np.exp(log_posterior)

        return proba

    def _predict_joint_log_proba(self, x: Float2D) -> Float2D:
        log_gaussians = self._get_log_gaussian(
            x, self.means_, self.precisions_cholesky_
        )
        # numerical stability
        weights_clip = np.clip(self.weights_, NumericalConstants.EPS_64, None)
        log_weights = np.log(weights_clip)
        log_joint = log_gaussians + log_weights[np.newaxis, :]

        return log_joint

    @validate_params({"n_samples": [Interval(int, 1, None, "left")]})
    def sample(self, n_samples: int = 1) -> tuple[Float2D, Int1D]:
        """Generate random samples from the fitted Gaussian distribution.

        Returns:
            x: generated features of shape `(n_samples, n_features)`.
            labels: component labels (hard labels) of shape `(n_samples,)`.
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

    def _score(self, x: Float2D, y: None = None) -> float:
        """Compute the per-sample average log-likelihood of the given data `x`.

        Returns:
            Log-likelihood of `x` under the Gaussian mixture model.
        """
        n_samples = len(x)
        log_gaussians = self._get_log_gaussian(
            x, self.means_, self.precisions_cholesky_
        )
        # numerical stability
        weights_clip = np.clip(self.weights_, NumericalConstants.EPS_64, None)
        log_joint = log_gaussians + np.log(weights_clip[np.newaxis, :])
        log_marginal = np.logaddexp.reduce(log_joint, axis=1)
        log_likelihood = log_marginal.sum() / n_samples
        return log_likelihood
