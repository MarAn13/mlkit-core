import copy
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
from tqdm.auto import tqdm

from mlkit.base import BaseClusterer
from mlkit.metrics import pairwise_distances
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._typing import (
    ClusterLabels,
    Features,
    Float1D,
    Float2D,
    Int1D,
    MetricType,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    Probs2D,
    RandomStateType,
    Samples1D,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval, _validate_params


class KMeans(BaseClusterer):
    """
    K-means implementation.

    Args:
        n_clusters: the number of clusters to form
        init: method for initialization
        n_init: number of times the k-means algorithm is run with different centroid seeds
        max_iter: maximum number of iterations of the k-means algorithm for a single run
        tol: relative tolerance with regards to Frobenius norm of the difference in the cluster centers of two consecutive iterations to declare convergence
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    @dataclass(slots=True, frozen=True)
    class IterFit:
        inertia: float = np.inf
        clusters: Float2D | None = None
        labels: Int1D | None = None
        n_iter: NonNegativeInt | None = None

    @dataclass(slots=True, frozen=True)
    class IterInit:
        inertia: float = np.inf
        cluster_index: NonNegativeInt | None = None

    _parameter_constraints = {
        "n_clusters": [Interval(int, 1, None, "left")],
        "init": ["k-means++", "random", Callable, np.ndarray],
        "n_init": ["auto", Interval(int, 1, None, "left")],
        "max_iter": [Interval(int, 1, None, "left")],
        "tol": [Interval(float, 0.0, None, "neither")],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        n_clusters: PositiveInt = 8,
        init: Literal["k-means++", "random"] | Callable | np.ndarray = "k-means++",
        n_init: Literal["auto"] | PositiveInt = "auto",
        max_iter: PositiveInt = 300,
        tol: NonNegativeFloat = 0.0001,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose, random_state)
        # internally created
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = None
        self._init_fn = None
        # ui
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol

    def predict(self, x: Features) -> ClusterLabels:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self._predict(x)

    def _predict(self, x: Features) -> ClusterLabels:
        """
        Returns:
            labels: indices of clusters assigned; shape (n_samples,)
        """
        distance = pairwise_distances(x, self.cluster_centers_, metric="euclidean")
        labels = np.argmin(distance, axis=1)
        return labels

    def transform(self, x: Features) -> Float2D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self._transform(x)

    def _transform(self, x: Features) -> Float2D:
        """
        Returns:
            distance: Euclidean distance
        """
        distance = pairwise_distances(x, self.cluster_centers_, metric="euclidean")
        return distance

    def fit_transform(
        self, x: Features, y: None = None, sample_weight: Samples1D | None = None
    ) -> Float2D:
        self.fit(x, y, sample_weight)
        return self._transform(x)

    @_validate_params
    def fit(
        self, x: Features, y: None = None, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            n_samples, n_features = x.shape
            if sample_weight is None:
                sample_weight = np.ones(n_samples, dtype=np.float64)

            # center data (numerical stability) with weighting
            x_mean = np.average(x, axis=0, weights=sample_weight)
            _x = x - x_mean

            match self.init:
                case "k-means++":
                    self._init_fn = lambda x: self._init_kmeans_pp(x, sample_weight)
                case "random":
                    self._init_fn = self._init_random
                case np.ndarray() as init_arr if (
                    init_arr.ndim == 2
                    and init_arr.shape
                    == (
                        self.n_clusters,
                        n_features,
                    )
                ):
                    self._init_fn = lambda _: self.init
                case _ if callable(self.init):
                    self._init_fn = self.init
                case _:
                    msg = f"Expected 'k-means++', 'random', np.ndarray or callable, got {self.init} instead."
                    raise ValueError(msg)

            match self.n_init:
                case "auto":
                    if isinstance(self.init, str) and self.init == "random":
                        self._n_init = 10
                    else:
                        self._n_init = 1
                case int():
                    self._n_init = self.n_init
                case _:
                    msg = f"Expected 'auto' or int, got {self.n_init} instead."
                    raise ValueError(msg)

            inertia, clusters, labels, n_iter = self._fit_lloyd(_x, sample_weight)
            self.cluster_centers_ = clusters + x_mean
            self.labels_ = labels
            self.inertia_ = inertia
            self.n_iter_ = n_iter

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit_lloyd(
        self, x: Features, sample_weight: Samples1D
    ) -> tuple[float, Float2D, Int1D, NonNegativeInt]:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_samples, n_features = x.shape

            # run k-means
            best_iter = self.IterFit()
            for i in range(self._n_init):
                clusters, labels = (
                    np.zeros((self.n_clusters, n_features), dtype=np.float64),
                    np.zeros((n_samples), dtype=np.int64),
                )

                clusters = self._init_fn(x)

                scope_logger.info(f"Initialization {i} complete.")

                # run iteration (lloyd)
                for j in range(self.max_iter):
                    # compute distance for each centroid
                    # pick centroid for each sample based on the least distance
                    distance = pairwise_distances(x, clusters, metric="euclidean")
                    labels = np.argmin(distance, axis=1)

                    # recalculate clusters
                    clusters_old = copy.deepcopy(clusters)
                    for k in range(self.n_clusters):
                        mask_c = labels == k
                        if mask_c.any():
                            clusters[k] = np.average(
                                x[mask_c], axis=0, weights=sample_weight[mask_c]
                            )
                        else:
                            index = self._rng.integers(0, n_samples)
                            clusters[k] = x[index]

                    distance = pairwise_distances(x, clusters, metric="euclidean")
                    distance_nearest = distance.min(axis=1)
                    inertia = (sample_weight * distance_nearest**2).sum()

                    cur_iter = self.IterFit(inertia, clusters, labels, j + 1)

                    scope_logger.debug(f"Iteration: {j} | Inertia: {inertia}")

                    convergence = np.linalg.norm(clusters - clusters_old) < self.tol
                    if convergence:
                        scope_logger.info(
                            f"Converged at iteration {j}: strict convergence."
                        )
                        break

                if cur_iter.inertia < best_iter.inertia:
                    best_iter = copy.deepcopy(cur_iter)

            scope_logger.info(f"Best inertia: {best_iter.inertia:4f}")

            return (
                best_iter.inertia,
                best_iter.clusters,
                best_iter.labels,
                best_iter.n_iter,
            )

    def _init_kmeans_pp(
        self,
        x: Features,
        sample_weight: Samples1D,
        n_trials: NonNegativeInt | None = None,
    ) -> Float2D:
        """
        Greedy k-means++ algorithm implementation. Analogous to sklearn's.

        Returns:
            clusters: np.ndarray; shape (n_clusters, n_features)
        """
        n_samples, n_features = x.shape

        if n_trials is None:
            n_trials = 2 + int(np.log(self.n_clusters))

        clusters = np.zeros((self.n_clusters, n_features), dtype=np.float64)

        # assign the first cluster
        p_init = sample_weight / sample_weight.sum()
        cluster_index = self._rng.choice(n_samples, p=p_init)
        clusters[0] = x[cluster_index]

        for i in range(1, self.n_clusters):
            best_iter = self.IterInit()
            for _ in range(n_trials):
                # temporary assign a new cluster
                distance = pairwise_distances(x, clusters[:i], metric="euclidean")
                distance_nearest = distance.min(axis=1)
                distance_nearest_square = sample_weight * distance_nearest**2
                # identical points case
                sum_dist = distance_nearest_square.sum()
                if sum_dist == 0:
                    p = np.ones(n_samples) / n_samples
                else:
                    p = distance_nearest_square / sum_dist

                cluster_index = self._rng.choice(n_samples, p=p)
                clusters[i] = x[cluster_index]

                # calculate inertia using all assigned clusters
                distance = pairwise_distances(x, clusters[: i + 1], metric="euclidean")
                distance_nearest = distance.min(axis=1)
                inertia = (sample_weight * distance_nearest**2).sum()
                if inertia < best_iter.inertia:
                    best_iter = self.IterInit(inertia, cluster_index)

            # assign a new cluster based on the lowest inertia
            cluster_index = best_iter.cluster_index
            clusters[i] = x[cluster_index]

        return clusters

    def _init_random(self, x: Features) -> Float2D:
        """
        Returns:
            clusters: np.ndarray; shape (n_clusters, n_features)
        """
        n_samples, n_features = x.shape

        clusters = np.zeros((self.n_clusters, n_features), dtype=np.float64)
        cluster_indices = self._rng.choice(
            np.arange(n_samples), replace=False, size=self.n_clusters
        )
        clusters = x[cluster_indices]

        return clusters

    def _score(
        self, x: Features, y: None = None, sample_weight: Samples1D | None = None
    ) -> float:
        """
        Opposite of the value of x on the K-means objective.

        Returns:
            Opposite of the inertia
        """
        distance = pairwise_distances(x, self.cluster_centers_, metric="euclidean")
        distance_nearest = distance.min(axis=1)
        inertia = (sample_weight * distance_nearest**2).sum()
        return -inertia


class GaussianMixture(BaseClusterer):
    """
    Mixture of Gaussians implementation via EM algorithm.

    Args:
        n_components: the number of mixture components
        covariance_type: the type of covariance parameters to use
            'full': each component has its own general covariance matrix
            'tied': all components share the same general covariance matrix
            'diag': each component has its own diagonal covariance matrix
            'spherical': each component has its own single variance
        tol: the convergence threshold for EM
        reg_covar: regularization added to the diagonal of covariance
        max_iter: the number of EM iterations to perform
        n_init: the number of initializations to perform (the best results are kept)
        init_params: the method used to initialize the weights, the means and the precisions
            'kmeans': responsibilities are initialized using kmeans
            'k-means++': use the k-means++ method to initialize
            'random': responsibilities are initialized randomly
            'random_from_data': initial means are randomly selected data points
        weights_init: the user-provided initial weights; if None, weights are initialized using the 'init_params' method
        means_init: the user-provided initial means; if None, means are initialized using the 'init_params' method
        precisions_init: the user-provided initial precisions (inverse of the covariance matrices); if None, precisions are initialized using the 'init_params' method. The shape depends on 'covariance_type'
        random_state: controls the randomness of the estimator
        verbose: verbosity level
        verbose_interval: number of iteration done before the next info-logging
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
        n_iter: NonNegativeInt | None = None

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
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
        "verbose_interval": [Interval(int, 1, None, "left")],
    }

    def __init__(
        self,
        n_components: PositiveInt = 1,
        covariance_type: Literal["full", "tied", "diag", "spherical"] = "full",
        tol: NonNegativeFloat = 0.001,
        reg_covar: NonNegativeFloat = 1e-06,
        max_iter: PositiveInt = 100,
        n_init: PositiveInt = 1,
        init_params: Literal[
            "kmeans", "k-means++", "random", "random_from_data"
        ] = "kmeans",
        weights_init: Float1D | None = None,
        means_init: Float2D | None = None,
        precisions_init: np.ndarray | None = None,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
        verbose_interval: PositiveInt = 10,
    ):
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

    def _init_fn(
        self, x: Features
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

    def predict(self, x: Features) -> ClusterLabels:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self._predict(x)

    def _predict(self, x: Features) -> ClusterLabels:
        log_joint = self._predict_joint_log_proba(x)
        preds = log_joint.argmax(axis=1)

        return preds

    def predict_proba(self, x: Features) -> Probs2D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self._predict_proba(x)

    def _predict_proba(self, x: Features) -> Probs2D:
        """
        Returns cluster assignment probabilities (soft labels); shape (n_samples, n_clusters)
        """
        log_joint = self._predict_joint_log_proba(x)
        log_marginal = np.logaddexp.reduce(log_joint, axis=1)
        log_posterior = log_joint - log_marginal[:, np.newaxis]
        proba = np.exp(log_posterior)

        return proba

    def _predict_joint_log_proba(self, x: Features) -> Probs2D:
        log_gaussians = self._get_log_gaussian(
            x, self.means_, self.precisions_cholesky_
        )
        eps = 1e-10  # numerical stability
        log_weights = np.log(self.weights_ + eps)
        log_joint = log_gaussians + log_weights[np.newaxis, :]

        return log_joint

    @_validate_params({"n_samples": [Interval(1, None, "left")]})
    def sample(self, n_samples: PositiveInt = 1) -> tuple[Features, ClusterLabels]:
        """
        Generate random samples from the fitted Gaussian distribution.

        Returns:
          x: randomly generated features
          labels: component labels (hard labels); shape (n_samples,)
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

    def fit_predict(self, x: Features, y: None = None) -> ClusterLabels:
        self.fit(x, y)
        return self._predict(x)

    @_validate_params
    def fit(self, x: Features, y: None = None) -> Self:
        x, y, _ = self._validate_data(x, y, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            self._fit(x)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(self, x: Features) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_samples, n_features = x.shape

            best_iter = self.FitIter()
            for i in range(self.n_init):
                time_init_start = time.perf_counter()

                means, weights, covariances, precisions, precisions_cholesky = (
                    self._init_fn(x)
                )

                scope_logger.debug(f"Initialization {i}")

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
                    weights = sample_weights.sum(axis=0) / n_samples
                    means = (sample_weights.T @ x) / sample_weights.sum(axis=0)[
                        :, np.newaxis
                    ]
                    for k in range(self.n_components):
                        x_centered = x - means[k]
                        covariances[k] = (
                            sample_weights[:, k][:, np.newaxis] * x_centered
                        ).T @ x_centered
                        covariances[k] /= sample_weights[:, k].sum()
                        # regularization
                        covariances[k] += (
                            np.eye(n_features, n_features) * self.reg_covar
                        )

                        precisions[k] = np.linalg.inv(covariances[k])
                        precisions_cholesky[k] = np.linalg.cholesky(precisions[k])

                    # convergence check
                    log_likelihood = log_marginal.sum() / n_samples  # per sample
                    lower_bounds.append(log_likelihood)
                    ll_change = log_likelihood - prev_log_ll
                    if ll_change < self.tol:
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

                    if (j + 1) % self.verbose_interval == 0:
                        tab_short = "  "
                        log = f"{tab_short}Iteration: {j + 1} | Duration: {(time_iter_end - time_iter_start):.4f}s | Log-likelihood change {ll_change:.4f}"
                        scope_logger.debug(log)

                    if converged:
                        break

                time_init_end = time.perf_counter()

                log = ""
                if cur_iter.converged:
                    log += "Initialization converged"
                else:
                    log += "Initialization did not converge"
                log += f" | Duration: {(time_init_end - time_init_start):.4f}s | Lower bound: {cur_iter.lower_bound_:.4f}"
                scope_logger.info(log)

                if cur_iter.lower_bound_ > best_iter.lower_bound_:
                    best_iter = copy.deepcopy(cur_iter)

            if not best_iter.converged:
                scope_logger.warning(
                    "Best performing initialization did not converge. Try different init parameters, or increase max_iter, tol, or check for degenerate data."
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
        self, x: Features, means: Float2D, precisions_cholesky: np.ndarray
    ) -> Float2D:
        """
        Logarithmic implementation of Gaussian PDF.

        Returns:
            Per component log-likelihood/densities; shape (n_samples, n_components)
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

    def _score(self, x: Features, y: None = None):
        """
        Compute the per-sample average log-likelihood of the given data x.

        Returns:
            Log-likelihood of x under the Gaussian mixture model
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


class DBSCAN(BaseClusterer):
    """
    Density-Based Spatial Clustering of Applications with Noise (DBSCAN) implementation.
    Adheres to sklearn API (doesn't support 'algorithm', 'leaf_size', 'n_jobs')

    Args:
        eps: The maximum distance between two samples for one to be considered as in the neighborhood of the other. Smaller values generally lead to more clusters.
        min_samples: The number of samples (or total weight) in a neighborhood for a point to be considered as a core point. This includes the point itself. If min_samples is set to a higher value, DBSCAN will find denser clusters, whereas if it is set to a lower value, the found clusters will be more sparse.
        metric: The metric to use when calculating distance between instances in a feature array. If metric is 'precomputed', X is assumed to be a distance matrix and must be square.
        metric_params: Additional keyword arguments for the metric function.
        p: The power of the Minkowski metric to be used to calculate distance between points. If None, then p=2 (equivalent to the Euclidean distance).
        verbose: verbosity level
    """

    _parameter_constraints = {
        "eps": [Interval(float, 0.0, None, "left")],
        "min_samples": [Interval(int, 1, None, "left")],
        "metric": [MetricType],
        "metric_params": [dict, None],
        "p": [Interval(float, 0.0, None, "neither"), None],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        eps: NonNegativeFloat = 0.5,
        min_samples: PositiveInt = 5,
        metric: MetricType = "euclidean",
        metric_params: dict | None = None,
        p: PositiveFloat | None = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose)
        # internally created
        self.core_sample_indices_ = None
        self.components_ = None
        self.labels_ = None
        self.n_features_in_ = None
        self.p_ = None
        # ui
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        self.metric_params = metric_params
        self.p = p

    def fit_predict(
        self, x: Features, y: None = None, sample_weight: Samples1D | None = None
    ) -> ClusterLabels:
        self.fit(x, y, sample_weight)
        return self.labels_

    @_validate_params
    def fit(
        self, x: Features, y: None = None, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            n_samples = x.shape[0]

            if sample_weight is None:
                sample_weight = np.ones(n_samples, dtype=np.float64)

            if self.p is None:
                self.p_ = 2.0
            else:
                self.p_ = self.p

            self._fit(x, y, sample_weight)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(self, x: Features, y: None, sample_weight: Samples1D) -> None:
        n_samples, n_features = x.shape

        if self.metric_params is None:
            metric_params = {"p": self.p_}
        else:
            metric_params = self.metric_params

        distance = pairwise_distances(x, y=None, metric=self.metric, **metric_params)

        self.core_sample_indices_ = []
        self.labels_ = np.full(n_samples, fill_value=-1)  # init all as noise
        cur_cluster = 0

        pbar = tqdm(
            desc="Running DBSCAN...",
            total=n_samples,
            mininterval=0.5,
            disable=self.verbose == VerboseLevel.SILENT,
        )

        visited = np.zeros(n_samples, dtype=bool)
        for i in range(n_samples):
            if visited[i]:
                continue

            visited[i] = True
            pbar.update(1)

            neighbor_mask = distance[i] < self.eps
            if sample_weight[neighbor_mask].sum() < self.min_samples:
                continue

            self.core_sample_indices_.append(i)
            self.labels_[i] = cur_cluster

            # check neighboring points
            eval_queue = deque(np.flatnonzero(neighbor_mask))
            while eval_queue:
                point_idx = eval_queue.popleft()

                if not visited[point_idx]:
                    visited[point_idx] = True
                    pbar.update(1)

                    sub_neighbor_mask = distance[point_idx] < self.eps
                    if sample_weight[sub_neighbor_mask].sum() >= self.min_samples:
                        self.core_sample_indices_.append(point_idx)

                        for neighbor_idx in np.flatnonzero(sub_neighbor_mask):
                            if not visited[neighbor_idx]:
                                eval_queue.append(neighbor_idx)

                # assign cluster only if the point was noisy
                if self.labels_[point_idx] == -1:
                    self.labels_[point_idx] = cur_cluster

            cur_cluster += 1

        pbar.close()

        self.core_sample_indices_ = np.array(
            sorted(self.core_sample_indices_), dtype=np.int64
        )
        if self.core_sample_indices_.size > 0:
            self.components_ = x[self.core_sample_indices_]
        else:
            self.components = np.array([])

        self.n_features_in_ = n_features
