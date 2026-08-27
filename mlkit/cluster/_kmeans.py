import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Self

import numpy as np

from mlkit.base import BaseClusterer
from mlkit.metrics import pairwise_distances
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._typing import (
    ClusterLabels,
    Features,
    Float2D,
    Int1D,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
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
