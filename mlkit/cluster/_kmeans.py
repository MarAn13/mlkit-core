import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from mlkit.base import BaseClusterer
from mlkit.metrics import pairwise_distances
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval


class KMeans(BaseClusterer):
    """K-means implementation.

    Args:
        n_clusters: The number of clusters to form.
        init: Method for initialization.
        n_init: The number of times the k-means algorithm is run with different centroid seeds.
        max_iter: The maximum number of iterations of the k-means algorithm for a single run.
        tol: Relative tolerance with regards to Frobenius norm of the difference in the cluster centers of two consecutive iterations to declare convergence.
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.
    """

    @dataclass(slots=True, frozen=True)
    class IterFit:
        inertia: float = np.inf
        clusters: Float2D | None = None
        labels: Int1D | None = None
        n_iter: int | None = None

    @dataclass(slots=True, frozen=True)
    class IterInit:
        inertia: float = np.inf
        cluster_index: int | None = None

    _parameter_constraints = {
        "n_clusters": [Interval(int, 1, None, "left")],
        "init": ["k-means++", "random", Callable, np.ndarray],
        "n_init": ["auto", Interval(int, 1, None, "left")],
        "max_iter": [Interval(int, 1, None, "left")],
        "tol": [Interval(float, 0.0, None, "neither")],
        "random_state": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        n_clusters: int = 8,
        init: Literal["k-means++", "random"] | Callable | np.ndarray = "k-means++",
        n_init: Literal["auto"] | int = "auto",
        max_iter: int = 300,
        tol: float = 0.0001,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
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
        self.verbose = verbose
        self.random_state = random_state

    def fit_predict(
        self, x: ArrayLike, y: None = None, sample_weight: ArrayLike | None = None
    ) -> Int1D:
        self.fit(x, y, sample_weight)
        return self.predict(x)

    def predict(self, x: ArrayLike) -> Int1D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self._predict(x)

    def _predict(self, x: Float2D) -> Int1D:
        """
        Returns:
            labels: Indices of clusters assigned; shape (n_samples,).
        """
        distance = pairwise_distances(x, self.cluster_centers_, metric="euclidean")
        labels = np.argmin(distance, axis=1)
        return labels

    def transform(self, x: ArrayLike) -> Float2D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self._transform(x)

    def _transform(self, x: Float2D) -> Float2D:
        """
        Returns:
            distance: Euclidean distance.
        """
        distance = pairwise_distances(x, self.cluster_centers_, metric="euclidean")
        return distance

    def fit_transform(
        self, x: ArrayLike, y: None = None, sample_weight: ArrayLike | None = None
    ) -> Float2D:
        self.fit(x, y, sample_weight)
        return self._transform(x)

    def _fit(self, x: Float2D, sample_weight: Float1D) -> None:
        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
            n_samples, n_features = x.shape

            # center data (numerical stability) with weighting
            x_mean = np.average(x, axis=0, weights=sample_weight)
            x_centered = x - x_mean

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
                    msg = f"Expected 'k-means++', 'random', 'np.ndarray' or callable, got {self.init}"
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

            # run k-means
            best_iter = self.IterFit()
            for i in range(self._n_init):
                clusters, labels = (
                    np.zeros((self.n_clusters, n_features), dtype=np.float64),
                    np.zeros((n_samples), dtype=np.int64),
                )

                clusters = self._init_fn(x_centered)

                scope_logger.info(f"Initialization {i} complete.")

                # run iteration (lloyd)
                for j in range(self.max_iter):
                    # compute distance for each centroid
                    # pick centroid for each sample based on the least distance
                    distance = pairwise_distances(
                        x_centered, clusters, metric="euclidean"
                    )
                    labels = np.argmin(distance, axis=1)

                    # recalculate clusters
                    clusters_old = copy.deepcopy(clusters)
                    for k in range(self.n_clusters):
                        mask_c = labels == k
                        if mask_c.any():
                            clusters[k] = np.average(
                                x_centered[mask_c],
                                axis=0,
                                weights=sample_weight[mask_c],
                            )
                        else:
                            index = self._rng.integers(0, n_samples)
                            clusters[k] = x_centered[index]

                    distance = pairwise_distances(
                        x_centered, clusters, metric="euclidean"
                    )
                    distance_nearest = distance.min(axis=1)
                    inertia = (sample_weight * distance_nearest**2).sum()

                    cur_iter = self.IterFit(inertia, clusters, labels, j + 1)

                    scope_logger.debug(f"Iteration: {j} | Inertia: {inertia}")

                    convergence = np.linalg.norm(clusters - clusters_old) < self.tol
                    if convergence:
                        scope_logger.info(
                            f"Converged at iteration {j}: strict convergence"
                        )
                        break

                if cur_iter.inertia < best_iter.inertia:
                    best_iter = copy.deepcopy(cur_iter)

            scope_logger.info(f"Best inertia: {best_iter.inertia:4f}")

            self.cluster_centers_ = best_iter.clusters + x_mean
            self.labels_ = best_iter.labels
            self.inertia_ = best_iter.inertia
            self.n_iter_ = best_iter.n_iter

    def _init_kmeans_pp(
        self,
        x: Float2D,
        sample_weight: Float1D,
        n_trials: int | None = None,
    ) -> Float2D:
        """Greedy k-means++ algorithm implementation. Analogous to sklearn's.

        Returns:
            clusters: `np.ndarray`; shape (n_clusters, n_features).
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

    def _init_random(self, x: Float2D) -> Float2D:
        """
        Returns:
            clusters: `np.ndarray`; shape (n_clusters, n_features).
        """
        n_samples, n_features = x.shape

        clusters = np.zeros((self.n_clusters, n_features), dtype=np.float64)
        cluster_indices = self._rng.choice(
            np.arange(n_samples), replace=False, size=self.n_clusters
        )
        clusters = x[cluster_indices]

        return clusters

    def _score(
        self, x: Float2D, y: None = None, sample_weight: Float1D | None = None
    ) -> float:
        """Opposite of the value of `x` on the K-means objective.

        Returns:
            Opposite of the inertia.
        """
        distance = pairwise_distances(x, self.cluster_centers_, metric="euclidean")
        distance_nearest = distance.min(axis=1)
        inertia = (sample_weight * distance_nearest**2).sum()
        return -inertia
