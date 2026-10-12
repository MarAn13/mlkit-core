import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, Literal

import numpy as np
from numpy.typing import ArrayLike

from mlkit.base import BaseClusterer
from mlkit.metrics import pairwise_distances
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._ops import safe_divide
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
        n_clusters: The number of clusters to form as well as the number of centroids to generate.
        init: Method for initialization.
            - `"k-means++"`: Selects initial cluster centroids using sampling based on an empirical probability distribution of the points contribution to the overall inertia. It differs from the vanilla k-means++ by making several trials at each sampling step and choosing the best centroid among them.
            - `"random"`: Choose `n_clusters` observations (rows) at random from data for the initial centroids.
            - If an array is passed, it should be of shape `(n_clusters, n_features)` and gives the initial centers.
            - If a callable is passed, it should take arguments `x`, `n_clusters`, `sample_weight` and `random_state` and return an initialization.
        n_init: The number of times the k-means algorithm is run with different centroid seeds. When `n_init="auto"`, the number of runs depends on the value of init: `10` if using `init="random"` or init is a callable; `1` if using `init="k-means++"` or init is an array-like.
        max_iter: The maximum number of iterations of the k-means algorithm for a single run.
        tol: Relative tolerance with regards to Frobenius norm of the difference in the cluster centers of two consecutive iterations to declare convergence.
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.

    Attributes:
        cluster_centers_: Coordinates of cluster centers. If the algorithm stops before fully converging (see `tol` and `max_iter`), these will not be consistent with `labels_`. Has shape `(n_clusters, n_features)`.
        labels_: Labels of each point of shape `(n_samples,)`.
        inertia_: Sum of squared distances of samples to their closest cluster center, weighted by the sample weights if provided.
        n_iter_: Number of iterations run.
        _init_fn: Function to initialize clusters with. Must accept centered `x` and return clusters of shape `(n_clusters, n_features)`.
    """

    @dataclass(slots=True, frozen=True)
    class IterFit:
        inertia: float
        clusters: Float2D
        labels: Int1D
        n_iter: int

        @classmethod
        def make_empty(cls):
            empty_2d = np.empty((0, 0))
            empty_1d_int = np.empty(0, dtype=np.int64)
            return cls(inertia=np.inf, clusters=empty_2d, labels=empty_1d_int, n_iter=0)

    _parameter_constraints: ClassVar[dict] = {
        "n_clusters": (Interval(int, 1, None, "left"),),
        "init": ("k-means++", "random", Callable, Float2D),
        "n_init": ("auto", Interval(int, 1, None, "left"),),
        "max_iter": (Interval(int, 1, None, "left"),),
        "tol": (Interval(float, 0.0, None, "neither"),),
        "random_state": (RandomStateType,),
        "verbose": (VerboseType,),
    }

    cluster_centers_: Float2D
    labels_: Int1D
    inertia_: float
    n_iter_: int
    _init_fn: Callable

    def __init__(
        self,
        n_clusters: int = 8,
        init: Literal["k-means++", "random"] | Callable | Float2D = "k-means++",
        n_init: Literal["auto"] | int = "auto",
        max_iter: int = 300,
        tol: float = 0.0001,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        super().__init__(random_state=random_state, verbose=verbose)

        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.verbose = verbose

    def _fit(self, x: Float2D, sample_weight: Float1D) -> None:
        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
            n_samples, n_features = x.shape

            if self.n_clusters > n_samples:
                raise ValueError(
                    f"n_clusters={self.n_clusters} cannot be greater than the number of samples (n_samples={n_samples})"
                )

            # center data (numerical stability) with weighting
            x_mean = np.average(x, axis=0, weights=sample_weight)
            x_centered = x - x_mean

            match self.init:
                case "k-means++":
                    self._init_fn = lambda x, n_clusters, sample_weight, random_state: (
                        init_kmeans_pp(
                            x=x,
                            n_clusters=n_clusters,
                            sample_weight=sample_weight,
                            random_state=random_state,
                        )
                    )
                case "random":
                    self._init_fn = lambda x, n_clusters, sample_weight, random_state: (
                        init_random(
                            x=x,
                            n_clusters=n_clusters,
                            sample_weight=sample_weight,
                            random_state=random_state,
                        )
                    )
                case _ as init_arr if (
                    hasattr(init_arr, "ndim")
                    and init_arr.ndim == 2
                    and init_arr.shape
                    == (
                        self.n_clusters,
                        n_features,
                    )
                    and np.issubdtype(init_arr.dtype, np.floating)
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
                    msg = f"Expected 'auto' or int, got {self.n_init}"
                    raise ValueError(msg)

            # run k-means
            best_iter = self.IterFit.make_empty()
            for i in range(self._n_init):
                clusters, labels = (
                    np.zeros((self.n_clusters, n_features), dtype=np.float64),
                    np.zeros(n_samples, dtype=np.int64),
                )

                clusters = self._init_fn(
                    x_centered, self.n_clusters, sample_weight, self._rng
                )

                scope_logger.info(f"Initialization {i} complete.")

                convergence = False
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

                    scope_logger.debug(f"Iteration: {j} | Inertia: {inertia:.4f}")

                    convergence = np.linalg.norm(clusters - clusters_old) < self.tol
                    if convergence:
                        scope_logger.debug(
                            f"Converged at iteration {j}: strict convergence"
                        )
                        break

                if not convergence:
                    scope_logger.debug(
                        "Convergence not reached within the iteration limit"
                    )

                if inertia < best_iter.inertia:
                    best_iter = self.IterFit(inertia, clusters, labels, j + 1)

            scope_logger.info(f"Best inertia: {best_iter.inertia:4f}")

            self.cluster_centers_ = best_iter.clusters + x_mean
            self.labels_ = best_iter.labels
            self.inertia_ = best_iter.inertia
            self.n_iter_ = best_iter.n_iter

    def fit_predict(
        self, x: ArrayLike, y: None = None, sample_weight: ArrayLike | None = None
    ) -> Int1D:
        self.fit(x, y, sample_weight)
        return self.predict(x)

    def predict(self, x: ArrayLike) -> Int1D:
        """Predict the cluster labels for the data.

        Returns:
            Labels of shape `(n_samples,)`.
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x)

        return self._predict(x_arr)

    def _predict(self, x: Float2D) -> Int1D:
        distance = pairwise_distances(x, self.cluster_centers_, metric="euclidean")
        labels = np.argmin(distance, axis=1)
        return labels

    def transform(self, x: ArrayLike) -> Float2D:
        """Transform `x` to a cluster-distance space.

        In the new space, each dimension is the distance (Euclidean) to the cluster centers.
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x)

        return self._transform(x_arr)

    def _transform(self, x: Float2D) -> Float2D:
        distance = pairwise_distances(x, self.cluster_centers_, metric="euclidean")
        return distance

    def fit_transform(
        self, x: ArrayLike, y: None = None, sample_weight: ArrayLike | None = None
    ) -> Float2D:
        self.fit(x, y, sample_weight)
        return self.transform(x)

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


def init_kmeans_pp(
    x: Float2D,
    n_clusters: int,
    sample_weight: Float1D | None = None,
    n_trials: int | None = None,
    random_state: RandomStateType = None,
) -> Float2D:
    """Greedy k-means++ implementation.

    Args:
        x: Features of shape `(n_samples, n_features)`.
        n_clusters: The number of centroids to initialize.
        sample_weight: Weights for each individual sample of shape `(n_samples,)`.
        n_trials: The number of candidates to try at each cluster assignment.
        random_state: Determines random number generation for centroid initialization.

    Returns:
        Assigned clusters of shape `(n_clusters, n_features)`.
    """
    n_samples, n_features = x.shape

    _rng = np.random.default_rng(random_state)

    if sample_weight is None:
        sample_weight = np.ones(n_samples, dtype=np.float64)

    if n_trials is None:
        n_trials = 2 + int(np.log(n_clusters))

    clusters = np.empty((n_clusters, n_features), dtype=np.float64)

    # assign the first cluster
    p_init = safe_divide(sample_weight, sample_weight.sum())
    cluster_index = _rng.choice(n_samples, p=p_init)
    clusters[0] = x[cluster_index]

    # compute the geometric distance from samples to the initial cluster
    distance = pairwise_distances(x, clusters[:1], metric="euclidean").ravel()
    distance_nearest_sq = distance**2

    for i in range(1, n_clusters):
        # compute weighted squared distances
        weighted_distance_sq = sample_weight * distance_nearest_sq

        sum_dist = weighted_distance_sq.sum()
        if sum_dist == 0:
            # identical points case
            p = np.ones(n_samples) / n_samples
        else:
            p = weighted_distance_sq / sum_dist

        candidates_indices = _rng.choice(n_samples, p=p, size=n_trials)
        # compute the geometric distance from samples to candidates
        candidates_distance = pairwise_distances(
            x, x[candidates_indices], metric="euclidean"
        )
        candidates_distance_sq = candidates_distance**2

        best_idx = -1
        best_inertia = np.inf
        for j, candidate_index in enumerate(candidates_indices):
            # compute the closest geometric distance from samples to the closest cluster
            new_distance_nearest_sq = np.minimum(
                distance_nearest_sq, candidates_distance_sq[:, j]
            )

            inertia = (sample_weight * new_distance_nearest_sq).sum()
            if inertia < best_inertia:
                best_idx = candidate_index
                best_inertia = inertia
                best_distance_nearest_sq = new_distance_nearest_sq

        # assign a new cluster based on the lowest inertia
        clusters[i] = x[best_idx]
        distance_nearest_sq = best_distance_nearest_sq

    return clusters


def init_random(
    x: Float2D,
    n_clusters: int,
    sample_weight: Float1D | None = None,
    random_state: RandomStateType = None,
) -> Float2D:
    """Random initialization for cluster centers.

    Args:
        x: Features of shape `(n_samples, n_features)`.
        n_clusters: The number of centroids to initialize.
        sample_weight: Weights for each individual sample of shape `(n_samples,)`.
        random_state: Determines random number generation for centroid initialization.

    Returns:
        Assigned clusters of shape `(n_clusters, n_features)`.
    """
    n_samples = x.shape[0]

    _rng = np.random.default_rng(random_state)

    if sample_weight is None:
        sample_weight = np.ones(n_samples, dtype=np.float64)

    p = safe_divide(sample_weight, sample_weight.sum())
    cluster_indices = _rng.choice(n_samples, p=p, replace=False, size=n_clusters)
    clusters = x[cluster_indices]

    return clusters
