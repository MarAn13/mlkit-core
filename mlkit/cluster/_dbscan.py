from collections import deque
from typing import Self

import numpy as np
from tqdm.auto import tqdm

from mlkit.base import BaseClusterer
from mlkit.metrics import pairwise_distances
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._typing import (
    ClusterLabels,
    Features,
    MetricType,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    Samples1D,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval, _validate_params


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
