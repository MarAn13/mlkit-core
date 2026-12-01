from collections import deque
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike
from tqdm.auto import tqdm

from mlkit.base import BaseClusterer, _VerboseMixin
from mlkit.metrics import pairwise_distances
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    MetricType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval


class DBSCAN(BaseClusterer, _VerboseMixin):
    """Density-Based Spatial Clustering of Applications with Noise (DBSCAN) implementation.

    Args:
        eps: The maximum distance between two samples for one to be considered as in the neighborhood of the other. Smaller values generally lead to more clusters.
        min_samples: The number of samples (or total weight) in a neighborhood for a point to be considered as a core point. This includes the point itself. If `min_samples` is set to a higher value, DBSCAN will find denser clusters, whereas if it is set to a lower value, the found clusters will be more sparse.
        metric: The metric to use when calculating distance between instances in a feature array. If metric is `"precomputed"`, `x` is assumed to be a distance matrix and must be square.
        metric_params: Additional keyword arguments for the metric function.
        p: The power of the Minkowski metric to be used to calculate distance between points. If `None`, then `p=2` (equivalent to the Euclidean distance).
        verbose: Verbosity level.

    Attributes:
        core_sample_indices_: Indices of the core points of shape `(n_core_samples,)`.
        components_: Core samples found by the algorithm of shape `(n_core_samples, n_features)`.
        labels_: Cluster labels for each point in the dataset of shape `(n_samples,)`. Noisy samples are given the label `-1`.
        p_: The effective power of the Minkowski metric.
    """

    _parameter_constraints: ClassVar[dict] = {
        "eps": (Interval(float, 0.0, None, "left"),),
        "min_samples": (Interval(int, 1, None, "left"),),
        "metric": (MetricType,),
        "metric_params": (dict, None),
        "p": (Interval(float, 0.0, None, "neither"), None),
        "verbose": (VerboseType,),
    }

    core_sample_indices_: Int1D
    components_: Float2D
    labels_: Int1D
    p_: float

    def __init__(
        self,
        eps: float = 0.5,
        min_samples: int = 5,
        metric: MetricType = "euclidean",
        metric_params: dict | None = None,
        p: float | None = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        super().__init__()

        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        self.metric_params = metric_params
        self.p = p
        self.verbose = verbose

    def _fit(self, x: Float2D, sample_weight: Float1D) -> None:
        n_samples = x.shape[0]

        if self.p is None:
            self.p_ = 2.0
        else:
            self.p_ = self.p

        if self.metric_params is None:
            metric_params = {"p": self.p_}
        else:
            metric_params = self.metric_params

        # run the DBSCAN algorithm

        distance = pairwise_distances(x, y=None, metric=self.metric, **metric_params)

        self.core_sample_indices_ = []
        # init all points as noise
        self.labels_ = np.full(n_samples, fill_value=-1, dtype=np.int64)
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

    def fit_predict(
        self, x: ArrayLike, y: None = None, sample_weight: ArrayLike | None = None
    ) -> Int1D:
        self.fit(x, y, sample_weight)
        return self.labels_
