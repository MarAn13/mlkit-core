import logging

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from mlkit.utils._typing import (
    Features,
    MetricType,
    NonNegativeFloat,
    PositiveInt,
    ProjectedFeatures,
)

from ._pairwise import pairwise_distances

logger = logging.getLogger(__name__)


def trustworthiness(
    x: Features,
    x_emb: ProjectedFeatures,
    n_neighbors: PositiveInt = 5,
    metric: MetricType = "euclidean",
) -> NonNegativeFloat:
    """
    Indicate to what extent the local structure is retained.
    The trustworthiness is within [0, 1].

    Source: https://scikit-learn.org/stable/modules/generated/sklearn.manifold.trustworthiness.html

    Args:
        x: features; shape (n_samples, n_features)
        x_emb: projected features; shape (n_samples, n_components)
        n_neighbors: nearest neighbors
        metric: the distance metric to apply
    """
    n_samples = x.shape[0]

    distance = pairwise_distances(x, metric=metric)
    np.fill_diagonal(distance, np.inf)
    distance_emb = pairwise_distances(x_emb, metric=metric)
    np.fill_diagonal(distance_emb, np.inf)

    penalty = 0.0
    for i in range(n_samples):
        neighbor_emb_indices = np.argpartition(distance_emb[i], n_neighbors)[
            :n_neighbors
        ]
        rank = np.argsort(np.argsort(distance[i])) + 1

        for j in neighbor_emb_indices:
            penalty += max(0, rank[j] - n_neighbors)

    return float(
        1.0
        - 2.0
        / (n_samples * n_neighbors * (2 * n_samples - 3 * n_neighbors - 1))
        * penalty
    )


def continuity(
    x: Features,
    x_emb: ProjectedFeatures,
    n_neighbors: PositiveInt = 5,
    metric: MetricType = "euclidean",
) -> NonNegativeFloat:
    """
    Measures how well original high-dimensional neighbors are retained in the
    low-dimensional space, penalizing instances where true neighbors are separated.
    The continuity is within [0, 1].

    Source: https://pmc.ncbi.nlm.nih.gov/articles/PMC7887408/#sec3

    Args:
        x: features; shape (n_samples, n_features)
        x_emb: projected features; shape (n_samples, n_components)
        n_neighbors: nearest neighbors
        metric: the distance metric to apply
    """
    n_samples = x.shape[0]

    distance = pairwise_distances(x, metric=metric)
    distance_emb = pairwise_distances(x_emb, metric=metric)

    penalty = 0.0
    for i in range(n_samples):
        neighbor_indices = np.argpartition(distance[i], n_neighbors + 1)[
            : n_neighbors + 1
        ]
        neighbor_indices = neighbor_indices[neighbor_indices != i]
        i_emb_sort_indices = np.argsort(distance_emb[i])
        neighbor_emb_indices = i_emb_sort_indices[1 : n_neighbors + 1]
        rank_emb = np.argsort(i_emb_sort_indices) + 1

        lost_neighbor_mask = ~np.isin(neighbor_indices, neighbor_emb_indices)

        for j in neighbor_indices[lost_neighbor_mask]:
            penalty += rank_emb[j] - n_neighbors

    return float(
        1.0
        - 2.0
        / (n_samples * n_neighbors * (2 * n_samples - 3 * n_neighbors - 1))
        * penalty
    )


def stress(
    x: Features,
    x_emb: ProjectedFeatures,
    metric: MetricType = "euclidean",
    scale: bool = True,
) -> NonNegativeFloat:
    """
    Kruskal's Stress-1 metric with optional scale normalization.

    Stress measures how well pairwise distances between objects are preserved
    after compressing high-dimensional data into a lower-dimensional space.

    Source: https://www.fon.hum.uva.nl/praat/manual/Dissimilarity__To_Configuration__kruskal____.html

    Interpretation of results (when scale=True):
        - 0.00: Perfect fit
        - < 0.05: Excellent layout quality
        - 0.05 - 0.10: Good layout quality
        - > 0.20: Poor/misleading layout quality

    Args:
        x: features; shape (n_samples, n_features)
        x_emb: projected features; shape (n_samples, n_components)
        metric: the distance metric to apply
        scale: whether to apply scaling or not
    """
    distance = pairwise_distances(x, metric=metric)
    distance_emb = pairwise_distances(x_emb, metric=metric)

    mask_factor = np.triu(np.ones_like(distance, dtype=bool), k=1)
    d_high = distance[mask_factor]
    d_low = distance_emb[mask_factor]

    # calculate the optimal scaling factor
    if scale:
        denominator_c = np.sum(d_low**2)
        if denominator_c == 0.0:
            return 0.0

        c = np.sum(d_high * d_low) / denominator_c
        d_low = c * d_low

    numerator = np.sum((d_high - d_low) ** 2)
    denominator = np.sum(d_high**2)

    if denominator == 0.0:
        return 0.0

    return np.sqrt(numerator / denominator)


def shepard_correlation(
    x: Features,
    x_emb: ProjectedFeatures,
    metric: MetricType = "euclidean",
) -> float:
    """
    Calculates the Spearman rank correlation between pairwise distances (Shepard correlation).
    The correlation is within [-1, 1], where 1 means perfect monotonic preservation.

    Args:
        x: features; shape (n_samples, n_features)
        x_emb: projected features; shape (n_samples, n_components)
        metric: the distance metric to apply to the original space
    """
    d_high = pairwise_distances(x, metric=metric)
    d_low = pairwise_distances(x_emb, metric="euclidean")

    mask = np.triu(np.ones_like(d_high, dtype=bool), k=1)
    corr, _ = spearmanr(d_high[mask], d_low[mask])

    return float(corr)


def _get_projection_metrics(
    x1: Features,
    x2: ProjectedFeatures,
    metric: MetricType = "euclidean",
) -> tuple[float, float, float, float]:
    return (
        trustworthiness(x1, x2, metric=metric),
        continuity(x1, x2, metric=metric),
        stress(x1, x2, metric=metric),
        shepard_correlation(x1, x2, metric=metric),
    )


def projection_report(
    x1: Features,
    x2: ProjectedFeatures,
    metric: MetricType = "euclidean",
    return_dataframe: bool = False,
) -> pd.DataFrame | str:
    _trustworthiness, _continuity, _stress, _shep_corr = _get_projection_metrics(
        x1, x2, metric
    )

    metrics = {
        "Trustworthiness": _trustworthiness,
        "Continuity": _continuity,
        "Stress": _stress,
        "Shepard Correlation": _shep_corr,
    }
    if return_dataframe:
        return pd.DataFrame.from_dict(metrics, orient="index", columns=["Value"])

    fmt_name = max([len(m_name) for m_name in metrics.keys()])
    fmt_val, fmt_prec = 8, 4
    report = ""
    for metric_name, metric_val in metrics.items():
        report += f"{metric_name:>{fmt_name}}:{metric_val:>{fmt_val}.{fmt_prec}f}\n"
    return report
