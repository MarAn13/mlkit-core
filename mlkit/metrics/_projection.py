import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import spearmanr

from mlkit.utils._typing import (
    Float2D,
    MetricType,
)
from mlkit.utils._validation import (
    Interval,
    _check_array,
    _check_array_dtype,
    validate_params,
)

from ._pairwise import pairwise_distances


def _check_embeddings(x: ArrayLike, x_emb: ArrayLike) -> tuple[Float2D, Float2D]:
    """Validates feature matrix in input and embedding space."""
    x_arr = _check_array_dtype(_check_array(x, ndim=2), dtype=np.float64)
    x_emb_arr = _check_array_dtype(_check_array(x_emb, ndim=2), dtype=np.float64)

    if len(x_arr) != len(x_emb_arr):
        raise ValueError(
            f"Expected same length for x and x_emb, got {len(x_arr)} and {len(x_emb_arr)} respectively"
        )

    return x_arr, x_emb_arr


@validate_params(
    {"n_neighbors": (Interval(int, 1, None, "left"),), "metric": (MetricType,)}
)
def trustworthiness(
    x: ArrayLike,
    x_emb: ArrayLike,
    n_neighbors: int = 5,
    metric: MetricType = "euclidean",
) -> float:
    """Compute trustworthiness score.

    Indicates to what extent the local structure is retained after dimensionality reduction.
    Penalizes unexpected nearest neighbors in the embedded space in proportion to their rank in the original space.

    Args:
        x: Feature matrix of shape `(n_samples, n_features)`, or precomputed pairwise distances of shape `(n_samples, n_samples)` when `metric="precomputed"`.
        x_emb: Embedded feature matrix of shape `(n_samples, n_components)`.
        n_neighbors: Number of nearest neighbors to consider.
        metric: Distance metric used to compute pairwise distances in the input space.

    Returns:
        Trustworthiness score in range `[0.0, 1.0]`, with `0.0` being the worst and `1.0` being the best.
    """
    x_arr, x_emb_arr = _check_embeddings(x, x_emb)

    if metric == "precomputed":
        if x_arr.shape[0] != x_arr.shape[1]:
            raise ValueError(
                f"Expected square distance matrix for metric='precomputed', got {x_arr.shape} shape"
            )

    n_samples = len(x_arr)

    distances = pairwise_distances(x, metric=metric)
    np.fill_diagonal(distances, np.inf)

    distances_emb = pairwise_distances(x_emb, metric=metric)
    np.fill_diagonal(distances_emb, np.inf)

    penalty = 0.0
    for i in range(n_samples):
        neighbor_emb_indices = np.argpartition(distances_emb[i], n_neighbors)[
            :n_neighbors
        ]
        rank = np.argsort(np.argsort(distances[i])) + 1

        for j in neighbor_emb_indices:
            penalty += max(0, rank[j] - n_neighbors)

    return float(
        1.0
        - 2.0
        / (n_samples * n_neighbors * (2 * n_samples - 3 * n_neighbors - 1))
        * penalty
    )


@validate_params(
    {"n_neighbors": (Interval(int, 1, None, "left"),), "metric": (MetricType,)}
)
def continuity(
    x: ArrayLike,
    x_emb: ArrayLike,
    n_neighbors: int = 5,
    metric: MetricType = "euclidean",
) -> float:
    """Compute continuity score.

    Indicates to what extent original nearest neighbors are preserved in the embedded space.
    Penalizes true nearest neighbors from the input space that are pushed far apart in the embedded space.

    Args:
        x: Feature matrix of shape `(n_samples, n_features)`, or precomputed pairwise distances of shape `(n_samples, n_samples)` when `metric="precomputed"`.
        x_emb: Embedded feature matrix of shape `(n_samples, n_components)`.
        n_neighbors: Number of nearest neighbors to consider.
        metric: Distance metric used to compute pairwise distances in the input space.

    Returns:
        Continuity score in range `[0.0, 1.0]`, with `0.0` being the worst and `1.0` being the best.

    References:
        Zhang, Y., Shang, Q., & Zhang, G. (2021). pyDRMetrics - a python toolkit for dimensionality reduction quality assessment. Heliyon, 7(2), e06199. PubMed Central. https://pmc.ncbi.nlm.nih.gov/articles/PMC7887408/#sec3
    """
    x_arr, x_emb_arr = _check_embeddings(x, x_emb)

    if metric == "precomputed":
        if x_arr.shape[0] != x_arr.shape[1]:
            raise ValueError(
                f"Expected square distance matrix for metric='precomputed', got {x_arr.shape} shape"
            )

    n_samples = len(x_arr)

    distances = pairwise_distances(x_arr, metric=metric)
    np.fill_diagonal(distances, np.inf)

    distances_emb = pairwise_distances(x_emb_arr, metric="euclidean")
    np.fill_diagonal(distances_emb, np.inf)

    penalty = 0.0
    for i in range(n_samples):
        neighbor_indices = np.argpartition(distances[i], n_neighbors)[:n_neighbors]
        rank_emb = np.argsort(np.argsort(distances_emb[i])) + 1

        for j in neighbor_indices:
            penalty += max(0, rank_emb[j] - n_neighbors)

    return float(
        1.0
        - 2.0
        / (n_samples * n_neighbors * (2 * n_samples - 3 * n_neighbors - 1))
        * penalty
    )


@validate_params({"metric": (MetricType,), "scale": (bool,)})
def stress(
    x: ArrayLike,
    x_emb: ArrayLike,
    metric: MetricType = "euclidean",
    scale: bool = True,
) -> float:
    """Compute Kruskal's Stress-1 metric with optional scale normalization.

    Measures how well pairwise distances between samples are preserved after compressing high-dimensional data into a lower-dimensional space.

    Interpretation of results (when `scale=True`):
        - `0.00`: Perfect fit
        - `< 0.05`: Excellent layout quality
        - `0.05 - 0.10`: Good layout quality
        - `> 0.20`: Poor or misleading layout quality

    Args:
        x: Feature matrix of shape `(n_samples, n_features)`, or precomputed pairwise distances of shape `(n_samples, n_samples)` when `metric="precomputed"`.
        x_emb: Embedded feature matrix of shape `(n_samples, n_components)`.
        metric: Distance metric used to compute pairwise distances in the input space.
        scale: Whether to apply optimal linear scale normalization before computing stress.

    Returns:
        Normalized stress score in range `[0.0, 1.0]` when `scale=True` (or `[0.0, inf)` when `scale=False`), with `0.0` being the best.

    References:
        djmw. (2023, August 1). Dissimilarity: To configuration (Kruskal)... Hum.Uva.Nl. https://www.fon.hum.uva.nl/praat/manual/Dissimilarity__To_Configuration__kruskal____.html
    """
    x_arr, x_emb_arr = _check_embeddings(x, x_emb)

    if metric == "precomputed":
        if x_arr.shape[0] != x_arr.shape[1]:
            raise ValueError(
                f"Expected square distance matrix for metric='precomputed', got {x_arr.shape} shape"
            )

    distance = pairwise_distances(x_arr, metric=metric)
    distance_emb = pairwise_distances(x_emb_arr, metric="euclidean")

    triu_idx = np.triu_indices_from(distance, k=1)
    d_high = distance[triu_idx]
    d_low = distance_emb[triu_idx]

    denominator = np.sum(d_high**2)
    if denominator == 0.0:
        return 0.0

    # calculate the optimal scaling factor
    if scale:
        denominator_c = np.sum(d_low**2)
        if denominator_c == 0.0:
            return 1.0

        c = np.sum(d_high * d_low) / denominator_c
        d_low = c * d_low

    numerator = np.sum((d_high - d_low) ** 2)

    return np.sqrt(numerator / denominator)


@validate_params({"metric": (MetricType,)})
def shepard_correlation(
    x: ArrayLike,
    x_emb: ArrayLike,
    metric: MetricType = "euclidean",
) -> float:
    """Compute Shepard correlation score.

    Calculates the Spearman rank correlation between pairwise distances (Shepard correlation) in the input and embedded spaces.
    Measures how well the monotonic ordering of pairwise distances is preserved after dimensionality reduction.

    Args:
        x: Feature matrix of shape `(n_samples, n_features)`, or precomputed pairwise distances of shape `(n_samples, n_samples)` when `metric="precomputed"`.
        x_emb: Embedded feature matrix of shape `(n_samples, n_components)`.
        metric: Distance metric used to compute pairwise distances in the input space.

    Returns:
        Shepard correlation score in range `[-1.0, 1.0]`, with `1.0` indicating perfect monotonic preservation.
    """
    x_arr, x_emb_arr = _check_embeddings(x, x_emb)

    if metric == "precomputed":
        if x_arr.shape[0] != x_arr.shape[1]:
            raise ValueError(
                f"Expected square distance matrix for metric='precomputed', got {x_arr.shape} shape"
            )

    distances = pairwise_distances(x_arr, metric=metric)
    distances_emb = pairwise_distances(x_emb_arr, metric="euclidean")

    triu_idx = np.triu_indices_from(distances, k=1)
    d_high = distances[triu_idx]
    d_low = distances_emb[triu_idx]

    corr, _ = spearmanr(d_high, d_low)
    return float(corr)


@validate_params(
    {
        "n_neighbors": (Interval(int, 1, None, "left"),),
        "metric": (MetricType,),
        "scale": (bool,),
        "digits": (Interval(int, 0, None, "left"),),
    }
)
def projection_report(
    x: ArrayLike,
    x_emb: ArrayLike,
    *,
    n_neighbors: int = 5,
    metric: MetricType = "euclidean",
    scale: bool = True,
    digits: int = 2,
) -> str:
    """Build a text report showing the main dimensionality reduction quality metrics.

    Args:
        x: Feature matrix of shape `(n_samples, n_features)`, or precomputed pairwise distances of shape `(n_samples, n_samples)` when `metric="precomputed"`.
        x_emb: Embedded feature matrix of shape `(n_samples, n_components)`.
        n_neighbors: Number of nearest neighbors used for `trustworthiness` and `continuity`.
        metric: Distance metric used to compute pairwise distances in the input space.
        scale: Whether to apply optimal linear scale normalization when computing `stress`.
        digits: Number of digits for formatting output floating point values.

    Returns:
        Text summary of local neighborhood preservation (`trustworthiness`, `continuity`) and global distance preservation (`stress`, `shepard correlation`) metrics alongside sample support.
    """
    x_arr, x_emb_arr = _check_embeddings(x, x_emb)

    if metric == "precomputed":
        if x_arr.shape[0] != x_arr.shape[1]:
            raise ValueError(
                f"Expected square distance matrix for metric='precomputed', got {x_arr.shape} shape"
            )

    n_samples = len(x_arr)

    summary_metrics = [
        (
            "trustworthiness",
            trustworthiness(x_arr, x_emb_arr, n_neighbors=n_neighbors, metric=metric),
        ),
        (
            "continuity",
            continuity(x_arr, x_emb_arr, n_neighbors=n_neighbors, metric=metric),
        ),
        (
            "stress",
            stress(x_arr, x_emb_arr, metric=metric, scale=scale),
        ),
        (
            "shepard correlation",
            shepard_correlation(x_arr, x_emb_arr, metric=metric),
        ),
    ]

    headers = ["score", "support"]
    row_labels = [name for name, _ in summary_metrics]

    name_width = max(len(label) for label in row_labels)
    col_width = max(max(len(h) for h in headers), digits + 3, len(str(n_samples))) + 2

    def _fmt_metric_row(name: str, score: float) -> str:
        return (
            f"{name:>{name_width}}"
            f"{score:>{col_width}.{digits}f}"
            f"{n_samples:>{col_width}}"
        )

    lines = [
        f"{'':>{name_width}}" + "".join(f"{h:>{col_width}}" for h in headers),
        "",
        *[_fmt_metric_row(name, score) for name, score in summary_metrics],
    ]

    return "\n".join(lines) + "\n"
