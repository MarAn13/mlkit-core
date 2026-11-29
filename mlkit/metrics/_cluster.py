import math

import numpy as np
from numpy.typing import ArrayLike

from mlkit.utils._ops import dijkstra, safe_divide
from mlkit.utils._typing import (
    ClusterLabels1D,
    ClusterLabelsLike,
    Int2D,
    MetricType,
)
from mlkit.utils._validation import (
    Interval,
    _check_array,
    _check_array_dtype,
    _check_cluster_labels,
    validate_params,
)

from ._pairwise import pairwise_distances


def _check_cluster_targets(
    labels_true: ClusterLabelsLike, labels_pred: ClusterLabelsLike
) -> tuple[ClusterLabels1D, ClusterLabels1D]:
    """Validates and aligns ground-truth and predicted classification targets."""
    labels_true_arr = _check_cluster_labels(labels_true)
    labels_pred_arr = _check_cluster_labels(labels_pred)

    if len(labels_true_arr) != len(labels_pred_arr):
        raise ValueError(
            f"Expected same length for labels_true and labels_pred, got {len(labels_true_arr)} and {len(labels_pred_arr)} respectively"
        )

    return labels_true_arr, labels_pred_arr


def contingency_table(
    labels_true: ClusterLabelsLike, labels_pred: ClusterLabelsLike
) -> Int2D:
    """Build a contingency table describing the relationship between two clusterings.

    Args:
        labels_true: Ground truth cluster labels of shape `(n_samples,)`.
        labels_pred: Estimated cluster labels of shape `(n_samples,)`.

    Returns:
        Contingency table of shape `(n_clusters_true, n_clusters_pred)` where `table[i, j]` is the number of samples belonging to both the `i`-th encoded label in `labels_true` and the `j`-th encoded label in `labels_pred`.
    """
    labels_true_arr, labels_pred_arr = _check_cluster_targets(labels_true, labels_pred)
    clusters_true, labels_true_enc = np.unique(labels_true_arr, return_inverse=True)
    clusters_pred, labels_pred_enc = np.unique(labels_pred_arr, return_inverse=True)

    ct = np.zeros((len(clusters_true), len(clusters_pred)), dtype=np.int64)
    np.add.at(ct, (labels_true_enc, labels_pred_enc), 1)

    return ct


def rand_index(labels_true: ClusterLabelsLike, labels_pred: ClusterLabelsLike) -> float:
    """Compute the Rand Index (RI) between two clusterings.

    Args:
        labels_true: Ground truth cluster labels of shape `(n_samples,)`.
        labels_pred: Estimated cluster labels of shape `(n_samples,)`.

    Returns:
        Rand Index score in range `[0.0, 1.0]`, where `1.0` indicates perfect agreement between the two clusterings.

    References:
        Rand Index. (2026). In Wikipedia. https://en.wikipedia.org/w/index.php?title=Rand_index&oldid=1378385540#Definition
    """
    labels_true_arr, labels_pred_arr = _check_cluster_targets(labels_true, labels_pred)

    n_samples = len(labels_true_arr)
    if n_samples <= 1:
        return 1.0

    ct = contingency_table(labels_true_arr, labels_pred_arr)
    sums_true = ct.sum(axis=1)
    sums_pred = ct.sum(axis=0)

    _comb2 = lambda x: x * (x - 1) // 2

    comb_true = _comb2(sums_true).sum()
    comb_pred = _comb2(sums_pred).sum()
    total_pairs = _comb2(n_samples)

    # number of pairs in the same cluster in both clusterings
    a = _comb2(ct).sum()
    # number of pairs in different clusters in both clusterings
    b = total_pairs - (comb_true + comb_pred - a)

    return float((a + b) / total_pairs)


def adjusted_rand_index(
    labels_true: ClusterLabelsLike, labels_pred: ClusterLabelsLike
) -> float:
    """Compute the Adjusted Rand Index (ARI) between two clusterings.

    Args:
        labels_true: Ground truth cluster labels of shape `(n_samples,)`.
        labels_pred: Estimated cluster labels of shape `(n_samples,)`.

    Returns:
        Adjusted Rand Index score in range `[-0.5, 1.0]`, where `1.0` indicates identical clusterings, `0.0` indicates random labeling, and negative values indicate especially discordant clusterings.

    References:
        Adjusted Rand Index using the Hubert and Arabie permutation model formula. (2026). In Wikipedia. https://en.wikipedia.org/w/index.php?title=Rand_index&oldid=1378385540#Definition_2
    """
    labels_true_arr, labels_pred_arr = _check_cluster_targets(labels_true, labels_pred)

    n_samples = len(labels_true_arr)
    if n_samples <= 1:
        return 1.0

    ct = contingency_table(labels_true_arr, labels_pred_arr)
    a = ct.sum(axis=1)
    b = ct.sum(axis=0)

    _comb2 = lambda x: x * (x - 1) // 2

    sum_comb_n = _comb2(ct).sum()
    sum_comb_a = _comb2(a).sum()
    sum_comb_b = _comb2(b).sum()
    total_pairs = _comb2(n_samples)

    expected = sum_comb_a * sum_comb_b / total_pairs
    numerator = sum_comb_n - expected
    denominator = 0.5 * (sum_comb_a + sum_comb_b) - expected

    return float(safe_divide(numerator, denominator, fill_val=1.0, atol=1e-12))


def _mi_from_contingency(ct: Int2D, n_samples: int) -> float:
    """Helper function to compute MI from contingency table."""
    a, b = ct.sum(axis=1), ct.sum(axis=0)
    R, C = ct.shape

    mi = 0.0
    for i in range(R):
        for j in range(C):
            n_ij = ct[i, j]
            # zero influence on mi
            if n_ij == 0:
                continue

            p_tp = n_ij / n_samples
            p_t = a[i] / n_samples
            p_p = b[j] / n_samples
            mi += p_tp * np.log(p_tp / (p_t * p_p))

    return mi


def mutual_information(
    labels_true: ClusterLabelsLike, labels_pred: ClusterLabelsLike
) -> float:
    """Compute the Mutual Information (MI) between two clusterings.

    Args:
        labels_true: Ground truth cluster labels of shape `(n_samples,)`.
        labels_pred: Estimated cluster labels of shape `(n_samples,)`.

    Returns:
        Mutual Information score in nats in range `[0.0, min(H(U), H(V))]`, where `~0.0` indicates independent partitionings and higher values indicate greater shared information.

    References:
        Mutual information. (2024). In Wikipedia. https://en.wikipedia.org/w/index.php?title=Adjusted_mutual_information&oldid=1211840087#Mutual_information_of_two_partitions
    """
    labels_true_arr, labels_pred_arr = _check_cluster_targets(labels_true, labels_pred)

    n_samples = len(labels_true_arr)
    if n_samples <= 1:
        return 0.0

    ct = contingency_table(labels_true_arr, labels_pred_arr)
    return _mi_from_contingency(ct, n_samples)


def adjusted_mutual_information(
    labels_true: ClusterLabelsLike, labels_pred: ClusterLabelsLike
) -> float:
    """Compute Adjusted Mutual Information (AMI) between two clusterings.

    Args:
        labels_true: Ground truth cluster labels of shape `(n_samples,)`.
        labels_pred: Estimated cluster labels of shape `(n_samples,)`.

    Returns:
        Adjusted Mutual Information score in range `(-1.0, 1.0]`, where `1.0` indicates identical clusterings, `0.0` indicates agreement expected by chance, and negative values indicate discordant clusterings.

    References:
        Mutual information. (2024). In Wikipedia. https://en.wikipedia.org/w/index.php?title=Adjusted_mutual_information&oldid=1211840087#Adjustment_for_chance
    """
    labels_true_arr, labels_pred_arr = _check_cluster_targets(labels_true, labels_pred)

    n_samples = len(labels_true_arr)
    if n_samples <= 1:
        return 1.0

    ct = contingency_table(labels_true_arr, labels_pred_arr)
    a, b = ct.sum(axis=1), ct.sum(axis=0)
    R, C = ct.shape

    # fast log-factorial computation
    # ln(n!) = math.lgamma(n+1)
    ln_fact = lambda x: math.lgamma(x + 1)

    emi = 0.0
    for i in range(R):
        a_i = int(a[i])

        for j in range(C):
            b_j = int(b[j])

            start = max(1, a_i + b_j - n_samples)
            end = min(a_i, b_j)

            for n_ij in range(start, end + 1):
                fact_part = (
                    ln_fact(a[i])
                    + ln_fact(b[j])
                    + ln_fact(n_samples - a[i])
                    + ln_fact(n_samples - b[j])
                    - (
                        ln_fact(n_samples)
                        + ln_fact(n_ij)
                        + ln_fact(a[i] - n_ij)
                        + ln_fact(b[j] - n_ij)
                        + ln_fact(n_samples - a[i] - b[j] + n_ij)
                    )
                )

                non_fact_part = (n_ij / n_samples) * math.log(
                    (n_samples * n_ij) / (a_i * b_j)
                )
                emi += math.exp(fact_part) * non_fact_part

    mi = _mi_from_contingency(ct, n_samples)

    p_a = a[a > 0] / n_samples
    h_t = -(p_a * np.log(p_a)).sum()
    p_b = b[b > 0] / n_samples
    h_p = -(p_b * np.log(p_b)).sum()
    max_h = max(h_t, h_p)

    ami = safe_divide(mi - emi, max_h - emi, fill_val=1.0, atol=1e-12)
    return float(ami)


@validate_params({"metric": (MetricType,)})
def silhouette_score(
    x: ArrayLike,
    labels: ClusterLabelsLike,
    metric: MetricType = "euclidean",
) -> float:
    """Compute the Silhouette score (mean Silhouette coefficient).

    Args:
        x: Feature matrix of shape `(n_samples, n_features)` or precomputed pairwise distance matrix of shape `(n_samples, n_samples)` when `metric="precomputed"`.
        labels: Estimated cluster labels of shape `(n_samples,)`.
        metric: Distance metric used to compute pairwise distances.

    Returns:
        Silhouette score in range `[-1.0, 1.0]`, where `1.0` indicates well-separated clusters, `0.0` indicates overlapping clusters, and negative values indicate potential misassignments.

    References:
        Silhouette (clustering). (2026). In Wikipedia. https://en.wikipedia.org/w/index.php?title=Silhouette_%28clustering%29&oldid=1335669403#Definition
    """
    x_arr = _check_array_dtype(_check_array(x, ndim=2), dtype=np.float64)
    labels_arr = _check_cluster_labels(labels)

    n_samples = len(labels_arr)

    if len(x_arr) != n_samples:
        raise ValueError(
            f"Expected x and labels to have the same number of samples, got {len(x_arr)} and {n_samples} respectively"
        )

    if n_samples <= 1:
        return 0.0

    clusters, labels_enc = np.unique(labels_arr, return_inverse=True)
    n_clusters = len(clusters)

    # all points in one cluster or each point in a different cluster
    if n_clusters <= 1 or n_clusters == n_samples:
        return 0.0

    distance = pairwise_distances(x_arr, metric=metric)

    indices = np.arange(n_samples)
    clusters_indices = [indices[labels_enc == i] for i in range(n_clusters)]
    cluster_sizes = np.array([len(c_idx) for c_idx in clusters_indices])
    s = np.zeros(n_samples, dtype=np.float64)

    for i in range(n_samples):
        curr_cluster = labels_enc[i]
        curr_cluster_size = cluster_sizes[curr_cluster]

        # single point inside cluster
        if curr_cluster_size <= 1:
            s[i] = 0.0
            continue

        distance_i = distance[i]
        a_i = np.sum(distance_i[clusters_indices[curr_cluster]]) / (
            curr_cluster_size - 1
        )

        b_i = np.inf
        for c in range(n_clusters):
            if c == curr_cluster:
                continue

            mean_dist_to_c = np.sum(distance_i[clusters_indices[c]]) / cluster_sizes[c]
            b_i = min(b_i, mean_dist_to_c)

        # safely process nan when both are zero
        s[i] = safe_divide(b_i - a_i, max(a_i, b_i), fill_val=0.0)

    return float(np.mean(s))


@validate_params(
    {"metric": (MetricType,), "n_neighbors": (Interval(int, 1, None, "left"),)}
)
def geodesic_silhouette_score(
    x: ArrayLike,
    labels: ClusterLabelsLike,
    metric: MetricType = "euclidean",
    n_neighbors: int = 10,
) -> float:
    """Compute the non-linear geodesic Silhouette score (mean Silhouette coefficient).

    Args:
        x: Feature matrix of shape `(n_samples, n_features)` or precomputed pairwise distance matrix of shape `(n_samples, n_samples)` when `metric="precomputed"`.
        labels: Estimated cluster labels of shape `(n_samples,)`.
        metric: Distance metric used to compute local neighbor distances.
        n_neighbors: Number of nearest neighbors used to build the manifold graph.

    Returns:
        Geodesic Silhouette score in range `[-1.0, 1.0]`, where `>>0` indicates well-separated non-linear clusters along the manifold, `~0` indicates a continuous manifold cloud, and `<<0` indicates potential misassignments.
    """
    x_arr = _check_array_dtype(_check_array(x, ndim=2), dtype=np.float64)
    labels_arr = _check_cluster_labels(labels)

    n_samples = len(labels_arr)

    if len(x_arr) != n_samples:
        raise ValueError(
            f"Expected x and labels to have the same number of samples, got {len(x_arr)} and {n_samples} respectively"
        )

    if n_samples <= 1:
        return 0.0

    distances = pairwise_distances(x_arr, metric=metric)

    graph = np.full((n_samples, n_samples), fill_value=np.inf)
    for i in range(n_samples):
        nearest_indices = np.argsort(distances[i])[: n_neighbors + 1]
        graph[i, nearest_indices] = distances[i, nearest_indices]

    # make the graph undirected
    graph = np.minimum(graph, graph.T)
    # self-connection
    np.fill_diagonal(graph, 0)

    adj_list = {i: [] for i in range(n_samples)}
    for i in range(n_samples):
        for j in range(n_samples):
            if graph[i, j] != np.inf and i != j:
                adj_list[i].append((graph[i, j], j))

    geodesic_distance = np.full((n_samples, n_samples), fill_value=np.inf)
    for i in range(n_samples):
        distance_dict = dijkstra(i, adj_list)
        for target_node, dist in distance_dict.items():
            geodesic_distance[i, target_node] = dist

    # handle graph disconnection (disconnected components)
    # replace inf distances with a penalty value to formally separate isolated clusters
    finite_distances = geodesic_distance[
        np.isfinite(geodesic_distance) & (geodesic_distance > 0)
    ]
    if finite_distances.size > 0:
        max_finite_dist = np.max(finite_distances)
        geodesic_distance[np.isinf(geodesic_distance)] = max_finite_dist * 2.0
    else:
        geodesic_distance[np.isinf(geodesic_distance)] = 1.0

    return silhouette_score(geodesic_distance, labels_arr, metric="precomputed")


@validate_params(
    {
        "metric": (MetricType,),
        "n_neighbors": (Interval(int, 1, None, "left"),),
        "digits": (Interval(int, 0, None, "left"),),
    }
)
def clustering_report(
    x: ArrayLike,
    labels_pred: ClusterLabelsLike,
    labels_true: ClusterLabelsLike | None = None,
    *,
    metric: MetricType = "euclidean",
    n_neighbors: int = 10,
    digits: int = 2,
) -> str:
    """Build a text report showing the main clustering metrics.

    Args:
        x: Feature matrix of shape `(n_samples, n_features)` or precomputed pairwise distance matrix of shape `(n_samples, n_samples)` when `metric="precomputed"`.
        labels_pred: Estimated cluster labels of shape `(n_samples,)`.
        labels_true: Ground truth cluster labels of shape `(n_samples,)`. If provided, supervised clustering metrics are included in the report.
        metric: Distance metric used to compute pairwise distances for internal metrics.
        n_neighbors: Number of nearest neighbors used for the geodesic Silhouette score.
        digits: Number of digits for formatting output floating point values.

    Returns:
        Text summary of cluster proportions and support for each predicted cluster, internal cohesion/separation metrics.
    """
    x_arr = _check_array_dtype(_check_array(x, ndim=2), dtype=np.float64)
    labels_pred_arr = _check_cluster_labels(labels_pred)

    n_samples = len(labels_pred_arr)
    if len(x_arr) != n_samples:
        raise ValueError(
            f"Expected x and labels_pred to have the same number of samples, got {len(x_arr)} and {n_samples} respectively"
        )

    if labels_true is not None:
        labels_true_arr, labels_pred_arr = _check_cluster_targets(
            labels_true, labels_pred_arr
        )
    else:
        labels_true_arr = None

    clusters, counts = np.unique(labels_pred_arr, return_counts=True)
    proportions = counts / n_samples
    cluster_names = [str(label) for label in clusters]

    summary_metrics = [
        ("silhouette", silhouette_score(x_arr, labels_pred_arr, metric=metric)),
        (
            "geodesic silhouette",
            geodesic_silhouette_score(
                x_arr,
                labels_pred_arr,
                metric=metric,
                n_neighbors=n_neighbors,
            ),
        ),
    ]

    if labels_true_arr is not None:
        summary_metrics.extend(
            [
                ("rand index", rand_index(labels_true_arr, labels_pred_arr)),
                (
                    "adjusted rand index",
                    adjusted_rand_index(labels_true_arr, labels_pred_arr),
                ),
                (
                    "mutual info",
                    mutual_information(labels_true_arr, labels_pred_arr),
                ),
                (
                    "adjusted mutual info",
                    adjusted_mutual_information(labels_true_arr, labels_pred_arr),
                ),
            ]
        )

    headers = ["proportion", "support"]
    row_labels = [*cluster_names, "total", *(name for name, _ in summary_metrics)]

    name_width = max(len(label) for label in row_labels)
    col_width = max(max(len(h) for h in headers), digits + 2, len(str(n_samples))) + 2

    def _fmt_cluster_row(name: str, prop: float, sup: int) -> str:
        return f"{name:>{name_width}}{prop:>{col_width}.{digits}f}{sup:>{col_width}}"

    def _fmt_metric_row(name: str, score: float) -> str:
        return (
            f"{name:>{name_width}}"
            f"{score:>{col_width}.{digits}f}"
            f"{n_samples:>{col_width}}"
        )

    lines = [
        f"{'':>{name_width}}" + "".join(f"{h:>{col_width}}" for h in headers),
        "",
        *[
            _fmt_cluster_row(name, float(proportions[i]), int(counts[i]))
            for i, name in enumerate(cluster_names)
        ],
        "",
        _fmt_cluster_row("total", 1.0, n_samples),
        "",
        *[_fmt_metric_row(name, score) for name, score in summary_metrics],
    ]

    return "\n".join(lines) + "\n"
