import logging
import math

import numpy as np
import pandas as pd

from mlkit.utils._ops import dijkstra, safe_divide
from mlkit.utils._typing import (
    ClusterLabels,
    Features,
    Int2D,
    MetricType,
    Samples2D,
)

from ._pairwise import pairwise_distances

logger = logging.getLogger(__name__)


def contingency(labels_true: ClusterLabels, labels_pred: ClusterLabels) -> Int2D:
    """
    Make the contingency table.
    """
    clusters_true, cluster_idx_true = np.unique(labels_true, return_inverse=True)
    clusters_pred, cluster_idx_pred = np.unique(labels_pred, return_inverse=True)

    contingency = np.zeros((len(clusters_true), len(clusters_pred)), dtype=np.int64)
    for t_idx, p_idx in zip(cluster_idx_true, cluster_idx_pred):
        contingency[t_idx, p_idx] += 1

    return contingency


def rand_index(labels_true: ClusterLabels, labels_pred: ClusterLabels) -> float:
    """
    Computes Rand Index (RI) with value range [0.0, 1.0].
    RI = agreeing_pairs / total_pairs
    """
    n = len(labels_true)
    if n <= 1:
        return 1.0

    comb2 = lambda x: x * (x - 1) // 2

    cm = contingency(labels_true, labels_pred)
    sums_true, sums_pred = cm.sum(axis=1), cm.sum(axis=0)
    comb_true = comb2(sums_true).sum()
    comb_pred = comb2(sums_pred).sum()
    total_pairs = comb2(n)

    # number of pairs in the same cluster in both clusterings
    a = comb2(cm).sum()
    # number of pairs in different clusters in both clusterings
    b = total_pairs - (comb_true + comb_pred - a)
    ri = float((a + b) / total_pairs)
    return ri


def adjusted_rand_index(
    labels_true: ClusterLabels, labels_pred: ClusterLabels
) -> float:
    """
    Computes Adjusted Rand Index (ARI) using the Hubert and Arabie formula.
    Using the https://en.wikipedia.org/wiki/Rand_index#Definition_2

    Value range is [-0.5, 1.0]:
        0.0: random labeling
        1.0: clusterings are identical
        -0.5: especially discordant clusterings
    """
    n = len(labels_true)
    if n <= 1:
        return 0.0

    comb2 = lambda x: x * (x - 1) // 2

    ri = rand_index(labels_true, labels_pred)

    cm = contingency(labels_true, labels_pred)
    sums_true = cm.sum(axis=1)
    sums_pred = cm.sum(axis=0)

    comb_true = comb2(sums_true).sum()
    comb_pred = comb2(sums_pred).sum()
    total_pairs = comb2(n)

    props_true = comb_true / total_pairs
    props_pred = comb_pred / total_pairs

    expected_ri = 1.0 + 2.0 * props_true * props_pred - (props_true + props_pred)
    max_ri = 1.0

    # all points inside one giant cluster
    if abs(max_ri - expected_ri) < 1e-12:
        return 0.0

    ari = (ri - expected_ri) / (max_ri - expected_ri)
    return float(ari)


def mutual_information(labels_true: ClusterLabels, labels_pred: ClusterLabels) -> float:
    """
    Mutual Information (MI).
    Using the https://en.wikipedia.org/wiki/Adjusted_mutual_information#Mutual_information_of_two_partitions

    Value range is [0.0, min(H(U), H(V))]:
         ~0.0: the two partitionings are completely independent
        >>0.0: the clusterings share information (higher values indicate greater similarity)

    Args:
        labels_true: ground truth class labels (hard labels)
        labels_pred: clusters predicted by a clustering algorithm (hard labels)

    Returns:
        The mutual information score
    """
    n = len(labels_true)
    if n == 0:
        return 0.0

    cm = contingency(labels_true, labels_pred)
    a, b = cm.sum(axis=1), cm.sum(axis=0)
    R, C = cm.shape

    mi = 0.0
    for i in range(R):
        for j in range(C):
            n_ij = cm[i, j]
            # zero influence on mi
            if n_ij == 0:
                continue

            p_tp = n_ij / n
            p_t = a[i] / n
            p_p = b[j] / n
            mi += p_tp * np.log(p_tp / (p_t * p_p))
    return mi


def adjusted_mutual_information(
    labels_true: ClusterLabels, labels_pred: ClusterLabels
) -> float:
    """
    Adjusted Mutual Information (AMI).
    Using the https://en.wikipedia.org/wiki/Adjusted_mutual_information#Adjustment_for_chance

    Value range is [-1.0, 1.0]:
        1.0: the two partitionings are identical (perfect match)
        0.0: the similarity is exactly what is expected by pure chance
       <0.0: the clusterings agree even less than expected by chance

    Args:
        labels_true: ground truth class labels (hard labels)
        labels_pred: clusters predicted by a clustering algorithm (hard labels)

    Returns:
        The adjusted mutual information (AMI) score
    """
    n = len(labels_true)
    if n == 0:
        return 0.0

    cm = contingency(labels_true, labels_pred)
    a, b = cm.sum(axis=1), cm.sum(axis=0)
    R, C = cm.shape

    # fast factorial computation
    # ln(n!) = math.lgamma(n+1)
    ln_fact = lambda x: math.lgamma(x + 1)
    emi = 0.0
    for i in range(R):
        for j in range(C):
            start = max(0, a[i] + b[j] - n)
            end = min(a[i], b[j])

            for n_ij in range(start, end + 1):
                # zero influence on emi
                if n_ij == 0:
                    continue

                fact_part = (
                    ln_fact(a[i])
                    + ln_fact(b[j])
                    + ln_fact(n - a[i])
                    + ln_fact(n - b[j])
                    - (
                        ln_fact(n)
                        + ln_fact(n_ij)
                        + ln_fact(a[i] - n_ij)
                        + ln_fact(b[j] - n_ij)
                        + ln_fact(n - a[i] - b[j] + n_ij)
                    )
                )

                non_fact_part = (n_ij / n) * np.log((n * n_ij) / (a[i] * b[j]))
                emi += np.exp(fact_part) * non_fact_part

    p_a = a[a > 0] / n
    h_t = -(p_a * np.log(p_a)).sum()
    p_b = b[b > 0] / n
    h_p = -(p_b * np.log(p_b)).sum()
    max_h = max(h_t, h_p)

    mi = mutual_information(labels_true, labels_pred)
    ami = safe_divide(mi - emi, max_h - emi, fill_val=1e-15)
    return float(ami)


def silhouette_score(
    x: Features | Samples2D,
    labels: ClusterLabels,
    metric: MetricType = "euclidean",
) -> float:
    """
    Compute the silhouette score over all points (mean).
    Using the https://en.wikipedia.org/wiki/Silhouette_(clustering)#Definition

    Value range is [-1.0, 1.0]:
        >>0: clusters are logically separated (the closer to 1.0, the better)
         ~0: data is a continuous cloud; no clear underlying cluster structure
        <<0: the algorithm is confused (points are assigned to the wrong clusters)

    Args:
        x: features or distance matrix (when metric="precomputed")
        labels: predicted clusters (hard labels)
        metric: the distance metric to use for computation

    Returns:
        The mean silhouette coefficient of all samples
    """
    n_samples = len(labels)
    if n_samples <= 1:
        return 0.0

    distance = pairwise_distances(x, metric=metric)

    clusters, cluster_idx = np.unique(labels, return_inverse=True)
    n_clusters = len(clusters)

    # all points in one cluster
    if n_clusters <= 1:
        return 0.0

    indices = np.arange(n_samples)
    clusters_indices = [indices[cluster_idx == i] for i in range(n_clusters)]
    cluster_sizes = np.array([len(c_idx) for c_idx in clusters_indices])
    s = np.zeros(n_samples, dtype=np.float64)

    for i in range(n_samples):
        curr_cluster = cluster_idx[i]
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

        s[i] = (b_i - a_i) / max(a_i, b_i)

    return float(np.mean(s))


def geodesic_silhouette_score(x: Features, labels: ClusterLabels) -> float:
    """
    Compute the non-linear geodesic silhouette score over all points (mean).

    Value range is [-1.0, 1.0]:
        >>0: non-linear clusters are logically separated along the manifold structure
         ~0: data forms a continuous manifold cloud with no clear cluster boundaries
        <<0: points are assigned to the wrong non-linear manifold structures

    Args:
        x: features
        labels: predicted clusters (hard labels)

    Returns:
        The mean non-linear silhouette coefficient of all samples
    """
    n_samples = x.shape[0]
    n_neighbors = 10

    graph = np.full((n_samples, n_samples), fill_value=np.inf)
    adj_list = {i: [] for i in range(n_samples)}
    for i in range(n_samples):
        distance = np.linalg.norm(x[i][np.newaxis, :] - x, axis=1)
        nearest_indices = np.argsort(distance)[: n_neighbors + 1]
        graph[i, nearest_indices] = distance[nearest_indices]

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
    finite_distances = geodesic_distance[np.isfinite(geodesic_distance)]
    if finite_distances.size > 0:
        max_finite_dist = np.max(finite_distances)
        geodesic_distance[np.isinf(geodesic_distance)] = max_finite_dist * 2.0
    else:
        return 0.0

    return silhouette_score(geodesic_distance, labels, metric="precomputed")


def _get_clustering_metrics(
    labels_pred: ClusterLabels,
    labels_true: ClusterLabels | None = None,
    x: Features | None = None,
) -> tuple[float, float, float, float, float, float]:
    ri = ari = mi = ami = np.nan
    if labels_true is not None:
        ri = rand_index(labels_true, labels_pred)
        ari = adjusted_rand_index(labels_true, labels_pred)
        mi = mutual_information(labels_true, labels_pred)
        ami = adjusted_mutual_information(labels_true, labels_pred)

    # filter noise points (without a cluster)
    valid_mask = labels_pred != -1
    if x is not None and len(np.unique(labels_pred[valid_mask])) > 1:
        x_valid = x[valid_mask]
        labels_pred_valid = labels_pred[valid_mask]
        s_score = silhouette_score(x_valid, labels_pred_valid)
        geodesic_score = geodesic_silhouette_score(x_valid, labels_pred_valid)
    else:
        s_score = 0.0
        geodesic_score = 0.0
    return ri, ari, mi, ami, s_score, geodesic_score


def clustering_report(
    labels_pred: ClusterLabels,
    labels_true: ClusterLabels | None = None,
    x: Features | None = None,
    return_dataframe: bool = False,
) -> pd.DataFrame | str:
    ri, ari, mi, ami, s_score, geodesic_score = _get_clustering_metrics(
        labels_pred, labels_true, x
    )

    metrics = {
        "Rand Index": ri,
        "Adjusted Rand Index": ari,
        "Mutual Information": mi,
        "Adjusted Mutual Information": ami,
        "Silhouette Score": s_score,
        "Geodesic Silhouette Score": geodesic_score,
    }
    if return_dataframe:
        return pd.DataFrame.from_dict(metrics, orient="index", columns=["Value"])

    fmt_name = max([len(m_name) for m_name in metrics.keys()])
    fmt_val, fmt_prec = 8, 4
    report = ""
    for metric_name, metric_val in metrics.items():
        report += f"{metric_name:>{fmt_name}}:{metric_val:>{fmt_val}.{fmt_prec}f}\n"
    return report
