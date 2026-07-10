from typing import Literal, Callable
from typing_utils import (
    Int2D,
    Features,
    ProjectedFeatures,
    Samples1D,
    Samples2D,
    TargetLabels,
    TargetValues,
    ClusterLabels,
    NonNegativeInt,
    PositiveInt,
    NonNegativeFloat,
    PositiveFloat,
    MetricType,
    Float1D,
    Float2D,
)
from helpers import zero_divide
import numpy as np
from numpy import typing as npt
import pandas as pd
import math

from scipy.stats import spearmanr

from helpers import dijkstra

from numba import njit, prange

import logging

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# =============================================================
# CLASSIFICATION METRICS
# =============================================================


def confusion_matrix(
    y_true: TargetLabels, y_pred: TargetLabels, sample_weight: Samples1D | None = None
) -> Float2D:
    """
    Has the same as sklearn consusion matrix structure.
    Returns confusion matrix C such that Ci,j is equal to
        the number of observations known to be in group i and
        predicted to be in group j.
    """
    n_samples = len(y_true)
    classes = np.unique(np.concatenate([y_true, y_pred]))
    n_classes = len(classes)

    if sample_weight is None:
        sample_weight = np.ones(n_samples)

    confusion_matrix = np.zeros((n_classes, n_classes), dtype=np.float64)
    for i, c in enumerate(classes):
        mask_c = y_true == c
        confusion_matrix[i] = np.bincount(
            y_pred[mask_c], weights=sample_weight[mask_c], minlength=n_classes
        )
    return confusion_matrix


def accuracy(
    y_true: TargetLabels, y_pred: TargetLabels, sample_weight: Samples1D | None = None
) -> float:
    n_samples = len(y_true)
    if sample_weight is None:
        sample_weight = np.ones(n_samples)

    numerator = (sample_weight * (y_true == y_pred)).sum()
    denominator = sample_weight.sum()

    return zero_divide(numerator, denominator).item()


def _get_classification_metrics(
    y_true: TargetLabels,
    y_pred: TargetLabels,
    beta: float = 1.0,
    average: Literal["binary", "micro", "macro", "weighted"] | None = "binary",
    pos_label: int = 1,
    sample_weight: Samples1D | None = None,
) -> tuple[
    float,
    float | Float1D,
    float | Float1D,
    float | Float1D,
    float | Float1D,
    float | Float1D,
]:
    """
    For binary classification
        average='binary' should be chosen
        pos_label - the class to report if average='binary' and data is binary
    For multiclass classification
        average=None - compute metric for each class separately
        average='micro' - micro-averaging
        average='macro' - macro-averaging
        average='weighted' - weighted averaging
    """
    classes = np.unique(np.concatenate([y_true, y_pred]))
    cm = confusion_matrix(y_true, y_pred, sample_weight=sample_weight)
    # per class metrics
    TP = np.diag(cm)
    FP = cm.sum(axis=0) - TP
    FN = cm.sum(axis=1) - TP
    TN = cm.sum() - (TP + FP + FN)
    support = cm.sum(axis=1)
    total_support = len(y_true) if sample_weight is None else sample_weight.sum()

    precision = zero_divide(TP, TP + FP)
    recall = zero_divide(TP, TP + FN)
    f_score = zero_divide(
        (1 + beta**2) * precision * recall, beta**2 * precision + recall
    )
    fpr = zero_divide(FP, FP + TN)
    # global accuracy
    acc = accuracy(y_true, y_pred)
    match average:
        case None:
            return acc, precision, recall, f_score, fpr, support
        case "binary":
            if pos_label not in classes:
                msg = f"pos_label {pos_label} not found in y_true classes {classes}"
                logger.error(msg)
                raise ValueError(msg)
            idx = np.where(classes == pos_label)[0][0]
            return (
                acc,
                precision[idx],
                recall[idx],
                f_score[idx],
                fpr[idx],
                support[idx],
            )
        case "micro":
            TP_sum, FP_sum, FN_sum, TN_sum = TP.sum(), FP.sum(), FN.sum(), TN.sum()
            p_micro = zero_divide(TP_sum, TP_sum + FP_sum)
            r_micro = zero_divide(TP_sum, TP_sum + FN_sum)
            f_micro = zero_divide(
                (1 + beta**2) * p_micro * r_micro, beta**2 * p_micro + r_micro
            )
            fpr_micro = zero_divide(FP_sum, FP_sum + TN_sum)
            return acc, p_micro, r_micro, f_micro, fpr_micro, total_support
        case "macro":
            return (
                acc,
                precision.mean(),
                recall.mean(),
                f_score.mean(),
                fpr.mean(),
                total_support,
            )
        case "weighted":
            weights = support / total_support
            p_weighted = np.sum(precision * weights)
            r_weighted = np.sum(recall * weights)
            f_weighted = np.sum(f_score * weights)
            fpr_weighted = np.sum(fpr * weights)
            return (
                acc,
                p_weighted,
                r_weighted,
                f_weighted,
                fpr_weighted,
                total_support,
            )
        case _:
            msg = f"Invalid averaging option: {average}"
            logger.error(msg)
            raise ValueError(msg)


def classification_report(
    y_true: TargetLabels,
    y_pred: TargetLabels,
    beta: float = 1.0,
    return_dataframe: bool = False,
) -> pd.DataFrame | str:
    """
    Returns sklearn-like classification report as a text string or pandas DataFrame.
    """
    classes = np.unique(y_true)
    f_beta_str = f"f{beta}-score"
    # metrics
    acc, precision, recall, f_score, fpr, support = _get_classification_metrics(
        y_true, y_pred, beta, average=None
    )
    _, p_micro, r_micro, f_micro, fpr_micro, support_all = _get_classification_metrics(
        y_true, y_pred, beta, average="micro"
    )
    _, p_macro, r_macro, f_macro, fpr_macro, support_all = _get_classification_metrics(
        y_true, y_pred, beta, average="macro"
    )
    _, p_weighted, r_weighted, f_weighted, fpr_weighted, support_all = (
        _get_classification_metrics(y_true, y_pred, beta, average="weighted")
    )
    if return_dataframe:
        class_indices = [str(c) for c in classes]
        df = pd.DataFrame(
            {
                "accuracy": acc,
                "precision": precision,
                "p_micro": p_micro,
                "p_macro": p_macro,
                "p_weighted": p_weighted,
                "recall": recall,
                "r_micro": r_micro,
                "r_macro": r_macro,
                "r_weighted": r_weighted,
                f_beta_str: f_score,
                "f_micro": f_micro,
                "f_macro": f_macro,
                "f_weighted": f_weighted,
                "fpr": fpr,
                "fpr_micro": fpr_micro,
                "fpr_macro": fpr_macro,
                "fpr_weighted": fpr_weighted,
                "support": support,
                "support_all": support_all,
            },
            index=class_indices,
        )
        return df
    # format constants
    fmt_main, fmt_prec = 10, 2
    fmt_extra = max(0, len(f_beta_str) - fmt_main + 2)
    # header
    report = f"{'':>{fmt_main + 2}}{'precision':>{fmt_main + 1}}{'recall':>{fmt_main}}{f_beta_str:>{fmt_main + fmt_extra}}{'fpr':>{fmt_main}}{'support':>{fmt_main}}\n\n"
    # metrics
    for i, c in enumerate(classes):
        report += f"{c:>{fmt_main + 2}}{precision[i]:>{fmt_main + 1}.{fmt_prec}f}{recall[i]:>{fmt_main}.{fmt_prec}f}{f_score[i]:>{fmt_main + fmt_extra}.{fmt_prec}f}{fpr[i]:>{fmt_main}.{fmt_prec}f}{support[i]:>{fmt_main}}\n"
    report += "\n"
    report += f"{'accuracy':>{fmt_main + 2}}{'':>{fmt_main + 1}}{'':>{fmt_main}}{'':>{fmt_main}}{acc:>{fmt_main + fmt_extra}.{fmt_prec}f}{support_all:>{fmt_main}}\n"
    report += f"{'micro avg':>{fmt_main + 2}}{p_micro:>{fmt_main + 1}.{fmt_prec}f}{r_micro:>{fmt_main}.{fmt_prec}f}{f_micro:>{fmt_main + fmt_extra}.{fmt_prec}f}{fpr_micro:>{fmt_main}.{fmt_prec}f}{support_all:>{fmt_main}}\n"
    report += f"{'macro avg':>{fmt_main + 2}}{p_macro:>{fmt_main + 1}.{fmt_prec}f}{r_macro:>{fmt_main}.{fmt_prec}f}{f_macro:>{fmt_main + fmt_extra}.{fmt_prec}f}{fpr_macro:>{fmt_main}.{fmt_prec}f}{support_all:>{fmt_main}}\n"
    report += f"{'weighted avg':>{fmt_main + 2}}{p_weighted:>{fmt_main + 1}.{fmt_prec}f}{r_weighted:>{fmt_main}.{fmt_prec}f}{f_weighted:>{fmt_main + fmt_extra}.{fmt_prec}f}{fpr_weighted:>{fmt_main}.{fmt_prec}f}{support_all:>{fmt_main}}\n"
    return report


# =============================================================
# REGRESSION METRICS
# =============================================================


def mean_squared_error(
    y_true: TargetValues, y_pred: TargetValues, sample_weight: Samples1D | None = None
) -> float:
    n_samples = len(y_true)
    if sample_weight is None:
        sample_weight = np.ones(n_samples)

    res_sq = (y_true - y_pred) ** 2
    weighted_sum = (sample_weight * res_sq).sum()
    return zero_divide(weighted_sum, sample_weight.sum()).item()


def root_mean_squared_error(
    y_true: TargetValues, y_pred: TargetValues, sample_weight: Samples1D | None = None
) -> float:
    return np.sqrt(mean_squared_error(y_true, y_pred, sample_weight))


def mean_absolute_error(
    y_true: TargetValues, y_pred: TargetValues, sample_weight: Samples1D | None = None
) -> float:
    n_samples = len(y_true)
    if sample_weight is None:
        sample_weight = np.ones(n_samples)

    res_abs = np.abs(y_true - y_pred)
    weighted_sum = (sample_weight * res_abs).sum()
    return zero_divide(weighted_sum, sample_weight.sum()).item()


def mean_absolute_percentage_error(
    y_true: TargetValues, y_pred: TargetValues, sample_weight: Samples1D | None = None
) -> float:
    """
    Conventional MAPE definition. Return relative error.
    Multiply by 100 to get the percentage.
    """
    n_samples = len(y_true)
    if sample_weight is None:
        sample_weight = np.ones(n_samples)

    res_no_scale = np.abs(zero_divide(y_true - y_pred, y_true))
    weighted_sum = (sample_weight * res_no_scale).sum()
    return zero_divide(weighted_sum, sample_weight.sum()).item()


def coefficient_of_determination(
    y_true: TargetValues, y_pred: TargetValues, sample_weight: Samples1D | None = None
) -> float:
    """
    R2 is calculated using 1 - RSS/TSS formula.
    """
    n_samples = len(y_true)
    if sample_weight is None:
        sample_weight = np.ones(n_samples)

    y_true_mean = zero_divide((sample_weight * y_true).sum(), sample_weight.sum())
    rss = np.sum(sample_weight * ((y_true - y_pred) ** 2))
    tss = np.sum(sample_weight * ((y_true - y_true_mean) ** 2))
    return (1 - zero_divide(rss, tss)).item()


def coefficient_of_determination_adjusted(
    y_true: TargetValues,
    y_pred: TargetValues,
    x: Features,
    sample_weight: Samples1D | None = None,
) -> float:
    """
    Compute Adjusted R2.
    """
    coeff = coefficient_of_determination(y_true, y_pred, sample_weight)
    n, p = len(y_true), x.shape[1]
    penalty = zero_divide((1 - coeff) * (n - 1), n - p - 1)
    return (1 - penalty).item()


def _get_regression_metrics(
    y_true: TargetValues, y_pred: TargetValues, x: Features | None = None
) -> tuple[float, float, float, float, float, float]:
    mse = mean_squared_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred)
    r2 = coefficient_of_determination(y_true, y_pred)
    r2_adj = -float("inf")
    if x is not None:
        r2_adj = coefficient_of_determination_adjusted(y_true, y_pred, x)
    return mse, rmse, mae, mape, r2, r2_adj


def regression_report(
    y_true: TargetValues,
    y_pred: TargetValues,
    x: Features | None = None,
    return_dataframe: bool = False,
) -> pd.DataFrame | str:
    mse, rmse, mae, mape, r2, r2_adj = _get_regression_metrics(y_true, y_pred, x)
    metrics = {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "MAPE": mape,
        "R2": r2,
        "R2 adj": r2_adj,
    }
    if return_dataframe:
        return pd.DataFrame.from_dict(metrics, orient="index", columns=["Value"])

    fmt_name = max([len(m_name) for m_name in metrics.keys()])
    fmt_val, fmt_prec = 8, 4
    report = ""
    for metric_name, metric_val in metrics.items():
        report += f"{metric_name:>{fmt_name}}:{metric_val:>{fmt_val}.{fmt_prec}f}\n"
    return report


# =============================================================
# CLUSTERING METRICS
# =============================================================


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
    ami = zero_divide(mi - emi, max_h - emi, fill_val=1e-15)
    return ami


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
            if mean_dist_to_c < b_i:
                b_i = mean_dist_to_c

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
    if len(np.unique(labels_pred[valid_mask])) > 1:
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


# =============================================================
# DIMENSIONALITY REDUCTION METRICS
# =============================================================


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


# =================================================================
# OTHER
# =================================================================


def pairwise_distances(
    x: Features,
    y: Features | None = None,
    metric: MetricType = "euclidean",
    **kwargs,
) -> Samples2D:
    """
    Compute the distance matrix from a feature array x and optional y.
    This function takes one or two feature arrays or a distance matrix, and returns a distance matrix.

    For more info: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise_distances.html

    Args:
        x: features; shape (n_samples_x, n_features)
        y: features; shape (n_samples_y, n_features)
        metric: distance metric
        kwargs: other parameters (e.g. power parameter for Minkowski metric)

    Returns:
        Distance matrix; shape (n_samples_x, n_samples_x) or (n_samples_x, n_samples_y)
    """
    if callable(metric):
        return metric(x, x if y is None else y)

    match metric:
        case "manhattan":
            _p = 1.0
        case "euclidean":
            _p = 2.0
        case "minkowski":
            p = kwargs.get("p", 2.0)
            _p = float(p)
        case "precomputed":
            return x.copy()

    if y is None:
        return _pairwise_distances_symmetric(x, _p)
    else:
        return _pairwise_distances_general(x, y, _p)


@njit(parallel=True, fastmath=True)
def _pairwise_distances_symmetric(x, p):
    n_samples = len(x)
    distance = np.zeros((n_samples, n_samples))

    for i in prange(n_samples):
        for j in range(i + 1, n_samples):
            dist = _minkowski_dist(x[i], x[j], p)
            distance[i][j] = dist
            # symmetric matrix
            distance[j][i] = dist

    return distance


@njit(parallel=True, fastmath=True)
def _pairwise_distances_general(x, y, p):
    n_samples_x, n_samples_y = len(x), len(y)
    distance = np.zeros((n_samples_x, n_samples_y))

    for i in prange(n_samples_x):
        for j in range(n_samples_y):
            dist = _minkowski_dist(x[i], y[j], p)
            distance[i][j] = dist

    return distance


@njit(fastmath=True)
def _minkowski_dist(v1, v2, p):
    n_features = len(v1)
    dist = 0.0
    for k in range(n_features):
        dist += abs(v1[k] - v2[k]) ** p
    return dist ** (1.0 / p)
