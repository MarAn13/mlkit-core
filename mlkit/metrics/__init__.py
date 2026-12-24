"""Evaluation metrics and pairwise distance functions.

Provides scoring functions, diagnostic reports, and distance computations.
"""

from ._classification import (
    accuracy,
    balanced_accuracy,
    classification_report,
    confusion_matrix,
    fbeta_score,
    precision,
    recall,
    specificity,
)
from ._cluster import (
    adjusted_mutual_information,
    adjusted_rand_index,
    clustering_report,
    contingency_table,
    geodesic_silhouette_score,
    mutual_information,
    rand_index,
    silhouette_score,
)
from ._pairwise import pairwise_distances
from ._projection import (
    continuity,
    projection_report,
    shepard_correlation,
    stress,
    trustworthiness,
)
from ._regression import (
    coefficient_of_determination,
    coefficient_of_determination_adjusted,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    regression_report,
    root_mean_squared_error,
)

__all__ = [
    "accuracy",
    "adjusted_mutual_information",
    "adjusted_rand_index",
    "balanced_accuracy",
    "classification_report",
    "clustering_report",
    "coefficient_of_determination",
    "coefficient_of_determination_adjusted",
    "confusion_matrix",
    "contingency_table",
    "continuity",
    "geodesic_silhouette_score",
    "mean_absolute_error",
    "mean_absolute_percentage_error",
    "mean_squared_error",
    "mutual_information",
    "pairwise_distances",
    "projection_report",
    "rand_index",
    "regression_report",
    "root_mean_squared_error",
    "shepard_correlation",
    "silhouette_score",
    "stress",
    "trustworthiness",
    "recall",
    "precision",
    "specificity",
    "fbeta_score",
]
