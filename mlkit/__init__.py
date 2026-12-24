"""Lightweight machine learning framework built from scratch in Python.

Provides modular implementations of classical supervised and unsupervised learning algorithms, preprocessing utilities, and evaluation metrics.
"""

from . import (
    base,
    calibration,
    cluster,
    datasets,
    decomposition,
    discriminant_analysis,
    dummy,
    ensemble,
    linear_model,
    manifold,
    metrics,
    naive_bayes,
    svm,
    tree,
)

__all__ = [
    "base",
    "calibration",
    "cluster",
    "datasets",
    "decomposition",
    "dummy",
    "ensemble",
    "discriminant_analysis",
    "linear_model",
    "manifold",
    "metrics",
    "naive_bayes",
    "svm",
    "tree",
]
