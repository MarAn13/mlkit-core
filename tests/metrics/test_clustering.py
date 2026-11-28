import functools
import inspect
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from mlkit.metrics import (
    adjusted_mutual_information,
    adjusted_rand_index,
    clustering_report,
    contingency_table,
    geodesic_silhouette_score,
    mutual_information,
    pairwise_distances,
    rand_index,
    silhouette_score,
)
from tests.utils import check_function_constraints, get_param_cases


@pytest.fixture(scope="module")
def data_ctx(data_clustering):
    x, labels_true = data_clustering["linear"]["data"]

    rng = np.random.default_rng(42)
    clusters = np.unique(labels_true)
    n_clusters = len(clusters)

    # flip 20% of data
    labels_pred = labels_true.copy()
    mask = rng.random(len(labels_true)) < 0.2
    labels_pred[mask] = clusters[
        (np.searchsorted(clusters, labels_pred[mask]) + 1) % n_clusters
    ]

    return (x, labels_true, labels_pred, clusters, n_clusters, pairwise_distances(x))


# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
CONSTRAINT_CASES = [
    pytest.param(
        fn,
        case.values[0],
        marks=case.marks,
        id=f"{fn.__name__}-{case.id}",
    )
    for fn in [
        adjusted_mutual_information,
        adjusted_rand_index,
        geodesic_silhouette_score,
        mutual_information,
        rand_index,
        silhouette_score,
        clustering_report,
        contingency_table,
    ]
    for case in get_param_cases(fn, strategy="3-way")
]


@functools.lru_cache(maxsize=None)
def _get_param_names(func: Callable[..., Any]) -> frozenset[str]:
    return frozenset(inspect.signature(func).parameters)


def _update_params(
    param_names: frozenset[str],
    params: dict[str, list[Any]],
    x,
    labels_true,
    labels_pred,
):
    if "x" in param_names:
        params.setdefault("x", x)
    if "labels_true" in param_names:
        params.setdefault("labels_true", labels_true)
    if "labels_pred" in param_names:
        params.setdefault("labels_pred", labels_pred)
    if "labels" in param_names:
        params.setdefault("labels", labels_pred)


@pytest.mark.parametrize("func, params", CONSTRAINT_CASES)
def test_constraints(func, params, data_ctx):
    x, labels_true, labels_pred, _, _, x_dist = data_ctx
    x_data = x_dist if params.get("metric") == "precomputed" else x

    func_params = params.copy()
    func_param_names = _get_param_names(func)
    _update_params(func_param_names, func_params, x_data, labels_true, labels_pred)

    check_function_constraints(func=func, params=func_params)


@pytest.mark.parametrize(
    "func, low, high",
    [
        (rand_index, 0.0, 1.0),
        (adjusted_rand_index, -0.5, 1.0),
        (mutual_information, 0.0, math.inf),
        (adjusted_mutual_information, -1.0, 1.0),
        (silhouette_score, -1.0, 1.0),
        (geodesic_silhouette_score, -1.0, 1.0),
    ],
)
def test_score_bounds(func, low, high):
    func_param_names = _get_param_names(func)

    x = np.repeat(np.eye(3), 3, axis=0)
    labels_true = np.repeat(np.arange(3), 3)

    labels_best = labels_true.copy()

    params_best = {}
    _update_params(func_param_names, params_best, x, labels_true, labels_best)
    score_best = func(**params_best)

    assert isinstance(score_best, float), (
        f"Expected floating-valued scalar, got {type(score_best).__name__}"
    )
    assert low <= score_best <= high, (
        f"Expected identical clusters score to be in range [{low}, {high}], got {score_best} score"
    )

    labels_worst = np.tile(np.arange(3), 3)

    params_worst = {}
    _update_params(func_param_names, params_worst, x, labels_true, labels_worst)
    score_worst = func(**params_worst)

    assert low <= score_worst <= high, (
        f"Expected mismatched clusters score to be in range [{low}, {high}], got {score_worst} score"
    )


def test_contingency_table(data_ctx):
    _, labels_true, labels_pred, _, n_clusters, _ = data_ctx

    ct_perfect = contingency_table(labels_true, labels_true)
    assert ct_perfect.shape == (n_clusters, n_clusters), (
        f"Expected {(n_clusters, n_clusters)} shape, got {ct_perfect.shape}"
    )
    assert np.issubdtype(ct_perfect.dtype, np.integer), (
        f"Expected integer-valued table, got {ct_perfect.dtype}"
    )
    assert (ct_perfect == np.diag(np.diag(ct_perfect))).all(), (
        "Expected diagonal matrix for identical clusterings"
    )
    assert ct_perfect.sum() == len(labels_true), (
        f"Expected total counts to equal n_samples={len(labels_true)}, got {ct_perfect.sum()}"
    )

    ct = contingency_table(labels_true, labels_pred)
    n_true = len(np.unique(labels_true))
    n_pred = len(np.unique(labels_pred))
    assert ct.shape == (n_true, n_pred), (
        f"Expected {(n_true, n_pred)} shape, got {ct.shape}"
    )
    assert np.all(ct >= 0), "Expected non-negative contingency counts"
    assert ct.sum() == len(labels_true), (
        f"Expected total counts to equal n_samples={len(labels_true)}, got {ct.sum()}"
    )
