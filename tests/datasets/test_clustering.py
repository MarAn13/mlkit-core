import numpy as np
import pytest

from mlkit.datasets import (
    make_blobs,
    make_circles,
    make_moons,
)
from tests.utils import check_function_constraints, get_param_cases

# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
BLOBS_CASES = get_param_cases(make_blobs, strategy="3-way")
CIRCLES_CASES = get_param_cases(make_circles, strategy="3-way")
MOONS_CASES = get_param_cases(make_moons, strategy="3-way")

KNOWN_VALIDATION_ERRORS = {
    "BLOBS": [
        "center_box to have (min, max)",
        "positive np.ndarray for n_samples",
        "n_samples to be an integer-valued scalar",
        "centers of shape (n_centers, n_features)",
        "n_samples and centers to have equal length",
        "cluster_std of shape (n_clusters,)",
    ],
    "CIRCLES": [
        "n_samples length to be equal to n_circles",
        "positive integer-valued np.ndarray",
        "factor length to be equal to n_circles",
        "floating-valued np.ndarray in range (0.0, 1.0)",
    ],
    "MOONS": ["positive integer-valued tuple"],
}


def assert_clustering(x, y):
    assert isinstance(x, np.ndarray), "Expected x to be np.ndarray"
    assert x.ndim == 2, f"Expected 2D generated features, got {x.ndim}D"
    assert np.issubdtype(x.dtype, np.floating), (
        "Expected x to be a floating-valued np.ndarray"
    )

    assert isinstance(y, np.ndarray), "Expected y to be np.ndarray"
    assert y.ndim == 1, f"Expected 1D generated cluster labels, got {y.ndim}D"
    assert np.issubdtype(y.dtype, np.integer), (
        "Expected y to be an integer-valued np.ndarray"
    )

    assert len(x) == len(y), (
        f"Sample count mismatch: x has {len(x)}, but y has {len(y)}"
    )


@pytest.mark.parametrize("params", BLOBS_CASES)
def test_blobs_constraints(params):
    return_centers = params.get("return_centers", False)

    data = check_function_constraints(
        func=make_blobs,
        params=params,
        known_errors=KNOWN_VALIDATION_ERRORS["BLOBS"],
    )

    if not return_centers:
        x, y = data
    else:
        x, y, centers = data

    assert_clustering(x, y)

    if return_centers:
        assert isinstance(centers, np.ndarray), "Expected centers to be np.ndarray"
        assert centers.ndim == 2, (
            f"Expected 2D generated cluster centers, got {centers.ndim}D"
        )
        assert np.issubdtype(centers.dtype, np.floating), (
            "Expected centers to be a floating-valued np.ndarray"
        )


@pytest.mark.parametrize("params", CIRCLES_CASES)
def test_circles_constraints(params):
    x, y = check_function_constraints(
        func=make_circles,
        params=params,
        known_errors=KNOWN_VALIDATION_ERRORS["CIRCLES"],
    )

    assert_clustering(x, y)

    n_features = x.shape[1]
    assert n_features == 2, f"Expected x to have 2 features, got {n_features}"


@pytest.mark.parametrize("params", MOONS_CASES)
def test_moons_constraints(params):
    x, y = check_function_constraints(
        func=make_moons,
        params=params,
        known_errors=KNOWN_VALIDATION_ERRORS["MOONS"],
    )

    assert_clustering(x, y)

    n_features = x.shape[1]
    assert n_features == 2, f"Expected x to have 2 features, got {n_features}"
