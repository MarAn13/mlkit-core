import numpy as np
import pytest

from mlkit.datasets import (
    make_blobs,
    make_circles,
    make_moons,
)
from tests.utils import build_valid_param_grid, generate_cartesian_params

BLOBS_CASES = generate_cartesian_params(build_valid_param_grid(make_blobs))
CIRCLES_CASES = generate_cartesian_params(build_valid_param_grid(make_circles))
MOONS_CASES = generate_cartesian_params(build_valid_param_grid(make_moons))

KNOWN_VALIDATION_ERRORS = {
    "BLOBS": [
        "center_box to have (min, max)",
        "positive np.ndarray for n_samples",
        "n_samples to be a scalar integer",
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
def test_constraints_blobs(params):
    return_centers = params.get("return_centers", False)

    try:
        if not return_centers:
            x, y = make_blobs(**params)
        else:
            x, y, centers = make_blobs(**params)
    except ValueError as e:
        error_msg = str(e)

        if any(
            known_error in error_msg for known_error in KNOWN_VALIDATION_ERRORS["BLOBS"]
        ):
            pytest.mark.xfail(reason=error_msg)

        raise e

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
def test_constraints_circles(params):
    try:
        x, y = make_circles(**params)
    except ValueError as e:
        error_msg = str(e)

        if any(
            known_error in error_msg
            for known_error in KNOWN_VALIDATION_ERRORS["CIRCLES"]
        ):
            pytest.mark.xfail(reason=error_msg)

        raise e

    assert_clustering(x, y)

    assert x.shape[1] == 2, f"Expected x to have 2 features, got {x.shape[1]}"


@pytest.mark.parametrize("params", MOONS_CASES)
def test_constraints_moons(params):
    try:
        x, y = make_moons(**params)
    except ValueError as e:
        error_msg = str(e)

        if any(
            known_error in error_msg for known_error in KNOWN_VALIDATION_ERRORS["MOONS"]
        ):
            pytest.mark.xfail(reason=error_msg)

        raise e

    assert_clustering(x, y)

    assert x.shape[1] == 2, f"Expected x to have 2 features, got {x.shape[1]}"
