import numpy as np
import pytest

from mlkit.metrics import pairwise_distances
from tests.utils import check_function_constraints, get_param_cases


@pytest.fixture(scope="module")
def data_ctx():
    rng = np.random.default_rng(42)
    x = rng.random(size=(100, 5)) * 5
    y = rng.random(size=(100, 5)) * 10

    return x, y


# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(pairwise_distances, strategy="3-way")

KNOWN_VALIDATION_ERRORS = [
    "Expected square distance matrix for metric='precomputed'",
    "Expected p > 0 for Minkowski metric",
]


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_ctx):
    x, _ = data_ctx

    check_function_constraints(
        pairwise_distances, params, x, known_errors=KNOWN_VALIDATION_ERRORS
    )


def test_output(data_ctx):
    x, y = data_ctx
    n_samples_x, n_features_x = x.shape
    n_samples_y, n_features_y = y.shape

    distances = pairwise_distances(x, metric="euclidean")
    assert isinstance(distances, np.ndarray), (
        f"Expected np.ndarray, got {type(distances)}"
    )
    assert distances.ndim == 2, f"Expected 2D np.ndarray, got {distances.ndim}D"
    assert distances.shape == (n_samples_x, n_samples_x), (
        f"Expected {n_samples_x, n_samples_x} shape, got {distances.shape} shape"
    )
    assert np.issubdtype(distances.dtype, np.floating), (
        f"Expected floating-valued np.ndarray, got {distances.dtype}"
    )

    distances = pairwise_distances(x, y, metric="euclidean")
    assert isinstance(distances, np.ndarray), (
        f"Expected np.ndarray, got {type(distances)}"
    )
    assert distances.ndim == 2, f"Expected 2D np.ndarray, got {distances.ndim}D"
    assert distances.shape == (n_samples_x, n_samples_y), (
        f"Expected {n_samples_x, n_samples_y} shape, got {distances.shape} shape"
    )
    assert np.issubdtype(distances.dtype, np.floating), (
        f"Expected floating-valued np.ndarray, got {distances.dtype}"
    )
