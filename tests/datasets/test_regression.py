import numpy as np
import pytest

from mlkit.datasets import (
    make_friedman1,
    make_friedman2,
    make_friedman3,
    make_regression,
)
from tests.utils import build_valid_param_grid, generate_cartesian_params

ALL_TEST_CASES = []
for dataset_func in [make_regression, make_friedman1, make_friedman2, make_friedman3]:
    grid = build_valid_param_grid(dataset_func)
    cases = generate_cartesian_params(grid)
    for case in cases:
        ALL_TEST_CASES.append((dataset_func, case))


def assert_regression(x, y):
    assert isinstance(x, np.ndarray), "Expected x to be np.ndarray"
    assert x.ndim == 2, f"Expected 2D generated features, got {x.ndim}D"
    assert np.issubdtype(x.dtype, np.floating), (
        "Expected x to be a floating-valued np.ndarray"
    )

    assert isinstance(y, np.ndarray), "Expected y to be np.ndarray"
    assert y.ndim == 1, f"Expected 1D generated targets, got {y.ndim}D"
    assert np.issubdtype(y.dtype, np.floating), (
        "Expected y to be a floating-valued np.ndarray"
    )

    assert len(x) == len(y), (
        f"Sample count mismatch: x has {len(x)}, but y has {len(y)}"
    )


@pytest.mark.parametrize("dataset_func, params", ALL_TEST_CASES)
def test_constraints(dataset_func, params):
    x, y = dataset_func(**params)
    assert_regression(x, y)
