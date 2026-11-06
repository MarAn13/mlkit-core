import numpy as np
import pytest

from mlkit.datasets import (
    make_friedman1,
    make_friedman2,
    make_friedman3,
    make_regression,
)
from tests.utils import build_valid_param_grid, generate_cartesian_params

KNOWN_VALIDATION_ERRORS = ["n_informative must be less than or equal to n_features"]


ALL_TEST_CASES = []
for dataset_func in [make_regression, make_friedman1, make_friedman2, make_friedman3]:
    grid = build_valid_param_grid(dataset_func)
    cases = generate_cartesian_params(grid)
    for case in cases:
        param_dict = case.values[0]

        # rewrap the arguments so that tuple is processed correctly
        ALL_TEST_CASES.append(
            pytest.param(
                dataset_func,
                param_dict,
                id=f"{dataset_func.__name__}-{case.id}",
                marks=case.marks,
            )
        )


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
    try:
        x, y = dataset_func(**params)
    except ValueError as e:
        error_msg = str(e)

        if any(known_error in error_msg for known_error in KNOWN_VALIDATION_ERRORS):
            pytest.xfail(reason=error_msg)

        raise e

    assert_regression(x, y)
