import numpy as np
import pytest

from mlkit.datasets import (
    make_s_curve,
    make_spiral,
    make_swiss_roll,
)
from tests.utils import build_valid_param_grid, generate_cartesian_params

ALL_TEST_CASES = []
for dataset_func in [make_s_curve, make_swiss_roll, make_spiral]:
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


def assert_projection(x, t):
    assert isinstance(x, np.ndarray), "Expected x to be np.ndarray"
    assert x.ndim == 2, f"Expected 2D generated features, got {x.ndim}D"
    assert np.issubdtype(x.dtype, np.floating), (
        "Expected x to be a floating-valued np.ndarray"
    )

    assert isinstance(t, np.ndarray), "Expected t to be np.ndarray"
    assert t.ndim == 1, f"Expected 1D generated univariate position, got {t.ndim}D"
    assert np.issubdtype(t.dtype, np.floating), (
        "Expected t to be a floating-valued np.ndarray"
    )

    assert len(x) == len(t), (
        f"Sample count mismatch: x has {len(x)}, but t has {len(t)}"
    )


@pytest.mark.parametrize("dataset_func, params", ALL_TEST_CASES)
def test_constraints(dataset_func, params):
    x, t = dataset_func(**params)
    assert_projection(x, t)
