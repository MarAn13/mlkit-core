import numpy as np
import pytest

from mlkit.datasets import (
    make_s_curve,
    make_spiral,
    make_swiss_roll,
)
from tests.utils import check_function_constraints, get_param_cases

# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
S_CURVE_CASES = get_param_cases(make_s_curve, strategy="3-way")
SPIRAL_CASES = get_param_cases(make_spiral, strategy="3-way")
SWISS_ROLL_CASES = get_param_cases(make_swiss_roll, strategy="3-way")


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


@pytest.mark.parametrize("params", S_CURVE_CASES)
def test_s_curve_constraints(params):
    x, t = check_function_constraints(
        func=make_s_curve,
        params=params,
    )

    assert_projection(x, t)


@pytest.mark.parametrize("params", SPIRAL_CASES)
def test_spiral_constraints(params):
    x, theta = check_function_constraints(
        func=make_spiral,
        params=params,
    )

    assert_projection(x, theta)


@pytest.mark.parametrize("params", SWISS_ROLL_CASES)
def test_swiss_roll_constraints(params):
    x, theta = check_function_constraints(
        func=make_swiss_roll,
        params=params,
    )

    assert_projection(x, theta)
