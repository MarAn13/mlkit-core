import numpy as np
import pytest

from mlkit.datasets import (
    make_friedman1,
    make_friedman2,
    make_friedman3,
    make_regression,
)
from tests.utils import check_function_constraints, get_param_cases

KNOWN_VALIDATION_ERRORS = ["n_informative must be less than or equal to n_features"]

# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
REGRESSION_CASES = get_param_cases(make_regression, strategy="3-way")
FRIEDMAN1_CASES = get_param_cases(make_friedman1, strategy="3-way")
FRIEDMAN2_CASES = get_param_cases(make_friedman2, strategy="3-way")
FRIEDMAN3_CASES = get_param_cases(make_friedman3, strategy="3-way")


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


@pytest.mark.parametrize("params", REGRESSION_CASES)
def test_regression_constraints(params):
    x, y = check_function_constraints(
        func=make_regression, params=params, known_errors=KNOWN_VALIDATION_ERRORS
    )

    assert_regression(x, y)


@pytest.mark.parametrize("params", FRIEDMAN1_CASES)
def test_friedman1_constraints(params):
    x, y = check_function_constraints(
        func=make_friedman1, params=params, known_errors=KNOWN_VALIDATION_ERRORS
    )

    assert_regression(x, y)


@pytest.mark.parametrize("params", FRIEDMAN2_CASES)
def test_friedman2_constraints(params):
    x, y = check_function_constraints(
        func=make_friedman2, params=params, known_errors=KNOWN_VALIDATION_ERRORS
    )

    assert_regression(x, y)


@pytest.mark.parametrize("params", FRIEDMAN3_CASES)
def test_friedman3_constraints(params):
    x, y = check_function_constraints(
        func=make_friedman3, params=params, known_errors=KNOWN_VALIDATION_ERRORS
    )

    assert_regression(x, y)
