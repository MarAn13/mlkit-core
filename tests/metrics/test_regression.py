import math

import numpy as np
import pytest

from mlkit.metrics import (
    coefficient_of_determination,
    coefficient_of_determination_adjusted,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    regression_report,
    root_mean_squared_error,
)
from tests.utils import check_function_constraints, get_param_cases

# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
CONSTRAINT_CASES = [
    pytest.param(
        fn,
        case.values[0],
        marks=case.marks,
        id=f"{fn.__name__}-{case.id}",
    )
    for fn in [
        coefficient_of_determination,
        coefficient_of_determination_adjusted,
        mean_absolute_error,
        mean_absolute_percentage_error,
        mean_squared_error,
        regression_report,
        root_mean_squared_error,
    ]
    for case in get_param_cases(fn, strategy="3-way")
]


KNOWN_VALIDATION_ERRORS = ["Adjusted R2 requires n_samples > n_features + 1"]


@pytest.fixture(scope="module")
def data_ctx():
    rng = np.random.default_rng(42)
    y_true = rng.random(size=100) * 10
    y_pred = y_true + rng.normal(size=100)

    return y_true, y_pred


@pytest.mark.parametrize("func, params", CONSTRAINT_CASES)
def test_constraints(func, params, data_ctx):
    y_true, y_pred = data_ctx

    check_function_constraints(
        func, params, y_true, y_pred, known_errors=KNOWN_VALIDATION_ERRORS
    )


@pytest.mark.parametrize(
    "func, kwargs, low, high",
    [
        (coefficient_of_determination, {}, -math.inf, 1.0),
        (coefficient_of_determination_adjusted, {"n_features": 5}, -math.inf, 1.0),
        (mean_absolute_error, {}, 0.0, math.inf),
        (mean_absolute_percentage_error, {}, 0.0, math.inf),
        (mean_squared_error, {}, 0.0, math.inf),
        (root_mean_squared_error, {}, 0.0, math.inf),
    ],
)
def test_score_bounds(func, kwargs, low, high, data_ctx):
    y_true, y_pred = data_ctx

    score = func(y_true, y_pred, **kwargs)
    assert isinstance(score, float), (
        f"Expected floating-valued scalar, got {type(score).__name__}"
    )
    assert low <= score <= high, (
        f"Expected score for function {func.__name__} to be in range [{low}, {high}], got {score} score"
    )
