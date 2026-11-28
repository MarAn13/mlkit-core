import numpy as np
import pytest

from mlkit.metrics import (
    continuity,
    projection_report,
    shepard_correlation,
    stress,
    trustworthiness,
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
        continuity,
        projection_report,
        shepard_correlation,
        stress,
        trustworthiness,
    ]
    for case in get_param_cases(fn, strategy="3-way")
]


KNOWN_VALIDATION_ERRORS = ["Expected square distance matrix for metric='precomputed'"]


@pytest.fixture(scope="module")
def data_ctx():
    rng = np.random.default_rng(42)
    x = rng.random(size=(100, 5)) * 5
    x_emb = rng.random(size=(100, 2)) * 5

    return x, x_emb


@pytest.mark.parametrize("func, params", CONSTRAINT_CASES)
def test_constraints(func, params, data_ctx):
    x, x_emb = data_ctx

    check_function_constraints(
        func, params, x, x_emb, known_errors=KNOWN_VALIDATION_ERRORS
    )


@pytest.mark.parametrize(
    "func, low, high",
    [
        (trustworthiness, 0.0, 1.0),
        (continuity, 0.0, 1.0),
        (stress, 0.0, 1.0),
        (shepard_correlation, -1.0, 1.0),
    ],
)
def test_score_bounds(func, low, high, data_ctx):
    x, x_emb = data_ctx

    score = func(x, x_emb)
    assert isinstance(score, float), (
        f"Expected floating-valued scalar, got {type(score).__name__}"
    )
    assert low <= score <= high, (
        f"Expected score for function {func.__name__} to be in range [{low}, {high}], got {score} score"
    )
