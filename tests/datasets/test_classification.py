import numpy as np
import pytest

from mlkit.datasets import make_classification
from tests.utils import check_function_constraints, clamp, get_param_cases

# use clamp to restrict hyperparameters for a good balance between good and xfail tests
# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(
    make_classification,
    strategy="3-way",
    grid_overrides={
        "n_features": clamp(6, None),
        "n_informative": clamp(3, 5),
        "n_redundant": clamp(None, 2),
        "n_repeated": clamp(None, 2),
        "n_classes": clamp(None, 3),
        "n_clusters_per_class": clamp(None, 2),
    },
)

KNOWN_VALIDATION_ERRORS = [
    "hypercube vertices constraint",
    "(n_features - n_informative - n_redundant - n_repeated)",
    "non-negative numeric np.ndarray for weights",
    "Expected non-zero sum for weights",
    "numeric np.ndarray for shift",
    "positive numeric np.ndarray for scale",
]


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params):
    x, y = check_function_constraints(
        func=make_classification, params=params, known_errors=KNOWN_VALIDATION_ERRORS
    )

    assert isinstance(x, np.ndarray), "Expected x to be np.ndarray"
    assert x.ndim == 2, f"Expected 2D generated features, got {x.ndim}D"
    assert np.issubdtype(x.dtype, np.floating), (
        "Expected x to be a floating-valued np.ndarray"
    )

    assert isinstance(y, np.ndarray), "Expected y to be np.ndarray"
    assert y.ndim == 1, f"Expected 1D generated targets, got {y.ndim}D"
    assert np.issubdtype(y.dtype, np.integer), (
        "Expected y to be an integer-valued np.ndarray"
    )

    assert len(x) == len(y), (
        f"Sample count mismatch: x has {len(x)}, but y has {len(y)}"
    )
