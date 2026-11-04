import numpy as np
import pytest

from mlkit.datasets import make_classification
from tests.utils import build_valid_param_grid, generate_cartesian_params

DYNAMIC_GRID = build_valid_param_grid(make_classification)
TEST_CASES = generate_cartesian_params(DYNAMIC_GRID)

KNOWN_VALIDATION_ERRORS = [
    "hypercube vertices constraint",
    "(n_features - n_informative - n_redundant - n_repeated)",
    "non-negative numeric np.ndarray for weights",
    "numeric np.ndarray for shift",
    "positive numeric np.ndarray for scale",
]


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params):
    try:
        x, y = make_classification(**params)
    except ValueError as e:
        error_msg = str(e)

        if any(known_error in error_msg for known_error in KNOWN_VALIDATION_ERRORS):
            pytest.mark.xfail(reason=error_msg)

        raise e

    n_samples = params.get("n_samples", 100)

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
