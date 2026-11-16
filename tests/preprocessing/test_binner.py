import numpy as np
import pytest

from mlkit.preprocessing import Binner
from tests.utils import build_valid_param_grid, generate_cartesian_params

DYNAMIC_GRID = build_valid_param_grid(Binner)
TEST_CASES = generate_cartesian_params(DYNAMIC_GRID)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_regression):
    x, _ = data_regression["linear"]["data"]

    model = Binner(**params)
    model.fit(x)

    assert model._is_fitted is True


@pytest.fixture
def context(data_regression):
    """Dynamically fit model and get metadata for the task."""
    x, _ = data_regression["linear"]["data"]

    model = Binner()
    model.fit(x)

    return {
        "model": model,
        "x": x,
    }


def test_transform(context):
    """Check whether the model can safely transform data."""
    model = context["model"]
    x = context["x"]

    x_t = model.transform(x)
    assert x.shape == x_t.shape, (
        "Expected x shape to be consistent before and after transformation"
    )
    assert np.issubdtype(x_t.dtype, np.integer), (
        "Expected integer-valued x after transformation"
    )

    x_it = model.inverse_transform(x_t)
    assert x.shape == x_it.shape, (
        "Expected x shape to be consistent before and after inverse transformation"
    )
    assert np.issubdtype(x_it.dtype, np.floating), (
        "Expected integer-valued x after inverse transformation"
    )
