import numpy as np
import pytest

from mlkit.linear_model import LinearRegression
from tests.utils import build_valid_param_grid, generate_cartesian_params

INVALID_COMBINATIONS = [
    {
        "mask": {"solver": "normal_eq", "penalty": "l1"},
        "raises": ValueError,
        "reason": "L1 penalty is not supported by the normal equations solver",
    },
]


DYNAMIC_GRID = build_valid_param_grid(LinearRegression)
TEST_CASES = generate_cartesian_params(DYNAMIC_GRID, INVALID_COMBINATIONS)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_regression):
    x, y = data_regression["linear"]
    x = x[:, np.newaxis]

    model = LinearRegression(**params)
    model.fit(x, y)

    assert model.is_fitted_ is True

    if params.get("fit_intercept") is False:
        assert getattr(model, "intercept_", 0.0) == 0.0
