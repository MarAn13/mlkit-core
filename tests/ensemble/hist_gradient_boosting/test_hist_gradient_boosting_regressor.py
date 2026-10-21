import numpy as np
import pytest

from mlkit.ensemble import HistGradientBoostingRegressor
from tests.utils import build_valid_param_grid, generate_cartesian_params

INVALID_COMBINATIONS = []

VALUES_UPPER_LIMITS = {"max_iter": 10}

for param, max_val in VALUES_UPPER_LIMITS.items():
    if param in DYNAMIC_GRID:
        limited_vals = [min(val, max_val) for val in DYNAMIC_GRID[param]]
        DYNAMIC_GRID[param] = list(dict.fromkeys(limited_vals))


DYNAMIC_GRID = build_valid_param_grid(HistGradientBoostingRegressor)
TEST_CASES = generate_cartesian_params(DYNAMIC_GRID, INVALID_COMBINATIONS)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_regression):
    x, y = data_regression["linear"]
    x = x[:, np.newaxis]

    model = HistGradientBoostingRegressor(**params)
    model.fit(x, y)

    assert model._is_fitted is True
