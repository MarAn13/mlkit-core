import numpy as np
import pytest

from mlkit.ensemble import GradientBoostingRegressor
from tests.utils import build_valid_param_grid, generate_cartesian_params

INVALID_COMBINATIONS = []

DYNAMIC_GRID = build_valid_param_grid(GradientBoostingRegressor)

VALUES_UPPER_LIMITS = {"n_estimators": 10}

for param, max_val in VALUES_UPPER_LIMITS.items():
    if param in DYNAMIC_GRID:
        limited_vals = [min(val, max_val) for val in DYNAMIC_GRID[param]]
        DYNAMIC_GRID[param] = list(dict.fromkeys(limited_vals))

SKIP_ARGS = [
    "min_samples_split",
    "min_samples_leaf",
    "min_weight_fraction_leaf",
    "max_depth",
    "min_impurity_decrease",
    "max_features",
]
TEST_CASES = generate_cartesian_params(DYNAMIC_GRID, INVALID_COMBINATIONS, SKIP_ARGS)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_regression):
    x, y = data_regression["linear"]
    x = x[:, np.newaxis]

    model = GradientBoostingRegressor(**params)
    model.fit(x, y)

    assert model._is_fitted is True
