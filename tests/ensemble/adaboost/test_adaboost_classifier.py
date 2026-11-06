import pytest

from mlkit.ensemble import AdaBoostClassifier
from tests.utils import build_valid_param_grid, generate_cartesian_params

INVALID_COMBINATIONS = []

DYNAMIC_GRID = build_valid_param_grid(AdaBoostClassifier)

VALUES_UPPER_LIMITS = {"n_estimators": 10}

for param, max_val in VALUES_UPPER_LIMITS.items():
    if param in DYNAMIC_GRID:
        limited_vals = [min(val, max_val) for val in DYNAMIC_GRID[param]]
        DYNAMIC_GRID[param] = list(dict.fromkeys(limited_vals))

SKIP_ARGS = ["estimator"]
TEST_CASES = generate_cartesian_params(DYNAMIC_GRID, INVALID_COMBINATIONS, SKIP_ARGS)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_classification_multiclass):
    x, y = data_classification_multiclass["linear"]["data"]

    model = AdaBoostClassifier(**params)
    model.fit(x, y)

    assert model._is_fitted is True
