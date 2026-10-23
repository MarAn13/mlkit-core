import numpy as np
import pytest

from mlkit.ensemble import BaggingRegressor
from tests.utils import build_valid_param_grid, generate_cartesian_params

INVALID_COMBINATIONS = []

DYNAMIC_GRID = build_valid_param_grid(BaggingRegressor)

VALUES_UPPER_LIMITS = {"n_estimators": 10}

for param, max_val in VALUES_UPPER_LIMITS.items():
    if param in DYNAMIC_GRID:
        limited_vals = [min(val, max_val) for val in DYNAMIC_GRID[param]]
        DYNAMIC_GRID[param] = list(dict.fromkeys(limited_vals))


SKIP_ARGS = ["estimator", "n_jobs"]
TEST_CASES = generate_cartesian_params(DYNAMIC_GRID, INVALID_COMBINATIONS, SKIP_ARGS)


def dynamic_invalid_combinations(request, params, x):
    n_samples, n_features = x.shape

    if (
        "max_samples" in params
        and not params.get("bootstrap", True)
        and type(params["max_samples"]) is int
        and params["max_samples"] > n_samples
    ):
        reason = (
            "Resolved max_samples can't be greater than n_samples when bootstrap=False"
        )

        request.node.add_marker(pytest.mark.xfail(reason=reason, strict=True))

    if (
        "max_features" in params
        and not params.get("bootstrap_features", False)
        and type(params["max_features"]) is int
        and params["max_features"] > n_features
    ):
        reason = "Resolved max_features can't be greater than n_features when bootstrap_features=False"

        request.node.add_marker(pytest.mark.xfail(reason=reason, strict=True))


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(request, params, data_regression):
    x, y = data_regression["linear"]
    x = x[:, np.newaxis]

    dynamic_invalid_combinations(request, params, x)

    model = BaggingRegressor(**params)
    model.fit(x, y)

    assert model._is_fitted is True
