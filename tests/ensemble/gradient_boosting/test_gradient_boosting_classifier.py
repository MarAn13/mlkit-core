import pytest

from mlkit.ensemble import GradientBoostingClassifier
from tests.utils import build_valid_param_grid, generate_cartesian_params

INVALID_COMBINATIONS = []

DYNAMIC_GRID = build_valid_param_grid(GradientBoostingClassifier)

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


def dynamic_invalid_combinations(request, params):
    if "loss" in params and params["loss"] == "exponential":
        reason = f"loss ({params['loss']}) only supports binary classification"

        request.node.add_marker(pytest.mark.xfail(reason=reason, strict=True))


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(request, params, data_classification_multiclass):
    x, y = data_classification_multiclass["linear"]["data"]

    dynamic_invalid_combinations(request, params)

    model = GradientBoostingClassifier(**params)
    model.fit(x, y)

    assert model._is_fitted is True
