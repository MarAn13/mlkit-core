import pytest

from mlkit.decomposition import FactorAnalysis
from tests.utils import build_valid_param_grid, generate_cartesian_params

INVALID_COMBINATIONS = []


DYNAMIC_GRID = build_valid_param_grid(FactorAnalysis)

VALUES_UPPER_LIMITS = {"n_components": 10, "n_init": 2}

for param, max_val in VALUES_UPPER_LIMITS.items():
    if param in DYNAMIC_GRID:
        limited_vals = [min(val, max_val) for val in DYNAMIC_GRID[param]]
        DYNAMIC_GRID[param] = list(dict.fromkeys(limited_vals))


TEST_CASES = generate_cartesian_params(DYNAMIC_GRID, INVALID_COMBINATIONS)


def dynamic_invalid_combinations(request, params, x):
    n_samples, n_features = x.shape
    if "n_components" in params and params["n_components"] > min(n_samples, n_features):
        reason = (
            f"n_components ({params['n_components']}) > min({n_samples}, {n_features})"
        )

        request.node.add_marker(pytest.mark.xfail(reason=reason, strict=True))


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(request, params, data_projection):
    x, _ = data_projection["linear"]["data"]

    dynamic_invalid_combinations(request, params, x)

    model = FactorAnalysis(**params)
    model.fit(x)

    assert model._is_fitted is True
