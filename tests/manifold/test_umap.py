import pytest

from mlkit.manifold import UMAP
from tests.utils import build_valid_param_grid, generate_cartesian_params

INVALID_COMBINATIONS = []


DYNAMIC_GRID = build_valid_param_grid(UMAP)

VALUES_UPPER_LIMITS = {"n_components": 10}

for param, max_val in VALUES_UPPER_LIMITS.items():
    if param in DYNAMIC_GRID:
        limited_vals = [min(val, max_val) for val in DYNAMIC_GRID[param]]
        DYNAMIC_GRID[param] = list(dict.fromkeys(limited_vals))


TEST_CASES = generate_cartesian_params(DYNAMIC_GRID, INVALID_COMBINATIONS)


def dynamic_invalid_combinations(request, params, x):
    n_samples = x.shape[0]
    if "n_components" in params and params["n_components"] >= n_samples:
        reason = f"n_components ({params['n_components']}) must be less than n_samples ({n_samples})"
        request.node.add_marker(pytest.mark.xfail(reason=reason, strict=True))


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(request, params, data_projection):
    x, _ = data_projection["linear"]["data"]

    dynamic_invalid_combinations(request, params, x)

    model = UMAP(**params)
    model.fit(x)

    assert model._is_fitted is True
