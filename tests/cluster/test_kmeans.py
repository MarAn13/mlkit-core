import pytest

from mlkit.cluster import KMeans
from tests.utils import build_valid_param_grid, generate_cartesian_params

INVALID_COMBINATIONS = []


DYNAMIC_GRID = build_valid_param_grid(KMeans)

VALUES_UPPER_LIMITS = {"n_clusters": 10, "n_init": 5}

for param, max_val in VALUES_UPPER_LIMITS.items():
    if param in DYNAMIC_GRID:
        limited_vals = [
            min(val, max_val) if isinstance(val, (int, float)) else val
            for val in DYNAMIC_GRID[param]
        ]
        DYNAMIC_GRID[param] = list(dict.fromkeys(limited_vals))


TEST_CASES = generate_cartesian_params(DYNAMIC_GRID, INVALID_COMBINATIONS)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_clustering):
    x, y = data_clustering["linear"]["data"]

    model = KMeans(**params)
    model.fit(x, y)

    assert model._is_fitted is True
