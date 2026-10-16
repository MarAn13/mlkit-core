import numpy as np
import pytest

from mlkit.tree import DecisionTreeRegressor
from tests.utils import build_valid_param_grid, generate_cartesian_params

INVALID_COMBINATIONS = []


DYNAMIC_GRID = build_valid_param_grid(DecisionTreeRegressor)
TEST_CASES = generate_cartesian_params(DYNAMIC_GRID, INVALID_COMBINATIONS)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_regression):
    x, y = data_regression["linear"]
    x = x[:, np.newaxis]

    model = DecisionTreeRegressor(**params)
    model.fit(x, y)

    assert model._is_fitted is True
