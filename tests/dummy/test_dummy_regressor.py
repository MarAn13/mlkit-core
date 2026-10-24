import numpy as np
import pytest

from mlkit.dummy import DummyRegressor
from tests.utils import build_valid_param_grid, generate_cartesian_params

INVALID_COMBINATIONS = []
DYNAMIC_GRID = build_valid_param_grid(DummyRegressor)
TEST_CASES = generate_cartesian_params(DYNAMIC_GRID, INVALID_COMBINATIONS)


def dynamic_invalid_combinations(request, params):
    if (
        "strategy" in params
        and params["strategy"] == "constant"
        and params.get("constant", None) is None
    ):
        reason = "strategy='constant' requires constant parameter to be passed"
        request.node.add_marker(pytest.mark.xfail(reason=reason, strict=True))


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(request, params, data_regression):
    x, y = data_regression["linear"]
    x = x[:, np.newaxis]

    dynamic_invalid_combinations(request, params)

    model = DummyRegressor(**params)
    model.fit(x, y)

    assert model._is_fitted is True, "Expected fitted flag to be set"
    assert isinstance(model.constant_, int | float), (
        "constant_ attribute must be an integer- or floating-point scalar"
    )
