import pytest

from mlkit.ensemble import AdaBoostRegressor
from tests.utils import check_model_constraints, clamp, get_param_cases

# bound the arguments to boost the test performance
TEST_CASES = get_param_cases(
    AdaBoostRegressor,
    grid_overrides={
        "n_estimators": clamp(None, 10),
    },
)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_regression):
    x, y = data_regression["linear"]["data"]

    check_model_constraints(AdaBoostRegressor, params, x, y)
