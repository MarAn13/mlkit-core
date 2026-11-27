import pytest

from mlkit.tree import DecisionTreeRegressor
from tests.utils import check_model_constraints, get_param_cases

TEST_CASES = get_param_cases(DecisionTreeRegressor, strategy="3-way")


# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_regression):
    x, y = data_regression["linear"]["data"]

    check_model_constraints(DecisionTreeRegressor, params, x, y)
