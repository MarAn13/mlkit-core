import pytest

from mlkit.dummy import DummyRegressor
from tests.utils import check_model_constraints, get_param_cases

# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(DummyRegressor, strategy="3-way")

KNOWN_VALIDATION_ERRORS = [
    "'quantile' was specified but the quantile was not provided",
    "'constant' was specified but the constant was not provided",
]


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_regression):
    x, y = data_regression["linear"]["data"]

    model = check_model_constraints(
        DummyRegressor, params, x, y, known_errors=KNOWN_VALIDATION_ERRORS
    )

    assert isinstance(model.constant_, (int, float)), (
        "constant_ attribute must be an integer- or floating-valued scalar"
    )
