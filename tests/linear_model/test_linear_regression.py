import pytest

from mlkit.linear_model import LinearRegression
from tests.utils import check_model_constraints, get_param_cases

# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(
    LinearRegression,
    strategy="3-way",
    invalid_combinations=[
        {
            "mask": {"solver": "normal_eq", "penalty": "l1"},
            "raises": ValueError,
            "reason": "L1 penalty is not supported by the normal equations solver",
        },
    ],
)

KNOWN_VALIDATION_ERRORS = ["L1 penalty is only supported by the 'gradient' solver"]


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_regression):
    x, y = data_regression["linear"]["data"]

    model = check_model_constraints(
        LinearRegression, params, x, y, known_errors=KNOWN_VALIDATION_ERRORS
    )

    if not model.fit_intercept:
        assert getattr(model, "intercept_", 0.0) == 0.0, (
            "Expected zero intercept term when fit_intercept=False"
        )
