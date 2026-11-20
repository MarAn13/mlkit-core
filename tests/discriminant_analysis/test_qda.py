import pytest

from mlkit.discriminant_analysis import QDA
from tests.utils import check_model_constraints, get_param_cases

TEST_CASES = get_param_cases(QDA)

KNOWN_VALIDATION_ERRORS = ["Expected priors to sum up to 1.0"]


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_classification_multiclass):
    x, y = data_classification_multiclass["linear"]["data"]

    check_model_constraints(QDA, params, x, y, known_errors=KNOWN_VALIDATION_ERRORS)
