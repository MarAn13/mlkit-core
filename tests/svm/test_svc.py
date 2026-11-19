import pytest

from mlkit.svm import SVC
from tests.utils import check_model_constraints, get_param_cases

TEST_CASES = get_param_cases(SVC)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_classification_multiclass):
    x, y = data_classification_multiclass["linear"]["data"]

    check_model_constraints(SVC, params, x, y)
