import pytest

from mlkit.ensemble import AdaBoostClassifier
from tests.utils import check_model_constraints, clamp, get_param_cases

# bound the arguments to boost the test performance
TEST_CASES = get_param_cases(
    AdaBoostClassifier,
    grid_overrides={
        "n_estimators": clamp(None, 10),
    },
)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_classification_multiclass):
    x, y = data_classification_multiclass["linear"]["data"]

    check_model_constraints(AdaBoostClassifier, params, x, y)
