import pytest

from mlkit.svm import SVC
from tests.utils import build_valid_param_grid, generate_cartesian_params

INVALID_COMBINATIONS = []


DYNAMIC_GRID = build_valid_param_grid(SVC)
TEST_CASES = generate_cartesian_params(DYNAMIC_GRID, INVALID_COMBINATIONS)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_classification_multiclass):
    x, y = data_classification_multiclass["linear"]["data"]

    model = SVC(**params)
    model.fit(x, y)

    assert model._is_fitted is True
