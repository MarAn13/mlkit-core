import pytest

from mlkit.discriminant_analysis import QDA
from tests.utils import build_valid_param_grid, generate_cartesian_params

INVALID_COMBINATIONS = []


DYNAMIC_GRID = build_valid_param_grid(QDA)
TEST_CASES = generate_cartesian_params(DYNAMIC_GRID, INVALID_COMBINATIONS)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_classification_multiclass):
    x, y = data_classification_multiclass["linear"]["data"]

    model = QDA(**params)
    model.fit(x, y)

    assert model._is_fitted is True
