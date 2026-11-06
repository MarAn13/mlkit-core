import numpy as np
import pytest

from mlkit.linear_model import LogisticRegression
from tests.utils import build_valid_param_grid, generate_cartesian_params

INVALID_COMBINATIONS = []


DYNAMIC_GRID = build_valid_param_grid(LogisticRegression)
TEST_CASES = generate_cartesian_params(DYNAMIC_GRID, INVALID_COMBINATIONS)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_classification_multiclass):
    x, y = data_classification_multiclass["linear"]["data"]

    model = LogisticRegression(**params)
    model.fit(x, y)

    assert model._is_fitted is True

    if params.get("fit_intercept") is False:
        assert np.allclose(getattr(model, "intercept_", 0.0), 0.0)
