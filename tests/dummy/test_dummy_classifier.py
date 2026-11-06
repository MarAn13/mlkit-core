import numpy as np
import pytest

from mlkit.dummy import DummyClassifier
from tests.utils import build_valid_param_grid, generate_cartesian_params

INVALID_COMBINATIONS = []


DYNAMIC_GRID = build_valid_param_grid(DummyClassifier)
TEST_CASES = generate_cartesian_params(DYNAMIC_GRID, INVALID_COMBINATIONS)


def dynamic_invalid_combinations(request, params):
    if (
        "strategy" in params
        and params["strategy"] == "constant"
        and params.get("constant", None) is None
    ):
        reason = "strategy='constant' requires constant parameter to be passed"
        request.node.add_marker(pytest.mark.xfail(reason=reason, strict=True))


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(request, params, data_classification_multiclass):
    x, y = data_classification_multiclass["linear"]["data"]

    dynamic_invalid_combinations(request, params)

    model = DummyClassifier(**params)
    model.fit(x, y)

    assert model._is_fitted is True, "Expected fitted flag to be set"
    assert np.issubdtype(model.class_prior_.dtype, np.floating), (
        f"Expected floating-valued priors, got {model.class_prior_.dtype}"
    )
