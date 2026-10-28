import pytest

from mlkit.naive_bayes import MultinomialNB
from tests.utils import build_valid_param_grid, generate_cartesian_params

INVALID_COMBINATIONS = []


DYNAMIC_GRID = build_valid_param_grid(MultinomialNB)
TEST_CASES = generate_cartesian_params(DYNAMIC_GRID, INVALID_COMBINATIONS)


def dynamic_invalid_combinations(request, x):
    if (x < 0.0).any():
        reason = "x values must be non-negative"
        request.node.add_marker(pytest.mark.xfail(reason=reason, strict=True))


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(request, params, data_classification_multiclass):
    x, y = data_classification_multiclass["linear"]

    dynamic_invalid_combinations(request, x)

    model = MultinomialNB(**params)
    model.fit(x, y)

    assert model._is_fitted is True


@pytest.fixture(params=["linear", "nonlinear"])
def context(request, data_classification_multiclass):
    """Dynamically fit model and get metadata for the task."""
    dataset_type = request.param
    x, y = data_classification_multiclass[dataset_type]

    model = MultinomialNB()
    model.fit(x, y)

    return {
        "model": model,
        "x": x,
        "y": y,
        "dataset_type": dataset_type,
    }


def test_predict_joint_log_proba(context):
    model = context["model"]
    x = context["x"]

    model.predict_joint_log_proba(x)
