import pytest

from mlkit.discriminant_analysis import LDA
from tests.utils import build_valid_param_grid, generate_cartesian_params

INVALID_COMBINATIONS = []


DYNAMIC_GRID = build_valid_param_grid(LDA)
TEST_CASES = generate_cartesian_params(DYNAMIC_GRID, INVALID_COMBINATIONS)


def dynamic_invalid_combinations(request, params, n_classes, n_features):
    if params.get("n_components", None) is not None and params["n_components"] > min(
        n_classes - 1, n_features
    ):
        reason = "n_components must be <= min(n_classes-1, n_features)"
        request.node.add_marker(pytest.mark.xfail(reason=reason, strict=True))


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(request, params, data_classification_multiclass):
    x, y = data_classification_multiclass["linear"]
    n_classes = data_classification_multiclass["n_classes"]
    n_features = x.shape[1]

    dynamic_invalid_combinations(request, params, n_classes, n_features)

    model = LDA(**params)
    model.fit(x, y)

    assert model._is_fitted is True


@pytest.fixture(params=["linear", "nonlinear"])
def context(request, data_classification_multiclass):
    """Dynamically fit model and get metadata for the task."""
    dataset_type = request.param
    x, y = data_classification_multiclass[dataset_type]

    model = LDA()
    model.fit(x, y)

    return {
        "model": model,
        "x": x,
        "y": y,
        "dataset_type": dataset_type,
    }


def test_transform(context):
    """Check whether the model can safely transform data."""
    model = context["model"]
    x = context["x"]

    model.transform(x)
