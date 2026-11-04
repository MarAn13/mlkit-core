import pytest

from mlkit.naive_bayes import BernoulliNB
from tests.utils import build_valid_param_grid, generate_cartesian_params

DYNAMIC_GRID = build_valid_param_grid(BernoulliNB)
TEST_CASES = generate_cartesian_params(DYNAMIC_GRID)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(request, params, data_classification_multiclass):
    x, y = data_classification_multiclass["linear"]

    # ensure non-negative for NB
    x -= x.min(axis=0)

    model = BernoulliNB(**params)
    model.fit(x, y)

    assert model._is_fitted is True


@pytest.fixture(params=["linear", "nonlinear"])
def context(request, data_classification_multiclass):
    """Dynamically fit model and get metadata for the task."""
    dataset_type = request.param
    x, y = data_classification_multiclass[dataset_type]

    # ensure non-negative for NB
    x -= x.min(axis=0)

    model = BernoulliNB()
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
