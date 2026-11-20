import numpy as np
import pytest

from mlkit.base import BaseRegressor
from tests.utils import call_with_seed


@pytest.fixture(scope="module")
def context(regression_cls, data_regression):
    """Dynamically fit model and get metadata for the task."""
    x, y = data_regression["linear"]["data"]

    model = call_with_seed(regression_cls)
    model.fit(x, y)

    return {
        "model": model,
        "x": x,
        "y": y,
    }


def test_model_init(context):
    """Check whether the model is fitted without errors."""
    model = context["model"]

    assert isinstance(model, BaseRegressor), f"Expected a regressor, got {type(model)}"

    assert hasattr(model, "_estimator_type"), (
        "Expected _estimator_type attribute to be present in the estimator"
    )
    assert model._estimator_type == "regressor", (
        f"Expected _estimator_type='regressor', got {model._estimator_type}"
    )


def test_predict(context):
    model = context["model"]
    x = context["x"]
    n_samples = len(x)

    preds = model.predict(x)
    assert isinstance(preds, np.ndarray), f"Expected np.ndarray, got {type(preds)}"
    assert preds.ndim == 1, f"Expected 1D np.ndarray, got {preds.ndim}D"
    assert preds.shape == (n_samples,), (
        f"Expected {(n_samples,)} shape, got {preds.shape}"
    )
    assert np.issubdtype(preds.dtype, np.floating), (
        f"Expected floating-valued np.ndarray, got {preds.dtype}"
    )


def test_scoring(context):
    model = context["model"]
    x = context["x"]
    y = context["y"]

    score = model.score(x, y)
    assert isinstance(score, float), (
        f"Expected floating-valued scalar, got {type(score)}"
    )
    assert 0.0 <= score <= 1.0, f"Expected score in range [0.0, 1.0], got {score:.2f}"
