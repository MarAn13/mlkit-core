import numpy as np
import pytest

from mlkit.base import BaseClusterer
from tests.utils import call_with_seed


@pytest.fixture(scope="module")
def context(clustering_cls, data_clustering):
    """Dynamically fit model and get metadata for the task."""
    x, y = data_clustering["linear"]["data"]

    model = call_with_seed(clustering_cls)
    model.fit(x)

    return {
        "model": model,
        "x": x,
        "y": y,
    }


def test_model_init(context):
    """Check whether the model is fitted without errors."""
    model = context["model"]

    assert isinstance(model, BaseClusterer), f"Expected a clusterer, got {type(model)}"

    assert hasattr(model, "_estimator_type"), (
        "Expected _estimator_type attribute to be present in the estimator"
    )
    assert model._estimator_type == "clusterer", (
        f"Expected _estimator_type='clusterer', got {model._estimator_type}"
    )


def test_predict(context):
    model = context["model"]
    x = context["x"]
    n_samples = len(x)

    if hasattr(model, "predict"):
        preds = model.predict(x)
    else:
        preds = model.fit_predict(x)

    assert isinstance(preds, np.ndarray), f"Expected np.ndarray, got {type(preds)}"
    assert preds.ndim == 1, f"Expected 1D np.ndarray, got {preds.ndim}D"
    assert preds.shape == (n_samples,), (
        f"Expected {(n_samples,)} shape, got {preds.shape}"
    )
    assert np.issubdtype(preds.dtype, np.integer), (
        f"Expected integer-valued cluster labels, got {preds.dtype}"
    )
