import numpy as np
import pytest


@pytest.fixture(params=["linear", "nonlinear"])
def context(request, clustering_cls, data_clustering):
    """Dynamically fit model and get metadata for the task."""
    dataset_type = request.param
    x, y = data_clustering[dataset_type]

    model = clustering_cls()
    model.fit(x)

    return {
        "model": model,
        "x": x,
        "y": y,
        "dataset_type": dataset_type,
    }


def test_model_init(context):
    """Check whether the model is fitted without errors."""
    model = context["model"]

    assert model is not None, f"Expected a model object, got {model}"
    assert getattr(model, "_is_fitted", False), (
        "After fit '_is_fitted' attribute must be True"
    )


def test_predict(context):
    model = context["model"]
    if hasattr(model, "predict"):
        preds = model.predict(context["x"])
    else:
        preds = model.fit_predict(context["x"])

    assert preds.shape == (context["x"].shape[0],), (
        f"Expected {(context['x'].shape[0],)}, got {preds.shape}"
    )
    assert np.issubdtype(preds.dtype, np.integer), "Predictions must be integer-valued"
