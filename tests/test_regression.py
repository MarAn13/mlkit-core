import numpy as np
import pytest


@pytest.fixture(params=["linear", "nonlinear"])
def context(request, regression_cls, data_regression):
    """Dynamically fit model and get metadata for the task."""
    dataset_type = request.param
    x, y = data_regression[dataset_type]
    # hardcoded dimension bump
    # remove after rewriting mlkit/data
    x = x[:, np.newaxis]

    model = regression_cls()
    model.fit(x, y)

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
    preds = context["model"].predict(context["x"])

    assert preds.shape == (context["x"].shape[0],), (
        f"Expected {(context['x'].shape[0],)}, got {preds.shape}"
    )
    assert np.issubdtype(preds.dtype, np.floating), (
        "Predictions must be floating-valued"
    )


def test_scoring(context):
    model, x, y = context["model"], context["x"], context["y"]

    score = model.score(x, y)
    assert isinstance(score, float), (
        f"Score must return a float scalar, got {type(score)}"
    )
    assert 0.0 <= score <= 1.0, (
        f"Score scalar must be in the range [0.0, 1.0], got {score:.2f}"
    )
