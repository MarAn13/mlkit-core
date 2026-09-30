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
