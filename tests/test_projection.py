import pytest

from mlkit.base import InverseTransformerMixin, TransformerMixin


@pytest.fixture(params=["linear", "nonlinear"])
def context(request, projection_cls, data_projection):
    """Dynamically fit model and get metadata for the task."""
    dataset_type = request.param
    x, y = data_projection[dataset_type]

    model = projection_cls()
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


def test_transform(context):
    """Check whether the model can safely transform data."""
    model = context["model"]

    if not isinstance(model, TransformerMixin):
        pytest.skip(f"Model {model.__class__.__name__} does not implement 'transform'")

    x = context["x"]
    model.transform(x)


def test_inverse_transform(context):
    """Check whether the model can safely inverse-transform data."""
    model = context["model"]

    if not isinstance(model, InverseTransformerMixin):
        pytest.skip(
            f"Model {model.__class__.__name__} does not implement 'inverse_transform'"
        )

    x = context["x"]
    x_t = model.transform(x)
    model.inverse_transform(x_t)
