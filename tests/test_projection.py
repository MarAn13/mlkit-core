import numpy as np
import pytest

from mlkit.base import BaseProjection
from tests.utils import call_with_seed


@pytest.fixture(scope="module")
def context(projection_cls, data_projection):
    """Dynamically fit model and get metadata for the task."""
    x, y = data_projection["nonlinear"]["data"]

    model = call_with_seed(projection_cls)
    model.fit(x)

    return {
        "model": model,
        "x": x,
        "y": y,
    }


def test_model_init(context):
    """Check whether the model is fitted without errors."""
    model = context["model"]

    assert isinstance(model, BaseProjection), (
        f"Expected a projection, got {type(model)}"
    )

    assert hasattr(model, "_estimator_type"), (
        "Expected _estimator_type attribute to be present in the estimator"
    )
    assert model._estimator_type == "projection", (
        f"Expected _estimator_type='projection', got {model._estimator_type}"
    )


def test_transform(context):
    """Check whether the model can safely transform data."""
    model = context["model"]

    if not hasattr(model, "transform"):
        pytest.skip(
            f"Model {model.__class__.__name__} does not support transforming new data"
        )

    x = context["x"]

    x_t = model.transform(x)
    assert isinstance(x_t, np.ndarray), f"Expected np.ndarray, got {type(x_t)}"
    assert x_t.ndim == 2, f"Expected 2D np.ndarray, got {x_t.ndim}D"
    assert np.issubdtype(x_t.dtype, np.floating), (
        f"Expected floating-valued np.ndarray, got {x_t.dtype}"
    )


def test_inverse_transform(context):
    """Check whether the model can safely inverse-transform data."""
    model = context["model"]

    if not hasattr(model, "inverse_transform"):
        pytest.skip(
            f"Model {model.__class__.__name__} does not support inverse transformation of data"
        )

    x = context["x"]

    x_t = model.transform(x)
    x_it = model.inverse_transform(x_t)
    assert isinstance(x_it, np.ndarray), f"Expected np.ndarray, got {type(x_it)}"
    assert x_it.ndim == 2, f"Expected 2D np.ndarray, got {x_it.ndim}D"
    assert x_it.shape == x.shape, (
        f"Expected the same shape after transform + inverse-transform pipeline, got {x_it.shape}"
    )
    assert np.issubdtype(x_it.dtype, np.floating), (
        f"Expected floating-valued np.ndarray, got {x_it.dtype}"
    )
