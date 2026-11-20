import numpy as np
import pytest

from mlkit.base import BaseClassifier
from tests.utils import call_with_seed


@pytest.fixture(scope="module")
def binary_context(classifier_binary_cls, data_classification_binary):
    """Dynamically fit model and get metadata for the task."""
    x, y = data_classification_binary["linear"]["data"]

    # TODO: remove after tag support is added to the models and tests
    # hardcode forced non-negativity for NB
    is_naive_bayes = any(
        base.__name__ == "BaseNB" for base in classifier_binary_cls.__mro__
    )
    if is_naive_bayes:
        x = x - x.min(axis=0)

    model = call_with_seed(classifier_binary_cls)
    model.fit(x, y)

    return {
        "model": model,
        "x": x,
        "y": y,
        "classes": data_classification_binary["linear"]["classes"],
        "n_classes": data_classification_binary["linear"]["n_classes"],
    }


@pytest.fixture(scope="module")
def multiclass_context(classifier_multiclass_cls, data_classification_multiclass):
    """Dynamically fit model and get metadata for the task."""
    x, y = data_classification_multiclass["linear"]["data"]

    # TODO: remove after tag support is added to the models and tests
    # hardcode forced non-negativity for NB
    is_naive_bayes = any(
        base.__name__ == "BaseNB" for base in classifier_multiclass_cls.__mro__
    )
    if is_naive_bayes:
        x = x - x.min(axis=0)

    model = call_with_seed(classifier_multiclass_cls)
    model.fit(x, y)

    return {
        "model": model,
        "x": x,
        "y": y,
        "classes": data_classification_multiclass["linear"]["classes"],
        "n_classes": data_classification_multiclass["linear"]["n_classes"],
    }


def run_model_init(ctx):
    """Check whether the model is fitted without errors."""
    model = ctx["model"]

    assert isinstance(model, BaseClassifier), (
        f"Expected a classifier, got {type(model)}"
    )

    assert hasattr(model, "_estimator_type"), (
        "Expected _estimator_type attribute to be present in the estimator"
    )
    assert model._estimator_type == "classifier", (
        f"Expected _estimator_type='classifier', got {model._estimator_type}"
    )

    assert hasattr(model, "n_classes_"), (
        "Expected n_classes_ attribute to be present in the estimator"
    )
    assert isinstance(model.n_classes_, int) and not isinstance(
        model.n_classes_, bool
    ), (
        f"Expected n_classes_ attribute to be integer scalar, got {type(model.n_classes_)}"
    )
    assert model.n_classes_ > 0, "Expected positive n_classes_ attribute"

    assert hasattr(model, "classes_"), (
        "Expected classes_ attribute to be present in the estimator"
    )
    assert isinstance(model.classes_, np.ndarray), (
        "Expected classes_ attribute to be np.ndarray"
    )
    assert model.classes_.ndim == 1, (
        f"Expected classes_ attribute to be 1D np.ndarray, got {model.classes_.ndim}D"
    )


def run_predict(ctx):
    model = ctx["model"]
    x = ctx["x"]
    classes = ctx["classes"]
    n_samples = len(x)

    preds = model.predict(x)
    assert isinstance(preds, np.ndarray), f"Expected np.ndarray, got {type(preds)}"
    assert preds.ndim == 1, f"Expected 1D np.ndarray, got {preds.ndim}D"
    assert preds.shape == (n_samples,), (
        f"Expected {(n_samples,)} shape, got {preds.shape}"
    )
    assert (
        np.issubdtype(preds.dtype, np.integer)
        or np.issubdtype(preds.dtype, np.dtypes.StringDType)
        or np.issubdtype(preds.dtype, bool)
    ), f"Expected integer-valued, string or boolean labels, got {preds.dtype}"

    invalid_preds = preds[~np.isin(preds, classes)]
    assert invalid_preds.size == 0, (
        f"Found unexpected class labels ({np.unique(invalid_preds)}) not present in classes_ attribute ({classes})"
    )


def run_predict_proba(ctx):
    model = ctx["model"]

    if not hasattr(model, "predict_proba"):
        pytest.skip(
            f"Model {model.__class__.__name__} does not support probability estimation"
        )

    x = ctx["x"]
    n_classes = ctx["n_classes"]
    n_samples = len(x)

    proba = model.predict_proba(x)
    assert isinstance(proba, np.ndarray), f"Expected np.ndarray, got {type(proba)}"
    assert proba.ndim == 2, f"Expected 2D np.ndarray, got {proba.ndim}D"
    assert proba.shape == (n_samples, n_classes), (
        f"Expected {(n_samples, n_classes)} shape, got {proba.shape}"
    )
    assert np.issubdtype(proba.dtype, np.floating), (
        f"Expected floating-valued probabilities, got {proba.dtype}"
    )
    assert ((proba >= 0.0) & (proba <= 1.0)).all(), (
        f"Expected probabilities in range [0.0, 1.0], got [{proba.min():.1f}, {proba.max():.1f}] range"
    )

    proba_sum = np.sum(proba, axis=-1)
    mask_proba_sum = np.isclose(proba_sum, 1.0)
    assert mask_proba_sum.all(), (
        f"Expected probabilities to sum up to 1.0 class-wise for each sample, got {proba_sum[~mask_proba_sum]}"
    )


def run_predict_log_proba(ctx):
    model = ctx["model"]

    if not hasattr(model, "predict_log_proba"):
        pytest.skip(
            f"Model {model.__class__.__name__} does not support log-probability estimation"
        )

    x = ctx["x"]
    n_classes = ctx["n_classes"]
    n_samples = len(x)

    log_proba = model.predict_log_proba(x)
    assert isinstance(log_proba, np.ndarray), (
        f"Expected np.ndarray, got {type(log_proba)}"
    )
    assert log_proba.ndim == 2, f"Expected 2D np.ndarray, got {log_proba.ndim}D"
    assert log_proba.shape == (n_samples, n_classes), (
        f"Expected {(n_samples, n_classes)} shape, got {log_proba.shape}"
    )
    assert np.issubdtype(log_proba.dtype, np.floating), (
        f"Expected floating-valued log-probabilities, got {log_proba.dtype}"
    )
    assert (log_proba <= 0.0).all(), (
        f"Expected log-probabilities in range (-inf, 0.0], got [{log_proba.min():.1f}, {log_proba.max():.1f}] range"
    )

    # log-sum-exp check
    max_log = np.max(log_proba, axis=-1, keepdims=True)
    lse = np.squeeze(
        max_log + np.log(np.sum(np.exp(log_proba - max_log), axis=-1, keepdims=True)),
        axis=-1,
    )
    mask_lse_zero = np.isclose(lse, 0.0)
    assert mask_lse_zero.all(), (
        f"Expected probabilities to sum up to 1.0 (LSE should be 0.0), got LSE={lse[~mask_lse_zero]}"
    )


def run_decision_function(ctx):
    model = ctx["model"]

    if not hasattr(model, "decision_function"):
        pytest.skip(
            f"Model {model.__class__.__name__} does not support confidence score estimation"
        )

    x = ctx["x"]
    n_classes = ctx["n_classes"]
    n_samples = len(x)

    scores = model.decision_function(x)
    assert isinstance(scores, np.ndarray), f"Expected np.ndarray, got {type(scores)}"
    assert scores.ndim == 2 or (n_classes <= 2 and scores.ndim == 1), (
        f"Expected 1D np.ndarray in binary and 2D np.ndarray in multiclass case, got {scores.ndim}D with n_classes={n_classes}"
    )
    assert scores.shape == (n_samples, n_classes) or (
        n_classes == 2 and scores.shape == (n_samples,)
    ), (
        f"Expected {(n_samples, n_classes)} shape in multiclass or {(n_samples,)} shape in binary case, got {scores.shape} shape with n_classes={n_classes}"
    )
    assert np.issubdtype(scores.dtype, np.floating), (
        f"Expected floating-valued confidence scores, got {scores.dtype}"
    )


def run_scoring(ctx):
    model = ctx["model"]
    x = ctx["x"]
    y = ctx["y"]

    score = model.score(x, y)
    assert isinstance(score, float), (
        f"Expected floating-valued scalar score, got {type(score)}"
    )
    assert 0.0 <= score <= 1.0, (
        f"Expected scalar score in range [0.0, 1.0], got {score:.2f}"
    )


def test_binary_model_init(binary_context):
    run_model_init(binary_context)


def test_multiclass_model_init(multiclass_context):
    run_model_init(multiclass_context)


def test_binary_predict(binary_context):
    run_predict(binary_context)


def test_multiclass_predict(multiclass_context):
    run_predict(multiclass_context)


def test_binary_predict_proba(binary_context):
    run_predict_proba(binary_context)


def test_multiclass_predict_proba(multiclass_context):
    run_predict_proba(multiclass_context)


def test_binary_predict_log_proba(binary_context):
    run_predict_log_proba(binary_context)


def test_multiclass_predict_log_proba(multiclass_context):
    run_predict_log_proba(multiclass_context)


def test_binary_decision_function(binary_context):
    run_decision_function(binary_context)


def test_multiclass_decision_function(multiclass_context):
    run_decision_function(multiclass_context)


def test_binary_scoring(binary_context):
    run_scoring(binary_context)


def test_multiclass_scoring(multiclass_context):
    run_scoring(multiclass_context)
