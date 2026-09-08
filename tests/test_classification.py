import numpy as np
import pytest


@pytest.fixture(params=["linear", "nonlinear"])
def binary_context(request, classifier_binary_cls, data_classification_binary):
    """Dynamically fit model and get metadata for the task."""
    dataset_type = request.param
    x, y = data_classification_binary[dataset_type]

    model = classifier_binary_cls()
    model.fit(x, y)

    classes = np.unique(y)

    return {
        "model": model,
        "x": x,
        "y": y,
        "classes": classes,
        "n_classes": len(classes),
        "dataset_type": dataset_type,
    }


@pytest.fixture(params=["linear", "nonlinear"])
def multiclass_context(
    request, classifier_multiclass_cls, data_classification_multiclass
):
    """Dynamically fit model and get metadata for the task."""
    dataset_type = request.param
    x, y = data_classification_multiclass[dataset_type]

    model = classifier_multiclass_cls()
    model.fit(x, y)

    classes = np.unique(y)

    return {
        "model": model,
        "x": x,
        "y": y,
        "classes": classes,
        "n_classes": len(classes),
        "dataset_type": dataset_type,
    }


def check_svm_probability_enabled(model) -> None:
    """Check whether the probability calculation is turned on for SVM models. Skip the test otherwise."""
    if hasattr(model, "probability") and not getattr(model, "probability", False):
        pytest.skip(
            f"Method is disabled for {model.__class__.__name__} because probability=False"
        )


def run_model_init(ctx):
    """Check whether the model is fitted without errors."""
    model = ctx["model"]

    assert model is not None, f"Expected a model object, got {model}"
    assert hasattr(model, "classes_"), "After fit 'classes_' attribute must appear."
    assert getattr(model, "is_fitted_", False), (
        "After fit 'is_fitted_' attribute must be True."
    )


def run_predict(ctx):
    preds = ctx["model"].predict(ctx["x"])

    assert preds.shape == (ctx["x"].shape[0],), (
        f"Expected {(ctx['x'].shape[0],)}, got {preds.shape}"
    )
    assert np.issubdtype(preds.dtype, np.integer), (
        "Predictions must be integer-valued labels"
    )

    invalid_preds = preds[~np.isin(preds, ctx["classes"])]
    assert len(invalid_preds) == 0, (
        f"Found unexpected class labels {np.unique(invalid_preds)} not present in {ctx['classes']}"
    )


def run_predict_proba(ctx):
    check_svm_probability_enabled(ctx["model"])
    try:
        proba = ctx["model"].predict_proba(ctx["x"])
        assert proba.shape == (ctx["x"].shape[0], ctx["n_classes"]), (
            f"Expected {(ctx['x'].shape[0], ctx['n_classes'])}, got {proba.shape}"
        )
        assert np.issubdtype(proba.dtype, np.floating), (
            "Probabilities must be floating-valued probabilities"
        )
        assert ((proba >= 0.0) & (proba <= 1.0)).all(), (
            f"Probabilities must be in the range [0.0, 1.0], got [{proba.min():.1f}, {proba.max():.1f}]"
        )

        proba_sum = np.sum(proba, axis=-1)
        mask_proba_sum = np.isclose(proba_sum, 1.0)
        assert mask_proba_sum.all(), (
            f"Probabilities must sum to 1.0 class-wise for each sample, got {proba_sum[~mask_proba_sum]}"
        )
    except NotImplementedError:
        pytest.skip(
            f"Method predict_proba is not supported by {ctx['model'].__class__.__name__}"
        )


def run_predict_log_proba(ctx):
    check_svm_probability_enabled(ctx["model"])
    try:
        log_proba = ctx["model"].predict_log_proba(ctx["x"])
        assert log_proba.shape == (ctx["x"].shape[0], ctx["n_classes"]), (
            f"Expected {(ctx['x'].shape[0], ctx['n_classes'])}, got {log_proba.shape}"
        )
        assert np.issubdtype(log_proba.dtype, np.floating), (
            f"Log-probabilities must be floating-valued, got {log_proba.dtype}"
        )
        assert (log_proba <= 0.0).all(), (
            f"Log-probabilities must be in the range (-inf, 0.0], got [{log_proba.min():.1f}, {log_proba.max():.1f}]"
        )

        # log-sum-exp check
        max_log = np.max(log_proba, axis=-1, keepdims=True)
        lse = np.squeeze(
            max_log
            + np.log(np.sum(np.exp(log_proba - max_log), axis=-1, keepdims=True)),
            axis=-1,
        )
        mask_lse_zero = np.isclose(lse, 0.0)
        assert mask_lse_zero.all(), (
            f"Log-probabilities must sum to 1.0 (LSE should be 0.0), got LSE={lse[~mask_lse_zero]}"
        )
    except NotImplementedError:
        pytest.skip(
            f"Method predict_log_proba is not supported by {ctx['model'].__class__.__name__}"
        )


def run_scoring(ctx):
    model, x, y = ctx["model"], ctx["x"], ctx["y"]

    score = model.score(x, y)
    assert isinstance(score, float), (
        f"Score must return a float scalar, got {type(score)}"
    )
    assert 0.0 <= score <= 1.0, (
        f"Score scalar must be in the range [0.0, 1.0], got {score:.2f}"
    )

    random_threshold = (1.0 / ctx["n_classes"]) - 0.05
    assert random_threshold <= score <= 1.0, (
        f"Score scalar must be better than a random choice ({random_threshold:.2f}) for test data, got {score:.2f}"
    )


def test_binary_model_init(binary_context):
    run_model_init(binary_context)


def test_binary_predict(binary_context):
    run_predict(binary_context)


def test_binary_predict_proba(binary_context):
    run_predict_proba(binary_context)


def test_binary_predict_log_proba(binary_context):
    run_predict_log_proba(binary_context)


def test_binary_scoring(binary_context):
    run_scoring(binary_context)


def test_multiclass_model_init(multiclass_context):
    run_model_init(multiclass_context)


def test_multiclass_predict(multiclass_context):
    run_predict(multiclass_context)


def test_multiclass_predict_proba(multiclass_context):
    run_predict_proba(multiclass_context)


def test_multiclass_predict_log_proba(multiclass_context):
    run_predict_log_proba(multiclass_context)


def test_multiclass_scoring(multiclass_context):
    run_scoring(multiclass_context)
