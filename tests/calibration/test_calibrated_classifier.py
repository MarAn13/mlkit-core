import itertools

import numpy as np
import pytest

from mlkit.calibration import CalibratedClassifier
from mlkit.linear_model import LogisticRegression
from mlkit.svm import SVC
from tests.utils import build_valid_param_grid, generate_cartesian_params

DYNAMIC_GRID = build_valid_param_grid(CalibratedClassifier)

MODELS_MAPPING = {"LogisticRegression": LogisticRegression(), "SVC": SVC()}
DYNAMIC_GRID["estimator"] = list(MODELS_MAPPING.keys())

DYNAMIC_GRID["method"] = ["sigmoid", "temperature"]

SKIP_ARGS = ["n_jobs"]
TEST_CASES = generate_cartesian_params(DYNAMIC_GRID, invalid_keys=SKIP_ARGS)

CTX_COMBINATIONS = list(
    itertools.product(DYNAMIC_GRID["estimator"], ["sigmoid", "temperature"])
)
CTX_COMBO_IDS = [f"{est}-{method}" for est, method in CTX_COMBINATIONS]


@pytest.fixture(scope="module", params=CTX_COMBINATIONS, ids=CTX_COMBO_IDS)
def ctx(request, data_classification_multiclass):
    model_name, method = request.param

    base_estimator = MODELS_MAPPING[model_name]

    x, y = data_classification_multiclass["linear"]["data"]

    calibrated_model = CalibratedClassifier(estimator=base_estimator, method=method)
    calibrated_model.fit(x, y)

    return {
        "model": calibrated_model,
        "x": x,
        "y": y,
        "n_classes": data_classification_multiclass["linear"]["n_classes"],
    }


def test_predict(ctx):
    model = ctx["model"]
    x = ctx["x"]

    preds = model.predict(x)

    n_samples = x.shape[0]
    assert preds.shape == (n_samples,), (
        f"Expected predictions of shape ({n_samples},), got {preds.shape}"
    )
    assert np.issubdtype(preds.dtype, np.integer), (
        f"Probabilities must be integer-valued, got {preds.dtype}"
    )


def test_predict_proba(ctx):
    model = ctx["model"]
    x = ctx["x"]
    n_classes = ctx["n_classes"]
    n_samples = len(x)

    proba = model.predict_proba(x)

    assert proba.ndim == 2, f"Expected 2D probabilities, got {proba.ndim}D"
    assert proba.shape == (n_samples, n_classes), (
        f"Expected probabilities of shape ({n_samples}, {n_classes}), got {proba.shape}"
    )
    assert np.issubdtype(proba.dtype, np.floating), (
        f"Probabilities must be floating-valued, got {proba.dtype}"
    )
    assert np.allclose(proba.sum(axis=1), 1.0), (
        "Expected probabilities to sum to 1.0 (class-wise)"
    )


def test_predict_log_proba(ctx):
    model = ctx["model"]
    x = ctx["x"]
    n_classes = ctx["n_classes"]
    n_samples = len(x)

    log_proba = model.predict_log_proba(x)
    assert log_proba.shape == (n_samples, n_classes), (
        f"Expected log-probabilities of shape {(n_samples, n_classes)}, got {log_proba.shape}"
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
        max_log + np.log(np.sum(np.exp(log_proba - max_log), axis=-1, keepdims=True)),
        axis=-1,
    )
    mask_lse_zero = np.isclose(lse, 0.0)
    assert mask_lse_zero.all(), (
        f"Probabilities must sum to 1.0 (LSE should be 0.0), got LSE={lse[~mask_lse_zero]}"
    )


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_classification_multiclass):
    x, y = data_classification_multiclass["linear"]["data"]

    run_params = params.copy()
    model_name = run_params["estimator"]
    run_params["estimator"] = MODELS_MAPPING[model_name]

    model = CalibratedClassifier(**run_params)
    model.fit(x, y)

    assert model._is_fitted is True
