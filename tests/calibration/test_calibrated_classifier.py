import itertools

import numpy as np
import pytest

from mlkit.calibration import CalibratedClassifier
from mlkit.linear_model import LogisticRegression
from mlkit.svm import SVC
from tests.utils import call_with_seed, check_model_constraints, get_param_cases

BASE_ESTIMATORS = [LogisticRegression, SVC]
METHODS = ["sigmoid", "temperature"]

# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(
    CalibratedClassifier,
    strategy="3-way",
    grid_overrides={
        "estimator": BASE_ESTIMATORS,
        "method": METHODS,
    },
    invalid_keys=["n_jobs"],
)

CTX_COMBINATIONS = list(itertools.product(BASE_ESTIMATORS, METHODS))
CTX_COMBO_IDS = [f"{est_cls.__name__}-{method}" for est_cls, method in CTX_COMBINATIONS]


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_classification_multiclass):
    x, y = data_classification_multiclass["linear"]["data"]
    run_params = {**params, "estimator": params["estimator"]()}

    check_model_constraints(CalibratedClassifier, run_params, x, y)


@pytest.fixture(scope="module", params=CTX_COMBINATIONS, ids=CTX_COMBO_IDS)
def ctx(request, data_classification_multiclass):
    est_cls, method = request.param
    x, y = data_classification_multiclass["linear"]["data"]

    calibrated_model = call_with_seed(
        CalibratedClassifier, estimator=call_with_seed(est_cls), method=method
    )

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
        f"Predictions must be integer-valued, got {preds.dtype}"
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
