import numpy as np
import pytest

from mlkit.naive_bayes import BernoulliNB
from tests.utils import call_with_seed, check_model_constraints, get_param_cases

# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(BernoulliNB, strategy="3-way")

KNOWN_VALIDATION_ERRORS = [
    "Expected non-negative values in x",
    "Expected boolean features when binarize=None",
    "Expected floating-point alpha or alpha of shape (n_features,)",
    "Expected class_prior of shape (n_classes,)",
    "Expected class_prior to sum up to 1.0",
]


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_classification_multiclass):
    x, y = data_classification_multiclass["linear"]["data"]

    # ensure non-negative for NB
    x = x - x.min(axis=0)

    check_model_constraints(
        BernoulliNB, params, x, y, known_errors=KNOWN_VALIDATION_ERRORS
    )


def test_predict_joint_log_proba(data_classification_multiclass):
    x, y = data_classification_multiclass["linear"]["data"]
    n_classes = data_classification_multiclass["linear"]["n_classes"]
    n_samples = len(x)

    # ensure non-negative for NB
    x = x - x.min(axis=0)

    model = call_with_seed(BernoulliNB)
    model.fit(x, y)

    joint_log_proba = model.predict_joint_log_proba(x)
    assert isinstance(joint_log_proba, np.ndarray), "Expected np.ndarray"
    assert joint_log_proba.ndim == 2, (
        f"Expected 2D np.ndarray, got {joint_log_proba.ndim}D"
    )
    assert joint_log_proba.shape == (n_samples, n_classes), (
        f"Expected np.ndarray of shape {n_samples, n_classes}, got {joint_log_proba.shape}"
    )
    assert np.issubdtype(joint_log_proba.dtype, np.floating), (
        f"Expected floating-valued np.ndarray, got {joint_log_proba.dtype}"
    )
