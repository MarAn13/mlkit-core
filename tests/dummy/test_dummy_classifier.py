import numpy as np
import pytest

from mlkit.dummy import DummyClassifier
from tests.utils import check_model_constraints, get_param_cases

# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(DummyClassifier, strategy="3-way")

KNOWN_VALIDATION_ERRORS = [
    "'constant' was specified but the constant was not provided",
    "'constant' was specified but the provided constant does not appear in class labels",
]


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_classification_multiclass):
    x, y = data_classification_multiclass["linear"]["data"]

    model = check_model_constraints(
        DummyClassifier, params, x, y, known_errors=KNOWN_VALIDATION_ERRORS
    )

    assert np.issubdtype(model.class_prior_.dtype, np.floating), (
        f"Expected floating-valued priors, got {model.class_prior_.dtype}"
    )
