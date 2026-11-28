import numpy as np
import pytest

from mlkit.linear_model import LogisticRegression
from tests.utils import call_with_seed, check_model_constraints, get_param_cases

# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(LogisticRegression, strategy="3-way")


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_classification_multiclass):
    x, y = data_classification_multiclass["linear"]["data"]

    model = check_model_constraints(LogisticRegression, params, x, y)

    if not model.fit_intercept:
        assert np.allclose(getattr(model, "intercept_", 0.0), 0.0), (
            "Expected zero intercept term when fit_intercept=False"
        )


def test_warm_start(data_classification_multiclass):
    """Check whether the model can safely warm start."""
    x, y = data_classification_multiclass["nonlinear"]["data"]

    model = call_with_seed(
        LogisticRegression, max_iter=5, fit_intercept=True, warm_start=True
    )
    model.fit(x, y)
    initial_intercept, initial_theta = model.intercept_.copy(), model.theta_.copy()

    model.fit(x, y)
    warm_intercept, warm_theta = model.intercept_.copy(), model.theta_.copy()

    assert not np.allclose(initial_intercept, warm_intercept), (
        "Expected intercept to continue updating after warm start run"
    )
    assert not np.allclose(initial_theta, warm_theta), (
        "Expected theta to continue updating after warm start run"
    )

    cold_model = call_with_seed(
        LogisticRegression, max_iter=5, fit_intercept=True, warm_start=False
    )
    cold_model.fit(x, y)
    cold_model.fit(x, y)

    assert not np.allclose(warm_intercept, cold_model.intercept_), (
        "Expected warm start intercept to differ from cold start intercept"
    )
    assert not np.allclose(warm_theta, cold_model.theta_), (
        "Expected warm start theta to differ from cold start theta"
    )
