import numpy as np
import pytest

from mlkit.preprocessing import StandardScaler
from tests.utils import call_with_seed, check_model_constraints, get_param_cases

# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(StandardScaler, strategy="3-way")


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_regression):
    x, _ = data_regression["linear"]["data"]

    check_model_constraints(StandardScaler, params, x)


def test_transform(data_regression):
    """Check whether the model can safely transform data."""
    x, _ = data_regression["linear"]["data"]

    model = call_with_seed(StandardScaler)
    model.fit(x)

    x_t = model.transform(x)
    assert x.shape == x_t.shape, (
        "Expected x shape to be consistent before and after transformation"
    )
    assert np.issubdtype(x_t.dtype, np.floating), (
        "Expected floating-valued x after transformation"
    )

    x_it = model.inverse_transform(x_t)
    assert x.shape == x_it.shape, (
        "Expected x shape to be consistent before and after inverse transformation"
    )
    assert np.issubdtype(x_it.dtype, np.floating), (
        "Expected integer-valued x after inverse transformation"
    )
    assert np.allclose(x, x_it), (
        "Expected lossless transformation-inverse transformation pipeline"
    )
