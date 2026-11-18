import pytest

from mlkit.decomposition import FastICA
from tests.utils import check_model_constraints, clamp, get_param_cases

# bound the arguments to achieve balance between good and xfailed
TEST_CASES = get_param_cases(
    FastICA,
    grid_overrides={
        "n_components": clamp(None, 2),
    },
)

KNOWN_VALIDATION_ERRORS = ["cannot be greater than min(n_samples, n_features)"]


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_projection):
    x, _ = data_projection["linear"]["data"]

    check_model_constraints(FastICA, params, x, known_errors=KNOWN_VALIDATION_ERRORS)
