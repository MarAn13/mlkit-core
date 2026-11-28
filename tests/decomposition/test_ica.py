import pytest

from mlkit.decomposition import ICA
from tests.utils import check_model_constraints, clamp, get_param_cases

# bound the arguments to achieve balance between good and xfailed
# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(
    ICA,
    strategy="3-way",
    grid_overrides={
        "n_components": clamp(None, 2),
    },
)

KNOWN_VALIDATION_ERRORS = [
    "cannot be greater than min(n_samples, n_features)",
    "Expected w_init of shape (n_components, n_features)",
]


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_projection):
    x, _ = data_projection["linear"]["data"]

    check_model_constraints(ICA, params, x, known_errors=KNOWN_VALIDATION_ERRORS)
