import pytest

from mlkit.decomposition import FactorAnalysis
from tests.utils import check_model_constraints, clamp, get_param_cases

# bound the arguments to achieve balance between good and xfailed
# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(
    FactorAnalysis,
    strategy="3-way",
    grid_overrides={
        "n_components": clamp(None, 3),
        "n_init": clamp(None, 2),
    },
)

KNOWN_VALIDATION_ERRORS = [
    "cannot be greater than min(n_samples, n_features)",
    "Expected 'noise_variance_init' of shape (n_features,)",
]


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_projection):
    x, _ = data_projection["linear"]["data"]

    check_model_constraints(
        FactorAnalysis, params, x, known_errors=KNOWN_VALIDATION_ERRORS
    )
