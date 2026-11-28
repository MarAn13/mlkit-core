import pytest

from mlkit.manifold import TSNE
from mlkit.metrics import pairwise_distances
from tests.utils import check_model_constraints, clamp, get_param_cases

# bound the arguments to boost the test performance
# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(
    TSNE,
    strategy="3-way",
    grid_overrides={
        "n_components": clamp(None, 10),
    },
)

KNOWN_VALIDATION_ERRORS = [
    "must be less than n_samples",
    "Expected init of shape (n_samples, n_components)",
]


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_projection):
    x, _ = data_projection["linear"]["data"]

    if params.get("metric") == "precomputed":
        x = pairwise_distances(x)

    check_model_constraints(TSNE, params, x, known_errors=KNOWN_VALIDATION_ERRORS)
