import pytest

from mlkit.cluster import KMeans
from tests.utils import check_model_constraints, clamp, get_param_cases

# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(
    KMeans,
    strategy="3-way",
    grid_overrides={
        "n_clusters": clamp(None, 10),
        "n_init": clamp(None, 5),
    },
)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_clustering):
    x, y = data_clustering["linear"]["data"]

    check_model_constraints(KMeans, params, x, y)
