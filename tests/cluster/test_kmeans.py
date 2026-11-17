import pytest

from mlkit.cluster import KMeans
from tests.utils import check_model_constraints, clamp, get_param_cases

TEST_CASES = get_param_cases(
    KMeans,
    grid_overrides={
        "n_clusters": clamp(None, 10),
        "n_init": clamp(None, 5),
    },
)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_clustering):
    x, y = data_clustering["linear"]["data"]

    check_model_constraints(KMeans, params, x, y)
