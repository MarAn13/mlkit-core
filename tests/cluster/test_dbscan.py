import pytest

from mlkit.cluster import DBSCAN
from mlkit.metrics import pairwise_distances
from tests.utils import check_model_constraints, get_param_cases

# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(DBSCAN, strategy="3-way")


@pytest.fixture(scope="module")
def data_ctx(data_clustering):
    x, y = data_clustering["linear"]["data"]
    return x, y, pairwise_distances(x)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_ctx):
    x, y, x_dist = data_ctx
    x_data = x_dist if params.get("metric") == "precomputed" else x

    check_model_constraints(DBSCAN, params, x_data, y)
