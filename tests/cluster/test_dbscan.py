import pytest

from mlkit.cluster import DBSCAN
from tests.utils import check_model_constraints, get_param_cases

TEST_CASES = get_param_cases(DBSCAN)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_clustering):
    x, y = data_clustering["linear"]["data"]

    check_model_constraints(DBSCAN, params, x, y)
