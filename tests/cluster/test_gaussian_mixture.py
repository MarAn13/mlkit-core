import pytest

from mlkit.cluster import GaussianMixture
from tests.utils import check_model_constraints, get_param_cases


def cap_at(max_val: int):
    return lambda vals: list(dict.fromkeys(min(v, max_val) for v in vals))


TEST_CASES = get_param_cases(
    GaussianMixture,
    grid_overrides={
        "n_components": cap_at(10),
        "n_init": cap_at(5),
        "max_iter": cap_at(5),
    },
)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_clustering):
    x, y = data_clustering["linear"]["data"]

    check_model_constraints(GaussianMixture, params, x, y)
