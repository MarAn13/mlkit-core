import pytest

from mlkit.linear_model import LWLR
from tests.utils import check_model_constraints, get_param_cases

TEST_CASES = get_param_cases(LWLR)


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_regression):
    x, y = data_regression["linear"]["data"]

    check_model_constraints(LWLR, params, x, y)
