import pytest

from mlkit.ensemble import HistGradientBoostingRegressor
from tests.utils import call_with_seed, check_model_constraints, clamp, get_param_cases

# bound the arguments to boost the test performance
# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(
    HistGradientBoostingRegressor,
    strategy="3-way",
    grid_overrides={
        "max_iter": clamp(None, 10),
    },
)

KNOWN_VALIDATION_ERRORS = ["Both x_val and y_val are expected to be passed"]


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_regression):
    x, y = data_regression["linear"]["data"]

    check_model_constraints(
        HistGradientBoostingRegressor,
        params,
        x,
        y,
        known_errors=KNOWN_VALIDATION_ERRORS,
    )


def test_warm_start(data_regression):
    """Check whether the model can safely warm start."""
    x, y = data_regression["linear"]["data"]

    model = call_with_seed(HistGradientBoostingRegressor, max_iter=10, warm_start=True)
    model.fit(x, y)
    initial_run_estimators = model.estimators_.copy()

    model.max_iter = 15
    model.fit(x, y)

    assert len(model.estimators_) == 15, (
        "Expected 15 estimators after the warm start run"
    )
    assert model.estimators_[:10] == initial_run_estimators, (
        "Expected initial run estimators to be equal to the second run ones (slice)"
    )
