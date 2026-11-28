import pytest

from mlkit.ensemble import BaggingClassifier
from tests.utils import call_with_seed, check_model_constraints, clamp, get_param_cases

# bound the arguments to boost the test performance
# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(
    BaggingClassifier,
    strategy="3-way",
    grid_overrides={
        "n_estimators": clamp(None, 10),
    },
    invalid_keys=["n_jobs"],
)


KNOWN_VALIDATION_ERRORS = [
    "exceeds the specified n_estimators",
    "is equal to the specified n_estimators",
    "Out-of-bag estimation is only available if bootstrap=True",
    "can't be greater than n_samples",
    "can't be greater than n_features",
]


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_classification_multiclass):
    x, y = data_classification_multiclass["linear"]["data"]

    check_model_constraints(
        BaggingClassifier, params, x, y, known_errors=KNOWN_VALIDATION_ERRORS
    )


def test_warm_start(data_classification_multiclass):
    """Check whether the model can safely warm start."""
    x, y = data_classification_multiclass["nonlinear"]["data"]

    model = call_with_seed(BaggingClassifier, n_estimators=10, warm_start=True)
    model.fit(x, y)
    initial_run_estimators = model.estimators_.copy()

    model.n_estimators = 15
    model.fit(x, y)

    assert len(model.estimators_) == 15, (
        "Expected 15 estimators after the warm start run"
    )
    assert model.estimators_[:10] == initial_run_estimators, (
        "Expected initial run estimators to be equal to the second run ones (slice)"
    )
