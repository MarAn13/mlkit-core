import pytest

from mlkit.ensemble import HistGradientBoostingClassifier
from tests.utils import call_with_seed, check_model_constraints, clamp, get_param_cases

# bound the arguments to boost the test performance
# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(
    HistGradientBoostingClassifier,
    strategy="3-way",
    grid_overrides={
        "max_iter": clamp(None, 10),
    },
)

KNOWN_VALIDATION_ERRORS = [
    "Expected target with the same number of classes",
    "Expected target with the same classes",
    "Both x_val and y_val are expected to be passed",
]


@pytest.mark.parametrize(
    "dataset_fixture", ["data_classification_binary", "data_classification_multiclass"]
)
@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(request, params, dataset_fixture):
    dataset = request.getfixturevalue(dataset_fixture)
    x, y = dataset["linear"]["data"]

    check_model_constraints(
        HistGradientBoostingClassifier,
        params,
        x,
        y,
        known_errors=KNOWN_VALIDATION_ERRORS,
    )


def test_warm_start(data_classification_multiclass):
    """Check whether the model can safely warm start."""
    x, y = data_classification_multiclass["linear"]["data"]

    model = call_with_seed(HistGradientBoostingClassifier, max_iter=10, warm_start=True)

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
