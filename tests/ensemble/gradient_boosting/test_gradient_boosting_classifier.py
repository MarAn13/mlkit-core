import pytest

from mlkit.ensemble import GradientBoostingClassifier
from tests.utils import call_with_seed, check_model_constraints, clamp, get_param_cases

# bound the arguments to boost the test performance
# skip tree-related arguments (test them in the tree submodule)
# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(
    GradientBoostingClassifier,
    strategy="3-way",
    grid_overrides={
        "n_estimators": clamp(None, 10),
    },
    invalid_keys=[
        "min_samples_split",
        "min_samples_leaf",
        "min_weight_fraction_leaf",
        "max_depth",
        "min_impurity_decrease",
        "max_features",
    ],
)

KNOWN_VALIDATION_ERRORS = [
    "The 'exponential' loss function can only be used for binary classification",
    "init must implement predict_proba method",
    "is too small or too large",
]


@pytest.mark.parametrize(
    "dataset_fixture", ["data_classification_binary", "data_classification_multiclass"]
)
@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(request, params, dataset_fixture):
    dataset = request.getfixturevalue(dataset_fixture)
    x, y = dataset["linear"]["data"]

    check_model_constraints(
        GradientBoostingClassifier, params, x, y, known_errors=KNOWN_VALIDATION_ERRORS
    )


def test_warm_start(data_classification_multiclass):
    """Check whether the model can safely warm start."""
    x, y = data_classification_multiclass["linear"]["data"]

    model = call_with_seed(GradientBoostingClassifier, n_estimators=10, warm_start=True)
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
