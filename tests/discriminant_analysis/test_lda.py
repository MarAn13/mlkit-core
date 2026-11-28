import pytest

from mlkit.discriminant_analysis import LDA
from tests.utils import call_with_seed, check_model_constraints, clamp, get_param_cases

# bound the arguments to achieve balance between good and xfailed
# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
TEST_CASES = get_param_cases(
    LDA,
    strategy="3-way",
    grid_overrides={
        "n_components": clamp(None, 2),
    },
)

KNOWN_VALIDATION_ERRORS = [
    "n_components <= min(n_classes-1, n_features)",
    "Expected priors to sum up to 1.0",
]


@pytest.mark.parametrize("params", TEST_CASES)
def test_constraints(params, data_classification_multiclass):
    x, y = data_classification_multiclass["linear"]["data"]

    check_model_constraints(LDA, params, x, y, known_errors=KNOWN_VALIDATION_ERRORS)


@pytest.fixture(scope="module")
def context(data_classification_multiclass):
    """Dynamically fit model and get metadata for the task."""
    x, y = data_classification_multiclass["nonlinear"]["data"]

    model = call_with_seed(LDA)
    model.fit(x, y)

    return {
        "model": model,
        "x": x,
        "y": y,
    }


def test_transform(context):
    """Check whether the model can safely transform data."""
    model = context["model"]
    x = context["x"]

    model.transform(x)
