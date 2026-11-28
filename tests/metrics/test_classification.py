import numpy as np
import pytest

from mlkit.metrics import (
    accuracy,
    balanced_accuracy,
    classification_report,
    confusion_matrix,
    fbeta_score,
    precision,
    recall,
    specificity,
)
from tests.utils import check_function_constraints, clamp, get_param_cases


def _make_noisy_ctx(dataset, seed=42):
    _, y_true = dataset["linear"]["data"]
    classes = dataset["linear"]["classes"]
    n_classes = dataset["linear"]["n_classes"]
    rng = np.random.default_rng(seed)

    # flip 20% of data
    y_pred = y_true.copy()
    mask = rng.random(len(y_true)) < 0.2
    y_pred[mask] = classes[(np.searchsorted(classes, y_pred[mask]) + 1) % n_classes]

    return y_true, y_pred, classes, n_classes


@pytest.fixture(scope="module")
def data_binary_ctx(data_classification_binary):
    return _make_noisy_ctx(data_classification_binary)


@pytest.fixture(scope="module")
def data_multiclass_ctx(data_classification_multiclass):
    return _make_noisy_ctx(data_classification_multiclass)


CLASSIFICATION_METRICS = [
    accuracy,
    balanced_accuracy,
    precision,
    recall,
    fbeta_score,
    specificity,
]

# constrain parameter values to avoid unnecessary xfail generation
# use 3-way strategy to constrain the number of tests while preserving the sufficient coverage
CONSTRAINT_CASES = [
    pytest.param(
        fn,
        case.values[0],
        marks=case.marks,
        id=f"{fn.__name__}-{case.id}",
    )
    for fn in [*CLASSIFICATION_METRICS, confusion_matrix, classification_report]
    for case in get_param_cases(
        fn, strategy="3-way", grid_overrides={"pos_label": clamp(0, 1)}
    )
]


@pytest.mark.parametrize("func, params", CONSTRAINT_CASES)
def test_constraints(func, params, data_binary_ctx):
    y_true, y_pred, _, _ = data_binary_ctx
    check_function_constraints(func, params, y_true, y_pred)


@pytest.mark.parametrize("func", CLASSIFICATION_METRICS)
def test_best_worst_scores(func):
    y_true = [-1, 1, -1, 1]
    score_best = func(y_true, y_true.copy())
    assert type(score_best) is float, (
        f"Expected floating-valued scalar, got {type(score_best)}"
    )
    assert np.isclose(score_best, 1.0), (
        f"Expected 1.0 for identical input, got {score_best}"
    )

    y_true = np.array([-1, 1, -1, 1])
    y_pred = np.array([1, -1, 1, -1])
    score_worst = func(y_true, y_pred)
    assert np.isclose(score_worst, 0.0), (
        f"Expected 0.0 for completely mismatched input, got {score_worst}"
    )


@pytest.mark.parametrize("func", CLASSIFICATION_METRICS)
def test_range_weights(func, data_binary_ctx):
    y_true, y_pred, _, _ = data_binary_ctx

    score = func(y_true, y_pred)
    assert 0.0 <= score <= 1.0, f"Expected score in [0.0, 1.0] range, got {score}"

    sw_uniform = np.full(len(y_true), 3.0)
    score_w = func(y_true, y_pred, sample_weight=sw_uniform)
    assert np.isclose(score_w, score), (
        f"Expected uniformly weighted score to be the same as unweighted score, got {score_w} and {score} respectively"
    )


def test_confusion_matrix(data_binary_ctx):
    y_true, y_pred, _, n_classes = data_binary_ctx

    cm_perfect = confusion_matrix(y_true, y_true)
    assert cm_perfect.shape == (n_classes, n_classes), (
        f"Expected {n_classes, n_classes} shape, got {cm_perfect.shape}"
    )
    assert (cm_perfect == np.diag(np.diag(cm_perfect))).all(), (
        "Expected only TPs for the identical input"
    )
    assert cm_perfect.sum() == len(y_true), (
        f"Expected classification counts to be equal to n_samples={len(y_true)}, got {cm_perfect.sum()}"
    )

    cm = confusion_matrix(y_true, y_pred)
    assert np.all(cm >= 0), "Expected positive classification counts"

    sw_uniform = np.full(len(y_true), 3.0)
    cm_w = confusion_matrix(y_true, y_pred, sample_weight=sw_uniform)
    assert np.allclose(cm * 3.0, cm_w), (
        "Expected weighted confusion matrix to scale by uniform weight"
    )


@pytest.mark.parametrize("func", [precision, recall, fbeta_score, specificity])
@pytest.mark.parametrize("average", ["micro", "macro", "weighted"])
def test_multiclass_averaging(func, average, data_multiclass_ctx):
    y_true, y_pred, _, _ = data_multiclass_ctx

    func(y_true, y_pred, average=average)
