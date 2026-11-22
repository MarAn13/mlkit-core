import logging
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from mlkit.utils._ops import encode_class_labels, safe_divide
from mlkit.utils._typing import (
    ClassLabels1D,
    ClassLabelsLike,
    Float1D,
    Float2D,
    Int1D,
)
from mlkit.utils._validation import (
    _check_class_labels,
    _check_sample_weight,
    validate_params,
)

logger = logging.getLogger(__name__)


def _check_targets(
    y_true: ClassLabelsLike, y_pred: ClassLabelsLike
) -> tuple[ClassLabels1D, ClassLabels1D]:
    """Validates and aligns ground-truth and predicted classification targets."""
    y_true_arr = _check_class_labels(y_true)
    y_pred_arr = _check_class_labels(y_pred)

    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError(
            f"Expected same length for y_true and y_pred, got {len(y_true_arr)} and {len(y_pred_arr)} respectively"
        )

    if y_true_arr.dtype.kind != y_pred_arr.dtype.kind:
        raise TypeError(
            f"y_true and y_pred must have compatible label types, got {y_true_arr.dtype} and {y_pred_arr.dtype} respectively"
        )

    return y_true_arr, y_pred_arr


def _classification_counts(
    y_true: ClassLabelsLike,
    y_pred: ClassLabelsLike,
    sample_weight: ArrayLike | None = None,
    *,
    labels: ClassLabelsLike | None = None,
    pos_label: int | bool | str = 1,
    average: Literal["binary", "micro", "macro", "weighted"] | None = "binary",
) -> tuple[Float1D, Float1D, Float1D, Float1D, Float1D]:
    """Compute per-class TP, FP, FN, TN, and support.

    Args:
        y_true: Ground truth class labels of shape `(n_samples,)`.
        y_pred: Estimated class labels of shape `(n_samples,)`.
        sample_weight: Sample weights of shape `(n_samples,)`. If `None`, all samples are given equal weight.
        labels: The set of labels to include when `average != "binary"`, and their order if `average is None`. By default, all labels in `y_true` and `y_pred` are used in sorted order.
        pos_label: The positive class label to extract when `average == "binary"`. Ignored for other averaging modes.
        average: Averaging mode used to determine target label selection and validation.

    Returns:
        A tuple of 5 elements `(TP, FP, FN, TN, support)` of 1D float arrays, each of shape `(n_target_classes,)`, where `n_target_classes` is `1` when `average == "binary"` and `len(labels)` otherwise.
    """
    y_true_arr, y_pred_arr = _check_targets(y_true, y_pred)
    labels_present = np.unique(np.concatenate([y_true_arr, y_pred_arr]))

    if average == "binary":
        if len(labels_present) > 2:
            raise ValueError(f"Expected binary class labels, got {labels_present!r}")

        if pos_label not in labels_present and (
            labels is None or pos_label not in _check_class_labels(labels)
        ):
            raise ValueError(
                f"Expected pos_label to be in the provided class labels. Class labels: {labels_present!r}"
            )

        target_labels = np.array([pos_label])

    elif labels is None:
        target_labels = labels_present
    else:
        target_labels = _check_class_labels(labels)

    # include any extra labels that are present to capture counts accurately
    # bypass agressive filtering in confusion_matrix
    extra_labels = np.setdiff1d(labels_present, target_labels)
    all_labels = np.concatenate([target_labels, extra_labels])

    cm = confusion_matrix(y_true_arr, y_pred_arr, sample_weight, labels=all_labels)

    k = len(target_labels)
    TP = np.diag(cm)[:k]
    FP = cm.sum(axis=0)[:k] - TP
    FN = cm.sum(axis=1)[:k] - TP
    TN = cm.sum() - (TP + FP + FN)
    support = cm.sum(axis=1)[:k]

    return TP, FP, FN, TN, support


def _average_scores(
    numerator: Float1D,
    denominator: Float1D,
    support: Float1D,
    average: Literal["binary", "micro", "macro", "weighted"] | None = "binary",
) -> float | Float1D:
    """Aggregate per-class numerator and denominator counts according to `average`.

    Args:
        numerator: Per-class numerator counts of shape `(n_target_classes,)`.
        denominator: Per-class denominator counts of shape `(n_target_classes,)`.
        support: Per-class ground truth support counts of shape `(n_target_classes,)`.
        average: Averaging strategy. If `None`, returns unaggregated per-class scores.

    Returns:
        Aggregated scalar score in range `[0.0, 1.0]`, or a 1D array of per-class scores of shape `(n_target_classes,)` if `average=None`.
    """
    match average:
        case None:
            return np.array(
                [safe_divide(n, d) for n, d in zip(numerator, denominator)],
                dtype=np.float64,
            )

        case "binary":
            return safe_divide(numerator, denominator).item()

        case "micro":
            return float(safe_divide(numerator.sum(), denominator.sum()))

        case "macro":
            per_class = np.array(
                [safe_divide(n, d) for n, d in zip(numerator, denominator)],
                dtype=np.float64,
            )
            return float(per_class.mean())

        case "weighted":
            per_class = np.array(
                [safe_divide(n, d) for n, d in zip(numerator, denominator)],
                dtype=np.float64,
            )
            return float(safe_divide((per_class * support).sum(), support.sum()))


def confusion_matrix(
    y_true: ClassLabelsLike,
    y_pred: ClassLabelsLike,
    sample_weight: ArrayLike | None = None,
    *,
    labels: ClassLabelsLike | None = None,
) -> Float2D:
    """Compute confusion matrix.

    Entry `C[i, j]`  is equal to the number of observations known to be in group `i` and predicted to be in group `j`.

    Args:
        y_true: Ground truth class labels of shape `(n_samples,)`.
        y_pred: Estimated class labels of shape `(n_samples,)`.
        sample_weight: Sample weights of shape `(n_samples,)`. If `None`, all samples are given equal weight.
        labels: List of labels to index the matrix. This may be used to reorder or select a subset of labels. If `None` is given, those that appear at least once in `y_true` or `y_pred` are used in sorted order.

    Returns:
        Confusion matrix `C` of shape `(n_classes, n_classes)` ordered by sorted unique encoded class labels. Binary layout: `[[TN, FP], [FN, TP]]`. Multiclass layout: `[[C[0, 0], ..., C[0, n_classes-1]], ..., [C[n_classes-1, 0], ..., C[n_classes-1, n_classes-1]]]`.
    """
    y_true_arr, y_pred_arr = _check_targets(y_true, y_pred)
    n_samples = len(y_true_arr)

    if sample_weight is None:
        sample_weight = np.ones(n_samples, dtype=np.float64)

    sw_arr = _check_sample_weight(sample_weight, n_samples)

    if labels is None:
        classes = np.unique(np.concatenate([y_true_arr, y_pred_arr]))
    else:
        classes = _check_class_labels(labels)
        # filter out samples that don't appear in the provided labels
        mask_valid = np.isin(y_true_arr, classes) & np.isin(y_pred_arr, classes)
        y_true_arr = y_true_arr[mask_valid]
        y_pred_arr = y_pred_arr[mask_valid]
        sw_arr = sw_arr[mask_valid]

    n_classes = len(classes)

    _, _, y_true_enc = encode_class_labels(y_true_arr, classes)
    _, _, y_pred_enc = encode_class_labels(y_pred_arr, classes)

    cm = np.zeros((n_classes, n_classes), dtype=np.float64)
    for i in range(n_classes):
        mask_i = y_true_enc == i
        cm[i] = np.bincount(
            y_pred_enc[mask_i], weights=sw_arr[mask_i], minlength=n_classes
        )

    return cm


def accuracy(
    y_true: ClassLabelsLike,
    y_pred: ClassLabelsLike,
    sample_weight: ArrayLike | None = None,
) -> float:
    """Compute accuracy score.

    Provides direct one-to-one comparison of class labels.
    Best suited for balanced datasets.

    Args:
        y_true: Ground truth class labels of shape `(n_samples,)`.
        y_pred: Estimated class labels of shape `(n_samples,)`.
        sample_weight: Sample weights of shape `(n_samples,)`. If `None`, all samples are given equal weight.

    Returns:
        Accuracy score in range `[0.0, 1.0]`, with `0.0` being the worst and `1.0` being the best.
    """
    y_true_arr, y_pred_arr = _check_targets(y_true, y_pred)
    n_samples = len(y_true_arr)

    if sample_weight is None:
        sample_weight = np.ones(n_samples, dtype=np.float64)

    sw_arr = _check_sample_weight(sample_weight, n_samples)

    numerator = (sw_arr * (y_true_arr == y_pred_arr)).sum()
    denominator = sw_arr.sum()

    return safe_divide(numerator, denominator).item()


@validate_params({"adjusted": (bool,)})
def balanced_accuracy(
    y_true: ClassLabelsLike,
    y_pred: ClassLabelsLike,
    sample_weight: ArrayLike | None = None,
    *,
    adjusted: bool = False,
) -> float:
    """Compute balanced accuracy score.

    Equivalent to macro-average of recall scores per class.
    Best suited to deal with imbalanced datasets.

    Args:
        y_true: Ground truth class labels of shape `(n_samples,)`.
        y_pred: Estimated class labels of shape `(n_samples,)`.
        sample_weight: Sample weights of shape `(n_samples,)`. If `None`, all samples are given equal weight.
        adjusted: Whether to adjust the resulting score or not.

    Returns:
        Balanced accuracy score dependent on the `adjusted` parameter:
            - `False`: score range `[0.0, 1.0]`, with `0.0` being the worst and `1.0` being the best. `1.0 / n_classes` score is equivalent to random guess
            - `True`: score range `[-1.0 / (n_classes - 1), 1.0]`, with `-1.0 / (n_classes - 1)` being the worst and `1.0` being the best. `0.0` score is equivalent to random guess

    References:
        Balanced_accuracy_score. (2026). Scikit-Learn. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html
    """
    y_true_arr, y_pred_arr = _check_targets(y_true, y_pred)
    n_samples = len(y_true_arr)

    if sample_weight is None:
        sample_weight = np.ones(n_samples, dtype=np.float64)

    sw_arr = _check_sample_weight(sample_weight, n_samples)

    _, n_classes, y_true_enc = encode_class_labels(y_true_arr)

    class_weights = np.bincount(y_true_enc, weights=sw_arr, minlength=n_classes)
    adjusted_weights = safe_divide(sw_arr, class_weights[y_true_enc])

    score = np.sum((y_pred_arr == y_true_arr) * adjusted_weights) / n_classes

    if adjusted:
        chance = 1.0 / n_classes
        score = safe_divide(score - chance, 1.0 - chance).item()

    return float(score)


@validate_params(
    {
        "pos_label": (int, bool, str),
        "average": ("binary", "micro", "macro", "weighted", None),
    }
)
def recall(
    y_true: ClassLabelsLike,
    y_pred: ClassLabelsLike,
    sample_weight: ArrayLike | None = None,
    *,
    labels: ClassLabelsLike | None = None,
    pos_label: int | bool | str = 1,
    average: Literal["binary", "micro", "macro", "weighted"] | None = "binary",
) -> float | Float1D:
    r"""Compute recall score.

    Also known as sensitivity or true positive rate (TPR).

    Measures the proportion of actual positive cases that are predicted as positives:
    $$
    \text{Recall} = \frac{\text{TP}}{\text{TP}+\text{FN}}
    $$

    Args:
        y_true: Ground truth class labels of shape `(n_samples,)`.
        y_pred: Estimated class labels of shape `(n_samples,)`.
        sample_weight: Sample weights of shape `(n_samples,)`. If `None`, all samples are given equal weight.
        labels: The set of labels to include when `average != 'binary'`, and their order if `average is None`. Labels present in the data can be excluded, for example in multiclass classification to exclude a "negative class". Labels not present in the data can be included and will be "assigned" 0 samples. By default, all labels in `y_true` and `y_pred` are used in sorted order.
        pos_label: The class to report if `average='binary'` and the data is binary, otherwise this parameter is ignored. For multiclass targets, set `labels=[pos_label]` and `average != 'binary'` to report metrics for one label only.
        average: This parameter is required for multiclass targets. If `None`, the metrics for each class are returned. Otherwise, this determines the type of averaging performed on the data:
            - `"binary"`: Only report results for the class specified by `pos_label`. This is applicable only if targets (`y_{true,pred}`) are binary
            - `"micro"`: Calculate metrics globally by counting the total TP, FN and FP
            - `"macro"`: Calculate metrics for each label, and find their unweighted mean. This does not take label imbalance into account
            - `"weighted"`: Calculate metrics for each label, and find their average weighted by support (the number of true instances for each label). This alters `"macro"` to account for label imbalance; it can result in an F-score that is not between precision and recall. Weighted recall is equal to accuracy

    Returns:
        Recall score in range `[0.0, 1.0]`, or a 1D array if `average=None`.
    """
    TP, _, FN, _, support = _classification_counts(
        y_true,
        y_pred,
        sample_weight,
        labels=labels,
        pos_label=pos_label,
        average=average,
    )
    return _average_scores(TP, TP + FN, support, average=average)


@validate_params(
    {
        "pos_label": (int, bool, str),
        "average": ("binary", "micro", "macro", "weighted", None),
    }
)
def precision(
    y_true: ClassLabelsLike,
    y_pred: ClassLabelsLike,
    sample_weight: ArrayLike | None = None,
    *,
    labels: ClassLabelsLike | None = None,
    pos_label: int | bool | str = 1,
    average: Literal["binary", "micro", "macro", "weighted"] | None = "binary",
) -> float | Float1D:
    r"""Compute precision score.

    Measures the proportion of predicted positives that are actual positive cases:
    $$
    \text{Precision} = \frac{\text{TP}}{\text{TP}+\text{FP}}
    $$

    Args:
        y_true: Ground truth class labels of shape `(n_samples,)`.
        y_pred: Estimated class labels of shape `(n_samples,)`.
        sample_weight: Sample weights of shape `(n_samples,)`. If `None`, all samples are given equal weight.
        labels: The set of labels to include when `average != 'binary'`, and their order if `average is None`. Labels present in the data can be excluded, for example in multiclass classification to exclude a "negative class". Labels not present in the data can be included and will be "assigned" 0 samples. By default, all labels in `y_true` and `y_pred` are used in sorted order.
        pos_label: The class to report if `average='binary'` and the data is binary, otherwise this parameter is ignored. For multiclass targets, set `labels=[pos_label]` and `average != 'binary'` to report metrics for one label only.
        average: This parameter is required for multiclass targets. If `None`, the metrics for each class are returned. Otherwise, this determines the type of averaging performed on the data:
            - `"binary"`: Only report results for the class specified by `pos_label`. This is applicable only if targets (`y_{true,pred}`) are binary
            - `"micro"`: Calculate metrics globally by counting the total TP, FN and FP
            - `"macro"`: Calculate metrics for each label, and find their unweighted mean. This does not take label imbalance into account
            - `"weighted"`: Calculate metrics for each label, and find their average weighted by support (the number of true instances for each label). This alters `"macro"` to account for label imbalance; it can result in an F-score that is not between precision and recall

    Returns:
        Precision score in range `[0.0, 1.0]`, or a 1D array if `average=None`.
    """
    TP, FP, _, _, support = _classification_counts(
        y_true,
        y_pred,
        sample_weight,
        labels=labels,
        pos_label=pos_label,
        average=average,
    )
    return _average_scores(TP, TP + FP, support, average=average)


@validate_params(
    {
        "pos_label": (int, bool, str),
        "average": ("binary", "micro", "macro", "weighted", None),
        "beta": (int, float),
    }
)
def fbeta_score(
    y_true: ClassLabelsLike,
    y_pred: ClassLabelsLike,
    sample_weight: ArrayLike | None = None,
    *,
    beta: int | float = 1,
    labels: ClassLabelsLike | None = None,
    pos_label: int | bool | str = 1,
    average: Literal["binary", "micro", "macro", "weighted"] | None = "binary",
) -> float | Float1D:
    r"""Compute F-beta score.

    Measures the balance between precision and recall, weighted by how much one is prioritized over the other:
    $$
    F_\beta = \frac{(1 + \beta^2) \cdot \text{TP}}{(1 + \beta^2) \cdot \text{TP} + \beta^2 \cdot \text{FN} + \text{FP}} = \frac{(1 + \beta^2) \cdot \text{Precision} \cdot \text{Recall}}{(\beta^2 \cdot \text{Precision}) + \text{Recall}}
    $$

    Args:
        y_true: Ground truth class labels of shape `(n_samples,)`.
        y_pred: Estimated class labels of shape `(n_samples,)`.
        sample_weight: Sample weights of shape `(n_samples,)`. If `None`, all samples are given equal weight.
        beta: Determines the non-negative weight of recall relative to precision in the combined score. `beta < 1.0` favors precision, `beta > 1.0` favors recall, `beta = 0.0` gives precision
        labels: The set of labels to include when `average != 'binary'`, and their order if `average is None`. Labels present in the data can be excluded, for example in multiclass classification to exclude a "negative class". Labels not present in the data can be included and will be "assigned" 0 samples. By default, all labels in `y_true` and `y_pred` are used in sorted order.
        pos_label: The class to report if `average='binary'` and the data is binary, otherwise this parameter is ignored. For multiclass targets, set `labels=[pos_label]` and `average != 'binary'` to report metrics for one label only.
        average: This parameter is required for multiclass targets. If `None`, the metrics for each class are returned. Otherwise, this determines the type of averaging performed on the data:
            - `"binary"`: Only report results for the class specified by `pos_label`. This is applicable only if targets (`y_{true,pred}`) are binary
            - `"micro"`: Calculate metrics globally by counting the total TP, FN and FP
            - `"macro"`: Calculate metrics for each label, and find their unweighted mean. This does not take label imbalance into account
            - `"weighted"`: Calculate metrics for each label, and find their average weighted by support (the number of true instances for each label). This alters `"macro"` to account for label imbalance; it can result in an F-score that is not between precision and recall

    Returns:
        F-beta score in range `[0.0, 1.0]`, or a 1D array if `average=None`.
    """
    if beta < 0:
        raise ValueError(
            f"Expected beta to be non-negative integer- or floating-valued scalar, got {beta!r}"
        )

    TP, FP, FN, _, support = _classification_counts(
        y_true,
        y_pred,
        sample_weight,
        labels=labels,
        pos_label=pos_label,
        average=average,
    )
    beta2 = beta**2
    numerator = (1.0 + beta2) * TP
    denominator = numerator + beta2 * FN + FP

    return _average_scores(numerator, denominator, support, average=average)


@validate_params(
    {
        "pos_label": (int, bool, str),
        "average": ("binary", "micro", "macro", "weighted", None),
    }
)
def specificity(
    y_true: ClassLabelsLike,
    y_pred: ClassLabelsLike,
    sample_weight: ArrayLike | None = None,
    *,
    labels: ClassLabelsLike | None = None,
    pos_label: int | bool | str = 1,
    average: Literal["binary", "micro", "macro", "weighted"] | None = "binary",
) -> float | Float1D:
    r"""Compute specificity score.

    Also known as true negative rate (TNR).

    Measures the proportion of actual negative cases that are predicted as negatives:
    $$
    \text{TNR} = \frac{\text{TN}}{\text{TN}+\text{FP}}
    $$

    Args:
        y_true: Ground truth class labels of shape `(n_samples,)`.
        y_pred: Estimated class labels of shape `(n_samples,)`.
        sample_weight: Sample weights of shape `(n_samples,)`. If `None`, all samples are given equal weight.
        labels: The set of labels to include when `average != 'binary'`, and their order if `average is None`. Labels present in the data can be excluded, for example in multiclass classification to exclude a "negative class". Labels not present in the data can be included and will be "assigned" 0 samples. By default, all labels in `y_true` and `y_pred` are used in sorted order.
        pos_label: The class to report if `average='binary'` and the data is binary, otherwise this parameter is ignored. For multiclass targets, set `labels=[pos_label]` and `average != 'binary'` to report metrics for one label only.
        average: This parameter is required for multiclass targets. If `None`, the metrics for each class are returned. Otherwise, this determines the type of averaging performed on the data:
            - `"binary"`: Only report results for the class specified by `pos_label`. This is applicable only if targets (`y_{true,pred}`) are binary
            - `"micro"`: Calculate metrics globally by counting the total TP, FN and FP
            - `"macro"`: Calculate metrics for each label, and find their unweighted mean. This does not take label imbalance into account
            - `"weighted"`: Calculate metrics for each label, and find their average weighted by support (the number of true instances for each label)

    Returns:
        Specificity score in range `[0.0, 1.0]`, or a 1D array if `average=None`.
    """
    _, FP, _, TN, support = _classification_counts(
        y_true,
        y_pred,
        sample_weight,
        labels=labels,
        pos_label=pos_label,
        average=average,
    )
    return _average_scores(TN, TN + FP, support, average=average)


def _get_classification_metrics(
    y_true: Int1D,
    y_pred: Int1D,
    beta: float = 1.0,
    average: Literal["binary", "micro", "macro", "weighted"] | None = "binary",
    pos_label: int = 1,
    sample_weight: Float1D | None = None,
) -> tuple[
    float,
    float | Float1D,
    float | Float1D,
    float | Float1D,
    float | Float1D,
    float | Float1D,
]:
    """
    For binary classification
        average='binary' should be chosen
        pos_label - the class to report if average='binary' and data is binary
    For multiclass classification
        average=None - compute metric for each class separately
        average='micro' - micro-averaging
        average='macro' - macro-averaging
        average='weighted' - weighted averaging
    """
    classes = np.unique(np.concatenate([y_true, y_pred]))
    cm = confusion_matrix(y_true, y_pred, sample_weight=sample_weight)
    # per class metrics
    TP = np.diag(cm)
    FP = cm.sum(axis=0) - TP
    FN = cm.sum(axis=1) - TP
    TN = cm.sum() - (TP + FP + FN)
    support = cm.sum(axis=1)
    total_support = len(y_true) if sample_weight is None else sample_weight.sum()

    precision = safe_divide(TP, TP + FP)
    recall = safe_divide(TP, TP + FN)
    f_score = safe_divide(
        (1 + beta**2) * precision * recall, beta**2 * precision + recall
    )
    fpr = safe_divide(FP, FP + TN)
    # global accuracy
    acc = accuracy(y_true, y_pred)
    match average:
        case None:
            return acc, precision, recall, f_score, fpr, support
        case "binary":
            if pos_label not in classes:
                msg = f"pos_label {pos_label} not found in y_true classes {classes}"
                logger.error(msg)
                raise ValueError(msg)
            idx = np.where(classes == pos_label)[0][0]
            return (
                acc,
                precision[idx],
                recall[idx],
                f_score[idx],
                fpr[idx],
                support[idx],
            )
        case "micro":
            TP_sum, FP_sum, FN_sum, TN_sum = TP.sum(), FP.sum(), FN.sum(), TN.sum()
            p_micro = safe_divide(TP_sum, TP_sum + FP_sum)
            r_micro = safe_divide(TP_sum, TP_sum + FN_sum)
            f_micro = safe_divide(
                (1 + beta**2) * p_micro * r_micro, beta**2 * p_micro + r_micro
            )
            fpr_micro = safe_divide(FP_sum, FP_sum + TN_sum)
            return acc, p_micro, r_micro, f_micro, fpr_micro, total_support
        case "macro":
            return (
                acc,
                precision.mean(),
                recall.mean(),
                f_score.mean(),
                fpr.mean(),
                total_support,
            )
        case "weighted":
            weights = support / total_support
            p_weighted = np.sum(precision * weights)
            r_weighted = np.sum(recall * weights)
            f_weighted = np.sum(f_score * weights)
            fpr_weighted = np.sum(fpr * weights)
            return (
                acc,
                p_weighted,
                r_weighted,
                f_weighted,
                fpr_weighted,
                total_support,
            )
        case _:
            msg = f"Invalid averaging option: {average}"
            logger.error(msg)
            raise ValueError(msg)


def classification_report(
    y_true: Int1D,
    y_pred: Int1D,
    beta: float = 1.0,
    return_dataframe: bool = False,
) -> pd.DataFrame | str:
    """
    Returns sklearn-like classification report as a text string or pandas DataFrame.
    """
    classes = np.unique(y_true)
    f_beta_str = f"f{beta}-score"
    # metrics
    acc, precision, recall, f_score, fpr, support = _get_classification_metrics(
        y_true, y_pred, beta, average=None
    )
    _, p_micro, r_micro, f_micro, fpr_micro, support_all = _get_classification_metrics(
        y_true, y_pred, beta, average="micro"
    )
    _, p_macro, r_macro, f_macro, fpr_macro, support_all = _get_classification_metrics(
        y_true, y_pred, beta, average="macro"
    )
    _, p_weighted, r_weighted, f_weighted, fpr_weighted, support_all = (
        _get_classification_metrics(y_true, y_pred, beta, average="weighted")
    )
    if return_dataframe:
        class_indices = [str(c) for c in classes]
        df = pd.DataFrame(
            {
                "accuracy": acc,
                "precision": precision,
                "p_micro": p_micro,
                "p_macro": p_macro,
                "p_weighted": p_weighted,
                "recall": recall,
                "r_micro": r_micro,
                "r_macro": r_macro,
                "r_weighted": r_weighted,
                f_beta_str: f_score,
                "f_micro": f_micro,
                "f_macro": f_macro,
                "f_weighted": f_weighted,
                "fpr": fpr,
                "fpr_micro": fpr_micro,
                "fpr_macro": fpr_macro,
                "fpr_weighted": fpr_weighted,
                "support": support,
                "support_all": support_all,
            },
            index=class_indices,
        )
        return df
    # format constants
    fmt_main, fmt_prec = 10, 2
    fmt_extra = max(0, len(f_beta_str) - fmt_main + 2)
    # header
    report = f"{'':>{fmt_main + 2}}{'precision':>{fmt_main + 1}}{'recall':>{fmt_main}}{f_beta_str:>{fmt_main + fmt_extra}}{'fpr':>{fmt_main}}{'support':>{fmt_main}}\n\n"
    # metrics
    for i, c in enumerate(classes):
        report += f"{c:>{fmt_main + 2}}{precision[i]:>{fmt_main + 1}.{fmt_prec}f}{recall[i]:>{fmt_main}.{fmt_prec}f}{f_score[i]:>{fmt_main + fmt_extra}.{fmt_prec}f}{fpr[i]:>{fmt_main}.{fmt_prec}f}{support[i]:>{fmt_main}}\n"
    report += "\n"
    report += f"{'accuracy':>{fmt_main + 2}}{'':>{fmt_main + 1}}{'':>{fmt_main}}{'':>{fmt_main}}{acc:>{fmt_main + fmt_extra}.{fmt_prec}f}{support_all:>{fmt_main}}\n"
    report += f"{'micro avg':>{fmt_main + 2}}{p_micro:>{fmt_main + 1}.{fmt_prec}f}{r_micro:>{fmt_main}.{fmt_prec}f}{f_micro:>{fmt_main + fmt_extra}.{fmt_prec}f}{fpr_micro:>{fmt_main}.{fmt_prec}f}{support_all:>{fmt_main}}\n"
    report += f"{'macro avg':>{fmt_main + 2}}{p_macro:>{fmt_main + 1}.{fmt_prec}f}{r_macro:>{fmt_main}.{fmt_prec}f}{f_macro:>{fmt_main + fmt_extra}.{fmt_prec}f}{fpr_macro:>{fmt_main}.{fmt_prec}f}{support_all:>{fmt_main}}\n"
    report += f"{'weighted avg':>{fmt_main + 2}}{p_weighted:>{fmt_main + 1}.{fmt_prec}f}{r_weighted:>{fmt_main}.{fmt_prec}f}{f_weighted:>{fmt_main + fmt_extra}.{fmt_prec}f}{fpr_weighted:>{fmt_main}.{fmt_prec}f}{support_all:>{fmt_main}}\n"
    return report
