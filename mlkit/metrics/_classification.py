from typing import Literal, overload

import numpy as np
from numpy.typing import ArrayLike

from mlkit.utils._ops import encode_class_labels, safe_divide
from mlkit.utils._typing import ClassLabels1D, Float1D, Float2D
from mlkit.utils._validation import (
    Interval,
    _check_class_labels,
    _check_sample_weight,
    validate_params,
)


def _check_targets(
    y_true: ArrayLike, y_pred: ArrayLike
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
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sample_weight: ArrayLike | None = None,
    *,
    labels: ArrayLike | None = None,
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
        - `tp`: True positive counts of shape `(n_target_classes,)`, where
            `n_target_classes` is `1` when `average == "binary"` and
            `len(labels)` otherwise.
        - `fp`: False positive counts of shape `(n_target_classes,)`.
        - `fn`: False negative counts of shape `(n_target_classes,)`.
        - `tn`: True negative counts of shape `(n_target_classes,)`.
        - `support`: Number of occurrences of each class in `y_true` of shape
            `(n_target_classes,)`.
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


@overload
def _average_scores(
    numerator: Float1D,
    denominator: Float1D,
    support: Float1D,
    average: None,
) -> Float1D: ...


@overload
def _average_scores(
    numerator: Float1D,
    denominator: Float1D,
    support: Float1D,
    average: Literal["binary", "micro", "macro", "weighted"] = "binary",
) -> float: ...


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
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sample_weight: ArrayLike | None = None,
    *,
    labels: ArrayLike | None = None,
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
    y_true: ArrayLike,
    y_pred: ArrayLike,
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
    sw_arr = _check_sample_weight(sample_weight, n_samples)

    numerator = (sw_arr * (y_true_arr == y_pred_arr)).sum()
    denominator = sw_arr.sum()

    return safe_divide(numerator, denominator).item()


@validate_params({"adjusted": (bool,)})
def balanced_accuracy(
    y_true: ArrayLike,
    y_pred: ArrayLike,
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
            - `False`: Score range `[0.0, 1.0]`, with `0.0` being the worst and `1.0` being the best. `1.0 / n_classes` score is equivalent to random guess.
            - `True`: Score range `[-1.0 / (n_classes - 1), 1.0]`, with `-1.0 / (n_classes - 1)` being the worst and `1.0` being the best. `0.0` score is equivalent to random guess.

    References:
        - Balanced_accuracy_score. (2026). Scikit-Learn.
          [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html)
    """
    y_true_arr, y_pred_arr = _check_targets(y_true, y_pred)
    n_samples = len(y_true_arr)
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
        "pos_label": [int, bool, str],
        "average": ["binary", "micro", "macro", "weighted", None],
    }
)
def recall(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sample_weight: ArrayLike | None = None,
    *,
    labels: ArrayLike | None = None,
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
            - `"binary"`: Only report results for the class specified by `pos_label`. This is applicable only if targets (`y_{true,pred}`) are binary.
            - `"micro"`: Calculate metrics globally by counting the total TP, FN and FP.
            - `"macro"`: Calculate metrics for each label, and find their unweighted mean. This does not take label imbalance into account.
            - `"weighted"`: Calculate metrics for each label, and find their average weighted by support (the number of true instances for each label). This alters `"macro"` to account for label imbalance; it can result in an F-score that is not between precision and recall. Weighted recall is equal to accuracy.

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
        "pos_label": [int, bool, str],
        "average": ["binary", "micro", "macro", "weighted", None],
    }
)
def precision(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sample_weight: ArrayLike | None = None,
    *,
    labels: ArrayLike | None = None,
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
            - `"binary"`: Only report results for the class specified by `pos_label`. This is applicable only if targets (`y_{true,pred}`) are binary.
            - `"micro"`: Calculate metrics globally by counting the total TP, FN and FP.
            - `"macro"`: Calculate metrics for each label, and find their unweighted mean. This does not take label imbalance into account.
            - `"weighted"`: Calculate metrics for each label, and find their average weighted by support (the number of true instances for each label). This alters `"macro"` to account for label imbalance; it can result in an F-score that is not between precision and recall.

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
        "pos_label": [int, bool, str],
        "average": ["binary", "micro", "macro", "weighted", None],
        "beta": [Interval(int, 0, None, "left"), Interval(float, 0.0, None, "left")],
    }
)
def fbeta_score(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sample_weight: ArrayLike | None = None,
    *,
    beta: int | float = 1,
    labels: ArrayLike | None = None,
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
        beta: Determines the non-negative weight of recall relative to precision in the combined score. `beta < 1.0` favors precision, `beta > 1.0` favors recall, `beta = 0.0` gives precision.
        labels: The set of labels to include when `average != 'binary'`, and their order if `average is None`. Labels present in the data can be excluded, for example in multiclass classification to exclude a "negative class". Labels not present in the data can be included and will be "assigned" 0 samples. By default, all labels in `y_true` and `y_pred` are used in sorted order.
        pos_label: The class to report if `average='binary'` and the data is binary, otherwise this parameter is ignored. For multiclass targets, set `labels=[pos_label]` and `average != 'binary'` to report metrics for one label only.
        average: This parameter is required for multiclass targets. If `None`, the metrics for each class are returned. Otherwise, this determines the type of averaging performed on the data:
            - `"binary"`: Only report results for the class specified by `pos_label`. This is applicable only if targets (`y_{true,pred}`) are binary.
            - `"micro"`: Calculate metrics globally by counting the total TP, FN and FP.
            - `"macro"`: Calculate metrics for each label, and find their unweighted mean. This does not take label imbalance into account.
            - `"weighted"`: Calculate metrics for each label, and find their average weighted by support (the number of true instances for each label). This alters `"macro"` to account for label imbalance; it can result in an F-score that is not between precision and recall.

    Returns:
        F-beta score in range `[0.0, 1.0]`, or a 1D array if `average=None`.
    """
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
        "pos_label": [int, bool, str],
        "average": ["binary", "micro", "macro", "weighted", None],
    }
)
def specificity(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sample_weight: ArrayLike | None = None,
    *,
    labels: ArrayLike | None = None,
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
            - `"binary"`: Only report results for the class specified by `pos_label`. This is applicable only if targets (`y_{true,pred}`) are binary.
            - `"micro"`: Calculate metrics globally by counting the total TP, FN and FP.
            - `"macro"`: Calculate metrics for each label, and find their unweighted mean. This does not take label imbalance into account.
            - `"weighted"`: Calculate metrics for each label, and find their average weighted by support (the number of true instances for each label).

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


@validate_params(
    {
        "target_names": [list[str], None],
        "beta": [Interval(int, 0, None, "left"), Interval(float, 0.0, None, "left")],
        "digits": [Interval(int, 0, None, "left")],
    }
)
def classification_report(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sample_weight: ArrayLike | None = None,
    *,
    labels: ArrayLike | None = None,
    target_names: list[str] | None = None,
    beta: int | float = 1.0,
    digits: int = 2,
) -> str:
    """Build a text report showing the main classification metrics.

    Args:
        y_true: Ground truth class labels of shape `(n_samples,)`.
        y_pred: Estimated class labels of shape `(n_samples,)`.
        sample_weight: Sample weights of shape `(n_samples,)`. If `None`, all samples are given equal weight.
        labels: List of label indices to include in the report.
        target_names: Display names matching the labels (same order).
        beta: Determines the non-negative weight of recall relative to precision in the F-beta score.
        digits: Number of digits for formatting output floating point values.

    Returns:
        Text summary of precision, recall, F-beta score, specificity, and support for each class, plus overall accuracy and macro/weighted averages.
    """
    y_true_arr, y_pred_arr = _check_targets(y_true, y_pred)

    if labels is None:
        labels_arr = np.unique(np.concatenate([y_true_arr, y_pred_arr]))
    else:
        labels_arr = _check_class_labels(labels)

    if target_names is None:
        target_names = [str(label) for label in labels_arr]
    elif len(target_names) != len(labels_arr):
        raise ValueError(
            f"Expected same length for labels and target_names, got {len(labels_arr)} and {len(target_names)} respectively"
        )

    TP, FP, FN, TN, support = _classification_counts(
        y_true_arr,
        y_pred_arr,
        sample_weight,
        labels=labels_arr,
        average=None,
    )

    beta2 = beta**2
    f_num = (1.0 + beta2) * TP
    f_den = f_num + beta2 * FN + FP

    p_cls = _average_scores(TP, TP + FP, support, average=None)
    r_cls = _average_scores(TP, TP + FN, support, average=None)
    f_cls = _average_scores(f_num, f_den, support, average=None)
    s_cls = _average_scores(TN, TN + FP, support, average=None)

    support_total = float(support.sum())
    accuracy_score = float(safe_divide(TP.sum(), support_total))

    f_label = "f1-score" if beta == 1.0 else f"f{beta:g}-score"
    headers = ["precision", "recall", f_label, "specificity", "support"]

    name_width = max(len(name) for name in [*target_names, "weighted avg"])
    col_width = max(max(len(h) for h in headers), digits + 2) + 2

    def _fmt_support(val: float) -> str:
        return (
            f"{int(val):>{col_width}}"
            if sample_weight is None
            else f"{val:>{col_width}.{digits}f}"
        )

    def _fmt_row(name: str, p: float, r: float, f: float, s: float, sup: float) -> str:
        return (
            f"{name:>{name_width}}"
            f"{p:>{col_width}.{digits}f}"
            f"{r:>{col_width}.{digits}f}"
            f"{f:>{col_width}.{digits}f}"
            f"{s:>{col_width}.{digits}f}"
            f"{_fmt_support(sup)}"
        )

    lines = [
        f"{'':>{name_width}}" + "".join(f"{h:>{col_width}}" for h in headers),
        "",
        *[
            _fmt_row(name, p_cls[i], r_cls[i], f_cls[i], s_cls[i], support[i])
            for i, name in enumerate(target_names)
        ],
        "",
        f"{'accuracy':>{name_width}}{'':>{col_width * 3}}{accuracy_score:>{col_width}.{digits}f}{_fmt_support(support_total)}",
        *[
            _fmt_row(
                f"{avg} avg",
                _average_scores(TP, TP + FP, support, average=avg),
                _average_scores(TP, TP + FN, support, average=avg),
                _average_scores(f_num, f_den, support, average=avg),
                _average_scores(TN, TN + FP, support, average=avg),
                support_total,
            )
            for avg in ("micro", "macro", "weighted")
        ],
    ]

    return "\n".join(lines) + "\n"
