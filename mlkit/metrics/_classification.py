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


def confusion_matrix(
    y_true: ClassLabelsLike,
    y_pred: ClassLabelsLike,
    sample_weight: ArrayLike | None = None,
) -> Float2D:
    """Compute confusion matrix.

    Entry `C[i, j]`  is equal to the number of observations known to be in group `i` and predicted to be in group `j`.

    Args:
        y_true: Ground truth class labels of shape `(n_samples,)`.
        y_pred: Estimated class labels of shape `(n_samples,)`.
        sample_weight: Sample weights of shape `(n_samples,)`. If `None`, all samples are given equal weight.

    Returns:
        Confusion matrix `C` of shape `(n_classes, n_classes)` ordered by sorted unique encoded class labels. Binary layout: `[[TN, FP], [FN, TP]]`. Multiclass layout: `[[C[0, 0], ..., C[0, n_classes-1]], ..., [C[n_classes-1, 0], ..., C[n_classes-1, n_classes-1]]]`.
    """
    y_true_arr, y_pred_arr = _check_targets(y_true, y_pred)
    n_samples = len(y_true_arr)

    if sample_weight is None:
        sample_weight = np.ones(n_samples, dtype=np.float64)

    sw_arr = _check_sample_weight(sample_weight, n_samples)

    classes = np.unique(np.concatenate([y_true_arr, y_pred_arr]))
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
    labels: ClassLabelsLike | None = None,
    pos_label: int | bool | str = 1,
    average: Literal["binary", "micro", "macro", "weighted"] | None = "binary",
) -> float | Float1D:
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

    if labels is None:
        labels_arr = np.unique(np.concatenate([y_true_arr, y_pred_arr]))
    else:
        labels_arr = _check_class_labels(labels)

    match average:
        case None:
            mask_known = np.isin(labels_arr, y_true)
            classes_known = labels_arr[mask_known]
            labels_mapping = {label: i for i, label in enumerate(labels_arr)}
            recall_arr = np.zeros(len(labels_arr), dtype=np.float64)

            for c in classes_known:
                mask_c = y_true_arr == c
                TP_c = (
                    sw_arr[mask_c] * (y_true_arr[mask_c] == y_pred_arr[mask_c])
                ).sum()
                FP_c = (sw_arr[~mask_c] * (y_pred_arr[~mask_c] == c)).sum()
                recall_arr[labels_mapping[c]] = safe_divide(TP_c, FP_c)

            return recall_arr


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
