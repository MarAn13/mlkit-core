import logging
from typing import Literal

import numpy as np
import pandas as pd

from mlkit.utils._ops import safe_divide
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Samples1D,
    TargetLabels,
)

logger = logging.getLogger(__name__)


def confusion_matrix(
    y_true: TargetLabels, y_pred: TargetLabels, sample_weight: Samples1D | None = None
) -> Float2D:
    """
    Has the same as sklearn consusion matrix structure.
    Returns confusion matrix C such that Ci,j is equal to
        the number of observations known to be in group i and
        predicted to be in group j.
    """
    n_samples = len(y_true)
    classes = np.unique(np.concatenate([y_true, y_pred]))
    n_classes = len(classes)

    if sample_weight is None:
        sample_weight = np.ones(n_samples)

    confusion_matrix = np.zeros((n_classes, n_classes), dtype=np.float64)
    for i, c in enumerate(classes):
        mask_c = y_true == c
        confusion_matrix[i] = np.bincount(
            y_pred[mask_c], weights=sample_weight[mask_c], minlength=n_classes
        )
    return confusion_matrix


def accuracy(
    y_true: TargetLabels, y_pred: TargetLabels, sample_weight: Samples1D | None = None
) -> float:
    n_samples = len(y_true)
    if sample_weight is None:
        sample_weight = np.ones(n_samples)

    numerator = (sample_weight * (y_true == y_pred)).sum()
    denominator = sample_weight.sum()

    return safe_divide(numerator, denominator).item()


def balanced_accuracy(
    y_true: TargetLabels,
    y_pred: TargetLabels,
    *,
    sample_weight: Samples1D | None = None,
    adjusted: bool = False,
) -> float:
    """Compute the balanced accuracy to deal with imbalanced datasets in binary/multiclass classification.
    Defined as the macro-average of recall scores per class.

    Scale is dependent on the 'adjusted' parameter:
        adjusted=False: [0.0, 1.0] where  1.0 / n_classes represent random guessing
        adjusted=True: [-1.0 / (n_classes - 1), 1.0] where 0.0 represents random guessing

    Source: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html
    """
    classes, y_true_encoded = np.unique(y_true, return_inverse=True)
    n_classes = len(classes)

    if sample_weight is None:
        sample_weight = np.ones(len(y_true), dtype=np.float64)

    class_weights = np.bincount(
        y_true_encoded, weights=sample_weight, minlength=n_classes
    )

    adjusted_weights = safe_divide(sample_weight, class_weights[y_true_encoded])
    score = np.sum((y_pred == y_true) * adjusted_weights) / n_classes

    if adjusted:
        chance = 1.0 / n_classes
        score = (score - chance) / (1.0 - chance)

    return score


def _get_classification_metrics(
    y_true: TargetLabels,
    y_pred: TargetLabels,
    beta: float = 1.0,
    average: Literal["binary", "micro", "macro", "weighted"] | None = "binary",
    pos_label: int = 1,
    sample_weight: Samples1D | None = None,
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
    y_true: TargetLabels,
    y_pred: TargetLabels,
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
