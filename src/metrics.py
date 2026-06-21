from typing import Literal
from typing_utils import Features, TargetLabels, TargetValues
import numpy as np
from numpy import typing as npt
import pandas as pd
import logging

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def _zero_divide(
    numer: npt.ArrayLike, denom: npt.ArrayLike, fill_val: int | float = 0.0
):
    """
    Safely process zero division case (if any)
    """
    numer_ = np.asarray(numer, dtype=np.float64)
    denom_ = np.asarray(denom, dtype=np.float64)
    return np.divide(
        numer_,
        denom_,
        out=np.full(numer_.shape, float(fill_val), dtype=np.float64),
        where=denom != 0.0,
    )


# =============================================================
# CLASSIFICATION METRICS
# =============================================================


def confusion_matrix(
    y_true: TargetLabels, y_pred: TargetLabels
) -> np.ndarray[tuple[int, int], np.dtype[np.int64]]:
    """
    Has the same as sklearn consusion matrix structure.
    Returns confusion matrix C such that Ci,j is equal to
        the number of observations known to be in group i and
        predicted to be in group j.
    """
    classes = np.unique(y_true)
    n_classes = len(classes)
    confusion_matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    for i, c in enumerate(classes):
        # extend (later subtract count) to account for missing classes
        c_arr = np.append(y_pred[y_true == c], classes)
        _, counts = np.unique(c_arr, return_counts=True)
        confusion_matrix[i] = counts - 1
    return confusion_matrix


def accuracy(y_true: TargetLabels, y_pred: TargetLabels) -> float:
    return (y_true == y_pred).sum() / len(y_true)


def _get_classification_metrics(
    y_true: TargetLabels,
    y_pred: TargetLabels,
    beta: float = 1.0,
    average: Literal["binary", "micro", "macro", "weighted"] | None = "binary",
    pos_label: int = 1,
) -> tuple[
    float,
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64],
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
    classes = np.unique(y_true)
    cm = confusion_matrix(y_true, y_pred)
    # per class metrics
    TP = np.diag(cm)
    FP = cm.sum(axis=0) - TP
    FN = cm.sum(axis=1) - TP
    TN = cm.sum() - (TP + FP + FN)
    support = cm.sum(axis=1)

    precision = _zero_divide(TP, TP + FP)
    recall = _zero_divide(TP, TP + FN)
    f_score = _zero_divide(
        (1 + beta**2) * precision * recall, beta**2 * precision + recall
    )
    fpr = _zero_divide(FP, FP + TN)
    # global accuracy
    acc = accuracy(y_true, y_pred)
    match average:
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
            p_micro = _zero_divide(TP_sum, TP_sum + FP_sum)
            r_micro = _zero_divide(TP_sum, TP_sum + FN_sum)
            f_micro = _zero_divide(
                (1 + beta**2) * p_micro * r_micro, beta**2 * p_micro + r_micro
            )
            fpr_micro = _zero_divide(FP_sum, FP_sum + TN_sum)
            return acc, p_micro, r_micro, f_micro, fpr_micro, support.sum()
        case "macro":
            return (
                acc,
                precision.mean(),
                recall.mean(),
                f_score.mean(),
                fpr.mean(),
                support.sum(),
            )
        case "weighted":
            weights = support / support.sum()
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
                support.sum(),
            )
        case None:
            return acc, precision, recall, f_score, fpr, support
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


# =============================================================
# REGRESSION METRICS
# =============================================================


def mean_squared_error(y_true: TargetValues, y_pred: TargetValues) -> float:
    return ((y_true - y_pred) ** 2).mean()


def root_mean_squared_error(y_true: TargetValues, y_pred: TargetValues) -> float:
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mean_absolute_error(y_true: TargetValues, y_pred: TargetValues) -> float:
    return np.abs(y_true - y_pred).mean()


def mean_absolute_percentage_error(y_true: TargetValues, y_pred: TargetValues) -> float:
    """
    Conventional MAPE definition. Return relative error.
    Multiply by 100 to get the percentage.
    """
    residuals_no_scale = _zero_divide(y_true - y_pred, y_true)
    mape = np.abs(residuals_no_scale).mean()
    return mape


def coefficient_of_determination(y_true: TargetValues, y_pred: TargetValues) -> float:
    """
    R2 is calculated using 1 - RSS/TSS formula.
    """
    rss = np.sum((y_true - y_pred) ** 2)
    tss = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - _zero_divide(rss, tss))


def coefficient_of_determination_adjusted(
    y_true: TargetValues, y_pred: TargetValues, x: Features
) -> float:
    """
    Compute Adjusted R2.
    """
    coeff = coefficient_of_determination(y_true, y_pred)
    n, p = len(y_true), x.shape[1]
    penalty = _zero_divide((1 - coeff) * (n - 1), n - p - 1)
    return float(1 - penalty)


def _get_regression_metrics(
    y_true: TargetValues, y_pred: TargetValues, x: Features | None = None
) -> tuple[float, float, float, float, float, float]:
    mse = mean_squared_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred)
    r2 = coefficient_of_determination(y_true, y_pred)
    r2_adj = -float("inf")
    if x is not None:
        r2_adj = coefficient_of_determination_adjusted(y_true, y_pred, x)
    return mse, rmse, mae, mape, r2, r2_adj


def regression_report(
    y_true: TargetValues,
    y_pred: TargetValues,
    x: Features | None = None,
    return_dataframe: bool = False,
) -> pd.DataFrame | str:
    mse, rmse, mae, mape, r2, r2_adj = _get_regression_metrics(y_true, y_pred, x)
    metrics = {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "MAPE": mape,
        "R2": r2,
        "R2 adj": r2_adj,
    }
    if return_dataframe:
        return pd.DataFrame.from_dict(metrics, orient="index", columns=["Value"])

    fmt_name = max([len(m_name) for m_name in metrics.keys()])
    fmt_val, fmt_prec = 8, 4
    report = ""
    for metric_name, metric_val in metrics.items():
        report += f"{metric_name:>{fmt_name}}:{metric_val:>{fmt_val}.{fmt_prec}f}\n"
    return report
