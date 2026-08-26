import logging

import numpy as np
import pandas as pd

from mlkit.utils._ops import safe_divide
from mlkit.utils._typing import (
    Features,
    Samples1D,
    TargetValues,
)

logger = logging.getLogger(__name__)


def mean_squared_error(
    y_true: TargetValues, y_pred: TargetValues, sample_weight: Samples1D | None = None
) -> float:
    n_samples = len(y_true)
    if sample_weight is None:
        sample_weight = np.ones(n_samples)

    res_sq = (y_true - y_pred) ** 2
    weighted_sum = (sample_weight * res_sq).sum()
    return safe_divide(weighted_sum, sample_weight.sum()).item()


def root_mean_squared_error(
    y_true: TargetValues, y_pred: TargetValues, sample_weight: Samples1D | None = None
) -> float:
    return np.sqrt(mean_squared_error(y_true, y_pred, sample_weight))


def mean_absolute_error(
    y_true: TargetValues, y_pred: TargetValues, sample_weight: Samples1D | None = None
) -> float:
    n_samples = len(y_true)
    if sample_weight is None:
        sample_weight = np.ones(n_samples)

    res_abs = np.abs(y_true - y_pred)
    weighted_sum = (sample_weight * res_abs).sum()
    return safe_divide(weighted_sum, sample_weight.sum()).item()


def mean_absolute_percentage_error(
    y_true: TargetValues, y_pred: TargetValues, sample_weight: Samples1D | None = None
) -> float:
    """
    Conventional MAPE definition. Return relative error.
    Multiply by 100 to get the percentage.
    """
    n_samples = len(y_true)
    if sample_weight is None:
        sample_weight = np.ones(n_samples)

    res_no_scale = np.abs(safe_divide(y_true - y_pred, y_true))
    weighted_sum = (sample_weight * res_no_scale).sum()
    return safe_divide(weighted_sum, sample_weight.sum()).item()


def coefficient_of_determination(
    y_true: TargetValues, y_pred: TargetValues, sample_weight: Samples1D | None = None
) -> float:
    """
    R2 is calculated using 1 - RSS/TSS formula.
    """
    n_samples = len(y_true)
    if sample_weight is None:
        sample_weight = np.ones(n_samples)

    y_true_mean = safe_divide((sample_weight * y_true).sum(), sample_weight.sum())
    rss = np.sum(sample_weight * ((y_true - y_pred) ** 2))
    tss = np.sum(sample_weight * ((y_true - y_true_mean) ** 2))
    return (1 - safe_divide(rss, tss)).item()


def coefficient_of_determination_adjusted(
    y_true: TargetValues,
    y_pred: TargetValues,
    x: Features,
    sample_weight: Samples1D | None = None,
) -> float:
    """
    Compute Adjusted R2.
    """
    coeff = coefficient_of_determination(y_true, y_pred, sample_weight)
    n, p = len(y_true), x.shape[1]
    penalty = safe_divide((1 - coeff) * (n - 1), n - p - 1)
    return (1 - penalty).item()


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
