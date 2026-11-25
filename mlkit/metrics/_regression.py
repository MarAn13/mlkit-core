import math

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from mlkit.utils._ops import safe_divide
from mlkit.utils._typing import Float1D
from mlkit.utils._validation import (
    Interval,
    _check_array,
    _check_sample_weight,
    validate_params,
)


def _check_targets(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[Float1D, Float1D]:
    """Validates and aligns ground-truth and predicted regression targets."""
    y_true_arr = _check_array(y_true, ensure_2d=False)
    y_pred_arr = _check_array(y_pred, ensure_2d=False)

    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError(
            f"Expected same length for y_true and y_pred, got {len(y_true_arr)} and {len(y_pred_arr)} respectively"
        )

    return y_true_arr, y_pred_arr


def mean_squared_error(
    y_true: ArrayLike, y_pred: ArrayLike, sample_weight: ArrayLike | None = None
) -> float:
    """Compute mean squared error (MSE).

    Measures the average of the squares of the errors between ground truth and estimated values.
    Sensitive to outliers due to squaring residuals.

    Args:
        y_true: Ground truth target values of shape `(n_samples,)`.
        y_pred: Estimated target values of shape `(n_samples,)`.
        sample_weight: Sample weights of shape `(n_samples,)`. If `None`, all samples are given equal weight.

    Returns:
        MSE in range `[0.0, inf)` with `0.0` being the best.
    """
    y_true_arr, y_pred_arr = _check_targets(y_true, y_pred)

    n_samples = len(y_true_arr)
    if sample_weight is None:
        sample_weight = np.ones(n_samples, dtype=np.float64)

    sw_arr = _check_sample_weight(sample_weight, n_samples)

    res_sq = (y_true_arr - y_pred_arr) ** 2
    weighted_sum = (sw_arr * res_sq).sum()
    return safe_divide(weighted_sum, sw_arr.sum()).item()


def root_mean_squared_error(
    y_true: ArrayLike, y_pred: ArrayLike, sample_weight: ArrayLike | None = None
) -> float:
    """Compute root mean squared error (RMSE).

    Measures the square root of the average of the squares of the errors between ground truth and estimated values.
    Sensitive to outliers due to squaring residuals.

    Args:
        y_true: Ground truth target values of shape `(n_samples,)`.
        y_pred: Estimated target values of shape `(n_samples,)`.
        sample_weight: Sample weights of shape `(n_samples,)`. If `None`, all samples are given equal weight.

    Returns:
        RMSE in range `[0.0, inf)` with `0.0` being the best.
    """
    return math.sqrt(mean_squared_error(y_true, y_pred, sample_weight))


def mean_absolute_error(
    y_true: ArrayLike, y_pred: ArrayLike, sample_weight: ArrayLike | None = None
) -> float:
    """Compute mean absolute error (MAE).

    Measures the average of the absolute errors between ground truth and estimated values.
    Best suited for datasets with outliers, as it penalizes large errors linearly.

    Args:
        y_true: Ground truth target values of shape `(n_samples,)`.
        y_pred: Estimated target values of shape `(n_samples,)`.
        sample_weight: Sample weights of shape `(n_samples,)`. If `None`, all samples are given equal weight.

    Returns:
        MAE in range `[0.0, inf)` with `0.0` being the best.
    """
    y_true_arr, y_pred_arr = _check_targets(y_true, y_pred)

    n_samples = len(y_true_arr)
    if sample_weight is None:
        sample_weight = np.ones(n_samples, dtype=np.float64)

    sw_arr = _check_sample_weight(sample_weight, n_samples)

    res_abs = np.abs(y_true_arr - y_pred_arr)
    weighted_sum = (sw_arr * res_abs).sum()
    return safe_divide(weighted_sum, sw_arr.sum()).item()


def mean_absolute_percentage_error(
    y_true: ArrayLike, y_pred: ArrayLike, sample_weight: ArrayLike | None = None
) -> float:
    """Compute mean absolute percentage error (MAPE).

    Measures the average relative absolute error between ground truth and estimated values.
    Warning: MAPE becomes arbitrarily large or undefined when `y_true` contains values at or near zero.

    Args:
        y_true: Ground truth target values of shape `(n_samples,)`.
        y_pred: Estimated target values of shape `(n_samples,)`.
        sample_weight: Sample weights of shape `(n_samples,)`. If `None`, all samples are given equal weight.

    Returns:
        MAPE in range `[0.0, inf)`, with `0.0` being the best. Note that the output is returned as a ratio (e.g. `0.05` represents `5%`).
    """
    y_true_arr, y_pred_arr = _check_targets(y_true, y_pred)

    n_samples = len(y_true_arr)
    if sample_weight is None:
        sample_weight = np.ones(n_samples, dtype=np.float64)

    sw_arr = _check_sample_weight(sample_weight, n_samples)

    res_no_scale = np.abs(safe_divide(y_true_arr - y_pred_arr, y_true_arr))
    weighted_sum = (sw_arr * res_no_scale).sum()
    return safe_divide(weighted_sum, sw_arr.sum()).item()


def coefficient_of_determination(
    y_true: ArrayLike, y_pred: ArrayLike, sample_weight: ArrayLike | None = None
) -> float:
    r"""Compute the coefficient of determination (or $R^2$ score).

    Measures the proportion of variance in the ground truth target that is predictable from the estimated values.

    Args:
        y_true: Ground truth target values of shape `(n_samples,)`.
        y_pred: Estimated target values of shape `(n_samples,)`.
        sample_weight: Sample weights of shape `(n_samples,)`. If `None`, all samples are given equal weight.

    Returns:
        $R^2$ score in range `(-inf, 1.0]`, with `1.0` being the best. A constant model that always predicts the expected value of `y_true` gets a `0.0` score.
    """
    y_true_arr, y_pred_arr = _check_targets(y_true, y_pred)

    n_samples = len(y_true_arr)
    if sample_weight is None:
        sample_weight = np.ones(n_samples, dtype=np.float64)

    sw_arr = _check_sample_weight(sample_weight, n_samples)

    y_true_mean = safe_divide((sw_arr * y_true_arr).sum(), sw_arr.sum())
    rss = np.sum(sw_arr * ((y_true_arr - y_pred_arr) ** 2))
    tss = np.sum(sw_arr * ((y_true_arr - y_true_mean) ** 2))
    return (1.0 - safe_divide(rss, tss)).item()


@validate_params({"n_features": (Interval(int, 1, None, "left"),)})
def coefficient_of_determination_adjusted(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    n_features: int,
    sample_weight: ArrayLike | None = None,
) -> float:
    r"""Compute the adjusted coefficient of determination (Adjusted $R^2$ score).

    Adjusts the $R^2$ score based on the number of observations and explanatory variables to penalize adding non-informative predictors.

    Args:
        y_true: Ground truth target values of shape `(n_samples,)`.
        y_pred: Estimated target values of shape `(n_samples,)`.
        n_features: Number of independent predictors (features) used by the model.
        sample_weight: Sample weights of shape `(n_samples,)`. If `None`, all samples are given equal weight.

    Returns:
        Adjusted $R^2$ score in range `(-inf, 1.0]`, with `1.0` being the best.

    References:
        Adjusted coefficient of determination. (2026). In Wikipedia. https://en.wikipedia.org/w/index.php?title=Coefficient_of_determination&oldid=1376517997#Adjusted_R2
    """
    y_true_arr, y_pred_arr = _check_targets(y_true, y_pred)
    n_samples = len(y_true_arr)

    if n_samples <= n_features + 1:
        raise ValueError(
            f"Adjusted R2 requires n_samples > n_features + 1, got {n_samples=} and {n_features=}"
        )

    r2 = coefficient_of_determination(y_true_arr, y_pred_arr, sample_weight)
    penalty = (1.0 - r2) * (n_samples - 1) / (n_samples - n_features - 1)
    return 1.0 - penalty


@validate_params(
    {
        "n_features": (Interval(int, 1, None, "left"), None),
        "digits": (Interval(int, 0, None, "left"),),
    }
)
def regression_report(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sample_weight: ArrayLike | None = None,
    *,
    n_features: int | None = None,
    digits: int = 2,
) -> str:
    r"""Build a text report showing the main regression metrics.

    Args:
        y_true: Ground truth target values of shape `(n_samples,)`.
        y_pred: Estimated target values of shape `(n_samples,)`.
        sample_weight: Sample weights of shape `(n_samples,)`. If `None`, all samples are given equal weight.
        n_features: Number of independent predictors used by the model. If provided, Adjusted $R^2$ is included.
        digits: Number of digits for formatting output floating point values.

    Returns:
        Text summary of MSE, RMSE, MAE, MAPE, $R^2$, Adjusted $R^2$ (if `n_features` is passed), and support.
    """
    y_true_arr, y_pred_arr = _check_targets(y_true, y_pred)
    n_samples = len(y_true_arr)

    if sample_weight is None:
        sample_weight = np.ones(n_samples, dtype=np.float64)

    sw_arr = _check_sample_weight(sample_weight, n_samples)
    support_val = float(sw_arr.sum())

    metrics = [
        (
            "MAE",
            mean_absolute_error(y_true_arr, y_pred_arr, sample_weight=sample_weight),
        ),
        (
            "MSE",
            mean_squared_error(y_true_arr, y_pred_arr, sample_weight=sample_weight),
        ),
        (
            "RMSE",
            root_mean_squared_error(
                y_true_arr, y_pred_arr, sample_weight=sample_weight
            ),
        ),
        (
            "MAPE",
            mean_absolute_percentage_error(
                y_true_arr, y_pred_arr, sample_weight=sample_weight
            ),
        ),
        (
            "R2",
            coefficient_of_determination(
                y_true_arr, y_pred_arr, sample_weight=sample_weight
            ),
        ),
    ]

    if n_features is not None:
        metrics.append(
            (
                "Adj R2",
                coefficient_of_determination_adjusted(
                    y_true_arr,
                    y_pred_arr,
                    n_features=n_features,
                    sample_weight=sample_weight,
                ),
            )
        )

    headers = [name for name, _ in metrics] + ["support"]
    col_width = max(max(len(h) for h in headers), digits + 6) + 2

    support_str = (
        f"{int(support_val):>{col_width}}"
        if sample_weight is None
        else f"{support_val:>{col_width}.{digits}f}"
    )
    scores_str = "".join(f"{val:>{col_width}.{digits}f}" for _, val in metrics)

    lines = [
        "".join(f"{h:>{col_width}}" for h in headers),
        "",
        f"{scores_str}{support_str}",
    ]

    return "\n".join(lines) + "\n"
