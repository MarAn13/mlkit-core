import numpy as np
import numpy.typing as npt
from typing_utils import TargetValues, Samples1D


def weighted_median(y: TargetValues, sample_weight: Samples1D) -> float:
    """
    Computes the weighted median of a 1D array.
    """
    sort_idx = np.argsort(y)
    y_sorted = y[sort_idx]
    w_sorted = sample_weight[sort_idx]

    cum_weights = np.cumsum(w_sorted)

    cutoff = cum_weights[-1] / 2.0
    median_idx = np.searchsorted(cum_weights, cutoff, side="left")
    return float(y_sorted[median_idx])


def zero_divide(
    numer: npt.ArrayLike, denom: npt.ArrayLike, fill_val: int | float = 0.0
):
    """
    Safely process zero division case (if any).
    """
    numer_ = np.asarray(numer, dtype=np.float64)
    denom_ = np.asarray(denom, dtype=np.float64)
    return np.divide(
        numer_,
        denom_,
        out=np.full_like(numer_, fill_val, dtype=np.float64),
        where=denom_ != 0,
    )
