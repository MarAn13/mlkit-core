import numpy as np
import numpy.typing as npt


def weighted_median(
    y: np.ndarray, sample_weight: np.ndarray, axis: int | None = None
) -> float | np.ndarray:
    """
    Computes the weighted median along a specified axis.
    """
    match axis:
        case None:
            sort_idx = np.argsort(y)
            y_sorted = y[sort_idx]
            w_sorted = sample_weight[sort_idx]
            cum_weights = np.cumsum(w_sorted)
            cutoff = cum_weights[-1] / 2.0
            median_idx = np.searchsorted(cum_weights, cutoff, side="left")
            return float(y_sorted[median_idx])
        case _:
            n_samples = y.shape[0]
            sort_idx = np.argsort(y, axis=axis)
            y_sorted = np.take_along_axis(y, sort_idx, axis=axis)

            if sample_weight.ndim == 1:
                w_broadcast = np.broadcast_to(sample_weight, y.shape)
            else:
                w_broadcast = sample_weight

            w_sorted = np.take_along_axis(w_broadcast, sort_idx, axis=axis)
            w_sorted = np.maximum(w_sorted, 1e-15)
            w_sorted_norm = w_sorted / w_sorted.sum(axis=axis, keepdims=True)
            cum_weights = np.cumsum(w_sorted_norm, axis=axis)

            preds = np.zeros(n_samples, dtype=np.float64)
            for i in range(n_samples):
                median_idx = np.searchsorted(cum_weights[i], 0.5, side="left")
                median_idx = min(median_idx, y.shape[1] - 1)
                preds[i] = y_sorted[i, median_idx]
            return preds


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
