from typing import Any, ClassVar, Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from mlkit.base import (
    BaseModel,
    InverseTransformerMixin,
    TransformerMixin,
    _fit_context,
    _NumericValidationMixin,
)
from mlkit.utils._ops import safe_divide
from mlkit.utils._typing import Float1D, Float2D, Int1D, Int2D, VerboseLevel
from mlkit.utils._validation import Interval


class Binner(
    _NumericValidationMixin,
    BaseModel,
    TransformerMixin[Int2D],
    InverseTransformerMixin[Int2D],
):
    """Transform floating-valued 2D arrays into contiguous integer-valued bins.

    Args:
        max_bins: The maximum number of bins allowed per feature. If the number of unique values is less than `max_bins`, the number of unique values is used as the bin count.
        method: Method used to calculate the bin edges.
            - `"linear"`: Divides the `x` space into equidistant intervals
            - `"quantile"`: Divides the `x` space according to the data density

    Attributes:
        bin_edges_: Effective bin edges that divide the `x` space per feature. List has length `n_features_in_`.
        bin_values_: Mean value per bin per feature. Empty bins are automatically filled with their bin-interval center or edge value. List has length `n_features_in_`.
        n_bins_per_feature_: The number of effectively calculated bins per feature of shape `(n_features_in_,)`.
    """

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "max_bins": (Interval(int, 1, None, "left"),),
        "method": ("linear", "quantile"),
    }

    _estimator_type: ClassVar[Literal["preprocessor"]] = "preprocessor"

    bin_edges_: list[Float1D]
    bin_values_: list[Float1D]
    n_bins_per_feature_: Int1D

    def __init__(
        self, max_bins: int = 255, method: Literal["linear", "quantile"] = "quantile"
    ) -> None:
        BaseModel.__init__(self, random_state=None, verbose=VerboseLevel.SILENT)

        self.max_bins = max_bins
        self.method = method

    def fit_transform(self, x: ArrayLike) -> Int2D:
        self.fit(x)
        return self.transform(x)

    @_fit_context
    def fit(self, x: ArrayLike) -> Self:
        x_arr, _, _ = self._validate_data(x, reset=True)

        self._fit(x_arr)
        self._is_fitted = True

        return self

    def _fit(self, x: Float2D) -> None:
        self.bin_edges_ = []
        match self.method:
            case "linear":
                edges = np.linspace(x.min(axis=0), x.max(axis=0), self.max_bins + 1)
                for i in range(self.n_features_in_):
                    self.bin_edges_.append(np.unique(edges[:, i]))

            case "quantile":
                p = np.linspace(0, 100, self.max_bins + 1)
                percentiles = np.percentile(x, p, axis=0)

                for i in range(self.n_features_in_):
                    edges = np.unique(percentiles[:, i])
                    self.bin_edges_.append(edges)

        self.n_bins_per_feature_ = np.empty(self.n_features_in_, dtype=np.int64)
        for i in range(self.n_features_in_):
            edges = self.bin_edges_[i]
            available_intervals = max(1, len(edges) - 1)
            n_bins = min(available_intervals, self.max_bins)
            self.n_bins_per_feature_[i] = max(1, n_bins)

        bins_indices = self._transform(x)
        self.bin_values_ = []
        for i in range(self.n_features_in_):
            edges = self.bin_edges_[i]
            n_bins = self.n_bins_per_feature_[i]

            # sum of values in each bin
            sum_x = np.bincount(bins_indices[:, i], weights=x[:, i], minlength=n_bins)
            # number of samples in each bin
            count_x = np.bincount(bins_indices[:, i], minlength=n_bins)

            mean_values = safe_divide(sum_x, count_x, fill_val=np.nan)
            # fill empty bins with bin-interval center value
            mask_nan = np.isnan(mean_values)
            if np.any(mask_nan):
                if len(edges) > 1:
                    bin_centers = (edges[:-1] + edges[1:]) / 2
                    mean_values[mask_nan] = bin_centers[mask_nan]
                else:
                    mean_values[mask_nan] = edges[0]

            self.bin_values_.append(mean_values)

    def _transform(self, x: Float2D) -> Int2D:
        n_samples, n_features = x.shape

        bins_indices = np.zeros((n_samples, n_features), dtype=np.uint8)
        for i in range(n_features):
            edges = self.bin_edges_[i]
            # [0, n_bins-1]
            bins = np.digitize(x[:, i], edges) - 1
            n_bins = self.n_bins_per_feature_[i]

            bins_indices[:, i] = np.clip(bins, 0, n_bins - 1)

        return bins_indices

    def _inverse_transform(self, x: Int2D) -> Float2D:
        x_ui = x.astype(np.uint8)
        x_real = np.stack(
            [self.bin_values_[i][x_ui[:, i]] for i in range(self.n_features_in_)],
            axis=1,
        )
        return x_real
