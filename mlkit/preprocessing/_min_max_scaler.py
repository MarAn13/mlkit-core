from typing import Any, ClassVar, Literal, Never, Self

import numpy as np
from numpy.typing import ArrayLike

from mlkit.base import (
    BaseEstimator,
    InverseTransformerMixin,
    TransformerMixin,
    _fit_context,
    _NumericValidationMixin,
)
from mlkit.utils._ops import safe_divide
from mlkit.utils._typing import Float1D, Float2D


class MinMaxScaler(
    BaseEstimator,
    _NumericValidationMixin[Never],
    TransformerMixin[Float2D],
    InverseTransformerMixin[Float2D],
):
    """Transform features by scaling each feature to a given range.

    Args:
        feature_range: Desired range of transformed data. Must be tuple with `(min, max)` format.
        clip: Set to `True` to clip transformed values of held-out data to provided `feature_range`. Since this parameter will clip values, `inverse_transform` may not be able to restore the original data.

    Attributes:
        scale_: The precomputed scale value used to save processing time in `transform` and `inverse_transform`. Has shape `(n_features_in_,)`.
        shift_: The precomputed shift value used to save processing time in `transform` and `inverse_transform`. Has shape `(n_features_in_,)`.
    """

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "feature_range": (tuple[float, float],),
        "clip": (bool,),
    }

    _estimator_type: ClassVar[Literal["preprocessor"]] = "preprocessor"
    _allow_nan: ClassVar[bool] = True

    scale_: Float1D
    shift_: Float1D

    def __init__(
        self, feature_range: tuple[float, float] = (0.0, 1.0), clip: bool = False
    ) -> None:
        super().__init__()

        self.feature_range = feature_range
        self.clip = clip

    def fit_transform(self, x: ArrayLike) -> Float2D:
        self.fit(x)
        return self.transform(x)

    @_fit_context
    def fit(self, x: ArrayLike) -> Self:
        x_arr, _, _ = self._validate_data(x, reset=True, allow_nan=True)

        self._fit(x_arr)
        self._is_fitted = True

        return self

    def _fit(self, x: Float2D) -> None:
        feat_min, feat_max = self.feature_range

        if feat_min > feat_max:
            raise ValueError(
                "Expected floating-valued 2-element tuple in the format (min, max)"
            )

        x_max = np.nanmax(x, axis=0)
        x_min = np.nanmin(x, axis=0)

        self.scale_ = safe_divide(
            feat_max - feat_min,
            x_max - x_min,
        )
        self.shift_ = feat_min - x_min * self.scale_

        # fallback to identity transform for all-nan
        all_nan = np.isnan(x_min)
        if np.any(all_nan):
            self.scale_ = np.where(all_nan, 1.0, self.scale_)
            self.shift_ = np.where(all_nan, 0.0, self.shift_)

    def _transform(self, x: Float2D) -> Float2D:
        x_scaled = x * self.scale_ + self.shift_

        if self.clip:
            x_scaled = np.clip(x_scaled, self.feature_range[0], self.feature_range[1])

        return x_scaled

    def _inverse_transform(self, x: Float2D) -> Float2D:
        return safe_divide(x - self.shift_, self.scale_)
