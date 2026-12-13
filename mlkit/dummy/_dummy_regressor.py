from typing import Any, ClassVar, Literal

import numpy as np

from mlkit.base import BaseRegressor
from mlkit.utils._ops import weighted_median
from mlkit.utils._typing import (
    Float1D,
    Float2D,
)
from mlkit.utils._validation import Interval


class DummyRegressor(BaseRegressor):
    """A dummy regressor that makes predictions using simple baseline strategies.

    This regressor is useful as a simple baseline to compare with other, more complex regressors.

    Args:
        strategy: Strategy to use to generate predictions.
            - `"mean"`: Always predicts the mean of the training set
            - `"median"`: Always predicts the median of the training set
            - `"quantile"`: Always predicts a specified quantile of the training set, provided with the `quantile` parameter
            - `"constant"`: Always predicts a constant value that is provided by the user
        constant: The explicit constant as predicted by the `"constant"` strategy. This parameter is useful only for the `"constant"` strategy.
        quantile: The quantile to predict using the `"quantile"` strategy. A quantile of 0.5 corresponds to the median, while 0.0 to the minimum and 1.0 to the maximum.

    Attributes:
        constant_: Mean or median or quantile of the training targets or constant value given by the user.
    """

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        "strategy": ["mean", "median", "quantile", "constant"],
        "constant": [int, float, None],
        "quantile": [Interval(float, 0.0, 1.0, "both"), None],
    }

    constant_: int | float

    def __init__(
        self,
        strategy: Literal["mean", "median", "quantile", "constant"] = "mean",
        constant: int | float | None = None,
        quantile: float | None = None,
    ) -> None:
        super().__init__()

        self.strategy = strategy
        self.constant = constant
        self.quantile = quantile

    def _fit(self, x: Float2D, y: Float1D, sample_weight: Float1D) -> None:
        match self.strategy:
            case "mean":
                self.constant_ = float(np.average(y, weights=sample_weight))

            case "median":
                self.constant_ = weighted_median(y, sample_weight)

            case "quantile":
                if self.quantile is None:
                    raise ValueError(
                        "Strategy 'quantile' was specified but the quantile was not provided"
                    )

                self.constant_ = float(
                    np.quantile(
                        y, q=self.quantile, weights=sample_weight, method="inverted_cdf"
                    )
                )

            case "constant":
                if self.constant is None:
                    raise ValueError(
                        "Strategy 'constant' was specified but the constant was not provided"
                    )

                self.constant_ = self.constant

    def _predict(self, x: Float2D) -> Float1D:
        n_samples = x.shape[0]
        return np.full(n_samples, fill_value=self.constant_)
