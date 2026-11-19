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
from mlkit.utils._typing import Float1D, Float2D, VerboseLevel


class StandardScaler(
    _NumericValidationMixin,
    BaseModel,
    TransformerMixin[Float2D],
    InverseTransformerMixin[Float2D],
):
    """Standardize features by removing the mean and scaling to unit variance.

    Args:
        with_mean: If `True`, center the data before scaling.
        with_std: If `True`, scale the data to unit variance.

    Attributes:
        mean_: The mean value for each feature in the training set of shape `(n_features_in_,)`. Equal to zeros when `with_mean=False`.
        std_: The standard deviation value for each feature in the training set of shape `(n_features_in_,)`. Equal to ones when `with_std=False`.
    """

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "with_mean": (bool,),
        "with_std": (bool,),
    }

    _estimator_type: ClassVar[Literal["preprocessor"]] = "preprocessor"

    mean_: Float1D
    std_: Float1D

    def __init__(self, with_mean: bool = True, with_std: bool = True) -> None:
        BaseModel.__init__(self, random_state=None, verbose=VerboseLevel.SILENT)

        self.with_mean = with_mean
        self.with_std = with_std

    def fit_transform(self, x: ArrayLike) -> Float2D:
        self.fit(x)
        return self.transform(x)

    @_fit_context
    def fit(self, x: ArrayLike) -> Self:
        x_arr, _, _ = self._validate_data(x, reset=True)

        self._fit(x_arr)
        self._is_fitted = True

        return self

    def _fit(self, x: Float2D) -> None:
        if self.with_mean:
            self.mean_ = x.mean(axis=0)
        else:
            self.mean_ = np.zeros(self.n_features_in_, dtype=np.float64)

        if self.with_std:
            self.std_ = x.std(axis=0)
        else:
            self.std_ = np.ones(self.n_features_in_, dtype=np.float64)

    def _transform(self, x: Float2D) -> Float2D:
        return safe_divide(x - self.mean_, self.std_, fill_val=0.0)

    def _inverse_transform(self, x: Float2D) -> Float2D:
        return x * self.std_ + self.mean_
