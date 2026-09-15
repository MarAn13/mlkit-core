from abc import ABC, abstractmethod
from pathlib import Path
from typing import Protocol, Self

import joblib
import numpy as np
from numpy.typing import ArrayLike

from .metrics import (
    accuracy,
    coefficient_of_determination,
)
from .utils._ops import encode_target
from .utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from .utils._validation import (
    _check_array,
    _check_sample_weight,
    _check_x_y,
    _validate_params,
)


class _EstimatorProtocol(Protocol):
    """Protocol that describes BaseModel functionality.

    Expected to be used with Mixin classes or inherited by other protocols.
    """

    _rng: np.random.Generator
    _verbose: VerboseLevel
    is_fitted_: bool

    def _validate_data(
        self,
        x: ArrayLike,
        y: ArrayLike | None = None,
        sample_weight: ArrayLike | None = None,
        reset: bool = False,
    ) -> tuple[Float2D, Int1D | Float1D | None, Float1D | None]: ...

    def _check_is_fitted(self) -> None: ...

    def save(self, filepath: str) -> None: ...

    def load(self, filepath: str) -> None: ...


class BaseModel(ABC):
    """Base abstraction for all estimator classes."""

    n_features_in_: int

    def __init__(
        self,
        verbose: VerboseType,
        random_state: RandomStateType,
    ) -> None:
        self._verbose = VerboseLevel(verbose)
        self._rng = np.random.default_rng(random_state)
        self.is_fitted_ = False

    def _validate_data(
        self,
        x: ArrayLike,
        y: ArrayLike | None = None,
        sample_weight: ArrayLike | None = None,
        reset: bool = False,
    ) -> tuple[Float2D, Int1D | Float1D | None, Float1D | None]:
        """Validate input data.

        Args:
            x: Features of shape (n_samples, n_features).
            y: Target of shape (n_samples,).
            sample_weight: Weights of shape (n_samples,).
            reset: Whether to reset n_features or validate them.
        """
        if y is not None:
            x_arr, y_arr = _check_x_y(x, y)

            estimator_type = getattr(self, "_estimator_type", None)
            match estimator_type:
                case None:
                    raise RuntimeError(
                        "_estimator_type variable is not defined. Check whether the correct estimator is used"
                    )
                case "regressor":
                    if not np.issubdtype(y_arr.dtype, np.floating):
                        raise TypeError(
                            f"Expected floating-valued target, got {y_arr.dtype}"
                        )
                case "classifier" | "clusterer":
                    if not np.issubdtype(y_arr.dtype, np.integer):
                        raise TypeError(
                            f"Expected integer-valued labels, got {y_arr.dtype}"
                        )
        else:
            x_arr = _check_array(x, ensure_2d=True)
            y_arr = None

        n_samples, n_features = x_arr.shape
        if sample_weight is not None:
            sw_arr = _check_sample_weight(sample_weight, n_samples)
        else:
            sw_arr = None

        if reset:
            self.n_features_in_ = n_features
        else:
            if n_features != self.n_features_in_:
                raise ValueError(
                    f"Expected {self.n_features_in_} features, got {n_features}"
                )

        return x_arr, y_arr, sw_arr

    def _check_is_fitted(self) -> None:
        """Check whether the model is fitted."""
        if not self.is_fitted_:
            msg = "Operation was not successfull. The model is not fitted yet"
            raise RuntimeError(msg)

    @_validate_params({"filepath": [str]})
    def save(self, filepath: str) -> None:
        """Save the model state.

        Args:
            filepath: Absolute/relative path to the created file with '.joblib' file extension.
        """
        self._check_is_fitted()
        if not filepath.endswith(".joblib"):
            msg = f"Expected a path with '.joblib' extension, got {filepath}"
            raise RuntimeError(msg)

        state_dict = {k: v for k, v in self.__dict__.items()}
        joblib.dump(state_dict, filepath, compress=3)

    @_validate_params({"filepath": [str]})
    def load(self, filepath: str) -> None:
        """Load the model state.

        Args:
            filepath: Absolute/relative path to the existing file with '.joblib' file extension.
        """
        if not Path(filepath).exists():
            msg = "The specified file doesn't exist"
            raise RuntimeError(msg)

        if not filepath.endswith(".joblib"):
            msg = f"Expected a path with '.joblib' extension, got {filepath}"
            raise RuntimeError(msg)

        state_dict = joblib.load(filepath)
        for attr, val in state_dict.items():
            setattr(self, attr, val)


class BaseClassifier(BaseModel):
    """Base abstraction for classifiers."""

    _estimator_type = "classifier"

    classes_: Int1D
    n_classes: int

    def __init__(
        self,
        verbose: VerboseType,
        random_state: RandomStateType = None,
    ) -> None:
        super().__init__(verbose=verbose, random_state=random_state)

    @_validate_params
    def fit(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        x_arr, y_arr, sw_arr = self._validate_data(x, y, sample_weight, reset=True)
        if sw_arr is None:
            sw_arr = np.ones(x_arr.shape[0], dtype=np.float64)

        self.classes_, self.n_classes_, y_enc = encode_target(y_arr)

        self._fit(x_arr, y_enc, sw_arr)
        self.is_fitted_ = True

        return self

    @abstractmethod
    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None: ...

    def fit_predict(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Int1D:
        self.fit(x, y, sample_weight)
        return self.predict(x)

    def predict(self, x: ArrayLike) -> Int1D:
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x)
        return self._predict(x_arr)

    @abstractmethod
    def _predict(self, x: Float2D) -> Int1D: ...

    def predict_proba(self, x: ArrayLike) -> Float2D:
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x)
        return self._predict_proba(x_arr)

    @abstractmethod
    def _predict_proba(self, x: Float2D) -> Float2D: ...

    def predict_log_proba(self, x: ArrayLike) -> Float2D:
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x)
        return self._predict_log_proba(x_arr)

    @abstractmethod
    def _predict_log_proba(self, x: Float2D) -> Float2D: ...

    def score(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> float:
        self._check_is_fitted()
        x_arr, y_arr, sw_arr = self._validate_data(x, y, sample_weight)

        return self._score(x_arr, y_arr, sw_arr)

    def _score(self, x: Float2D, y: Int1D, sample_weight: Float1D | None) -> float:
        """
        Compute accuracy.
        """
        y_pred = self._predict(x)
        return accuracy(y, y_pred, sample_weight)


class BaseRegressor(BaseModel):
    """Base abstraction for regressors."""

    _estimator_type = "regressor"

    def __init__(
        self,
        verbose: VerboseType,
        random_state: RandomStateType = None,
    ) -> None:
        super().__init__(verbose=verbose, random_state=random_state)

    @_validate_params
    def fit(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        x_arr, y_arr, sw_arr = self._validate_data(x, y, sample_weight, reset=True)
        if sw_arr is None:
            sw_arr = np.ones(x_arr.shape[0], dtype=np.float64)

        self._fit(x_arr, y_arr, sw_arr)
        self.is_fitted_ = True

        return self

    @abstractmethod
    def _fit(self, x: Float2D, y: Float1D, sample_weight: Float1D) -> None: ...

    def fit_predict(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Float1D:
        self.fit(x, y, sample_weight)
        return self.predict(x)

    def predict(self, x: ArrayLike) -> Float1D:
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x)
        return self._predict(x_arr)

    @abstractmethod
    def _predict(self, x: Float2D) -> Float1D: ...

    def score(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> float:
        self._check_is_fitted()
        x_arr, y_arr, sw_arr = self._validate_data(x, y, sample_weight)

        return self._score(x_arr, y_arr, sw_arr)

    def _score(self, x: Float2D, y: Float1D, sample_weight: Float1D | None) -> float:
        """
        Compute the coefficient of determination (R2).
        """
        y_pred = self._predict(x)
        return coefficient_of_determination(y, y_pred, sample_weight)


class BaseClusterer(BaseModel):
    """Base abstraction for clusterers."""

    _estimator_type = "clusterer"

    def __init__(
        self,
        verbose: VerboseType,
        random_state: RandomStateType = None,
    ) -> None:
        super().__init__(verbose=verbose, random_state=random_state)

    @_validate_params
    def fit(
        self,
        x: ArrayLike,
        y: None = None,
        sample_weight: ArrayLike | None = None,
    ) -> Self:
        x_arr, _, sw_arr = self._validate_data(x, y, sample_weight, reset=True)
        if sw_arr is None:
            sw_arr = np.ones(x_arr.shape[0], dtype=np.float64)

        self._fit(x_arr, sw_arr)
        self.is_fitted_ = True

        return self

    @abstractmethod
    def _fit(self, x: Float2D, sample_weight: Float1D) -> None: ...

    @abstractmethod
    def fit_predict(
        self, x: ArrayLike, y: None = None, sample_weight: ArrayLike | None = None
    ) -> Int1D: ...


class BaseProjection(BaseModel):
    """
    Base abstraction for dimensionality reduction models.
    """

    _estimator_type = "projection"

    def __init__(
        self,
        verbose: VerboseType,
        random_state: RandomStateType = None,
    ) -> None:
        super().__init__(verbose=verbose, random_state=random_state)

    @_validate_params
    def fit(self, x: ArrayLike, y: None = None) -> Self:
        x_arr, _, _ = self._validate_data(x, y, reset=True)
        self._fit(x_arr)
        self.is_fitted_ = True
        return self

    @abstractmethod
    def _fit(self, x: Float2D) -> None: ...

    @abstractmethod
    def fit_transform(self, x: ArrayLike, y: None = None) -> Float2D: ...


class _TransformerMixinProtocol(_EstimatorProtocol, Protocol):
    def transform(self, x: ArrayLike) -> Float2D: ...
    def _transform(self, x: Float2D) -> Float2D: ...


class _InverseTransformerMixinProtocol(_TransformerMixinProtocol, Protocol):
    def inverse_transform(self, x: ArrayLike) -> Float2D: ...
    def _inverse_transform(self, x: Float2D) -> Float2D: ...


class TransformerMixin(ABC):
    """Mixin for estimators that can transform new data."""

    def transform(self: _TransformerMixinProtocol, x: ArrayLike) -> Float2D:
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x)
        return self._transform(x_arr)

    @abstractmethod
    def _transform(self, x: Float2D) -> Float2D: ...


class InverseTransformerMixin(TransformerMixin):
    """Mixin for estimators that can invert a transformation."""

    def inverse_transform(
        self: _InverseTransformerMixinProtocol, x: ArrayLike
    ) -> Float2D:
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x)
        return self._inverse_transform(x_arr)

    @abstractmethod
    def _inverse_transform(self, x: Float2D) -> Float2D: ...
