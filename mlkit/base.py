from abc import ABC, abstractmethod
from pathlib import Path
from typing import Self

import joblib
import numpy as np
from numpy.typing import ArrayLike

from .metrics import (
    accuracy,
    adjusted_rand_index,
    coefficient_of_determination,
    silhouette_score,
)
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


class BaseModel(ABC):
    """
    The abstract class of ML models.
    """

    def __init__(
        self,
        verbose: VerboseType,
        random_state: RandomStateType,
    ) -> None:
        self._verbose = VerboseLevel(verbose)
        self._rng = np.random.default_rng(random_state)
        self.is_fitted_ = False

    def _check_is_fitted(self) -> None:
        """Check whether the model is fitted."""
        if not self.is_fitted_:
            msg = "Operation was not successfull. The model is not fitted yet."
            raise RuntimeError(msg)

    @_validate_params({"filepath": [str]})
    def save(self, filepath: str) -> None:
        """Save the model state.

        Args:
            filepath: absolute/relative path to the created file with '.joblib' file extension
        """
        self._check_is_fitted()
        if not filepath.endswith(".joblib"):
            msg = f"Expected a path with .joblib extension but {filepath} was provided."
            raise RuntimeError(msg)

        state_dict = {k: v for k, v in self.__dict__.items()}
        joblib.dump(state_dict, filepath, compress=3)

    @_validate_params({"filepath": [str]})
    def load(self, filepath: str) -> None:
        """Load the model state.

        Args:
            filepath: absolute/relative path to the existing file with '.joblib' file extension
        """
        if not Path(filepath).exists():
            msg = "The specified file doesn't exist."
            raise RuntimeError(msg)

        if not filepath.endswith(".joblib"):
            msg = f"Expected a path with .joblib extension but {filepath} was provided."
            raise RuntimeError(msg)

        state_dict = joblib.load(filepath)
        for attr, val in state_dict.items():
            setattr(self, attr, val)

    def _validate_data(
        self,
        x: ArrayLike,
        y: ArrayLike | None = None,
        sample_weight: ArrayLike | None = None,
        reset: bool = False,
    ) -> tuple[Float2D, Int1D | Float1D | None, Float1D | None]:
        """Validate input data.

        Args:
            x: features
            y: optional target data
            sample_weight: optional sample weights
            reset: whether to reset n_features or check them
        """
        if y is not None:
            x_arr, y_arr = _check_x_y(x, y, ensure_2d=True)

            estimator_type = getattr(self, "_estimator_type", None)
            match estimator_type:
                case None:
                    raise RuntimeError(
                        "_estimator_type variable is not defined. Check whether the correct estimator is used."
                    )
                case "regressor":
                    if not np.issubdtype(y_arr.dtype, np.floating):
                        raise TypeError(
                            f"Regressor received discrete labels of type '{y_arr.dtype}'. Expected floating-point."
                        )
                case "classifier" | "clusterer":
                    if not np.issubdtype(y_arr.dtype, np.integer):
                        raise TypeError(
                            f"{estimator_type.title()} received continuous or invalid labels of type '{y_arr.dtype}'. Expected discrete integer."
                        )
        else:
            x_arr = _check_array(x, ensure_2d=True)
            y_arr = None

        n_samples = x_arr.shape[0]
        if sample_weight is not None:
            sw_arr = _check_sample_weight(sample_weight, n_samples)
        else:
            sw_arr = None

        n_features = x_arr.shape[1]
        if reset:
            self.n_features_in_ = n_features
        else:
            if n_features != self.n_features_in_:
                raise ValueError(
                    f"Expected {self.n_features_in_} features, got {n_features} instead."
                )

        return x_arr, y_arr, sw_arr


class BaseClassifier(BaseModel):
    """
    The abstract class of ML classifiers.
    """

    _estimator_type = "classifier"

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

        self.classes_ = np.unique(y)
        self.n_classes_ = self.classes_.size

        self._fit(x_arr, y_arr, sw_arr)
        self.is_fitted_ = True
        return self

    @abstractmethod
    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None: ...

    def fit_predict(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Int1D:
        self.fit(x, y, sample_weight)
        return self._predict(x)

    def predict(self, x: ArrayLike) -> Int1D:
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x)
        return self._predict(x_arr)

    @abstractmethod
    def _predict(self, x: Float2D) -> Int1D:
        pass

    def predict_proba(self, x: ArrayLike) -> Float2D:
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x)
        return self._predict_proba(x_arr)

    @abstractmethod
    def _predict_proba(self, x: Float2D) -> Float2D:
        pass

    def predict_log_proba(self, x: ArrayLike) -> Float2D:
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x)
        return self._predict_log_proba(x_arr)

    @abstractmethod
    def _predict_log_proba(self, x: Float2D) -> Float2D:
        pass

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
    """
    The abstract class of ML regressors.
    """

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
        return self._predict(x)

    def predict(self, x: ArrayLike) -> Float1D:
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x)
        return self._predict(x_arr)

    @abstractmethod
    def _predict(self, x: Float2D) -> Float1D:
        pass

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
    """
    The abstract class of ML clusterers.
    """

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

    def fit_predict(
        self, x: ArrayLike, y: None = None, sample_weight: ArrayLike | None = None
    ) -> Int1D:
        self.fit(x, y, sample_weight)
        return self._predict(x)

    def score(
        self, x: ArrayLike, y: ArrayLike | None, sample_weight: ArrayLike | None = None
    ) -> float:
        self._check_is_fitted()
        x_arr, y_arr, sw_arr = self._validate_data(x, y, sample_weight)

        return self._score(x_arr, y_arr, sw_arr)

    def _score(
        self,
        x: Float2D,
        y: Int1D | None,
        sample_weight: Float1D | None,
    ) -> float:
        """
        Calculate adjusted rand index (ARI) when true cluster labels are provided.
        Calculates Silhouette Score otherwise.
        General case, may be overwritten in specific models.
        """
        y_pred = self._predict(x)
        if y is None:
            score = silhouette_score(x, y_pred)
        else:
            score = adjusted_rand_index(y, y_pred)

        return score


class BaseProjection(BaseModel):
    """
    The abstract class of ML dimensionality reduction models.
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

    def fit_transform(self, x: ArrayLike, y: None = None) -> Float2D:
        self.fit(x, y)
        return self._transform(x)

    def transform(self, x: ArrayLike) -> Float2D:
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x)
        return self._transform(x_arr)

    def _transform(self, x: Float2D) -> Float2D:
        raise NotImplementedError()

    def inverse_transform(self, x: ArrayLike) -> Float2D:
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x)
        return self._inverse_transform(x_arr)

    def _inverse_transform(self, x: Float2D) -> Float2D:
        raise NotImplementedError()
