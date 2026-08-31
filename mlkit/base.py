from abc import ABC, abstractmethod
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
from .utils._logging import scope_logger_level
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
        self.verbose = VerboseLevel(verbose)
        self._rng = np.random.default_rng(random_state)
        self.is_fitted_ = False

    def score(self, x: ArrayLike, y: ArrayLike) -> float:
        self._check_is_fitted()
        x, y, _ = self._validate_data(x, y)
        return self._score(x, y)

    @abstractmethod
    def _score(self, x: Float2D, y: Int1D | Float1D) -> float:
        pass

    def _check_is_fitted(self) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            if not self.is_fitted_:
                msg = "Operation was not successfull. The model is not fitted yet."
                scope_logger.error(msg)
                raise RuntimeError(msg)

    @_validate_params({"filepath": [str]})
    def save(self, filepath: str) -> None:
        """
        Save the model state.

        Args:
            filepath: absolute/relative path to the created file with '.joblib' file extension
        """
        self._check_is_fitted()
        state_dict = {k: v for k, v in self.__dict__.items()}
        if not state_dict:
            with scope_logger_level(
                self.__class__.__name__, self.verbose
            ) as scope_logger:
                msg = "State dictionary was not initialized successfully."
                scope_logger.error(msg)
            raise RuntimeError(msg)
        joblib.dump(state_dict, filepath, compress=3)

    @_validate_params({"filepath": [str]})
    def load(self, filepath: str) -> None:
        """
        Load the model state.

        Args:
            filepath: absolute/relative path to the existing file with '.joblib' file extension
        """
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
            x, y = _check_x_y(x, y, ensure_2d=True)

            estimator_type = getattr(self, "_estimator_type", None)
            match estimator_type:
                case None:
                    raise RuntimeError(
                        "_estimator_type variable is not defined. Check whether the correct estimator is used."
                    )
                case "regressor":
                    if not np.issubdtype(y.dtype, np.floating):
                        raise TypeError(
                            f"Regressor received discrete labels of type '{y.dtype}'. Expected floating-point."
                        )
                case "classifier" | "clusterer":
                    if not np.issubdtype(y.dtype, np.integer):
                        raise TypeError(
                            f"{estimator_type.title()} received continuous or invalid labels of type '{y.dtype}'. Expected discrete integer."
                        )
        else:
            x = _check_array(x, ensure_2d=True)

        if sample_weight is not None:
            n_samples = x.shape[0]
            sample_weight = _check_sample_weight(sample_weight, n_samples)

        n_features = x.shape[1]
        if reset:
            self.n_features_in_ = n_features
        else:
            if n_features != self.n_features_in_:
                raise ValueError(
                    f"Expected {self.n_features_in_} features, got {n_features} instead."
                )

        return x, y, sample_weight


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
        super().__init__(verbose, random_state)

    @_validate_params
    def fit(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        self._fit(x, y, sample_weight)
        return self

    def fit_predict(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Int1D:
        self.fit(x, y, sample_weight)
        return self._predict(x)

    def predict(self, x: ArrayLike) -> Int1D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)
        return self._predict(x)

    @abstractmethod
    def _predict(self, x: Float2D) -> Int1D:
        pass

    def predict_proba(self, x: ArrayLike) -> Float2D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)
        return self._predict_proba(x)

    @abstractmethod
    def _predict_proba(self, x: Float2D) -> Float2D:
        pass

    def predict_log_proba(self, x: ArrayLike) -> Float2D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)
        return self._predict_log_proba(x)

    @abstractmethod
    def _predict_log_proba(self, x: Float2D) -> Float2D:
        pass

    def _score(
        self, x: Float2D, y: Int1D, sample_weight: Float1D | None = None
    ) -> float:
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
        super().__init__(verbose, random_state)

    @_validate_params
    def fit(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        self._fit(x, y, sample_weight)
        return self

    def fit_predict(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Float1D:
        self.fit(x, y, sample_weight)
        return self._predict(x)

    def predict(self, x: ArrayLike) -> Float1D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)
        return self._predict(x)

    @abstractmethod
    def _predict(self, x: Float2D) -> Float1D:
        pass

    def _score(
        self, x: Float2D, y: Float1D, sample_weight: Float1D | None = None
    ) -> float:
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
        super().__init__(verbose, random_state)

    @_validate_params
    def fit(
        self,
        x: ArrayLike,
        y: None = None,
        sample_weight: ArrayLike | None = None,
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        self._fit(x, y, sample_weight)
        return self

    def fit_predict(
        self, x: ArrayLike, y: None = None, sample_weight: ArrayLike | None = None
    ) -> Int1D:
        self.fit(x, y, sample_weight)
        return self._predict(x)

    def _score(
        self,
        x: Float2D,
        y: Int1D | None = None,
        sample_weight: Float1D | None = None,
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
        super().__init__(verbose, random_state)

    @_validate_params
    def fit(self, x: ArrayLike, y: None = None) -> Self:
        x, y, _ = self._validate_data(x, y, reset=True)
        self._fit(x, y)
        return self

    def fit_transform(self, x: ArrayLike, y: None = None) -> Float2D:
        self.fit(x, y)
        return self._transform(x)

    def transform(self, x: ArrayLike) -> Float2D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)
        return self._transform(x)

    def _transform(self, x: Float2D) -> Float2D:
        raise NotImplementedError()

    def inverse_transform(self, x: ArrayLike) -> Float2D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)
        return self._inverse_transform(x)

    def _inverse_transform(self, x: Float2D) -> Float2D:
        raise NotImplementedError()

    def _score(self, x: Float2D, y: None = None) -> float:
        raise NotImplementedError()
