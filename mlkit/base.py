"""Base classes, mixins, and other abstractions.

Core abstract interfaces defining the lifecycle across all estimators in the framework.
"""

import copy
import functools
import inspect
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, ClassVar, Literal, Never, Protocol, Self, overload

import joblib
import numpy as np
from numpy.typing import ArrayLike

from mlkit.utils._validation import _match_type

from .metrics import (
    accuracy,
    coefficient_of_determination,
)
from .utils._ops import encode_class_labels
from .utils._typing import (
    ClassLabels1D,
    Float1D,
    Float2D,
    Int1D,
    Int2D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from .utils._validation import (
    _check_class_labels,
    _check_cluster_labels,
    _check_sample_weight,
    _format_options,
    _validate_array,
    validate_params,
)

__all__ = [
    "BaseEstimator",
    "ProbabilityMixin",
    "DecisionFunctionMixin",
    "TransformerMixin",
    "InverseTransformerMixin",
    "BaseClassifier",
    "BaseRegressor",
    "BaseClusterer",
    "BaseProjection",
    "BaseWeightedClusterer",
]


def _fit_context(func: Callable) -> Callable:
    """Decorator for estimator `fit` methods to validate bound state.

    Validates attributes stored in the instance (`self`) against the class-level `_parameter_constraints`.
    Should only be used to validate arguments originally passed during `__init__`.

    Args:
        func: The `fit` method of an estimator instance.

    Returns:
        Wrapped `fit` method that enforces class-level constraints prior to execution.
    """

    @functools.wraps(func)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        # fallback if _parameter_constraints is not defined
        active_constraints = getattr(self, "_parameter_constraints", {})
        context_name = f"{self.__class__.__name__}"

        # validate attributes bound to the instance
        for param_name, valid_options in active_constraints.items():
            if not hasattr(self, param_name):
                raise AttributeError(
                    f"{context_name} is missing the {param_name!r} attribute defined in _parameter_constraints"
                )

            val = getattr(self, param_name)

            # validate instance attribute against class constraints
            if not any(_match_type(val, opt) for opt in valid_options):
                raise ValueError(
                    f"The {param_name!r} parameter of {context_name!r} must be one of {{{_format_options(valid_options)}}}. Got {val!r} instead"
                )

        return func(self, *args, **kwargs)

    return wrapper


@functools.cache
def _get_param_names(cls: type) -> tuple[str, ...]:
    """Extract hyperparameter names from an estimator's `__init__` signature.

    Args:
        cls: The estimator class whose `__init__` parameters will be extracted.

    Returns:
        Tuple of hyperparameter names.
    """
    sig = inspect.signature(cls.__init__)
    return tuple(
        name
        for name, param in sig.parameters.items()
        if name != "self"
        and param.kind
        not in (param.VAR_POSITIONAL, param.VAR_KEYWORD)  # exclude *args and **kwargs
    )


def _clone_value(val: Any) -> Any:
    """Recursively clone an estimator parameter value.

    Args:
        val: The hyperparameter value or nested estimator to clone.

    Returns:
        An independent, unfitted copy of the provided parameter value.
    """
    if isinstance(val, BaseEstimator):
        return val.clone()
    if isinstance(val, (list, tuple)):
        return type(val)(_clone_value(item) for item in val)

    return copy.deepcopy(val)


# --- Protocols ---


class _EstimatorProtocol(Protocol):
    """Protocol that describes `BaseEstimator` functionality.

    Expected to be used with classes that are based on the `BaseEstimator` functionality (including mixins) and inherited by other protocols.
    """

    _is_fitted: bool

    n_features_in_: int

    def _check_is_fitted(self) -> None: ...

    def get_params(self) -> dict[str, Any]: ...

    def set_params(self, **params: Any) -> Self: ...

    def clone(self) -> Self: ...

    def save(self, filepath: str) -> None: ...

    def load(self, filepath: str) -> None: ...


class _NumericValidationProtocol(Protocol):
    @property
    def _copy_x(self) -> bool: ...

    @property
    def _copy_y(self) -> bool: ...

    @overload
    def _validate_data(
        self,
        x: ArrayLike,
        y: None = None,
        sample_weight: ArrayLike | None = None,
        reset: bool = False,
        skip_feature_check: bool = False,
        allow_nan: bool = False,
        copy_x: bool | None = None,
        copy_y: bool | None = None,
    ) -> tuple[Float2D, None, Float1D]: ...

    @overload
    def _validate_data(
        self,
        x: ArrayLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None = None,
        reset: bool = False,
        skip_feature_check: bool = False,
        allow_nan: bool = False,
        copy_x: bool | None = None,
        copy_y: bool | None = None,
    ) -> tuple[Float2D, Any, Float1D]: ...


class _ClassifierProtocol(_EstimatorProtocol, _NumericValidationProtocol, Protocol):
    """Protocol that describes `BaseClassifier` functionality.

    Expected to be used with Mixin classes or inherited by other protocols.
    """

    _estimator_type: ClassVar[Literal["classifier"]] = "classifier"

    classes_: ClassLabels1D
    n_classes_: int

    def fit(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self: ...

    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None: ...

    def fit_predict(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> ClassLabels1D: ...

    def predict(self, x: ArrayLike) -> ClassLabels1D: ...

    def _predict(self, x: Float2D) -> Int1D: ...

    def score(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> float: ...

    def _score(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> float: ...


class _ProbabilityMixinProtocol(_ClassifierProtocol, Protocol):
    def predict_proba(self, x: ArrayLike) -> Float2D: ...
    def _predict_proba(self, x: Float2D) -> Float2D: ...
    def predict_log_proba(self, x: ArrayLike) -> Float2D: ...
    def _predict_log_proba(self, x: Float2D) -> Float2D: ...


class _DecisionFunctionMixinProtocol(_ClassifierProtocol, Protocol):
    def decision_function(self, x: ArrayLike) -> Float2D: ...
    def _decision_function(self, x: Float2D) -> Float2D: ...


class _TransformerMixinProtocol[ReturnType: (Float2D, Int2D)](
    _EstimatorProtocol, _NumericValidationProtocol, Protocol
):
    _allow_nan: ClassVar[bool]

    def transform(self, x: ArrayLike) -> ReturnType: ...
    def _transform(self, x: Float2D) -> ReturnType: ...


class _InverseTransformerMixinProtocol[XType: (Float2D, Int2D)](
    _EstimatorProtocol, _NumericValidationProtocol, Protocol
):
    _allow_nan: ClassVar[bool]

    def inverse_transform(self, x: ArrayLike) -> Float2D: ...
    def _inverse_transform(self, x: XType) -> Float2D: ...


# --- Core Estimator ---


class BaseEstimator(ABC):
    """Base abstraction for all estimator classes.

    Attributes:
        _is_fitted: Flag that indicates the estimator's training state.
        n_features_in_: The number of features the estimator is originally fitted with. Used in the input data validation.
    """

    _is_fitted: bool

    n_features_in_: int

    def __init__(self) -> None:
        self._is_fitted = False

    def _check_is_fitted(self) -> None:
        """Check whether the model is fitted."""
        if not self._is_fitted:
            msg = "Operation was not successful. The model is not fitted yet"
            raise RuntimeError(msg)

    def get_params(self) -> dict[str, Any]:
        """Get hyperparameters for this estimator from `__init__` signature."""
        return {name: getattr(self, name) for name in _get_param_names(type(self))}

    def set_params(self, **params: Any) -> Self:
        """Set hyperparameters on this estimator and return `self`."""
        valid_params = self.get_params()
        for key, value in params.items():
            if key not in valid_params:
                raise ValueError(
                    f"Invalid parameter {key!r} for estimator {type(self).__name__}"
                )
            setattr(self, key, value)
        return self

    def clone(self) -> Self:
        """Return an unfitted copy of the estimator with identical hyperparameters."""
        params = {k: _clone_value(v) for k, v in self.get_params().items()}
        return type(self)(**params)

    @validate_params({"filepath": [str]})
    def save(self, filepath: str) -> None:
        """Save the model state.

        Args:
            filepath: Absolute/relative path to the created file with `.joblib` file extension.
        """
        self._check_is_fitted()
        if not filepath.endswith(".joblib"):
            msg = f"Expected a path with '.joblib' extension, got {filepath}"
            raise RuntimeError(msg)

        state_dict = {k: v for k, v in self.__dict__.items()}
        joblib.dump(state_dict, filepath, compress=3)

    @validate_params({"filepath": [str]})
    def load(self, filepath: str) -> None:
        """Load the model state.

        Args:
            filepath: Absolute/relative path to the existing file with `.joblib` file extension.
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


# --- Public Mixins ---


class ProbabilityMixin(ABC):
    """Mixin for classifiers that can estimate class probabilities."""

    def predict_proba(self: _ProbabilityMixinProtocol, x: ArrayLike) -> Float2D:
        """Probability estimates for each class.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.

        Returns:
            Probabilities of shape `(n_samples, n_classes)`.
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x, copy_x=False)
        return self._predict_proba(x_arr)

    @abstractmethod
    def _predict_proba(self, x: Float2D) -> Float2D: ...

    def predict_log_proba(self: _ProbabilityMixinProtocol, x: ArrayLike) -> Float2D:
        """Log of probability estimates for each class.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.

        Returns:
            Log-probabilities of shape `(n_samples, n_classes)`.
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x, copy_x=False)
        return self._predict_log_proba(x_arr)

    @abstractmethod
    def _predict_log_proba(self, x: Float2D) -> Float2D: ...


class DecisionFunctionMixin(ABC):
    """Mixin for classifiers that can compute confidence scores.

    The confidence score for a sample is proportional to the signed distance of that sample to the hyperplane.
    """

    def decision_function(
        self: _DecisionFunctionMixinProtocol, x: ArrayLike
    ) -> Float2D:
        """Evaluate the decision function for the samples in `x`.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.

        Returns:
            Scores of shape `(n_samples, n_classes)`.
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x, copy_x=False)

        return self._decision_function(x_arr)

    @abstractmethod
    def _decision_function(self, x: Float2D) -> Float2D: ...


class TransformerMixin[ReturnType: (Float2D, Int2D)](ABC):
    """Mixin for estimators that can transform new data."""

    _allow_nan: ClassVar[bool] = False

    def transform(
        self: _TransformerMixinProtocol[ReturnType], x: ArrayLike
    ) -> ReturnType:
        """Transform `x` using the fitted estimator.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.

        Returns:
            Transformed data array.
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x, allow_nan=self._allow_nan, copy_x=False)
        return self._transform(x_arr)

    @abstractmethod
    def _transform(self, x: Float2D) -> ReturnType: ...


class InverseTransformerMixin(ABC):
    """Mixin for estimators that can invert a transformation."""

    _allow_nan: ClassVar[bool] = False

    def inverse_transform(
        self: _InverseTransformerMixinProtocol, x: ArrayLike
    ) -> Float2D:
        """Transform `x` back to the original representation.

        Args:
            x: Transformed feature matrix of shape `(n_samples, n_features_out)`.

        Returns:
            Reconstructed feature matrix of shape `(n_samples, n_features)`.
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(
            x, skip_feature_check=True, allow_nan=self._allow_nan, copy_x=False
        )
        return self._inverse_transform(x_arr)

    @abstractmethod
    def _inverse_transform(self, x: Float2D) -> Float2D: ...


# --- Private Mixins ---


class _NumericValidationMixin[TargetT: ClassLabels1D | Int1D | Float1D]:
    """Mixin that provides numerical data validation and feature-count tracking."""

    @property
    def _copy_x(self) -> bool:
        return False

    @property
    def _copy_y(self) -> bool:
        return False

    @overload
    def _validate_data(
        self: _EstimatorProtocol,
        x: ArrayLike,
        y: None = None,
        sample_weight: ArrayLike | None = None,
        reset: bool = False,
        skip_feature_check: bool = False,
        allow_nan: bool = False,
        copy_x: bool | None = None,
        copy_y: bool | None = None,
    ) -> tuple[Float2D, None, Float1D]: ...

    @overload
    def _validate_data(
        self: _EstimatorProtocol,
        x: ArrayLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None = None,
        reset: bool = False,
        skip_feature_check: bool = False,
        allow_nan: bool = False,
        copy_x: bool | None = None,
        copy_y: bool | None = None,
    ) -> tuple[Float2D, TargetT, Float1D]: ...

    def _validate_data(
        self: _EstimatorProtocol,
        x: ArrayLike,
        y: ArrayLike | None = None,
        sample_weight: ArrayLike | None = None,
        reset: bool = False,
        skip_feature_check: bool = False,
        allow_nan: bool = False,
        copy_x: bool | None = None,
        copy_y: bool | None = None,
    ) -> tuple[Float2D, TargetT | None, Float1D]:
        """Validate input data, target labels, sample weights, and feature count.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.
            y: Targets of shape `(n_samples,)`.
            sample_weight: Sample weights of shape `(n_samples,)`.
            reset: Whether to set `n_features_in_` or validate against the existing `n_features_in_`.
            skip_feature_check: Whether to skip the `n_features_in_` check when `reset=False`.
            allow_nan: Whether `nan` values are permitted in `x`.
            copy_x: If `True`, forces a new writeable copy of `x`. If `None`, falls back to `self._copy_x`.
            copy_y: If `True`, forces a new writeable copy of `y`. If `None`, falls back to `self._copy_y`.

        Returns:
            - `x_arr`: Validated feature matrix of shape `(n_samples, n_features)`.
            - `y_arr`: Validated targets of shape `(n_samples,)`, or `None` if `y` is not provided.
            - `sw_arr`: Validated sample weights of shape `(n_samples,)`.
        """
        should_copy_x = getattr(self, "_copy_x", False) if copy_x is None else copy_x
        should_copy_y = getattr(self, "_copy_y", False) if copy_y is None else copy_y

        x_arr = _validate_array(
            x, ndim=2, dtype=np.float64, allow_nan=allow_nan, copy=should_copy_x
        )
        n_samples, n_features = x_arr.shape

        if y is not None:
            estimator_type = getattr(self, "_estimator_type", None)
            match estimator_type:
                case None:
                    raise RuntimeError(
                        "_estimator_type variable is not defined. Check whether estimator is correctly implemented"
                    )
                case "regressor":
                    y_arr = _validate_array(
                        y, ndim=1, dtype=np.float64, allow_nan=False, copy=should_copy_y
                    )
                case "classifier":
                    y_arr = _check_class_labels(y)
                case "clusterer":
                    y_arr = _check_cluster_labels(y)
                case _:
                    y_arr = _validate_array(
                        y, ndim=1, dtype=np.float64, allow_nan=False, copy=should_copy_y
                    )

            if len(x_arr) != len(y_arr):
                raise ValueError(
                    f"Expected the same length for x and y, got {len(x_arr)} and {len(y_arr)} respectively"
                )
        else:
            y_arr = None

        sw_arr = _check_sample_weight(sample_weight, n_samples)

        if reset:
            self.n_features_in_ = n_features
        elif not skip_feature_check:
            if n_features != self.n_features_in_:
                raise ValueError(
                    f"Expected {self.n_features_in_} features in x, got {n_features}"
                )

        return x_arr, y_arr, sw_arr


class _RandomStateMixin:
    """Mixin for estimators that require random number generation.

    Attributes:
        random_state: Controls the randomness of the estimator.
    """

    random_state: RandomStateType

    @property
    def _rng(self) -> np.random.Generator:
        """Return the lazily initialized random generator."""
        if not hasattr(self, "_rng_instance"):
            self._rng_instance = np.random.default_rng(self.random_state)
        return self._rng_instance


class _VerboseMixin:
    """Mixin for estimators that support verbosity logging.

    Attributes:
        verbose: Verbosity level.
    """

    verbose: VerboseType

    @property
    def _verbose(self) -> VerboseLevel:
        """Return the parsed verbosity level."""
        if not hasattr(self, "_verbose_instance"):
            self._verbose_instance = VerboseLevel(self.verbose)
        return self._verbose_instance


# --- Composed Base Estimators ---


class BaseClassifier(BaseEstimator, _NumericValidationMixin[ClassLabels1D]):
    """Base abstraction for classifiers.

    Attributes:
        _estimator_type: Indicates the estimator's type.
        classes_: The original classes seen during `fit` of shape `(n_classes,)`.
        n_classes: The number of classes seen during `fit`.
    """

    _estimator_type: ClassVar[Literal["classifier"]] = "classifier"

    classes_: ClassLabels1D
    n_classes_: int

    def __init__(self) -> None:
        super().__init__()

    @_fit_context
    def fit(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        """Fit the classifier according to the given training data.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.
            y: Class labels of shape `(n_samples,)`.
            sample_weight: Sample weights of shape `(n_samples,)`. If `None`, samples are equally weighted.

        Returns:
            Fitted classifier instance.
        """
        x_arr, y_arr, sw_arr = self._validate_data(x, y, sample_weight, reset=True)
        self.classes_, self.n_classes_, y_enc = encode_class_labels(y_arr)

        self._fit(x_arr, y_enc, sw_arr)
        self._is_fitted = True

        return self

    @abstractmethod
    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None: ...

    def fit_predict(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> ClassLabels1D:
        """Fit the classifier and predict class labels for `x`.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.
            y: Class labels of shape `(n_samples,)`.
            sample_weight: Sample weights of shape `(n_samples,)`. If `None`, samples are equally weighted.

        Returns:
            Predicted class labels of shape `(n_samples,)`.
        """
        self.fit(x, y, sample_weight)
        return self.predict(x)

    def predict(self, x: ArrayLike) -> ClassLabels1D:
        """Predict class labels for samples in `x`.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.

        Returns:
            Predicted class labels of shape `(n_samples,)`.
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x, copy_x=False)

        class_indices = self._predict(x_arr)
        return self.classes_[class_indices]

    @abstractmethod
    def _predict(self, x: Float2D) -> Int1D: ...

    def score(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> float:
        """Return the mean accuracy on the given feature matrix and class labels.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.
            y: Class labels of shape `(n_samples,)`.
            sample_weight: Sample weights of shape `(n_samples,)`. If `None`, samples are equally weighted.

        Returns:
            Mean classification accuracy.
        """
        self._check_is_fitted()
        x_arr, y_arr, sw_arr = self._validate_data(
            x, y, sample_weight, copy_x=False, copy_y=False
        )
        return self._score(x_arr, y_arr, sw_arr)

    def _score(self, x: Float2D, y: ClassLabels1D, sample_weight: Float1D) -> float:
        y_pred = self.predict(x)
        return accuracy(y, y_pred, sample_weight)


class BaseRegressor(BaseEstimator, _NumericValidationMixin[Float1D]):
    """Base abstraction for regressors.

    Attributes:
        _estimator_type: Indicates the estimator's type.
    """

    _estimator_type: ClassVar[Literal["regressor"]] = "regressor"

    def __init__(self) -> None:
        super().__init__()

    @_fit_context
    def fit(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        """Fit the regressor according to the given training data.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.
            y: Target values of shape `(n_samples,)`.
            sample_weight: Sample weights of shape `(n_samples,)`. If `None`, samples are equally weighted.

        Returns:
            Fitted regressor instance.
        """
        x_arr, y_arr, sw_arr = self._validate_data(x, y, sample_weight, reset=True)

        self._fit(x_arr, y_arr, sw_arr)
        self._is_fitted = True

        return self

    @abstractmethod
    def _fit(self, x: Float2D, y: Float1D, sample_weight: Float1D) -> None: ...

    def fit_predict(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Float1D:
        """Fit the regressor and predict target values for `x`.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.
            y: Target values of shape `(n_samples,)`.
            sample_weight: Sample weights of shape `(n_samples,)`. If `None`, samples are equally weighted.

        Returns:
            Predicted target values of shape `(n_samples,)`.
        """
        self.fit(x, y, sample_weight)
        return self.predict(x)

    def predict(self, x: ArrayLike) -> Float1D:
        """Predict target values for samples in `x`.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.

        Returns:
            Predicted target values of shape `(n_samples,)`.
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x, copy_x=False)
        return self._predict(x_arr)

    @abstractmethod
    def _predict(self, x: Float2D) -> Float1D: ...

    def score(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> float:
        """Return the coefficient of determination of the prediction.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.
            y: Target values of shape `(n_samples,)`.
            sample_weight: Sample weights of shape `(n_samples,)`. If `None`, samples are equally weighted.

        Returns:
            Coefficient of determination.
        """
        self._check_is_fitted()
        x_arr, y_arr, sw_arr = self._validate_data(
            x, y, sample_weight, copy_x=False, copy_y=False
        )

        return self._score(x_arr, y_arr, sw_arr)

    def _score(self, x: Float2D, y: Float1D, sample_weight: Float1D | None) -> float:
        y_pred = self._predict(x)
        return coefficient_of_determination(y, y_pred, sample_weight)


class BaseClusterer(BaseEstimator, _NumericValidationMixin[Int1D]):
    """Base abstraction for clusterers.

    Attributes:
        _estimator_type: Indicates the estimator's type.
    """

    _estimator_type: ClassVar[Literal["clusterer"]] = "clusterer"

    def __init__(self) -> None:
        super().__init__()

    @_fit_context
    def fit(self, x: ArrayLike, y: None = None) -> Self:
        """Fit the clusterer according to the given training data.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.
            y: Ignored. Present for API consistency by convention.

        Returns:
            Fitted clusterer instance.
        """
        x_arr, _, _ = self._validate_data(x, reset=True)

        self._fit(x_arr)
        self._is_fitted = True

        return self

    @abstractmethod
    def _fit(self, x: Float2D) -> None: ...

    @abstractmethod
    def fit_predict(self, x: ArrayLike, y: None = None) -> Int1D:
        """Fit the clusterer and predict cluster labels for `x`.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.
            y: Ignored. Present for API consistency by convention.

        Returns:
            Predicted cluster labels of shape `(n_samples,)`.
        """
        ...


class BaseProjection(BaseEstimator, _NumericValidationMixin[Never]):
    """Base abstraction for dimensionality reduction models.

    Attributes:
        _estimator_type: Indicates the estimator's type.
    """

    _estimator_type: ClassVar[Literal["projection"]] = "projection"

    def __init__(self) -> None:
        super().__init__()

    @_fit_context
    def fit(self, x: ArrayLike, y: None = None) -> Self:
        """Fit the projection model according to the given training data.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.
            y: Ignored. Present for API consistency by convention.

        Returns:
            Fitted projection model instance.
        """
        x_arr, _, _ = self._validate_data(x, y, reset=True)
        self._fit(x_arr)
        self._is_fitted = True
        return self

    @abstractmethod
    def _fit(self, x: Float2D) -> None: ...

    @abstractmethod
    def fit_transform(self, x: ArrayLike, y: None = None) -> Float2D:
        """Fit the projection model and transform `x`.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.
            y: Ignored. Present for API consistency by convention.

        Returns:
            Projected feature matrix of shape `(n_samples, n_components)`.
        """
        ...


# --- Composed Base Estimators Children ---


class BaseWeightedClusterer(BaseClusterer):
    """Base abstraction for weighted clusterers.

    Attributes:
        _estimator_type: Indicates the estimator's type.
    """

    @_fit_context
    def fit(
        self, x: ArrayLike, y: None = None, sample_weight: ArrayLike | None = None
    ) -> Self:
        """Fit the weighted clusterer according to the given training data.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.
            y: Ignored. Present for API consistency by convention.
            sample_weight: Sample weights of shape `(n_samples,)`. If `None`, samples are equally weighted.

        Returns:
            Fitted clusterer instance.
        """
        x_arr, _, sw_arr = self._validate_data(x, y, sample_weight, reset=True)
        self._fit_weighted(x_arr, sw_arr)
        self._is_fitted = True
        return self

    def _fit(self, x: Float2D) -> None:
        self._fit_weighted(x, np.ones(x.shape[0], dtype=np.float64))

    @abstractmethod
    def _fit_weighted(self, x: Float2D, sample_weight: Float1D) -> None: ...

    @abstractmethod
    def fit_predict(
        self, x: ArrayLike, y: None = None, sample_weight: ArrayLike | None = None
    ) -> Int1D:
        """Fit the weighted clusterer and predict cluster labels for `x`.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.
            y: Ignored. Present for API consistency by convention.
            sample_weight: Sample weights of shape `(n_samples,)`. If `None`, samples are equally weighted.

        Returns:
            Predicted cluster labels of shape `(n_samples,)`.
        """
        ...
