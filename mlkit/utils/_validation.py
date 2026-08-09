import inspect
import warnings
from collections.abc import Callable
from functools import wraps
from typing import Any, Literal, get_args, get_origin

import numpy as np

from ._typing import (
    ClusterLabels,
    Features,
    Features1D,
    Features2D,
    Float1D,
    Float2D,
    Gradient1D,
    Gradient2D,
    Int1D,
    Int2D,
    Logits1D,
    Logits2D,
    PositiveInt,
    Probs1D,
    Probs2D,
    ProjectedFeatures,
    Samples1D,
    Samples2D,
    TargetLabels,
    TargetValues,
)


class Interval:
    """
    Numeric interval for parameter validation.

    Args:
        type_: allowed data type
        left: left interval bound
        right: right interval bound
        closed: defines the interval type
            - "both": [left, right]
            - "left": [left, right)
            - "right": (left, right]
            - "neither": (left, right)
    """

    def __init__(
        self,
        type_: Any,
        left: int | float | None,
        right: int | float | None,
        closed: Literal["left", "right", "both", "neither"] = "both",
    ):
        self.type_ = type_
        self.left = left
        self.right = right
        self.closed = closed

    def __contains__(self, val: Any) -> bool:
        if not isinstance(val, self.type_):
            return False

        # check left bound
        if self.left is not None:
            if self.closed in ("both", "left") and val < self.left:
                return False
            if self.closed in ("neither", "right") and val <= self.left:
                return False

        # check right bound
        if self.right is not None:
            if self.closed in ("both", "right") and val > self.right:
                return False
            if self.closed in ("neither", "left") and val >= self.right:
                return False

        return True


def _check_array_type(val: Any, alias: Any) -> bool:
    """
    NumPy arrays validation.
    """
    if not isinstance(val, np.ndarray):
        return False

    # 1D float
    if alias in [
        Samples1D,
        Features1D,
        TargetValues,
        Logits1D,
        Probs1D,
        Gradient1D,
        Float1D,
    ]:
        return val.ndim == 1 and np.issubdtype(val.dtype, np.floating)

    # 2D float
    if alias in [
        Features,
        Features2D,
        Samples2D,
        ProjectedFeatures,
        Logits2D,
        Probs2D,
        Gradient2D,
        Float2D,
    ]:
        return val.ndim == 2 and np.issubdtype(val.dtype, np.floating)

    # 1D int
    if alias in [TargetLabels, ClusterLabels, Int1D]:
        return val.ndim == 1 and np.issubdtype(val.dtype, np.integer)

    # 2D int
    if alias in [Int2D]:
        return val.ndim == 2 and np.issubdtype(val.dtype, np.integer)

    return False


def _check_type_alias(val: Any, alias: Any) -> bool:
    """
    Type alias expansion and check for complex types (e.g. MetricType).
    """
    if alias is Any:
        return True

    if get_origin(alias) is Literal:
        allowed_values = get_args(alias)
        if val in allowed_values:
            return True
        if hasattr(val, "value") and val.value in allowed_values:
            return True

        return False

    actual_type = getattr(alias, "__value__", alias)
    origin = get_origin(actual_type)

    # complex alias
    if origin is not None or hasattr(alias, "__value__"):
        args = get_args(actual_type) if origin else get_args(alias)

        # clean type alias without Unions
        if not args and hasattr(alias, "__value__"):
            return _check_type_alias(val, alias.__value__)

        # check Unions
        for sub_arg in args:
            if _check_type_alias(val, sub_arg):
                return True
        return False

    if alias is Callable and callable(val):
        return True

    if isinstance(alias, type) and isinstance(val, alias):
        return True

    if not isinstance(val, np.ndarray) and val == alias:
        return True

    return False


def _validate_params(constraints: dict | Callable | None = None):
    """
    Decorator for parameter validation.
    Works by indexing '_parameter_constraints' dictionary.
    Can accept custom constraints via 'constraints' argument.
    """
    local_constraints = constraints if isinstance(constraints, dict) else None

    def decorator(func: Callable) -> Callable:
        sig = inspect.signature(func)

        @wraps(func)
        def wrapper(self, *args: Any, **kwargs: Any) -> Any:
            if local_constraints is not None:
                # local custom constraints passed as arg
                bound_args = sig.bind(self, *args, **kwargs)
                bound_args.apply_defaults()
                source_args = bound_args.arguments
                active_constraints = local_constraints
            else:
                # class-specific global constraints
                active_constraints = getattr(self, "_parameter_constraints", {})
                source_args = {}
                for name in active_constraints:
                    if not hasattr(self, name):
                        raise AttributeError(
                            f"{self.__class__.__name__} is missing the '{name}' attribute defined in '_parameter_constraints'."
                        )
                    source_args[name] = getattr(self, name)

            for param_name, valid_options in active_constraints.items():
                if param_name not in source_args:
                    continue

                val = source_args[param_name]

                # check whether any valid option is satisfied
                is_valid = False
                for option in valid_options:
                    if hasattr(option, "__value__") and _check_array_type(val, option):
                        is_valid = True
                        break
                    elif _check_type_alias(val, option):
                        is_valid = True
                        break
                    elif isinstance(option, Interval) and val in option:
                        is_valid = True
                        break

                if not is_valid:
                    raise ValueError(
                        f"Parameter '{param_name}' of {self.__class__.__name__} has unsupported value {repr(val)}."
                    )

            return func(self, *args, **kwargs)

        return wrapper

    # no args in outermost function received
    if callable(constraints):
        return decorator(constraints)

    return decorator


def _check_sample_weight(sample_weight: Any, n_samples: PositiveInt) -> Samples1D:
    """
    Validates sample weights against the number of samples.
    """
    try:
        sw_arr = np.asarray(sample_weight, dtype=np.float64)
    except (ValueError, TypeError) as e:
        msg = "Expected numeric array for sample weights."
        raise TypeError(msg) from e

    if not np.isfinite(sw_arr).all():
        msg = "Sample weights contain nan or inf."
        raise ValueError(msg)

    if sw_arr.ndim != 1:
        msg = f"Expected 1D sample weight array; got {sw_arr.ndim} instead."
        raise ValueError(msg)

    if len(sw_arr) != n_samples:
        msg = f"Sample weight length mismatch: data has {n_samples} samples, weights have {len(sw_arr)}."
        raise ValueError(msg)

    if np.any(sw_arr < 0):
        msg = "Sample weights cannot contain negative values."
        raise ValueError(msg)

    if np.sum(sw_arr) == 0:
        msg = "The sum of sample weights cannot be zero."
        raise ValueError(msg)

    return sw_arr


def _check_array(x: Any, ensure_2d: bool = True) -> Features:
    try:
        x_arr = np.asarray(x, dtype=np.float64)
    except (ValueError, TypeError) as e:
        msg = "Expected float 2D array of features."
        raise TypeError(msg) from e

    if not np.isfinite(x_arr).all():
        msg = "Feature array contains nan or inf."
        raise ValueError(msg)

    if ensure_2d and x_arr.ndim != 2:
        msg = f"Expected 2D feature array; got {x_arr.ndim} instead."
        raise ValueError(msg)

    return x_arr


def _check_x_y(x: Any, y: Any, ensure_2d: bool = True) -> tuple[np.ndarray, np.ndarray]:
    x_arr = _check_array(x, ensure_2d=ensure_2d)
    try:
        y_arr = np.asarray(y)
    except (ValueError, TypeError) as e:
        msg = "Expected numeric array target variable."
        raise TypeError(msg) from e

    if y_arr.ndim == 2 and y_arr.shape[1] == 1:
        y_arr = y_arr.ravel()
        warnings.warn(
            "A column-vector y was passed when a 1D array was expected. "
            "Converting to 1D array...",
            stacklevel=2,
        )

    if y_arr.ndim != 1:
        raise ValueError(
            f"Expected a 1D array for y, but got an array with shape {y_arr.shape} instead."
        )

    if not np.isfinite(y_arr).all():
        msg = "Target variable array contains nan or inf."
        raise ValueError(msg)

    if len(x_arr) != len(y_arr):
        msg = (
            f"Object number missmatch: x has length {len(x_arr)}, and y - {len(y_arr)}."
        )
        raise ValueError(msg)

    return x_arr, y_arr
