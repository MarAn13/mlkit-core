import functools
import inspect
import types
import warnings
from collections.abc import Callable
from functools import wraps
from typing import Any, Literal, get_args, get_origin

import numpy as np
from numpy.typing import ArrayLike

from ._typing import (
    Float1D,
    Float2D,
    Int1D,
    Int2D,
)


class Interval:
    """Numeric interval for parameter validation.

    Args:
        type_: Allowed data type.
        left: Left interval bound.
        right: Right interval bound.
        closed: Defines the interval type.
            - `"both"`: [left, right]
            - `"left"`: [left, right)
            - `"right"`: (left, right]
            - `"neither"`: (left, right)
    """

    def __init__(
        self,
        type_: Any,
        left: int | float | None,
        right: int | float | None,
        closed: Literal["left", "right", "both", "neither"] = "both",
    ) -> None:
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
    """NumPy arrays validation."""
    if not isinstance(val, np.ndarray):
        return False

    # 1D float
    if alias in [
        Float1D,
    ]:
        return val.ndim == 1 and np.issubdtype(val.dtype, np.floating)

    # 2D float
    if alias in [
        Float2D,
    ]:
        return val.ndim == 2 and np.issubdtype(val.dtype, np.floating)

    # 1D int
    if alias in [Int1D]:
        return val.ndim == 1 and np.issubdtype(val.dtype, np.integer)

    # 2D int
    if alias in [Int2D]:
        return val.ndim == 2 and np.issubdtype(val.dtype, np.integer)

    return False


def _check_type_alias(val: Any, alias: Any) -> bool:
    """Type alias expansion and check for complex types (e.g. MetricType)."""
    if alias is Any:
        return True

    if get_origin(alias) is Literal:
        allowed_values = get_args(alias)
        if val in allowed_values:
            return True
        return hasattr(val, "value") and val.value in allowed_values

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

    return not isinstance(val, np.ndarray) and val == alias


def _validate_params(constraints: dict | Callable | None = None) -> Callable:
    """Decorator for parameter validation.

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
                            f"{self.__class__.__name__} is missing the '{name}' attribute defined in '_parameter_constraints'"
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
                    # classes and interfaces
                    elif isinstance(option, type) and isinstance(val, option):
                        is_valid = True
                        break

                if not is_valid:
                    raise ValueError(
                        f"Parameter '{param_name}' of '{self.__class__.__name__}' has unsupported value {val!r}"
                    )

            return func(self, *args, **kwargs)

        return wrapper

    # no args in outermost function received
    if callable(constraints):
        return decorator(constraints)

    return decorator


def _check_sample_weight(sample_weight: ArrayLike, n_samples: int) -> Float1D:
    """Validates sample weights against the number of samples."""
    try:
        sw_arr = np.asarray(sample_weight, dtype=np.float64)
    except (ValueError, TypeError) as e:
        msg = "Expected numeric array for sample weights"
        raise TypeError(msg) from e

    if not np.isfinite(sw_arr).all():
        msg = "Sample weights contain 'nan' or 'inf'"
        raise ValueError(msg)

    if sw_arr.ndim != 1:
        msg = f"Expected 1D sample weight array, got {sw_arr.ndim}D"
        raise ValueError(msg)

    if len(sw_arr) != n_samples:
        msg = f"Sample weight length mismatch: data has {n_samples} samples, weights have {len(sw_arr)}"
        raise ValueError(msg)

    if np.any(sw_arr < 0):
        msg = "Sample weights cannot contain negative values"
        raise ValueError(msg)

    if np.sum(sw_arr) == 0:
        msg = "The sum of sample weights cannot be zero"
        raise ValueError(msg)

    return sw_arr


def _check_array(x: ArrayLike, ensure_2d: bool = True) -> Float1D | Float2D:
    """Validates whether the input array is floating-valued and of appropriate shape."""
    try:
        x_arr = np.asarray(x, dtype=np.float64)
    except (ValueError, TypeError) as e:
        msg = "Expected numeric array (convertible to float64)"
        raise TypeError(msg) from e

    if not np.isfinite(x_arr).all():
        msg = "Array contains 'nan' or 'inf'"
        raise ValueError(msg)

    if ensure_2d and x_arr.ndim != 2:
        msg = f"Expected 2D array, got {x_arr.ndim}D"
        raise ValueError(msg)

    return x_arr


def _check_x_y(x: ArrayLike, y: ArrayLike) -> tuple[Float2D, Int1D | Float1D]:
    """Validate input."""
    x_arr = _check_array(x, ensure_2d=True)
    try:
        y_arr = np.asarray(y)

        if not np.issubdtype(y_arr.dtype, np.integer):
            y_arr = y_arr.astype(np.float64)

    except (ValueError, TypeError) as e:
        msg = "Expected numeric array target variable"
        raise TypeError(msg) from e

    if y_arr.ndim == 2 and y_arr.shape[1] == 1:
        y_arr = y_arr.ravel()
        warnings.warn(
            "Expected a 1D array, got a column-vector 'y'. Converting to 1D array...",
            stacklevel=2,
        )

    if y_arr.ndim != 1:
        raise ValueError(f"Expected a 1D array, got {y_arr.ndim}D")

    if not np.isfinite(y_arr).all():
        msg = "Target variable array contains 'nan' or 'inf'"
        raise ValueError(msg)

    if len(x_arr) != len(y_arr):
        msg = (
            f"Object number missmatch between 'x' ({len(x_arr)}) and 'y' ({len(y_arr)})"
        )
        raise ValueError(msg)

    return x_arr, y_arr


class _AvailableIf:
    """A descriptor that dynamically controls the visibility of a class method.

    If the provided `check` function evaluates to `False` for a given instance, accessing the decorated method raises an `AttributeError`, effectively hiding it from built-in functions like `hasattr`.

    Args:
        check: Function that accepts the instance and returns a boolean indicating whether a method should be available.
        fn: Actual instance method being wrapped and conditionally exposed.
    """

    def __init__(self, check: Callable[..., bool], fn: Callable[..., Any]) -> None:
        self.check = check
        self.fn = fn

        # assign fn metadata to the class
        functools.update_wrapper(self, fn)

    def __get__(self, instance: Any, owner: Any) -> Any:
        """Triggered when accessing the decorated attribute on a class or instance.

        Args:
            instance: Instance of the class accessing the attribute, or `None` if accessed via class.
            owner: Class type that owns this descriptor.

        Returns:
            Descriptor itself if accessed via class, or a bound method if the condition is satisfied.

        Raises:
            AttributeError: When accessed via an instance and the `check` condition returns `False`.
        """
        # check whether the call is for a class attribute
        if instance is None:
            return self

        # if the call is for an instance attribute
        # check whether the condition is satisfied
        if not self.check(instance):
            raise AttributeError(
                f"'{owner.__name__}' object has no attribute '{self.fn.__name__}'"
            )

        # create and return an instance bound method
        return types.MethodType(self.fn, instance)


def _available_if(
    check: Callable[..., bool],
) -> Callable[[Callable[..., Any]], _AvailableIf]:
    """An interface validation decorator to conditionally hide or show a method.

    Args:
        check: Function that accepts the instance and returns a boolean indicating whether a method should be available.

    Returns:
        A decorator function that replaces the original method with an `_AvailableIf` descriptor.
    """

    def decorator(fn: Callable[..., Any]) -> _AvailableIf:
        return _AvailableIf(check, fn)

    return decorator
