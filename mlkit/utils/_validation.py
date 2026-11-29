import functools
import inspect
import types
import warnings
from collections.abc import Callable
from typing import Any, Literal, Sequence, get_args, get_origin

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

from ._ops import NumericalConstants
from ._typing import (
    ClassLabels1D,
    ClassLabelsLike,
    ClusterLabels1D,
    ClusterLabelsLike,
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

    if alias in [
        Float1D,
    ]:
        return val.ndim == 1 and np.issubdtype(val.dtype, np.floating)

    if alias in [
        Float2D,
    ]:
        return val.ndim == 2 and np.issubdtype(val.dtype, np.floating)

    if alias in [Int1D]:
        return val.ndim == 1 and np.issubdtype(val.dtype, np.integer)

    if alias in [Int2D]:
        return val.ndim == 2 and np.issubdtype(val.dtype, np.integer)

    return False


def _check_type_alias(val: Any, alias: Any) -> bool:
    """Type alias expansion and check."""
    if alias is Any:
        return True

    if get_origin(alias) is Literal:
        allowed_values = get_args(alias)
        if val in allowed_values:
            return True

        return hasattr(val, "value") and val.value in allowed_values

    actual_type = getattr(alias, "__value__", alias)
    origin = get_origin(actual_type)

    # if the alias is NumPy array variant but val is a list, reject
    is_array_alias = (
        origin is np.ndarray or getattr(actual_type, "__name__", "") == "ndarray"
    )
    if is_array_alias and not isinstance(val, np.ndarray):
        return False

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


def validate_params(constraints: dict[str, Any]) -> Callable:
    """Decorator to validate arguments passed to a function or method signature.

    This decorator inspects the runtime arguments passed to the decorated function or method, and validates them using the provided constraints dictionary.

    Args:
        constraints: Dictionary mapping parameter names to a collection of allowed types, values, or intervals.

    Returns:
        Decorated function with runtime signature validation.
    """

    def decorator(func: Callable) -> Callable:
        sig = inspect.signature(func)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # bind and apply defaults to passed arguments
            bound_args = sig.bind(*args, **kwargs)
            bound_args.apply_defaults()
            source_args = bound_args.arguments

            context_name = func.__qualname__

            for param_name, valid_options in constraints.items():
                if param_name not in source_args:
                    continue

                val = source_args[param_name]
                if not _is_value_valid(val, valid_options):
                    raise ValueError(
                        f"Parameter {param_name!r} of {context_name!r} has unsupported value {val!r}"
                    )

            return func(*args, **kwargs)

        return wrapper

    return decorator


def _is_value_valid(val: Any, valid_options: list | tuple) -> bool:
    """Validation helper to verify if a value satisfies any of the given constraints.

    Args:
        val: The parameter value to validate.
        valid_options: Collection of acceptable types, instances, intervals, or helper structures.

    Returns:
        `True` if the value satisfies at least one constraint option, `False` otherwise.
    """
    for option in valid_options:
        # tuple validation
        if isinstance(option, types.GenericAlias) and option.__origin__ is tuple:
            # validate inner constraints of the tuple and rebind the option to tuple to validate the type itself later on
            if not (
                isinstance(val, tuple)
                and len(val) == len(option.__args__)
                and all(isinstance(v, t) for v, t in zip(val, option.__args__))
            ):
                continue

            option = tuple

        # custom Numpy arrays check
        if hasattr(option, "__value__") and _check_array_type(val, option):
            return True
        # other types check (Callable, python types, etc.)
        elif _check_type_alias(val, option):
            return True
        # Interval specific check
        elif isinstance(option, Interval) and val in option:
            return True
        # class inheritance check
        elif isinstance(option, type) and isinstance(val, option):
            return True

    return False


def _check_sample_weight(sample_weight: ArrayLike | None, n_samples: int) -> Float1D:
    """Validates sample weights against the number of samples."""
    if sample_weight is None:
        return np.ones(n_samples, dtype=np.float64)

    try:
        sw_arr = np.asarray(sample_weight, dtype=np.float64)
    except (ValueError, TypeError) as e:
        raise ValueError(
            f"Expected numeric array-like coercible to np.floating for sample_weight, got {type(sample_weight).__name__}"
        ) from e

    if sw_arr.ndim != 1:
        raise ValueError(f"Expected 1D array for sample_weight, got {sw_arr.ndim}D")

    if len(sw_arr) != n_samples:
        raise ValueError(
            f"Expected n_samples={n_samples} size for sample_weight, got {len(sw_arr)}"
        )

    if not np.isfinite(sw_arr).all():
        raise ValueError("Expected finite values in sample_weight, got nan or inf")

    if np.any(sw_arr < 0):
        raise ValueError("Expected non-negative values for sample_weight")

    if sw_arr.sum() <= NumericalConstants.EPS_64:
        raise ValueError(f"Expected non-zero sum for sample_weight, got {sw_arr.sum()}")

    return sw_arr


def _check_array(
    x: ArrayLike, *, ndim: int | tuple[int, ...] | None = 2
) -> np.ndarray[Any, Any]:
    """Validate that the input is coercible to `np.ndarray`, non-empty, and of expected dimensionality.

    Args:
        x: Input array-like object to validate.
        ndim: Expected number of dimensions (or tuple of allowed dimensions). If `None`, any dimensionality is accepted.

    Returns:
        Converted `np.ndarray`.
    """
    try:
        x_arr = np.asarray(x)
    except (ValueError, TypeError) as e:
        raise ValueError(
            f"Expected array-like coercible to np.ndarray, got {type(x).__name__}"
        ) from e

    if ndim is not None:
        allowed_dims = (ndim,) if isinstance(ndim, int) else ndim
        if x_arr.ndim not in allowed_dims:
            expected_str = " or ".join(f"{d}D" for d in allowed_dims)
            raise ValueError(f"Expected {expected_str} array, got {x_arr.ndim}D")

    if x_arr.size == 0:
        raise ValueError(f"Expected non-empty array, got {x_arr.shape} shape")

    return x_arr


def _check_array_dtype(
    x: np.ndarray[Any, Any],
    *,
    dtype: DTypeLike | tuple[DTypeLike, ...] | None = np.float64,
) -> np.ndarray[Any, Any]:
    """Validate or cast `np.ndarray` dtype.

    Args:
        x: Input `np.ndarray`.
        dtype: Concrete target dtype to cast to (e.g. `np.float64`), a tuple of allowed dtypes (e.g. `(np.floating, np.integer)`), or `None` to preserve the existing dtype.

    Returns:
        Validated (and optionally cast) `np.ndarray`.
    """
    if dtype is None:
        return x

    if isinstance(dtype, tuple):
        if not any(np.issubdtype(x.dtype, allowed) for allowed in dtype):
            allowed_names = ", ".join(
                d.__name__ if isinstance(d, type) else np.dtype(d).name for d in dtype
            )
            raise ValueError(
                f"Expected np.ndarray with dtype matching ({allowed_names}), got {x.dtype.name}"
            )

        return x

    target_dtype = np.dtype(dtype)
    if x.dtype == np.bool_ and np.issubdtype(target_dtype, np.number):
        raise ValueError(
            f"Expected numeric np.ndarray coercible to {target_dtype.name}, got boolean np.ndarray"
        )

    try:
        return x.astype(target_dtype, copy=False)
    except (ValueError, TypeError) as e:
        raise ValueError(
            f"Expected np.ndarray coercible to {target_dtype.name}, got {x.dtype.name}"
        ) from e


def _check_array_finiteness(
    x: np.ndarray[Any, Any], *, allow_nan: bool = False
) -> None:
    """Validate that a floating-valued `np.ndarray` contains no `inf` (and optionally `nan`).

    Args:
        x: Input `np.ndarray`. Non-floating `np.ndarrays` are ignored.
        allow_nan: Whether to allow `nan` values while still rejecting `inf`.
    """
    if not np.issubdtype(x.dtype, np.floating):
        return

    if allow_nan:
        if np.isinf(x).any():
            raise ValueError("np.ndarray contains inf")
    elif not np.isfinite(x).all():
        raise ValueError("np.ndarray contains nan or inf")


def _validate_array(
    x: ArrayLike,
    *,
    ndim: int | tuple[int, ...] | None = 2,
    dtype: DTypeLike | tuple[DTypeLike, ...] | None = np.float64,
    allow_nan: bool = False,
) -> np.ndarray[Any, Any]:
    """Validate array coercibility, dimensionality, dtype, and finiteness."""
    x_arr = _check_array(x, ndim=ndim)
    x_arr = _check_array_dtype(x_arr, dtype=dtype)
    _check_array_finiteness(x_arr, allow_nan=allow_nan)
    return x_arr


def _check_1d_sequence(y: ArrayLike) -> np.ndarray[tuple[int], Any]:
    """Validate that the input is a non-empty 1D container of homogeneous element types."""
    if not isinstance(y, (np.ndarray, list, tuple)):
        raise TypeError(f"Expected np.ndarray, list, or tuple, got {type(y).__name__}")

    if isinstance(y, (list, tuple)):
        kinds = {"bool" if isinstance(v, bool) else type(v).__name__ for v in y}
        if len(kinds) > 1:
            raise TypeError(f"Mixed types are not allowed: {kinds}")

    return _check_array(y, ndim=1)


def _check_class_labels(y: ArrayLike) -> ClassLabels1D:
    """Validates whether the input class labels array is 1D `np.ndarray`, `list`, or `tuple` of `int`, `bool`, or `str` type."""
    y_arr = _check_1d_sequence(y)

    # 'i': signed int, 'u': unsigned int, 'b': bool, 'U': np.str_, 'T': StringDType
    if y_arr.dtype.kind not in ("i", "u", "b", "U", "T"):
        raise TypeError(f"Expected int, bool or str, got {y_arr.dtype}")

    return y_arr


def _check_cluster_labels(labels: ArrayLike) -> ClusterLabels1D:
    """Validates 1D integer cluster labels (non-negative IDs or -1 for noise)."""
    labels_arr = _check_1d_sequence(labels)

    if labels_arr.dtype.kind not in ("i", "u"):
        raise TypeError(
            f"Expected integer-valued cluster labels, got {labels_arr.dtype}"
        )

    if labels_arr.min() < -1:
        raise ValueError(
            f"Cluster labels must be >= -1 (-1 reserved for noise), got min={labels_arr.min()}"
        )

    return labels_arr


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
