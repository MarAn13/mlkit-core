import functools
import inspect
import types
from collections.abc import Callable, Sequence
from typing import Any, Literal, TypeAliasType, Union, get_args, get_origin

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

from ._ops import NumericalConstants
from ._typing import ClassLabels1D, Float1D, Int1D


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
        if isinstance(val, bool) or not isinstance(val, self.type_):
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

    def __repr__(self) -> str:
        left_bracket = "[" if self.closed in ("both", "left") else "("
        right_bracket = "]" if self.closed in ("both", "right") else ")"
        left_val = "-inf" if self.left is None else self.left
        right_val = "inf" if self.right is None else self.right
        return f"{self.type_.__name__} in {left_bracket}{left_val}, {right_val}{right_bracket}"


def _format_type(opt: Any) -> list[str]:
    """Format a type, alias, or constraint into human-readable option strings."""
    # keep named array aliases concise (e.g. 'Float2D' instead of 'np.ndarray[...]')
    if isinstance(opt, TypeAliasType):
        inner = opt.__value__
        if get_origin(inner) is np.ndarray:
            return [opt.__name__]

        return _format_type(inner)

    if isinstance(opt, Interval):
        return [repr(opt)]

    origin = get_origin(opt)
    args = get_args(opt)

    if origin in (Union, types.UnionType):
        parts = []
        for arg in args:
            parts.extend(_format_type(arg))
        return parts

    if origin is Literal:
        return [repr(arg) for arg in args]

    # simplify Callable[[...], ...] -> 'Callable'
    if origin is Callable or opt is Callable:
        return ["Callable"]

    if origin in (list, tuple):
        if not args:
            return [origin.__name__]

        inner_str = ", ".join(", ".join(_format_type(a)) for a in args)
        return [f"{origin.__name__}[{inner_str}]"]

    if opt is Ellipsis:
        return ["..."]

    if opt is types.NoneType or opt is None:
        return ["None"]

    if isinstance(opt, type):
        return [opt.__name__]

    return [repr(opt)]


def _format_options(valid_options: list[Any] | tuple[Any, ...]) -> str:
    formatted = []
    for opt in valid_options:
        formatted.extend(_format_type(opt))

    # deduplicate while preserving order
    return ", ".join(dict.fromkeys(formatted))


def _unwrap_alias(alias: Any) -> Any:
    while isinstance(alias, TypeAliasType):
        alias = alias.__value__
    return alias


def _check_numpy_generic(val: Any, shape_arg: Any, dtype_arg: Any) -> bool:
    """Validate generic `np.ndarray` shape and dtypes."""
    if not isinstance(val, np.ndarray):
        return False

    shape_arg = _unwrap_alias(shape_arg)
    dtype_arg = _unwrap_alias(dtype_arg)

    # validate shape
    if get_origin(shape_arg) is tuple:
        shape_elems = get_args(shape_arg)
        if Ellipsis not in shape_elems and val.ndim != len(shape_elems):
            return False

    # validate dtype
    if get_origin(dtype_arg) is np.dtype:
        inner_dtype = _unwrap_alias(get_args(dtype_arg)[0])

        # handle Union dtypes
        dtype_options = (
            get_args(inner_dtype)
            if get_origin(inner_dtype) in (Union, types.UnionType)
            else (inner_dtype,)
        )

        valid_dtype = False
        for dt in dtype_options:
            dt = _unwrap_alias(dt)
            if dt is np.dtypes.StringDType:
                valid_dtype = isinstance(val.dtype, np.dtypes.StringDType)
            elif isinstance(val.dtype, np.dtypes.StringDType):
                valid_dtype = False
            else:
                # strip type params if present (e.g. np.floating[Any] -> np.floating)
                base_dt = get_origin(dt) or dt
                valid_dtype = np.issubdtype(val.dtype, base_dt)

            if valid_dtype:
                break

        if not valid_dtype:
            return False

    return True


def _check_is_array_like(val: Any) -> bool:
    """Validate generic array-like container (lists, tuples, arrays, Series/DataFrames)."""
    if isinstance(val, (str, bytes, bytearray)):
        return False

    if (
        hasattr(val, "__array__")
        or hasattr(val, "__array_interface__")
        or hasattr(val, "__dlpack__")
    ):
        return getattr(val, "ndim", 1) > 0

    return isinstance(val, Sequence)


def _match_type(val: Any, expected: Any) -> bool:
    """Recursively validate a value against types, aliases, and containers."""
    if expected is ArrayLike:
        return _check_is_array_like(val)

    expected = _unwrap_alias(expected)

    if expected is Any:
        return True

    if isinstance(expected, Interval):
        return val in expected

    origin = get_origin(expected)
    args = get_args(expected)

    if origin in (Union, types.UnionType):
        return any(_match_type(val, arg) for arg in args)

    if origin is Literal:
        return any((type(val) is type(arg) and val == arg) for arg in args)

    if origin is np.ndarray:
        return len(args) == 2 and _check_numpy_generic(val, args[0], args[1])

    if origin is list:
        if not isinstance(val, list):
            return False

        return not args or all(_match_type(item, args[0]) for item in val)

    if origin is tuple:
        if not isinstance(val, tuple):
            return False

        if not args:
            return True

        # N-dimensional tuple check
        if len(args) == 2 and args[1] is Ellipsis:
            return all(_match_type(item, args[0]) for item in val)

        # by-type tuple check
        return len(val) == len(args) and all(
            _match_type(v, t) for v, t in zip(val, args)
        )

    if origin is Callable or expected is Callable:
        return callable(val)

    if isinstance(expected, type):
        if expected is int and isinstance(val, bool):
            return False

        return isinstance(val, expected)

    if isinstance(expected, (str, int, float, bool, types.NoneType)):
        return type(val) is type(expected) and val == expected

    return False


def validate_params(constraints: dict[str, list[Any] | tuple[Any, ...]]) -> Callable:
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
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()

            for param_name, valid_options in constraints.items():
                if param_name not in bound.arguments:
                    continue

                val = bound.arguments[param_name]
                if not any(_match_type(val, opt) for opt in valid_options):
                    raise ValueError(
                        f"The {param_name!r} parameter of {func.__qualname__!r} must be one of {{{_format_options(valid_options)}}}. Got {val!r} instead"
                    )

            return func(*args, **kwargs)

        return wrapper

    return decorator


def _check_array(
    x: ArrayLike, *, ndim: int | tuple[int, ...] | None = 2, copy: bool = False
) -> np.ndarray[Any, Any]:
    """Validate that the input is coercible to `np.ndarray`, non-empty, and of expected dimensionality.

    Args:
        x: Input array-like object to validate.
        ndim: Expected number of dimensions (or tuple of allowed dimensions). If `None`, any dimensionality is accepted.
        copy: If `True`, forces a new writeable copy of the array.

    Returns:
        Converted `np.ndarray`.
    """
    try:
        x_arr = np.asarray(x, copy=True if copy else None)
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
    copy: bool = False,
) -> np.ndarray[Any, Any]:
    """Validate array coercibility, dimensionality, dtype, and finiteness."""
    x_arr = _check_array(x, ndim=ndim, copy=copy)
    x_arr = _check_array_dtype(x_arr, dtype=dtype)
    _check_array_finiteness(x_arr, allow_nan=allow_nan)
    return x_arr


def _check_sample_weight(sample_weight: ArrayLike | None, n_samples: int) -> Float1D:
    """Validates sample weights against the number of samples."""
    if sample_weight is None:
        return np.ones(n_samples, dtype=np.float64)

    sw_arr = _validate_array(sample_weight, ndim=1, dtype=np.float64, allow_nan=False)

    if len(sw_arr) != n_samples:
        raise ValueError(
            f"Expected n_samples={n_samples} size for sample_weight, got {len(sw_arr)}"
        )

    if np.any(sw_arr < 0):
        raise ValueError("Expected non-negative values for sample_weight")

    if sw_arr.sum() <= NumericalConstants.EPS_64:
        raise ValueError(f"Expected non-zero sum for sample_weight, got {sw_arr.sum()}")

    return sw_arr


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


def _check_cluster_labels(labels: ArrayLike) -> Int1D:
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
