import inspect
import itertools
from collections.abc import Callable
from functools import lru_cache, partial
from types import UnionType
from typing import Any, Literal, TypeAliasType, Union, get_args, get_origin

import pytest

from mlkit.base import BaseModel
from mlkit.utils._validation import Interval


def extract_constraints(func: Callable[..., Any]) -> dict[str, Any]:
    """Extract the constraints dictionary from a function or method wrapped with `@validate_params`.

    Args:
        func: The decorated function or method to inspect.

    Returns:
        The parameters constraints dictionary, or an empty dictionary if the function is not wrapped with `@validate_params` or has no constraints.
    """
    cur_func = func

    while cur_func:
        try:
            closure_vars = inspect.getclosurevars(cur_func)
            if "constraints" in closure_vars.nonlocals:
                return closure_vars.nonlocals["constraints"]

        except (TypeError, ValueError):
            ...

        # step down (inside another wrapper)
        if hasattr(cur_func, "__wrapped__"):
            cur_func = getattr(cur_func, "__wrapped__")
        else:
            break

    return {}


def _values_from_constraint(constraint: Any) -> list[Any]:
    """Resolves a single constraint into concrete test values."""
    match constraint:
        case None:
            return [None]

        case TypeAliasType():
            return _values_from_constraint(constraint.__value__)

        case _ if get_origin(constraint) in (Union, UnionType):
            return [
                val
                for member in get_args(constraint)
                for val in _values_from_constraint(member)
            ]

        case _ if get_origin(constraint) is Literal:
            return list(get_args(constraint))

        case Interval():
            match constraint.type_:
                case _ if constraint.type_ is int:
                    l_bound = (
                        constraint.left
                        if constraint.left is not None
                        else (
                            -100 if constraint.right is None else constraint.right - 10
                        )
                    )
                    r_bound = (
                        constraint.right
                        if constraint.right is not None
                        else (100 if constraint.left is None else constraint.left + 10)
                    )
                    if constraint.closed not in ("left", "both"):
                        l_bound += 1
                    if constraint.closed not in ("right", "both"):
                        r_bound -= 1

                    return [int(l_bound), int(r_bound)]

                case _ if constraint.type_ is float:
                    l_bound = (
                        constraint.left
                        if constraint.left is not None
                        else (
                            -1.0 if constraint.right is None else constraint.right - 0.5
                        )
                    )
                    r_bound = (
                        constraint.right
                        if constraint.right is not None
                        else (1.0 if constraint.left is None else constraint.left + 0.5)
                    )
                    if constraint.closed not in ("left", "both"):
                        l_bound += 1e-4
                    if constraint.closed not in ("right", "both"):
                        r_bound -= 1e-4

                    return [float(l_bound), float(r_bound)]

                case _:
                    return []

        case _ if constraint is bool:
            return [False, True]
        case _ if constraint is int:
            return [-5, 5]
        case _ if constraint is float:
            return [-10.0, 10.0]
        case int() | float() | bool() | str():
            return [constraint]
        case _:
            return []


def build_valid_param_grid(
    constrained_obj: type[BaseModel] | Callable[..., Any],
) -> dict[str, list[Any]]:
    """Parses a constrained object to extract its parameter constraints and build a grid of valid hyperparameters.

    Supports estimator classes containing `_parameter_constraints` or independent functions (and methods) wrapped with the `@validate_params` decorator.

    Args:
        constrained_obj: An estimator class, decorated function or method.

    Returns:
        A dictionary mapping parameter names to a list of valid test values. Format: `{"param_name": [val_1, val_2, ...]}`.
    """
    if isinstance(constrained_obj, type) and issubclass(constrained_obj, BaseModel):
        constraints = getattr(constrained_obj, "_parameter_constraints", {})
    else:
        constraints = extract_constraints(constrained_obj)

    grid = {}

    IGNORED_PARAMS = {"random_state", "verbose", "verbose_interval"}

    for param_name, constraint_list in constraints.items():
        if param_name in IGNORED_PARAMS:
            continue

        valid_values = []
        for constraint in constraint_list:
            valid_values.extend(_values_from_constraint(constraint))

        # drop duplicates
        if valid_values:
            grid[param_name] = list(dict.fromkeys(valid_values))

    return grid


def _format_param_val(val: Any) -> str:
    """Formats classes, functions, and estimator instances into clean pytest IDs."""
    if isinstance(val, type) or callable(val):
        return getattr(val, "__name__", str(val))
    if isinstance(val, BaseModel):
        return type(val).__name__

    return str(val)


def generate_cartesian_params(
    grid: dict[str, list[Any]],
    *,
    invalid_combinations: list[dict[str, Any]] | None = None,
    invalid_keys: list[str] | None = None,
) -> list[Any]:
    """Computes the Cartesian product of a hyperparameter grid.

    Args:
        grid: Mapping of parameter names to lists of candidate values.
        invalid_combinations: List of rules marking matching parameter combinations as expected failures, each containing `"mask"` and `"raises"` keys.
        invalid_keys: Parameter names to exclude from the grid before computing the Cartesian product.

    Returns:
        List containing every combination of parameter values, formatted IDs, and any `xfail` marks.
    """
    if invalid_keys is not None:
        invalid_set = set(invalid_keys)
        grid_filtered = {k: v for k, v in grid.items() if k not in invalid_set}
    else:
        grid_filtered = grid

    if invalid_combinations is None:
        invalid_combinations = []

    keys = list(grid_filtered.keys())
    values = list(grid_filtered.values())

    combinations = list(itertools.product(*values))

    cases = []
    for combo in combinations:
        param_dict = dict(zip(keys, combo))
        case_id = "-".join(f"{k}:{_format_param_val(v)}" for k, v in param_dict.items())

        marks = []
        for invalid_combo in invalid_combinations:
            mask = invalid_combo["mask"]
            if all(param_dict.get(k) == v for k, v in mask.items()):
                marks.append(pytest.mark.xfail(raises=invalid_combo["raises"]))
                case_id = f"{case_id}-EXPECTED_FAIL"
                break

        cases.append(pytest.param(param_dict, id=case_id, marks=marks))

    return cases


def generate_tway_params(
    grid: dict[str, list[Any]],
    *,
    strength: int = 2,
    invalid_combinations: list[dict[str, Any]] | None = None,
    invalid_keys: list[str] | None = None,
) -> list[Any]:
    """Greedily select a minimal subset of cases covering all t-way parameter tuples.

    Args:
        grid: Mapping of parameter names to lists of candidate values.
        strength: Interaction strength (`t`) specifying how many parameters are combined in every tuple (e.g. 2 for pairwise).
        invalid_combinations: List of rules marking matching parameter combinations as expected failures, each containing `"mask"` and `"raises"` keys.
        invalid_keys: Parameter names to exclude from the grid before generating combinations.

    Returns:
        A minimal list that covers all unique t-way `(parameter, value)` interactions across the grid.
    """
    all_cases = generate_cartesian_params(
        grid, invalid_combinations=invalid_combinations, invalid_keys=invalid_keys
    )
    if not all_cases:
        return []

    # get all parameter names
    keys = list(all_cases[0].values[0].keys())

    t = min(strength, len(keys))

    # get all t-combinations for each exhaustive test
    candidate_tuples = [
        {
            tuple((k, p.values[0][k]) for k in combo)
            for combo in itertools.combinations(keys, t)
        }
        for p in all_cases
    ]

    # unique combinations which must be covered by tests
    uncovered = set().union(*candidate_tuples)

    selected = []
    while uncovered:
        # select a test that covers as many combinations as possible
        best_idx = max(
            range(len(all_cases)),
            key=lambda i: len(candidate_tuples[i] & uncovered),
        )
        selected.append(all_cases[best_idx])
        uncovered -= candidate_tuples[best_idx]

    return selected


def get_param_cases(
    obj: type[BaseModel] | Callable[..., Any],
    *,
    strategy: Literal["cartesian", "2-way", "3-way"] = "cartesian",
    grid_overrides: dict[str, list[Any] | Callable[[list[Any]], list[Any]]]
    | None = None,
    invalid_combinations: list[dict[str, Any]] | None = None,
    invalid_keys: list[str] | None = None,
) -> list[Any]:
    """Builds a parameter grid for an estimator or function and generates pytest cases.

    Args:
        obj: estimator class or callable whose signature defines the base parameter grid.
        strategy: Combination generation strategy.
            - `"cartesian"`: full Cartesian product
            - `"2-way"`: pairwise coverage
            - `"3-way"`: 3-wise interaction coverage
        grid_overrides: Mapping of parameter names to explicit value lists or transformation callables applied to the base grid.
        invalid_combinations: List of rules marking matching parameter combinations as expected failures, each containing `"mask"` and `"raises"` keys.
        invalid_keys: Parameter names to exclude from the grid before generating test cases.

    Returns:
        List of `pytest.ParameterSet` objects.
    """
    grid = build_valid_param_grid(obj)
    if grid_overrides is not None:
        for key, override in grid_overrides.items():
            if callable(override):
                if key in grid:
                    grid[key] = override(grid[key])
            else:
                grid[key] = override

    match strategy:
        case "cartesian":
            generator = generate_cartesian_params
        case "2-way":
            generator = partial(generate_tway_params, strength=2)
        case "3-way":
            generator = partial(generate_tway_params, strength=3)

    return generator(
        grid,
        invalid_combinations=invalid_combinations,
        invalid_keys=invalid_keys,
    )


@lru_cache(maxsize=None)
def _has_random_state(obj: type[BaseModel] | Callable[..., Any]) -> bool:
    """Check whether a model class or callable accepts a `random_state` parameter."""
    return "random_state" in inspect.signature(obj).parameters


def call_with_seed(
    obj: type[BaseModel] | Callable[..., Any], *args: Any, **kwargs: Any
) -> BaseModel | Any:
    """Instantiate a model or call a function with `random_state=42` if supported."""
    if "random_state" not in kwargs and _has_random_state(obj):
        kwargs["random_state"] = 42

    return obj(*args, **kwargs)


def check_model_constraints(
    estimator_cls: type[BaseModel],
    params: dict[str, Any],
    *data: Any,
    known_errors: list[str] | None = None,
) -> BaseModel:
    """Instantiates and fits an estimator.

    Args:
        estimator_cls: Estimator class to instantiate with `params`.
        params: Hyperparameter dictionary passed as keyword arguments to `estimator_cls`.
        *data: Positional dataset arguments (e.g. `x` or `x, y`) passed to `model.fit`.
        known_errors: Substrings of expected `ValueError` messages that mark the test case as `pytest.xfail` instead of failing.

    Returns:
        The fitted model instance.
    """
    try:
        model = call_with_seed(estimator_cls, **params)
        assert not model._is_fitted, "Expected not fitted estimator"

        model.fit(*data)
        assert model._is_fitted, "Expected fitted estimator"
    except ValueError as e:
        error_msg = str(e)

        if known_errors and any(err in error_msg for err in known_errors):
            pytest.xfail(reason=error_msg)

        raise

    return model


def check_function_constraints(
    func: Callable[..., Any],
    params: dict[str, Any],
    *data: Any,
    known_errors: list[str] | None = None,
) -> Any:
    """Calls a function with provided parameters.

    Args:
        func: Callable to invoke with `params`.
        params: Argument dictionary passed as keyword arguments to `func`.
        *data: Positional arguments passed to `func`.
        known_errors: Substrings of expected `ValueError` messages that mark the test case as `pytest.xfail` instead of failing.

    Returns:
        The return value of `func(*data, **params)`.
    """
    try:
        return call_with_seed(func, *data, **params)
    except ValueError as e:
        error_msg = str(e)

        if known_errors and any(err in error_msg for err in known_errors):
            pytest.xfail(reason=error_msg)

        raise


def clamp(
    min_val: int | float | None, max_val: int | float | None
) -> Callable[[list[Any]], list[Any]]:
    """Creates a grid transformer that bounds numeric values within `[min_val, max_val]`.

    Duplicate values are removed.

    Args:
        min_val: Inclusive lower bound for numeric values.
        max_val: Inclusive upper bound for numeric values.

    Returns:
        A callable taking a list of parameter values and returning a deduplicated list with numeric entries clamped to the specified bounds.
    """

    def _clamp(vals: list[Any]) -> list[Any]:
        new_vals = []
        for v in vals:
            val = v

            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if min_val is not None:
                    val = max(val, min_val)
                if max_val is not None:
                    val = min(val, max_val)

            new_vals.append(val)

        # return unique
        return list(dict.fromkeys(new_vals))

    return _clamp
