import inspect
import itertools
from collections.abc import Callable
from typing import Any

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


def build_valid_param_grid(
    constrained_obj: BaseModel | Callable[..., Any],
) -> dict[str, list[Any]]:
    """Parses a constrained object to extract its parameter constraints and build a grid of valid hyperparameters.

    Supports estimator classes/instances containing `_parameter_constraints` or independent functions (and methods) wrapped with the `@validate_params` decorator.

    Args:
        constrained_obj: An estimator class, estimator instance, decorated function or method.

    Returns:
        A dictionary mapping parameter names to a list of valid test values. Format: `{"param_name": [val_1, val_2, ...]}`.
    """
    if isinstance(constrained_obj, type) and issubclass(constrained_obj, BaseModel):
        constraints = getattr(constrained_obj, "_parameter_constraints", {})
    else:
        constraints = extract_constraints(constrained_obj)

    grid = {}

    ignored_params = {"random_state", "verbose", "verbose_interval"}

    for param_name, constraint_list in constraints.items():
        if param_name in ignored_params:
            continue

        valid_values = []
        for constraint in constraint_list:
            # process known values (custom callables and classes are not supported)
            if isinstance(constraint, Interval):
                if constraint.type_ is int:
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

                    l_bound, r_bound = int(l_bound), int(r_bound)

                elif constraint.type_ is float:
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

                    l_bound, r_bound = float(l_bound), float(r_bound)

                valid_values.extend([l_bound, r_bound])
            elif constraint is bool:
                valid_values.extend([False, True])
            elif isinstance(constraint, (str, bool)):
                valid_values.extend([constraint])

        # drop duplicates
        if valid_values:
            grid[param_name] = list(dict.fromkeys(valid_values))

    return grid


def generate_cartesian_params(
    grid: dict[str, int | float | bool | str],
    invalid_combinations: list[dict] | None = None,
    invalid_keys: list[str] | None = None,
):
    """Computes the Cartesian product of the grid of hyperparameters."""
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
        case_id = "-".join(f"{k}:{v}" for k, v in param_dict.items())

        marks = []
        for invalid_combo in invalid_combinations:
            mask = invalid_combo["mask"]
            if all(param_dict.get(k) == v for k, v in mask.items()):
                marks.append(pytest.mark.xfail(raises=invalid_combo["raises"]))
                case_id = f"{case_id}-EXPECTED_FAIL"
                break

        cases.append(pytest.param(param_dict, id=case_id, marks=marks))

    return cases
