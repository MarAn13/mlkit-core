import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from mlkit.base import BaseEstimator, _fit_context
from mlkit.utils._typing import Float2D, Int1D, MetricType, RandomStateType
from mlkit.utils._validation import Interval, validate_params


class MockEstimator(BaseEstimator):
    """Dummy estimator to test `_fit_context` validation."""

    _parameter_constraints = {
        "concrete_types": (float, int, str, bool),
        "interval_val": (
            Interval(int, None, 1, "right"),
            Interval(float, 5.0, 10.0, "right"),
        ),
        "type_aliases": (Float2D, Int1D, MetricType, RandomStateType),
        "concrete_values": (1.0, 10, "auto", True, None),
        "containers": (
            list[int],
            tuple[int, ...],
            tuple[int, float],
            tuple[int, float, str],
            list[list[str]],
        ),
        "unparameterized_containers": (list, tuple),
        "callables": (Callable,),
    }

    def __init__(
        self,
        concrete_types=1.0,
        interval_val=0,
        type_aliases=42,
        concrete_values="auto",
        containers=None,
        unparameterized_containers=(),
        callables=len,
    ):
        self.concrete_types = concrete_types
        self.interval_val = interval_val
        self.type_aliases = type_aliases
        self.concrete_values = concrete_values
        self.containers = [] if containers is None else containers
        self.unparameterized_containers = unparameterized_containers
        self.callables = callables

    @_fit_context
    def fit(self): ...


VALID_CASES = {
    "concrete_types": [3.14, 42, "valid_str", False],
    "interval_val": [-100, 1, 5.001, 10.0],
    "type_aliases": [
        np.zeros((2, 2), dtype=np.float64),  # Float2D
        np.zeros((1,), dtype=np.int64),  # Int1D
        "euclidean",  # MetricType
        42,  # RandomStateType
        None,  # RandomStateType
    ],
    "concrete_values": [1.0, 10, "auto", True, None],
    "containers": [
        [],  # empty list[int]
        [1, 2, 3, 4, 5],  # list[int]
        (),  # empty tuple[int, ...]
        (1, 2, 3, 4),  # tuple[int, ...]
        (1, 2.5),  # tuple[int, float]
        (6, 3.0, "str"),  # tuple[int, float, str]
        [["a", "b"], ["c"]],  # nested list[list[str]]
        [[]],  # nested empty inner list
    ],
    "unparameterized_containers": [[1, "a", None], (1, "a", None)],
    "callables": [lambda x: x, len, MockEstimator],
}

INVALID_CASES = {
    "concrete_types": [None, str, {"a": 1}],
    "interval_val": [
        2,  # > 1 for int interval
        5.0,  # left boundary excluded for (5.0, 10.0]
        10.1,  # > 10.0
        0.5,  # float in int-only range (-inf, 1]
        "5.5",  # wrong type
        True,  # bool is a subclass of int
        np.zeros((2,)),
    ],
    "type_aliases": [
        "invalid_metric_name",  # invalid MetricType
        np.zeros((2,), dtype=np.float64),  # wrong ndim for Float2D
        np.zeros((2, 2), dtype=np.int64),  # wrong ndim for Int1D
        np.zeros((2,), dtype=bool),  # wrong dtype
        [1, 2, 3],  # list instead of np.ndarray
    ],
    "concrete_values": [
        2.0,
        11,
        "manual",
        False,
        1,  # catches 1 == True bug
        0,  # catches 0 == False bug
    ],
    "containers": [
        [1, "2", 3],  # wrong element type in list[int]
        [True, False],  # bool inside list[int]
        (
            1.5,
            2.5,
        ),  # not a list for list[int], and wrong 1st type for tuple[int, float]
        (1, "a"),  # wrong element in tuple[int, ...] and tuple[int, float]
        (
            1,
            2.5,
            3.0,
        ),  # wrong length for tuple[int, float] and float in tuple[int, ...] and wrong 3rd type for tuple[int, float, str]
        [["a"], [1]],  # wrong inner element type in list[list[str]]
        ["a", "b"],  # 1D list instead of 2D list[list[str]]
        {1, 2, 3},  # set instead of list/tuple
    ],
    "unparameterized_containers": [{1, 2}, "abc", np.array([1, 2])],
    "callables": [None, "not_callable", 42],
}


def _flatten_cases(grouped_cases: dict[str, list]) -> list[Any]:
    """Flatten grouped dictionary into `pytest.param` items with deterministic test IDs."""
    params = []
    for param, values in grouped_cases.items():
        for val in values:
            val_id = (
                getattr(val, "__qualname__", repr(val)) if callable(val) else repr(val)
            )
            params.append(pytest.param(param, val, id=f"{param}={val_id}"))
    return params


# ================================================================
# TEST @_fit_context
# ================================================================


@pytest.mark.parametrize("param_name, valid_value", _flatten_cases(VALID_CASES))
def test_fit_context_valid_params(param_name, valid_value):
    est = MockEstimator(**{param_name: valid_value})
    est.fit()


@pytest.mark.parametrize("param_name, invalid_value", _flatten_cases(INVALID_CASES))
def test_fit_context_invalid_params(param_name, invalid_value):
    est = MockEstimator(**{param_name: invalid_value})
    with pytest.raises(ValueError, match=param_name):
        est.fit()


def test_fit_context_missing_attribute():
    class BrokenEstimator(BaseEstimator):
        _parameter_constraints = {"missing_param": (int,)}

        @_fit_context
        def fit(self): ...

    with pytest.raises(AttributeError, match="missing_param"):
        BrokenEstimator().fit()


def test_fit_context_no_constraints():
    class UnconstrainedEstimator(BaseEstimator):
        @_fit_context
        def fit(self):
            return "fitted"

    UnconstrainedEstimator().fit()


def test_error_message_formatting():
    est = MockEstimator(type_aliases="not_an_alias")
    expected = (
        "The 'type_aliases' parameter of 'MockEstimator' must be one of "
        "{Float2D, Int1D, 'manhattan', 'euclidean', 'minkowski', 'precomputed', Callable, int, Generator, None}. "
        "Got 'not_an_alias' instead"
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        est.fit()


# ================================================================
# TEST @validate_params
# ================================================================


@validate_params(MockEstimator._parameter_constraints)
def _mock_func(
    concrete_types=1.0,
    interval_val=0,
    type_aliases=42,
    concrete_values="auto",
    containers=(),
    unparameterized_containers=(),
    callables=len,
): ...


@pytest.mark.parametrize("param_name, valid_value", _flatten_cases(VALID_CASES))
def test_validate_params_func_valid(param_name, valid_value):
    _mock_func(**{param_name: valid_value})


@pytest.mark.parametrize("param_name, invalid_value", _flatten_cases(INVALID_CASES))
def test_validate_params_func_invalid(param_name, invalid_value):
    with pytest.raises(
        ValueError, match=rf"'{param_name}' parameter of '.*_mock_func'"
    ):
        _mock_func(**{param_name: invalid_value})


def test_validate_params_positional_and_defaults():
    @validate_params({"a": (int,), "b": (str,)})
    def func(a, b="default", unconstrained=object()):
        return a, b

    assert func(1)
    assert func(2, "custom", unconstrained=None)

    with pytest.raises(ValueError, match="'b' parameter of '.*func'"):
        func(2, 999)


def test_validate_params_invalid_default():
    @validate_params({"a": (int,)})
    def func(a="bad_default"):
        return a

    with pytest.raises(ValueError, match="'a' parameter"):
        func()


def test_validate_params_bound_method():
    class DummyPredictor:
        @validate_params({"threshold": (Interval(float, 0.0, 1.0, "both"),)})
        def predict(self, threshold=0.5): ...

    pred = DummyPredictor()
    pred.predict(0.8)

    with pytest.raises(
        ValueError, match=r"'threshold' parameter of '.*DummyPredictor\.predict'"
    ):
        pred.predict(threshold=1.5)


def test_validate_params_ignores_missing_constraint_key():
    @validate_params({"nonexistent_param": (int,)})
    def func(x):
        return x

    assert func("anything")
