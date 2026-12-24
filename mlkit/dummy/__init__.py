"""Baseline estimators.

Simple classification and regression models that make predictions using basic rules, useful as sanity-check benchmarks against more complex algorithms.
"""

from ._dummy_classifier import DummyClassifier
from ._dummy_regressor import DummyRegressor

__all__ = ["DummyRegressor", "DummyClassifier"]
