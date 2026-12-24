"""Synthetic dataset generators.

Functions for generating controlled artificial datasets.
"""

from ._classification import make_classification
from ._clustering import make_blobs, make_circles, make_moons
from ._manifold import make_s_curve, make_spiral, make_swiss_roll
from ._regression import make_friedman1, make_friedman2, make_friedman3, make_regression

__all__ = [
    "make_classification",
    "make_blobs",
    "make_circles",
    "make_moons",
    "make_s_curve",
    "make_spiral",
    "make_swiss_roll",
    "make_regression",
    "make_friedman1",
    "make_friedman2",
    "make_friedman3",
]
