"""Discriminant analysis.

Supervised generative classifiers that find mathematical rules (discriminant functions) to separate known categories based on a set of predictor variables.
"""

from ._lda import LDA
from ._qda import QDA

__all__ = ["LDA", "QDA"]
