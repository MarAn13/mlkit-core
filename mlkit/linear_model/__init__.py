"""Linear models.

Supervised regression and classification algorithms that model the relationship between input features and target variables using linear functions.
"""

from ._linear_regression import LinearRegression
from ._logistic_regression import LogisticRegression
from ._lwlr import LWLR

__all__ = ["LWLR", "LinearRegression", "LogisticRegression"]
