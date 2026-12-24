"""Decision tree models.

Non-parametric supervised learning algorithms for classification and regression that partition feature spaces through rule-based splits.
"""

from ._dtc import DecisionTreeClassifier
from ._dtr import DecisionTreeRegressor

__all__ = ["DecisionTreeClassifier", "DecisionTreeRegressor"]
