from abc import ABC
from typing import Any, ClassVar

from mlkit.base import _EstimatorProtocol, _RandomStateMixin, _VerboseMixin
from mlkit.utils._typing import Float1D, RandomStateType, VerboseType
from mlkit.utils._validation import Interval


class BaseAdaBoost(ABC, _EstimatorProtocol, _RandomStateMixin, _VerboseMixin):
    """Abstract Adaptive Boosting (AdaBoost) implementation.

    An ensemble technique that fits a sequence of weak learners (e.g. decision trees) on iteratively modified versions of the data.

    Args:
        n_estimators The maximum number of estimators at which boosting is terminated. In case of perfect fit, the learning procedure is stopped early.
        learning_rate: Weight applied to each classifier at each boosting iteration. A higher learning rate increases the contribution of each classifier. There is a trade-off between the `learning_rate` and `n_estimators` parameters.
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.

    Attributes:
        n_estimators_: Effective number of fitted estimators.
        estimator_weights_: Weights for each estimator in the boosted ensemble of shape `(n_estimators_,)`.
        estimator_errors_: Regression error for each estimator in the boosted ensemble of shape `(n_estimators_,)`.
    """

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        "n_estimators": [Interval(int, 1, None, "left")],
        "learning_rate": [Interval(float, 0.0, None, "neither")],
        "random_state": [RandomStateType],
        "verbose": [VerboseType],
    }

    n_estimators_: int
    estimator_weights_: Float1D
    estimator_errors_: Float1D

    def __init__(
        self,
        n_estimators: int,
        learning_rate: float,
        random_state: RandomStateType,
        verbose: VerboseType,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.verbose = verbose
