import copy
import logging
from typing import Any, ClassVar

import numpy as np
from tqdm.auto import tqdm

from mlkit.base import (
    BaseClassifier,
    ProbabilityMixin,
    _RandomStateMixin,
    _VerboseMixin,
)
from mlkit.tree import DecisionTreeClassifier
from mlkit.utils._logging import log_estimator_scope
from mlkit.utils._ops import NumericalConstants
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)

from ._base import BaseAdaBoost

logger = logging.getLogger(__name__)


class AdaBoostClassifier(
    BaseClassifier, ProbabilityMixin, BaseAdaBoost, _RandomStateMixin, _VerboseMixin
):
    """Adaptive Boosting (AdaBoost) classifier implementation.

    An ensemble technique that fits a sequence of weak learners (e.g. decision trees) on iteratively modified versions of the data.
    In each iteration, sample weights are adjusted based on classification errors, forcing subsequent models to focus on misclassified samples.

    Args:
        estimator: The base estimator from which the boosted ensemble is built. Support for sample weighting is required, as well as proper `classes_` and `n_classes_` attributes. If `None`, then the base estimator is `DecisionTreeClassifier` initialized with `max_depth=1`.
        n_estimators: The maximum number of estimators at which boosting is terminated. In case of perfect fit, the learning procedure is stopped early.
        learning_rate: Weight applied to each classifier at each boosting iteration. A higher learning rate increases the contribution of each classifier. There is a trade-off between the `learning_rate` and `n_estimators` parameters.
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.

    Attributes:
        n_estimators_: Effective number of fitted estimators.
        estimator_: The base estimator from which the ensemble is grown.
        estimators_: The collection of fitted sub-estimators. List of length `n_estimators_`.
        estimator_weights_: Weights for each estimator in the boosted ensemble of shape `(n_estimators_,)`.
        estimator_errors_: Regression error for each estimator in the boosted ensemble of shape `(n_estimators_,)`.

    References:
        - Hastie, T., Rosset, S., & Zou, H. (2006). Multi-class AdaBoost. Statistics and Its Interface, 2, 349-360.
          [DOI](https://doi.org/10.4310/SII.2009.v2.n3.a8)
    """

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        **BaseAdaBoost._parameter_constraints,
        "estimator": [BaseClassifier, None],
    }

    estimator_: BaseClassifier
    estimators_: list[BaseClassifier]

    def __init__(
        self,
        estimator: BaseClassifier | None = None,
        n_estimators: int = 50,
        learning_rate: float = 1.0,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        BaseClassifier.__init__(self)
        BaseAdaBoost.__init__(
            self,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            random_state=random_state,
            verbose=verbose,
        )

        self.estimator = estimator

    @log_estimator_scope
    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None:
        if self.estimator is None:
            self.estimator_ = DecisionTreeClassifier(
                max_depth=1, random_state=self._rng, verbose=self._verbose
            )
        else:
            self.estimator_ = self.estimator

        self.estimators_ = []
        self.estimator_weights_ = np.empty(self.n_estimators, dtype=np.float64)
        self.estimator_errors_ = np.empty(self.n_estimators, dtype=np.float64)

        sample_weight = sample_weight.copy()

        pbar = tqdm(
            desc="Training weak classifiers...",
            total=self.n_estimators,
            mininterval=0.5,
            disable=self._verbose == VerboseLevel.SILENT,
        )

        self.n_estimators_ = 0
        converged = False

        for i in range(self.n_estimators):
            weak_est = copy.deepcopy(self.estimator_)
            sample_weight /= sample_weight.sum()
            # use built-in sample_weight instead of sampling indices
            weak_est.fit(x, y, sample_weight)
            preds = weak_est.predict(x)

            error = (sample_weight * (y != preds)).sum() / sample_weight.sum()
            error = np.clip(
                error, NumericalConstants.EPS_64, 1.0 - NumericalConstants.EPS_64
            )

            alphas = self.learning_rate * (
                np.log((1.0 - error) / error) + np.log(self.n_classes_ - 1.0)
            )
            sample_weight *= np.exp(alphas * (y != preds))

            self.estimators_.append(weak_est)
            self.estimator_errors_[i] = error
            self.estimator_weights_[i] = alphas
            self.n_estimators_ += 1

            pbar.update(1)

            # stopping criterion
            if np.isclose(error, 0.0):
                converged = True
                break

        pbar.close()

        if converged:
            self.estimator_weights_ = self.estimator_weights_[: self.n_estimators_]
            self.estimator_errors_ = self.estimator_errors_[: self.n_estimators_]
            logger.info("Boosting successfully converged")

        if not converged:
            logger.warning(
                "Boosting did not converge successfully, stopping criterion reached. Consider increasing n_estimators and/or modifying learning_rate"
            )

    def _predict(self, x: Float2D) -> Int1D:
        proba = self._predict_proba(x)
        return proba.argmax(axis=1)

    def _predict_proba(self, x: Float2D) -> Float2D:
        n_samples = x.shape[0]
        votes = np.zeros((n_samples, self.n_classes_), dtype=np.float64)

        for alpha, weak_est in zip(self.estimator_weights_, self.estimators_):
            preds = weak_est.predict(x)

            for k in range(self.n_classes_):
                votes[:, k] += alpha * (preds == k)

        # normalize
        proba = votes / votes.sum(axis=1, keepdims=True)
        return proba

    def _predict_log_proba(self, x: Float2D) -> Float2D:
        proba = self._predict_proba(x)
        proba = np.clip(proba, NumericalConstants.EPS_64, None)
        log_proba = np.log(proba)
        return log_proba
