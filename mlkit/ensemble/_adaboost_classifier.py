import copy
from typing import ClassVar

import numpy as np
from tqdm.auto import tqdm

from mlkit.base import BaseClassifier, ProbabilityMixin
from mlkit.tree import DecisionTreeClassifier
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._ops import EPS
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval


class AdaBoostClassifier(BaseClassifier, ProbabilityMixin):
    """Adaptive Boosting (AdaBoost) classifier implementation.

    An ensemble technique that fits a sequence of weak learners (e.g. decision trees) on iteratively modified versions of the data.
    In each iteration, sample weights are adjusted based on classification errors, forcing subsequent models to focus on misclassified samples.

    Args:
        estimator: The base estimator from which the boosted ensemble is built. Support for sample weighting is required, as well as proper `classes_` and `n_classes_` attributes. If `None`, then the base estimator is `DecisionTreeClassifier` initialized with `max_depth=1`.
        n_estimators The maximum number of estimators at which boosting is terminated. In case of perfect fit, the learning procedure is stopped early.
        learning_rate: Weight applied to each classifier at each boosting iteration. A higher learning rate increases the contribution of each classifier. There is a trade-off between the `learning_rate` and `n_estimators` parameters.
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.

    Attributes:
        n_estimators_: Effective number of fitted estimators.
        estimator_: The base estimator from which the ensemble is grown.
        estimators_: The collection of fitted sub-estimators of shape `(n_estimators_,)`.
        estimator_weights_: Weights for each estimator in the boosted ensemble of shape `(n_estimators_,)`.
        estimator_errors_: Regression error for each estimator in the boosted ensemble of shape `(n_estimators_,)`.

    References:
        Hastie, T., Rosset, S., & Zou, H. (2006). Multi-class AdaBoost. Statistics and Its Interface, 2, 349-360.
            https://doi.org/10.4310/SII.2009.v2.n3.a8
    """

    _parameter_constraints: ClassVar[dict] = {
        "estimator": (BaseClassifier, None),
        "n_estimators": (Interval(int, 1, None, "left"),),
        "learning_rate": (Interval(float, 0.0, None, "neither"),),
        "random_state": (RandomStateType,),
        "verbose": (VerboseType,),
    }

    n_estimators_: int
    estimator_: BaseClassifier
    estimators_: list[BaseClassifier]
    estimator_weights_: Float1D
    estimator_errors_: Float1D

    def __init__(
        self,
        estimator: BaseClassifier | None = None,
        n_estimators: int = 50,
        learning_rate: float = 1.0,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        super().__init__(random_state=random_state, verbose=verbose)

        self.estimator = estimator
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.verbose = verbose
        self.random_state = random_state

    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None:
        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
            if self.estimator is None:
                self.estimator_ = DecisionTreeClassifier(
                    max_depth=1, random_state=self._rng, verbose=self._verbose
                )
            else:
                self.estimator_ = self.estimator

            self.estimators_ = []
            self.estimator_weights_ = np.empty(self.n_estimators, dtype=np.float64)
            self.estimator_errors_ = np.empty(self.n_estimators, dtype=np.float64)

            pbar = tqdm(
                desc="Training weak classifiers...",
                total=self.n_estimators,
                mininterval=0.5,
                disable=self._verbose == VerboseLevel.SILENT,
            )

            self.n_estimators_ = 0
            for i in range(self.n_estimators):
                weak_est = copy.deepcopy(self.estimator_)
                sample_weight /= sample_weight.sum()
                weak_est.fit(x, y, sample_weight)
                preds = weak_est.predict(x)

                error = (sample_weight * (y != preds)).sum() / sample_weight.sum()
                error = np.clip(error, EPS.SMOOTH, 1.0 - EPS.SMOOTH)

                alphas = self.learning_rate * (
                    np.log((1.0 - error) / error) + np.log(self.n_classes_ - 1.0)
                )
                sample_weight *= np.exp(alphas * (y != preds))

                self.estimators_[i] = weak_est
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
                scope_logger.info("Boosting successfully converged")

            if not converged:
                scope_logger.warning(
                    "Boosting did not converge successfully, stopping criterion reached. Consider increasing 'n_estimators' and/or modifying 'learning_rate'"
                )

    def _predict(self, x: Float2D) -> Int1D:
        proba = self._predict_proba(x)
        class_idx = proba.argmax(axis=1)
        return self.classes_[class_idx]

    def _predict_proba(self, x: Float2D) -> Float2D:
        n_samples = x.shape[0]
        votes = np.zeros((n_samples, self.n_classes_), dtype=np.int64)

        for alpha, weak_est in zip(self.estimator_weights_, self.estimators_):
            preds = weak_est.predict(x)

            for k in range(self.n_classes_):
                votes[:, k] += alpha * (preds == k)

        # normalize
        proba = votes / votes.sum(axis=1, keepdims=True)
        return proba

    def _predict_log_proba(self, x: Float2D) -> Float2D:
        proba = self._predict_proba(x)
        proba = np.clip(proba, EPS.SMOOTH, None)
        log_proba = np.log(proba)
        return log_proba
