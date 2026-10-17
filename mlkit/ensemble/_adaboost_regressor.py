import copy
from collections.abc import Callable
from typing import ClassVar, Literal

import numpy as np
from tqdm.auto import tqdm

from mlkit.base import BaseRegressor
from mlkit.tree import DecisionTreeRegressor
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._ops import EPS, safe_divide, weighted_median
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval


class AdaBoostRegressor(BaseRegressor):
    """Adaptive Boosting (AdaBoost) regressor implementation.

    An ensemble technique that fits a sequence of weak learners (e.g. decision trees) on iteratively modified versions of the data.
    In each iteration, sample weights are updated based on prediction errors, forcing subsequent models to focus on harder-to-predict samples.

    Args:
        estimator: The base estimator from which the boosted ensemble is built. If `None`, then the base estimator is `DecisionTreeRegressor` initialized with `max_depth=3`.
        n_estimators The maximum number of estimators at which boosting is terminated. In case of perfect fit, the learning procedure is stopped early.
        learning_rate: Weight applied to each regressor at each boosting iteration. A higher learning rate increases the contribution of each regressor. There is a trade-off between the `learning_rate` and `n_estimators` parameters.
        loss: The loss function to use when updating the weights after each boosting iteration.
            - `"linear"`: Compute the normalized absolute error for each sample
            - `"square"`: Compute the normalized squared error for each sample
            - `"exponential"`: Compute the normalized exponential regression error for each sample
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.

    Attributes:
        n_estimators_: Effective number of fitted estimators.
        estimator_: The base estimator from which the ensemble is grown.
        estimators_: The collection of fitted sub-estimators of shape `(n_estimators_,)`.
        estimator_weights_: Weights for each estimator in the boosted ensemble of shape `(n_estimators_,)`.
        estimator_errors_: Regression error for each estimator in the boosted ensemble of shape `(n_estimators_,)`.
        loss_: Effective loss function.

    References:
        Drucker, H. (1997). Improving regressors using boosting techniques. Proceedings of the Fourteenth International Conference on Machine Learning, ICML '97, 107-115.
            https://www.researchgate.net/publication/2424244_Improving_Regressors_Using_Boosting_Techniques
    """

    _parameter_constraints: ClassVar[dict] = {
        "estimator": (BaseRegressor, None),
        "n_estimators": (Interval(int, 1, None, "left"),),
        "learning_rate": (Interval(float, 0.0, None, "neither"),),
        "loss": ("linear", "square", "exponential"),
        "random_state": (RandomStateType,),
        "verbose": (VerboseType,),
    }

    estimator_: BaseRegressor
    estimators_: list[BaseRegressor]
    n_estimators_: int
    estimator_weights_: Float1D
    estimator_errors_: Float1D
    loss_: Callable[[Float1D, Float1D], Float1D]

    def __init__(
        self,
        estimator: BaseRegressor | None = None,
        n_estimators: int = 50,
        learning_rate: float = 1.0,
        loss: Literal["linear", "square", "exponential"] = "linear",
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        super().__init__(random_state=random_state, verbose=verbose)

        self.estimator = estimator
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.loss = loss
        self.random_state = random_state
        self.verbose = verbose

    def _fit(self, x: Float2D, y: Float1D, sample_weight: Float1D) -> None:
        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
            if self.estimator is None:
                self.estimator_ = DecisionTreeRegressor(
                    max_depth=3, random_state=self._rng, verbose=VerboseLevel.SILENT
                )
            else:
                self.estimator_ = self.estimator

            match self.loss:
                case "linear":
                    self.loss_ = self._loss_linear
                case "square":
                    self.loss_ = self._loss_square
                case "exponential":
                    self.loss_ = self._loss_exp

            self.estimators_ = []
            self.estimator_weights_ = np.empty(self.n_estimators, dtype=np.float64)
            self.estimator_errors_ = np.empty(self.n_estimators, dtype=np.float64)

            pbar = tqdm(
                desc="Training weak regressors...",
                total=self.n_estimators,
                mininterval=0.5,
                disable=self._verbose == VerboseLevel.SILENT,
            )

            self.n_estimators_ = 0
            converged = False
            terminated = False

            for i in range(self.n_estimators):
                weak_est = copy.deepcopy(self.estimator_)
                sample_weight /= sample_weight.sum()
                # use built-in sample_weight instead of sampling indices
                weak_est.fit(x, y, sample_weight)

                preds = weak_est.predict(x)

                loss = self.loss_(y, preds)
                loss_mean = (loss * sample_weight).sum()
                loss_mean = np.clip(loss_mean, EPS.SMOOTH, 1.0 - EPS.SMOOTH)

                scope_logger.debug(f"Iteration: {i} | Loss: {loss_mean:.4f}")

                betas = safe_divide(loss_mean, 1.0 - loss_mean, fill_val=EPS.SMOOTH)
                weights = self.learning_rate * np.log(1.0 / betas)
                sample_weight *= betas ** (1.0 - loss)

                self.estimators_.append(weak_est)
                self.estimator_errors_[i] = loss_mean
                self.estimator_weights_[i] = weights
                self.n_estimators_ += 1

                pbar.update(1)

                # stopping criteria
                if loss_mean >= 0.5:
                    terminated = True
                    break
                elif np.isclose(loss_mean, 0.0):
                    converged = True
                    break

            pbar.close()

            if converged or terminated:
                self.estimator_weights_ = self.estimator_weights_[: self.n_estimators_]
                self.estimator_errors_ = self.estimator_errors_[: self.n_estimators_]

                if terminated:
                    scope_logger.warning(
                        "Weak learner is not better than random (loss >= 0.5). Terminating boosting..."
                    )
                elif converged:
                    scope_logger.info("Boosting successfully converged")

            if not converged and not terminated:
                scope_logger.warning(
                    "Boosting did not converge successfully, stopping criterion reached. Consider increasing 'n_estimators' and/or modifying 'learning_rate'"
                )

    def _loss_linear(self, y: Float1D, y_pred: Float1D) -> Float1D:
        residual_abs = np.abs(y_pred - y)
        D = residual_abs.max()
        loss = safe_divide(np.abs(y_pred - y), D, fill_val=0.0)
        return loss

    def _loss_square(self, y: Float1D, y_pred: Float1D) -> Float1D:
        residual_abs = np.abs(y_pred - y)
        D = residual_abs.max()
        loss = safe_divide(np.abs(y_pred - y) ** 2, D**2, fill_val=0.0)
        return loss

    def _loss_exp(self, y: Float1D, y_pred: Float1D) -> Float1D:
        residual_abs = np.abs(y_pred - y)
        D = residual_abs.max()
        loss = 1.0 - np.exp(safe_divide(-np.abs(y_pred - y), D))
        return loss

    def _predict(self, x: Float2D) -> Float1D:
        n_samples = x.shape[0]

        # weak learner predictions
        preds_est = np.empty((n_samples, self.n_estimators_), dtype=np.float64)
        for i, weak_est in enumerate(self.estimators_):
            preds_est[:, i] = weak_est.predict(x)

        # voted predictions
        preds = np.empty(n_samples, dtype=np.float64)
        for i in range(n_samples):
            preds[i] = weighted_median(preds_est[i], self.estimator_weights_)

        return preds
