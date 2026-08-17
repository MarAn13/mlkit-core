import copy
from typing import Literal, Self

import numpy as np
from tqdm.auto import tqdm

from mlkit.base import BaseClassifier, BaseRegressor
from mlkit.tree import DecisionTreeClassifier, DecisionTreeRegressor
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._ops import weighted_median
from mlkit.utils._typing import (
    Features,
    PositiveFloat,
    PositiveInt,
    Probs2D,
    RandomStateType,
    Samples1D,
    TargetLabels,
    TargetValues,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval, _validate_params


class AdaBoostRegressor(BaseRegressor):
    """
    AdaBoost regressor implementation according to Drucker's paper
    https://www.researchgate.net/publication/2424244_Improving_Regressors_Using_Boosting_Techniques.
    Interface is similar to sklearn's AdaBoostRegressor implementation.

    Args:
        estimator: the base estimator from which the boosted ensemble is built. If None, then the base estimator is DecisionTreeRegressor initialized with max_depth=3
        n_estimators the maximum number of estimators at which boosting is terminated
        learning_rate: weight applied to each regressor at each boosting iteration
        loss: the loss function to use when updating the weights after each boosting iteration
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    _parameter_constraints = {
        "estimator": [BaseRegressor, None],
        "n_estimators": [Interval(int, 1, None, "left")],
        "learning_rate": [
            Interval(float, 0.0, None, "neither"),
        ],
        "loss": ["linear", "square", "exponential"],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        estimator: BaseRegressor | None = None,
        n_estimators: PositiveInt = 50,
        learning_rate: PositiveFloat = 1.0,
        loss: Literal["linear", "square", "exponential"] = "linear",
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose, random_state)
        # internally created
        self.estimator_ = None
        self.estimators_ = None
        self.n_estimators_ = None  # fitted n_estimators
        self.estimator_weights_ = None
        self.estimator_errors_ = None  # loss
        self._loss_fn = None
        # ui
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.loss = loss

    def _predict(self, x: Features) -> TargetValues:
        n_samples = x.shape[0]

        # get estimators predictions
        preds_est = np.zeros((n_samples, self.n_estimators_), dtype=np.float64)
        for i, estimator in enumerate(self.estimators_):
            preds_est[:, i] = estimator.predict(x)

        # get predictions based on "weighted median" rule
        preds = weighted_median(preds_est, self.estimator_weights_, axis=1)
        return preds

    def _loss_linear(self, y, y_pred):
        residual_abs = np.abs(y_pred - y)
        D = residual_abs.max()
        loss = np.abs(y_pred - y) / D
        return loss

    def _loss_square(self, y, y_pred):
        residual_abs = np.abs(y_pred - y)
        D = residual_abs.max()
        loss = np.abs(y_pred - y) ** 2 / D**2
        return loss

    def _loss_exp(self, y, y_pred):
        residual_abs = np.abs(y_pred - y)
        D = residual_abs.max()
        loss = 1 - np.exp(-np.abs(y_pred - y) / D)
        return loss

    @_validate_params
    def fit(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            if self.estimator is None:
                self.estimator_ = DecisionTreeRegressor(
                    max_depth=3, random_state=self._rng, verbose=self.verbose
                )
            else:
                self.estimator_ = self.estimator

            match self.loss:
                case "linear":
                    self._loss_fn = self._loss_linear
                case "square":
                    self._loss_fn = self._loss_square
                case "exponential":
                    self._loss_fn = self._loss_exp
                case _:
                    raise ValueError(
                        f"loss: Expected 'linear', 'square' or 'exponential', got {self.loss} instead."
                    )

            self._fit_r2(x, y, sample_weight)
            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")
        return self

    def _fit_r2(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None
    ) -> None:
        n_samples = x.shape[0]
        self.estimators_ = []
        self.estimator_weights_ = np.zeros((self.n_estimators))
        self.estimator_errors_ = np.ones((self.n_estimators))

        indices = np.arange(n_samples)

        if sample_weight is None:
            sample_weight = np.full((n_samples), 1.0 / n_samples)
        else:
            sample_weight /= sample_weight.sum()

        pbar = tqdm(
            desc="Training regressors...",
            total=self.n_estimators,
            disable=self.verbose == VerboseLevel.SILENT,
        )
        self.n_estimators_ = 0
        for i in range(self.n_estimators):
            # samples to train weak learner
            _indices = self._rng.choice(
                indices, replace=True, p=sample_weight, size=n_samples
            )
            _x, _y = x[_indices], y[_indices]
            _weights = sample_weight[_indices]
            estimator = copy.deepcopy(self.estimator_)
            estimator.fit(_x, _y, _weights)

            preds = estimator.predict(x)
            loss = self._loss_fn(y, preds)
            loss_mean = (loss * sample_weight).sum()
            loss_mean = np.clip(loss_mean, 1e-15, 1 - 1e-15)
            if loss_mean >= 0.5:
                self.estimator_weights_ = self.estimator_weights_[: self.n_estimators_]
                self.estimator_errors_ = self.estimator_errors_[: self.n_estimators_]
                with scope_logger_level(
                    self.__class__.__name__, self.verbose
                ) as scope_logger:
                    msg = f"Boosting is terminated... Weak learner is not better than random (loss): {loss_mean:.2f} >= 0.5"
                    scope_logger.warning(msg)
                break

            betas = loss_mean / (1 - loss_mean)
            weights = self.learning_rate * np.log(1 / betas)
            sample_weight *= betas ** (1 - loss)
            sample_weight /= sample_weight.sum()

            self.estimators_.append(estimator)
            self.estimator_errors_[i] = loss_mean
            self.estimator_weights_[i] = weights
            self.n_estimators_ += 1
            pbar.update(1)
        pbar.close()


class AdaBoostClassifier(BaseClassifier):
    """
    Multi-class AdaBoost classifier implementation according to Ji Zhu, Hui Zou, Saharon Rosset and Trevor Hastie paper
    https://link.intlpress.com/JDetail/1806634576447516674.
    Interface is similar to sklearn's AdaBoostClassifier implementation.

    Args:
        estimator: the base estimator from which the boosted ensemble is built. If None, then the base estimator is DecisionTreeClassifier initialized with max_depth=1
        n_estimators the maximum number of estimators at which boosting is terminated
        learning_rate: weight applied to each regressor at each boosting iteration
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    _parameter_constraints = {
        "estimator": [BaseClassifier, None],
        "n_estimators": [Interval(int, 1, None, "left")],
        "learning_rate": [
            Interval(float, 0.0, None, "neither"),
        ],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        estimator: BaseClassifier | None = None,
        n_estimators: PositiveInt = 50,
        learning_rate: PositiveFloat = 1.0,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose, random_state)
        # internally created
        self.classes_ = None
        self.n_classes_ = None
        self.estimator_ = None
        self.estimators_ = None
        self.estimator_weights_ = None
        self.estimator_errors_ = None
        # ui
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate

    def _predict(self, x: Features) -> TargetLabels:
        proba = self._predict_proba(x)
        preds = proba.argmax(axis=1)
        return preds

    def _predict_proba(self, x: Features) -> Probs2D:
        """
        Returns probabilities of shape (n_samples, n_classes)
        """
        n_samples = x.shape[0]
        votes = np.zeros((n_samples, self.n_classes_))
        for alpha, estimator in zip(self.estimator_weights_, self.estimators_):
            preds = estimator._predict(x)
            for k, cls in enumerate(self.classes_):
                votes[:, k] += alpha * (preds == cls)
        # normalize to get pseudo‐proba
        proba = votes / votes.sum(axis=1, keepdims=True)
        return proba

    def _predict_log_proba(self, x: Features) -> Probs2D:
        """
        Returns probabilities of shape (n_samples, n_classes)
        """
        proba = self._predict_proba(x)
        # to avoid log(0)
        proba = np.clip(proba, 1e-15, None)
        log_proba = np.log(proba)
        return log_proba

    @_validate_params
    def fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            self.classes_ = np.unique(y)
            self.n_classes_ = self.classes_.size

            if self.estimator is None:
                self.estimator_ = DecisionTreeClassifier(
                    max_depth=1, random_state=self._rng, verbose=self.verbose
                )
            else:
                self.estimator_ = self.estimator

            self._fit_samme(x, y, sample_weight)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit_samme(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None
    ) -> None:
        n_samples = x.shape[0]
        self.estimators_ = [None] * self.n_estimators
        self.estimator_weights_ = np.zeros((self.n_estimators))
        self.estimator_errors_ = np.ones((self.n_estimators))

        if sample_weight is None:
            sample_weight = np.full((n_samples), 1.0 / n_samples)
        else:
            sample_weight /= sample_weight.sum()

        pbar = tqdm(
            desc="Training classifiers...",
            total=self.n_estimators,
            disable=self.verbose == VerboseLevel.SILENT,
        )
        for i in range(self.n_estimators):
            estimator = copy.deepcopy(self.estimator_)
            estimator.fit(x, y, sample_weight)
            preds = estimator._predict(x)
            error = (sample_weight * (y != preds)).sum() / sample_weight.sum()
            error = np.clip(error, 1e-15, 1 - 1e-15)
            alphas = self.learning_rate * (
                np.log((1 - error) / error) + np.log(self.n_classes_ - 1)
            )
            sample_weight *= np.exp(alphas * (y != preds))
            # normalize weights
            sample_weight /= sample_weight.sum()

            self.estimators_[i] = estimator
            self.estimator_errors_[i] = error
            self.estimator_weights_[i] = alphas
            pbar.update(1)
        pbar.close()
