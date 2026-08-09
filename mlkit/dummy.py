from typing import Literal, Self

import numpy as np

from .base import BaseClassifier, BaseRegressor
from .utils._logging import scope_logger_level
from .utils._ops import weighted_median
from .utils._typing import (
    Features,
    NonNegativeFloat,
    Probs2D,
    RandomStateType,
    Samples1D,
    TargetLabels,
    TargetValues,
    VerboseLevel,
    VerboseType,
)
from .utils._validation import Interval, _validate_params


class DummyRegressor(BaseRegressor):
    """
    Dummy Regressor for baseline modeling.

    Args:
        strategy: Strategy to use to generate predictions
            'mean': always predicts the mean of the training set
            'median': always predicts the median of the training set
            'quantile': always predicts a specified quantile of the training set, provided with the quantile parameter
            'constant': always predicts a constant value that is provided by the user
        constant: The explicit constant as predicted by the 'constant' strategy. This parameter is useful only for the 'constant' strategy.
        quantile: The quantile to predict using the 'quantile' strategy. A quantile of 0.5 corresponds to the median, while 0.0 to the minimum and 1.0 to the maximum.
        verbose: Verbosity level
    """

    _parameter_constraints = {
        "strategy": ["mean", "median", "quantile", "constant"],
        "constant": [int, float, None],
        "quantile": [Interval(float, 0.0, 1.0, "both"), None],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        strategy: Literal["mean", "median", "quantile", "constant"] = "mean",
        constant: int | float | None = None,
        quantile: NonNegativeFloat | None = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ) -> None:
        super().__init__(verbose)
        # internally created
        self.constant_ = None
        self.n_features_in_ = None
        # ui
        self.strategy = strategy
        self.constant = constant
        self.quantile = quantile

    def _predict(self, x: Features) -> TargetValues:
        n_samples = x.shape[0]
        return np.full(n_samples, fill_value=self.constant_)

    @_validate_params
    def fit(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            n_samples = len(y)
            if sample_weight is None:
                sample_weight = np.ones(n_samples)

            self._fit(x, y, sample_weight)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(self, x: Features, y: TargetValues, sample_weight: Samples1D) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_features = x.shape[1]

            match self.strategy:
                case "mean":
                    self.constant_ = np.average(y, weights=sample_weight)
                case "median":
                    self.constant_ = weighted_median(y, sample_weight)
                case "quantile":
                    if self.quantile is None:
                        msg = "Strategy 'quantile' was specified but the quantile was not provided."
                        scope_logger.critical(msg)
                        raise ValueError(msg)

                    self.constant_ = np.quantile(
                        y, q=self.quantile, weights=sample_weight
                    )
                case "constant":
                    if self.constant is None:
                        msg = "Strategy 'constant' was specified but the constant was not provided."
                        scope_logger.critical(msg)
                        raise ValueError(msg)

                    self.constant_ = self.constant

            self.n_features_in_ = n_features


class DummyClassifier(BaseClassifier):
    """
    Dummy Classifier for baseline modeling.

    Args:
        strategy: Strategy to use to generate predictions
            'most_frequent': the predict method always returns the most frequent class label in the observed y argument passed to fit. The predict_proba method returns the matching one-hot encoded vector.
            'prior': the predict method always returns the most frequent class label in the observed y argument passed to fit (like 'most_frequent'). predict_proba always returns the empirical class distribution of y also known as the empirical class prior distribution.
            'stratified': the predict_proba method randomly samples one-hot vectors from a multinomial distribution parametrized by the empirical class prior probabilities. The predict method returns the class label which got probability one in the one-hot vector of predict_proba. Each sampled row of both methods is therefore independent and identically distributed.
            'uniform': generates predictions uniformly at random from the list of unique classes observed in y, i.e. each class has equal probability.
            'constant': always predicts a constant label that is provided by the user. This is useful for metrics that evaluate a non-majority class.
        random_state: Controls the randomness to generate the predictions when strategy='stratified' or strategy='uniform'.
        constant: The explicit constant as predicted by the 'constant' strategy. This parameter is useful only for the 'constant' strategy.
    """

    _parameter_constraints = {
        "strategy": ["most_frequent", "prior", "stratified", "uniform", "constant"],
        "constant": [int, float, None],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        strategy: Literal[
            "most_frequent", "prior", "stratified", "uniform", "constant"
        ] = "prior",
        constant: int | float | None = None,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ) -> None:
        super().__init__(verbose, random_state)
        # internally created
        self.classes_ = None
        self.n_classes_ = None
        self.class_prior_ = None
        self.n_features_in_ = None
        # ui
        self.strategy = strategy
        self.constant = constant

    def _predict(self, x: Features) -> TargetValues:
        proba = self._predict_proba(x)
        preds = np.argmax(proba, axis=1)
        return self.classes_[preds]

    def _predict_proba(self, x: Features) -> Probs2D:
        """
        Returns probabilities of shape (n_samples, n_classes)
        """
        n_samples = x.shape[0]
        match self.strategy:
            case "most_frequent":
                cls_idx = np.argmax(self.class_prior_)
                proba = np.zeros((n_samples, self.n_classes_))
                proba[:, cls_idx] = 1.0
            case "prior":
                proba = self.class_prior_ / self.class_prior_.sum()
                proba = np.tile(proba, (n_samples, 1))
            case "stratified":
                p = self.class_prior_ / self.class_prior_.sum()
                proba = self._rng.multinomial(1, p, size=n_samples).astype(np.float64)
            case "uniform":
                cls_indices = self._rng.integers(0, self.n_classes_, size=n_samples)
                proba = np.zeros((n_samples, self.n_classes_))
                proba[np.arange(n_samples), cls_indices] = 1.0
            case "constant":
                proba = self.classes_ == self.constant
                proba = np.tile(proba, (n_samples, 1)).astype(np.float64)

        return proba

    def _predict_log_proba(self, x: Features) -> Probs2D:
        """
        Returns probabilities of shape (n_samples, n_classes)
        """
        proba = self.predict_proba(x)
        proba_clip = np.clip(proba, 1e-15, 1.0 - 1e-15)
        log_proba = np.log(proba_clip)
        return log_proba

    @_validate_params
    def fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            n_samples = len(y)
            if sample_weight is None:
                sample_weight = np.ones(n_samples)

            self._fit(x, y, sample_weight)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(self, x: Features, y: TargetValues, sample_weight: Samples1D) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_features = x.shape[1]
            classes = np.unique(y)
            cls_counts = np.zeros(len(classes))
            for cls_idx, cls_name in enumerate(classes):
                mask = y == cls_name
                cls_counts[cls_idx] = sample_weight[mask].sum()

            if self.strategy == "constant":
                if self.constant is None:
                    msg = "Strategy 'constant' was specified but the constant was not provided."
                    scope_logger.critical(msg)
                    raise ValueError(msg)
                if self.constant not in classes:
                    msg = "Strategy 'constant' was specified but the provided constant does not appear in class labels."
                    scope_logger.critical(msg)
                    raise ValueError(msg)

            self.classes_ = classes
            self.n_classes_ = len(classes)
            self.class_prior_ = cls_counts
            self.n_features_in_ = n_features
