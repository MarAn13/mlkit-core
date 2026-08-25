import copy
from typing import Literal, Self

import numpy as np
from tqdm.auto import tqdm

from mlkit.base import BaseClassifier, BaseRegressor
from mlkit.metrics import accuracy, coefficient_of_determination
from mlkit.tree import DecisionTreeClassifier, DecisionTreeRegressor
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._typing import (
    Features,
    NonNegativeInt,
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


class BaggingRegressor(BaseRegressor):
    """
    Bagging wrapper around regressors.

    Args:
        estimator: base estimator to fit on random subsets of the data
        n_estimators: the number of base estimators in the ensemble
        max_samples: the number of samples to draw from x to train each base estimator
        max_features: the number of features to draw from x to train each base estimator
        bootstrap: whether to use bootstrap on samples or not
        bootstrap_features: whether to use bootstrap on features or not
        oob_score: whether to use OOB samples to estimate generalization error or not
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    _parameter_constraints = {
        "estimator": [BaseRegressor, None],
        "n_estimators": [Interval(int, 1, None, "left")],
        "max_samples": [
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
            None,
        ],
        "max_features": [
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ],
        "bootstrap": [bool],
        "bootstrap_features": [bool],
        "oob_score": [bool],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        estimator: BaseRegressor | None = None,
        n_estimators: PositiveInt = 10,
        max_samples: PositiveInt | PositiveFloat | None = None,
        max_features: PositiveInt | PositiveFloat = 1.0,
        bootstrap: bool = True,
        bootstrap_features: bool = False,
        oob_score: bool = False,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose, random_state)
        # internally created
        self.estimator_ = None
        self.estimators_ = None
        self.estimators_samples_ = None
        self.estimators_features_ = None
        self.oob_score_ = None
        # ui
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.bootstrap_features = bootstrap_features
        self.oob_score = oob_score

    def _predict(self, x: Features) -> TargetLabels:
        preds = self._estimator_predict(x)
        preds = preds.T
        preds = preds.mean(axis=1)
        return preds

    def _estimator_predict(
        self, x: Features, estimator_indices: list[NonNegativeInt] | None = None
    ) -> np.ndarray:
        """
        Wrapper method for general estimator prediction.
        Applicable for both oob_score and typical estimation.
        """
        n_samples = x.shape[0]
        if estimator_indices is None:
            estimator_indices = np.arange(len(self.estimators_))
        estimators = [self.estimators_[index] for index in estimator_indices]
        features = [self.estimators_features_[index] for index in estimator_indices]

        n_estimators = len(estimators)
        result = np.zeros((n_estimators, n_samples))
        for i, [estimator, feature_indices] in enumerate(zip(estimators, features)):
            result[i] = estimator.predict(x[:, feature_indices])
        return result

    @_validate_params
    def fit(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            if self.estimator is None:
                self.estimator_ = DecisionTreeRegressor(verbose=self.verbose)
            else:
                self.estimator_ = self.estimator

            self._fit(x, y, sample_weight)
            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")
        return self

    def _fit(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None
    ) -> None:
        n_samples, n_features = x.shape

        match self.max_samples:
            case None:
                max_samples = n_samples
            case int():
                max_samples = self.max_samples
            case float():
                max_samples = max(1, int(n_samples * self.max_samples))

        match self.max_features:
            case int():
                max_features = self.max_features
            case float():
                max_features = max(1, int(n_features * self.max_features))

        self.estimators_ = []
        self.estimators_samples_, self.estimators_features_ = [], []
        samples_indices = np.arange(n_samples)
        feature_indices = np.arange(n_features)
        pbar = tqdm(
            desc="Training regressors...",
            total=self.n_estimators,
            disable=self.verbose == VerboseLevel.SILENT,
        )
        for _ in range(self.n_estimators):
            estimator = copy.deepcopy(self.estimator_)
            _samples_indices = self._rng.choice(
                samples_indices, replace=self.bootstrap, size=max_samples
            )
            _feature_indices = self._rng.choice(
                feature_indices, replace=self.bootstrap_features, size=max_features
            )
            _x = x[_samples_indices][:, _feature_indices]
            _y = y[_samples_indices]
            _weights = None
            if sample_weight is not None:
                _weights = sample_weight[_samples_indices]
            estimator.fit(_x, _y, _weights)
            self.estimators_.append(estimator)
            self.estimators_samples_.append(_samples_indices)
            self.estimators_features_.append(_feature_indices)
            pbar.update(1)
        pbar.close()

        if self.oob_score:
            self.oob_score_ = self._get_oob_score(x, y)

    def _get_oob_score(self, x: Features, y: TargetValues) -> float:
        common_indices = set(self.estimators_samples_[0])
        for indices in self.estimators_samples_[1:]:
            common_indices.intersection_update(indices)
            if not common_indices:
                return np.nan
        common_indices = np.sort(list(common_indices))

        n_samples = x.shape[0]
        indices_oob = np.arange(n_samples)
        indices_oob = indices_oob[~np.isin(indices_oob, common_indices)]
        preds = [[] for _ in range(n_samples)]
        for i, samples in enumerate(self.estimators_samples_):
            mask_oob = ~np.isin(indices_oob, samples)
            if mask_oob.any():
                indices = indices_oob[mask_oob]
                _preds = self._estimator_predict(x[indices], [i])
                _preds = _preds.squeeze()
                for j in range(indices.size):
                    index = indices[j]
                    preds[index].append(_preds[j])

        preds_oob = np.zeros((indices_oob.size), dtype=int)
        index = 0
        for pred in preds:
            if len(pred) != 0:
                preds_oob[index] = np.mean(pred)
                index += 1

        oob_score = coefficient_of_determination(y[indices_oob], preds_oob)
        return oob_score


class BaggingClassifier(BaseClassifier):
    """
    Bagging wrapper around classifiers.

    Args:
        estimator: base estimator to fit on random subsets of the data
        n_estimators: the number of base estimators in the ensemble
        max_samples: the number of samples to draw from x to train each base estimator
        max_features: the number of features to draw from x to train each base estimator
        bootstrap: whether to use bootstrap on samples or not
        bootstrap_features: whether to use bootstrap on features or not
        oob_score: whether to use OOB samples to estimate generalization error or not
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    _parameter_constraints = {
        "estimator": [BaseClassifier, None],
        "n_estimators": [Interval(int, 1, None, "left")],
        "max_samples": [
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
            None,
        ],
        "max_features": [
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ],
        "bootstrap": [bool],
        "bootstrap_features": [bool],
        "oob_score": [bool],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        estimator: BaseClassifier | None = None,
        n_estimators: PositiveInt = 10,
        max_samples: PositiveInt | PositiveFloat | None = None,
        max_features: PositiveInt | PositiveFloat = 1.0,
        bootstrap: bool = True,
        bootstrap_features: bool = False,
        oob_score: bool = False,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose, random_state)
        # internally created
        self.classes_ = None
        self.n_classes_ = None
        self.estimator_ = None
        self.estimators_ = None
        self.estimators_samples_ = None
        self.estimators_features_ = None
        self.oob_score_ = None
        # ui
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.bootstrap_features = bootstrap_features
        self.oob_score = oob_score

    def _predict(self, x: Features) -> TargetLabels:
        preds = None
        if callable(getattr(self.estimator_, "predict_proba", None)):
            probs = self._predict_proba(x)
            preds = probs.argmax(axis=1)
        else:
            votes = self._get_votes(x)
            preds = votes.argmax(axis=1)
        return preds

    def _predict_proba(self, x: Features) -> Probs2D:
        """
        Returns probabilities of shape (n_samples, n_classes)
        """
        probs = None
        if callable(getattr(self.estimator_, "predict_proba", None)):
            probs = self._estimator_predict(x, "predict_proba")
            probs = probs.mean(axis=0)
        else:
            votes = self._get_votes(x)
            probs = votes / self.n_estimators
        return probs

    def _predict_log_proba(self, x: Features) -> Probs2D:
        """
        Returns probabilities of shape (n_samples, n_classes)
        """
        probs = self._predict_proba(x)
        log_probs = np.log(probs)
        return log_probs

    def _get_votes(self, x: Features) -> np.ndarray:
        preds = self._estimator_predict(x, "predict")
        # aggregate preds by sample
        preds = preds.T
        n_samples = x.shape[0]
        votes = np.zeros((n_samples, self.n_classes_), dtype=np.int64)
        for i, pred in enumerate(preds):
            _classes, _counts = np.unique(pred, return_counts=True)
            votes[i, _classes] = _counts
        return votes

    def _estimator_predict(
        self,
        x: Features,
        method: Literal["predict", "predict_proba"],
        estimator_indices: list[NonNegativeInt] | None = None,
    ) -> np.ndarray:
        """
        Wrapper method for general estimator prediction.
        Applicable for both oob_score and typical estimation.
        """
        n_samples = x.shape[0]
        if estimator_indices is None:
            estimator_indices = np.arange(len(self.estimators_))
        estimators = [self.estimators_[index] for index in estimator_indices]
        features = [self.estimators_features_[index] for index in estimator_indices]

        n_estimators = len(estimators)
        result = None
        match method:
            case "predict_proba":
                result = np.zeros((n_estimators, n_samples, self.n_classes_))
                for i, [estimator, feature_indices] in enumerate(
                    zip(estimators, features)
                ):
                    result[i] = estimator.predict_proba(x[:, feature_indices])
            case "predict":
                result = np.zeros((n_estimators, n_samples))
                for i, [estimator, feature_indices] in enumerate(
                    zip(estimators, features)
                ):
                    result[i] = estimator.predict(x[:, feature_indices])
        return result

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
                self.estimator_ = DecisionTreeClassifier(verbose=self.verbose)
            else:
                self.estimator_ = self.estimator

            self._fit(x, y, sample_weight)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None
    ) -> None:
        n_samples, n_features = x.shape

        match self.max_samples:
            case None:
                max_samples = n_samples
            case int():
                max_samples = self.max_samples
            case float():
                max_samples = max(1, int(n_samples * self.max_samples))

        match self.max_features:
            case int():
                max_features = self.max_features
            case float():
                max_features = max(1, int(n_features * self.max_features))

        self.estimators_ = []
        self.estimators_samples_, self.estimators_features_ = [], []
        samples_indices = np.arange(n_samples)
        feature_indices = np.arange(n_features)
        pbar = tqdm(
            desc="Training classifiers...",
            total=self.n_estimators,
            disable=self.verbose == VerboseLevel.SILENT,
        )
        for _ in range(self.n_estimators):
            estimator = copy.deepcopy(self.estimator_)
            _samples_indices = self._rng.choice(
                samples_indices, replace=self.bootstrap, size=max_samples
            )
            _feature_indices = self._rng.choice(
                feature_indices, replace=self.bootstrap_features, size=max_features
            )
            _x = x[_samples_indices][:, _feature_indices]
            _y = y[_samples_indices]
            _weights = None
            if sample_weight is not None:
                _weights = sample_weight[_samples_indices]
            estimator.fit(_x, _y, _weights)
            self.estimators_.append(estimator)
            self.estimators_samples_.append(_samples_indices)
            self.estimators_features_.append(_feature_indices)
            pbar.update(1)
        pbar.close()

        if self.oob_score:
            self.oob_score_ = self._get_oob_score(x, y)

    def _get_oob_score(self, x: Features, y: TargetLabels) -> float:
        common_indices = set(self.estimators_samples_[0])
        for indices in self.estimators_samples_[1:]:
            common_indices.intersection_update(indices)
            if not common_indices:
                return np.nan
        common_indices = np.sort(list(common_indices))

        n_samples = x.shape[0]
        indices_oob = np.arange(n_samples)
        indices_oob = indices_oob[~np.isin(indices_oob, common_indices)]
        preds = [[] for _ in range(n_samples)]
        for i, samples in enumerate(self.estimators_samples_):
            mask_oob = ~np.isin(indices_oob, samples)
            if mask_oob.any():
                indices = indices_oob[mask_oob]
                _preds = self._estimator_predict(x[indices], "predict", [i])
                _preds = _preds.squeeze()
                for j in range(indices.size):
                    index = indices[j]
                    preds[index].append(_preds[j])

        preds_oob = np.zeros((indices_oob.size), dtype=np.int64)
        index = 0
        for pred in preds:
            if len(pred) != 0:
                _classes, _counts = np.unique(pred, return_counts=True)
                preds_oob[index] = _classes[_counts.argmax()]
                index += 1

        oob_score = accuracy(y[indices_oob], preds_oob)
        return oob_score
