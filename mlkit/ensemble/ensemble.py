import copy
import warnings
from collections.abc import Callable
from typing import Literal, Self

import numpy as np
from tqdm.auto import tqdm

from mlkit.base import BaseClassifier, BaseRegressor
from mlkit.dummy import DummyClassifier, DummyRegressor
from mlkit.metrics import accuracy, coefficient_of_determination
from mlkit.tree import DecisionTreeClassifier, DecisionTreeRegressor
from mlkit.tree._grower import HistTreeGrower
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._loss import _LOSSES
from mlkit.utils._ops import Binarizer, weighted_median
from mlkit.utils._typing import (
    Features,
    Float1D,
    Float2D,
    Gradient1D,
    Gradient2D,
    Int2D,
    NonNegativeFloat,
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

from ._base import BaseGradientBoosting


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


class GradientBoostingRegressor(BaseRegressor, BaseGradientBoosting):
    """
    Gradient Boosting Regressor implementation.

    UI is similar to sklern's. Doesn't support: max_leaf_nodes, ccp_alpha.

    Args:
        loss: Loss function to be optimized.
            'squared_error' refers to the squared error for regression.
            'absolute_error' refers to the absolute error of regression and is a robust loss function.
            'huber' is a combination of the two.
        learning_rate: Learning rate shrinks the contribution of each tree by learning_rate. There is a trade-off between learning_rate and n_estimators. Values must be in the range [0.0, inf).
        n_estimators: The number of boosting stages to perform. Gradient boosting is fairly robust to over-fitting so a large number usually results in better performance. Values must be in the range [1, inf).
        subsample: The fraction of samples to be used for fitting the individual base learners. If smaller than 1.0 this results in Stochastic Gradient Boosting. subsample interacts with the parameter n_estimators. Choosing subsample < 1.0 leads to a reduction of variance and an increase in bias. Values must be in the range (0.0, 1.0].
        min_samples_split: The minimum number of samples required to split an internal node.
        min_samples_leaf: The minimum number of samples required to be at a leaf node.
        min_weight_fraction_leaf: The minimum weighted fraction of the sum total of weights (of all the input samples) required to be at a leaf node. Samples have equal weight when sample_weight is not provided. Values must be in the range [0.0, 0.5].
        max_depth: Maximum depth of the individual regression estimators. The maximum depth limits the number of nodes in the tree. Tune this parameter for best performance; the best value depends on the interaction of the input variables. If None, then nodes are expanded until all leaves are pure or until all leaves contain less than min_samples_split samples.
        min_impurity_decrease: A node will be split if this split induces a decrease of the impurity greater than or equal to this value. Values must be in the range [0.0, inf).
        init: An estimator object that is used to compute the initial predictions. init has to provide fit and predict. If 'zero', the initial raw predictions are set to zero. By default a DummyRegressor is used, predicting either the average target value (for loss='squared_error'), or a quantile for the other losses.
        max_features: The number of features to consider when looking for the best split.
            If int, values must be in the range [1, inf).
            If float, values must be in the range (0.0, 1.0] and the features considered at each split will be max(1, int(max_features * n_features_in_)).
            If 'sqrt', then max_features=sqrt(n_features).
            If 'log2', then max_features=log2(n_features).
            If None, then max_features=n_features.
        alpha: The alpha-quantile of the huber loss function. Only if loss='huber'. Values must be in the range (0.0, 1.0).
        warm_start: When set to True, reuse the solution of the previous call to fit and add more estimators to the ensemble, otherwise, just erase the previous solution.
        validation_fraction: The proportion of training data to set aside as validation set for early stopping. Values must be in the range (0.0, 1.0). Only used if n_iter_no_change is set to an integer.
        n_iter_no_change: n_iter_no_change is used to decide if early stopping will be used to terminate training when validation score is not improving. By default it is set to None to disable early stopping. If set to a number, it will set aside validation_fraction size of the training data as validation and terminate training when validation score is not improving in all of the previous n_iter_no_change numbers of iterations. Values must be in the range [1, inf).
        tol: Tolerance for the early stopping. When the loss is not improving by at least tol for n_iter_no_change iterations (if set to a number), the training stops. Values must be in the range [0.0, inf).
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    _parameter_constraints = {
        **BaseGradientBoosting._parameter_constraints,
        "loss": ["squared_error", "absolute_error", "huber"],
        "init": [BaseRegressor, "zero", None],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        loss: Literal["squared_error", "absolute_error", "huber"] = "squared_error",
        learning_rate: PositiveFloat = 0.1,
        n_estimators: PositiveInt = 100,
        subsample: PositiveFloat = 1.0,
        min_samples_split: PositiveInt | PositiveFloat = 2,
        min_samples_leaf: PositiveInt | PositiveFloat = 1,
        min_weight_fraction_leaf: NonNegativeFloat = 0.0,
        max_depth: PositiveInt | None = 3,
        min_impurity_decrease: NonNegativeFloat = 0.0,
        init: BaseRegressor | Literal["zero"] | None = None,
        max_features: Literal["sqrt", "log2"]
        | PositiveInt
        | PositiveFloat
        | None = None,
        alpha: PositiveFloat = 0.9,
        warm_start: bool = False,
        validation_fraction: PositiveFloat = 0.1,
        n_iter_no_change: PositiveInt | None = None,
        tol: NonNegativeFloat = 1e-4,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        BaseRegressor.__init__(self, verbose, random_state)
        BaseGradientBoosting.__init__(
            self,
            loss=loss,
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            subsample=subsample,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            max_depth=max_depth,
            min_impurity_decrease=min_impurity_decrease,
            init=init,
            max_features=max_features,
            alpha=alpha,
            warm_start=warm_start,
            validation_fraction=validation_fraction,
            n_iter_no_change=n_iter_no_change,
            tol=tol,
        )

    def apply(self, x: Features) -> Int2D:
        """
        Return the index of the leaf that each sample is predicted as.
        Applies to the ensemble of trees.

        Returns:
            Node ids; shape (n_samples, n_estimators)
        """
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        n_samples = x.shape[0]
        x_node_ids = np.zeros((n_samples, self.n_estimators_), dtype=np.int64)
        for i in range(self.n_estimators_):
            x_node_id = self.estimators_[i].apply(x)
            x_node_ids[:, i] = x_node_id
        return x_node_ids

    def _predict(self, x: Features) -> TargetValues:
        preds = self.init_.predict(x)
        for i in range(self.n_estimators_):
            preds += self.learning_rate * self.estimators_[i].predict(x)
        return preds

    @_validate_params
    def fit(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            if sample_weight is None:
                sample_weight = np.ones(x.shape[0], dtype=np.float64)

            match self.loss:
                case "squared_error":
                    self.loss_fn_ = self._loss_squared_error
                    self.grad_fn_ = self._grad_squared_error
                    self.gamma_fn_ = self._gamma_squared_error
                case "absolute_error":
                    self.loss_fn_ = self._loss_absolute_error
                    self.grad_fn_ = self._grad_absolute_error
                    self.gamma_fn_ = self._gamma_absolute_error
                case "huber":
                    self.loss_fn_ = self._loss_huber
                    self.grad_fn_ = self._grad_huber
                    self.gamma_fn_ = self._gamma_huber

            match self.init:
                case None:
                    if self.loss == "squared_error":
                        strategy = "mean"
                    else:
                        strategy = "quantile"
                    self.init_ = DummyRegressor(
                        strategy, quantile=0.5, verbose=VerboseLevel.SILENT
                    )
                case "zero":
                    self.init_ = DummyRegressor(
                        strategy="constant", constant=0.0, verbose=VerboseLevel.SILENT
                    )
                case BaseRegressor():
                    self.init_ = self.init

            if self.warm_start:
                if self.n_estimators_ is None:
                    msg = "The number of currently fitted estimators is zero. Fit the ensemble before running with 'warm_start'."
                    scope_logger.critical(msg)
                    raise ValueError(msg)
                if self.n_estimators_ > self.n_estimators:
                    msg = "The number of currently fitted estimators exceeds the specified number of estimators."
                    scope_logger.critical(msg)
                    raise ValueError(msg)

            self._fit(x, y, sample_weight)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _loss_squared_error(self, y: TargetValues, y_pred: TargetValues) -> float:
        return ((y - y_pred) ** 2).mean()

    def _loss_absolute_error(self, y: TargetValues, y_pred: TargetValues) -> float:
        return np.abs(y - y_pred).mean()

    def _loss_huber(self, y: TargetValues, y_pred: TargetValues) -> float:
        a = y - y_pred
        mask = np.abs(a) <= self.alpha
        loss = np.full_like(y, fill_value=np.inf)
        loss[mask] = 0.5 * a[mask] ** 2
        loss[~mask] = self.alpha * (np.abs(a[~mask]) - 0.5 * self.alpha)
        return loss.mean()

    def _grad_squared_error(self, y: TargetValues, y_pred: TargetValues) -> Gradient1D:
        return y_pred - y

    def _grad_absolute_error(self, y: TargetValues, y_pred: TargetValues) -> Gradient1D:
        return np.sign(y_pred - y)

    def _grad_huber(self, y: TargetValues, y_pred: TargetValues) -> Gradient1D:
        a = y - y_pred
        mask = np.abs(a) <= self.alpha
        grad = np.full_like(y, fill_value=np.inf)
        grad[mask] = y_pred[mask] - y[mask]
        grad[~mask] = self.alpha * np.sign(y_pred[~mask] - y[~mask])
        return grad

    def _gamma_squared_error(
        self, y: TargetValues, y_pred: TargetValues, w: Samples1D
    ) -> float:
        return np.average(y - y_pred, weights=w)

    def _gamma_absolute_error(
        self, y: TargetValues, y_pred: TargetValues, w: Samples1D
    ) -> float:
        return weighted_median(y - y_pred, w)

    def _gamma_huber(
        self, y: TargetValues, y_pred: TargetValues, w: Samples1D
    ) -> float:
        delta = y - y_pred
        gamma = weighted_median(delta, w)
        diff = delta - gamma
        w_diff = w * np.clip(diff, -self.alpha, self.alpha)
        denominator = np.sum(w * (np.abs(diff) <= self.alpha))
        if denominator > 1e-10:
            gamma += np.sum(w_diff) / denominator
        return gamma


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


class GradientBoostingClassifier(BaseClassifier, BaseGradientBoosting):
    """
    Gradient Boosting Classifier implementation.

    UI is similar to sklern's. Doesn't support: max_leaf_nodes, ccp_alpha.

    Args:
        loss: The loss function to be optimized. 'log_loss' refers to binomial and multinomial deviance, the same as used in logistic regression. It is a good choice for classification with probabilistic outputs. For loss 'exponential', gradient boosting recovers the AdaBoost algorithm.
        learning_rate: Learning rate shrinks the contribution of each tree by learning_rate. There is a trade-off between learning_rate and n_estimators. Values must be in the range [0.0, inf).
        n_estimators: The number of boosting stages to perform. Gradient boosting is fairly robust to over-fitting so a large number usually results in better performance. Values must be in the range [1, inf).
        subsample: The fraction of samples to be used for fitting the individual base learners. If smaller than 1.0 this results in Stochastic Gradient Boosting. subsample interacts with the parameter n_estimators. Choosing subsample < 1.0 leads to a reduction of variance and an increase in bias. Values must be in the range (0.0, 1.0].
        min_samples_split: The minimum number of samples required to split an internal node.
        min_samples_leaf: The minimum number of samples required to be at a leaf node.
        min_weight_fraction_leaf: The minimum weighted fraction of the sum total of weights (of all the input samples) required to be at a leaf node. Samples have equal weight when sample_weight is not provided. Values must be in the range [0.0, 0.5].
        max_depth: Maximum depth of the individual regressors. The maximum depth limits the number of nodes in the tree. Tune this parameter for best performance; the best value depends on the interaction of the input variables. If None, then nodes are expanded until all leaves are pure or until all leaves contain less than min_samples_split samples.
        min_impurity_decrease: A node will be split if this split induces a decrease of the impurity greater than or equal to this value. Values must be in the range [0.0, inf).
        init: An estimator object that is used to compute the initial predictions. init has to provide fit and predict_proba. If 'zero', the initial raw predictions are set to zero. By default, a DummyClassifier predicting the classes priors is used.
        max_features: The number of features to consider when looking for the best split.
            If int, values must be in the range [1, inf).
            If float, values must be in the range (0.0, 1.0] and the features considered at each split will be max(1, int(max_features * n_features_in_)).
            If 'sqrt', then max_features=sqrt(n_features).
            If 'log2', then max_features=log2(n_features).
            If None, then max_features=n_features.
        alpha: The alpha-quantile of the huber loss function. Only if loss='huber'. Values must be in the range (0.0, 1.0).
        warm_start: When set to True, reuse the solution of the previous call to fit and add more estimators to the ensemble, otherwise, just erase the previous solution.
        validation_fraction: The proportion of training data to set aside as validation set for early stopping. Values must be in the range (0.0, 1.0). Only used if n_iter_no_change is set to an integer.
        n_iter_no_change: n_iter_no_change is used to decide if early stopping will be used to terminate training when validation score is not improving. By default it is set to None to disable early stopping. If set to a number, it will set aside validation_fraction size of the training data as validation and terminate training when validation score is not improving in all of the previous n_iter_no_change numbers of iterations. Values must be in the range [1, inf).
        tol: Tolerance for the early stopping. When the loss is not improving by at least tol for n_iter_no_change iterations (if set to a number), the training stops. Values must be in the range [0.0, inf).
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    class _ZeroLogProbaInit:
        """
        For init='zero' case.
        """

        def fit(
            self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
        ):
            self.classes_ = np.unique(y)
            self.n_classes_ = self.classes_.size
            return self

        def predict_log_proba(self, x: Features) -> Probs2D:
            return np.zeros((x.shape[0], self.n_classes_), dtype=np.float64)

        def predict_proba(self, x: Features) -> Probs2D:
            return np.full(
                (x.shape[0], self.n_classes_), 1.0 / self.n_classes_, dtype=np.float64
            )

    _parameter_constraints = {
        **BaseGradientBoosting._parameter_constraints,
        "loss": ["log_loss", "exponential"],
        "init": [BaseClassifier, "zero", None],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        loss: Literal["log_loss", "exponential"] = "log_loss",
        learning_rate: PositiveFloat = 0.1,
        n_estimators: PositiveInt = 100,
        subsample: PositiveFloat = 1.0,
        min_samples_split: PositiveInt | PositiveFloat = 2,
        min_samples_leaf: PositiveInt | PositiveFloat = 1,
        min_weight_fraction_leaf: NonNegativeFloat = 0.0,
        max_depth: PositiveInt | None = 3,
        min_impurity_decrease: NonNegativeFloat = 0.0,
        init: BaseClassifier | Literal["zero"] | None = None,
        max_features: Literal["sqrt", "log2"]
        | PositiveInt
        | PositiveFloat
        | None = None,
        alpha: PositiveFloat = 0.9,
        warm_start: bool = False,
        validation_fraction: PositiveFloat = 0.1,
        n_iter_no_change: PositiveInt | None = None,
        tol: NonNegativeFloat = 1e-4,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        BaseClassifier.__init__(self, verbose, random_state)
        BaseGradientBoosting.__init__(
            self,
            loss=loss,
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            subsample=subsample,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            max_depth=max_depth,
            min_impurity_decrease=min_impurity_decrease,
            init=init,
            max_features=max_features,
            alpha=alpha,
            warm_start=warm_start,
            validation_fraction=validation_fraction,
            n_iter_no_change=n_iter_no_change,
            tol=tol,
        )

        self.classes_ = None
        self.n_classes_ = None

    def apply(self, x: Features) -> Int2D:
        """
        Return the index of the leaf that each sample is predicted as.
        Applies to the ensemble of trees.

        Returns:
            Node ids; shape (n_samples, n_estimators, n_classes)
        """
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        n_samples = x.shape[0]
        x_node_ids = np.zeros(
            (n_samples, self.n_estimators_, self.n_classes_), dtype=np.int64
        )
        for i in range(self.n_estimators_):
            for c in range(self.n_classes_):
                x_node_id = self.estimators_[i][c].apply(x)
                x_node_ids[:, i, c] = x_node_id
        return x_node_ids

    def decision_function(self, x: Features) -> Float2D:
        """
        Returns:
            Scores of each estimator; shape (n_samples, n_classes)
        """
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self._decision_function(x)

    def _decision_function(self, x: Features) -> Float2D:
        scores = self.init_.predict_log_proba(x)

        for i in range(self.n_estimators_):
            step_pred = np.stack(
                [tree.predict(x) for tree in self.estimators_[i]], axis=1
            )

            scores += self.learning_rate * step_pred

        return scores

    def _predict(self, x: Features) -> TargetValues:
        raw = self._decision_function(x)
        class_indices = np.argmax(raw, axis=1)
        return self.classes_[class_indices]

    def _predict_proba(self, x: Features) -> Probs2D:
        raw = self._decision_function(x)
        return self._softmax(raw)

    def _predict_log_proba(self, x: Features) -> Probs2D:
        proba = self._predict_proba(x)
        proba_clip = np.clip(proba, 1e-15, 1.0 - 1e-15)
        return np.log(proba_clip)

    @_validate_params
    def fit(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            if sample_weight is None:
                sample_weight = np.ones(x.shape[0], dtype=np.float64)

            match self.loss:
                case "log_loss":
                    self.loss_fn_ = self._loss_log_loss
                    self.grad_fn_ = self._grad_log_loss
                    self.gamma_fn_ = self._gamma_log_loss
                case "exponential":
                    self.loss_fn_ = self._loss_exponential
                    self.grad_fn_ = self._grad_exponential
                    self.gamma_fn_ = self._gamma_exponential

            match self.init:
                case None:
                    self.init_ = DummyClassifier(
                        strategy="prior", verbose=VerboseLevel.SILENT
                    )
                case "zero":
                    self.init_ = self._ZeroLogProbaInit()
                case BaseClassifier():
                    self.init_ = self.init

            if self.warm_start:
                if self.n_estimators_ is None:
                    msg = "The number of currently fitted estimators is zero. Fit the ensemble before running with 'warm_start'."
                    scope_logger.critical(msg)
                    raise ValueError(msg)
                if self.n_estimators_ > self.n_estimators:
                    msg = "The number of currently fitted estimators exceeds the specified number of estimators."
                    scope_logger.critical(msg)
                    raise ValueError(msg)

            self.classes_ = np.unique(y)
            self.n_classes_ = self.classes_.size

            self._fit(x, y, sample_weight)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _loss_log_loss(self, y: TargetValues, y_pred: Float2D) -> float:
        n_samples = len(y)
        proba = self._softmax(y_pred)
        proba_clip = np.clip(proba[np.arange(n_samples), y], 1e-15, 1.0 - 1e-15)
        return -np.log(proba_clip).mean()

    def _loss_exponential(self, y: TargetValues, y_pred: Float2D) -> float:
        n_samples = len(y)
        y_one_hot = np.full_like(y_pred, fill_value=-1.0 / (self.n_classes_ - 1))
        y_one_hot[np.arange(n_samples), y] = 1.0
        return np.mean(
            np.exp(-1.0 / self.n_classes_ * np.sum(y_one_hot * y_pred, axis=1))
        )

    def _grad_log_loss(self, y: TargetValues, y_pred: Float2D) -> Gradient2D:
        n_samples = len(y)
        proba = self._softmax(y_pred)
        y_one_hot = np.zeros_like(y_pred)
        y_one_hot[np.arange(n_samples), y] = 1.0
        return proba - y_one_hot

    def _grad_exponential(self, y: TargetValues, y_pred: Float2D) -> Gradient2D:
        n_samples = len(y)
        y_one_hot = np.full_like(y_pred, fill_value=-1.0 / (self.n_classes_ - 1))
        y_one_hot[np.arange(n_samples), y] = 1.0

        weights = np.exp(
            -1.0 / self.n_classes_ * np.sum(y_one_hot * y_pred, axis=1, keepdims=True)
        )
        return -1.0 / self.n_classes_ * y_one_hot * weights

    def _gamma_log_loss(
        self, y: TargetValues, y_pred: Float2D, w: Samples1D, c: NonNegativeInt
    ) -> float:
        proba = self._softmax(y_pred)
        p_c = proba[:, c]
        y_c = (y == c).astype(np.float64)
        numerator = np.sum(w * (y_c - p_c))
        denominator = np.sum(w * p_c * (1.0 - p_c))
        if denominator < 1e-10:
            return 0.0

        return numerator / denominator

    def _gamma_exponential(
        self, y: TargetValues, y_pred: Float2D, w: Samples1D, c: NonNegativeInt
    ) -> float:
        y_one_hot = (y == c).astype(np.float64) * self.n_classes_ - 1.0
        margin = np.sum(y_pred, axis=1)
        w_exp = w * np.exp(-margin)

        numerator = np.sum(w_exp * (y_one_hot == 1.0))
        denominator = np.sum(w_exp * (y_one_hot == -1.0))

        if denominator < 1e-10:
            return 0.0

        return (self.n_classes_ - 1) / self.n_classes_ * np.log(numerator / denominator)

    def _softmax(self, z: Float2D) -> Probs2D:
        """
        Numerically stable softmax function to prevent overflow.
        """
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        proba = exp_z / exp_z.sum(axis=1, keepdims=True)
        return proba


class HistGradientBoostingRegressor(BaseRegressor):
    """
    Histogram Gradient Boosting Regressor implementation.

    UI is similar to sklearn's.

    Args:
        loss: The loss function to use in the boosting process. Note that the "squared error", "gamma" and "poisson" losses actually implement "half least squares loss", "half gamma deviance" and "half poisson deviance" to simplify the computation of the gradient. Furthermore, "gamma" and "poisson" losses internally use a log-link.
        quantile: Not Implemented.
        learning_rate: The learning rate, also known as shrinkage. This is used as a multiplicative factor for the leaves values. Use 1 for no shrinkage.
        max_iter: The number of boosting stages to perform.
        max_leaf_nodes: Not implemented.
        max_depth: The maximum depth of each tree. The depth of a tree is the number of edges to go from the root to the deepest leaf. Depth isn't constrained by default.
        min_samples_leaf: The minimum number of samples per leaf. For small datasets with less than a few hundred samples, it is recommended to lower this value since only very shallow trees would be built.
        l2_regularization: The L2 regularization parameter penalizing leaves with small hessians. Use 0 for no regularization (default).
        max_features: Proportion of randomly chosen features in each and every node split. This is a form of regularization, smaller values make the trees weaker learners and might prevent overfitting.
        max_bins: The maximum number of bins to use for non-missing values. Before training, each feature of the input array x is binned into integer-valued bins, which allows for a much faster training stage. Features with a small number of unique values may use less than max_bins bins.
        categorical_features: Not Implemented
        monotonic_cst: Not Implemented
        interaction_cst: Not Implemented
        warm_start: When set to True, reuse the solution of the previous call to fit and add more estimators to the ensemble. For results to be valid, the estimator should be re-trained on the same data only.
        early_stopping: If 'auto', early stopping is enabled if the sample size is larger than 10000 or if x_val and y_val are passed to fit. If True, early stopping is enabled, otherwise early stopping is disabled.
        scoring: Not Implemented
        validation_fraction: Proportion (or absolute size) of training data to set aside as validation data for early stopping. If None, early stopping is done on the training data. The value is ignored if either early stopping is not performed, e.g. early_stopping=False, or if x_val and y_val are passed to fit.
        n_iter_no_change: Used to determine when to "early stop". The fitting process is stopped when none of the last n_iter_no_change scores are better than the n_iter_no_change - 1 -th-to-last one, up to some tolerance. Only used if early stopping is performed.
        tol: The absolute tolerance to use when comparing scores during early stopping. The higher the tolerance, the more likely we are to early stop: higher tolerance means that it will be harder for subsequent iterations to be considered an improvement upon the reference score.
        verbose: The verbosity level. If not zero, print some information about the fitting process. 1 prints only summary info, 2 prints info per iteration.
        random_state: controls the randomness of the estimator
    """

    _parameter_constraints = {
        "loss": ["squared_error", "absolute_error", "gamma", "poisson"],
        "learning_rate": [
            Interval(float, 0.0, None, "neither"),
        ],
        "max_iter": [Interval(int, 1, None, "left")],
        "max_depth": [Interval(int, 1, None, "left"), None],
        "min_samples_leaf": [
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ],
        "l2_regularization": [Interval(float, 0.0, None, "left")],
        "max_features": [
            Interval(float, 0.0, 1.0, "right"),
        ],
        "max_bins": [Interval(int, 1, 255, "both")],
        "warm_start": [bool],
        "early_stopping": ["auto", bool],
        "validation_fraction": [
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "neither"),
            None,
        ],
        "n_iter_no_change": [Interval(int, 1, None, "left")],
        "tol": [Interval(float, 0.0, None, "left")],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        loss: Literal[
            "squared_error", "absolute_error", "gamma", "poisson"
        ] = "squared_error",
        learning_rate: PositiveFloat = 0.1,
        max_iter: PositiveInt = 100,
        max_depth: PositiveInt | None = None,
        min_samples_leaf: PositiveInt | PositiveFloat = 20,
        l2_regularization: NonNegativeFloat = 0.0,
        max_features: PositiveFloat = 1.0,
        max_bins: PositiveInt = 255,
        warm_start: bool = False,
        early_stopping: Literal["auto"] | bool = "auto",
        validation_fraction: PositiveInt | PositiveFloat | None = 0.1,
        n_iter_no_change: PositiveInt = 10,
        tol: NonNegativeFloat = 1e-7,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ):
        super().__init__(verbose, random_state)

        # internal
        self.loss_ = None
        self.binarizer_ = None
        self.estimators_ = None
        self.init_ = None

        # internal ui
        self.do_early_stopping_ = None
        self.n_iter_ = None
        self.n_trees_per_iteration_ = None
        self.train_score_ = None
        self.validation_score_ = None
        self.is_categorical_ = None

        # ui
        self.loss = loss
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.max_features = max_features
        self.max_bins = max_bins
        self.warm_start = warm_start
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.random_state = random_state
        self.verbose = verbose

    def staged_predict(self, x: Features) -> TargetValues:
        raise NotImplementedError()

    def _predict(self, x: Features) -> TargetValues:
        preds = self.init_.predict(x)
        # ensure np.log for gamma/poisson losses
        preds = self.loss_.link.link(preds)

        x_binned = self.binarizer_.transform(x)
        for i in range(self.n_iter_):
            x_node_id, _ = self.estimators_[i]._traverse(x_binned)
            weak_preds = self.estimators_[i].value[x_node_id]
            preds += self.learning_rate * weak_preds

        preds = self.loss_.link.inverse(preds)

        return preds

    def fit_predict(
        self,
        x: Features,
        y: TargetValues,
        sample_weight: Samples1D | None = None,
        *,
        x_val: Features | None = None,
        y_val: TargetValues | None = None,
        sample_weight_val: Samples1D | None = None,
    ) -> TargetValues:
        self.fit(
            x,
            y,
            sample_weight,
            x_val=x_val,
            y_val=y_val,
            sample_weight_val=sample_weight_val,
        )
        return self._predict(x)

    @_validate_params
    def fit(
        self,
        x: Features,
        y: TargetValues,
        sample_weight: Samples1D | None = None,
        *,
        x_val: Features | None = None,
        y_val: TargetValues | None = None,
        sample_weight_val: Samples1D | None = None,
    ) -> Self:
        reset = True
        if self.warm_start and self.estimators_ is None:
            reset = False

        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=reset)

        if x_val is not None or y_val is not None or sample_weight is not None:
            if x_val is None or y_val is None:
                raise RuntimeError(
                    "Both x_val and y_val are expected to be passed for early stopping validation."
                )

            x_val, y_val, sample_weight_val = self._validate_data(
                x_val, y_val, sample_weight_val
            )

        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            n_samples = x.shape[0]
            n_samples_val = x_val.shape[0] if x_val is not None else None

            if sample_weight is None:
                sample_weight = np.ones(x.shape[0], dtype=np.float64)

            if n_samples_val is not None and sample_weight_val is None:
                sample_weight_val = np.ones(x_val.shape[0], dtype=np.float64)

            self.loss_ = _LOSSES[self.loss]()
            match self.loss:
                case "squared_error" | "gamma" | "poisson":
                    self.init_ = DummyRegressor("mean", verbose=VerboseLevel.SILENT)
                case "absolute_error":
                    self.init_ = DummyRegressor("median", verbose=VerboseLevel.SILENT)

            if self.warm_start:
                if self.n_iter_ is None:
                    msg = "Fitting with warm_start=True but the number of currently fitted estimators is zero. Training a new model from scratch."
                    warnings.warn(msg)
                elif self.n_iter_ >= self.max_iter:
                    msg = f"The number of currently fitted estimators ({self.n_iter_}) is equal or exceeds the specified max_iter ({self.max_iter}). Training skipped."
                    warnings.warn(msg)
                    return self

            if self.early_stopping == "auto":
                self.do_early_stopping_ = n_samples > 10000 or (
                    x_val is not None and y_val is not None
                )
            else:
                self.do_early_stopping_ = self.early_stopping

            self.n_trees_per_iteration_ = 1

            self._fit(x, y, sample_weight, x_val, y_val, sample_weight_val)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(
        self,
        x: Features,
        y: TargetValues,
        sample_weight: Samples1D,
        x_val: Features | None,
        y_val: TargetValues | None,
        sample_weight_val: Samples1D | None,
    ) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_samples = x.shape[0]

            indices = np.arange(n_samples)
            self._rng.shuffle(indices)
            if self.do_early_stopping_:
                if x_val is not None:
                    x_train = x
                    y_train = y
                    sample_weight_train = sample_weight
                else:
                    match self.validation_fraction:
                        case int():
                            val_n_samples = self.validation_fraction
                            train_indices, val_indices = (
                                indices[val_n_samples:],
                                indices[:val_n_samples],
                            )
                        case float():
                            val_n_samples = int(self.validation_fraction * n_samples)
                            train_indices, val_indices = (
                                indices[val_n_samples:],
                                indices[:val_n_samples],
                            )
                        case None:
                            train_indices, val_indices = indices, indices

                    x_train, x_val = x[train_indices], x[val_indices]
                    y_train, y_val = y[train_indices], y[val_indices]
                    sample_weight_train, sample_weight_val = (
                        sample_weight[train_indices],
                        sample_weight[val_indices],
                    )
            else:
                train_indices, val_indices = indices, []

                x_train, x_val = x[train_indices], x[val_indices]
                y_train, y_val = y[train_indices], y[val_indices]
                sample_weight_train, sample_weight_val = (
                    sample_weight[train_indices],
                    sample_weight[val_indices],
                )

            self.binarizer_ = Binarizer(self.max_bins, method="quantile")
            self.binarizer_.fit(x_train)
            n_bins = max(self.binarizer_.n_bins_per_feature_)
            x_train_binned = self.binarizer_.transform(x_train)
            x_val_binned = self.binarizer_.transform(x_val)

            MAX_TRAIN_COST_SAMPLES = 10000

            if not self.warm_start or self.estimators_ is None:
                self.estimators_ = []
                y_pred_train = self.init_.fit_predict(
                    x_train, y_train, sample_weight_train
                )
                # convert to link space
                # ensure training stability and scale correctness
                y_pred_train = self.loss_.link.link(y_pred_train)

                if self.do_early_stopping_:
                    y_pred_val = self.init_.predict(x_val)
                    # convert to link space
                    # ensure training stability and scale correctness
                    y_pred_val = self.loss_.link.link(y_pred_val)
                    cost_val = self.loss_(y_val, y_pred_val, sample_weight_val)

                cost_train_indices = self._rng.choice(
                    np.arange(y_train.size),
                    replace=False,
                    size=min(y_train.size, MAX_TRAIN_COST_SAMPLES),
                )
                cost_train = self.loss_(
                    y_train[cost_train_indices],
                    y_pred_train[cost_train_indices],
                    sample_weight_train[cost_train_indices],
                )

                self.n_iter_ = 0
                self.train_score_ = [cost_train]

            if not self.do_early_stopping_ or self.validation_fraction is None:
                self.validation_score_ = []
            else:
                self.validation_score_ = [cost_val]

            if self.warm_start and self.estimators_ is not None:
                y_pred_train = self._predict(x_train)

                if self.do_early_stopping_:
                    y_pred_val = self._predict(x_val)

                self.train_score_ = self.train_score_.tolist()
                self.validation_score_ = self.validation_score_.tolist()

            if self.do_early_stopping_ and self.warm_start:
                # check for empty history
                if self.validation_score_:
                    best_cost_iter = np.argmin(self.validation_score_)
                    best_cost = self.validation_score_[best_cost_iter]
                    n_iter_no_change = len(self.validation_score_) - 1 - best_cost_iter
                else:
                    best_cost = np.inf
                    n_iter_no_change = 0
            elif self.do_early_stopping_:
                best_cost = self.loss_(y_val, y_pred_val, sample_weight_val)
                n_iter_no_change = 0
            else:
                best_cost = np.inf
                n_iter_no_change = 0

            pbar = tqdm(
                desc="Training regressors...",
                total=self.max_iter,
                mininterval=0.5,
                disable=self.verbose == VerboseLevel.SILENT,
            )

            start_idx = self.n_iter_
            for i in range(start_idx, self.max_iter):
                grad, hessian = self.loss_.gradient_hessian(y_train, y_pred_train)

                weak_ = HistTreeGrower(
                    max_depth=self.max_depth,
                    min_samples_leaf=self.min_samples_leaf,
                    l2_regularization=self.l2_regularization,
                    max_features=self.max_features,
                    n_bins=n_bins,
                    random_state=self._rng,
                    verbose=VerboseLevel.SILENT,
                )
                weak_.fit(x_train_binned, grad, hessian, sample_weight_train)

                y_pred_train += self.learning_rate * self._estimator_predict(
                    weak_, x_train_binned
                )
                self.estimators_.append(weak_)

                if self.do_early_stopping_:
                    y_pred_val += self.learning_rate * self._estimator_predict(
                        weak_, x_val_binned
                    )

                self.n_iter_ += 1
                pbar.update(1)

                # debug
                if i % 10 == 0:
                    scope_logger.debug(
                        f"Estimator: {i} | Loss: {self.loss_(y_train, y_pred_train, sample_weight_train):.7f}"
                    )

                # stopping criterion
                if self.do_early_stopping_:
                    cost_train_indices = self._rng.choice(
                        np.arange(y_train.size),
                        replace=False,
                        size=MAX_TRAIN_COST_SAMPLES,
                    )
                    cost_train = self.loss_(
                        y_train[cost_train_indices],
                        y_pred_train[cost_train_indices],
                        sample_weight_train[cost_train_indices],
                    )
                    self.train_score_.append(cost_train)

                    cost_val = self.loss_(y_val, y_pred_val, sample_weight_val)

                    if self.validation_fraction is not None:
                        self.validation_score_.append(cost_val)

                    if cost_val + self.tol < best_cost:
                        best_cost = cost_val
                        n_iter_no_change = 0
                    else:
                        n_iter_no_change += 1

                    if n_iter_no_change == self.n_iter_no_change:
                        msg = f"Stopping criterion reached. Loss failed to improve for {self.n_iter_no_change} iterations. Stopping the training..."
                        scope_logger.warning(msg)
                        break

            pbar.close()

            # statistics
            self.train_score_ = np.array(self.train_score_)
            self.validation_score_ = np.array(self.validation_score_)
            self.is_categorical_ = None

    def _estimator_predict(
        self, estimator: HistTreeGrower, x_binned: Int2D
    ) -> TargetValues:
        """Weak estimator prediction interface."""
        x_node_id, _ = estimator._traverse(x_binned)
        return estimator.value[x_node_id]


class HistGradientBoostingClassifier(BaseClassifier):
    """
    Histogram Gradient Boosting Classifier implementation.

    UI is similar to sklearn's.

    Args:
        loss: The loss function to use in the boosting process. For binary classification problems, "log_loss" is also known as logistic loss, binomial deviance or binary crossentropy. Internally, the model fits one tree per boosting iteration and uses the logistic sigmoid function (expit) as inverse link function to compute the predicted positive class probability. For multiclass classification problems, "log_loss" is also known as multinomial deviance or categorical crossentropy. Internally, the model fits one tree per boosting iteration and per class and uses the softmax function as inverse link function to compute the predicted probabilities of the classes.
        learning_rate: The learning rate, also known as shrinkage. This is used as a multiplicative factor for the leaves values. Use 1 for no shrinkage.
        max_iter: The maximum number of iterations of the boosting process, i.e. the maximum number of trees for binary classification. For multiclass classification, n_classes trees per iteration are built.
        max_leaf_nodes: Not implemented (tree growing strategy needs a rewrite from recursive to iterative).
        max_depth: The maximum depth of each tree. The depth of a tree is the number of edges to go from the root to the deepest leaf. Depth isn't constrained by default.
        min_samples_leaf: The minimum number of samples per leaf. For small datasets with less than a few hundred samples, it is recommended to lower this value since only very shallow trees would be built.
        l2_regularization: The L2 regularization parameter penalizing leaves with small hessians. Use 0 for no regularization (default).
        max_features: Proportion of randomly chosen features in each and every node split. This is a form of regularization, smaller values make the trees weaker learners and might prevent overfitting.
        max_bins: The maximum number of bins to use for non-missing values. Before training, each feature of the input array x is binned into integer-valued bins, which allows for a much faster training stage. Features with a small number of unique values may use less than max_bins bins.
        categorical_features: Not Implemented
        monotonic_cst: Not Implemented
        interaction_cst: Not Implemented
        warm_start: When set to True, reuse the solution of the previous call to fit and add more estimators to the ensemble. For results to be valid, the estimator should be re-trained on the same data only.
        early_stopping: If 'auto', early stopping is enabled if the sample size is larger than 10000 or if x_val and y_val are passed to fit. If True, early stopping is enabled, otherwise early stopping is disabled.
        scoring: Not Implemented
        validation_fraction: Proportion (or absolute size) of training data to set aside as validation data for early stopping. If None, early stopping is done on the training data. The value is ignored if either early stopping is not performed, e.g. early_stopping=False, or if x_val and y_val are passed to fit.
        n_iter_no_change: Used to determine when to "early stop". The fitting process is stopped when none of the last n_iter_no_change scores are better than the n_iter_no_change - 1 -th-to-last one, up to some tolerance. Only used if early stopping is performed.
        tol: The absolute tolerance to use when comparing scores during early stopping. The higher the tolerance, the more likely we are to early stop: higher tolerance means that it will be harder for subsequent iterations to be considered an improvement upon the reference score.
        verbose: The verbosity level. If not zero, print some information about the fitting process. 1 prints only summary info, 2 prints info per iteration.
        random_state: controls the randomness of the estimator
        class_weight: Weights associated with classes in the form {class_label: weight}. If not given, all classes are supposed to have weight one. The "balanced" mode uses the values of y to automatically adjust weights inversely proportional to class frequencies in the input data as n_samples / (n_classes * np.bincount(y)). Note that these weights will be multiplied with sample_weight (passed through the fit method) if sample_weight is specified.
    """

    _parameter_constraints = {
        "loss": ["log_loss"],
        "learning_rate": [
            Interval(float, 0.0, None, "neither"),
        ],
        "max_iter": [Interval(int, 1, None, "left")],
        "max_depth": [Interval(int, 1, None, "left"), None],
        "min_samples_leaf": [
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ],
        "l2_regularization": [Interval(float, 0.0, None, "left")],
        "max_features": [
            Interval(float, 0.0, 1.0, "right"),
        ],
        "max_bins": [Interval(int, 1, 255, "both")],
        "warm_start": [bool],
        "early_stopping": ["auto", bool],
        "validation_fraction": [
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "neither"),
            None,
        ],
        "n_iter_no_change": [Interval(int, 1, None, "left")],
        "tol": [Interval(float, 0.0, None, "left")],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
        "class_weight": [dict, "balanced", None],
    }

    def __init__(
        self,
        loss: Literal["log_loss"] = "log_loss",
        learning_rate: PositiveFloat = 0.1,
        max_iter: PositiveInt = 100,
        max_depth: PositiveInt | None = None,
        min_samples_leaf: PositiveInt | PositiveFloat = 20,
        l2_regularization: NonNegativeFloat = 0.0,
        max_features: PositiveFloat = 1.0,
        max_bins: PositiveInt = 255,
        warm_start: bool = False,
        early_stopping: Literal["auto"] | bool = "auto",
        validation_fraction: PositiveInt | PositiveFloat | None = 0.1,
        n_iter_no_change: PositiveInt = 10,
        tol: NonNegativeFloat = 1e-7,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
        class_weight: dict | Literal["balanced"] | None = None,
    ):
        super().__init__(verbose, random_state)

        # internal
        self.loss_ = None
        self.binarizer_ = None
        self.estimators_ = None
        self.init_ = None

        # internal ui
        self.classes_ = None
        self.n_classes_ = None
        self.do_early_stopping_ = None
        self.n_iter_ = None
        self.n_trees_per_iteration_ = None
        self.train_score_ = None
        self.validation_score_ = None
        self.is_categorical_ = None

        # ui
        self.loss = loss
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.max_features = max_features
        self.max_bins = max_bins
        self.warm_start = warm_start
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.random_state = random_state
        self.verbose = verbose
        self.class_weight = class_weight

    def staged_decision_function(self, x: Features) -> TargetValues:
        raise NotImplementedError()

    def staged_predict(self, x: Features) -> TargetValues:
        raise NotImplementedError()

    def staged_predict_proba(self, x: Features) -> TargetValues:
        raise NotImplementedError()

    def decision_function(self, x: Features) -> TargetValues:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x, reset=False)

        return self._decision_function(x)

    def _decision_function(self, x: Features) -> Float1D | Float2D:
        proba = self.init_.predict_proba(x)

        # take positive class for binary case
        if self.n_trees_per_iteration_ == 1 and proba.ndim == 2:
            proba = proba[:, 1]

        logits = self.loss_.link.link(proba)

        x_binned = self.binarizer_.transform(x)
        for i in range(self.n_iter_):
            x_node_id, _ = self.estimators_[i]._traverse(x_binned)
            weak_preds = self.estimators_[i].value[x_node_id]
            if self.n_trees_per_iteration_ == 1:
                # binary case
                logits += self.learning_rate * weak_preds
            else:
                # multiclass case
                class_idx = i % self.n_trees_per_iteration_
                logits[:, class_idx] += self.learning_rate * weak_preds

        return logits

    def _predict(self, x: Features) -> TargetLabels:
        proba = self._predict_proba(x)
        class_indices = proba.argmax(axis=-1)
        return self.classes_[class_indices]

    def _predict_proba(self, x: Features) -> Probs2D:
        logits = self.decision_function(x)
        proba = self.loss_.link.inverse(logits)

        # populate negative class in binary case
        if proba.ndim == 1:
            proba = np.stack([1.0 - proba, proba], axis=1)

        return proba

    def _predict_log_proba(self, x: Features) -> TargetValues:
        raise NotImplementedError()

    def fit_predict(
        self,
        x: Features,
        y: TargetValues,
        sample_weight: Samples1D | None = None,
        *,
        x_val: Features | None = None,
        y_val: TargetValues | None = None,
        sample_weight_val: Samples1D | None = None,
    ) -> TargetValues:
        self.fit(
            x,
            y,
            sample_weight,
            x_val=x_val,
            y_val=y_val,
            sample_weight_val=sample_weight_val,
        )
        return self._predict(x)

    @_validate_params
    def fit(
        self,
        x: Features,
        y: TargetValues,
        sample_weight: Samples1D | None = None,
        *,
        x_val: Features | None = None,
        y_val: TargetValues | None = None,
        sample_weight_val: Samples1D | None = None,
    ) -> Self:
        reset = True
        if self.warm_start and self.estimators_ is None:
            reset = False

        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=reset)

        if x_val is not None or y_val is not None or sample_weight is not None:
            if x_val is None or y_val is None:
                raise RuntimeError(
                    "Both x_val and y_val are expected to be passed for early stopping validation."
                )

            x_val, y_val, sample_weight_val = self._validate_data(
                x_val, y_val, sample_weight_val
            )

        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            n_samples = x.shape[0]
            n_samples_val = x_val.shape[0] if x_val is not None else None

            self.classes_ = np.unique(y)
            self.n_classes_ = self.classes_.size

            if sample_weight is None:
                sample_weight = np.ones(x.shape[0], dtype=np.float64)

            if n_samples_val is not None and sample_weight_val is None:
                sample_weight_val = np.ones(x_val.shape[0], dtype=np.float64)

            match self.class_weight:
                case None:
                    weight_per_sample = np.ones((n_samples,))
                    weight_per_sample_val = (
                        np.ones((n_samples_val,)) if n_samples_val is not None else None
                    )
                case "balanced":
                    weight = n_samples / (self.n_classes_ * np.bincount(y))
                    weight_per_sample = weight[y]

                    if n_samples_val is not None:
                        # pad weights if unknown classes are encountered in validation
                        if y_val.max() >= weight.size:
                            weight = np.pad(
                                weight,
                                (0, y_val.max() - weight.size + 1),
                                constant_values=1.0,
                            )

                        weight_per_sample_val = weight[y_val]
                    else:
                        weight_per_sample_val = None

                case dict():
                    weight_per_sample = np.array(
                        [self.class_weight.get(cls, 1.0) for cls in y]
                    )

                    if n_samples_val is not None:
                        weight_per_sample_val = np.array(
                            [self.class_weight.get(cls, 1.0) for cls in y_val]
                        )
                    else:
                        weight_per_sample_val = None

            sample_weight *= weight_per_sample
            if sample_weight_val is not None:
                sample_weight_val *= weight_per_sample_val

            if self.n_classes_ > 2:
                self.loss_ = _LOSSES["categorical_crossentropy"](
                    n_classes=self.n_classes_
                )
            else:
                self.loss_ = _LOSSES["bce"]()

            self.init_ = DummyClassifier(
                strategy="prior", random_state=self._rng, verbose=VerboseLevel.SILENT
            )

            if self.warm_start:
                if self.n_iter_ is None:
                    msg = "Fitting with warm_start=True but the number of currently fitted estimators is zero. Training a new model from scratch."
                    warnings.warn(msg)
                elif self.n_iter_ >= self.max_iter:
                    msg = f"The number of currently fitted estimators ({self.n_iter_}) is equal or exceeds the specified max_iter ({self.max_iter}). Training skipped."
                    warnings.warn(msg)
                    return self

            if self.early_stopping == "auto":
                self.do_early_stopping_ = n_samples > 10000 or (
                    x_val is not None and y_val is not None
                )
            else:
                self.do_early_stopping_ = self.early_stopping

            if self.n_classes_ > 2:
                self.n_trees_per_iteration_ = self.n_classes_
            else:
                self.n_trees_per_iteration_ = 1

            self._fit(x, y, sample_weight, x_val, y_val, sample_weight_val)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(
        self,
        x: Features,
        y: TargetValues,
        sample_weight: Samples1D,
        x_val: Features | None,
        y_val: TargetValues | None,
        sample_weight_val: Samples1D | None,
    ) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_samples = x.shape[0]

            indices = np.arange(n_samples)
            self._rng.shuffle(indices)
            if self.do_early_stopping_:
                if x_val is not None:
                    x_train = x
                    y_train = y
                    sample_weight_train = sample_weight
                else:
                    match self.validation_fraction:
                        case int():
                            val_n_samples = self.validation_fraction
                            train_indices, val_indices = (
                                indices[val_n_samples:],
                                indices[:val_n_samples],
                            )
                        case float():
                            val_n_samples = int(self.validation_fraction * n_samples)
                            train_indices, val_indices = (
                                indices[val_n_samples:],
                                indices[:val_n_samples],
                            )
                        case None:
                            train_indices, val_indices = indices, indices

                    x_train, x_val = x[train_indices], x[val_indices]
                    y_train, y_val = y[train_indices], y[val_indices]
                    sample_weight_train, sample_weight_val = (
                        sample_weight[train_indices],
                        sample_weight[val_indices],
                    )
            else:
                train_indices, val_indices = indices, []

                x_train, x_val = x[train_indices], x[val_indices]
                y_train, y_val = y[train_indices], y[val_indices]
                sample_weight_train, sample_weight_val = (
                    sample_weight[train_indices],
                    sample_weight[val_indices],
                )

            self.binarizer_ = Binarizer(self.max_bins, method="quantile")
            self.binarizer_.fit(x_train)
            n_bins = max(self.binarizer_.n_bins_per_feature_)
            x_train_binned = self.binarizer_.transform(x_train)
            x_val_binned = self.binarizer_.transform(x_val)

            MAX_TRAIN_COST_SAMPLES = 10000

            if not self.warm_start or self.estimators_ is None:
                self.estimators_ = []
                self.init_.fit(x_train, y_train, sample_weight_train)
                y_pred_train = self.init_.predict_proba(x_train)
                if self.n_trees_per_iteration_ == 1 and y_pred_train.ndim == 2:
                    y_pred_train = y_pred_train[:, 1]
                # convert to link space
                # ensure training stability and scale correctness
                y_pred_train = self.loss_.link.link(y_pred_train)

                if self.do_early_stopping_:
                    y_pred_val = self.init_.predict_proba(x_val)
                    if self.n_trees_per_iteration_ == 1 and y_pred_val.ndim == 2:
                        y_pred_val = y_pred_val[:, 1]

                    # convert to link space
                    # ensure training stability and scale correctness
                    y_pred_val = self.loss_.link.link(y_pred_val)
                    cost_val = self.loss_(y_val, y_pred_val, sample_weight_val)

                cost_train_indices = self._rng.choice(
                    np.arange(y_train.size),
                    replace=False,
                    size=min(y_train.size, MAX_TRAIN_COST_SAMPLES),
                )
                cost_train = self.loss_(
                    y_train[cost_train_indices],
                    y_pred_train[cost_train_indices],
                    sample_weight_train[cost_train_indices],
                )

                self.n_iter_ = 0
                self.train_score_ = [cost_train]

            if not self.do_early_stopping_ or self.validation_fraction is None:
                self.validation_score_ = []
            else:
                self.validation_score_ = [cost_val]

            if self.warm_start and self.estimators_ is not None:
                y_pred_train = self._predict(x_train)

                if self.do_early_stopping_:
                    y_pred_val = self._predict(x_val)

                self.train_score_ = self.train_score_.tolist()
                self.validation_score_ = self.validation_score_.tolist()

            if self.do_early_stopping_ and self.warm_start:
                # check for empty history
                if self.validation_score_:
                    best_cost_iter = np.argmin(self.validation_score_)
                    best_cost = self.validation_score_[best_cost_iter]
                    n_iter_no_change = len(self.validation_score_) - 1 - best_cost_iter
                else:
                    best_cost = np.inf
                    n_iter_no_change = 0
            elif self.do_early_stopping_:
                best_cost = self.loss_(y_val, y_pred_val, sample_weight_val)
                n_iter_no_change = 0
            else:
                best_cost = np.inf
                n_iter_no_change = 0

            pbar = tqdm(
                desc="Training regressors...",
                total=self.max_iter,
                mininterval=0.5,
                disable=self.verbose == VerboseLevel.SILENT,
            )

            start_idx = self.n_iter_
            for i in range(start_idx, self.max_iter):
                grad, hessian = self.loss_.gradient_hessian(y_train, y_pred_train)

                for class_idx in range(self.n_trees_per_iteration_):
                    weak_ = HistTreeGrower(
                        max_depth=self.max_depth,
                        min_samples_leaf=self.min_samples_leaf,
                        l2_regularization=self.l2_regularization,
                        max_features=self.max_features,
                        n_bins=n_bins,
                        random_state=self._rng,
                        verbose=VerboseLevel.SILENT,
                    )

                    # adapt to both BCE and CCE
                    if self.n_trees_per_iteration_ == 1:
                        g, h = grad, hessian
                    else:
                        g, h = grad[:, class_idx], hessian[:, class_idx]

                    weak_.fit(
                        x_train_binned,
                        g,
                        h,
                        sample_weight_train,
                    )

                    weak_preds_train = self._estimator_predict(weak_, x_train_binned)
                    if self.n_trees_per_iteration_ == 1:
                        y_pred_train += self.learning_rate * weak_preds_train
                    else:
                        y_pred_train[:, class_idx] += (
                            self.learning_rate * weak_preds_train
                        )

                    self.estimators_.append(weak_)

                    if self.do_early_stopping_:
                        weak_preds_val = self._estimator_predict(weak_, x_val_binned)
                        if self.n_trees_per_iteration_ == 1:
                            y_pred_val += self.learning_rate * weak_preds_val
                        else:
                            y_pred_val[:, class_idx] += (
                                self.learning_rate * weak_preds_val
                            )

                self.n_iter_ += 1
                pbar.update(1)

                # debug
                if i % 10 == 0:
                    scope_logger.debug(
                        f"Estimator: {i} | Loss: {self.loss_(y_train, y_pred_train, sample_weight_train):.7f}"
                    )

                # stopping criterion
                if self.do_early_stopping_:
                    cost_train_indices = self._rng.choice(
                        np.arange(y_train.size),
                        replace=False,
                        size=MAX_TRAIN_COST_SAMPLES,
                    )

                    if y_pred_train.ndim == 1:
                        sub_y_pred_train = y_pred_train[cost_train_indices]
                    else:
                        sub_y_pred_train = y_pred_train[cost_train_indices, :]

                    cost_train = self.loss_(
                        y_train[cost_train_indices],
                        sub_y_pred_train,
                        sample_weight_train[cost_train_indices],
                    )
                    self.train_score_.append(cost_train)

                    cost_val = self.loss_(y_val, y_pred_val, sample_weight_val)

                    if self.validation_fraction is not None:
                        self.validation_score_.append(cost_val)

                    if cost_val + self.tol < best_cost:
                        best_cost = cost_val
                        n_iter_no_change = 0
                    else:
                        n_iter_no_change += 1

                    if n_iter_no_change == self.n_iter_no_change:
                        msg = f"Stopping criterion reached. Loss failed to improve for {self.n_iter_no_change} iterations. Stopping the training..."
                        scope_logger.warning(msg)
                        break

            pbar.close()

            # statistics
            self.train_score_ = np.array(self.train_score_)
            self.validation_score_ = np.array(self.validation_score_)
            self.is_categorical_ = None

    def _estimator_predict(
        self, estimator: HistTreeGrower, x_binned: Int2D
    ) -> TargetValues:
        """Weak estimator prediction interface."""
        x_node_id, _ = estimator._traverse(x_binned)
        return estimator.value[x_node_id]
