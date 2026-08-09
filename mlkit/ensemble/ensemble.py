import copy
from typing import Literal, Self

import numpy as np
from tqdm.auto import tqdm

from mlkit.base import BaseClassifier, BaseRegressor
from mlkit.dummy import DummyClassifier, DummyRegressor
from mlkit.metrics import accuracy, coefficient_of_determination
from mlkit.tree import DecisionTreeClassifier, DecisionTreeRegressor
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._ops import weighted_median
from mlkit.utils._typing import (
    Features,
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
