from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from mlkit.base import BaseClassifier, BaseRegressor
from mlkit.dummy import DummyClassifier, DummyRegressor
from mlkit.utils._loss import _LOSSES
from mlkit.utils._ops import EPS, weighted_median
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import _validate_params

from ._base import BaseGradientBoosting


class GradientBoostingRegressor(BaseRegressor, BaseGradientBoosting):
    """Gradient Boosting Regressor implementation.

    UI is similar to sklern's. Doesn't support: `max_leaf_nodes`, `ccp_alpha`.

    Args:
        loss: Loss function to be optimized.
            - `"squared_error"`": Refers to the squared error for regression
            - `"absolute_error"`: Refers to the absolute error of regression and is a robust loss function
            - `"huber"`: Is a combination of the two
        learning_rate: Learning rate shrinks the contribution of each tree by learning_rate. There is a trade-off between `learning_rate` and `n_estimators`. Values must be in the range `[0.0, inf)`.
        n_estimators: The number of boosting stages to perform. Gradient boosting is fairly robust to over-fitting so a large number usually results in better performance. Values must be in the range `[1, inf)`.
        subsample: The fraction of samples to be used for fitting the individual base learners. If smaller than `1.0` this results in Stochastic Gradient Boosting. subsample interacts with the parameter `n_estimators`. Choosing `subsample < 1.0` leads to a reduction of variance and an increase in bias. Values must be in the range `(0.0, 1.0]`.
        min_samples_split: The minimum number of samples required to split an internal node.
        min_samples_leaf: The minimum number of samples required to be at a leaf node.
        min_weight_fraction_leaf: The minimum weighted fraction of the sum total of weights (of all the input samples) required to be at a leaf node. Samples have equal weight when `sample_weight` is not provided. Values must be in the range `[0.0, 0.5]`.
        max_depth: Maximum depth of the individual regression estimators. The maximum depth limits the number of nodes in the tree. Tune this parameter for best performance; the best value depends on the interaction of the input variables. If `None`, then nodes are expanded until all leaves are pure or until all leaves contain less than `min_samples_split` samples.
        min_impurity_decrease: A node will be split if this split induces a decrease of the impurity greater than or equal to this value. Values must be in the range `[0.0, inf)`.
        init: An estimator object that is used to compute the initial predictions. `init` has to provide `fit` and `predict`. If `"zero"`, the initial raw predictions are set to zero. By default a `DummyRegressor` is used, predicting either the average target value (for `loss="squared_error"`), or a quantile for the other losses.
        max_features: The number of features to consider when looking for the best split.
            If `int`, values must be in the range `[1, inf)`.
            If `float`, values must be in the range `(0.0, 1.0]` and the features considered at each split will be `max(1, int(max_features * n_features_in_))`.
            If `"sqrt"`, then `max_features=sqrt(n_features)`.
            If `"log2"`, then `max_features=log2(n_features)`.
            If `None`, then `max_features=n_features`.
        alpha: The alpha-quantile of the huber loss function. Only if `loss="huber"`. Values must be in the range `(0.0, 1.0)`.
        warm_start: When set to `True`, reuse the solution of the previous call to `fit` and add more estimators to the ensemble, otherwise, just erase the previous solution.
        validation_fraction: The proportion of training data to set aside as validation set for early stopping. Values must be in the range `(0.0, 1.0)`. Only used if `n_iter_no_change` is set to an integer.
        n_iter_no_change: Is used to decide if early stopping will be used to terminate training when validation score is not improving. By default it is set to `None` to disable early stopping. If set to a number, it will set aside `validation_fraction` size of the training data as validation and terminate training when validation score is not improving in all of the previous `n_iter_no_change` numbers of iterations. Values must be in the range `[1, inf)`.
        tol: Tolerance for the early stopping. When the loss is not improving by at least `tol` for `n_iter_no_change` iterations (if set to a number), the training stops. Values must be in the range `[0.0, inf)`.
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.
    """

    _parameter_constraints = {
        **BaseGradientBoosting._parameter_constraints,
        "loss": ["squared_error", "absolute_error", "huber"],
        "init": [BaseRegressor, "zero", None],
    }

    def __init__(
        self,
        loss: Literal["squared_error", "absolute_error", "huber"] = "squared_error",
        learning_rate: float = 0.1,
        n_estimators: int = 100,
        subsample: float = 1.0,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_depth: int | None = 3,
        min_impurity_decrease: float = 0.0,
        init: BaseRegressor | Literal["zero"] | None = None,
        max_features: Literal["sqrt", "log2"] | int | float | None = None,
        alpha: float = 0.9,
        warm_start: bool = False,
        validation_fraction: float = 0.1,
        n_iter_no_change: int | None = None,
        tol: float = 1e-4,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        BaseRegressor.__init__(self, random_state=random_state, verbose=verbose)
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
            random_state=self._rng,
            verbose=self._verbose,
        )

    def _predict(self, x: Float2D) -> Float1D:
        preds = self.init_.predict(x)
        for i in range(self.n_estimators_):
            preds += self.learning_rate * self.estimators_[i][0].predict(x)

        return preds

    @_validate_params
    def fit(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        x_arr, y_arr, sw_arr = self._validate_data(x, y, sample_weight, reset=True)
        if sw_arr is None:
            sw_arr = np.ones(x_arr.shape[0], dtype=np.float64)

        self._fit(x_arr, y_arr, sw_arr)
        self._is_fitted = True

        return self

    def _fit(self, x: Float2D, y: Float1D, sample_weight: Float1D) -> None:
        self.loss_ = _LOSSES[self.loss]()
        match self.loss:
            case "squared_error":
                self.gamma_fn_ = self._gamma_squared_error
            case "absolute_error":
                self.gamma_fn_ = self._gamma_absolute_error
            case "huber":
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

        self.n_trees_per_iteration_ = 1

        self._fit_base(x, y, sample_weight)

    def _gamma_squared_error(self, y: Float1D, y_pred: Float1D, w: Float1D) -> float:
        return np.average(y - y_pred, weights=w)

    def _gamma_absolute_error(self, y: Float1D, y_pred: Float1D, w: Float1D) -> float:
        return float(weighted_median(y - y_pred, w))

    def _gamma_huber(self, y: Float1D, y_pred: Float1D, w: Float1D) -> float:
        delta = y - y_pred
        gamma = weighted_median(delta, w)
        diff = delta - gamma
        w_diff = w * np.clip(diff, -self.alpha, self.alpha)
        denominator = np.sum(w * (np.abs(diff) <= self.alpha))
        if denominator > 1e-10:
            gamma += np.sum(w_diff) / denominator

        return float(gamma)


class GradientBoostingClassifier(BaseClassifier, BaseGradientBoosting):
    """Gradient Boosting Classifier implementation.

    UI is similar to sklern's. Doesn't support: `max_leaf_nodes`, `ccp_alpha`.

    Args:
        loss: The loss function to be optimized.
            - `"log_loss"`: Refers to binomial and multinomial deviance, the same as used in logistic regression. It is a good choice for classification with probabilistic outputs
            - `"exponential"`: Gradient boosting recovers the AdaBoost algorithm
        learning_rate: Learning rate shrinks the contribution of each tree by `learning_rate`. There is a trade-off between `learning_rate` and `n_estimators`. Values must be in the range `[0.0, inf)`.
        n_estimators: The number of boosting stages to perform. Gradient boosting is fairly robust to over-fitting so a large number usually results in better performance. Values must be in the range `[1, inf)`.
        subsample: The fraction of samples to be used for fitting the individual base learners. If smaller than `1.0` this results in Stochastic Gradient Boosting. subsample interacts with the parameter `n_estimators`. Choosing `subsample < 1.0` leads to a reduction of variance and an increase in bias. Values must be in the range `(0.0, 1.0]`.
        min_samples_split: The minimum number of samples required to split an internal node.
        min_samples_leaf: The minimum number of samples required to be at a leaf node.
        min_weight_fraction_leaf: The minimum weighted fraction of the sum total of weights (of all the input samples) required to be at a leaf node. Samples have equal weight when `sample_weight` is not provided. Values must be in the range `[0.0, 0.5]`.
        max_depth: Maximum depth of the individual regressors. The maximum depth limits the number of nodes in the tree. Tune this parameter for best performance; the best value depends on the interaction of the input variables. If `None`, then nodes are expanded until all leaves are pure or until all leaves contain less than `min_samples_split` samples.
        min_impurity_decrease: A node will be split if this split induces a decrease of the impurity greater than or equal to this value. Values must be in the range `[0.0, inf)`.
        init: An estimator object that is used to compute the initial predictions. `init` has to provide `fit` and `predict_proba`. If `"zero"`, the initial raw predictions are set to zero. By default, a `DummyClassifier` predicting the classes priors is used.
        max_features: The number of features to consider when looking for the best split.
            If `int`, values must be in the range `[1, inf)`.
            If `float`, values must be in the range `(0.0, 1.0]` and the features considered at each split will be `max(1, int(max_features * n_features_in_))`.
            If `"sqrt"`, then `max_features=sqrt(n_features)`.
            If `"log2"`, then `max_features=log2(n_features)`.
            If `None`, then `max_features=n_features`.
        alpha: The alpha-quantile of the huber loss function. Only if `loss="huber"`. Values must be in the range `(0.0, 1.0)`.
        warm_start: When set to `True`, reuse the solution of the previous call to fit and add more estimators to the ensemble, otherwise, just erase the previous solution.
        validation_fraction: The proportion of training data to set aside as validation set for early stopping. Values must be in the range `(0.0, 1.0)`. Only used if `n_iter_no_change` is set to an integer.
        n_iter_no_change: `n_iter_no_change` is used to decide if early stopping will be used to terminate training when validation score is not improving. By default it is set to `None` to disable early stopping. If set to a number, it will set aside `validation_fraction` size of the training data as validation and terminate training when validation score is not improving in all of the previous `n_iter_no_change` numbers of iterations. Values must be in the range `[1, inf)`.
        tol: Tolerance for the early stopping. When the loss is not improving by at least `tol` for `n_iter_no_change` iterations (if set to a number), the training stops. Values must be in the range `[0.0, inf)`.
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.
    """

    class _ZeroLogProbaInit:
        """For `init="zero"` case."""

        def fit(self, x: Float2D, y: Float1D, sample_weight: Float1D | None = None):
            self.classes_ = np.unique(y)
            self.n_classes_ = self.classes_.size
            return self

        def predict_log_proba(self, x: Float2D) -> Float2D:
            return np.zeros((x.shape[0], self.n_classes_), dtype=np.float64)

        def predict_proba(self, x: Float2D) -> Float2D:
            return np.full(
                (x.shape[0], self.n_classes_), 1.0 / self.n_classes_, dtype=np.float64
            )

    _parameter_constraints = {
        **BaseGradientBoosting._parameter_constraints,
        "loss": ["log_loss", "exponential"],
        "init": [BaseClassifier, "zero", None],
    }

    def __init__(
        self,
        loss: Literal["log_loss", "exponential"] = "log_loss",
        learning_rate: float = 0.1,
        n_estimators: int = 100,
        subsample: float = 1.0,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_depth: int | None = 3,
        min_impurity_decrease: float = 0.0,
        init: BaseClassifier | Literal["zero"] | None = None,
        max_features: Literal["sqrt", "log2"] | int | float | None = None,
        alpha: float = 0.9,
        warm_start: bool = False,
        validation_fraction: float = 0.1,
        n_iter_no_change: int | None = None,
        tol: float = 1e-4,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        BaseClassifier.__init__(self, random_state=random_state, verbose=verbose)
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
            random_state=self._rng,
            verbose=self._verbose,
        )

        self.classes_ = None
        self.n_classes_ = None

    def decision_function(self, x: ArrayLike) -> Float2D:
        """
        Returns:
            Scores of each estimator; shape (n_samples, n_classes).
        """
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self._decision_function(x)

    def _decision_function(self, x: Float2D) -> Float2D:
        proba = self.init_.predict_proba(x)

        # take positive class for binary case
        if self.n_trees_per_iteration_ == 1 and proba.ndim == 2:
            proba = proba[:, 1]

        logits = self.loss_.link.link(proba)
        for i in range(self.n_estimators_):
            step_pred = np.stack(
                [tree.predict(x) for tree in self.estimators_[i]], axis=1
            )

            if step_pred.shape[1] == 1:
                step_pred = step_pred.squeeze(1)

            logits += self.learning_rate * step_pred

        return logits

    def _predict(self, x: Float2D) -> Float1D:
        proba = self._predict_proba(x)
        class_indices = proba.argmax(axis=-1)
        return self.classes_[class_indices]

    def _predict_proba(self, x: Float2D) -> Float2D:
        logits = self._decision_function(x)
        proba = self.loss_.link.inverse(logits)

        # populate negative class in binary case
        if proba.ndim == 1:
            proba = np.stack([1.0 - proba, proba], axis=1)

        return proba

    def _predict_log_proba(self, x: Float2D) -> Float2D:
        proba = self._predict_proba(x)
        proba_clip = np.clip(proba, EPS.SMOOTH, 1.0 - EPS.SMOOTH)
        return np.log(proba_clip)

    @_validate_params
    def fit(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        x_arr, y_arr, sw_arr = self._validate_data(x, y, sample_weight, reset=True)
        if sw_arr is None:
            sw_arr = np.ones(x_arr.shape[0], dtype=np.float64)

        self._fit(x_arr, y_arr, sw_arr)
        self._is_fitted = True

        return self

    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None:
        self.classes_ = np.unique(y)
        self.n_classes_ = self.classes_.size

        match self.loss:
            case "log_loss":
                if self.n_classes_ == 2:
                    self.loss_ = _LOSSES["bce"]()
                else:
                    self.loss_ = _LOSSES["categorical_crossentropy"](
                        n_classes=self.n_classes_
                    )

                self.gamma_fn_ = self._gamma_log_loss
            case "exponential":
                if self.n_classes_ != 2:
                    msg = f"The 'exponential' loss function can only be used for binary classification. Detected {self.n_classes_} classes in the dataset. Please change the loss parameter to 'log_loss'"
                    raise ValueError(msg)

                self.loss_ = _LOSSES["exponential"]()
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

        if self.n_classes_ > 2:
            self.n_trees_per_iteration_ = self.n_classes_
        else:
            self.n_trees_per_iteration_ = 1

        self._fit_base(x, y, sample_weight)

    def _gamma_log_loss(
        self,
        y: Float1D,
        y_pred: Float1D | Float2D,
        w: Float1D,
        c: int,
    ) -> float:
        proba = self.loss_.predict_proba(y_pred)
        p_c = proba[:, c]
        y_c = (y == c).astype(np.float64)
        numerator = np.sum(w * (y_c - p_c))

        denominator = np.sum(w * p_c * (1.0 - p_c))
        if denominator < 1e-10:
            return 0.0

        return numerator / denominator

    def _gamma_exponential(
        self, y: Float1D, y_pred: Float2D, w: Float1D, c: int
    ) -> float:
        y_one_hot = (y == c).astype(np.float64) * self.n_classes_ - 1.0
        margin = np.sum(y_pred, axis=1)
        w_exp = w * np.exp(-margin)

        numerator = np.sum(w_exp * (y_one_hot == 1.0))
        denominator = np.sum(w_exp * (y_one_hot == -1.0))

        if denominator < 1e-10:
            return 0.0

        return (self.n_classes_ - 1) / self.n_classes_ * np.log(numerator / denominator)
