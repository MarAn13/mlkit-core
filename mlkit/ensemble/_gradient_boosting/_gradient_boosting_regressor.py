from collections.abc import Callable
from typing import ClassVar, Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from mlkit.base import (
    BaseRegressor,
)
from mlkit.dummy import DummyRegressor
from mlkit.tree import DecisionTreeRegressor
from mlkit.utils._loss import _LOSSES
from mlkit.utils._ops import safe_divide, weighted_median
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int2D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval, _validate_params

from ._base import BaseGradientBoosting


class GradientBoostingRegressor(BaseRegressor, BaseGradientBoosting):
    r"""Gradient Boosting Regressor implementation.

    Args:
        loss: Loss function to be optimized.
            - `"squared_error"`: Refers to the squared error for regression
            - `"absolute_error"`: Refers to the absolute error of regression and is a robust loss function
            - `"huber"`: Is a combination of the two
        learning_rate: Learning rate shrinks the contribution of each tree by `learning_rate`. There is a trade-off between `learning_rate` and `n_estimators`. Values must be in the range `[0.0, inf)`.
        n_estimators: The number of boosting stages to perform. Gradient boosting is fairly robust to over-fitting so a large number usually results in better performance. Values must be in the range `[1, inf)`.
        subsample: The fraction of samples to be used for fitting the individual base learners. If smaller than `1.0` this results in Stochastic Gradient Boosting. `subsample` interacts with the parameter `n_estimators`. Choosing `subsample < 1.0` leads to a reduction of variance and an increase in bias. Values must be in the range `(0.0, 1.0]`.
        min_samples_split: The minimum number of samples required to split an internal node.
            - if `int`, values must be in the range `[2, inf)`
            - if `float`, values must be in the range `(0.0, 1.0]` and `min_samples_split` will be `ceil(min_samples_split * n_samples)`.
        min_samples_leaf: The minimum number of samples required to be at a leaf node. A split point at any depth will only be considered if it leaves at least min_samples_leaf training samples in each of the left and right branches. This may have the effect of smoothing the model, especially in regression.
            - if `int`, values must be in the range `[1, inf)`
            - if `float`, values must be in the range `(0.0, 1.0)` and `min_samples_leaf` will be `ceil(min_samples_leaf * n_samples)`
        min_weight_fraction_leaf: The minimum weighted fraction of the sum total of weights (of all the input samples) required to be at a leaf node. Samples have equal weight when `sample_weight` is not provided. Values must be in the range `[0.0, 0.5]`.
        max_depth: Maximum depth of the individual regressors. The maximum depth limits the number of nodes in the tree. Tune this parameter for best performance; the best value depends on the interaction of the input variables.
            - if `None`, then nodes are expanded until all leaves are pure or until all leaves contain less than `min_samples_split` samples
            - if `int`, values must be in the range `[1, inf)`
        min_impurity_decrease: A node will be split if this split induces a decrease of the impurity greater than or equal to this value. Values must be in the range `[0.0, inf)`.
            The weighted impurity decrease equation is the following:
            $$\frac{N_t}{N} \cdot (\text{impurity} - \frac{N_{t_R}}{N_t} \cdot \text{right\_impurity} - \frac{N_{t_L}}{N_t} \cdot \text{left\_impurity})$$
            where `N` is the total number of samples, `N_t` is the number of samples at the current node, `N_t_L` is the number of samples in the left child, and `N_t_R` is the number of samples in the right child.
            `N`, `N_t`, `N_t_R` and `N_t_L` all refer to the weighted sum, if `sample_weight` is passed.
        init: An estimator object that is used to compute the initial predictions. `init` has to provide `fit` and `predict`. If `"zero"`, the initial raw predictions are set to zero. By default a `DummyRegressor` is used, predicting either the average target value (for `loss="squared_error"`), or a quantile for the other losses.
        max_features: The number of features to consider when looking for the best split.
            - if `int`, values must be in the range `[1, inf)`
            - if `float`, values must be in the range `(0.0, 1.0]` and the features considered at each split will be `max(1, int(max_features * n_features_in_))`
            - if `"sqrt"`, then `max_features=sqrt(n_features)`
            - if `"log2"`, then `max_features=log2(n_features)`
            - if `None`, then `max_features=n_features`
        alpha: The alpha-quantile of the huber loss function. Only if `loss="huber"`. Values must be in the range `(0.0, 1.0)`.
        warm_start: When set to `True`, reuse the solution of the previous call to fit and add more estimators to the ensemble, otherwise, just erase the previous solution.
        validation_fraction: The proportion of training data to set aside as validation set for early stopping. Values must be in the range `(0.0, 1.0)`. Only used if `n_iter_no_change` is set to an integer.
        n_iter_no_change: `n_iter_no_change` is used to decide if early stopping will be used to terminate training when validation score is not improving. By default it is set to `None` to disable early stopping. If set to a number, it will set aside `validation_fraction` size of the training data as validation and terminate training when validation score is not improving in all of the previous `n_iter_no_change` numbers of iterations. Values must be in the range `[1, inf)`.
        tol: Tolerance for the early stopping. When the loss is not improving by at least `tol` for `n_iter_no_change` iterations (if set to a number), the training stops. Values must be in the range `[0.0, inf)`.
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.

    Attributes:
        n_estimators_: Effective number of estimators.
        estimators_: Collection of fitted trees grown at each boosting stage. Outer list length is `n_estimators_`; inner list length is `n_trees_per_iteration_`.
        max_features_: Effective number of max features.
        feature_importances_: The impurity-based feature importances. Has shape `(n_features,)`.
        n_trees_per_iteration_: The number of trees that are built at each iteration. For binary classifiers, this is always `1`.
        init_: Initial predictor that is initialized using `init`.
        loss_: Effective loss class that is initialized using `loss`.
        gamma_: Effective gamma function to apply to the leaf regions.
        train_score_: The i-th score `train_score_[i]` is the loss of the model at iteration `i` on the in-bag sample. If `subsample == 1` this is the loss on the training data.
        validation_score_: The i-th score `validation_score_[i]` is the loss of the model at iteration `i` on the validation data.
        oob_improvement_: The improvement in loss on the out-of-bag samples relative to the previous iteration. `oob_improvement_[0]` is the improvement in loss of the first stage over the `init` estimator. Only available if `subsample < 1.0`.
        oob_scores_: The full history of the loss values on the out-of-bag samples. Only available if `subsample < 1.0`.
        oob_score_: The last value of the loss on the out-of-bag samples. It is the same as `oob_scores_[-1]`. Only available if `subsample < 1.0`.
    """

    _parameter_constraints: ClassVar[dict] = {
        **BaseGradientBoosting._parameter_constraints,
        "loss": ("squared_error", "absolute_error", "huber"),
        "init": (BaseRegressor, "zero", None),
        "alpha": (Interval(float, 0.0, 1.0, "neither"),),
    }

    gamma_: Callable[[Float1D, Float1D, Float1D], float]
    init_: BaseRegressor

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
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            subsample=subsample,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            max_depth=max_depth,
            min_impurity_decrease=min_impurity_decrease,
            max_features=max_features,
            warm_start=warm_start,
            validation_fraction=validation_fraction,
            n_iter_no_change=n_iter_no_change,
            tol=tol,
            random_state=random_state,
            verbose=verbose,
        )

        self.loss = loss
        self.init = init
        self.alpha = alpha

    @_validate_params
    def fit(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        is_warm_start = self._is_fitted and self.warm_start
        if not is_warm_start:
            return super().fit(x, y, sample_weight)

        x_arr, y_arr, sw_arr = self._validate_data(x, y, sample_weight, reset=False)
        if sw_arr is None:
            sw_arr = np.ones(x_arr.shape[0], dtype=np.float64)

        self._fit(x_arr, y_arr, sw_arr)

        return self

    def _fit(self, x: Float2D, y: Float1D, sample_weight: Float1D) -> None:
        self.loss_ = _LOSSES[self.loss]()

        match self.loss:
            case "squared_error":
                self.gamma_ = self._gamma_squared_error
            case "absolute_error":
                self.gamma_ = self._gamma_absolute_error
            case "huber":
                self.gamma_ = self._gamma_huber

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

        self._fit_ensemble(x, y, sample_weight)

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

        gamma += float(safe_divide(np.sum(w_diff), denominator))
        return float(gamma)

    def _get_init_prediction(
        self,
        x: Float2D,
        y: Float1D | None = None,
        sample_weight: Float1D | None = None,
        fit: bool = True,
    ) -> Float1D:
        if fit:
            self.init_.fit(x, y, sample_weight)

        return self.init_.predict(x)

    def _get_warm_start_prediction(self, x: Float2D) -> Float1D:
        return self._predict(x)

    def _apply_gamma(
        self,
        weak_est: DecisionTreeRegressor,
        x_est: Float2D,
        y_est: Float1D,
        sample_weight_est: Float1D,
        raw_prediction_est: Float1D,
        tree_idx: int,
    ) -> None:
        node_ids = weak_est.apply(x_est)
        unique_ids = np.unique(node_ids)

        for node_id in unique_ids:
            mask = node_ids == node_id

            weak_est.tree_.node_value_[node_id] = self.gamma_(
                y_est[mask],
                raw_prediction_est[mask],
                sample_weight_est[mask],
            )

    def apply(self, x: ArrayLike) -> Int2D:
        """Return the index of the leaf that each sample is predicted as.

        Applies to the ensemble of trees.

        Returns:
            Node ids of shape `(n_samples, n_estimators)`.
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x)

        n_samples = x_arr.shape[0]
        ensemble_node_ids = np.empty((n_samples, self.n_estimators_), dtype=np.int64)

        for i in range(self.n_estimators_):
            tree_node_ids = self.estimators_[i][0].apply(x_arr)
            ensemble_node_ids[:, i] = tree_node_ids

        return ensemble_node_ids

    def _predict(self, x: Float2D) -> Float1D:
        preds = self.init_.predict(x)
        for i in range(self.n_estimators_):
            preds += self.learning_rate * self.estimators_[i][0].predict(x)

        return preds
