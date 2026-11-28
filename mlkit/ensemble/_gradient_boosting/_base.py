from abc import ABC, abstractmethod
from typing import ClassVar, Literal

import numpy as np
from numpy.typing import ArrayLike
from tqdm.auto import tqdm

from mlkit.base import BaseClassifier, BaseRegressor, _EstimatorProtocol
from mlkit.tree import DecisionTreeRegressor
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._loss import BaseLoss
from mlkit.utils._ops import safe_divide
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    Int2D,
    Int3D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval


class BaseGradientBoosting(ABC, _EstimatorProtocol):
    r"""Abstract Gradient Boosting implementation.

    Args:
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
        max_features: The number of features to consider when looking for the best split.
            - if `int`, values must be in the range `[1, inf)`
            - if `float`, values must be in the range `(0.0, 1.0]` and the features considered at each split will be `max(1, int(max_features * n_features_in_))`
            - if `"sqrt"`, then `max_features=sqrt(n_features)`
            - if `"log2"`, then `max_features=log2(n_features)`
            - if `None`, then `max_features=n_features`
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
        train_score_: The i-th score `train_score_[i]` is the loss of the model at iteration `i` on the in-bag sample. If `subsample == 1` this is the loss on the training data.
        validation_score_: The i-th score `validation_score_[i]` is the loss of the model at iteration `i` on the validation data.
        oob_improvement_: The improvement in loss on the out-of-bag samples relative to the previous iteration. `oob_improvement_[0]` is the improvement in loss of the first stage over the `init` estimator. Only available if `subsample < 1.0`.
        oob_scores_: The full history of the loss values on the out-of-bag samples. Only available if `subsample < 1.0`.
        oob_score_: The last value of the loss on the out-of-bag samples. It is the same as `oob_scores_[-1]`. Only available if `subsample < 1.0`.
    """

    _parameter_constraints: ClassVar[dict] = {
        "learning_rate": (Interval(float, 0.0, None, "neither"),),
        "n_estimators": (Interval(int, 1, None, "left"),),
        "subsample": (Interval(float, 0.0, 1.0, "right"),),
        "min_samples_split": (
            Interval(int, 2, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ),
        "min_samples_leaf": (
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ),
        "min_weight_fraction_leaf": (Interval(float, 0.0, 0.5, "both"),),
        "max_depth": (Interval(int, 1, None, "left"), None),
        "min_impurity_decrease": (Interval(float, 0.0, None, "left"),),
        "max_features": (
            "sqrt",
            "log2",
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
            None,
        ),
        "warm_start": (bool,),
        "validation_fraction": (Interval(float, 0.0, 1.0, "neither"),),
        "n_iter_no_change": (Interval(int, 1, None, "left"), None),
        "tol": (Interval(float, 0.0, None, "left"),),
        "random_state": (RandomStateType,),
        "verbose": (VerboseType,),
    }

    n_estimators_: int
    estimators_: list[list[DecisionTreeRegressor]]
    max_features_: int
    feature_importances_: Float1D
    n_trees_per_iteration_: int
    init_: BaseRegressor | BaseClassifier
    loss_: BaseLoss
    train_score_: list[float]
    validation_score_: list[float]
    oob_improvement_: list[float]
    oob_scores_: list[float]
    oob_score_: float

    def __init__(
        self,
        learning_rate: float,
        n_estimators: int,
        subsample: float,
        min_samples_split: int | float,
        min_samples_leaf: int | float,
        min_weight_fraction_leaf: float,
        max_depth: int | None,
        min_impurity_decrease: float,
        max_features: Literal["sqrt", "log2"] | int | float | None,
        warm_start: bool,
        validation_fraction: float,
        n_iter_no_change: int | None,
        tol: float,
        random_state: RandomStateType,
        verbose: VerboseType,
    ) -> None:
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_depth = max_depth
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.warm_start = warm_start
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.random_state = random_state
        self.verbose = verbose

    def _fit_ensemble(
        self, x: Float2D, y: Int1D | Float1D, sample_weight: Float1D
    ) -> None:
        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
            is_warm_start = self._is_fitted and self.warm_start

            if is_warm_start and self.n_estimators_ >= self.n_estimators:
                scope_logger.warning(
                    f"The number of currently fitted estimators ({self.n_estimators_}) is equal or exceeds the specified 'n_estimators' ({self.n_estimators}). Skip training..."
                )
                return

            n_samples, n_features = x.shape
            indices = np.arange(n_samples)

            do_early_stopping = self.n_iter_no_change is not None
            do_oob = self.subsample < 1.0

            if do_early_stopping:
                val_n_samples = int(self.validation_fraction * n_samples)
                train_n_samples = n_samples - val_n_samples

                if val_n_samples < 1 or train_n_samples < 2:
                    raise ValueError(
                        f"validation_fraction={self.validation_fraction} is too small or too large for {n_samples} samples"
                    )

                self._rng.shuffle(indices)
                val_indices = indices[:val_n_samples]
                train_indices = indices[val_n_samples:]
            else:
                train_n_samples = n_samples
                train_indices = indices
                val_n_samples = 0
                val_indices = []

            x_train, y_train, sample_weight_train = (
                x[train_indices],
                y[train_indices],
                sample_weight[train_indices],
            )
            x_val, y_val, sample_weight_val = (
                x[val_indices],
                y[val_indices],
                sample_weight[val_indices],
            )

            if not is_warm_start:
                self.n_estimators_ = 0
                self.estimators_ = []

                raw_prediction_train = self._get_init_prediction(
                    x_train,
                    y_train,
                    sample_weight_train,
                    fit=True,
                )

                # squeeze in binary classification case
                if self.n_trees_per_iteration_ == 1 and raw_prediction_train.ndim == 2:
                    raw_prediction_train = raw_prediction_train[:, 1]

                # convert to link space
                # ensure training stability and scale correctness
                raw_prediction_train = self.loss_.link.link(raw_prediction_train)

                if do_early_stopping:
                    raw_prediction_val = self._get_init_prediction(x_val, fit=False)

                    # squeeze in binary classification case
                    if (
                        self.n_trees_per_iteration_ == 1
                        and raw_prediction_val.ndim == 2
                    ):
                        raw_prediction_val = raw_prediction_val[:, 1]

                    # convert to link space
                    # ensure training stability and scale correctness
                    raw_prediction_val = self.loss_.link.link(raw_prediction_val)

                    self.validation_score_ = []

                self.train_score_ = []

                if do_oob:
                    self.oob_scores_ = []
                    self.oob_improvement_ = []

            else:
                raw_prediction_train = self._get_warm_start_prediction(x_train)

                if do_early_stopping:
                    raw_prediction_val = self._get_warm_start_prediction(x_val)

            if do_early_stopping and is_warm_start:
                best_cost_iter = np.argmin(self.validation_score_)
                best_cost = self.validation_score_[best_cost_iter]
                n_iter_no_change = len(self.validation_score_) - 1 - best_cost_iter

            elif do_early_stopping:
                best_cost = self.loss_(y_val, raw_prediction_val, sample_weight_val)
                n_iter_no_change = 0

            else:
                best_cost = np.inf
                n_iter_no_change = 0

            pbar = tqdm(
                desc="Training regressors...",
                total=self.n_estimators,
                mininterval=0.5,
                disable=self.verbose == VerboseLevel.SILENT,
            )

            start_idx = self.n_estimators_
            for _ in range(start_idx, self.n_estimators):
                if do_oob:
                    cur_n_samples = max(1, int(self.subsample * train_n_samples))
                    positions = self._rng.permutation(train_n_samples)

                    # index inside train split
                    cur_pos = positions[:cur_n_samples]
                    oob_pos = positions[cur_n_samples:]
                else:
                    cur_pos = np.arange(train_n_samples)
                    oob_pos = None

                x_est, y_est, sample_weight_est, raw_prediction_est = (
                    x_train[cur_pos],
                    y_train[cur_pos],
                    sample_weight_train[cur_pos],
                    raw_prediction_train[cur_pos],
                )

                # compute anti-gradients
                r = -self.loss_.gradient(y_est, raw_prediction_est)

                # add dimension in case of regression or binary classification
                # for generalization
                if r.ndim == 1:
                    r = r[:, np.newaxis]

                trees = []
                for tree_idx in range(self.n_trees_per_iteration_):
                    weak_est = DecisionTreeRegressor(
                        min_samples_leaf=self.min_samples_leaf,
                        min_samples_split=self.min_samples_split,
                        min_weight_fraction_leaf=self.min_weight_fraction_leaf,
                        max_depth=self.max_depth,
                        min_impurity_decrease=self.min_impurity_decrease,
                        max_features=self.max_features,
                        verbose=VerboseLevel.SILENT,
                    )
                    weak_est.fit(x_est, r[:, tree_idx], sample_weight=sample_weight_est)

                    self._apply_gamma(
                        weak_est=weak_est,
                        x_est=x_est,
                        y_est=y_est,
                        sample_weight_est=sample_weight_est,
                        raw_prediction_est=raw_prediction_est,
                        tree_idx=tree_idx,
                    )

                    trees.append(weak_est)

                if do_oob:
                    cost_oob_before = self.loss_(
                        y_train[oob_pos],
                        raw_prediction_train[oob_pos],
                        sample_weight_train[oob_pos],
                    )

                    stage_oob_pred = np.stack(
                        [tree.predict(x_train[oob_pos]) for tree in trees],
                        axis=1,
                    )

                    if stage_oob_pred.shape[1] == 1:
                        stage_oob_pred = stage_oob_pred.squeeze(1)

                    cost_oob_after = self.loss_(
                        y_train[oob_pos],
                        raw_prediction_train[oob_pos]
                        + self.learning_rate * stage_oob_pred,
                        sample_weight_train[oob_pos],
                    )

                    self.oob_scores_.append(cost_oob_after)
                    self.oob_improvement_.append(cost_oob_before - cost_oob_after)

                stage_train_pred = np.stack(
                    [tree.predict(x_train) for tree in trees], axis=1
                )

                # squeeze in case of regression or binary classification
                if stage_train_pred.shape[1] == 1:
                    stage_train_pred = stage_train_pred.squeeze(1)

                raw_prediction_train += self.learning_rate * stage_train_pred

                self.train_score_.append(
                    self.loss_(y_train, raw_prediction_train, sample_weight_train)
                )

                self.n_estimators_ += 1
                self.estimators_.append(trees)

                pbar.update(1)

                # stopping criterion
                if do_early_stopping:
                    stage_val_pred = np.stack(
                        [tree.predict(x_val) for tree in trees],
                        axis=1,
                    )

                    # squeeze in case of regression or binary classification
                    if stage_val_pred.shape[1] == 1:
                        stage_val_pred = stage_val_pred.squeeze(1)

                    raw_prediction_val += self.learning_rate * stage_val_pred

                    cost_val = self.loss_(y_val, raw_prediction_val, sample_weight_val)
                    self.validation_score_.append(cost_val)

                    if cost_val + self.tol < best_cost:
                        best_cost = cost_val
                        n_iter_no_change = 0
                    else:
                        n_iter_no_change += 1

                    if n_iter_no_change == self.n_iter_no_change:
                        scope_logger.warning(
                            f"Stopping criterion reached. Loss failed to improve for {self.n_iter_no_change} iterations. Stopping the training..."
                        )
                        break

            pbar.close()

            self.feature_importances_ = np.zeros(n_features, dtype=np.float64)
            for trees in self.estimators_:
                for weak_est in trees:
                    self.feature_importances_ += weak_est.feature_importances_

            self.feature_importances_[:] = safe_divide(
                self.feature_importances_, self.feature_importances_.sum()
            )

            # get inferred max_features_ from any one of the trees
            self.max_features_ = self.estimators_[0][0].max_features_

            if do_oob:
                self.oob_score_ = self.oob_improvement_[-1]

    @abstractmethod
    def _get_init_prediction(
        self,
        x: Float2D,
        y: Float1D | Int1D | None = None,
        sample_weight: Float1D | None = None,
        fit: bool = True,
    ) -> Float1D | Float2D: ...

    @abstractmethod
    def _get_warm_start_prediction(self, x: Float2D) -> Float1D | Float2D: ...

    @abstractmethod
    def _apply_gamma(
        self,
        weak_est: DecisionTreeRegressor,
        x_est: Float2D,
        y_est: Float1D | Int1D,
        sample_weight_est: Float1D,
        raw_prediction_est: Float1D | Float2D,
        tree_idx: int,
    ) -> None: ...

    @abstractmethod
    def apply(self, x: ArrayLike) -> Int2D | Int3D: ...
