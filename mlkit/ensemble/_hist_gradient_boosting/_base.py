from abc import ABC, abstractmethod
from typing import ClassVar, Literal

import numpy as np
from tqdm.auto import tqdm

from mlkit.base import _EstimatorProtocol
from mlkit.dummy import DummyClassifier, DummyRegressor
from mlkit.tree._grower._grower_hist_tree import HistTreeGrower
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._loss import BaseLoss
from mlkit.preprocessing import Binner
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval


class BaseHistGradientBoosting(ABC, _EstimatorProtocol):
    """Abstract Histogram Gradient Boosting implementation.

    Args:
        learning_rate: The learning rate, also known as shrinkage. This is used as a multiplicative factor for the leaves values. Use `1` for no shrinkage.
        max_iter: The maximum number of iterations of the boosting process, i.e. the maximum number of trees.
        max_depth: The maximum depth of each tree. The depth of a tree is the number of edges to go from the root to the deepest leaf. Depth isn't constrained by default.
        min_samples_leaf: The minimum number of samples per leaf. For small datasets with less than a few hundred samples, it is recommended to lower this value since only very shallow trees would be built.
        l2_regularization: The L2 regularization parameter penalizing leaves with small hessians. Use `0` for no regularization.
        max_features: Proportion of randomly chosen features in each and every node split. This is a form of regularization, smaller values make the trees weaker learners and might prevent overfitting.
        max_bins: The maximum number of bins to use for non-missing values. Before training, each feature of the input array `x` is binned into integer-valued bins, which allows for a much faster training stage. Features with a small number of unique values may use less than `max_bins` bins.
        warm_start: When set to `True`, reuse the solution of the previous call to `fit` and add more estimators to the ensemble. For results to be valid, the estimator should be re-trained on the same data only.
        early_stopping:
            - if `"auto"`, early stopping is enabled if the sample size is larger than `10000` or if `x_val` and `y_val` are passed to `fit`
            - if `True`, early stopping is enabled
            - if `False`, early stopping is disabled
        validation_fraction: Proportion (or absolute size) of training data to set aside as validation data for early stopping. If `None`, early stopping is done on the training data. The value is ignored if either early stopping is not performed, e.g. `early_stopping=False`, or if `x_val` and `y_val` are passed to `fit`.
        n_iter_no_change: Used to determine when to "early stop". The fitting process is stopped when none of the last `n_iter_no_change` scores are better than the `n_iter_no_change - 1` -th-to-last one, up to some tolerance. Only used if early stopping is performed.
        tol: The absolute tolerance to use when comparing scores during early stopping. The higher the tolerance, the more likely we are to early stop: higher tolerance means that it will be harder for subsequent iterations to be considered an improvement upon the reference score.
        verbose: Verbosity level.
        random_state: Controls the randomness of the estimator.

    Attributes:
        estimators_: Collection of fitted ensemble trees. Outer list has length `n_iter_`; inner list has length `n_trees_per_iteration_`.
        loss_: Effective loss class.
        init_: Initial predictor.
        binner_: Binner instance that cuts continuous data into multiple distinct buckets or intervals.
        n_iter_: Number of iterations of the boosting process.
        n_trees_per_iteration_: The number of tree that are built at each iteration.
        do_early_stopping_: Indicates whether early stopping is used during training.
        train_score_: The scores at each iteration on the training data. The first entry is the score of the ensemble before the first iteration. Empty if no early stopping.
        validation_score_: The scores at each iteration on the validation data. The first entry is the score of the ensemble before the first iteration. Empty if no early stopping or `validation_fraction` is `None`.
    """

    _parameter_constraints: ClassVar[dict] = {
        "learning_rate": (Interval(float, 0.0, None, "neither"),),
        "max_iter": (Interval(int, 1, None, "left"),),
        "max_depth": (Interval(int, 1, None, "left"), None),
        "min_samples_leaf": (Interval(int, 1, None, "left"),),
        "l2_regularization": (Interval(float, 0.0, None, "left"),),
        "max_features": (Interval(float, 0.0, 1.0, "right"),),
        "max_bins": (Interval(int, 1, 255, "both"),),
        "warm_start": (bool,),
        "early_stopping": ("auto", bool),
        "validation_fraction": (
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "neither"),
            None,
        ),
        "n_iter_no_change": (Interval(int, 1, None, "left"),),
        "tol": (Interval(float, 0.0, None, "left"),),
        "random_state": (RandomStateType,),
        "verbose": (VerboseType,),
    }

    estimators_: list[list[HistTreeGrower]]
    loss_: BaseLoss
    init_: DummyRegressor | DummyClassifier
    binner_: Binner
    n_iter_: int
    n_trees_per_iteration_: int
    do_early_stopping_: bool
    train_score_: list[float]
    validation_score_: list[float]

    def __init__(
        self,
        learning_rate: float,
        max_iter: int,
        max_depth: int | None,
        min_samples_leaf: int,
        l2_regularization: float,
        max_features: float,
        max_bins: int,
        warm_start: bool,
        early_stopping: Literal["auto"] | bool,
        validation_fraction: int | float | None,
        n_iter_no_change: int,
        tol: float,
        random_state: RandomStateType,
        verbose: VerboseType,
    ) -> None:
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

    def _init_parameters(self, x: Float2D, x_val: Float2D | None) -> None:
        """Initialize shared parameters."""
        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
            is_warm_start = self._is_fitted and self.warm_start
            if is_warm_start and self.n_iter_ >= self.max_iter:
                scope_logger.warning(
                    f"The number of currently fitted estimators ({self.n_iter_}) is equal or exceeds the specified 'max_iter' ({self.max_iter}). Skip training..."
                )
                return

            n_samples = x.shape[0]

            match self.early_stopping:
                case "auto":
                    self.do_early_stopping_ = n_samples > 10000 or x_val is not None
                case bool():
                    self.do_early_stopping_ = self.early_stopping

    def _fit_ensemble(
        self,
        x: Float2D,
        y: Float1D | Int1D,
        sample_weight: Float1D,
        x_val: Float2D | None,
        y_val: Float1D | Int1D | None,
        sample_weight_val: Float1D | None,
    ) -> None:
        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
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
                            val_n_samples = max(
                                1, int(self.validation_fraction * n_samples)
                            )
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

            self.binner_ = Binner(self.max_bins, method="quantile")
            self.binner_.fit(x_train)
            n_bins = max(self.binner_.n_bins_per_feature_)
            x_train_binned = self.binner_.transform(x_train)
            x_val_binned = self.binner_.transform(x_val)

            MAX_TRAIN_COST_SAMPLES = 10000

            is_warm_start = self._is_fitted and self.warm_start

            if not is_warm_start:
                self.n_iter_ = 0
                self.estimators_ = []

                raw_prediction_train = self._get_init_prediction(
                    x_train, y_train, sample_weight_train, fit=True
                )

                # squueze in regression or binary classification case
                if self.n_trees_per_iteration_ == 1 and raw_prediction_train.ndim == 2:
                    raw_prediction_train = raw_prediction_train[:, 1]

                # convert to link space
                # ensure training stability and scale correctness
                raw_prediction_train = self.loss_.link.link(raw_prediction_train)

                if self.do_early_stopping_:
                    raw_prediction_val = self._get_init_prediction(x_val, fit=False)

                    # squeeze in regression or binary classification case
                    if (
                        self.n_trees_per_iteration_ == 1
                        and raw_prediction_val.ndim == 2
                    ):
                        raw_prediction_val = raw_prediction_val[:, 1]

                    # convert to link space
                    # ensure training stability and scale correctness
                    raw_prediction_val = self.loss_.link.link(raw_prediction_val)
                    cost_val = self.loss_(y_val, raw_prediction_val, sample_weight_val)

                cost_train_indices = self._rng.choice(
                    np.arange(y_train.size),
                    replace=False,
                    size=min(y_train.size, MAX_TRAIN_COST_SAMPLES),
                )
                cost_train = self.loss_(
                    y_train[cost_train_indices],
                    raw_prediction_train[cost_train_indices],
                    sample_weight_train[cost_train_indices],
                )
                self.train_score_ = [cost_train]
            else:
                raw_prediction_train = self._predict(x_train)

                if self.do_early_stopping_:
                    raw_prediction_val = self._predict(x_val)

            if not self.do_early_stopping_ or self.validation_fraction is None:
                self.validation_score_ = []
            else:
                self.validation_score_ = [cost_val]

            if self.do_early_stopping_ and is_warm_start:
                best_cost_iter = np.argmin(self.validation_score_)
                best_cost = self.validation_score_[best_cost_iter]
                n_iter_no_change = len(self.validation_score_) - 1 - best_cost_iter

            elif self.do_early_stopping_:
                best_cost = self.loss_(y_val, raw_prediction_val, sample_weight_val)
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
                grad, hessian = self.loss_.gradient_hessian(
                    y_train, raw_prediction_train
                )

                trees = []
                for tree_idx in range(self.n_trees_per_iteration_):
                    weak_est = HistTreeGrower(
                        max_depth=self.max_depth,
                        max_features=self.max_features,
                        min_samples_leaf=self.min_samples_leaf,
                        l2_regularization=self.l2_regularization,
                        n_bins=n_bins,
                        rng=self._rng,
                        verbose=VerboseLevel.SILENT,
                    )

                    if self.n_trees_per_iteration_ == 1:
                        g, h = grad, hessian
                    else:
                        g, h = grad[:, tree_idx], hessian[:, tree_idx]

                    weak_est.grow(
                        x_binned=x_train_binned,
                        grad=g,
                        hessian=h,
                        sample_weight=sample_weight_train,
                    )

                    x_node_id, _ = weak_est.traverse(x_train_binned)
                    est_preds_train = np.array(
                        [weak_est.node_value_[node_id] for node_id in x_node_id],
                        dtype=np.float64,
                    )

                    if self.n_trees_per_iteration_ == 1:
                        raw_prediction_train += self.learning_rate * est_preds_train
                    else:
                        raw_prediction_train[:, tree_idx] += (
                            self.learning_rate * est_preds_train
                        )

                    trees.append(weak_est)

                    if self.do_early_stopping_:
                        x_node_id, _ = weak_est.traverse(x_val_binned)
                        est_preds_val = np.array(
                            [weak_est.node_value_[node_id] for node_id in x_node_id],
                            dtype=np.float64,
                        )

                        if self.n_trees_per_iteration_ == 1:
                            raw_prediction_val += self.learning_rate * est_preds_val
                        else:
                            raw_prediction_val[:, tree_idx] += (
                                self.learning_rate * est_preds_val
                            )

                self.estimators_.append(trees)
                self.n_iter_ += 1

                pbar.update(1)

                # debug
                if i % 10 == 0:
                    scope_logger.debug(
                        f"Stage: {i} | Loss: {self.loss_(y_train, raw_prediction_train, sample_weight_train):.7f}"
                    )

                # stopping criterion
                if self.do_early_stopping_:
                    cost_train_indices = self._rng.choice(
                        np.arange(y_train.size),
                        replace=False,
                        size=min(y_train.size, MAX_TRAIN_COST_SAMPLES),
                    )

                    if raw_prediction_train.ndim == 1:
                        sub_raw_prediction_train = raw_prediction_train[
                            cost_train_indices
                        ]
                    else:
                        sub_raw_prediction_train = raw_prediction_train[
                            cost_train_indices, :
                        ]

                    cost_train = self.loss_(
                        y_train[cost_train_indices],
                        sub_raw_prediction_train,
                        sample_weight_train[cost_train_indices],
                    )
                    self.train_score_.append(cost_train)

                    cost_val = self.loss_(y_val, raw_prediction_val, sample_weight_val)

                    if self.validation_fraction is not None:
                        self.validation_score_.append(cost_val)

                    if cost_val + self.tol < best_cost:
                        best_cost = cost_val
                        n_iter_no_change = 0
                    else:
                        n_iter_no_change += 1

                    if n_iter_no_change == self.n_iter_no_change:
                        scope_logger.warning(
                            f"Stopping criterion reached. Loss failed to improve for {self.n_iter_no_change} iterations. Terminating boosting..."
                        )
                        break

            pbar.close()

    @abstractmethod
    def _get_init_prediction(
        self,
        x: Float2D,
        y: Float1D | Int1D | None = None,
        sample_weight: Float1D | None = None,
        fit: bool = True,
    ) -> Float1D | Float2D: ...

    @abstractmethod
    def _predict(self, x: Float2D) -> Float1D | Int1D: ...
