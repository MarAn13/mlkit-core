import warnings

import numpy as np
from tqdm.auto import tqdm

from mlkit.base import BaseClassifier, BaseRegressor
from mlkit.tree import DecisionTreeRegressor
from mlkit.tree._grower import HistTreeGrower
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._ops import Binarizer
from mlkit.utils._typing import (
    Features,
    Int2D,
    Int3D,
    Literal,
    NonNegativeFloat,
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
from mlkit.utils._validation import Interval


class BaseGradientBoosting:
    """Abstract Gradient Boosting interface."""

    _parameter_constraints = {
        "learning_rate": [
            Interval(float, 0.0, None, "neither"),
        ],
        "n_estimators": [Interval(int, 1, None, "left")],
        "subsample": [Interval(float, 0.0, 1.0, "right")],
        "min_samples_split": [
            Interval(int, 2, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ],
        "min_samples_leaf": [
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ],
        "min_weight_fraction_leaf": [Interval(float, 0.0, 0.5, "both")],
        "max_depth": [Interval(int, 1, None, "left"), None],
        "min_impurity_decrease": [Interval(float, 0.0, None, "left")],
        "max_features": [
            "sqrt",
            "log2",
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
            None,
        ],
        "alpha": [Interval(float, 0.0, 1.0, "neither")],
        "warm_start": [bool],
        "validation_fraction": [Interval(float, 0.0, 1.0, "neither")],
        "n_iter_no_change": [Interval(int, 1, None, "left"), None],
        "tol": [Interval(float, 0.0, None, "left")],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        loss: Literal[
            "squared_error", "absolute_error", "huber", "log_loss", "exponential"
        ],
        learning_rate: PositiveFloat,
        n_estimators: PositiveInt,
        subsample: PositiveFloat,
        min_samples_split: PositiveInt | PositiveFloat,
        min_samples_leaf: PositiveInt | PositiveFloat,
        min_weight_fraction_leaf: NonNegativeFloat,
        max_depth: PositiveInt | None,
        min_impurity_decrease: NonNegativeFloat,
        init: BaseRegressor | BaseClassifier | Literal["zero"] | None,
        max_features: Literal["sqrt", "log2"] | PositiveInt | PositiveFloat | None,
        alpha: PositiveFloat,
        warm_start: bool,
        validation_fraction: PositiveFloat,
        n_iter_no_change: PositiveInt | None,
        tol: NonNegativeFloat,
    ):
        self._is_classification = None
        # internal
        self._validation_score_ = None
        # internally created
        self.loss_ = None
        self.gamma_fn_ = None
        self.n_estimators_ = None
        self.n_trees_per_iteration_ = None
        self.feature_importances_ = None
        self.oob_improvement_ = None
        self.oob_scores_ = None
        self.oob_score_ = None
        self.train_score_ = None
        self.init_ = None
        self.estimators_ = None
        self.n_features_in_ = None
        self.max_features_ = None

        # ui
        self.loss = loss
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_depth = max_depth
        self.min_impurity_decrease = min_impurity_decrease
        self.init = init
        self.max_features = max_features
        self.alpha = alpha
        self.warm_start = warm_start
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol

    def apply(self, x: Features) -> Int2D | Int3D:
        """
        Return the index of the leaf that each sample is predicted as.
        Applies to the ensemble of trees.

        Returns:
            Node ids; shape (n_samples, n_estimators, n_classes) with n_classes=1 in binary case or (n_samples, n_estimators) in regression case
        """
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        n_samples = x.shape[0]
        x_node_ids = np.empty(
            (n_samples, self.n_estimators_, self.n_trees_per_iteration_), dtype=np.int64
        )
        for i in range(self.n_estimators_):
            for tree_idx in range(self.n_trees_per_iteration_):
                x_node_id = self.estimators_[i][tree_idx].apply(x)
                x_node_ids[:, i, tree_idx] = x_node_id

        # squeeze in case of regression
        if not self._is_classification:
            x_node_ids = x_node_ids.squeeze(-1)

        return x_node_ids

    def _fit(
        self,
        x: Features,
        y: TargetLabels | TargetValues,
        sample_weight: Samples1D | None,
    ) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            if sample_weight is None:
                sample_weight = np.ones(x.shape[0], dtype=np.float64)

            if self.warm_start:
                if self.n_estimators_ is None:
                    msg = "Fitting with warm_start=True but the number of currently fitted estimators is zero. Training a new model from scratch."
                    warnings.warn(msg)
                elif self.n_estimators_ >= self.n_estimators:
                    msg = f"The number of currently fitted estimators ({self.n_estimators_}) is equal or exceeds the specified n_estimators ({self.n_estimators}). Training skipped."
                    warnings.warn(msg)

            self._fit_ensemble(x, y, sample_weight)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

    def _fit_ensemble(
        self, x: Features, y: TargetLabels | TargetValues, sample_weight: Samples1D
    ) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_samples, n_features = x.shape

            is_classification = getattr(self, "_estimator_type", None)
            if is_classification is None:
                raise RuntimeError("Incorrect estimator type provided.")
            else:
                self._is_classification = is_classification == "classifier"

            indices = np.arange(n_samples)
            if self.n_iter_no_change is not None:
                val_n_samples = int(self.validation_fraction * n_samples)
                train_n_samples = n_samples - val_n_samples
                self._rng.shuffle(indices)
                val_indices = indices[:val_n_samples]
                train_indices = indices[val_n_samples:]
            else:
                val_n_samples = 0
                train_n_samples = n_samples
                train_indices = indices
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

            if not self.warm_start or self.estimators_ is None:
                self.estimators_ = []
                self.n_estimators_ = 0
                y_pred_train = self._get_init_prediction(
                    x_train,
                    y_train,
                    sample_weight_train,
                    fit=True,
                )

                if self.n_trees_per_iteration_ == 1 and y_pred_train.ndim == 2:
                    y_pred_train = y_pred_train[:, 1]

                # convert to link space
                # ensure training stability and scale correctness
                y_pred_train = self.loss_.link.link(y_pred_train)

                if self.n_iter_no_change is not None:
                    y_pred_val = self._get_init_prediction(x_val, fit=False)
                    if self.n_trees_per_iteration_ == 1 and y_pred_val.ndim == 2:
                        y_pred_val = y_pred_val[:, 1]

                    # convert to link space
                    # ensure training stability and scale correctness
                    y_pred_val = self.loss_.link.link(y_pred_val)

                self.oob_scores_ = []
                self.oob_improvement_ = []
                self.train_score_ = []
                self._validation_score_ = []
            else:
                y_pred_train = (
                    self._decision_function(x_train)
                    if self._is_classification
                    else self._predict(x_train)
                )
                if self.n_iter_no_change is not None:
                    y_pred_val = (
                        self._decision_function(x_val)
                        if self._is_classification
                        else self._predict(x_val)
                    )

            self.oob_scores_ = self.oob_scores_.tolist() if self.oob_scores_ else []
            self.oob_improvement_ = (
                self.oob_improvement_.tolist() if self.oob_improvement_ else []
            )
            self.train_score_ = self.train_score_.tolist() if self.train_score_ else []
            self._validation_score_ = (
                self._validation_score_ if self._validation_score_ else []
            )

            if self.n_iter_no_change is not None and self.warm_start:
                # check for empty history
                if self._validation_score_:
                    best_cost_iter = np.argmin(self._validation_score_)
                    best_cost = self._validation_score_[best_cost_iter]
                    n_iter_no_change = len(self._validation_score_) - 1 - best_cost_iter
                else:
                    best_cost = np.inf
                    n_iter_no_change = 0
            elif self.n_iter_no_change is not None:
                best_cost = self.loss_(y_val, y_pred_val, sample_weight_val)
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
                if self.subsample < 1.0:
                    cur_n_samples = int(self.subsample * train_n_samples)
                    positions = self._rng.permutation(train_n_samples)

                    # index inside train split
                    cur_pos = positions[:cur_n_samples]
                    oob_pos = positions[cur_n_samples:]
                else:
                    cur_pos = np.arange(train_n_samples)
                    oob_pos = None

                _x, _y, _weight, _y_pred = (
                    x_train[cur_pos],
                    y_train[cur_pos],
                    sample_weight_train[cur_pos],
                    y_pred_train[cur_pos],
                )
                r = -self.loss_.gradient(_y, _y_pred)
                if r.ndim == 1:
                    r = r[:, np.newaxis]

                trees = []
                for tree_idx in range(self.n_trees_per_iteration_):
                    weak_ = DecisionTreeRegressor(
                        min_samples_leaf=self.min_samples_leaf,
                        min_samples_split=self.min_samples_split,
                        min_weight_fraction_leaf=self.min_weight_fraction_leaf,
                        max_depth=self.max_depth,
                        min_impurity_decrease=self.min_impurity_decrease,
                        max_features=self.max_features,
                        verbose=VerboseLevel.SILENT,
                    )
                    weak_.fit(_x, r[:, tree_idx], sample_weight=_weight)
                    node_ids = weak_.apply(_x)
                    unique_ids = np.unique(node_ids)

                    for node_id in unique_ids:
                        mask = node_ids == node_id
                        if self._is_classification:
                            class_idx = 1 if self.n_classes_ == 2 else tree_idx
                            weak_.tree_.value[node_id] = self.gamma_fn_(
                                _y[mask], _y_pred[mask], _weight[mask], class_idx
                            )
                        else:
                            weak_.tree_.value[node_id] = self.gamma_fn_(
                                _y[mask], _y_pred[mask], _weight[mask]
                            )

                    trees.append(weak_)

                # oob
                if oob_pos is not None:
                    cost_oob_before = self.loss_(
                        y_train[oob_pos],
                        y_pred_train[oob_pos],
                        sample_weight_train[oob_pos],
                    )

                    weak_oob_pred = np.stack(
                        [tree.predict(x_train[oob_pos]) for tree in trees],
                        axis=1,
                    )

                    if weak_oob_pred.shape[1] == 1:
                        weak_oob_pred = weak_oob_pred.squeeze(1)

                    cost_oob_after = self.loss_(
                        y_train[oob_pos],
                        y_pred_train[oob_pos] + self.learning_rate * weak_oob_pred,
                        sample_weight_train[oob_pos],
                    )

                    self.oob_scores_.append(cost_oob_after)
                    self.oob_improvement_.append(cost_oob_before - cost_oob_after)

                weak_train_pred = np.stack(
                    [tree.predict(x_train) for tree in trees], axis=1
                )
                self.estimators_.append(trees)

                if weak_train_pred.shape[1] == 1:
                    weak_train_pred = weak_train_pred.squeeze(1)

                y_pred_train += self.learning_rate * weak_train_pred

                self.n_estimators_ += 1
                pbar.update(1)

                self.train_score_.append(
                    self.loss_(y_train, y_pred_train, sample_weight_train)
                )

                # stopping criterion
                if self.n_iter_no_change is not None:
                    weak_val_pred = np.stack(
                        [tree.predict(x_val) for tree in trees],
                        axis=1,
                    )

                    if weak_val_pred.shape[1] == 1:
                        weak_val_pred = weak_val_pred.squeeze(1)

                    y_pred_val += self.learning_rate * weak_val_pred
                    cost_val = self.loss_(y_val, y_pred_val, sample_weight_val)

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
            self.feature_importances_ = np.zeros(n_features)

            if self.estimators_:
                for trees in self.estimators_:
                    for weak in trees:
                        self.feature_importances_ += weak.feature_importances_

                self.max_features_ = self.estimators_[-1][0].max_features_

                total_importance = self.feature_importances_.sum()
                if total_importance > 0.0:
                    self.feature_importances_ /= total_importance

            self.train_score_ = np.array(self.train_score_)
            if self.subsample < 1.0:
                self.oob_scores_ = np.array(self.oob_scores_)
                self.oob_improvement_ = np.array(self.oob_improvement_)
                self.oob_score_ = self.oob_improvement_[-1]

    def _get_init_prediction(
        self,
        x: Features,
        y: TargetValues | TargetLabels | None = None,
        sample_weight: Samples1D | None = None,
        fit: bool = True,
    ) -> TargetValues | Probs2D:
        if fit:
            self.init_.fit(x, y, sample_weight)

        if self._is_classification:
            y_pred = self.init_.predict_proba(x)
        else:
            y_pred = self.init_.predict(x)

        return y_pred


class BaseHistGradientBoosting:
    """Abstract  Histogram Gradient Boosting interface."""

    _parameter_constraints = {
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
        loss: Literal["squared_error", "absolute_error", "gamma", "poisson"],
        learning_rate: PositiveFloat,
        max_iter: PositiveInt,
        max_depth: PositiveInt | None,
        min_samples_leaf: PositiveInt | PositiveFloat,
        l2_regularization: NonNegativeFloat,
        max_features: PositiveFloat,
        max_bins: PositiveInt,
        warm_start: bool,
        early_stopping: Literal["auto"] | bool,
        validation_fraction: PositiveInt | PositiveFloat | None,
        n_iter_no_change: PositiveInt,
        tol: NonNegativeFloat,
        random_state: RandomStateType,
        verbose: VerboseType,
    ):
        self._is_classification = None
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

    def _fit(
        self,
        x: Features,
        y: TargetValues,
        sample_weight: Samples1D | None,
        *,
        x_val: Features | None,
        y_val: TargetValues | None,
        sample_weight_val: Samples1D | None,
    ) -> None:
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

            # validate and initialize estimator dependent parameters
            sample_weight, sample_weight_val = self._init_validation(
                x, y, sample_weight, x_val, y_val, sample_weight_val
            )

            if self.warm_start:
                if self.n_iter_ is None:
                    msg = "Fitting with warm_start=True but the number of currently fitted estimators is zero. Training a new model from scratch."
                    warnings.warn(msg)
                elif self.n_iter_ >= self.max_iter:
                    msg = f"The number of currently fitted estimators ({self.n_iter_}) is equal or exceeds the specified max_iter ({self.max_iter}). Training skipped."
                    warnings.warn(msg)
                    return

            if self.early_stopping == "auto":
                self.do_early_stopping_ = n_samples > 10000 or (
                    x_val is not None and y_val is not None
                )
            else:
                self.do_early_stopping_ = self.early_stopping

            self._fit_ensemble(x, y, sample_weight, x_val, y_val, sample_weight_val)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

    def _fit_ensemble(
        self,
        x: Features,
        y: TargetValues,
        sample_weight: Samples1D,
        x_val: Features | None,
        y_val: TargetValues | None,
        sample_weight_val: Samples1D | None,
    ) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            is_classification = getattr(self, "_estimator_type", None)
            if is_classification is None:
                raise RuntimeError("Incorrect estimator type provided.")
            else:
                self._is_classification = is_classification == "classifier"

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
                y_pred_train = self._get_init_prediction(
                    x_train, y_train, sample_weight_train, fit=True
                )
                if self.n_trees_per_iteration_ == 1 and y_pred_train.ndim == 2:
                    y_pred_train = y_pred_train[:, 1]
                # convert to link space
                # ensure training stability and scale correctness
                y_pred_train = self.loss_.link.link(y_pred_train)

                if self.do_early_stopping_:
                    y_pred_val = self._get_init_prediction(x_val, fit=False)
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

                trees = []
                for tree_idx in range(self.n_trees_per_iteration_):
                    weak_ = HistTreeGrower(
                        max_depth=self.max_depth,
                        min_samples_leaf=self.min_samples_leaf,
                        l2_regularization=self.l2_regularization,
                        max_features=self.max_features,
                        n_bins=n_bins,
                        random_state=self._rng,
                        verbose=VerboseLevel.SILENT,
                    )
                    if self.n_trees_per_iteration_ == 1:
                        g, h = grad, hessian
                    else:
                        g, h = grad[:, tree_idx], hessian[:, tree_idx]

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
                        y_pred_train[:, tree_idx] += (
                            self.learning_rate * weak_preds_train
                        )

                    trees.append(weak_)

                    if self.do_early_stopping_:
                        weak_preds_val = self._estimator_predict(weak_, x_val_binned)
                        if self.n_trees_per_iteration_ == 1:
                            y_pred_val += self.learning_rate * weak_preds_val
                        else:
                            y_pred_val[:, tree_idx] += (
                                self.learning_rate * weak_preds_val
                            )

                self.estimators_.append(trees)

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
                        size=min(y_train.size, MAX_TRAIN_COST_SAMPLES),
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
        x_node_id, _ = estimator.traverse(x_binned)
        return estimator.value[x_node_id]

    def _get_init_prediction(
        self,
        x: Features,
        y: TargetValues | TargetLabels | None = None,
        sample_weight: Samples1D | None = None,
        fit: bool = True,
    ) -> TargetValues | Probs2D:
        if fit:
            self.init_.fit(x, y, sample_weight)

        if self._is_classification:
            y_pred = self.init_.predict_proba(x)
        else:
            y_pred = self.init_.predict(x)

        return y_pred
