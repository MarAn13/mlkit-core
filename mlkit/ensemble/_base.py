import warnings

import numpy as np
from tqdm.auto import tqdm

from mlkit.base import BaseClassifier, BaseRegressor
from mlkit.tree import DecisionTreeRegressor
from mlkit.utils._logging import scope_logger_level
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
    """
    Abstract Gradient Boosting mixin.
    """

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
