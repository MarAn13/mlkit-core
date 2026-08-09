import numpy as np
from tqdm.auto import tqdm

from mlkit.base import BaseClassifier, BaseRegressor
from mlkit.tree import DecisionTreeRegressor
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._typing import (
    Features,
    Literal,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    Samples1D,
    TargetValues,
    VerboseLevel,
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
        # internally created
        self.loss_fn_ = None
        self.grad_fn_ = None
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
        self.train_indices_ = None
        self.val_indices_ = None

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

    def _fit(self, x: Features, y: TargetValues, sample_weight: Samples1D) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_samples, n_features = x.shape

            is_classification = getattr(self, "_estimator_type", None)
            if is_classification is None:
                raise RuntimeError("Incorrect estimator type provided.")
            else:
                self._is_classification = is_classification == "classifier"

            if not self.warm_start:
                self.estimators_ = []
                if self.n_iter_no_change is not None:
                    val_n_samples = int(self.validation_fraction * n_samples)
                    train_n_samples = n_samples - val_n_samples
                    indices = np.arange(n_samples)
                    self._rng.shuffle(indices)
                    self.val_indices_ = indices[:val_n_samples]
                    self.train_indices_ = indices[val_n_samples:]
                else:
                    train_n_samples = n_samples
                    self.train_indices_ = np.arange(n_samples)
            else:
                if self.n_iter_no_change is not None:
                    train_n_samples = len(self.train_indices_)
                else:
                    train_n_samples = n_samples

            train_indices = self.train_indices_
            val_indices = (
                self.val_indices_ if self.n_iter_no_change is not None else None
            )

            if self.warm_start:
                y_pred = self._predict(x[train_indices])
                if self.n_iter_no_change is not None:
                    y_pred_val = self._predict(x[val_indices])
                    self.oob_scores_ = (
                        self.oob_scores_.tolist() if self.oob_scores_ else []
                    )
                    self.oob_improvement_ = (
                        self.oob_improvement_.tolist() if self.oob_improvement_ else []
                    )
                self.train_score_ = self.train_score_.tolist()
            else:
                if self._is_classification:
                    self.init_.fit(
                        x[train_indices], y[train_indices], sample_weight[train_indices]
                    )
                    y_pred = self.init_.predict_log_proba(x[train_indices])

                    if self.n_iter_no_change is not None:
                        y_pred_val = self.init_.predict_log_proba(x[val_indices])
                else:
                    y_pred = self.init_.fit_predict(
                        x[train_indices], y[train_indices], sample_weight[train_indices]
                    )
                    if self.n_iter_no_change is not None:
                        y_pred_val = self.init_.predict(x[val_indices])

                self.oob_scores_ = []
                self.oob_improvement_ = []
                self.n_estimators_ = 0
                self.train_score_ = []

            if self.n_iter_no_change is not None:
                best_cost = self.loss_fn_(y[val_indices], y_pred_val)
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
                    positions = np.arange(train_n_samples)
                    self._rng.shuffle(positions)

                    cur_pos = positions[:cur_n_samples]
                    oob_pos = positions[cur_n_samples:]
                    cur_indices = train_indices[cur_pos]
                    oob_indices = train_indices[oob_pos]
                else:
                    cur_pos = np.arange(train_n_samples)
                    cur_indices = train_indices
                    oob_pos = None
                    oob_indices = None

                _x, _y, _weight, _y_pred = (
                    x[cur_indices],
                    y[cur_indices],
                    sample_weight[cur_indices],
                    y_pred[cur_pos],
                )
                r = -self.grad_fn_(_y, _y_pred)

                if self._is_classification:
                    iter_trees = []
                    for c in range(self.n_classes_):
                        r_c = r[:, c]

                        weak_ = DecisionTreeRegressor(
                            min_samples_leaf=self.min_samples_leaf,
                            min_samples_split=self.min_samples_split,
                            min_weight_fraction_leaf=self.min_weight_fraction_leaf,
                            max_depth=self.max_depth,
                            min_impurity_decrease=self.min_impurity_decrease,
                            max_features=self.max_features,
                            verbose=VerboseLevel.SILENT,
                        )
                        weak_.fit(_x, r_c, sample_weight=_weight)
                        node_ids = weak_.apply(_x)
                        unique_ids = np.unique(node_ids)

                        for node_id in unique_ids:
                            mask = node_ids == node_id
                            weak_.value[node_id] = self.gamma_fn_(
                                _y[mask], _y_pred[mask], _weight[mask], c
                            )

                        iter_trees.append(weak_)
                else:
                    weak_ = DecisionTreeRegressor(
                        min_samples_leaf=self.min_samples_leaf,
                        min_samples_split=self.min_samples_split,
                        min_weight_fraction_leaf=self.min_weight_fraction_leaf,
                        max_depth=self.max_depth,
                        min_impurity_decrease=self.min_impurity_decrease,
                        max_features=self.max_features,
                        verbose=VerboseLevel.SILENT,
                    )
                    weak_.fit(_x, r, sample_weight=_weight)
                    node_ids = weak_.apply(_x)
                    unique_ids = np.unique(node_ids)

                    for node_id in unique_ids:
                        mask = node_ids == node_id
                        weak_.value[node_id] = self.gamma_fn_(
                            _y[mask], _y_pred[mask], _weight[mask]
                        )

                # oob
                if oob_pos is not None:
                    cost_oob_before = self.loss_fn_(y[oob_indices], y_pred[oob_pos])

                    if self._is_classification:
                        weak_oob_pred = np.stack(
                            [tree.predict(x[oob_indices]) for tree in iter_trees],
                            axis=1,
                        )
                    else:
                        weak_oob_pred = weak_.predict(x[oob_indices])

                    cost_oob_after = self.loss_fn_(
                        y[oob_indices],
                        y_pred[oob_pos] + self.learning_rate * weak_oob_pred,
                    )

                    self.oob_scores_.append(cost_oob_after)
                    self.oob_improvement_.append(cost_oob_before - cost_oob_after)

                if self._is_classification:
                    weak_train_pred = np.stack(
                        [tree.predict(x[train_indices]) for tree in iter_trees], axis=1
                    )
                    self.estimators_.append(iter_trees)
                else:
                    weak_train_pred = weak_.predict(x[train_indices])
                    self.estimators_.append(weak_)

                y_pred += self.learning_rate * weak_train_pred

                self.n_estimators_ += 1
                pbar.update(1)

                self.train_score_.append(self.loss_fn_(y[train_indices], y_pred))

                # stopping criterion
                if self.n_iter_no_change is not None:
                    if self._is_classification:
                        weak_val_pred = np.stack(
                            [tree.predict(x[val_indices]) for tree in iter_trees],
                            axis=1,
                        )
                    else:
                        weak_val_pred = weak_.predict(x[val_indices])

                    y_pred_val += self.learning_rate * weak_val_pred
                    cost = self.loss_fn_(y[val_indices], y_pred_val)

                    if best_cost - cost > self.tol:
                        best_cost = cost
                        n_iter_no_change = 0
                    else:
                        n_iter_no_change += 1

                    if n_iter_no_change == self.n_iter_no_change:
                        msg = f"Stopping criterion reached. Loss failed to improve for {self.n_iter_no_change} iterations. Stopping the training..."
                        scope_logger.warning(msg)
                        break

            pbar.close()

            # statistics
            self.n_features_in_ = n_features
            self.feature_importances_ = np.zeros(n_features)

            if self.estimators_:
                if self._is_classification:
                    for iter_trees in self.estimators_:
                        for weak in iter_trees:
                            self.feature_importances_ += weak.feature_importances_

                    self.max_features_ = self.estimators_[-1][0].max_features_
                else:
                    for weak in self.estimators_:
                        self.feature_importances_ += weak.feature_importances_

                    self.max_features_ = self.estimators_[-1].max_features_

                total_importance = self.feature_importances_.sum()
                if total_importance > 0.0:
                    self.feature_importances_ /= total_importance

            self.train_score_ = np.array(self.train_score_)
            if self.subsample < 1.0:
                self.oob_scores_ = np.array(self.oob_scores_)
                self.oob_improvement_ = np.array(self.oob_improvement_)
                self.oob_score_ = self.oob_improvement_[-1]
