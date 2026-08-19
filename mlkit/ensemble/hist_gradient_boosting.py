import warnings
from typing import Literal, Self

import numpy as np
from tqdm.auto import tqdm

from mlkit.base import BaseClassifier, BaseRegressor
from mlkit.dummy import DummyClassifier, DummyRegressor
from mlkit.tree._grower import HistTreeGrower
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._loss import _LOSSES
from mlkit.utils._ops import Binarizer
from mlkit.utils._typing import (
    Features,
    Float1D,
    Float2D,
    Int2D,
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
from mlkit.utils._validation import Interval, _validate_params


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
            for tree_idx in range(self.n_trees_per_iteration_):
                x_node_id, _ = self.estimators_[i][tree_idx]._traverse(x_binned)
                weak_preds = self.estimators_[i][tree_idx].value[x_node_id]
                if self.n_trees_per_iteration_ == 1:
                    # binary case
                    logits += self.learning_rate * weak_preds
                else:
                    # multiclass case
                    logits[:, tree_idx] += self.learning_rate * weak_preds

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

                    # adapt to both BCE and CCE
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
