from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from mlkit.base import (
    BaseClassifier,
    BaseRegressor,
    DecisionFunctionMixin,
    ProbabilityMixin,
)
from mlkit.dummy import DummyClassifier, DummyRegressor
from mlkit.utils._loss import _LOSSES
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import _validate_params

from ._base import BaseHistGradientBoosting


class HistGradientBoostingRegressor(BaseRegressor, BaseHistGradientBoosting):
    """Histogram Gradient Boosting Regressor implementation.

    UI is similar to sklearn's.

    Args:
        loss: The loss function to use in the boosting process. Note that the `"squared error"`, `"gamma"` and `"poisson"` losses actually implement "half least squares loss", "half gamma deviance" and "half poisson deviance" to simplify the computation of the gradient. Furthermore, `"gamma"` and `"poisson"` losses internally use a log-link.
        quantile: Not Implemented.
        learning_rate: The learning rate, also known as shrinkage. This is used as a multiplicative factor for the leaves values. Use `1` for no shrinkage.
        max_iter: The number of boosting stages to perform.
        max_leaf_nodes: Not implemented.
        max_depth: The maximum depth of each tree. The depth of a tree is the number of edges to go from the root to the deepest leaf. Depth isn't constrained by default.
        min_samples_leaf: The minimum number of samples per leaf. For small datasets with less than a few hundred samples, it is recommended to lower this value since only very shallow trees would be built.
        l2_regularization: The L2 regularization parameter penalizing leaves with small hessians. Use `0` for no regularization (default).
        max_features: Proportion of randomly chosen features in each and every node split. This is a form of regularization, smaller values make the trees weaker learners and might prevent overfitting.
        max_bins: The maximum number of bins to use for non-missing values. Before training, each feature of the input array x is binned into integer-valued bins, which allows for a much faster training stage. Features with a small number of unique values may use less than `max_bins` bins.
        categorical_features: Not Implemented.
        monotonic_cst: Not Implemented.
        interaction_cst: Not Implemented.
        warm_start: When set to `True`, reuse the solution of the previous call to `fit` and add more estimators to the ensemble. For results to be valid, the estimator should be re-trained on the same data only.
        early_stopping:
            If `"auto"`, early stopping is enabled if the sample size is larger than `10000` or if `x_val` and `y_val` are passed to `fit`.
            If `True`, early stopping is enabled
            If `False`, early stopping is disabled.
        scoring: Not Implemented.
        validation_fraction: Proportion (or absolute size) of training data to set aside as validation data for early stopping. If `None`, early stopping is done on the training data. The value is ignored if either early stopping is not performed, e.g. `early_stopping=False`, or if `x_val` and `y_val` are passed to `fit`.
        n_iter_no_change: Used to determine when to "early stop". The fitting process is stopped when none of the last `n_iter_no_change` scores are better than the `n_iter_no_change - 1` -th-to-last one, up to some tolerance. Only used if early stopping is performed.
        tol: The absolute tolerance to use when comparing scores during early stopping. The higher the tolerance, the more likely we are to early stop: higher tolerance means that it will be harder for subsequent iterations to be considered an improvement upon the reference score.
        verbose: The verbosity level. If not zero, print some information about the fitting process. `1` prints only summary info, `2` prints info per iteration.
        random_state: Controls the randomness of the estimator.
    """

    _parameter_constraints = {
        "loss": ["squared_error", "absolute_error", "gamma", "poisson"],
        **BaseHistGradientBoosting._parameter_constraints,
    }

    def __init__(
        self,
        loss: Literal[
            "squared_error", "absolute_error", "gamma", "poisson"
        ] = "squared_error",
        learning_rate: float = 0.1,
        max_iter: int = 100,
        max_depth: int | None = None,
        min_samples_leaf: int | float = 20,
        l2_regularization: float = 0.0,
        max_features: float = 1.0,
        max_bins: int = 255,
        warm_start: bool = False,
        early_stopping: Literal["auto"] | bool = "auto",
        validation_fraction: int | float | None = 0.1,
        n_iter_no_change: int = 10,
        tol: float = 1e-7,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ):
        BaseRegressor.__init__(self, random_state=random_state, verbose=verbose)
        BaseHistGradientBoosting.__init__(
            self,
            loss=loss,
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            max_features=max_features,
            max_bins=max_bins,
            warm_start=warm_start,
            early_stopping=early_stopping,
            validation_fraction=validation_fraction,
            n_iter_no_change=n_iter_no_change,
            tol=tol,
            random_state=self._rng,
            verbose=self._verbose,
        )

    def staged_predict(self, x: ArrayLike) -> Float1D:
        raise NotImplementedError()

    def _predict(self, x: Float2D) -> Float1D:
        preds = self.init_.predict(x)
        # ensure np.log for gamma/poisson losses
        preds = self.loss_.link.link(preds)

        x_binned = self.binarizer_.transform(x)
        for i in range(self.n_iter_):
            x_node_id, _ = self.estimators_[i][0].traverse(x_binned)
            weak_preds = np.array(
                [self.estimators_[i][0].node_value_[node_id] for node_id in x_node_id],
                dtype=np.float64,
            )
            preds += self.learning_rate * weak_preds

        preds = self.loss_.link.inverse(preds)

        return preds

    @_validate_params
    def fit(
        self,
        x: ArrayLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None = None,
        *,
        x_val: ArrayLike | None = None,
        y_val: ArrayLike | None = None,
        sample_weight_val: ArrayLike | None = None,
    ) -> Self:
        self._fit(
            x,
            y,
            sample_weight,
            x_val=x_val,
            y_val=y_val,
            sample_weight_val=sample_weight_val,
        )

        self._is_fitted = True

        return self

    def _fit(
        self,
        x: ArrayLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None = None,
        *,
        x_val: ArrayLike | None = None,
        y_val: ArrayLike | None = None,
        sample_weight_val: ArrayLike | None = None,
    ) -> None:
        self._fit_base(
            x,
            y,
            sample_weight,
            x_val=x_val,
            y_val=y_val,
            sample_weight_val=sample_weight_val,
        )

    def _init_validation(
        self,
        x: Float2D,
        y: Float1D,
        sample_weight: Float1D,
        x_val: Float2D | None = None,
        y_val: Float1D | None = None,
        sample_weight_val: Float1D | None = None,
    ) -> tuple[Float1D, Float1D | None]:
        """Estimator dependent method to initialize parameters in the base class."""
        self.loss_ = _LOSSES[self.loss]()
        match self.loss:
            case "squared_error" | "gamma" | "poisson":
                self.init_ = DummyRegressor("mean", verbose=VerboseLevel.SILENT)
            case "absolute_error":
                self.init_ = DummyRegressor("median", verbose=VerboseLevel.SILENT)

        self.n_trees_per_iteration_ = 1

        return sample_weight, sample_weight_val


class HistGradientBoostingClassifier(
    BaseClassifier, BaseHistGradientBoosting, ProbabilityMixin, DecisionFunctionMixin
):
    """Histogram Gradient Boosting Classifier implementation.

    UI is similar to sklearn's.

    Args:
        loss: The loss function to use in the boosting process. For binary classification problems, `"log_loss"` is also known as logistic loss, binomial deviance or binary crossentropy. Internally, the model fits one tree per boosting iteration and uses the logistic sigmoid function (expit) as inverse link function to compute the predicted positive class probability. For multiclass classification problems, `"log_loss"` is also known as multinomial deviance or categorical crossentropy. Internally, the model fits one tree per boosting iteration and per class and uses the softmax function as inverse link function to compute the predicted probabilities of the classes.
        learning_rate: The learning rate, also known as shrinkage. This is used as a multiplicative factor for the leaves values. Use `1` for no shrinkage.
        max_iter: The maximum number of iterations of the boosting process, i.e. the maximum number of trees for binary classification. For multiclass classification, `n_classes` trees per iteration are built.
        max_leaf_nodes: Not implemented (tree growing strategy needs a rewrite from recursive to iterative).
        max_depth: The maximum depth of each tree. The depth of a tree is the number of edges to go from the root to the deepest leaf. Depth isn't constrained by default.
        min_samples_leaf: The minimum number of samples per leaf. For small datasets with less than a few hundred samples, it is recommended to lower this value since only very shallow trees would be built.
        l2_regularization: The L2 regularization parameter penalizing leaves with small hessians. Use `0` for no regularization (default).
        max_features: Proportion of randomly chosen features in each and every node split. This is a form of regularization, smaller values make the trees weaker learners and might prevent overfitting.
        max_bins: The maximum number of bins to use for non-missing values. Before training, each feature of the input array `x` is binned into integer-valued bins, which allows for a much faster training stage. Features with a small number of unique values may use less than `max_bins` bins.
        categorical_features: Not Implemented.
        monotonic_cst: Not Implemented.
        interaction_cst: Not Implemented.
        warm_start: When set to `True`, reuse the solution of the previous call to `fit` and add more estimators to the ensemble. For results to be valid, the estimator should be re-trained on the same data only.
        early_stopping:
            If `"auto"`, early stopping is enabled if the sample size is larger than `10000` or if `x_val` and `y_val` are passed to `fit`.
            If `True`, early stopping is enabled.
            If `False`, early stopping is disabled.
        scoring: Not Implemented.
        validation_fraction: Proportion (or absolute size) of training data to set aside as validation data for early stopping. If `None`, early stopping is done on the training data. The value is ignored if either early stopping is not performed, e.g. `early_stopping=False`, or if `x_val` and `y_val` are passed to `fit`.
        n_iter_no_change: Used to determine when to "early stop". The fitting process is stopped when none of the last `n_iter_no_change` scores are better than the `n_iter_no_change - 1` -th-to-last one, up to some tolerance. Only used if early stopping is performed.
        tol: The absolute tolerance to use when comparing scores during early stopping. The higher the tolerance, the more likely we are to early stop: higher tolerance means that it will be harder for subsequent iterations to be considered an improvement upon the reference score.
        verbose: The verbosity level. If not zero, print some information about the fitting process. `1` prints only summary info, `2` prints info per iteration.
        random_state: Controls the randomness of the estimator.
        class_weight: Weights associated with classes in the form `{class_label: weight}`. If not given, all classes are supposed to have weight one. The `"balanced"` mode uses the values of `y` to automatically adjust weights inversely proportional to class frequencies in the input data as `n_samples / (n_classes * np.bincount(y))`. Note that these weights will be multiplied with `sample_weight` (passed through the `fit` method) if `sample_weight` is specified.
    """

    _parameter_constraints = {
        "loss": ["log_loss"],
        "class_weight": [dict, "balanced", None],
        **BaseHistGradientBoosting._parameter_constraints,
    }

    def __init__(
        self,
        loss: Literal["log_loss"] = "log_loss",
        learning_rate: float = 0.1,
        max_iter: int = 100,
        max_depth: int | None = None,
        min_samples_leaf: int | float = 20,
        l2_regularization: float = 0.0,
        max_features: float = 1.0,
        max_bins: int = 255,
        warm_start: bool = False,
        early_stopping: Literal["auto"] | bool = "auto",
        validation_fraction: int | float | None = 0.1,
        n_iter_no_change: int = 10,
        tol: float = 1e-7,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
        class_weight: dict | Literal["balanced"] | None = None,
    ):
        BaseClassifier.__init__(self, random_state=random_state, verbose=verbose)
        BaseHistGradientBoosting.__init__(
            self,
            loss=loss,
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            max_features=max_features,
            max_bins=max_bins,
            warm_start=warm_start,
            early_stopping=early_stopping,
            validation_fraction=validation_fraction,
            n_iter_no_change=n_iter_no_change,
            tol=tol,
            random_state=self._rng,
            verbose=self._verbose,
        )

        # internal ui
        self.classes_ = None
        self.n_classes_ = None

        # ui
        self.class_weight = class_weight

    def staged_decision_function(self, x: ArrayLike) -> Float1D:
        raise NotImplementedError()

    def staged_predict(self, x: ArrayLike) -> Float1D:
        raise NotImplementedError()

    def staged_predict_proba(self, x: ArrayLike) -> Float1D:
        raise NotImplementedError()

    def _decision_function(self, x: Float2D) -> Float1D | Float2D:
        proba = self.init_.predict_proba(x)

        # take positive class for binary case
        if self.n_trees_per_iteration_ == 1 and proba.ndim == 2:
            proba = proba[:, 1]

        logits = self.loss_.link.link(proba)

        x_binned = self.binarizer_.transform(x)
        for i in range(self.n_iter_):
            for tree_idx in range(self.n_trees_per_iteration_):
                x_node_id, _ = self.estimators_[i][tree_idx].traverse(x_binned)
                weak_preds = np.array(
                    [
                        self.estimators_[i][tree_idx].node_value_[node_id]
                        for node_id in x_node_id
                    ],
                    dtype=np.float64,
                )
                if self.n_trees_per_iteration_ == 1:
                    # binary case
                    logits += self.learning_rate * weak_preds
                else:
                    # multiclass case
                    logits[:, tree_idx] += self.learning_rate * weak_preds

        return logits

    def _predict(self, x: Float2D) -> Float1D:
        proba = self._predict_proba(x)
        class_indices = proba.argmax(axis=-1)
        return self.classes_[class_indices]

    def _predict_proba(self, x: Float2D) -> Float2D:
        logits = self.decision_function(x)
        proba = self.loss_.link.inverse(logits)

        # populate negative class in binary case
        if proba.ndim == 1:
            proba = np.stack([1.0 - proba, proba], axis=1)

        return proba

    def _predict_log_proba(self, x: Float2D) -> Float1D:
        proba = self._predict_proba(x)
        return np.log(proba)

    @_validate_params
    def fit(
        self,
        x: ArrayLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None = None,
        *,
        x_val: ArrayLike | None = None,
        y_val: ArrayLike | None = None,
        sample_weight_val: ArrayLike | None = None,
    ) -> Self:
        self._fit(
            x,
            y,
            sample_weight,
            x_val=x_val,
            y_val=y_val,
            sample_weight_val=sample_weight_val,
        )

        self._is_fitted = True

        return self

    def _fit(
        self,
        x: ArrayLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None = None,
        *,
        x_val: ArrayLike | None = None,
        y_val: ArrayLike | None = None,
        sample_weight_val: ArrayLike | None = None,
    ) -> None:
        self._fit_base(
            x,
            y,
            sample_weight,
            x_val=x_val,
            y_val=y_val,
            sample_weight_val=sample_weight_val,
        )

    def _init_validation(
        self,
        x: Float2D,
        y: Float1D,
        sample_weight: Float1D,
        x_val: Float2D | None = None,
        y_val: Float1D | None = None,
        sample_weight_val: Float1D | None = None,
    ) -> tuple[Float1D, Float1D | None]:
        """Estimator dependent method to initialize parameters in the base class."""
        self.classes_ = np.unique(y)
        self.n_classes_ = self.classes_.size

        n_samples = x.shape[0]
        n_samples_val = x_val.shape[0] if x_val is not None else None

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
            self.loss_ = _LOSSES["categorical_crossentropy"](n_classes=self.n_classes_)
        else:
            self.loss_ = _LOSSES["bce"]()

        self.init_ = DummyClassifier(
            strategy="prior", random_state=self._rng, verbose=VerboseLevel.SILENT
        )

        if self.n_classes_ > 2:
            self.n_trees_per_iteration_ = self.n_classes_
        else:
            self.n_trees_per_iteration_ = 1

        return sample_weight, sample_weight_val
