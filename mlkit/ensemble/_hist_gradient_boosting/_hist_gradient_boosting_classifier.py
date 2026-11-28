from typing import ClassVar, Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from mlkit.base import (
    BaseClassifier,
    DecisionFunctionMixin,
    ProbabilityMixin,
    _fit_context,
)
from mlkit.dummy import DummyClassifier
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._loss import _LOSSES
from mlkit.utils._ops import EPS, encode_class_labels
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)

from ._base import BaseHistGradientBoosting


class HistGradientBoostingClassifier(
    BaseClassifier, BaseHistGradientBoosting, ProbabilityMixin, DecisionFunctionMixin
):
    """Histogram Gradient Boosting Classifier implementation.

    Args:
        loss: The loss function to use in the boosting process. For binary classification problems, `"log_loss"` is also known as logistic loss, binomial deviance or binary crossentropy. Internally, the model fits one tree per boosting iteration and uses the logistic sigmoid function (expit) as inverse link function to compute the predicted positive class probability. For multiclass classification problems, `"log_loss"` is also known as multinomial deviance or categorical crossentropy. Internally, the model fits one tree per boosting iteration and per class and uses the softmax function as inverse link function to compute the predicted probabilities of the classes.
        learning_rate: The learning rate, also known as shrinkage. This is used as a multiplicative factor for the leaves values. Use `1` for no shrinkage.
        max_iter: The maximum number of iterations of the boosting process, i.e. the maximum number of trees for binary classification. For multiclass classification, `n_classes` trees per iteration are built.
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
        class_weight: Weights associated with classes in the form `{class_label: weight}`. If not given, all classes are supposed to have weight one. The `"balanced"` mode uses the values of `y` to automatically adjust weights inversely proportional to class frequencies in the input data as `n_samples / (n_classes * np.bincount(y))`. Note that these weights will be multiplied with `sample_weight` (passed through the `fit` method) if `sample_weight` is specified.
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
        **BaseHistGradientBoosting._parameter_constraints,
        "loss": ("log_loss",),
        "class_weight": (dict[str, float], "balanced", None),
    }

    init_: DummyClassifier

    def __init__(
        self,
        loss: Literal["log_loss"] = "log_loss",
        learning_rate: float = 0.1,
        max_iter: int = 100,
        max_depth: int | None = None,
        min_samples_leaf: int = 20,
        l2_regularization: float = 0.0,
        max_features: float = 1.0,
        max_bins: int = 255,
        warm_start: bool = False,
        early_stopping: Literal["auto"] | bool = "auto",
        validation_fraction: int | float | None = 0.1,
        n_iter_no_change: int = 10,
        tol: float = 1e-7,
        class_weight: dict[str, float] | Literal["balanced"] | None = None,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ):
        BaseClassifier.__init__(self, random_state=random_state, verbose=verbose)
        BaseHistGradientBoosting.__init__(
            self,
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
            random_state=random_state,
            verbose=verbose,
        )

        self.loss = loss
        self.class_weight = class_weight

    @_fit_context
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
        is_warm_start = self._is_fitted and self.warm_start

        if is_warm_start and self.n_iter_ >= self.max_iter:
            with scope_logger_level(
                self.__class__.__name__, self._verbose
            ) as scope_logger:
                scope_logger.warning(
                    f"The number of currently fitted estimators ({self.n_iter_}) is equal or exceeds the specified max_iter ({self.max_iter}). Skip training..."
                )
            return self

        x_arr, y_arr, sw_arr = self._validate_data(
            x, y, sample_weight, reset=not is_warm_start
        )
        if sw_arr is None:
            sw_arr = np.ones(x_arr.shape[0], dtype=np.float64)

        target_data = encode_class_labels(y_arr)

        if not is_warm_start:
            self.classes_, self.n_classes_, y_enc = target_data
        else:
            warm_classes, warm_n_classes, y_enc = target_data

            if warm_n_classes != self.n_classes_:
                raise ValueError(
                    f"Expected target with the same number of classes ({self.n_classes_}) after warm start run, got {warm_n_classes}"
                )

            if (warm_classes != self.classes_).any():
                raise ValueError(
                    f"Expected target with the same classes ({self.classes_!r}) after warm start run, got {warm_classes!r}"
                )

        if x_val is not None or y_val is not None or sample_weight is not None:
            if x_val is None or y_val is None:
                raise ValueError(
                    "Both x_val and y_val are expected to be passed for early stopping validation"
                )

            x_val_arr, y_val_arr, sw_val_arr = self._validate_data(
                x_val, y_val, sample_weight_val
            )

            if sw_val_arr is None:
                sw_val_arr = np.ones(x_val_arr.shape[0], dtype=np.float64)
        else:
            x_val_arr, y_val_arr, sw_val_arr = None, None, None

        self._fit(
            x_arr,
            y_enc,
            sw_arr,
            x_val=x_val_arr,
            y_val=y_val_arr,
            sample_weight_val=sw_val_arr,
        )
        self._is_fitted = True

        return self

    def _fit(
        self,
        x: Float2D,
        y: Int1D,
        sample_weight: Float1D,
        *,
        x_val: Float2D | None = None,
        y_val: Int1D | None = None,
        sample_weight_val: Float1D | None = None,
    ) -> None:
        do_validation = x_val is not None

        n_samples = x.shape[0]
        n_samples_val = x_val.shape[0] if do_validation else None

        match self.class_weight:
            case None:
                weight_per_sample = np.ones(n_samples, dtype=np.float64)
                weight_per_sample_val = (
                    np.ones(n_samples_val, dtype=np.float64) if do_validation else None
                )

            case "balanced":
                weight = n_samples / (self.n_classes_ * np.bincount(y))
                weight_per_sample = weight[y]

                if do_validation:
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

                if do_validation:
                    weight_per_sample_val = np.array(
                        [self.class_weight.get(cls, 1.0) for cls in y_val]
                    )
                else:
                    weight_per_sample_val = None

        sample_weight *= weight_per_sample

        if do_validation:
            sample_weight_val *= weight_per_sample_val

        is_warm_start = self._is_fitted and self.warm_start

        if not is_warm_start:
            self._init_parameters(x, x_val)

            if self.n_classes_ > 2:
                self.loss_ = _LOSSES["categorical_crossentropy"](
                    n_classes=self.n_classes_
                )
                self.n_trees_per_iteration_ = self.n_classes_
            else:
                self.loss_ = _LOSSES["bce"]()
                self.n_trees_per_iteration_ = 1

            self.init_ = DummyClassifier(strategy="prior", random_state=self._rng)

        self._fit_ensemble(
            x,
            y,
            sample_weight,
            x_val=x_val,
            y_val=y_val,
            sample_weight_val=sample_weight_val,
        )

    def _get_init_prediction(
        self,
        x: Float2D,
        y: Int1D | None = None,
        sample_weight: Float1D | None = None,
        fit: bool = True,
    ) -> Float2D:
        """Compute the initial baseline raw predictions for the ensemble."""
        if fit:
            self.init_.fit(x, y, sample_weight)

        init_proba = self.init_.predict_proba(x)
        class_idx = np.searchsorted(self.classes_, self.init_.classes_)

        proba = np.zeros((x.shape[0], self.n_classes_), dtype=np.float64)
        proba[:, class_idx] = init_proba

        return proba

    def _get_warm_start_prediction(self, x: Float2D) -> Float1D | Float2D:
        return self._decision_function(x)

    def _decision_function(self, x: Float2D) -> Float1D | Float2D:
        proba = self._get_init_prediction(x, fit=False)

        # take positive class for binary case
        if self.n_trees_per_iteration_ == 1 and proba.ndim == 2:
            proba = proba[:, 1]

        scores = self.loss_.link.link(proba)

        x_binned = self.binner_.transform(x)
        for i in range(self.n_iter_):
            for tree_idx in range(self.n_trees_per_iteration_):
                x_node_id, _ = self.estimators_[i][tree_idx].traverse(x_binned)
                stage_preds = np.array(
                    [
                        self.estimators_[i][tree_idx].node_value_[node_id]
                        for node_id in x_node_id
                    ],
                    dtype=np.float64,
                )
                if self.n_trees_per_iteration_ == 1:
                    # binary
                    scores += self.learning_rate * stage_preds
                else:
                    # multi-class
                    scores[:, tree_idx] += self.learning_rate * stage_preds

        return scores

    def _predict(self, x: Float2D) -> Int1D:
        proba = self._predict_proba(x)
        class_idx = proba.argmax(axis=-1)
        return self.classes_[class_idx]

    def _predict_proba(self, x: Float2D) -> Float2D:
        scores = self.decision_function(x)
        proba = self.loss_.link.inverse(scores)

        # populate negative class in binary case
        if proba.ndim == 1:
            proba = np.stack([1.0 - proba, proba], axis=1)

        return proba

    def _predict_log_proba(self, x: Float2D) -> Float2D:
        proba = self._predict_proba(x)
        proba_clip = np.clip(proba, EPS.SMOOTH, None)
        return np.log(proba_clip)

    def fit_predict(
        self,
        x: ArrayLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None = None,
        *,
        x_val: ArrayLike | None = None,
        y_val: ArrayLike | None = None,
        sample_weight_val: ArrayLike | None = None,
    ) -> Int1D:
        self.fit(
            x,
            y,
            sample_weight,
            x_val=x_val,
            y_val=y_val,
            sample_weight_val=sample_weight_val,
        )
        return self.predict(x)
