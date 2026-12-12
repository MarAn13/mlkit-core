from collections.abc import Callable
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
from mlkit.tree import DecisionTreeRegressor
from mlkit.utils._loss import _LOSSES
from mlkit.utils._ops import NumericalConstants, encode_class_labels, safe_divide
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    Int3D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)

from ._base import BaseGradientBoosting


class GradientBoostingClassifier(
    BaseClassifier,
    ProbabilityMixin,
    DecisionFunctionMixin,
    BaseGradientBoosting[Float1D | Float2D],
):
    r"""Gradient Boosting Classifier implementation.

    Args:
        loss: The loss function to be optimized.
            - `"log_loss"`: Refers to binomial and multinomial deviance, the same as used in logistic regression. It is a good choice for classification with probabilistic outputs
            - `"exponential"`: Gradient boosting recovers the AdaBoost algorithm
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
            
            $$
            \frac{N_t}{N} \cdot (\text{impurity} - \frac{N_{t_R}}{N_t} \cdot \text{right\_impurity} - \frac{N_{t_L}}{N_t} \cdot \text{left\_impurity})
            $$
            
            where `N` is the total number of samples, `N_t` is the number of samples at the current node, `N_t_L` is the number of samples in the left child, and `N_t_R` is the number of samples in the right child.
            `N`, `N_t`, `N_t_R` and `N_t_L` all refer to the weighted sum, if `sample_weight` is passed.
        init: An estimator object that is used to compute the initial predictions. `init` has to provide `fit` and `predict_proba`. If `"zero"`, the initial raw predictions are set to zero. By default, a `DummyClassifier` predicting the classes priors is used.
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
        gamma_: Effective gamma function to apply to the leaf regions.
        train_score_: The i-th score `train_score_[i]` is the loss of the model at iteration `i` on the in-bag sample. If `subsample == 1` this is the loss on the training data.
        validation_score_: The i-th score `validation_score_[i]` is the loss of the model at iteration `i` on the validation data.
        oob_improvement_: The improvement in loss on the out-of-bag samples relative to the previous iteration. `oob_improvement_[0]` is the improvement in loss of the first stage over the `init` estimator. Only available if `subsample < 1.0`.
        oob_scores_: The full history of the loss values on the out-of-bag samples. Only available if `subsample < 1.0`.
        oob_score_: The last value of the loss on the out-of-bag samples. It is the same as `oob_scores_[-1]`. Only available if `subsample < 1.0`.
    """

    class _ZeroLogProbaInit(BaseClassifier, ProbabilityMixin):
        """Custom implementation for `init="zero"` case."""

        def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None: ...

        def _predict(self, x: Float2D) -> Int1D: ...

        def _predict_proba(self, x: Float2D) -> Float2D:
            return np.full(
                (x.shape[0], self.n_classes_), 1.0 / self.n_classes_, dtype=np.float64
            )

        def _predict_log_proba(self, x: Float2D) -> Float2D:
            return np.zeros((x.shape[0], self.n_classes_), dtype=np.float64)

    _parameter_constraints: ClassVar[dict] = {
        **BaseGradientBoosting._parameter_constraints,
        "loss": ("log_loss", "exponential"),
        "init": (BaseClassifier, "zero", None),
    }

    gamma_: Callable[[Float1D, Float1D | Float2D, Float1D, int], float]
    init_: BaseClassifier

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
        warm_start: bool = False,
        validation_fraction: float = 0.1,
        n_iter_no_change: int | None = None,
        tol: float = 1e-4,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        BaseClassifier.__init__(self)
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

    @_fit_context
    def fit(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        is_warm_start = self._is_fitted and self.warm_start
        if not is_warm_start:
            return super().fit(x, y, sample_weight)

        x_arr, y_arr, sw_arr = self._validate_data(x, y, sample_weight, reset=False)
        warm_classes, warm_n_classes, y_enc = encode_class_labels(y_arr)

        if warm_n_classes != self.n_classes_:
            raise ValueError(
                f"Expected target with the same number of classes ({self.n_classes_}) after warm start run, got {warm_n_classes}"
            )

        if (warm_classes != self.classes_).any():
            raise ValueError(
                f"Expected target with the same classes ({self.classes_!r}) after warm start run, got {warm_classes!r}"
            )

        self._fit_ensemble(x_arr, y_enc, sw_arr)

        return self

    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None:
        match self.loss:
            case "log_loss":
                if self.n_classes_ == 2:
                    self.loss_ = _LOSSES["bce"]()
                else:
                    self.loss_ = _LOSSES["categorical_crossentropy"](
                        n_classes=self.n_classes_
                    )

                self.gamma_ = self._gamma_log_loss

            case "exponential":
                if self.n_classes_ != 2:
                    raise ValueError(
                        f"The 'exponential' loss function can only be used for binary classification. Detected {self.n_classes_} classes in the dataset. Please change the loss parameter to 'log_loss'"
                    )

                self.loss_ = _LOSSES["exponential"]()
                self.gamma_ = self._gamma_exponential

        match self.init:
            case None:
                self.init_ = DummyClassifier(strategy="prior")

            case "zero":
                self.init_ = self._ZeroLogProbaInit()

            case BaseClassifier():
                if not hasattr(self.init, "predict_proba"):
                    raise ValueError("init must implement predict_proba method")

                self.init_ = self.init

        if self.n_classes_ > 2:
            self.n_trees_per_iteration_ = self.n_classes_
        else:
            self.n_trees_per_iteration_ = 1

        self._fit_ensemble(x, y, sample_weight)

    def _gamma_log_loss(
        self,
        y: Float1D,
        y_pred: Float1D | Float2D,
        w: Float1D,
        c: int,
    ) -> float:
        proba: Float2D = getattr(self.loss_, "predict_proba")(y_pred)
        p_c = proba[:, c]
        y_c = (y == c).astype(np.float64)
        numerator = np.sum(w * (y_c - p_c))
        denominator = np.sum(w * p_c * (1.0 - p_c))

        return float(safe_divide(numerator, denominator, fill_val=0.0))

    def _gamma_exponential(
        self, y: Float1D, y_pred: Float1D | Float2D, w: Float1D, c: int
    ) -> float:
        y_one_hot = (y == c).astype(np.float64) * self.n_classes_ - 1.0
        w_exp = w * np.exp(-y_one_hot * y_pred)

        numerator = np.sum(w_exp * (y_one_hot == 1.0))
        denominator = np.sum(w_exp * (y_one_hot == -1.0))

        if denominator < 1e-10 or numerator < 1e-10:
            return 0.0

        return (self.n_classes_ - 1) / self.n_classes_ * np.log(numerator / denominator)

    def _get_init_prediction(
        self,
        x: Float2D,
        y: ArrayLike | None = None,
        sample_weight: Float1D | None = None,
        fit: bool = True,
    ) -> Float2D:
        if fit:
            self.init_.fit(x, y, sample_weight)

        init_proba: Float2D = getattr(self.init_, "predict_proba")(x)
        class_idx = np.searchsorted(self.classes_, self.init_.classes_)

        proba = np.zeros((x.shape[0], self.n_classes_), dtype=np.float64)
        proba[:, class_idx] = init_proba

        return proba

    def _get_warm_start_prediction(self, x: Float2D) -> Float2D:
        return self._decision_function(x)

    def _apply_gamma(
        self,
        weak_est: DecisionTreeRegressor,
        x_est: Float2D,
        y_est: Float1D,
        sample_weight_est: Float1D,
        raw_prediction_est: Float1D | Float2D,
        tree_idx: int,
    ) -> None:
        node_ids = weak_est.apply(x_est)
        unique_ids = np.unique(node_ids)

        class_idx = 1 if self.n_classes_ == 2 else tree_idx

        for node_id in unique_ids:
            mask = node_ids == node_id

            weak_est.tree_.node_value_[node_id] = self.gamma_(
                y_est[mask],
                raw_prediction_est[mask],
                sample_weight_est[mask],
                class_idx,
            )

    def apply(self, x: ArrayLike) -> Int3D:
        """Return the index of the leaf that each sample is predicted as.

        Applies to the ensemble of trees.

        Returns:
            Node ids of shape `(n_samples, n_estimators, n_classes)` with `n_classes=1` in binary case.
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x, copy_x=False)

        n_samples = x_arr.shape[0]
        ensemble_node_ids = np.empty(
            (n_samples, self.n_estimators_, self.n_trees_per_iteration_), dtype=np.int64
        )

        for i in range(self.n_estimators_):
            for tree_idx in range(self.n_trees_per_iteration_):
                tree_node_ids = self.estimators_[i][tree_idx].apply(x_arr)
                ensemble_node_ids[:, i, tree_idx] = tree_node_ids

        return ensemble_node_ids

    def _decision_function(self, x: Float2D) -> Float2D:
        proba = self._get_init_prediction(x, fit=False)

        # take positive class for binary case
        if self.n_trees_per_iteration_ == 1 and proba.ndim == 2:
            proba = proba[:, 1]

        scores = self.loss_.link.link(proba)
        for i in range(self.n_estimators_):
            stage_pred = np.stack(
                [tree.predict(x) for tree in self.estimators_[i]], axis=1
            )

            if stage_pred.shape[1] == 1:
                stage_pred = stage_pred.squeeze(1)

            scores += self.learning_rate * stage_pred

        if self.n_trees_per_iteration_ == 1:
            return np.column_stack([-0.5 * scores, 0.5 * scores])

        return scores

    def _predict(self, x: Float2D) -> Int1D:
        proba = self._predict_proba(x)
        return proba.argmax(axis=-1)

    def _predict_proba(self, x: Float2D) -> Float2D:
        scores = self._decision_function(x)
        proba = self.loss_.link.inverse(scores)

        # populate negative class in binary case
        if proba.ndim == 1:
            proba = np.stack([1.0 - proba, proba], axis=1)

        return proba

    def _predict_log_proba(self, x: Float2D) -> Float2D:
        proba = self._predict_proba(x)
        proba_clip = np.clip(proba, NumericalConstants.EPS_64, None)
        return np.log(proba_clip)
