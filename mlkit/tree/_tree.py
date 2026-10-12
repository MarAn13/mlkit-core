from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from mlkit.base import BaseClassifier, BaseRegressor, ProbabilityMixin
from mlkit.utils._ops import EPS
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import _validate_params

from ._base import BaseDecisionTree


class DecisionTreeRegressor(BaseRegressor, BaseDecisionTree):
    """Decision Tree implementation according to CART tree growing algorithm.

    Interface is similar to sklearn's `DecisionTreeRegressor` implementation.
    Doesn't support: `max_leaf_nodes`, `ccp_alpha`, `monotonic_cst`.

    Args:
        criterion: Function that measures the quality of a split.
        splitter: The strategy used to choose the split at each node.
        max_depth: Maximum depth of the tree.
        max_features: Number of features to consider when looking for the best split.
        min_samples_split: Minimum number of samples required to split a node.
        min_samples_leaf: Minimum number of samples required to be at a leaf node.
        min_weight_fraction_leaf: The minimum weighted fraction of the sum total of weights (of all the input samples) required to be at a leaf node. Samples have equal weight when `sample_weight` is not provided.
        min_impurity_decrease: Impurity decrease criterion for node splitting.
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.
    """

    _parameter_constraints = {
        "criterion": ["squared_error", "absolute_error", "poisson"],
        **BaseDecisionTree._parameter_constraints,
    }

    def __init__(
        self,
        criterion: Literal[
            "squared_error", "absolute_error", "poisson"
        ] = "squared_error",
        splitter: Literal["best", "random"] = "best",
        max_depth: int | None = None,
        max_features: Literal["sqrt", "log2"] | int | float | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        min_impurity_decrease: float = 0.0,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        BaseRegressor.__init__(self, random_state=random_state, verbose=verbose)
        BaseDecisionTree.__init__(
            self,
            criterion=criterion,
            splitter=splitter,
            max_depth=max_depth,
            max_features=max_features,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            min_impurity_decrease=min_impurity_decrease,
            random_state=random_state,
            verbose=verbose,
        )

    def _predict(self, x: Float2D) -> Float1D:
        x_node_id, _ = self.tree_.traverse(x)
        preds = np.array([self.tree_.value[node_id] for node_id in x_node_id])
        return preds

    @_validate_params
    def fit(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)

        self._fit(x, y, sample_weight)

        return self

    def _fit(self, x: Float2D, y: Float1D, sample_weight: Float1D) -> None:
        self._fit_base(x, y, sample_weight)


class DecisionTreeClassifier(BaseClassifier, BaseDecisionTree, ProbabilityMixin):
    """Decision Tree implementation according to CART tree growing algorithm.

    Interface is similar to sklearn's `DecisionTreeClassifier` implementation.

    Args:
        criterion: Function that measures the quality of a split.
        splitter: The strategy used to choose the split at each node.
        max_depth: Maximum depth of the tree.
        max_features: Number of features to consider when looking for the best split.
        min_samples_split: Minimum number of samples required to split a node.
        min_samples_leaf: Minimum number of samples required to be at a leaf node.
        min_weight_fraction_leaf: The minimum weighted fraction of the sum total of weights (of all the input samples) required to be at a leaf node. Samples have equal weight when `sample_weight` is not provided.
        min_impurity_decrease: Impurity decrease criterion for node splitting.
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.
    """

    _parameter_constraints = {
        "criterion": ["gini", "entropy", "log_loss"],
        **BaseDecisionTree._parameter_constraints,
    }

    def __init__(
        self,
        criterion: Literal["gini", "entropy", "log_loss"] = "gini",
        splitter: Literal["best", "random"] = "best",
        max_depth: int | None = None,
        max_features: Literal["sqrt", "log2"] | int | float | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        min_impurity_decrease: float = 0.0,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        BaseClassifier.__init__(self, random_state=random_state, verbose=verbose)
        BaseDecisionTree.__init__(
            self,
            criterion=criterion,
            splitter=splitter,
            max_depth=max_depth,
            max_features=max_features,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            min_impurity_decrease=min_impurity_decrease,
            random_state=random_state,
            verbose=verbose,
        )

        # internally created
        self.classes_ = None
        self.n_classes_ = None

    def _predict(self, x: Float2D) -> Int1D:
        proba = self._predict_proba(x)
        class_idx = np.argmax(proba, axis=1)
        return self.classes_[class_idx]

    def _predict_proba(self, x: Float2D) -> Float2D:
        """Returns probabilities of shape (n_samples, n_classes)."""
        x_node_id, _ = self.tree_.traverse(x)
        proba = np.array([self.tree_.value[node_id] for node_id in x_node_id])
        return proba

    def _predict_log_proba(self, x: Float2D) -> Float2D:
        """Returns log-probabilities of shape (n_samples, n_classes)."""
        proba = self._predict_proba(x)
        proba_clip = np.clip(proba, a_min=EPS.SMOOTH, a_max=None)
        log_proba = np.log(proba_clip)
        return log_proba

    @_validate_params
    def fit(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)

        self.classes_ = np.unique(y)
        self.n_classes_ = self.classes_.size

        self._fit(x, y, sample_weight)

        return self

    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None:
        self._fit_base(x, y, sample_weight)
