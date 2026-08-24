from typing import Literal, Self

import numpy as np
import scipy

from mlkit.base import BaseClassifier, BaseRegressor
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._typing import (
    Features,
    Int1D,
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

from ._criterion import _CRITERIONS
from ._grower import TreeGrower


class DecisionTreeRegressor(BaseRegressor):
    """
    Decision Tree implementation according to CART tree growing algorithm.
    Interface is similar to sklearn's DecisionTreeRegressor implementation.
    Doesn't support: max_leaf_nodes, ccp_alpha, monotonic_cst.

    Args:
        criterion: Function that measures the quality of a split.
        splitter: The strategy used to choose the split at each node.
        max_depth: Maximum depth of the tree.
        max_features: Number of features to consider when looking for the best split.
        min_samples_split: Minimum number of samples required to split a node.
        min_samples_leaf: Minimum number of samples required to be at a leaf node.
        min_weight_fraction_leaf: The minimum weighted fraction of the sum total of weights (of all the input samples) required to be at a leaf node. Samples have equal weight when sample_weight is not provided.
        min_impurity_decrease: Impurity decrease criterion for node splitting.
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.
    """

    _parameter_constraints = {
        "criterion": ["squared_error", "absolute_error", "poisson"],
        "splitter": ["best", "random"],
        "max_depth": [Interval(int, 1, None, "left"), None],
        "max_features": ["sqrt", "log2", int, Interval(float, 0.0, 1.0, "right"), None],
        "min_samples_split": [
            Interval(int, 2, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ],
        "min_samples_leaf": [
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ],
        "min_weight_fraction_leaf": [Interval(float, 0.0, 0.5, "both")],
        "min_impurity_decrease": [Interval(float, 0.0, None, "left")],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        criterion: Literal[
            "squared_error", "absolute_error", "poisson"
        ] = "squared_error",
        splitter: Literal["best", "random"] = "best",
        max_depth: PositiveInt | None = None,
        max_features: Literal["sqrt", "log2"]
        | PositiveInt
        | PositiveFloat
        | None = None,
        min_samples_split: PositiveInt | PositiveFloat = 2,
        min_samples_leaf: PositiveInt | PositiveFloat = 1,
        min_weight_fraction_leaf: NonNegativeFloat = 0.0,
        min_impurity_decrease: NonNegativeFloat = 0.0,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ):
        super().__init__(verbose, random_state)

        # internally created
        self.tree_ = None
        self.max_features_ = None
        self.feature_importances_ = None
        self.n_features_in_ = None

        # ui
        self.criterion = criterion
        self.splitter = splitter
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.min_impurity_decrease = min_impurity_decrease

    def apply(self, x: Features) -> Int1D:
        """Return the index of the leaf that each sample is predicted as."""
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        x_node_id, _ = self.tree_.traverse(x)
        return x_node_id

    def cost_complexity_pruning_path(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
    ):
        raise NotImplementedError()

    def decision_path(self, x: Features) -> scipy.sparse.csr_matrix:
        """Return the decision path in the tree."""
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self.tree_.decision_path(x)

    def get_depth(self) -> PositiveInt:
        """Return the depth of the decision tree."""
        self._check_is_fitted()

        return self.tree_._max_depth

    def get_n_leaves(self) -> PositiveInt:
        """Return the number of leaves of the decision tree."""
        self._check_is_fitted()

        return self.tree_.n_leaves

    def _predict(self, x: Features) -> TargetValues:
        x_node_id, _ = self.tree_.traverse(x)
        preds = np.array([self.tree_.value[node_id] for node_id in x_node_id])
        return preds

    @_validate_params
    def fit(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)

        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            n_features = x.shape[1]
            match self.max_features:
                case None:
                    self.max_features_ = n_features
                case "sqrt":
                    self.max_features_ = np.sqrt(n_features)
                case "log2":
                    self.max_features_ = np.log2(n_features)
                case int() as val:
                    self.max_features_ = min(n_features, val)
                case float() as val:
                    self.max_features_ = int(n_features * val)

            if sample_weight is None:
                sample_weight = np.ones(x.shape[0], dtype=np.float64)

            criterion_ = _CRITERIONS[self.criterion]()
            self.tree_ = TreeGrower(
                criterion=criterion_,
                splitter=self.splitter,
                max_depth=self.max_depth,
                max_features=self.max_features_,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                min_weight_fraction_leaf=self.min_weight_fraction_leaf,
                min_impurity_decrease=self.min_impurity_decrease,
                random_state=self._rng,
                verbose=self.verbose,
            )
            self.tree_.fit(x, y, sample_weight)

            self.is_fitted_ = True

            return self


class DecisionTreeClassifier(BaseClassifier):
    """
    Decision Tree implementation according to CART tree growing algorithm.
    Interface is similar to sklearn's DecisionTreeClassifier implementation.

    Args:
        criterion: function that measures the quality of a split
        splitter: the strategy used to choose the split at each node
        max_depth: maximum depth of the tree
        max_features: number of features to consider when looking for the best split
        min_samples_split: minimum number of samples required to split a node
        min_samples_leaf: minimum number of samples required to be at a leaf node
        min_weight_fraction_leaf: The minimum weighted fraction of the sum total of weights (of all the input samples) required to be at a leaf node. Samples have equal weight when sample_weight is not provided.
        min_impurity_decrease: impurity decrease criterion for node splitting
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    _parameter_constraints = {
        "criterion": ["gini", "entropy", "log_loss"],
        "splitter": ["best", "random"],
        "max_depth": [Interval(int, 1, None, "left"), None],
        "max_features": ["sqrt", "log2", int, Interval(float, 0.0, 1.0, "right"), None],
        "min_samples_split": [
            Interval(int, 2, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ],
        "min_samples_leaf": [
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ],
        "min_weight_fraction_leaf": [Interval(float, 0.0, 0.5, "both")],
        "min_impurity_decrease": [Interval(float, 0.0, None, "left")],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        criterion: Literal["gini", "entropy", "log_loss"] = "gini",
        splitter: Literal["best", "random"] = "best",
        max_depth: PositiveInt | None = None,
        max_features: Literal["sqrt", "log2"] | int | float | None = None,
        min_samples_split: PositiveInt | PositiveFloat = 2,
        min_samples_leaf: PositiveInt | PositiveFloat = 1,
        min_weight_fraction_leaf: NonNegativeFloat = 0.0,
        min_impurity_decrease: NonNegativeFloat = 0.0,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ):
        super().__init__(verbose, random_state)

        # internally created
        self.classes_ = None
        self.n_classes_ = None
        self.tree_ = None
        self.max_features_ = None
        self.feature_importances_ = None
        self.n_features_in_ = None

        # ui
        self.criterion = criterion
        self.splitter = splitter
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.min_impurity_decrease = min_impurity_decrease

    def apply(self, x: Features) -> Int1D:
        """Return the index of the leaf that each sample is predicted as."""
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        x_node_id, _ = self.tree_.traverse(x)
        return x_node_id

    def cost_complexity_pruning_path(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
    ):
        raise NotImplementedError()

    def decision_path(self, x: Features) -> scipy.sparse.csr_matrix:
        """Return the decision path in the tree."""
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self.tree_.decision_path(x)

    def get_depth(self) -> PositiveInt:
        """Return the depth of the decision tree."""
        self._check_is_fitted()

        return self.tree_._max_depth

    def get_n_leaves(self) -> PositiveInt:
        """Return the number of leaves of the decision tree."""
        self._check_is_fitted()

        return self.tree_.n_leaves

    def _predict(self, x: Features) -> TargetLabels:
        proba = self._predict_proba(x)
        class_idx = np.argmax(proba, axis=1)
        return self.classes_[class_idx]

    def _predict_proba(self, x: Features) -> Probs2D:
        """
        Returns probabilities of shape (n_samples, n_classes)
        """
        x_node_id, _ = self.tree_.traverse(x)
        proba = np.array([self.tree_.value[node_id] for node_id in x_node_id])
        return proba

    def _predict_log_proba(self, x: Features) -> Probs2D:
        """
        Returns log-probabilities of shape (n_samples, n_classes)
        """
        proba = self._predict_proba(x)
        proba_clip = np.clip(proba, a_min=EPS.SMOOTH, a_max=None)
        log_proba = np.log(proba_clip)
        return log_proba

    @_validate_params
    def fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)

        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            self.classes_ = np.unique(y)
            self.n_classes_ = self.classes_.size

            n_features = x.shape[1]
            match self.max_features:
                case None:
                    self.max_features_ = n_features
                case "sqrt":
                    self.max_features_ = np.sqrt(n_features)
                case "log2":
                    self.max_features_ = np.log2(n_features)
                case int() as val:
                    self.max_features_ = min(n_features, val)
                case float() as val:
                    self.max_features_ = int(n_features * val)

            match self.criterion:
                case "gini":
                    criterion_ = _CRITERIONS["gini"](n_classes=self.n_classes_)
                case "entropy" | "log_loss":
                    criterion_ = _CRITERIONS["entropy"](n_classes=self.n_classes_)

            if sample_weight is None:
                sample_weight = np.ones(x.shape[0], dtype=np.float64)

            self.tree_ = TreeGrower(
                criterion=criterion_,
                splitter=self.splitter,
                max_depth=self.max_depth,
                max_features=self.max_features_,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                min_weight_fraction_leaf=self.min_weight_fraction_leaf,
                min_impurity_decrease=self.min_impurity_decrease,
                random_state=self._rng,
                verbose=self.verbose,
            )
            self.tree_.fit(x, y, sample_weight)

            self.is_fitted_ = True

            return self
