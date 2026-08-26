from typing import Literal

import numpy as np
import scipy

from mlkit.utils._logging import scope_logger_level
from mlkit.utils._typing import (
    Features,
    Int1D,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    RandomStateType,
    Samples1D,
    TargetLabels,
    TargetValues,
    VerboseType,
)
from mlkit.utils._validation import Interval

from ._criterion import _CRITERIONS
from ._grower import TreeGrower


class BaseDecisionTree:
    """Base Decision Tree interface for shared functionality between DTR and DTC."""

    _parameter_constraints = {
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
            "squared_error", "absolute_error", "poisson", "gini", "entropy", "log_loss"
        ],
        splitter: Literal["best", "random"],
        max_depth: PositiveInt | None,
        max_features: Literal["sqrt", "log2"] | PositiveInt | PositiveFloat | None,
        min_samples_split: PositiveInt | PositiveFloat,
        min_samples_leaf: PositiveInt | PositiveFloat,
        min_weight_fraction_leaf: NonNegativeFloat,
        min_impurity_decrease: NonNegativeFloat,
        random_state: RandomStateType,
        verbose: VerboseType,
    ):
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
        self.random_state = random_state
        self.verbose = verbose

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

    def _fit(
        self,
        x: Features,
        y: TargetLabels | TargetValues,
        sample_weight: Samples1D | None,
    ) -> None:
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

            match self.criterion:
                case "squared_error" | "absolute_error" | "poisson":
                    criterion_ = _CRITERIONS[self.criterion]()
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

            self._compute_feature_importance(n_features)

            self.is_fitted_ = True

    def _compute_feature_importance(self, n_features: PositiveInt) -> None:
        importances = np.zeros(n_features, dtype=np.float64)

        total_weight = self.tree_.weighted_n_node_samples[0]
        # iterate over all nodes
        for node_id, feature in enumerate(self.tree_.feature):
            # skip leaves
            if feature < 0:
                continue

            left_child = self.tree_.children_left[node_id]
            right_child = self.tree_.children_right[node_id]

            node_weight = self.tree_.weighted_n_node_samples[node_id]
            parent_impurity = self.tree_.impurity[node_id]

            left_weight = self.tree_.weighted_n_node_samples[left_child]
            left_impurity = self.tree_.impurity[left_child]

            right_weight = self.tree_.weighted_n_node_samples[right_child]
            right_impurity = self.tree_.impurity[right_child]

            # reconstruct the node's split impurity
            split_impurity = (
                left_weight * left_impurity + right_weight * right_impurity
            ) / node_weight

            weighted_impurity_decrease = (parent_impurity - split_impurity) * (
                node_weight / total_weight
            )

            importances[feature] += weighted_impurity_decrease

        # normalize
        total_importances = importances.sum()
        if total_importances > 0.0:
            importances /= total_importances

        self.feature_importances_ = importances
