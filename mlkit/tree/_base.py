from typing import ClassVar, Literal

import numpy as np
import scipy
from numpy.typing import ArrayLike

from mlkit.base import _EstimatorProtocol
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._ops import safe_divide
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    RandomStateType,
    VerboseType,
)
from mlkit.utils._validation import Interval

from ._grower._grower_tree import TreeGrower


class BaseDecisionTree(_EstimatorProtocol):
    """Abstract Decision Tree (DT) implementation.

    Args:
        criterion: The function to measure the quality of a split.
            - `"squared_error"`: Regression criterion. MSE, which is equal to variance reduction as feature selection criterion and minimizes the L2 loss using the mean of each terminal node
            - `"absolute_error"`: Regression criterion. MAE, which minimizes the L1 loss using the median of each terminal node
            - `"poisson"`: Regression criterion. Uses reduction in Poisson deviance to find splits, using the mean of each terminal node
            - `"gini"`: Classification criterion. Gini impurity
            - `"entropy"` or `"log_loss"`: Classification criterion. Shannon information gain
        splitter: The strategy used to choose the split at each node.
            - `"best"`: Choose the best split
            - `"random"`: Choose the best random split among considered features for this split
        max_depth: The maximum depth of the tree. If `None`, then nodes are expanded until all leaves are pure or until all leaves contain less than `min_samples_split` samples.
        max_features: The number of features to consider when looking for the best split.
            If `int`, then consider `max_features` features at each split
            If `float`, then `max_features` is a fraction and `max(1, int(max_features * n_features_in_))` features are considered at each split
            If `"sqrt"`, then `max_features=sqrt(n_features)`
            If `"log2"`, then `max_features=log2(n_features)`
            If `None`, then `max_features=n_features`
        min_samples_split: The minimum number of samples required to split an internal node.
            If `int`, then consider `min_samples_split` as the minimum number
            If `float`, then `min_samples_split` is a fraction and `ceil(min_samples_split * n_samples)` are the minimum number of samples for each split
        min_samples_leaf: The minimum number of samples required to be at a leaf node. A split point at any depth will only be considered if it leaves at least `min_samples_leaf` training samples in each of the left and right branches. This may have the effect of smoothing the model, especially in regression.
            If `int`, then consider `min_samples_leaf` as the minimum number
            If `float`, then `min_samples_leaf` is a fraction and `ceil(min_samples_leaf * n_samples)` are the minimum number of samples for each node
        min_weight_fraction_leaf: The minimum weighted fraction of the sum total of weights (of all the input samples) required to be at a leaf node. Samples have equal weight when `sample_weight` is not provided.
        min_impurity_decrease: A node will be split if this split induces a decrease of the impurity greater than or equal to this value. The weighted impurity decrease equation is the following:
            $$\frac{N_t}{N} \cdot (\text{impurity} - \frac{N_{t_R}}{N_t} \cdot \text{right\_impurity} - \frac{N_{t_L}}{N_t} \cdot \text{left\_impurity})$$
            where `N` is the total number of samples, `N_t` is the number of samples at the current node, `N_t_L` is the number of samples in the left child, and `N_t_R` is the number of samples in the right child.
            `N`, `N_t`, `N_t_R` and `N_t_L` all refer to the weighted sum, if `sample_weight` is passed.
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.

    Attributes:
        max_features_: Effective number of maximum features.
        min_samples_split_: Effective number of `min_samples_split`.
        min_samples_leaf_: Effective number of `min_samples_leaf`.
        tree_: Grown tree object.
        feature_importances_: Feature importances of shape `(n_features,)`.
    """

    _parameter_constraints: ClassVar[dict] = {
        "splitter": ("best", "random"),
        "max_depth": (Interval(int, 1, None, "left"), None),
        "max_features": (
            "sqrt",
            "log2",
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
            None,
        ),
        "min_samples_split": (
            Interval(int, 2, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ),
        "min_samples_leaf": (
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ),
        "min_weight_fraction_leaf": (Interval(float, 0.0, 0.5, "both"),),
        "min_impurity_decrease": (Interval(float, 0.0, None, "left"),),
        "random_state": (RandomStateType,),
        "verbose": (VerboseType,),
    }

    max_features_: int
    min_samples_split_: int
    min_samples_leaf_: int
    tree_: TreeGrower
    feature_importances_: Float1D

    def __init__(
        self,
        criterion: Literal[
            "squared_error", "absolute_error", "poisson", "gini", "entropy", "log_loss"
        ],
        splitter: Literal["best", "random"],
        max_depth: int | None,
        max_features: Literal["sqrt", "log2"] | int | float | None,
        min_samples_split: int | float,
        min_samples_leaf: int | float,
        min_weight_fraction_leaf: float,
        min_impurity_decrease: float,
        random_state: RandomStateType,
        verbose: VerboseType,
    ) -> None:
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

    def _init_parameters(self, x: Float2D) -> None:
        """Initialize shared DT parameters."""
        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
            n_samples, n_features = x.shape

            match self.max_features:
                case None:
                    self.max_features_ = n_features
                case "sqrt":
                    self.max_features_ = np.sqrt(n_features)
                case "log2":
                    self.max_features_ = np.log2(n_features)
                case int():
                    if self.max_features > n_features:
                        scope_logger.warning(
                            f"Expected max_features <= n_features with n_features={n_features}, got {self.max_features}"
                        )

                    self.max_features_ = min(n_features, self.max_features)
                case float():
                    self.max_features_ = max(1, int(n_features * self.max_features))

            match self.min_samples_split:
                case int():
                    self.min_samples_split_ = self.min_samples_split
                case float():
                    self.min_samples_split_ = int(
                        np.ceil(self.min_samples_split * n_samples)
                    )

            match self.min_samples_leaf:
                case int():
                    self.min_samples_leaf_ = self.min_samples_leaf
                case float():
                    self.min_samples_leaf_ = int(
                        np.ceil(self.min_samples_leaf * n_samples)
                    )

    def _compute_feature_importance(self, n_features: int) -> None:
        importances = np.zeros(n_features, dtype=np.float64)
        total_weight = self.tree_.weighted_n_node_samples_[0]

        # iterate over all nodes
        for node_id, feature in enumerate(self.tree_.feature_):
            # skip leaves
            if feature == -2:
                continue

            child_l = self.tree_.children_left_[node_id]
            child_r = self.tree_.children_right_[node_id]

            node_weight = self.tree_.weighted_n_node_samples_[node_id]
            impurity_p = self.tree_.impurity_[node_id]

            weight_l = self.tree_.weighted_n_node_samples_[child_l]
            impurity_l = self.tree_.impurity_[child_l]

            weight_r = self.tree_.weighted_n_node_samples_[child_r]
            impurity_r = self.tree_.impurity_[child_r]

            # reconstruct the node's split impurity
            split_impurity = (
                weight_l * impurity_l + weight_r * impurity_r
            ) / node_weight

            weighted_impurity_decrease = (impurity_p - split_impurity) * (
                node_weight / total_weight
            )

            importances[feature] += weighted_impurity_decrease

        # normalize
        total_importances = importances.sum()
        importances = safe_divide(importances, total_importances, fill_val=0.0)

        self.feature_importances_ = importances

    def get_depth(self) -> int:
        """Returns the depth of the decision tree."""
        self._check_is_fitted()

        return self.tree_.depth_

    def get_n_leaves(self) -> int:
        """Returns the number of leaves of the decision tree."""
        self._check_is_fitted()

        return self.tree_.n_leaves_

    def apply(self, x: ArrayLike) -> Int1D:
        """Returns the index of the leaf that each sample is predicted as."""
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x)

        x_node_id, _ = self.tree_.traverse(x_arr)
        return x_node_id

    def decision_path(self, x: ArrayLike) -> scipy.sparse.csr_matrix:
        """Returns the decision path in the tree."""
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x)

        return self.tree_.decision_path(x_arr)
