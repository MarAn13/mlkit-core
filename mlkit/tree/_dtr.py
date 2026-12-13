from typing import Any, ClassVar, Literal

import numpy as np

from mlkit.base import BaseRegressor
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)

from ._base import BaseDecisionTree
from ._grower._criterion import _CRITERIONS
from ._grower._grower_tree import TreeGrower


class DecisionTreeRegressor(BaseRegressor, BaseDecisionTree):
    r"""Decision Tree Regressor (DTR) implementation.

    Args:
        criterion: The function to measure the quality of a split.
            - `"squared_error"`: MSE, which is equal to variance reduction as feature selection criterion and minimizes the L2 loss using the mean of each terminal node.
            - `"absolute_error"`: MAE, which minimizes the L1 loss using the median of each terminal node.
            - `"poisson"`: Uses reduction in Poisson deviance to find splits, using the mean of each terminal node.
        splitter: The strategy used to choose the split at each node.
            - `"best"`: Choose the best split
            - `"random"`: Choose the best random split among considered features for this split
        max_depth: The maximum depth of the tree. If `None`, then nodes are expanded until all leaves are pure or until all leaves contain less than `min_samples_split` samples.
        max_features: The number of features to consider when looking for the best split.
            - If `int`, then consider `max_features` features at each split
            - If `float`, then `max_features` is a fraction and `max(1, int(max_features * n_features_in_))` features are considered at each split
            - If `"sqrt"`, then `max_features=sqrt(n_features)`
            - If `"log2"`, then `max_features=log2(n_features)`
            - If `None`, then `max_features=n_features`
        min_samples_split: The minimum number of samples required to split an internal node.
            - If `int`, then consider `min_samples_split` as the minimum number
            - If `float`, then `min_samples_split` is a fraction and `ceil(min_samples_split * n_samples)` are the minimum number of samples for each split
        min_samples_leaf: The minimum number of samples required to be at a leaf node. A split point at any depth will only be considered if it leaves at least `min_samples_leaf` training samples in each of the left and right branches. This may have the effect of smoothing the model, especially in regression.
            - If `int`, then consider `min_samples_leaf` as the minimum number
            - If `float`, then `min_samples_leaf` is a fraction and `ceil(min_samples_leaf * n_samples)` are the minimum number of samples for each node
        min_weight_fraction_leaf: The minimum weighted fraction of the sum total of weights (of all the input samples) required to be at a leaf node. Samples have equal weight when `sample_weight` is not provided.
        min_impurity_decrease: A node will be split if this split induces a decrease of the impurity greater than or equal to this value. The weighted impurity decrease equation is the following:

            $$
            \frac{N_t}{N} \cdot (\text{impurity} - \frac{N_{t_R}}{N_t} \cdot \text{right\_impurity} - \frac{N_{t_L}}{N_t} \cdot \text{left\_impurity})
            $$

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

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        **BaseDecisionTree._parameter_constraints,
        "criterion": ["squared_error", "absolute_error", "poisson"],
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
        BaseRegressor.__init__(self)
        BaseDecisionTree.__init__(
            self,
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

        self.criterion = criterion

    def _fit(self, x: Float2D, y: Float1D, sample_weight: Float1D) -> None:
        n_features = x.shape[1]

        self._init_parameters(x)
        _criterion = _CRITERIONS[self.criterion]()

        self.tree_ = TreeGrower(
            criterion=_criterion,
            splitter=self.splitter,
            max_depth=self.max_depth,
            max_features=self.max_features_,
            min_samples_split=self.min_samples_split_,
            min_samples_leaf=self.min_samples_leaf_,
            min_weight_fraction_leaf=self.min_weight_fraction_leaf,
            min_impurity_decrease=self.min_impurity_decrease,
            random_state=self._rng,
        )
        self.tree_.grow(x, y, sample_weight)

        self._compute_feature_importance(n_features)

    def _predict(self, x: Float2D) -> Float1D:
        x_node_id, _ = self.tree_.traverse(x)
        preds = np.array(
            [self.tree_.node_value_[node_id] for node_id in x_node_id], dtype=np.float64
        )
        return preds
