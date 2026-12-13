from collections.abc import Mapping
from typing import Any, ClassVar, Literal

import numpy as np

from mlkit.base import BaseClassifier, ProbabilityMixin
from mlkit.utils._ops import NumericalConstants, compute_class_weight
from mlkit.utils._typing import (
    ClassLabel,
    Float1D,
    Float2D,
    Int1D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)

from ._base import BaseDecisionTree
from ._grower._criterion import _CRITERIONS
from ._grower._grower_tree import TreeGrower


class DecisionTreeClassifier(BaseClassifier, BaseDecisionTree, ProbabilityMixin):
    r"""Decision Tree Classifier (DTC) implementation.

    Args:
        criterion: The function to measure the quality of a split.
            - `"gini"`: Gini impurity
            - `"entropy"` or `"log_loss"`: Shannon information gain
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
        class_weight: Weights associated with classes in the form `{class_label: weight}`. If not given, all classes are supposed to have weight one. The `"balanced"` mode uses the values of `y` to automatically adjust weights inversely proportional to class frequencies in the input data as `n_samples / (n_classes * np.bincount(y))`. Note that these weights will be multiplied with `sample_weight` (passed through the `fit` method) if `sample_weight` is specified.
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
        "criterion": ["gini", "entropy", "log_loss"],
        "class_weight": [Mapping[ClassLabel, float], "balanced", None],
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
        class_weight: Mapping[ClassLabel, float] | Literal["balanced"] | None = None,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        BaseClassifier.__init__(self)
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
        self.class_weight = class_weight

    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None:
        n_features = x.shape[1]
        y_float = y.astype(np.float64)
        sample_weight = sample_weight * compute_class_weight(
            class_weight_meta=self.class_weight,
            y=self.classes_[y],
            classes=self.classes_,
        )

        self._init_parameters(x)

        match self.criterion:
            case "gini":
                _criterion = _CRITERIONS["gini"](n_classes=self.n_classes_)
            case "entropy" | "log_loss":
                _criterion = _CRITERIONS["entropy"](n_classes=self.n_classes_)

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
        self.tree_.grow(x, y_float, sample_weight)

        self._compute_feature_importance(n_features)

    def _predict(self, x: Float2D) -> Int1D:
        proba = self._predict_proba(x)
        return np.argmax(proba, axis=-1)

    def _predict_proba(self, x: Float2D) -> Float2D:
        x_node_id, _ = self.tree_.traverse(x)
        proba = np.array([self.tree_.node_value_[node_id] for node_id in x_node_id])
        return proba

    def _predict_log_proba(self, x: Float2D) -> Float2D:
        proba = self._predict_proba(x)
        proba_clip = np.clip(proba, NumericalConstants.EPS_64, None)
        log_proba = np.log(proba_clip)
        return log_proba
