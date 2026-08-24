from dataclasses import dataclass
from typing import Literal, Self

import graphviz
import matplotlib
import numpy as np
import scipy

from mlkit.utils._logging import scope_logger_level
from mlkit.utils._ops import EPS, safe_divide
from mlkit.utils._typing import (
    Features,
    Features1D,
    Float1D,
    Float2D,
    Int1D,
    Int2D,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    RandomStateType,
    Samples1D,
    TargetLabels,
    TargetValues,
    VerboseLevel,
    VerboseType,
)

from ._criterion import (
    BaseCriterion,
    BaseRegressionCriterion,
    BaseClassificationCriterion,
)
from ._ops import _numba_make_histogram


class TreeGrower:
    """Tree grower implementation. Leaves are grown via depth-wise growing algorithm (CART).

    Args:
        criterion: BaseCriterion to measure the quality of a split.
        splitter: The strategy used to choose the split at each node.
        max_depth: The maximum depth of each tree. The depth of a tree is the number of edges to go from the root to the deepest leaf.
        max_features: Proportion of randomly chosen features in each and every node split. This is a form of regularization, smaller values make the trees weaker learners and might prevent overfitting.
        min_samples_split: Minimum number of samples required to split a node.
        min_samples_leaf: The minimum number of samples per leaf.
        min_weight_fraction_leaf: The minimum weighted fraction of the sum total of weights (of all the input samples) required to be at a leaf node. Samples have equal weight when sample_weight is not provided.
        min_impurity_decrease: Impurity decrease criterion for node splitting.
        verbose: The verbosity level. If not zero, print some information about the fitting process. 1 prints only summary info, 2 prints info per iteration.
        random_state: Controls the randomness of the estimator.
    """

    @dataclass(slots=True, frozen=True)
    class Split:
        impurity: float = np.inf
        feature: int | None = None
        threshold: float | None = None
        mask_child_left: np.ndarray | None = None
        mask_child_right: np.ndarray | None = None

    def __init__(
        self,
        criterion: BaseCriterion,
        splitter: Literal["best", "random"],
        max_depth: PositiveInt | None,
        max_features: PositiveInt,
        min_samples_split: PositiveInt | PositiveFloat,
        min_samples_leaf: PositiveInt | PositiveFloat,
        min_weight_fraction_leaf: NonNegativeFloat,
        min_impurity_decrease: NonNegativeFloat,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ):
        # internally created
        self.max_features_ = None
        self.feature_importances_ = None
        self.n_features_in_ = None
        self.n_node_samples = None
        self.weighted_n_node_samples = None
        self.value = None
        self.children_left = None
        self.children_right = None
        self.impurity = None
        self.feature = None
        self.threshold = None

        self._rng = None
        self._verbose = None
        self._max_depth = None  # track actual max_depth of the tree
        self.n_leaves = 0
        self.is_classification_ = None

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

    def decision_path(self, x: Features) -> scipy.sparse.csr_matrix:
        """Return the decision path in the tree."""
        _, x_node_path = self.traverse(x, record_path=True)
        n_samples, n_nodes = x.shape[0], self._node_id_last + 1
        csr_row, csr_col = [], []
        for i, node_path in enumerate(x_node_path):
            csr_row += [i] * len(node_path)
            csr_col += node_path

        csr_data = np.full((len(csr_row)), 1, dtype=int)
        csr_path = scipy.sparse.csr_matrix(
            (csr_data, (csr_row, csr_col)), shape=(n_samples, n_nodes)
        )
        return csr_path

    def fit(
        self, x: Features, y: TargetLabels | TargetValues, sample_weight: Samples1D
    ) -> Self:
        self._verbose = VerboseLevel(self.verbose)
        self._rng = np.random.default_rng(self.random_state)

        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            if isinstance(self.criterion, BaseClassificationCriterion):
                self.is_classification_ = True
            else:
                self.is_classification_ = False

            self._fit_cart(x, y, sample_weight)

            return self

    def _fit_cart(self, x: Features, y: TargetLabels, sample_weight: Samples1D) -> None:
        """Fit using CART algorithm."""
        n_features = x.shape[1]

        # reset params
        self._max_depth = 0
        self.n_leaves = 0
        self.n_node_samples = []
        self.weighted_n_node_samples = []
        self.value = []
        self.children_left = []
        self.children_right = []
        self.impurity = []
        self.feature = []
        self.threshold = []
        self._reset_node_id()

        self._split(x, y, sample_weight, None, 0)
        # per node statistics
        self.n_node_samples = np.array(self.n_node_samples)
        self.weighted_n_node_samples = np.array(self.weighted_n_node_samples)
        self.value = np.array(self.value)
        self.children_left = np.array(self.children_left)
        self.children_right = np.array(self.children_right)
        self.impurity = np.array(self.impurity)
        self.feature = np.array(self.feature)
        self.threshold = np.array(self.threshold)

        self.n_features_in_ = n_features
        self._compute_feature_importance(n_features)

    def _split(
        self,
        x: Features,
        y: TargetLabels | TargetValues,
        sample_weight: Samples1D,
        parent_id: NonNegativeInt | None,
        depth: NonNegativeInt,
    ) -> None:
        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
            self._max_depth = max(self._max_depth, depth)

            # identify node
            node_id = self._get_node_id()
            if parent_id is not None and self.children_left[parent_id] is None:
                self.children_left[parent_id] = node_id
            elif parent_id is not None:
                self.children_right[parent_id] = node_id

            node_samples = x.shape[0]
            node_weight = sample_weight.sum()
            node_value = self.criterion.node_value(y, sample_weight)

            if self.is_classification_:
                node_impurity = self.criterion.impurity(node_value)
            else:
                node_impurity = self.criterion.impurity(y, node_value, sample_weight)

            is_pure_node = self.criterion.is_pure_node(node_value, node_impurity)

            self.n_node_samples.append(node_samples)
            self.weighted_n_node_samples.append(node_weight)
            self.value.append(node_value)
            self.impurity.append(node_impurity)

            # split stopping criteria
            if (
                is_pure_node
                or node_samples < self.min_samples_split
                or (self.max_depth is not None and depth == self.max_depth)
            ):
                self.feature.append(-2)
                self.threshold.append(-2)
                self.children_left.append(-1)
                self.children_right.append(-1)
                self.n_leaves += 1
                return

            # select split
            features_all = np.arange(x.shape[1])
            features_chosen = self._rng.choice(
                features_all, replace=False, size=self.max_features
            )
            best_split = self.Split()
            for feature in features_chosen:
                x_feat = x[:, feature]

                # sort values for convenient threshold processing in the future
                sort_idx = np.argsort(x_feat)
                x_sorted = x_feat[sort_idx]
                y_sorted = y[sort_idx]
                w_sorted = sample_weight[sort_idx]

                # filter for unique values (avoid splits between identical values)
                split_mask = x_sorted[1:] != x_sorted[:-1]
                if not split_mask.any():
                    continue

                thresholds = (x_sorted[1:] + x_sorted[:-1]) / 2.0

                match self.splitter:
                    case "best":
                        condition_mask = split_mask
                    case "random":
                        min_val, max_val = x_feat.min(), x_feat.max()
                        if min_val == max_val:
                            continue

                        rand_val = self._rng.uniform(min_val, max_val, size=1)[0]
                        # threshold position
                        pos = np.searchsorted(x_sorted, rand_val)
                        if pos == 0 or pos == len(x_sorted):
                            continue

                        # get the threshold position
                        # discard if not unique
                        condition_mask = (
                            np.arange(len(x_sorted) - 1) == (pos - 1)
                        ) & split_mask
                        if not condition_mask.any():
                            continue

                # pre-compute left/right samples/weights for a possible split
                cum_samples_l = np.arange(1, len(x_sorted))
                cum_samples_r = len(x_sorted) - cum_samples_l
                cum_weight = np.cumsum(w_sorted)
                cum_weight_l = cum_weight[:-1]
                cum_weight_r = node_weight - cum_weight_l

                # filter based on stopping criteria
                final_splits_mask = (
                    condition_mask
                    & (cum_samples_l >= self.min_samples_leaf)
                    & (cum_samples_r >= self.min_samples_leaf)
                    & (
                        cum_weight_l / self.weighted_n_node_samples[0]
                        >= self.min_weight_fraction_leaf
                    )
                    & (
                        cum_weight_r / self.weighted_n_node_samples[0]
                        >= self.min_weight_fraction_leaf
                    )
                )

                if not np.any(final_splits_mask):
                    continue

                w_l = cum_weight_l[final_splits_mask]
                w_r = cum_weight_r[final_splits_mask]

                all_indices = np.arange(len(x_sorted) - 1)

                best_idx, split_impurity = self._evaluate_split(
                    y_sorted, w_sorted, final_splits_mask, w_l, w_r, all_indices
                )

                weighted_impurity_decrease = (
                    self.impurity[node_id] - split_impurity
                ) * (node_weight / self.weighted_n_node_samples[0])
                if weighted_impurity_decrease < self.min_impurity_decrease:
                    continue

                if split_impurity < best_split.impurity:
                    # process the best split selected
                    best_global_idx = all_indices[final_splits_mask][best_idx]
                    best_threshold = thresholds[best_global_idx]

                    mask_child_l = x_feat <= best_threshold
                    mask_child_r = ~mask_child_l

                    best_split = self.Split(
                        impurity=split_impurity,
                        feature=feature,
                        threshold=best_threshold,
                        mask_child_left=mask_child_l,
                        mask_child_right=mask_child_r,
                    )

                scope_logger.debug(
                    f"Split checked | Feature: {feature} | Children impurity: {split_impurity:.6f} | Threshold: {best_threshold:.6f}"
                )

            # check if any split was produced
            if best_split.impurity == np.inf:
                self.feature.append(-2)
                self.threshold.append(-2)
                self.children_left.append(-1)
                self.children_right.append(-1)
                self.n_leaves += 1
                return

            scope_logger.info(
                f"Best Split | Feature: {best_split.feature} | Children impurity: {best_split.impurity:.6f} | Threshold: {best_split.threshold:.6f}"
            )

            self.feature.append(best_split.feature)
            self.threshold.append(best_split.threshold)
            mask_child_l, mask_child_r = (
                best_split.mask_child_left,
                best_split.mask_child_right,
            )
            # artificially expand arrays (will be populated later)
            self.children_left.append(None)
            self.children_right.append(None)

            self._split(
                x[mask_child_l],
                y[mask_child_l],
                sample_weight[mask_child_l],
                node_id,
                depth + 1,
            )
            self._split(
                x[mask_child_r],
                y[mask_child_r],
                sample_weight[mask_child_r],
                node_id,
                depth + 1,
            )

    def _evaluate_split(
        self,
        y_sorted: TargetLabels | TargetValues,
        w_sorted: Float1D,
        final_splits_mask: np.ndarray[tuple[int], bool],
        w_l: Float1D,
        w_r: Float1D,
        all_indices: Int1D,
    ) -> tuple[NonNegativeInt, float]:
        """Compute the best impurity of children along possible feature splits."""
        if self.is_classification_:
            n_classes = self.criterion.n_classes
            # vectorized class-wise approach
            one_hot_y = np.eye(n_classes)[y_sorted]
            weighted_one_hot = one_hot_y * w_sorted[:, np.newaxis]
            cum_bincount = np.cumsum(weighted_one_hot, axis=0)

            class_counts_l = cum_bincount[:-1][final_splits_mask]
            class_counts_r = cum_bincount[-1] - class_counts_l

            props_l = class_counts_l / w_l[:, np.newaxis]
            props_r = class_counts_r / w_r[:, np.newaxis]

            impurity_l = self.criterion.impurity(props_l)
            impurity_r = self.criterion.impurity(props_r)

            child_impurities = self._get_children_impurity(
                impurity_l, impurity_r, w_l, w_r
            )
        else:
            child_impurities = []
            valid_indices = all_indices[final_splits_mask]

            for idx in valid_indices:
                y_l, y_r = y_sorted[: idx + 1], y_sorted[idx + 1 :]
                w_l_node, w_r_node = w_sorted[: idx + 1], w_sorted[idx + 1 :]

                val_l = self.criterion.node_value(y_l, w_l_node)
                val_r = self.criterion.node_value(y_r, w_r_node)

                imp_l = self.criterion.impurity(y_l, val_l, w_l_node)
                imp_r = self.criterion.impurity(y_r, val_r, w_r_node)

                child_imp = self._get_children_impurity(
                    imp_l, imp_r, w_l_node.sum(), w_r_node.sum()
                )
                child_impurities.append(child_imp)

            child_impurities = np.array(child_impurities)

        best_idx = int(np.argmin(child_impurities))
        return best_idx, float(child_impurities[best_idx])

    def _get_children_impurity(
        self,
        impurity_l: float | Float1D,
        impurity_r: float | Float1D,
        weight_l: float | Float1D,
        weight_r: float | Float1D,
    ) -> float | Float1D:
        """Calculate the impurity of node children. Supports both scalar and vectorized input."""
        return safe_divide(
            weight_l * impurity_l + weight_r * impurity_r,
            weight_l + weight_r,
            fill_val=0.0,
        )

    def traverse(
        self, x: Features, record_path: bool = False
    ) -> tuple[Int1D, list[list[int]]]:
        """Returns resulting node_id for each sample by traversing the tree. Iterative approach is used to avoid recursion depth limit on big trees.

        Args:
            x: features
            record_path: whether to record node path
        """
        n_samples = x.shape[0]
        x_node_id = np.full((n_samples), -1, dtype=np.int64)
        x_node_path = [[] for _ in range(n_samples)]

        stack = [(0, np.arange(n_samples, dtype=np.int64))]  # node_id mask_indices
        while len(stack) > 0:
            node_id, indices = stack.pop()
            if record_path:
                for index in indices:
                    x_node_path[index].append(node_id)

            feature = self.feature[node_id]
            threshold = self.threshold[node_id]
            child_left = self.children_left[node_id]
            child_right = self.children_right[node_id]
            # leaf node
            if child_left == child_right:
                x_node_id[indices] = node_id
                continue

            mask_child_l = x[indices, feature] <= threshold
            mask_child_r = ~mask_child_l
            # reverse order because of stack
            stack.append((child_right, indices[mask_child_r]))
            stack.append((child_left, indices[mask_child_l]))

        return x_node_id, x_node_path

    def _compute_feature_importance(self, n_features: NonNegativeInt) -> None:
        importances = np.zeros(n_features, dtype=np.float64)

        total_weight = self.weighted_n_node_samples[0]
        # iterate over all nodes
        for node_id, feature in enumerate(self.feature):
            # skip leaves
            if feature < 0:
                continue

            left_child = self.children_left[node_id]
            right_child = self.children_right[node_id]

            node_weight = self.weighted_n_node_samples[node_id]
            parent_impurity = self.impurity[node_id]

            left_weight = self.weighted_n_node_samples[left_child]
            left_impurity = self.impurity[left_child]

            right_weight = self.weighted_n_node_samples[right_child]
            right_impurity = self.impurity[right_child]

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

    def _get_node_id(self) -> NonNegativeInt:
        """Returns a unique node id."""
        self._node_id_last += 1
        return self._node_id_last

    def _reset_node_id(self) -> None:
        """Resets the node id counter."""
        self._node_id_last = -1

    def get_tree_view(
        self,
        cmap: str | matplotlib.colors.Colormap | None = None,
        precision: PositiveInt = 3,
    ) -> graphviz.Digraph:
        """Plots the tree structure onto a graph using graphviz."""
        graph = graphviz.Digraph()
        graph.attr(size="8,6", margin="0.5")

        criterion_class_name = self.criterion.__class__.__name__
        # snake case criterion name
        criterion_name = "".join(
            [f"_{c.lower()}" if c.isupper() else c for c in criterion_class_name]
        ).lstrip("_")

        # node coloring
        if self.is_classification_:
            n_classes = self.criterion.n_classes
            chosen_cmap = cmap if cmap is not None else "tab20"
            class_color_cmap = (
                chosen_cmap
                if isinstance(chosen_cmap, matplotlib.colors.Colormap)
                else matplotlib.colormaps[chosen_cmap]
            )
            class_color_index = np.linspace(0, 255, n_classes, dtype=np.int64)
            class_colors = [
                class_color_cmap(class_color_index[c])[:3] for c in range(n_classes)
            ]
            class_colors = (np.array(class_colors) * 255).astype(np.int64)
        else:
            chosen_cmap = cmap if cmap is not None else "Oranges"
            class_color_cmap = (
                chosen_cmap
                if isinstance(chosen_cmap, matplotlib.colors.Colormap)
                else matplotlib.colormaps[chosen_cmap]
            )

            # normalize
            val_min, val_max = self.value.min(), self.value.max()
            val_range = val_max - val_min if val_max != val_min else 1.0
            normalized_values = (self.value - val_min) / val_range

        stack = [(0, None)]  # node_id parent_id
        while len(stack) > 0:
            node_id, parent_id = stack.pop()

            feature = self.feature[node_id]
            threshold = np.round(self.threshold[node_id], decimals=precision)
            impurity = np.round(self.impurity[node_id], decimals=precision)

            child_l = self.children_left[node_id]
            child_r = self.children_right[node_id]

            node_desc = f"node #{node_id}"
            # not a leaf node
            if child_l != child_r:
                node_desc += f"\nx[{feature}] <= {threshold}"
            node_desc += f"\n{criterion_name} = {impurity}"

            samples = self.n_node_samples[node_id]
            if n_classes is not None:
                samples_repr = np.array2string(
                    samples, precision=precision, separator=", "
                )
                value = self.value[node_id]
                value_repr = np.array2string(value, precision=precision, separator=", ")
                node_desc += f"\nsamples = {samples_repr}\nvalue = {value_repr}"

                # set node coloring according to the prevailing class
                main_class_index = value.argmax()
                alpha = int(value[main_class_index] * 255)
                node_color_rgba = np.append(class_colors[main_class_index], alpha)
            else:
                value = np.round(self.value[node_id], decimals=precision)
                node_desc += f"\nsamples = {samples}\nvalue = {value}"

                # coloring with continuous gradient
                color_rgb = (
                    np.array(class_color_cmap(normalized_values[node_id])[:3]) * 255
                ).astype(int)
                node_color_rgba = np.append(color_rgb, 255)

            # RGBA to hexadecimal #RRGGBBAA
            node_fillcolor = f"#{node_color_rgba[0]:02x}{node_color_rgba[1]:02x}{node_color_rgba[2]:02x}{node_color_rgba[3]:02x}"
            graph.node(
                str(node_id),
                node_desc,
                shape="rectangle",
                style="filled",
                fillcolor=node_fillcolor,
            )

            # draw edges
            if parent_id is not None:
                if parent_id == 0:
                    label = "True" if node_id == 1 else "False"
                    graph.edge(str(parent_id), str(node_id), label=label)
                else:
                    graph.edge(str(parent_id), str(node_id))

            if child_l != child_r:
                # reverse order because it's a stack
                stack.append((child_r, node_id))
                stack.append((child_l, node_id))

        return graph


class HistTreeGrower:
    """Histogram-based tree grower.

    Args:
        max_depth: The maximum depth of each tree. The depth of a tree is the number of edges to go from the root to the deepest leaf.
        min_samples_leaf: The minimum number of samples per leaf.
        l2_regularization: The L2 regularization parameter penalizing leaves with small hessians. Use 0 for no regularization (default).
        max_features: Proportion of randomly chosen features in each and every node split. This is a form of regularization, smaller values make the trees weaker learners and might prevent overfitting.
        n_bins: The number of bins to use for non-missing values.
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
        random_state: Controls the randomness of the estimator.
    """

    @dataclass(slots=True, frozen=True)
    class Split:
        gain: float = -np.inf
        feature: int | None = None
        bin_idx: int | None = None

    def __init__(
        self,
        max_depth: PositiveInt | None = None,
        min_samples_leaf: PositiveInt | PositiveFloat = 20,
        l2_regularization: NonNegativeFloat = 0.0,
        max_features: PositiveFloat = 1.0,
        n_bins: PositiveInt = 255,
        categorical_features: np.ndarray | str = "from_dtype",
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ) -> None:
        # internal
        self.max_features_ = None
        self._rng = np.random.default_rng(random_state)
        self.is_fitted_ = False
        # ui
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.max_features = max_features
        self.n_bins = n_bins
        self.categorical_features = categorical_features
        self.random_state = random_state
        self.verbose = VerboseLevel(verbose)

    def fit(
        self,
        x_binned: Int2D,
        grad: Float1D,
        hessian: Float1D,
        sample_weight: Samples1D,
    ) -> Self:
        self._verbose = VerboseLevel(self.verbose)
        self._rng = np.random.default_rng(self.random_state)

        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            n_features = x_binned.shape[1]
            self.max_features_ = max(1, int(self.max_features * n_features))

            self._fit(x_binned, grad, hessian, sample_weight)

            self.is_fitted_ = True

            return self

    def _fit(
        self,
        x_binned: Int2D,
        grad: Float1D,
        hessian: Float1D,
        sample_weight: Samples1D,
    ) -> None:
        n_features = x_binned.shape[1]

        # reset params
        self.n_node_samples = []
        self.weighted_n_node_samples = []
        self.value = []
        self.children_left = []
        self.children_right = []
        self.feature = []
        self.threshold = []
        self._reset_node_id()

        grad_w = grad * sample_weight
        hessian_w = hessian * sample_weight
        indices = np.arange(len(x_binned), dtype=np.int64)
        self._split(x_binned, grad_w, hessian_w, sample_weight, indices, None, 0)

        # per node statistics
        self.n_node_samples = np.array(self.n_node_samples)
        self.weighted_n_node_samples = np.array(self.weighted_n_node_samples)
        self.value = np.array(self.value)
        self.children_left = np.array(self.children_left)
        self.children_right = np.array(self.children_right)
        self.feature = np.array(self.feature)
        self.threshold = np.array(self.threshold)

        self.n_features_in_ = n_features

    def _split(
        self,
        x_binned: Int2D,
        grad: Float1D,
        hessian: Float1D,
        sample_weight: Samples1D,
        indices: Int1D,
        parent_id: NonNegativeInt | None,
        depth: NonNegativeInt,
    ) -> None:
        # identify the node
        node_id = self._get_node_id()
        if parent_id is not None and self.children_left[parent_id] is None:
            self.children_left[parent_id] = node_id
        elif parent_id is not None:
            self.children_right[parent_id] = node_id

        node_samples = len(indices)
        node_weight = sample_weight[indices].sum()
        # Newton-Raphson step
        node_value = safe_divide(
            -np.sum(grad[indices]),
            np.sum(hessian[indices]) + self.l2_regularization,
            fill_val=0.0,
        )

        self.n_node_samples.append(node_samples)
        self.weighted_n_node_samples.append(node_weight)
        self.value.append(node_value)

        # split stopping criteria
        if (
            self.max_depth is not None and depth == self.max_depth
        ) or node_samples < self.min_samples_leaf * 2:
            self.feature.append(-2)
            self.threshold.append(-2)
            self.children_left.append(-1)
            self.children_right.append(-1)
            return

        # select split
        features_all = np.arange(x_binned.shape[1])
        features_chosen = self._rng.choice(
            features_all, replace=False, size=self.max_features_
        )

        # histograms
        hist_g, hist_h, hist_count = self._make_histogram(
            x_binned, grad, hessian, indices
        )
        cum_hist_g, cum_hist_h, cum_hist_count = [
            np.cumsum(hist, axis=-1) for hist in [hist_g, hist_h, hist_count]
        ]

        # vectorize the computations bin-wise
        all_g_left = cum_hist_g[:, :-1]
        all_h_left = cum_hist_h[:, :-1]
        all_samples_left = cum_hist_count[:, :-1]

        samples_left = all_samples_left[features_chosen]
        samples_right = cum_hist_count[features_chosen, -1:] - samples_left

        valid_mask = (samples_left >= self.min_samples_leaf) & (
            samples_right >= self.min_samples_leaf
        )

        if not valid_mask.any():
            self.feature.append(-2)
            self.threshold.append(-2)
            self.children_left.append(-1)
            self.children_right.append(-1)
            return

        g_left = all_g_left[features_chosen]
        g_right = cum_hist_g[features_chosen, -1:] - g_left

        h_left = all_h_left[features_chosen]
        h_right = cum_hist_h[features_chosen, -1:] - h_left

        denom_l = h_left + self.l2_regularization
        denom_r = h_right + self.l2_regularization
        denom_l_safe = np.where(denom_l == 0, 1.0, denom_l)
        denom_r_safe = np.where(denom_r == 0, 1.0, denom_r)

        # gain formula from impurity reduction with Newton-Raphson as a step
        # don't include the constant parent gain for optimization
        gain = np.where(
            valid_mask,
            (g_left**2) / denom_l_safe + (g_right**2) / denom_r_safe,
            -np.inf,
        )

        best_bin_idx_per_feature = np.argmax(gain, axis=-1)
        gain_per_feature = gain[
            np.arange(len(features_chosen)), best_bin_idx_per_feature
        ]
        best_feat_idx = np.argmax(gain_per_feature)
        best_feat_gain = gain_per_feature[best_feat_idx]

        # check if any split was produced
        if best_feat_gain <= 0.0 or best_feat_gain == -np.inf:
            self.feature.append(-2)
            self.threshold.append(-2)
            self.children_left.append(-1)
            self.children_right.append(-1)
            return

        best_feature = features_chosen[best_feat_idx]
        best_bin_idx = best_bin_idx_per_feature[best_feat_idx]

        self.feature.append(best_feature)
        self.threshold.append(best_bin_idx)

        mask_child_l = x_binned[indices, best_feature] <= best_bin_idx
        mask_child_r = ~mask_child_l

        # artificially expand arrays (will be populated later)
        self.children_left.append(None)
        self.children_right.append(None)

        self._split(
            x_binned,
            grad,
            hessian,
            sample_weight,
            indices[mask_child_l],
            node_id,
            depth + 1,
        )
        self._split(
            x_binned,
            grad,
            hessian,
            sample_weight,
            indices[mask_child_r],
            node_id,
            depth + 1,
        )

    def _get_node_id(self) -> NonNegativeInt:
        """
        Returns a unique node id.
        """
        self._node_id_last += 1
        return self._node_id_last

    def _reset_node_id(self) -> None:
        """
        Resets the node id counter.
        """
        self._node_id_last = -1

    def traverse(
        self, x_binned: Int2D, record_path: bool = False
    ) -> tuple[Int1D, list[list[int]]]:
        """
        Returns resulting node_id for each sample by traversing the tree.
        Iterative approach is used to avoid recursion depth limit on big trees.

        Args:
            x_binned: binned features
            record_path: whether to record node path
        """
        n_samples = x_binned.shape[0]
        x_node_id = np.full((n_samples), -1, dtype=np.int64)
        x_node_path = [[] for _ in range(n_samples)]

        stack = [(0, np.arange(n_samples, dtype=np.int64))]  # node_id mask_indices
        while len(stack) > 0:
            node_id, indices = stack.pop()
            if record_path:
                for index in indices:
                    x_node_path[index].append(node_id)

            feature = self.feature[node_id]
            threshold = self.threshold[node_id]
            child_left = self.children_left[node_id]
            child_right = self.children_right[node_id]
            # leaf node
            if child_left == child_right:
                x_node_id[indices] = node_id
                continue

            mask_child_l = x_binned[indices, feature] <= threshold
            mask_child_r = ~mask_child_l
            # reverse order because of stack
            stack.append((child_right, indices[mask_child_r]))
            stack.append((child_left, indices[mask_child_l]))

        return x_node_id, x_node_path

    def _make_histogram(
        self, x_binned: Int2D, grad: Float1D, hessian: Float1D, indices: Int1D
    ) -> tuple[Float2D, Float2D, Int2D]:
        """Make gradient, hessian, sample-in-bin count histograms.

        Args:
            x_binned: binarized features of shape (n_samples, n_features)
            grad: gradient array of shape (n_samples,)
            hessian: hessian array of shape (n_samples,)
            indices: current region indices (used in _split) of arbitrary shape
        """
        x_b = x_binned[indices]
        g = grad[indices]
        h = hessian[indices]

        return _numba_make_histogram(x_b, g, h, self.n_bins)
