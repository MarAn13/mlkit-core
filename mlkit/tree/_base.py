from dataclasses import dataclass
from typing import Literal

import graphviz
import matplotlib
import numpy as np
import scipy

from mlkit.utils._ops import safe_divide, weighted_median
from mlkit.utils._typing import (
    Features,
    Features1D,
    Int1D,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    Samples1D,
    TargetLabels,
    TargetValues,
)
from mlkit.utils._validation import Interval, _validate_params


class BaseDecisionTree:
    """
    Abstract Decision Tree mixin for CART tree growing algorithm.
    """

    @dataclass(slots=True, frozen=True)
    class Split:
        impurity: float = np.inf
        feature: int | None = None
        threshold: float | None = None
        mask_child_left: np.ndarray | None = None
        mask_child_right: np.ndarray | None = None

    _parameter_constraints = {
        "splitter": ["best", "random"],
        "max_depth": [Interval(int, 1, None, "left"), None],
        "max_features": ["sqrt", "log2", Features1D, None],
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
    }

    def __init__(
        self,
        criterion: Literal[
            "squared_error", "absolute_error", "poisson", "gini", "entropy", "log_loss"
        ],
        splitter: Literal["best", "random"],
        max_depth: PositiveInt | None,
        max_features: Literal["sqrt", "log2"] | Features1D | None,
        min_samples_split: PositiveInt | PositiveFloat,
        min_samples_leaf: PositiveInt | PositiveFloat,
        min_weight_fraction_leaf: NonNegativeFloat,
        min_impurity_decrease: NonNegativeFloat,
    ):
        self._is_classification = None
        # internally created
        self.impurity_fn_ = None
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
        """
        Return the index of the leaf that each sample is predicted as.
        """
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        x_node_id, _ = self._traverse(x)
        return x_node_id

    def decision_path(self, x: Features) -> scipy.sparse.csr_matrix:
        """
        Return the decision path in the tree.
        """
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        _, x_node_path = self._traverse(x, record_path=True)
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

    def _fit_cart(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None
    ) -> None:
        """
        Fit using CART algorithm.
        """
        n_features = x.shape[1]

        is_classification = getattr(self, "_estimator_type", None)
        if is_classification is None:
            raise RuntimeError("Incorrect estimator type provided.")
        else:
            self._is_classification = is_classification == "classifier"

        # reset params
        self.n_node_samples = []
        self.weighted_n_node_samples = []
        self.value = []
        self.children_left = []
        self.children_right = []
        self.impurity = []
        self.feature = []
        self.threshold = []
        self._reset_node_id()

        if sample_weight is None:
            sample_weight = np.ones(x.shape[0], dtype=np.float64)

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
        # identify node
        node_id = self._get_node_id()
        if parent_id is not None and self.children_left[parent_id] is None:
            self.children_left[parent_id] = node_id
        elif parent_id is not None:
            self.children_right[parent_id] = node_id

        node_samples = x.shape[0]
        node_weight = sample_weight.sum()

        if self._is_classification:
            class_counts_weighted = np.bincount(
                y, weights=sample_weight, minlength=self.n_classes_
            ).astype(np.float64)
            value = safe_divide(class_counts_weighted, class_counts_weighted.sum())
            node_impurity = self.impurity_fn_(value)
        else:
            if self.criterion == "squared_error" or self.criterion == "poisson":
                value = np.average(y, weights=sample_weight)
            elif self.criterion == "absolute_error":
                value = weighted_median(y, sample_weight)
            node_impurity = self.impurity_fn_(y, value, sample_weight)

        self.n_node_samples.append(node_samples)
        self.weighted_n_node_samples.append(node_weight)
        self.value.append(value)
        self.impurity.append(node_impurity)

        if self._is_classification:
            is_pure_node = np.count_nonzero(class_counts_weighted > 1e-15) <= 1
        else:
            is_pure_node = False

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
            return

        # select split
        features_all = np.arange(x.shape[1])
        features_chosen = self._rng.choice(
            features_all, replace=False, size=self.max_features_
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

            if self._is_classification:
                # vectorized class-wise approach
                one_hot_y = np.eye(self.n_classes_)[y_sorted]
                weighted_one_hot = one_hot_y * w_sorted[:, np.newaxis]
                cum_bincount = np.cumsum(weighted_one_hot, axis=0)

                class_counts_l = cum_bincount[:-1][final_splits_mask]
                class_counts_r = cum_bincount[-1] - class_counts_l

                props_l = class_counts_l / w_l[:, np.newaxis]
                props_r = class_counts_r / w_r[:, np.newaxis]

            match self.criterion:
                case "squared_error" | "poisson":
                    # equivalent to weighted average
                    cum_y_w = np.cumsum(y_sorted * w_sorted)
                    y_w_l = cum_y_w[:-1][final_splits_mask]
                    y_w_r = cum_y_w[-1] - y_w_l

                    avg_w_l = y_w_l / w_l
                    avg_w_r = y_w_r / w_r

                    # maximization of gain is proportional to
                    # minimization of MSE impurity
                    gain = w_l * (avg_w_l**2) + w_r * (avg_w_r**2)
                    best_idx = np.argmax(gain)

                    best_val_l = avg_w_l[best_idx]
                    best_val_r = avg_w_r[best_idx]
                case "absolute_error":
                    valid_indices = all_indices[final_splits_mask]

                    best_mae_impurity = np.inf
                    best_idx = 0
                    best_val_l, best_val_r = 0.0, 0.0

                    for i, idx in enumerate(valid_indices):
                        # simulate the split
                        y_l, w_l_slice = y_sorted[: idx + 1], w_sorted[: idx + 1]
                        y_r, w_r_slice = y_sorted[idx + 1 :], w_sorted[idx + 1 :]

                        val_l = weighted_median(y_l, w_l_slice)
                        val_r = weighted_median(y_r, w_r_slice)

                        samples_children = [len(y_l), len(y_r)]
                        mae_impurity = self._get_impurity(
                            samples_children,
                            [y_l, y_r],
                            [w_l_slice, w_r_slice],
                            np.array([val_l, val_r]),
                        )

                        if mae_impurity < best_mae_impurity:
                            best_mae_impurity = mae_impurity
                            best_idx = i
                            best_val_l, best_val_r = val_l, val_r
                case "gini":
                    # maximization of gain is proportional to
                    # minimization of Gini impurity
                    gain = w_l * np.sum(props_l**2, axis=1) + w_r * np.sum(
                        props_r**2, axis=1
                    )
                    best_idx = np.argmax(gain)

                case "entropy" | "log_loss":
                    # equivalent to entropy impurity function
                    # but with vectorized split-wise computations
                    p_l_clipped = np.clip(props_l, 1e-10, None)
                    p_r_clipped = np.clip(props_r, 1e-10, None)

                    entropy_l = -np.sum(props_l * np.log2(p_l_clipped), axis=1)
                    entropy_r = -np.sum(props_r * np.log2(p_r_clipped), axis=1)

                    total_entropy = w_l * entropy_l + w_r * entropy_r
                    best_idx = np.argmin(total_entropy)

            # process the best split selected
            best_global_idx = all_indices[final_splits_mask][best_idx]
            best_threshold = thresholds[best_global_idx]

            mask_child_l = x_feat <= best_threshold
            mask_child_r = ~mask_child_l

            if self._is_classification:
                samples_children = np.array(
                    [class_counts_l[best_idx], class_counts_r[best_idx]]
                )
                value_children = np.array([props_l[best_idx], props_r[best_idx]])
                split_impurity = self._get_impurity(samples_children, value_children)
            else:
                samples_children = np.array([mask_child_l.sum(), mask_child_r.sum()])
                value_children = np.array([best_val_l, best_val_r])
                split_impurity = self._get_impurity(
                    samples_children,
                    [y[mask_child_l], y[mask_child_r]],
                    [sample_weight[mask_child_l], sample_weight[mask_child_r]],
                    value_children,
                )

            weighted_impurity_decrease = (self.impurity[node_id] - split_impurity) * (
                node_weight / self.weighted_n_node_samples[0]
            )

            if weighted_impurity_decrease < self.min_impurity_decrease:
                continue

            if split_impurity < best_split.impurity:
                best_split = self.Split(
                    split_impurity, feature, best_threshold, mask_child_l, mask_child_r
                )

        # check if any split was produced
        if best_split.impurity == np.inf:
            self.feature.append(-2)
            self.threshold.append(-2)
            self.children_left.append(-1)
            self.children_right.append(-1)
            return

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

    def _traverse(
        self, x: Features, record_path: bool = False
    ) -> tuple[Int1D, list[list[int]]]:
        """
        Returns resulting node_id for each sample by traversing the tree.
        Iterative approach is used to avoid recursion depth limit on big trees.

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

    @_validate_params(
        {
            "cmap": [*list(matplotlib.colormaps), matplotlib.colors.Colormap, None],
            "precision": [Interval(int, 1, None, "left")],
        }
    )
    def get_tree_view(
        self,
        cmap: str | matplotlib.colors.Colormap | None = None,
        precision: PositiveInt = 3,
    ) -> graphviz.Digraph:
        """
        Plots the tree structure onto a graph using graphviz.
        """
        self._check_is_fitted()

        graph = graphviz.Digraph()
        graph.attr(size="8,6", margin="0.5")

        impurity_fn_name = self.criterion

        # node coloring
        if self._is_classification:
            chosen_cmap = cmap if cmap is not None else "tab20"
            class_color_cmap = (
                chosen_cmap
                if isinstance(chosen_cmap, matplotlib.colors.Colormap)
                else matplotlib.colormaps[chosen_cmap]
            )
            class_color_index = np.linspace(0, 255, self.n_classes_, dtype=np.int64)
            class_colors = [
                class_color_cmap(class_color_index[c])[:3]
                for c in range(self.n_classes_)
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
            node_desc += f"\n{impurity_fn_name} = {impurity}"

            samples = self.n_node_samples[node_id]
            if self._is_classification:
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
