from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
import scipy

from mlkit.utils._logging import scope_logger_level
from mlkit.utils._ops import safe_divide
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    VerboseLevel,
)

from ._criterion import (
    BaseClassificationCriterion,
    BaseCriterion,
)


class TreeGrower:
    """Tree growing engine based on the Classification and Regression Trees (CART) algorithm.

    Args:
        criterion: Impurity metric handler to measure the quality of a split.
        splitter: Strategy used to choose the split at each node.
            - `"best"`: evaluated all possible thresholds
            - `"random"`: samples a uniform threshold
        max_depth: Maximum allowed depth of the tree. If `None`, nodes are expanded until other stopping criteria are reached.
        max_features: Proportion of randomly chosen features in each and every node split. This is a form of regularization, smaller values make the trees weaker learners and might prevent overfitting.
        min_samples_split: Minimum number of samples required to split a node.
        min_samples_leaf: Minimum number of samples per leaf.
        min_weight_fraction_leaf: Minimum weighted fraction of the sum total of weights (of all the input samples) required to be at a leaf node. Samples have equal weight when `sample_weight` is not provided.
        min_impurity_decrease: Impurity decrease criterion for node splitting.
        rng: Controls the randomness of the estimator.
        verbose: Verbosity level.

    Attributes:
        _node_id_cur: Current node ID.
        max_depth_: Effective maximum depth.
        max_features_: Effective maximum features.
        n_node_samples_: Number of samples in each node of the tree. Has shape `(n_nodes,)`.
        weighted_n_node_samples_: Weighted number of samples in each node of the tree. Has shape `(n_nodes,)`.
        node_value_: Value of each node of the tree. Has shape `(n_nodes,)` in regression and `(n_nodes, n_classes)` in classification case.
        children_left_: Left children of the tree. The value at index `parent_id` stores the `child_id`. A `-1` value means the node is a leaf. Has shape `(n_nodes,)`.
        children_right_: Right children of the tree. The value at index `parent_id` stores the `child_id`. A `-1` value means the node is a leaf. Has shape `(n_nodes,)`.
        impurity_: Impurity of each node of the tree. Has shape `(n_nodes,)`.
        feature_: Split feature of each node in the tree. A `-2` value means the node is a leaf. Has shape `(n_nodes,)`.
        threshold_: Split threshold of each node in the tree. A `-2` value means the node is a leaf. Has shape `(n_nodes,)`.
        n_leaves_: Number of leaves in the tree.

    References:
        Breiman, L., Friedman, J., Stone, C. J., & Olshen, R. A. (1984). Classification and regression trees. Taylor & Francis.
            https://books.google.ru/books?id=JwQx-WOmSyQC
    """

    @dataclass(slots=True, frozen=True)
    class Split:
        impurity: float
        feature: int
        threshold: float

        @classmethod
        def make_empty(cls):
            return cls(
                impurity=np.inf,
                feature=-1,
                threshold=-1,
            )

    _node_id_cur: int
    max_depth_: int
    max_features_: int
    n_node_samples_: list[int]
    weighted_n_node_samples_: list[float]
    node_value_: list[float | Float1D]
    children_left_: list[int]
    children_right_: list[int]
    impurity_: list[float]
    feature_: list[int]
    threshold_: list[float]
    n_leaves_: int

    def __init__(
        self,
        criterion: BaseCriterion,
        splitter: Literal["best", "random"],
        max_depth: int | None,
        max_features: float,
        min_samples_split: int | float,
        min_samples_leaf: int | float,
        min_weight_fraction_leaf: float,
        min_impurity_decrease: float,
        rng: np.random.Generator,
        verbose: VerboseLevel,
    ) -> None:
        self.criterion = criterion
        self.splitter = splitter
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.rng = rng
        self.verbose = verbose

    def grow(self, x: Float2D, y: Float1D, sample_weight: Float1D) -> Self:
        n_features = x.shape[1]

        if self.max_depth is None:
            self.max_depth_ = np.iinfo(np.int64).max
        else:
            self.max_depth_ = self.max_depth

        self.max_features_ = int(n_features * self.max_features)

        self._grow_cart(x, y, sample_weight)

        return self

    def _grow_cart(self, x: Float2D, y: Float1D, sample_weight: Float1D) -> None:
        """Grow a tree using the CART algorithm."""
        # initialize parameters
        self._reset_node_id()
        self.n_node_samples_ = []
        self.weighted_n_node_samples_ = []
        self.node_value_ = []
        self.children_left_ = []
        self.children_right_ = []
        self.impurity_ = []
        self.feature_ = []
        self.threshold_ = []
        self.n_leaves_ = 0

        self._split_depth_first(
            x=x,
            y=y,
            sample_weight=sample_weight,
            indices=np.arange(x.shape[0]),
            parent_id=None,
            depth=0,
        )

    def _split_depth_first(
        self,
        x: Float2D,
        y: Float1D,
        sample_weight: Float1D,
        indices: Int1D,
        parent_id: int | None,
        depth: int,
    ) -> None:
        """Splits a node using greedy recursive depth-first strategy.

        Args:
            x: Features in the current node of shape `(node_n_samples, n_features)`.
            y: Targets in the current node of shape `(node_n_samples,)`.
            sample_weight: Sample weight in the current node of shape `(node_n_samples,)`.
            indices: Indices of the current node elements of shape `(node_n_samples,)`.
            parent_id: ID of the parent node. If `None` then a node is the root.
            depth: Depth of the node.
        """
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            node_id = self._get_node_id()

            if parent_id is not None:
                if self.children_left_[parent_id] == -1:
                    self.children_left_[parent_id] = node_id
                else:
                    self.children_right_[parent_id] = node_id

            node_y, node_sample_weight = (
                y[indices],
                sample_weight[indices],
            )

            node_n_samples = len(indices)
            node_n_features = x.shape[1]
            node_weight = node_sample_weight.sum()
            node_value, node_impurity = self.criterion.value_impurity(
                y=node_y, sample_weight=node_sample_weight
            )

            self.n_node_samples_.append(node_n_samples)
            self.weighted_n_node_samples_.append(node_weight)
            self.node_value_.append(node_value)
            self.impurity_.append(node_impurity)

            root_weight = self.weighted_n_node_samples_[0]

            # stopping criteria
            if (
                np.isclose(node_impurity, 0.0)  # homogeneous/pure node
                or node_n_samples < self.min_samples_split
                or depth == self.max_depth_
            ):
                self.feature_.append(-2)
                self.threshold_.append(-2)
                self.children_left_.append(-1)
                self.children_right_.append(-1)
                self.n_leaves_ += 1
                return

            features_all = np.arange(node_n_features)
            features_chosen = self.rng.choice(
                features_all, replace=False, size=self.max_features_
            )

            cum_samples_l = np.arange(1, node_n_samples)
            cum_samples_r = node_n_samples - cum_samples_l

            best_split = self.Split.make_empty()
            for feature in features_chosen:
                x_feat = x[indices, feature]

                # sort values for convenient threshold processing in the future
                sort_idx = np.argsort(x_feat)
                x_feat_sorted = x_feat[sort_idx]
                y_feat_sorted = node_y[sort_idx]
                weight_feat_sorted = node_sample_weight[sort_idx]

                # skip the feature if all values are identical
                split_mask = x_feat_sorted[1:] != x_feat_sorted[:-1]
                if not split_mask.any():
                    continue

                thresholds = (x_feat_sorted[1:] + x_feat_sorted[:-1]) / 2.0
                n_splits = len(thresholds)
                all_indices = np.arange(n_splits, dtype=np.intp)

                # pre-compute cumulative stats
                cum_weight = np.cumsum(weight_feat_sorted)
                cum_weight_l = cum_weight[:-1]
                cum_weight_r = node_weight - cum_weight_l

                # filter invalid splits based on stopping criteria
                valid_mask = (
                    split_mask
                    & (cum_samples_l >= self.min_samples_leaf)
                    & (cum_samples_r >= self.min_samples_leaf)
                    & (cum_weight_l / root_weight >= self.min_weight_fraction_leaf)
                    & (cum_weight_r / root_weight >= self.min_weight_fraction_leaf)
                )

                if not np.any(valid_mask):
                    continue

                match self.splitter:
                    case "best":
                        w_l = cum_weight_l[valid_mask]
                        w_r = cum_weight_r[valid_mask]

                        best_idx, split_impurity = self._evaluate_split(
                            y_feat_sorted,
                            weight_feat_sorted,
                            valid_mask,
                            w_l,
                            w_r,
                            all_indices,
                        )
                        best_global_idx = all_indices[valid_mask][best_idx]

                    case "random":
                        valid_split_indices = np.where(valid_mask)[0]
                        best_global_idx = self.rng.choice(valid_split_indices)

                        single_split_mask = np.zeros(n_splits, dtype=bool)
                        single_split_mask[best_global_idx] = True

                        w_l_val = cum_weight_l[best_global_idx]
                        w_r_val = cum_weight_r[best_global_idx]

                        _, split_impurity = self._evaluate_split(
                            y_feat_sorted,
                            weight_feat_sorted,
                            single_split_mask,
                            np.array([w_l_val], dtype=np.float64),
                            np.array([w_r_val], dtype=np.float64),
                            all_indices,
                        )

                weighted_impurity_decrease = (node_impurity - split_impurity) * (
                    node_weight / root_weight
                )

                # stopping criterion
                if weighted_impurity_decrease < self.min_impurity_decrease:
                    continue

                if split_impurity < best_split.impurity:
                    best_split = self.Split(
                        impurity=split_impurity,
                        feature=feature,
                        threshold=float(thresholds[best_global_idx]),
                    )

                scope_logger.debug(
                    f"Split impurity: {split_impurity:.4f} | Feature: {feature}"
                )

            # mark node as a leaf if no valid split was found
            if best_split.impurity == np.inf:
                self.feature_.append(-2)
                self.threshold_.append(-2)
                self.children_left_.append(-1)
                self.children_right_.append(-1)
                self.n_leaves_ += 1
                return

            scope_logger.info(
                f"Best split impurity: {best_split.impurity:.4f} | Feature: {best_split.feature}"
            )

            self.feature_.append(best_split.feature)
            self.threshold_.append(best_split.threshold)

            # before processing future splits
            # assume that the node is a leaf
            self.children_left_.append(-1)
            self.children_right_.append(-1)

            best_x_feat = x[indices, best_split.feature]
            mask_child_l = best_x_feat <= best_split.threshold
            mask_child_r = ~mask_child_l

            self._split_depth_first(
                x=x,
                y=y,
                sample_weight=sample_weight,
                indices=indices[mask_child_l],
                parent_id=node_id,
                depth=depth + 1,
            )
            self._split_depth_first(
                x=x,
                y=y,
                sample_weight=sample_weight,
                indices=indices[mask_child_r],
                parent_id=node_id,
                depth=depth + 1,
            )

    def _get_node_id(self) -> int:
        """Returns a unique node id."""
        cur_id = self._node_id_cur
        self._node_id_cur += 1
        return cur_id

    def _reset_node_id(self) -> None:
        """Resets the node id counter."""
        self._node_id_cur = 0

    def _evaluate_split(
        self,
        y_sorted: Float1D,
        w_sorted: Float1D,
        final_splits_mask: np.ndarray[tuple[int], np.dtype[np.bool]],
        w_l: Float1D,
        w_r: Float1D,
        all_indices: Int1D,
    ) -> tuple[int, float]:
        """Evaluate child node impurities for all valid split positions along a feature.

        Args:
            y_sorted: Sorted target values inside the current node of shape `(n_node_samples,)`.
            w_sorted: Sorted sample weights inside the current node of shape `(n_node_samples,)`.
            final_splits_mask: A boolean mask indicating valid split boundaries of shape `(n_node_samples - 1,)`.
            w_l: Pre-computed cumulative weights of the left child for each valid split position of shape `(n_valid_splits,)`.
            w_r: Pre-computed cumulative weights of the right child for each valid split position of shape `(n_valid_splits,)`.
            all_indices: Candidate split positions of shape `(n_node_samples - 1,)`.

        Returns:
            Index of the optimal split position.
            The combined weighted impurity score of the best found child configuration.
        """
        if isinstance(self.criterion, BaseClassificationCriterion):
            # memory inefficient solution
            # hard to bypass without switching to Cython (maybe should try converting to Numba)
            n_classes = self.criterion.n_classes
            n_samples = len(y_sorted)

            y_int = y_sorted.astype(np.int64)
            # vectorized class-wise approach
            weighted_one_hot = np.zeros((n_samples, n_classes), dtype=np.float64)
            weighted_one_hot[np.arange(n_samples), y_int] = w_sorted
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
            # iterative solution hard to bypass without switching to Cython
            child_impurities = []
            valid_indices = all_indices[final_splits_mask]

            for idx in valid_indices:
                split_idx = idx + 1
                y_l, y_r = y_sorted[:split_idx], y_sorted[split_idx:]
                w_l_node, w_r_node = w_sorted[:split_idx], w_sorted[split_idx:]

                _, imp_l = self.criterion.value_impurity(y_l, w_l_node)
                _, imp_r = self.criterion.value_impurity(y_r, w_r_node)

                child_imp = self._get_children_impurity(
                    imp_l, imp_r, w_l_node.sum(), w_r_node.sum()
                )
                child_impurities.append(child_imp)

            child_impurities = np.array(child_impurities)

        best_idx = int(np.argmin(child_impurities))
        return best_idx, float(child_impurities[best_idx])

    def _get_children_impurity(
        self,
        impurity_l: float,
        impurity_r: float,
        weight_l: float | Float1D,
        weight_r: float | Float1D,
    ) -> float | Float1D:
        """Computes the impurity of node children."""
        return safe_divide(
            weight_l * impurity_l + weight_r * impurity_r,
            weight_l + weight_r,
            fill_val=0.0,
        )

    def traverse(
        self, x: Float2D, record_path: bool = False
    ) -> tuple[Int1D, list[list[int]]]:
        """Returns resulting `node_id` for each sample by traversing the tree.

        Args:
            x: Features of shape `(n_samples, n_features)`.
            record_path: Whether to record the full node traversal path for each sample.

        Returns:
            Final leaf node IDs of shape `(n_samples,)`.
            List of lists containing the node IDs visited by each sample.
        """
        n_samples = x.shape[0]
        x_node_id = np.full((n_samples), -1, dtype=np.int64)
        x_node_path = [[] for _ in range(n_samples)] if record_path else []

        # node_id mask_indices
        stack = [(0, np.arange(n_samples, dtype=np.intp))]
        while len(stack) > 0:
            node_id, indices = stack.pop()

            if record_path:
                for index in indices:
                    x_node_path[index].append(node_id)

            feature = self.feature_[node_id]
            threshold = self.threshold_[node_id]
            child_left = self.children_left_[node_id]
            child_right = self.children_right_[node_id]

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

    def decision_path(self, x: Float2D) -> scipy.sparse.csr_matrix:
        """Return the decision path in the tree.

        Returns:
            A sparse CSR matrix containing `1` at position `(i, j)` if sample `i` visits node `j`, and `0` otherwise. Has shape `(n_samples, n_nodes)`.
        """
        _, x_node_path = self.traverse(x, record_path=True)
        n_samples, n_nodes = x.shape[0], len(self.feature_)

        path_lengths = np.array([len(path) for path in x_node_path], dtype=np.intp)

        csr_row = np.repeat(np.arange(n_samples, dtype=np.intp), path_lengths)
        csr_col = np.concatenate(x_node_path, dtype=np.intp)
        csr_data = np.ones(len(csr_row), dtype=np.int8)

        csr_path = scipy.sparse.csr_matrix(
            (csr_data, (csr_row, csr_col)), shape=(n_samples, n_nodes)
        )
        return csr_path
