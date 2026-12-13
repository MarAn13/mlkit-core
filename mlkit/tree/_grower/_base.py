from abc import ABC

import numpy as np
import scipy

from mlkit.base import _RandomStateMixin
from mlkit.utils._typing import Float2D, Int1D, Int2D, RandomStateType


class BaseTreeGrower[T: (Float2D | Int2D)](ABC, _RandomStateMixin):
    """Abstract tree grower class.

    Args:
        max_depth: Maximum allowed depth of the tree. If `None`, nodes are expanded until other stopping criteria are reached.
        max_features: Proportion of randomly chosen features in each and every node split. This is a form of regularization, smaller values make the trees weaker learners and might prevent overfitting.
        random_state: Controls the randomness of the estimator.

    Attributes:
        _node_id_cur: Current node ID.
        max_depth_: Effective maximum depth.
        max_features_: Effective maximum features.
        n_node_samples_: Number of samples in each node of the tree. Has shape `(n_nodes,)`.
        weighted_n_node_samples_: Weighted number of samples in each node of the tree. Has shape `(n_nodes,)`.
        children_left_: Left children of the tree. The value at index `parent_id` stores the `child_id`. A `-1` value means the node is a leaf. Has shape `(n_nodes,)`.
        children_right_: Right children of the tree. The value at index `parent_id` stores the `child_id`. A `-1` value means the node is a leaf. Has shape `(n_nodes,)`.
        feature_: Split feature of each node in the tree. A `-2` value means the node is a leaf. Has shape `(n_nodes,)`.
        threshold_: Split threshold of each node in the tree. A `-2` value means the node is a leaf. Has shape `(n_nodes,)`.
        n_leaves_: Number of leaves in the tree.
        depth_: Maximum depth of the grown tree.
    """

    _node_id_cur: int
    max_depth_: int
    max_features_: int
    n_node_samples_: list[int]
    weighted_n_node_samples_: list[float]
    children_left_: list[int]
    children_right_: list[int]
    feature_: list[int]
    threshold_: list[float]
    n_leaves_: int
    depth_: int

    def __init__(
        self, max_depth: int | None, max_features: float, random_state: RandomStateType
    ) -> None:
        self.max_depth = max_depth
        self.max_features = max_features
        self.random_state = random_state

    def _init_parameters(self, x: T) -> None:
        """Initialize shared TreeGrower parameters."""
        n_features = x.shape[1]

        if self.max_depth is None:
            self.max_depth_ = np.iinfo(np.int64).max
        else:
            self.max_depth_ = self.max_depth

        self.max_features_ = int(n_features * self.max_features)

    def _get_node_id(self) -> int:
        """Returns a unique node id."""
        cur_id = self._node_id_cur
        self._node_id_cur += 1
        return cur_id

    def _reset_node_id(self) -> None:
        """Resets the node id counter."""
        self._node_id_cur = 0

    def traverse(
        self, x: T, record_path: bool = False
    ) -> tuple[Int1D, list[list[int]]]:
        """Returns resulting `node_id` for each sample by traversing the tree.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.
            record_path: Whether to record the full node traversal path for each sample.

        Returns:
            - Final leaf node IDs of shape `(n_samples,)`.
            - List of lists containing the node IDs visited by each sample.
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

    def decision_path(self, x: T) -> scipy.sparse.csr_matrix:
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
