from typing import Self

import numpy as np
from numba import njit, prange

from mlkit.utils._ops import safe_divide
from mlkit.utils._typing import (
    Float1D,
    Int1D,
    Int2D,
    VerboseLevel,
)


class HistTreeGrower:
    """Histogram-based tree growing engine.

    Generalizes well for both Gradient Boosting and CART.

    Args:
        max_depth: Maximum allowed depth of the tree. If `None`, nodes are expanded until other stopping criteria are reached.
        min_samples_leaf: Minimum number of samples per leaf.
        l2_regularization: L2 regularization parameter penalizing leaves with small hessians. Use `0` for no regularization.
        max_features: Proportion of randomly chosen features in each and every node split. This is a form of regularization, smaller values make the trees weaker learners and might prevent overfitting.
        n_bins: The number of bins to use for non-missing values.
        rng: Controls the randomness of the estimator.
        verbose: The verbosity level.

    Attributes:
        _node_id_cur: Current node ID.
        max_depth_: Effective maximum depth.
        max_features_: Effective maximum features.
        n_node_samples_: Number of samples in each node of the tree. Has shape `(n_nodes,)`.
        weighted_n_node_samples_: Weighted number of samples in each node of the tree. Has shape `(n_nodes,)`.
        node_value_: Value of each node of the tree. Has shape `(n_nodes,)`.
        children_left_: Left children of the tree. The value at index `parent_id` stores the `child_id`. A `-1` value means the node is a leaf. Has shape `(n_nodes,)`.
        children_right_: Right children of the tree. The value at index `parent_id` stores the `child_id`. A `-1` value means the node is a leaf. Has shape `(n_nodes,)`.
        feature_: Split feature of each node in the tree. A `-2` value means the node is a leaf. Has shape `(n_nodes,)`.
        threshold_: Split threshold of each node in the tree. A `-2` value means the node is a leaf. Has shape `(n_nodes,)`.
        n_leaves_: Number of leaves in the tree.

    References:
        Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, KDD '16, 785-794.
            https://doi.org/10.1145/2939672.2939785
        Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. In I. Guyon, U. Von Luxburg, S. Bengio, H. Wallach, R. Fergus, S. Vishwanathan, & R. Garnett (Eds.), Advances in Neural Information Processing Systems (Vol. 30). Curran Associates, Inc.
            https://proceedings.neurips.cc/paper_files/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf
    """

    _node_id_cur: int
    max_depth_ = None
    max_features_ = None
    n_node_samples_: list[int]
    weighted_n_node_samples_: list[float]
    node_value_: list[float]
    children_left_: list[int]
    children_right_: list[int]
    feature_: list[int]
    threshold_: list[float]
    n_leaves_: int

    def __init__(
        self,
        max_depth: int | None,
        min_samples_leaf: int,
        l2_regularization: float,
        max_features: float,
        n_bins: int,
        rng: np.random.Generator,
        verbose: VerboseLevel,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.max_features = max_features
        self.n_bins = n_bins
        self.rng = rng
        self.verbose = verbose

    def grow(
        self,
        x_binned: Int2D,
        grad: Float1D,
        hessian: Float1D,
        sample_weight: Float1D,
    ) -> Self:
        n_features = x_binned.shape[1]

        if self.max_depth is None:
            self.max_depth_ = np.iinfo(np.int64).max
        else:
            self.max_depth_ = self.max_depth

        self.max_features_ = int(self.max_features * n_features)

        self._grow(x_binned, grad, hessian, sample_weight)

        return self

    def _grow(
        self,
        x_binned: Int2D,
        grad: Float1D,
        hessian: Float1D,
        sample_weight: Float1D,
    ) -> None:
        # initialize parameters
        self._reset_node_id()
        self.n_node_samples_ = []
        self.weighted_n_node_samples_ = []
        self.node_value_ = []
        self.children_left_ = []
        self.children_right_ = []
        self.feature_ = []
        self.threshold_ = []
        self.n_leaves_ = 0

        grad_w = grad * sample_weight
        hessian_w = hessian * sample_weight
        indices = np.arange(len(x_binned), dtype=np.int64)

        self._split_depth_first(
            x_binned=x_binned,
            grad=grad_w,
            hessian=hessian_w,
            sample_weight=sample_weight,
            indices=indices,
            parent_id=None,
            depth=0,
        )

    def _split_depth_first(
        self,
        x_binned: Int2D,
        grad: Float1D,
        hessian: Float1D,
        sample_weight: Float1D,
        indices: Int1D,
        parent_id: int | None,
        depth: int,
    ) -> None:
        """Splits a node using greedy recursive depth-first strategy.

        Args:
            x_binned: Binned features in the current node of shape `(node_n_samples, n_features)`.
            grad: Gradient in the current node of shape `(node_n_samples,)`.
            hessian: Hessian in the current node of shape `(node_n_samples,)`.
            sample_weight: Sample weight in the current node of shape `(node_n_samples,)`.
            indices: Indices of the current node elements of shape `(node_n_samples,)`.
            parent_id: ID of the parent node. If `None` then a node is the root.
            depth: Depth of the node.
        """
        node_id = self._get_node_id()

        if parent_id is not None:
            if self.children_left_[parent_id] == -1:
                self.children_left_[parent_id] = node_id
            else:
                self.children_right_[parent_id] = node_id

        node_n_samples = len(indices)
        node_n_features = x_binned.shape[1]
        node_weight = sample_weight[indices].sum()

        # Newton-Raphson step
        node_value = float(
            safe_divide(
                -np.sum(grad[indices]),
                np.sum(hessian[indices]) + self.l2_regularization,
                fill_val=0.0,
            )
        )

        self.n_node_samples_.append(node_n_samples)
        self.weighted_n_node_samples_.append(node_weight)
        self.node_value_.append(node_value)

        # stopping criteria
        if depth == self.max_depth or node_n_samples < self.min_samples_leaf * 2:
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

        # compute histograms
        hist_g, hist_h, hist_count = _make_histogram(
            x_binned, grad, hessian, indices, self.n_bins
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

        # stopping criteria
        if not valid_mask.any():
            self.feature_.append(-2)
            self.threshold_.append(-2)
            self.children_left_.append(-1)
            self.children_right_.append(-1)
            self.n_leaves_ += 1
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

        # mark node as a leaf if no valid split was found
        if best_feat_gain <= 0.0 or best_feat_gain == -np.inf:
            self.feature_.append(-2)
            self.threshold_.append(-2)
            self.children_left_.append(-1)
            self.children_right_.append(-1)
            self.n_leaves_ += 1
            return

        best_feature = features_chosen[best_feat_idx]
        best_bin_idx = best_bin_idx_per_feature[best_feat_idx]

        self.feature_.append(best_feature)
        self.threshold_.append(best_bin_idx)

        mask_child_l = x_binned[indices, best_feature] <= best_bin_idx
        mask_child_r = ~mask_child_l

        # before processing future splits
        # assume that the node is a leaf
        self.children_left_.append(-1)
        self.children_right_.append(-1)

        self._split_depth_first(
            x_binned=x_binned,
            grad=grad,
            hessian=hessian,
            sample_weight=sample_weight,
            indices=indices[mask_child_l],
            parent_id=node_id,
            depth=depth + 1,
        )
        self._split_depth_first(
            x_binned=x_binned,
            grad=grad,
            hessian=hessian,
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

    def traverse(
        self, x_binned: Int2D, record_path: bool = False
    ) -> tuple[Int1D, list[list[int]]]:
        """Returns resulting `node_id` for each sample by traversing the tree.

        Args:
            x_binned: Binned features of shape `(n_samples, n_features)`.
            record_path: Whether to record the full node traversal path for each sample.

        Returns:
            Final leaf node IDs of shape `(n_samples,)`.
            List of lists containing the node IDs visited by each sample.
        """
        n_samples = x_binned.shape[0]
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

            mask_child_l = x_binned[indices, feature] <= threshold
            mask_child_r = ~mask_child_l

            # reverse order because of stack
            stack.append((child_right, indices[mask_child_r]))
            stack.append((child_left, indices[mask_child_l]))

        return x_node_id, x_node_path


@njit(fastmath=True, parallel=True, cache=True)
def _make_histogram(x_binned, grad, hessian, indices, n_bins):
    """Computes feature-wise histograms of gradients, hessians, and sample counts.

    Args:
        x_binned: Binned features of shape `(n_samples, n_features)`.
        grad: Gradients of shape `(n_samples,)`.
        hessian: Hessian of shape `(n_samples,)`.
        indices: Indices of the current node elements of shape `(node_n_samples,)`.
        n_bins: Total number of discrete bins used during discretization.

    Returns:
        Accumulation of gradients of shape `(n_features, n_bins)`.
        Accumulation of hessians of shape `(n_features, n_bins)`.
        Integer counts of samples per bin of shape `(n_features, n_bins)`.
    """
    n_samples = len(indices)
    n_features = x_binned.shape[1]

    hist_g = np.zeros((n_features, n_bins), np.float64)
    hist_h = np.zeros((n_features, n_bins), np.float64)
    hist_count = np.zeros((n_features, n_bins), dtype=np.uint64)

    for feat_idx in prange(n_features):
        for i in range(n_samples):
            idx = indices[i]
            bin_idx = x_binned[idx, feat_idx]
            hist_g[feat_idx, bin_idx] += grad[idx]
            hist_h[feat_idx, bin_idx] += hessian[idx]
            hist_count[feat_idx, bin_idx] += 1

    return hist_g, hist_h, hist_count
