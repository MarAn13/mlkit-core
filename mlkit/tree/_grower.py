from dataclasses import dataclass
from typing import Self

import numpy as np

from mlkit.utils._ops import safe_divide
from mlkit.utils._typing import (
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
    VerboseLevel,
    VerboseType,
)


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
        random_state: controls the randomness of the estimator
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

    def apply(self, x_binned: Int2D) -> Int1D:
        """
        Return the index of the leaf that each sample is predicted as.
        """
        x_node_id, _ = self._traverse(x_binned)
        return x_node_id

    def fit(
        self,
        x_binned: Int2D,
        grad: Float1D,
        hessian: Float1D,
        sample_weight: Samples1D | None,
    ) -> Self:
        n_features = x_binned.shape[1]

        if sample_weight is None:
            sample_weight = np.ones(x_binned.shape[0], dtype=np.float64)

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

        best_split = self.Split()
        for feature in features_chosen:
            samples_left = all_samples_left[feature]
            samples_right = cum_hist_count[feature, -1] - samples_left

            valid_mask = (samples_left >= self.min_samples_leaf) & (
                samples_right >= self.min_samples_leaf
            )

            if not valid_mask.any():
                continue

            g_left = all_g_left[feature]
            g_right = cum_hist_g[feature, -1] - g_left

            h_left = all_h_left[feature]
            h_right = cum_hist_h[feature, -1] - h_left

            gain = np.full_like(samples_left, fill_value=-np.inf, dtype=np.float64)
            # gain formula from impurity reduction with Newton-Raphson as a step
            # don't include the constant parent gain for optimization
            gain[valid_mask] = safe_divide(
                g_left[valid_mask] ** 2, h_left[valid_mask] + self.l2_regularization
            ) + safe_divide(
                g_right[valid_mask] ** 2, h_right[valid_mask] + self.l2_regularization
            )

            best_bin_idx = np.argmax(gain)
            best_feat_gain = gain[best_bin_idx]

            # avoid zero gain / invalid splits
            if best_feat_gain <= 0.0:
                continue

            if best_feat_gain > best_split.gain:
                best_split = self.Split(best_feat_gain, feature, best_bin_idx)

        # check if any split was produced
        if best_split.gain == -np.inf:
            self.feature.append(-2)
            self.threshold.append(-2)
            self.children_left.append(-1)
            self.children_right.append(-1)
            return

        self.feature.append(best_split.feature)
        self.threshold.append(best_split.bin_idx)

        mask_child_l = x_binned[indices, best_split.feature] <= best_split.bin_idx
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

    def _traverse(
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
        n_features = x_binned.shape[1]

        x_b = x_binned[indices]
        g = grad[indices]
        h = hessian[indices]

        feature_indices = np.arange(n_features)
        hist_g = np.zeros((n_features, self.n_bins))
        hist_h = np.zeros((n_features, self.n_bins))
        hist_count = np.zeros((n_features, self.n_bins), dtype=np.int64)
        for i, sample_bins_indices in enumerate(x_b):
            hist_g[feature_indices, sample_bins_indices] += g[i]
            hist_h[feature_indices, sample_bins_indices] += h[i]
            hist_count[feature_indices, sample_bins_indices] += 1

        return hist_g, hist_h, hist_count
