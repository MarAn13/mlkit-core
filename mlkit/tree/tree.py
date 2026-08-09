from typing import Literal, Self

import numpy as np

from mlkit.base import BaseClassifier, BaseRegressor
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._ops import safe_divide
from mlkit.utils._typing import (
    Features,
    Features1D,
    Float1D,
    Float2D,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    Probs2D,
    RandomStateType,
    Samples1D,
    TargetLabels,
    TargetValues,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import _validate_params

from ._base import BaseDecisionTree


class DecisionTreeRegressor(BaseRegressor, BaseDecisionTree):
    """
    Decision Tree implementation according to CART tree growing algorithm.
    Interface is similar to sklearn's DecisionTreeRegressor implementation.
    Doesn't support: max_leaf_nodes, ccp_alpha, monotonic_cst.

    Args:
        criterion: function that measures the quality of a split
        splitter: the strategy used to choose the split at each node
        max_depth: maximum depth of the tree
        max_features: number of features to consider when looking for the best split
        min_samples_split: minimum number of samples required to split a node
        min_samples_leaf: minimum number of samples required to be at a leaf node
        min_weight_fraction_leaf: The minimum weighted fraction of the sum total of weights (of all the input samples) required to be at a leaf node. Samples have equal weight when sample_weight is not provided.
        min_impurity_decrease: impurity decrease criterion for node splitting
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    _parameter_constraints = {
        **BaseDecisionTree._parameter_constraints,
        "criterion": ["squared_error", "absolute_error", "poisson"],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        criterion: Literal[
            "squared_error", "absolute_error", "poisson"
        ] = "squared_error",
        splitter: Literal["best", "random"] = "best",
        max_depth: PositiveInt | None = None,
        max_features: Literal["sqrt", "log2"] | Features1D | None = None,
        min_samples_split: PositiveInt | PositiveFloat = 2,
        min_samples_leaf: PositiveInt | PositiveFloat = 1,
        min_weight_fraction_leaf: NonNegativeFloat = 0.0,
        min_impurity_decrease: NonNegativeFloat = 0.0,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ):
        BaseRegressor.__init__(self, verbose, random_state)
        BaseDecisionTree.__init__(
            self,
            criterion=criterion,
            splitter=splitter,
            max_depth=max_depth,
            max_features=max_features,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            min_impurity_decrease=min_impurity_decrease,
        )

    def _predict(self, x: Features) -> TargetValues:
        x_node_id, _ = self._traverse(x)
        preds = np.array(list(map(lambda node_id: self.value[node_id], x_node_id)))
        return preds

    @_validate_params
    def fit(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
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
                case _:
                    self.max_features_ = self.max_features

            match self.criterion:
                case "squared_error":
                    self.impurity_fn_ = self._impurity_mse
                case "absolute_error":
                    self.impurity_fn_ = self._impurity_mae
                case "poisson":
                    self.impurity_fn_ = self._impurity_mpd_half

            self._fit_cart(x, y, sample_weight)
            self.is_fitted_ = True
        return self

    def _impurity_mse(
        self, y: TargetValues, y_mean: np.floating, sample_weight: Samples1D
    ) -> np.floating:
        """
        Computes MSE.
        """
        sq_error = (y - y_mean) ** 2
        impurity = (sample_weight * sq_error).sum() / sample_weight.sum()
        return impurity

    def _impurity_mae(
        self, y: TargetValues, y_median: np.floating, sample_weight: Samples1D
    ) -> np.floating:
        """
        Computes MAE.
        """
        abs_error = np.abs(y - y_median)
        impurity = (sample_weight * abs_error).sum() / sample_weight.sum()
        return impurity

    def _impurity_mpd_half(
        self, y: TargetValues, y_mean: np.floating, sample_weight: Samples1D
    ) -> np.floating:
        """
        Computes mean Poisson deviance (half of it, i.e. / 2).
        """
        error_scale = safe_divide(y, y_mean, fill_val=1e-15)
        # to avoid log(0)
        error_scale = np.clip(error_scale, min=1e-15, max=None)
        mpd_error = y * np.log(error_scale) + y_mean - y
        return (sample_weight * mpd_error).sum() / sample_weight.sum()

    def _get_impurity(
        self,
        samples: Float1D,
        y: TargetValues,
        sample_weight: Samples1D,
        value: Float1D,
    ) -> np.floating:
        """
        Computes weighted (by cardinality) impurity of children.

        Args:
            samples: samples in children nodes; shape (2)
            y: target
            sample_weight: children samples weights
            value: predictive marker of the metric (mean, median); shape (2)
        """
        samples_per_child = samples
        impurity_per_child = np.array(
            [
                self.impurity_fn_(y_child, value_child, weights_child)
                for y_child, value_child, weights_child in zip(y, value, sample_weight)
            ]
        )
        impurity = (
            samples_per_child * impurity_per_child
        ).sum() / samples_per_child.sum()
        return impurity


class DecisionTreeClassifier(BaseClassifier, BaseDecisionTree):
    """
    Decision Tree implementation according to CART tree growing algorithm.
    Interface is similar to sklearn's DecisionTreeClassifier implementation.

    Args:
        criterion: function that measures the quality of a split
        splitter: the strategy used to choose the split at each node
        max_depth: maximum depth of the tree
        max_features: number of features to consider when looking for the best split
        min_samples_split: minimum number of samples required to split a node
        min_samples_leaf: minimum number of samples required to be at a leaf node
        min_weight_fraction_leaf: The minimum weighted fraction of the sum total of weights (of all the input samples) required to be at a leaf node. Samples have equal weight when sample_weight is not provided.
        min_impurity_decrease: impurity decrease criterion for node splitting
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    _parameter_constraints = {
        **BaseDecisionTree._parameter_constraints,
        "criterion": ["gini", "entropy", "log_loss"],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        criterion: Literal["gini", "entropy", "log_loss"] = "gini",
        splitter: Literal["best", "random"] = "best",
        max_depth: PositiveInt | None = None,
        max_features: Literal["sqrt", "log2"] | Features1D | None = None,
        min_samples_split: PositiveInt | PositiveFloat = 2,
        min_samples_leaf: PositiveInt | PositiveFloat = 1,
        min_weight_fraction_leaf: NonNegativeFloat = 0.0,
        min_impurity_decrease: NonNegativeFloat = 0.0,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ):
        BaseClassifier.__init__(self, verbose, random_state)
        BaseDecisionTree.__init__(
            self,
            criterion=criterion,
            splitter=splitter,
            max_depth=max_depth,
            max_features=max_features,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            min_impurity_decrease=min_impurity_decrease,
        )

        self.classes_ = None
        self.n_classes_ = None

    def _predict(self, x: Features) -> TargetLabels:
        proba = self.predict_proba(x)
        preds = np.argmax(proba, axis=1)
        return preds

    def _predict_proba(self, x: Features) -> Probs2D:
        """
        Returns probabilities of shape (n_samples, n_classes)
        """
        x_node_id, _ = self._traverse(x)
        proba = np.array(list(map(lambda node_id: self.value[node_id], x_node_id)))
        return proba

    def _predict_log_proba(self, x: Features) -> Probs2D:
        """
        Returns probabilities of shape (n_samples, n_classes)
        """
        proba = self.predict_proba(x)
        log_proba = np.log(proba)
        return log_proba

    @_validate_params
    def fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            self.classes_ = np.unique(y)
            self.n_classes_ = self.classes_.size

            n_features = x.shape[1]
            match self.max_features:
                case None:
                    self.max_features_ = n_features
                case "sqrt":
                    self.max_features_ = np.sqrt(n_features)
                case "log2":
                    self.max_features_ = np.log2(n_features)
                case _:
                    self.max_features_ = self.max_features

            match self.criterion:
                case "gini":
                    self.impurity_fn_ = self._impurity_gini
                case "entropy" | "log_loss":
                    self.impurity_fn_ = self._impurity_entropy

            self._fit_cart(x, y, sample_weight)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _impurity_gini(self, props: Float1D) -> np.floating:
        """
        Computes Gini impurity.

        Args:
            props: array of sample proportions in a node with shape (n_classes)
        """
        return 1 - np.sum(props**2)

    def _impurity_entropy(self, props: Float1D) -> np.floating:
        """
        Computes Entropy (cross-entropy) impurity.

        Args:
            props: array of sample proportions in a node with shape (n_classes)
        """
        # to avoid log(0)
        props = np.clip(props, a_min=1e-10, a_max=None)
        return -(props * np.log2(props)).sum()

    def _get_impurity(self, samples: Float2D, values: Float2D) -> np.floating:
        """
        Computes weighted (by cardinality) impurity of children.

        Args:
            samples - samples in children nodes aggregated by class; shape (2, n_classes)
            values - value array for each child; shape (2, n_classes)
        """
        samples_per_child = samples.sum(axis=1)
        impurity_per_child = np.array([self.impurity_fn_(value) for value in values])
        impurity = (
            samples_per_child * impurity_per_child
        ).sum() / samples_per_child.sum()
        return impurity
