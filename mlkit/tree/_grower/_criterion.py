from abc import ABC, abstractmethod
from typing import Literal

import numpy as np

from mlkit.utils._ops import EPS, safe_divide, weighted_median
from mlkit.utils._typing import Float1D


class BaseCriterion(ABC):
    """Abstract base class for all split evaluation criteria."""

    @abstractmethod
    def value(self, y: Float1D, sample_weight: Float1D) -> float | Float1D:
        """Compute the node value.

        Args:
            y: Target values in the node of shape `(n_node_samples,)`.
            sample_weight: Weights for samples in the node of shape `(n_node_samples,)`.

        Returns:
            Mean, median or class proportions of the node.
        """
        ...

    @abstractmethod
    def value_impurity(
        self, y: Float1D, sample_weight: Float1D
    ) -> tuple[float | Float1D, float]:
        """Compute the node value and impurity.

        Args:
            y: Target values in the node of shape `(n_node_samples,)`.
            sample_weight: Weights for samples in the node of shape `(n_node_samples,)`.

        Returns:
            Mean, median or class proportions of the node.
            Impurity of the node.
        """
        ...


class BaseRegressionCriterion(BaseCriterion):
    """Abstract base-class for regression-specific evaluation criteria.

    Args:
        value_method: method to use to compute the node value.
            - `"average"`: Compute the mean value of the node.
            - `"median"`: Compute the median value of the node.
    """

    def __init__(self, value_method: Literal["average", "median"]) -> None:
        super().__init__()
        self.value_method = value_method

    def value(self, y: Float1D, sample_weight: Float1D) -> float:
        """Compute the node value.

        Args:
            y: Target values in the node of shape `(n_node_samples,)`.
            sample_weight: Weights for samples in the node of shape `(n_node_samples,)`.

        Returns:
            Mean or median of the node.
        """
        match self.value_method:
            case "average":
                value = np.average(y, weights=sample_weight)
            case "median":
                value = weighted_median(y, sample_weight)

        return float(value)

    @abstractmethod
    def impurity(self, y: Float1D, value: float, sample_weight: Float1D) -> float:
        """Compute the node impurity.

        Args:
            y: Target values in the node of shape `(n_node_samples,)`.
            value: Mean or median of the node.
            sample_weight: Weights for samples in the node of shape `(n_node_samples,)`.

        Returns:
            Impurity of the node.
        """
        ...

    def value_impurity(
        self, y: Float1D, sample_weight: Float1D
    ) -> tuple[float | Float1D, float]:
        """Compute the node value and impurity.

        Args:
            y: Target values in the node of shape `(n_node_samples,)`.
            sample_weight: Weights for samples in the node of shape `(n_node_samples,)`.

        Returns:
            Mean, median or class proportions of the node.
            Impurity of the node.
        """
        value = self.value(y=y, sample_weight=sample_weight)
        impurity = self.impurity(y=y, value=value, sample_weight=sample_weight)
        return value, impurity


class BaseClassificationCriterion(BaseCriterion):
    """Abstract base-class for classification-specific evaluation criteria."""

    def __init__(self, n_classes: int) -> None:
        super().__init__()
        self.n_classes = n_classes

    def value(self, y: Float1D, sample_weight: Float1D) -> Float1D:
        """Compute the node value.

        Args:
            y: Target values in the node of shape `(n_node_samples,)`.
            sample_weight: Weights for samples in the node of shape `(n_node_samples,)`.

        Returns:
            Class proportions of the node of shape `(n_classes,)`.
        """
        y_int = y.astype(np.int64)
        class_counts_weighted = np.bincount(
            y_int, weights=sample_weight, minlength=self.n_classes
        ).astype(np.float64)

        return safe_divide(
            class_counts_weighted, class_counts_weighted.sum(), fill_val=0.0
        )

    @abstractmethod
    def impurity(self, value: Float1D) -> float:
        """Compute the node impurity.

        Args:
            value: Class proportions of the node of shape `(n_classes,)`.

        Returns:
            Impurity of the node.
        """
        ...

    def value_impurity(
        self, y: Float1D, sample_weight: Float1D
    ) -> tuple[float | Float1D, float]:
        """Compute the node value and impurity.

        Args:
            y: Target values in the node of shape `(n_node_samples,)`.
            sample_weight: Weights for samples in the node of shape `(n_node_samples,)`.

        Returns:
            Class proportions of the node of shape `(n_classes,)`.
            Impurity of the node.
        """
        value = self.value(y=y, sample_weight=sample_weight)
        impurity = self.impurity(value=value)
        return value, impurity


class SquaredErrorCriterion(BaseRegressionCriterion):
    """Mean Squared Error (MSE) criterion."""

    def __init__(self) -> None:
        super().__init__(value_method="average")

    def impurity(
        self,
        y: Float1D,
        value: float,
        sample_weight: Float1D,
    ) -> float:
        error_sq = (y - value) ** 2
        impurity = float(
            safe_divide(
                (sample_weight * error_sq).sum(), sample_weight.sum(), fill_val=0.0
            )
        )

        return impurity


class AbsoluteErrorCriterion(BaseRegressionCriterion):
    """Mean Absolute Error (MAE) criterion."""

    def __init__(self) -> None:
        super().__init__(value_method="median")

    def impurity(
        self,
        y: Float1D,
        value: float,
        sample_weight: Float1D,
    ) -> float:
        abs_error = np.abs(y - value)
        impurity = float(
            safe_divide(
                (sample_weight * abs_error).sum(), sample_weight.sum(), fill_val=0.0
            )
        )

        return impurity


class PoissonCriterion(BaseRegressionCriterion):
    """Half Mean Poisson Deviance criterion."""

    def __init__(self) -> None:
        super().__init__(value_method="average")

    def impurity(
        self,
        y: Float1D,
        value: float,
        sample_weight: Float1D,
    ) -> float:
        error_scale = safe_divide(y, value, fill_val=EPS.SMOOTH)
        # to avoid log(0)
        error_scale = np.clip(error_scale, EPS.SMOOTH, None)
        mpd_error = y * np.log(error_scale) + value - y
        impurity = float(
            safe_divide((sample_weight * mpd_error).sum(), sample_weight.sum())
        )

        return impurity


class GiniCriterion(BaseClassificationCriterion):
    """Gini Index criterion."""

    def impurity(self, weighted_props: Float1D) -> float:
        return 1.0 - np.sum(weighted_props**2, axis=-1)


class EntropyCriterion(BaseClassificationCriterion):
    """Shannon Information Entropy (cross-entropy) criterion.

    Impurity scale: `[0.0, log2(n_classes)]`.
        - `0.0`: Ideal node purity.
        - `log2(n_classes)`: Maximum node impurity (each class has equal proportion).
    """

    def impurity(self, weighted_props: Float1D) -> float:
        logs = np.log2(np.where(weighted_props > 0.0, weighted_props, 1.0))
        res = -np.sum(weighted_props * logs, axis=-1)

        return res


_CRITERIONS = {
    "squared_error": SquaredErrorCriterion,
    "absolute_error": AbsoluteErrorCriterion,
    "poisson": PoissonCriterion,
    "gini": GiniCriterion,
    "entropy": EntropyCriterion,
}
