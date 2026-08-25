from abc import ABC, abstractmethod
from typing import Literal, override

import numpy as np

from mlkit.utils._ops import EPS, safe_divide, weighted_median
from mlkit.utils._typing import Float1D, PositiveInt, TargetLabels, TargetValues


class BaseCriterion(ABC): ...


class BaseRegressionCriterion(BaseCriterion):
    def __init__(self, value_method: Literal["average", "median"]) -> None:
        super().__init__()
        self.value_method = value_method

    def node_value(self, y: TargetValues, sample_weight: Float1D) -> float:
        """Calculate a node value (average or median)."""
        match self.value_method:
            case "average":
                value = np.average(y, weights=sample_weight)
            case "median":
                value = weighted_median(y, sample_weight)

        return float(value)

    def is_pure_node(self, node_value: Float1D, impurity: float):
        return False

    @abstractmethod
    def impurity(
        self, y: TargetValues, node_value: np.floating, sample_weight: Float1D, /
    ) -> float:
        """Calculate the impurity of a node."""


class BaseClassificationCriterion(BaseCriterion):
    def __init__(self, n_classes: PositiveInt) -> None:
        super().__init__()
        self.n_classes = n_classes

    def node_value(self, y: TargetLabels, sample_weight: Float1D) -> Float1D:
        """Calculate a node value (weighted class proportions)."""
        class_counts_weighted = np.bincount(
            y, weights=sample_weight, minlength=self.n_classes
        ).astype(np.float64)

        return safe_divide(
            class_counts_weighted, class_counts_weighted.sum(), fill_val=0.0
        )

    def is_pure_node(self, node_value: Float1D, impurity: float):
        return np.max(node_value) >= (1.0 - EPS.SMOOTH)

    @abstractmethod
    def impurity(self, weighted_props: Float1D) -> float | Float1D:
        """Calculate the impurity of a node."""


class SquaredErrorCriterion(BaseRegressionCriterion):
    """Squared error criterion."""

    def __init__(self) -> None:
        super().__init__(value_method="average")

    @override
    def impurity(
        self, y: TargetValues, y_mean: np.floating, sample_weight: Float1D, /
    ) -> float:
        sq_error = (y - y_mean) ** 2
        impurity = float(
            safe_divide(
                (sample_weight * sq_error).sum(), sample_weight.sum(), fill_val=0.0
            )
        )

        return impurity


class AbsoluteErrorCriterion(BaseRegressionCriterion):
    """Absolute error criterion."""

    def __init__(self) -> None:
        super().__init__(value_method="median")

    @override
    def impurity(
        self, y: TargetValues, y_median: np.floating, sample_weight: Float1D, /
    ) -> float:
        abs_error = np.abs(y - y_median)
        impurity = float(
            safe_divide((sample_weight * abs_error).sum(), sample_weight.sum())
        )

        return impurity


class PoissonCriterion(BaseRegressionCriterion):
    """Half mean Poisson deviance criterion."""

    def __init__(self) -> None:
        super().__init__(value_method="average")

    @override
    def impurity(
        self, y: TargetValues, y_mean: np.floating, sample_weight: Float1D, /
    ) -> float:
        error_scale = safe_divide(y, y_mean, fill_val=EPS.SMOOTH)
        # to avoid log(0)
        error_scale = np.clip(error_scale, a_min=EPS.SMOOTH, a_max=None)
        mpd_error = y * np.log(error_scale) + y_mean - y
        impurity = float(
            safe_divide((sample_weight * mpd_error).sum(), sample_weight.sum())
        )

        return impurity


class GiniCriterion(BaseClassificationCriterion):
    """Gini criterion."""

    @override
    def impurity(self, weighted_props: Float1D, /) -> float | Float1D:
        return 1.0 - np.sum(weighted_props**2, axis=-1)


class EntropyCriterion(BaseClassificationCriterion):
    """Entropy (cross-entropy) criterion.

    Impurity scale: [0.0, log2(n_classes)]
        0.0: ideal node purity
        log2(n_classes): maximum node impurity (each class has equal proportion)
    """

    @override
    def impurity(self, weighted_props: Float1D, /) -> float | Float1D:
        logs = np.log2(np.where(weighted_props > 0, weighted_props, 1.0))
        res = -np.sum(weighted_props * logs, axis=-1)

        return res


_CRITERIONS = {
    "squared_error": SquaredErrorCriterion,
    "absolute_error": AbsoluteErrorCriterion,
    "poisson": PoissonCriterion,
    "gini": GiniCriterion,
    "entropy": EntropyCriterion,
}
