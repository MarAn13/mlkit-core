from typing import Self

import numpy as np
from tqdm.auto import tqdm

from mlkit.base import BaseRegressor
from mlkit.metrics import pairwise_distances
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._typing import (
    Features,
    NonNegativeFloat,
    Samples1D,
    TargetLabels,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval, _validate_params


class LWLR(BaseRegressor):
    """
    Locally Weighted Linear Regression implementation.

    Args:
        tau: bandwidth used to compute the weights
        verbose: verbosity level
    """

    _parameter_constraints = {
        "tau": [Interval(float, 0.0, None, "neither")],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        tau: NonNegativeFloat = 0.5,
        verbose: VerboseType = VerboseLevel.INFO,
    ) -> None:
        super().__init__(verbose)
        self.x_ = None
        self.y_ = None
        self.intercept_ = None
        self.theta_ = None
        self.verbose = verbose
        self.tau = tau

    def _predict(self, x: Features) -> TargetLabels:
        y_pred = np.zeros((x.shape[0],))
        for i, sample in tqdm(
            enumerate(x),
            total=len(x),
            desc="Predicting weighted...",
            mininterval=0.5,
            disable=self.verbose == VerboseLevel.SILENT,
        ):
            distance = (
                pairwise_distances(self.x_, sample[np.newaxis, :], metric="euclidean")
            ).ravel()
            weights = np.exp(-(distance**2) / (2 * self.tau**2))
            weights = np.clip(weights, a_min=1e-12, a_max=None)  # numerical stability

            self._fit_normal_equations(weights)
            y_pred[i] = (self.intercept_ + self.theta_ @ sample.T).item()

        return y_pred

    @_validate_params
    def fit(self, x: Features, y: TargetLabels) -> Self:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            x, y, _ = self._validate_data(x, y, reset=True)
            self.x_ = x
            self.y_ = y
            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit_normal_equations(self, weights: Samples1D) -> None:
        # add intercept term
        X = np.concat([np.ones((self.x_.shape[0], 1)), self.x_], axis=1)
        X_w = X.T * weights
        Theta = np.linalg.pinv(X_w @ X) @ X_w @ self.y_
        self.intercept_ = Theta[0]
        self.theta_ = Theta[1:]
