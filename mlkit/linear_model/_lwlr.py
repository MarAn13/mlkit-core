from typing import Any, ClassVar, Self

import numpy as np
from joblib import Parallel, delayed
from numpy.typing import ArrayLike
from tqdm.auto import tqdm

from mlkit.base import BaseRegressor, _fit_context, _VerboseMixin
from mlkit.metrics import pairwise_distances
from mlkit.utils._ops import NumericalConstants
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval


class LWLR(BaseRegressor, _VerboseMixin):
    """Locally weighted linear regression (LWLR) implementation.

    Args:
        tau: Bandwidth used to compute the weights.
        alpha: L2 regularization strength. Use `alpha=0.0` for no regularization.
        verbose: Verbosity level.

    Attributes:
        x_: Feature matrix of shape `(n_samples, n_features)`.
        y_: Target values of shape `(n_samples,)`.
    """

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        "tau": [Interval(float, 0.0, None, "neither")],
        "alpha": [Interval(float, 0.0, None, "left")],
        "verbose": [VerboseType],
    }

    x_: Float2D
    y_: Float1D

    def __init__(
        self,
        tau: float = 0.5,
        alpha: float = 1e-4,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        super().__init__()

        self.tau = tau
        self.alpha = alpha
        self.verbose = verbose

    @_fit_context
    def fit(self, x: ArrayLike, y: ArrayLike) -> Self:
        x_arr, y_arr, _ = self._validate_data(x, y, reset=True)

        self._fit(x_arr, y_arr)
        self._is_fitted = True

        return self

    def _fit(self, x: Float2D, y: Float1D) -> None:
        self.x_ = x.copy()
        self.y_ = y.copy()

    def _predict(self, x: Float2D) -> Float1D:
        with Parallel(n_jobs=-1, prefer="processes") as parallel:
            y_pred = parallel(
                delayed(_predict_single_sample)(
                    sample, self.x_, self.y_, self.tau, self.alpha
                )
                for sample in tqdm(
                    x,
                    desc="Processing samples...",
                    disable=self.verbose == VerboseLevel.SILENT,
                )
            )

        return np.array(y_pred, dtype=np.float64)


def _predict_single_sample(
    sample: Float1D, x: Float2D, y: Float1D, tau: float, alpha: float
):
    distance = (
        pairwise_distances(x, sample[np.newaxis, :], metric="euclidean")
    ).ravel()
    weights = np.exp(-(distance**2) / (2 * tau**2))
    # numerical stability
    weights = np.clip(weights, NumericalConstants.EPS_64, None)

    # fit using the normal equations
    # add intercept term
    X = np.concat([np.ones((x.shape[0], 1)), x], axis=1)
    X_w = X * weights[:, np.newaxis]
    A = X.T @ X_w
    b = X.T @ (y * weights)

    penalty_l2 = np.full(A.shape[0], fill_value=alpha, dtype=np.float64)
    # no penalty for intercept
    penalty_l2[0] = 0.0
    A += np.diag(penalty_l2)

    Theta = np.linalg.pinv(A) @ b
    intercept, theta = Theta[0], Theta[1:]

    return (intercept + np.dot(theta, sample)).item()
