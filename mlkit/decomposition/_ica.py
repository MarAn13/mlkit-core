import logging
from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike

from mlkit.base import (
    BaseProjection,
    InverseTransformerMixin,
    TransformerMixin,
    _RandomStateMixin,
    _VerboseMixin,
)
from mlkit.utils._logging import log_estimator_scope
from mlkit.utils._ops import expit
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval, _validate_array

logger = logging.getLogger(__name__)


class ICA(
    BaseProjection,
    TransformerMixin[Float2D],
    InverseTransformerMixin,
    _RandomStateMixin,
    _VerboseMixin,
):
    """ICA (gradient ascent via sigmoid function) implementation according to Andrew Ng 2018 CS229.

    Args:
        n_components: The number of components to keep; if `None`, `n_components` is set to the `min(n_samples, n_features)`.
        max_iter: The maximum number of iterations during fit.
        tol: A positive scalar giving the tolerance at which the unmixing matrix is considered to have converged.
        alpha: Learning rate.
        w_init: Initial unmixing array; if `w_init=None`, then an array of values drawn from a normal distribution of shape `(n_components, n_features)` is used.
        random_state: Used to initialize `w_init` when not specified, with a normal distribution.
        verbose: Verbosity level.

    Attributes:
        n_components_: Effective number of components to keep.
        mean_: Mean over features of shape `(n_features,)`.
        components_: Linear operator to apply to the data to get the independent sources. Has shape `(n_components, n_features)`.
        mixing_: Pseudo-inverse of `components_`. It is the linear operator that maps independent sources to the data. Has shape `(n_components, n_features)`.
        n_iter_: Number of iterations taken to converge.
    """

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        "n_components": [Interval(int, 1, None, "left"), None],
        "max_iter": [Interval(int, 1, None, "left")],
        "tol": [Interval(float, 0.0, None, "left")],
        "alpha": [Interval(float, 0.0, None, "neither")],
        "w_init": [ArrayLike, None],
        "random_state": [RandomStateType],
        "verbose": [VerboseType],
    }

    n_components_: int
    mean_: Float1D
    components_: Float2D
    mixing_: Float2D
    n_iter_: int

    def __init__(
        self,
        n_components: int | None = None,
        max_iter: int = 200,
        tol: float = 0.0001,
        alpha: float = 0.01,
        w_init: ArrayLike | None = None,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        super().__init__()

        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.alpha = alpha
        self.w_init = w_init
        self.random_state = random_state
        self.verbose = verbose

    @log_estimator_scope
    def _fit(self, x: Float2D) -> None:
        n_samples, n_features = x.shape

        match self.n_components:
            case None:
                self.n_components_ = min(n_samples, n_features)
            case int():
                if self.n_components > min(n_samples, n_features):
                    raise ValueError(
                        f"n_components={self.n_components} cannot be greater than min(n_samples, n_features)={min(n_samples, n_features)}"
                    )

                self.n_components_ = self.n_components

        self.mean_ = x.mean(axis=0)

        if self.w_init is not None:
            self.w_init_ = _validate_array(
                self.w_init, ndim=2, dtype=np.float64, allow_nan=False
            )
            if self.w_init_.shape != (self.n_components_, n_features):
                raise ValueError(
                    f"Expected w_init of shape (n_components, n_features), got {self.w_init_.shape}"
                )
        else:
            self.w_init_ = self._rng.normal(size=(self.n_components_, n_features))

        x = self._process_data(x)
        W = self.w_init_
        converged = False
        for i in range(self.max_iter):
            W_old = W.copy()
            # update rule
            W += self.alpha * ((1.0 - 2.0 * expit(W @ x.T)) @ x + np.linalg.pinv(W).T)
            # convergence check
            if np.linalg.norm(W - W_old) < self.tol:
                converged = True
                break

        if not converged:
            logger.warning(
                "Initialization did not converge. Consider increasing max_iter"
            )

        components = W
        mixing = np.linalg.pinv(W)
        n_iter = i + 1

        self.components_ = components
        self.mixing_ = mixing
        self.n_iter_ = n_iter

    def _process_data(self, x: Float2D, backward: bool = False) -> Float2D:
        """Apply data processing: center.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.
            backward: Whether to restore the original data.
        """
        if not backward:
            x = x - self.mean_
        else:
            x = x + self.mean_

        return x

    def _transform(self, x: Float2D) -> Float2D:
        """Recover the sources from `x` (apply the unmixing matrix).

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.

        Returns:
            Estimated sources obtained by transforming the data with the estimated unmixing matrix; shape `(n_samples, n_components)`.
        """
        x = self._process_data(x)
        x_new = x @ self.components_.T

        return x_new

    def _inverse_transform(self, x: Float2D) -> Float2D:
        """Transform the sources back to the mixed data (apply mixing matrix).

        Args:
            x: Estimated independent sources of shape `(n_samples, n_components)`.

        Returns:
            Reconstructed data obtained with the mixing matrix; shape `(n_samples, n_features)`.
        """
        if x.shape[1] != self.n_components_:
            raise ValueError(
                f"Expected features of shape (n_samples, n_components) with n_components={self.n_components_}, got {x.shape}"
            )

        x_original = x @ self.mixing_.T
        x_original = self._process_data(x_original, backward=True)

        return x_original

    def fit_transform(self, x: ArrayLike, y: None = None) -> Float2D:
        self.fit(x)
        return self.transform(x)
