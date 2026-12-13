from abc import ABC
from collections.abc import Callable
from functools import partial
from typing import Any, ClassVar, Literal

import numpy as np

from mlkit.base import _EstimatorProtocol, _RandomStateMixin, _VerboseMixin
from mlkit.utils._ops import NumericalConstants
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval

from ._kernels import kernel_linear, kernel_poly, kernel_rbf, kernel_sigmoid


class BaseSVM(ABC, _EstimatorProtocol, _RandomStateMixin, _VerboseMixin):
    """Abstract class for shared functionality between SVM models (SVR, SVC binary).

    Args:
        kernel: Kernel type.
        C: Regularization parameter. The strength of the regularization is inversely proportional to `C`.
        degree: Degree of the polynomial kernel function (`"poly"`).
        coef0: Independent term in kernel function. It is only significant in `"poly"` and `"sigmoid"`.
        gamma: Kernel coefficient for `"rbf"`, `"poly"` and `"sigmoid"`.
            - If `"scale"`, uses `1 / (n_features * x.var())` as the value
            - If `"auto"`, uses `1 / n_features` as the value
            - If `float`, must be non-negative

    Attributes:
        kernel_: Effective kernel function.
        gamma_: Effective gamma parameter.
    """

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        "kernel": [
            "linear",
            "rbf",
            "poly",
            "sigmoid",
            Callable[[Float2D, Float2D], Float2D],
        ],
        "C": [Interval(float, 0.0, None, "neither")],
        "max_iter": [Interval(int, 1, None, "left")],
        "tol": [Interval(float, 0.0, None, "neither")],
        "degree": [Interval(int, 0, None, "left")],
        "coef0": [float],
        "gamma": ["scale", "auto", Interval(float, 0.0, None, "left")],
        "random_state": [RandomStateType],
        "verbose": [VerboseType],
    }

    kernel_: Callable[[Float2D, Float2D], Float2D]
    gamma_: float

    def __init__(
        self,
        kernel: Literal["linear", "rbf", "poly", "sigmoid"]
        | Callable[[Float2D, Float2D], Float2D],
        C: float,
        degree: int,
        coef0: float,
        gamma: Literal["scale", "auto"] | float,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        self.kernel = kernel
        self.C = C
        self.degree = degree
        self.coef0 = coef0
        self.gamma = gamma
        self.random_state = random_state
        self.verbose = verbose

    def _init_parameters(self, x: Float2D) -> None:
        """Initialize shared SVM parameters."""
        n_features = x.shape[1]

        match self.gamma:
            case "scale":
                self.gamma_ = 1.0 / (n_features * float(x.var()))
            case "auto":
                self.gamma_ = 1.0 / n_features
            case int() | float():
                self.gamma_ = float(self.gamma)

        match self.kernel:
            case "linear":
                self.kernel_ = kernel_linear
            case "poly":
                self.kernel_ = partial(
                    kernel_poly, gamma=self.gamma_, coef0=self.coef0, degree=self.degree
                )
            case "rbf":
                self.kernel_ = partial(kernel_rbf, gamma=self.gamma_)
            case "sigmoid":
                self.kernel_ = partial(
                    kernel_sigmoid, gamma=self.gamma_, coef0=self.coef0
                )
            case _ if callable(self.kernel):
                self.kernel_ = self.kernel

    def _select_indices_j(
        self,
        i: int,
        alphas: Float1D,
        E: Float1D,
        C: Float1D,
        method: Literal["random", "hierarchy"] = "hierarchy",
    ) -> Int1D:
        """Selects candidates for the second Lagrange multiplier j.

        Args:
            i: Index of the first selected Lagrange multiplier.
            alphas: Lagrange multipliers of shape `(n_samples,)`.
            E: Prediction errors of shape `(n_samples,)`.
            C: Regularization bounds of shape `(n_samples,)`.
            method: Strategy to select the indices.

        Returns:
            Index candidates for j.
        """
        n_samples = alphas.shape[0]

        match method:
            case "random":
                choices = np.where(np.arange(n_samples) != i)[0]
                return np.array([self._rng.choice(choices)], dtype=np.int64)

            case "hierarchy":
                E_delta = np.abs(E[i] - E)
                # avoid choosing j == i
                E_delta[i] = -np.inf

                # get non-bound indices
                mask_non_bound = (
                    (np.abs(alphas) > NumericalConstants.ATOL_64)
                    & (alphas < C - NumericalConstants.ATOL_64)
                    & (alphas > -C + NumericalConstants.ATOL_64)
                )

                indices_j_parts = []

                if mask_non_bound.any():
                    non_bound_indices = np.where(mask_non_bound)[0]

                    E_delta_nb = E_delta.copy()
                    E_delta_nb[~mask_non_bound] = -np.inf

                    # get index with maximum error delta among non-bound
                    max_delta_idx = np.argmax(E_delta_nb)
                    indices_j_parts.append(np.array([max_delta_idx], dtype=np.int64))

                    # shuffle remaining non-bound indices
                    remaining_non_bound = non_bound_indices[
                        non_bound_indices != max_delta_idx
                    ]
                    if remaining_non_bound.size > 0:
                        indices_j_parts.append(
                            self._rng.permutation(remaining_non_bound)
                        )

                # append all other indices as a fallback
                mask_used = mask_non_bound.copy()
                # filter i-th index out
                mask_used[i] = True

                fallback_indices = np.where(~mask_used)[0]
                if fallback_indices.size > 0:
                    indices_j_parts.append(self._rng.permutation(fallback_indices))

                return (
                    np.concatenate(indices_j_parts)
                    if indices_j_parts
                    else np.array([], dtype=np.int64)
                )
