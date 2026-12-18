from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Self

import numpy as np

from mlkit.utils._typing import Float1D, Float2D


def init_batch_size(n_samples: int) -> int:
    """Dynamically initialize the batch size.

    Takes 2% of `n_samples` and clips to the nearest power of 2.
    """
    min_size, max_size = 16, 512
    batch_size = int(n_samples * 0.02)
    batch_size = max(min_size, min(max_size, batch_size))

    return 2 ** int(np.log2(batch_size))


def line_search(
    objective_fn: Callable[[Float1D, Float2D], float],
    intercept: Float1D,
    theta: Float2D,
    grad: Float2D,
    step: Float2D,
    current_cost: float,
    *,
    fit_intercept: bool = True,
    alpha_0: float = 1.0,
    c: float = 1e-4,
    tau: float = 0.5,
    max_iter: int = 20,
) -> tuple[float, float]:
    """Find step size `alpha` satisfying the Armijo-Goldstein sufficient decrease condition.

    Useful in iterative solvers where the optimization direction is accurate but step size needs adjustment.
    Not suitable for stochastic mini-batch updates or non-smooth objectives (e.g. L1 proximal steps).

    Args:
        objective_fn: Callable `(intercept, theta) -> total_cost` evaluating loss + penalty.
        intercept: Current intercept array of shape `(n_components,)`.
        theta: Current weight matrix of shape `(n_components, n_features)`.
        grad: Objective gradient of shape `(n_features_X, n_components)`.
        step: Descent step vector of shape `(n_features_X, n_components)`.
        current_cost: Objective value at the current `(intercept, theta)`.
        fit_intercept: Whether row 0 of `step` corresponds to `intercept`.
        alpha_0: Initial candidate step size.
        c: Armijo sufficient decrease constant in range `(0, 1)`.
        tau: Step shrinkage factor in range `(0, 1)`.
        max_iter: Maximum number of backtracking halvings.

    Returns:
        Tuple of `(alpha, new_cost)` where `alpha` is the accepted step size and `new_cost` is the objective value at the updated parameters.

    References:
        - Backtracking line search. (2026). In Wikipedia.
          [Wikipedia](https://en.wikipedia.org/w/index.php?title=Backtracking_line_search&oldid=1380951903#Algorithm)
    """
    m = (grad * -step).sum()
    t = -c * m

    alpha = alpha_0
    cand_cost = current_cost

    for _ in range(max_iter):
        if fit_intercept:
            cand_intercept = intercept - alpha * step[0]
            cand_theta = theta - alpha * step[1:].T
        else:
            cand_intercept = intercept
            cand_theta = theta - alpha * step.T

        cand_cost = objective_fn(cand_intercept, cand_theta)
        if current_cost - cand_cost >= alpha * t:
            return alpha, cand_cost

        alpha *= tau

    return alpha, cand_cost


@dataclass(frozen=True, slots=True)
class Penalty:
    r"""Regularization penalty strategy for linear and generalized linear models.

    Args:
        kind: Type of regularization norm to apply.
        reg_strength: Non-negative regularization strength multiplier ($\lambda$).
    """

    kind: Literal["l1", "l2", None]
    reg_strength: float

    def __post_init__(self) -> None:
        if self.kind not in (None, "l1", "l2"):
            raise ValueError(f"Unsupported penalty: {self.kind!r}")
        if self.reg_strength < 0.0:
            raise ValueError("reg_strength must be non-negative")

    @classmethod
    def from_C(cls, kind: Literal["l1", "l2", None], C: float) -> Self:
        if kind is not None and C <= 0.0:
            raise ValueError("C must be strictly positive when penalty is set")

        return cls(kind=kind, reg_strength=0.0 if kind is None else 1.0 / C)

    def cost(self, w: Float1D | Float2D) -> float:
        match self.kind:
            case None:
                return 0.0
            case "l1":
                return float(self.reg_strength * np.abs(w).sum())
            case "l2":
                return float(0.5 * self.reg_strength * np.sum(w**2))

    def grad(self, w: Float1D | Float2D) -> Float1D | Float2D | float:
        match self.kind:
            case "l2":
                return self.reg_strength * w
            case None | "l1":
                return 0.0

    def proximal_step(
        self, w: Float1D | Float2D, threshold: float
    ) -> Float1D | Float2D:
        match self.kind:
            case "l1":
                return np.sign(w) * np.maximum(np.abs(w) - threshold, 0.0)
            case None | "l2":
                return w

    def hessian(self) -> float:
        match self.kind:
            case None:
                return 0.0
            case "l1":
                raise ValueError("Newton-Raphson solver doesn't support L1 penalty")
            case "l2":
                return self.reg_strength
