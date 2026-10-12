from typing import ClassVar, Literal

import numpy as np
from tqdm.auto import tqdm

from mlkit.base import BaseRegressor
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._loss import HalfSquaredError
from mlkit.utils._ops import safe_divide
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval

from ._ops import init_batch_size


class LinearRegression(BaseRegressor):
    """Linear regression (least squares) implementation.

    Args:
        penalty: The regularization used.
            - `"l1"`: The L1 regularization (Lasso regression). Note that `"l1"` is only supported by the `"gradient"` solver (via proximal gradient descent).
            - `"l2"`: The L2 regularization (Ridge regression).
            - `None`: No regularization applied.
        solver: The algorithm used to optimize the coefficients.
            - `"normal_eq"`: Use the normal equations. Recommended as the default option for small-medium datasets.
            - `"gradient"`: Use the mini-batch gradient descent. Recommended to use with large datasets.
        C: Inverse of regularization strength. Smaller valuers specify stronger regularization. `C=np.inf` results in no regularization. Ignored when `penalty=None`.
        eta: Learning rate.
        tol: Tolerance for stopping criterion.
        batch_size: The batch size to be used with gradient descent (if `solver="gradient"`). If "auto" the batch size is dynamically chosen based on the `n_samples`.
        max_iter: Maximum number of iterations taken for the solvers to converge. Used when `solver="gradient"`.
        fit_intercept: Whether to optimize the intercept or keep it zero.
        random_state: Used to shuffle the data when `solver="gradient"`.
        verbose: Verbosity level.

    Attributes:
        intercept_: The coefficient that controls the intercept with the y-axis.
        theta_: The coefficients that control the scaling in each feature dimension. Has shape `(n_features,)`.
        batch_size_: The batch size used in the mini-batch gradient descent solver.
        loss_: The loss class used in the gradient descent solver. Provides loss and gradient computations.
    """

    _parameter_constraints: ClassVar[dict] = {
        "penalty": ("l1", "l2", None),
        "solver": ("normal_eq", "gradient"),
        "C": (Interval(float, 0.0, None, "neither"),),
        "eta": (Interval(float, 0.0, None, "neither"),),
        "tol": (Interval(float, 0.0, None, "left"),),
        "batch_size": (Interval(int, 0, None, "neither"), "auto"),
        "max_iter": (Interval(int, 1, None, "left"),),
        "fit_intercept": (bool,),
        "random_state": (RandomStateType,),
        "verbose": (VerboseType,),
    }

    intercept_: float
    theta_: Float1D
    batch_size_: int
    loss_: HalfSquaredError

    def __init__(
        self,
        penalty: Literal["l1", "l2"] | None = None,
        solver: Literal["normal_eq", "gradient"] = "normal_eq",
        C: float = 100.0,
        eta: float = 0.1,
        tol: float = 1e-6,
        batch_size: int | Literal["auto"] = "auto",
        max_iter: int = 10000,
        fit_intercept: bool = True,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        super().__init__(verbose=verbose, random_state=random_state)

        self.penalty = penalty
        self.solver = solver
        self.C = C
        self.eta = eta
        self.tol = tol
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.fit_intercept = fit_intercept
        self.random_state = random_state
        self.verbose = verbose

    def _fit(self, x: Float2D, y: Float1D, sample_weight: Float1D) -> None:
        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
            if self.penalty == "l1" and self.solver == "normal_eq":
                raise ValueError(
                    f"L1 penalty is only supported by the 'gradient' solver, got {self.solver!r}"
                )

            match self.batch_size:
                case int():
                    self.batch_size_ = self.batch_size
                case "auto":
                    n_samples = x.shape[0]
                    self.batch_size_ = init_batch_size(n_samples)

            self.loss_ = HalfSquaredError()

            match self.solver:
                case "normal_eq":
                    scope_logger.info("Fitting using the normal equations...")
                    self._fit_normal_equations_qr(x, y, sample_weight)
                case "gradient":
                    scope_logger.info("Fitting using the gradient descent...")
                    self._fit_gradient(x, y, sample_weight)

    def _fit_normal_equations_classic(
        self,
        x: Float2D,
        y: Float1D,
        sample_weight: Float1D,
    ) -> None:
        """Fit the coefficients using the normal equations."""
        if self.fit_intercept:
            # add intercept (dummy) term
            X = np.concat([np.ones((x.shape[0], 1)), x], axis=1)
        else:
            X = x

        # apply L2 regularization, identity otherwise
        penalty = np.eye(X.shape[1], dtype=np.float64)
        if self.fit_intercept:
            penalty[0, 0] = 0.0
        if self.penalty == "l2":
            penalty *= 1.0 / self.C

        Theta = (
            np.linalg.pinv(X.T @ (sample_weight[:, np.newaxis] * X) + penalty)
            @ X.T
            @ (sample_weight * y)
        )

        if self.fit_intercept:
            self.intercept_ = Theta[0]
            self.theta_ = Theta[1:]
        else:
            self.intercept_ = 0.0
            self.theta_ = Theta

    def _fit_normal_equations_qr(
        self,
        x: Float2D,
        y: Float1D,
        sample_weight: Float1D,
    ) -> None:
        """Fit the coefficients using the normal equations.

        QR implementation is recommended for numerical stability and computational cost.
        Source: https://ericdarve.github.io/NLA/content/LS_using_QR.html.

        L2 regularization is added using matrix augmentation trick.
        Source: https://arxiv.org/html/2006.00371v2#S4.
        """
        if self.fit_intercept:
            # add intercept (dummy) term
            X = np.concat([np.ones((x.shape[0], 1)), x], axis=1)
        else:
            X = x

        # apply the root to satisfy QR (due to Gram-Schmidt process in which 2-norms are computed)
        sqrt_w = np.sqrt(sample_weight)
        X *= sqrt_w[:, np.newaxis]
        y *= sqrt_w

        if self.penalty == "l2":
            n_features = X.shape[1]
            penalty = np.eye(n_features, dtype=np.float64)
            if self.fit_intercept:
                penalty[0, 0] = 0.0

            # add L2 to each coefficient independently
            X = np.vstack([X, np.sqrt(1.0 / self.C) * penalty])
            y = np.concat([y, np.zeros(n_features, dtype=np.float64)])

        Q, R = np.linalg.qr(X, mode="reduced")
        Theta = np.linalg.solve(R, Q.T @ y)

        if self.fit_intercept:
            self.intercept_ = Theta[0]
            self.theta_ = Theta[1:]
        else:
            self.intercept_ = 0.0
            self.theta_ = Theta

    def _fit_gradient(self, x: Float2D, y: Float1D, sample_weight: Float1D) -> None:
        """Gradient descent solver.

        Supports l1 and l2 penalties. For l1, ISTA is used to avoid near-zero oscillation which is inherent in case of subgradients.
        ISTA source: https://junwei-lu.github.io/bst236/chapter_optimization/proximal_gradient_descent/#example-lasso.
        """
        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
            n_samples, n_features = x.shape

            # init the coefficients
            self.intercept_ = 0.0
            self.theta_ = np.zeros(n_features, dtype=np.float64)

            if self.fit_intercept:
                # add dummy for intercept
                X = np.concat([np.ones((n_samples, 1)), x], axis=1)
            else:
                X = x

            match self.penalty:
                case "l1":
                    penalty_cost = lambda w: (1.0 / self.C) * np.abs(w).sum()
                    # penalty_grad = lambda w: (1.0 / self.C) * np.sign(w)
                    penalty_grad = lambda w: 0.0
                    penalty_proximal_step = lambda w, threshold: (
                        np.sign(w) * np.maximum(np.abs(w) - threshold, 0.0)
                    )
                case "l2":
                    penalty_cost = lambda w: (0.5 / self.C) * np.dot(w, w)
                    penalty_grad = lambda w: (1.0 / self.C) * w
                    penalty_proximal_step = lambda w, _: w
                case None:
                    penalty_cost = lambda w: 0.0
                    penalty_grad = lambda w: 0.0
                    penalty_proximal_step = lambda w, _: w

            indices = np.arange(n_samples)
            # take all data (with possible incomplete latest batch)
            n_batches = (n_samples + self.batch_size_ - 1) // self.batch_size_
            eta = self.eta

            # stopping criterion
            n_iter_no_change = 10

            cur_iter_no_change = 0
            best_cost = np.inf
            verbose_interval = 10

            pbar = tqdm(
                desc="Running gradient descent...",
                total=self.max_iter,
                mininterval=0.5,
                disable=self._verbose == VerboseLevel.SILENT,
            )

            # loss and raw gradient placeholder on the full batch size
            full_loss = np.empty(self.batch_size_, dtype=np.float64)
            full_raw_grad = np.empty(self.batch_size_, dtype=np.float64)
            prev_cost = np.inf
            cur_iter = 0
            for cur_iter in range(self.max_iter):
                self._rng.shuffle(indices)
                cost = 0

                for i in range(n_batches):
                    b_idx = indices[i * self.batch_size_ : (i + 1) * self.batch_size_]
                    b_len = len(b_idx)

                    b_X = X[b_idx]
                    b_y = y[b_idx]
                    b_w = sample_weight[b_idx]

                    if self.fit_intercept:
                        # ignore dummy feature
                        b_y_pred = self._predict(b_X[:, 1:])
                    else:
                        b_y_pred = self._predict(b_X)

                    self.loss_.loss_gradient(
                        y_true=b_y,
                        raw_prediction=b_y_pred,
                        sample_weight=b_w,
                        loss_out=full_loss[:b_len],
                        gradient_out=full_raw_grad[:b_len],
                    )

                    cost += full_loss[:b_len].sum()

                    grad = b_X.T @ full_raw_grad[:b_len]
                    grad[:] = safe_divide(grad, b_w.sum())

                    if self.fit_intercept:
                        self.intercept_ -= eta * grad[0]
                        self.theta_ -= eta * (
                            grad[1:] + penalty_grad(self.theta_) / n_batches
                        )
                    else:
                        self.theta_ -= eta * (
                            grad + penalty_grad(self.theta_) / n_batches
                        )

                    # proximal step for L1, identity otherwise
                    self.theta_[:] = penalty_proximal_step(
                        self.theta_, eta / (self.C * n_batches)
                    )

                cost = cost / sample_weight.sum() + penalty_cost(self.theta_)
                # stopping creterion
                if cost < best_cost:
                    if cost < best_cost - self.tol:
                        cur_iter_no_change = 0
                    else:
                        cur_iter_no_change += 1
                    best_cost = cost
                else:
                    cur_iter_no_change += 1
                    # adaptive lr decay
                    if cur_iter_no_change % 2 == 0:
                        eta *= 0.5
                        scope_logger.debug(
                            f"Cost hasn't changed significantly in {cur_iter_no_change} epochs. Applying learning rate decay, lr={eta:.6f}"
                        )

                if cur_iter % verbose_interval == 0:
                    scope_logger.debug(
                        f"Epoch: {cur_iter} | Best cost: {best_cost:.6f} | Cost: {cost:.6f} | Cost diff: {(cost - prev_cost):.6f}"
                    )
                    prev_cost = cost

                pbar.update(1)

                # check stopping criterion
                if cur_iter_no_change == n_iter_no_change:
                    scope_logger.info("Converged successfully (within the tolerance)")
                    break

            pbar.close()

            if cur_iter == self.max_iter:
                scope_logger.warning(
                    "Failed to converge, stopping criterion (maximum number of epochs) reached"
                )

            scope_logger.info(f"Epochs trained: {cur_iter} | Final cost: {cost:.6f}")

    def _predict(self, x: Float2D) -> Float1D:
        raw_preds = self.intercept_ + self.theta_ @ x.T

        if self.solver == "normal_eq":
            return raw_preds
        else:
            # convert from link space to target space
            return self.loss_.link.inverse(raw_preds)
