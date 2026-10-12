from collections.abc import Callable
from typing import ClassVar, Literal

import numpy as np
from tqdm.auto import tqdm

from mlkit.base import BaseRegressor
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._ops import EPS
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval

from ._base import BaseSVM


class SVR(BaseRegressor, BaseSVM):
    """Epsilon-Support Vector Regressor (epsilon-SVR) using generalized Sequential Minimal Optimization (SMO).

    Args:
        kernel: Kernel type.
        C: Regularization parameter. The strength of the regularization is inversely proportional to `C`.
        max_iter: Maximum number of iterations in the SMO algorithm.
        tol: Tolerance for stopping criterion.
        epsilon: Epsilon in the epsilon-SVR model. It specifies the epsilon-tube within which no penalty is associated in the training loss function with points predicted within a distance epsilon from the actual value.
        degree: Degree of the polynomial kernel function (`"poly"`).
        coef0: Independent term in kernel function. It is only significant in `"poly"` and `"sigmoid"`.
        gamma: Kernel coefficient for `"rbf"`, `"poly"` and `"sigmoid"`.
            - if `"scale"`, uses `1 / (n_features * x.var())` as the value
            - if `"auto"`, uses `1 / n_features` as the value
            - if float, must be non-negative
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.

    Attributes:
        kernel_: Effective kernel function.
        gamma_: Effective gamma value.
        dual_coef_: Coefficients of the support vectors in the decision function. Has shape `(n_support,)`.
        intercept_: Intercept term.
        support_: Indices of support vectors. Has shape `(n_support,)`.
        support_vectors_: Support vectors. Has shape `(n_support, n_features)`.

    References:
        - Flake, G. W., & Lawrence, S. (2002). Efficient SVM Regression Training with SMO. Machine Learning, 46(1-3), 271-290.
          https://doi.org/10.1023/a:1012474916001
    """

    _parameter_constraints: ClassVar[dict] = {
        **BaseSVM._parameter_constraints,
        "epsilon": (Interval(float, 0.0, None, "left"),),
    }

    dual_coef_: Float1D
    intercept_: float
    support_: Int1D
    support_vectors_: Float2D

    def __init__(
        self,
        kernel: Literal["linear", "rbf", "poly", "sigmoid"]
        | Callable[[Float2D, Float2D], Float2D] = "linear",
        C: float = 1.0,
        max_iter: int = 1000,
        tol: float = 1e-3,
        epsilon: float = 0.1,
        degree: int = 3,
        coef0: float = 0.0,
        gamma: Literal["scale", "auto"] | float = "scale",
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        BaseRegressor.__init__(self, random_state=random_state, verbose=verbose)
        BaseSVM.__init__(
            self,
            kernel=kernel,
            C=C,
            degree=degree,
            coef0=coef0,
            gamma=gamma,
        )

        self.max_iter = max_iter
        self.tol = tol
        self.epsilon = epsilon
        self.random_state = random_state
        self.verbose = verbose

    def _fit(self, x: Float2D, y: Float1D, sample_weight: Float1D) -> None:
        self._init_parameters(x)
        self._fit_smo(x, y, sample_weight)

    def _fit_smo(self, x: Float2D, y: Float1D, sample_weight: Float1D) -> None:
        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
            n_samples = x.shape[0]

            alphas = np.zeros(n_samples, dtype=np.float64)
            intercept = 0.0

            weights = sample_weight / sample_weight.mean()
            C = weights * self.C

            cached_kernel = self.kernel_(x, x)
            E = self._get_error(cached_kernel, y, alphas, intercept)

            pbar = tqdm(
                desc="Running SMO...",
                total=self.max_iter,
                mininterval=0.5,
                disable=self.verbose == VerboseLevel.SILENT,
            )

            examine_all = True
            iter_i = 0
            for iter_i in range(self.max_iter):
                # optimization steps performed at current iteration
                iter_steps = 0

                if examine_all:
                    # loop over the data
                    for i in range(n_samples):
                        status, j, alpha_i_new, alpha_j_new, intercept_new = (
                            self._optimize_loop(
                                i, cached_kernel, alphas, intercept, C, E
                            )
                        )

                        if status:
                            E += (
                                (alpha_i_new - alphas[i]) * cached_kernel[:, i]
                                + (alpha_j_new - alphas[j]) * cached_kernel[:, j]
                                + (intercept_new - intercept)
                            )
                            alphas[i], alphas[j] = alpha_i_new, alpha_j_new
                            intercept = intercept_new
                            iter_steps += 1
                else:
                    # iterate over non-bound
                    mask_non_bound = (
                        (np.abs(alphas) > EPS.FLOAT_64)
                        & (alphas < C - EPS.FLOAT_64)
                        & (alphas > -C + EPS.FLOAT_64)
                    )
                    non_bound_indices = np.arange(n_samples)[mask_non_bound]

                    for i in non_bound_indices:
                        status, j, alpha_i_new, alpha_j_new, intercept_new = (
                            self._optimize_loop(
                                i, cached_kernel, alphas, intercept, C, E
                            )
                        )

                        if status:
                            E += (
                                (alpha_i_new - alphas[i]) * cached_kernel[:, i]
                                + (alpha_j_new - alphas[j]) * cached_kernel[:, j]
                                + (intercept_new - intercept)
                            )
                            alphas[i], alphas[j] = alpha_i_new, alpha_j_new
                            intercept = intercept_new
                            iter_steps += 1

                if examine_all and iter_steps == 0:
                    scope_logger.debug(
                        "SMO successfully converged. No Lagrange multipliers left to optimize"
                    )
                    break

                if examine_all:
                    examine_all = False
                elif iter_steps == 0:
                    examine_all = True

                pbar.update(1)

            pbar.close()

            if iter_i == self.max_iter - 1:
                scope_logger.warning(
                    "SMO failed to converge within the iteration limit. Consider increasing 'max_iter' or/and 'tol'"
                )

            self.support_ = np.arange(n_samples, dtype=np.int64)[
                np.abs(alphas) > EPS.FLOAT_64
            ]
            self.support_vectors_ = x[self.support_]
            self.dual_coef_ = alphas[self.support_]
            self.intercept_ = intercept

    def _get_error(
        self,
        cached_kernel: Float2D,
        y: Float1D,
        alphas: Float1D,
        intercept: float,
    ) -> Float1D:
        """Compute the prediction errors.

        Used to determine violations of KKT conditions and choose the next alpha pairs.

        Args:
            cached_kernel: Precomputed Gram matrix (kernel) of shape `(n_samples, n_samples)`.
            y: Continuous target values of shape `(n_samples,)`.
            alphas: Lagrange multipliers of shape `(n_samples,)`.
            intercept: Intercept term.

        Returns:
            The prediction errors of shape `(n_samples,)`.
        """
        scores = alphas @ cached_kernel + intercept
        return scores - y

    def _optimize_loop(
        self,
        i: int,
        cached_kernel: Float2D,
        alphas: Float1D,
        intercept: float,
        C: Float1D,
        E: Float1D,
    ) -> tuple[bool, int, float, float, float]:
        """Optimization control loop for a selected first Lagrange multiplier (index `i`).

        Iterates over potential candidates for the second multiplier (index `j`) and attempts to execute a successful SMO optimization step.

        Args:
            i: Index of the first selected Lagrange multiplier.
            cached_kernel: Precomputed Gram matrix (kernel) of shape `(n_samples, n_samples)`.
            alphas: Lagrange multipliers of shape `(n_samples,)`.
            intercept: Intercept term.
            C: Regularization bounds of shape `(n_samples,)`.
            E: Prediction errors of shape `(n_samples,)`.

        Returns:
            `True` if an optimization step succeeded, `False` otherwise.
            The index `j` of the second optimized multiplier (`0` if failed).
            Optimized value for the i-th Lagrange multiplier (`0.0` if failed).
            Optimized value for the j-th Lagrange multiplier (`0.0` if failed).
            Newly computed intercept term (`0.0` if failed).
        """
        bad_condition = (False, 0, 0.0, 0.0, 0.0)

        # i needs to violate KKT to be eligible for optimization
        if self._is_kkt_satisfied(alphas[i], E[i], C[i]):
            return bad_condition

        indices_j = self._select_indices_j(i, alphas, E, C, method="hierarchy")
        if len(indices_j) == 0:
            return bad_condition

        for j in indices_j:
            step_status, alpha_i_new, alpha_j_new, intercept_new = self._optimize_step(
                cached_kernel,
                alphas,
                intercept,
                E,
                C,
                i,
                int(j),
            )

            if step_status:
                return True, int(j), alpha_i_new, alpha_j_new, intercept_new

        return bad_condition

    def _is_kkt_satisfied(self, alpha: float, error: float, C: float) -> bool:
        """Checks whether a Lagrange multiplier satisfies the Karush-Kuhn-Tucker (KKT) conditions.

        Args:
            alpha: Lagrange multiplier in range `[-C, C]`.
            error: Prediction error.
            C: Regularization bound.

        Returns:
            `True` if KKT conditions are strictly satisfied, `False` otherwise.
        """
        abs_error = abs(error)
        abs_alpha = abs(alpha)

        cond1 = abs_alpha <= EPS.FLOAT_64 and abs_error <= self.epsilon + self.tol
        cond2 = (
            EPS.FLOAT_64 < abs_alpha < C - EPS.FLOAT_64
            and self.epsilon - self.tol <= abs_error <= self.epsilon + self.tol
        )
        cond3 = abs_alpha >= C - EPS.FLOAT_64 and abs_error >= self.epsilon - self.tol

        return cond1 or cond2 or cond3

    def _optimize_step(
        self,
        cached_kernel: Float2D,
        alphas: Float1D,
        intercept: float,
        E: Float1D,
        C: Float1D,
        i: int,
        j: int,
    ) -> tuple[bool, float, float, float]:
        """Executes a single SMO optimization step for a pair of Lagrange multipliers.

        Args:
            cached_kernel: Precomputed Gram matrix (kernel) of shape `(n_samples, n_samples)`.
            alphas: Lagrange multipliers of shape `(n_samples,)`.
            intercept: Intercept term.
            E: Prediction errors of shape `(n_samples,)`.
            C: Regularization bounds of shape `(n_samples,)`.
            i: Index of the first selected Lagrange multiplier (violates KKT).
            j: Index of the second selected Lagrange multiplier.

        Returns:
            `True` if the optimization step made sufficient progress, `False` otherwise.
            Optimized value for the i-th Lagrange multiplier.
            Optimized value for the j-th Lagrange multiplier.
            Newly computed intercept term.
        """
        # return in case of no progress
        bad_condition = (False, 0.0, 0.0, 0.0)

        if i == j:
            return bad_condition

        alpha_i, alpha_j = alphas[i], alphas[j]
        E_i, E_j = E[i], E[j]
        C_i, C_j = C[i], C[j]

        s = alpha_i + alpha_j

        # we have 2 main constraints:
        #   -C_i <= alpha_i <= C_i
        #   -C_j <= alpha_j <= C_j
        #
        # we need to select alpha_j such that:
        #   L is the smallest possible value
        #   H is the largest possible value
        #
        # alpha_j places the following constraints:
        #   L >= -C_j
        #   H <= C_j
        #
        # alpha_i places the following constraints (given s = alpha_i + alpha_j):
        #   L >= s - C_i
        #   H <= s + C_i
        #
        # merging the constraints we get:
        #   L = max(-C_j, s - C_i)
        #   H = min(C_j, s + C_i)

        L = max(-C_j, s - C_i)
        H = min(C_j, s + C_i)
        if H - L < EPS.FLOAT_64:
            return bad_condition

        K_ii = cached_kernel[i, i]
        K_ij = cached_kernel[i, j]
        K_jj = cached_kernel[j, j]

        eta = K_ii + K_jj - 2.0 * K_ij
        if eta <= 0:
            # identical input x or kernel doesn't obey Mercer's condition
            return bad_condition

        delta = 2.0 * self.epsilon / eta
        alpha_j_new = alpha_j + (E_i - E_j) / eta
        alpha_i_new = s - alpha_j_new

        if alpha_i_new * alpha_j_new < 0.0:
            if abs(alpha_i_new) >= delta and abs(alpha_j_new) >= delta:
                alpha_j_new = alpha_j_new - np.sign(alpha_j_new) * delta
            else:
                alpha_j_new = np.heaviside(abs(alpha_j_new) - abs(alpha_i_new), 1.0) * s

        # Lagrange improvement tolerance
        alpha_j_new = np.clip(alpha_j_new, L, H)
        if abs(alpha_j_new - alpha_j) < np.sqrt(np.finfo(np.float64).eps):
            # step is too small
            return bad_condition

        # recalculate alpha_i_new according to the clipped j-th value
        alpha_i_new = alpha_i + alpha_j - alpha_j_new

        b1 = (
            intercept
            - E_i
            - (alpha_i_new - alpha_i) * K_ii
            - (alpha_j_new - alpha_j) * K_ij
        )

        # shift by epsilon depending on which bound alpha sits on
        # if alpha is near zero, don't shift
        if alpha_i_new > EPS.FLOAT_64:
            b1 -= self.epsilon
        elif alpha_i_new < -EPS.FLOAT_64:
            b1 += self.epsilon

        b2 = (
            intercept
            - E_j
            - (alpha_i_new - alpha_i) * K_ij
            - (alpha_j_new - alpha_j) * K_jj
        )

        # shift by epsilon depending on which bound alpha sits on
        # if alpha is near zero, don't shift
        if alpha_j_new > EPS.FLOAT_64:
            b2 -= self.epsilon
        elif alpha_j_new < -EPS.FLOAT_64:
            b2 += self.epsilon

        if -C_i < alpha_i_new < C_i and abs(alpha_i_new) > EPS.FLOAT_64:
            intercept_new = b1
        elif -C_j < alpha_j_new < C_j and abs(alpha_j_new) > EPS.FLOAT_64:
            intercept_new = b2
        else:
            intercept_new = (b1 + b2) / 2.0

        return True, alpha_i_new, alpha_j_new, intercept_new

    def _predict(self, x: Float2D) -> Float1D:
        preds = (
            self.dual_coef_ @ self.kernel_(self.support_vectors_, x) + self.intercept_
        )
        return preds
