from collections.abc import Callable, Generator
from typing import ClassVar, Literal

import numpy as np
from tqdm.auto import tqdm

from mlkit.base import BaseClassifier, DecisionFunctionMixin
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._ops import EPS, compute_class_weight
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)

from ._base import BaseSVM


class _SVCBinary(BaseClassifier, DecisionFunctionMixin, BaseSVM):
    """Binary Support Vector Classifier (SVC) using Sequential Minimal Optimization (SMO).

    Args:
        kernel: Kernel type.
        C: Regularization parameter. The strength of the regularization is inversely proportional to `C`.
        max_iter: Maximum number of iterations in the SMO algorithm.
        tol: Tolerance for stopping criterion.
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
        dual_coef_: Dual coefficients of the support vector in the decision function, multiplied by their targets. Has shape `(n_support,)`.
        intercept_: Intercept term.
        support_: Indices of support vectors. Has shape `(n_support,)`.
        support_vectors_: Support vectors. Has shape `(n_support, n_features)`.

    References:
        - Platt, J. (1998). Sequential minimal optimization: A fast algorithm for training support vector machines (MSR-TR-98-14). Microsoft.
          https://www.microsoft.com/en-us/research/publication/sequential-minimal-optimization-a-fast-algorithm-for-training-support-vector-machines/
    """

    _parameter_constraints: ClassVar[dict] = {
        **BaseSVM._parameter_constraints,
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
        degree: int = 3,
        coef0: float = 0.0,
        gamma: Literal["scale", "auto"] | float = "scale",
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        BaseClassifier.__init__(self, random_state=random_state, verbose=verbose)
        BaseSVM.__init__(
            self, kernel=kernel, C=C, degree=degree, coef0=coef0, gamma=gamma
        )

        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.verbose = verbose

    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None:
        # convert to {-1, 1} representation
        y_enc = np.where(y == 0, -1, 1)
        # initialize shared SVM parameters
        self._init_parameters(x)
        self._fit_smo(x, y_enc, sample_weight)

    def _fit_smo(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None:
        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
            n_samples = x.shape[0]

            alphas = np.zeros(n_samples, dtype=np.float64)
            intercept = 0.0

            weights = sample_weight / sample_weight.mean()
            C = weights * self.C

            cached_kernel = self.kernel_(x, x)
            E = self._get_error(cached_kernel, y, alphas, intercept)
            E_y = E * y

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
                    for i in range(n_samples):
                        # loop over the data
                        status, j, alpha_i_new, alpha_j_new, intercept_new = (
                            self._optimize_loop(
                                i, cached_kernel, y, alphas, intercept, C, E, E_y
                            )
                        )

                        if status:
                            delta = (
                                (alpha_i_new - alphas[i]) * y[i] * cached_kernel[:, i]
                                + (alpha_j_new - alphas[j]) * y[j] * cached_kernel[:, j]
                                + (intercept_new - intercept)
                            )
                            E += delta
                            E_y += delta * y

                            alphas[i], alphas[j] = alpha_i_new, alpha_j_new
                            intercept = intercept_new
                            iter_steps += 1
                else:
                    # iterate over non-bound
                    mask_non_bound = (alphas > EPS.FLOAT_64) & (
                        alphas < C - EPS.FLOAT_64
                    )
                    non_bound_indices = np.arange(n_samples)[mask_non_bound]

                    for i in non_bound_indices:
                        status, j, alpha_i_new, alpha_j_new, intercept_new = (
                            self._optimize_loop(
                                i, cached_kernel, y, alphas, intercept, C, E, E_y
                            )
                        )

                        if status:
                            delta = (
                                (alpha_i_new - alphas[i]) * y[i] * cached_kernel[:, i]
                                + (alpha_j_new - alphas[j]) * y[j] * cached_kernel[:, j]
                                + (intercept_new - intercept)
                            )
                            E += delta
                            E_y += delta * y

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

            self.support_ = np.arange(n_samples, dtype=np.int64)[alphas > EPS.FLOAT_64]
            self.support_vectors_ = x[self.support_]
            self.dual_coef_ = alphas[self.support_] * y[self.support_]
            self.intercept_ = intercept

    def _get_error(
        self,
        cached_kernel: Float2D,
        y: Int1D,
        alphas: Float1D,
        intercept: float,
    ) -> Float1D:
        """Compute the prediction errors.

        Used to determine violations of KKT conditions and choose the next alpha pairs.

        Args:
            cached_kernel: Precomputed Gram matrix (kernel) of shape `(n_samples, n_samples)`.
            y: Target values `{-1, 1}` of shape `(n_samples,)`.
            alphas: Lagrange multipliers of shape `(n_samples,)`.
            intercept: Intercept term.

        Returns:
            The prediction errors of shape `(n_samples,)`.
        """
        scores = (alphas * y) @ cached_kernel + intercept
        return scores - y

    def _optimize_loop(
        self,
        i: int,
        cached_kernel: Float2D,
        y: Int1D,
        alphas: Float1D,
        intercept: float,
        C: Float1D,
        E: Float1D,
        E_y: Float1D,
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
            E_y: Signed prediction errors of shape `(n_samples,)`.

        Returns:
            `True` if an optimization step succeeded, `False` otherwise.
            The index `j` of the second optimized multiplier (`0` if failed).
            Optimized value for the i-th Lagrange multiplier (`0.0` if failed).
            Optimized value for the j-th Lagrange multiplier (`0.0` if failed).
            Newly computed intercept term (`0.0` if failed).
        """
        bad_condition = (False, 0, 0.0, 0.0, 0.0)

        # i needs to violate KKT to be eligible for optimization
        if self._is_kkt_satisfied(alphas[i], E_y[i], C[i]):
            return bad_condition

        indices_j = self._select_indices_j(i, alphas, E, C, method="hierarchy")
        if len(indices_j) == 0:
            return bad_condition

        for j in indices_j:
            step_status, alpha_i_new, alpha_j_new, intercept_new = self._optimize_step(
                cached_kernel,
                y,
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

    def _is_kkt_satisfied(self, alpha: float, error_y: float, C: float) -> bool:
        """Checks whether a Lagrange multiplier satisfies the Karush-Kuhn-Tucker (KKT) conditions.

        Args:
            alpha: Lagrange multiplier in range `[0.0, C]`.
            error_y: Signed prediction error. $(f(x_i) - y_i) * y_i = f(x_i) * y_i - 1.0$.
            C: Regularization bound.

        Returns:
            `True` if KKT conditions are strictly satisfied, `False` otherwise.
        """
        cond1 = alpha <= EPS.FLOAT_64 and error_y >= -self.tol
        cond2 = (
            EPS.FLOAT_64 < alpha < C - EPS.FLOAT_64
            and -self.tol - EPS.FLOAT_64 <= error_y <= self.tol + EPS.FLOAT_64
        )
        cond3 = alpha >= C - EPS.FLOAT_64 and error_y <= self.tol

        return cond1 or cond2 or cond3

    def _optimize_step(
        self,
        cached_kernel: Float2D,
        y: Int1D,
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
            y: Target values `{-1, 1}` of shape `(n_samples,)`.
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
        y_i, y_j = y[i], y[j]
        E_i, E_j = E[i], E[j]
        C_i, C_j = C[i], C[j]

        # compute clipping bounds
        if y_i != y_j:
            L = max(0.0, alpha_j - alpha_i)
            H = min(C_j, C_i + alpha_j - alpha_i)
        else:
            L = max(0.0, alpha_i + alpha_j - C_i)
            H = min(C_j, alpha_i + alpha_j)

        if H - L < EPS.FLOAT_64:
            return bad_condition

        K_ii = cached_kernel[i, i]
        K_ij = cached_kernel[i, j]
        K_jj = cached_kernel[j, j]

        eta = K_ii + K_jj - 2.0 * K_ij
        if eta <= 0:
            # identical input x or kernel doesn't obey Mercer's condition
            f1 = y_i * (E_i + intercept) - alpha_i * K_ii - y_i * y_j * alpha_j * K_ij
            f2 = y_j * (E_j + intercept) - y_i * y_j * alpha_i * K_ij - alpha_j * K_jj

            L1 = alpha_i + y_i * y_j * (alpha_j - L)
            H1 = alpha_i + y_i * y_j * (alpha_j - H)

            Psi_L = (
                L1 * f1
                + L * f2
                + 0.5 * L1**2 * K_ii
                + 0.5 * L**2 * K_jj
                + y_i * y_j * L * L1 * K_ij
            )

            Psi_H = (
                H1 * f1
                + H * f2
                + 0.5 * H1**2 * K_ii
                + 0.5 * H**2 * K_jj
                + y_i * y_j * H * H1 * K_ij
            )

            if abs(Psi_L - Psi_H) < 1e-8:
                # can't make progress
                return bad_condition

            alpha_j_new = L if Psi_L < Psi_H else H
        else:
            alpha_j_new = alpha_j + (y_j * (E_i - E_j)) / eta
            alpha_j_new = np.clip(alpha_j_new, L, H)

        # Lagrange improvement tolerance
        eps = 1e-5
        if abs(alpha_j_new - alpha_j) < eps * (alpha_j_new + alpha_j + eps):
            # step is too small
            return bad_condition

        alpha_i_new = alpha_i + y_i * y_j * (alpha_j - alpha_j_new)

        # compute intercept bounds
        b1, b2 = None, None
        if EPS.FLOAT_64 < alpha_i_new < C_i - EPS.FLOAT_64:
            b1 = (
                intercept
                - E_i
                - y_i * (alpha_i_new - alpha_i) * K_ii
                - y_j * (alpha_j_new - alpha_j) * K_ij
            )

        if EPS.FLOAT_64 < alpha_j_new < C_j - EPS.FLOAT_64:
            b2 = (
                intercept
                - E_j
                - y_i * (alpha_i_new - alpha_i) * K_ij
                - y_j * (alpha_j_new - alpha_j) * K_jj
            )

        if b1 is None and b2 is None:
            b1 = (
                intercept
                - E_i
                - y_i * (alpha_i_new - alpha_i) * K_ii
                - y_j * (alpha_j_new - alpha_j) * K_ij
            )
            b2 = (
                intercept
                - E_j
                - y_i * (alpha_i_new - alpha_i) * K_ij
                - y_j * (alpha_j_new - alpha_j) * K_jj
            )

        # compute intercept based on bounds
        if b1 is not None and b2 is not None:
            intercept_new = (b1 + b2) / 2.0
        elif b1 is not None:
            intercept_new = b1
        elif b2 is not None:
            intercept_new = b2

        return True, alpha_i_new, alpha_j_new, intercept_new

    def _decision_function(self, x: Float2D) -> Float1D:
        return (
            self.dual_coef_ @ self.kernel_(self.support_vectors_, x) + self.intercept_
        )

    def _predict(self, x: Float2D) -> Int1D:
        scores = self._decision_function(x)
        class_idx = np.where(scores >= 0.0, 1, 0)
        return self.classes_[class_idx]


class SVC(BaseClassifier, DecisionFunctionMixin):
    """Multi-class Support Vector Classifier (SVC) using a One-vs-One (OvO) strategy.

    This class serves as a multi-class wrapper around the binary SVC (`_SVCBinary`) implementation.

    Args:
        kernel: Kernel type.
        C: Regularization parameter. The strength of the regularization is inversely proportional to `C`.
        max_iter: Maximum number of iterations in the SMO algorithm.
        tol: Tolerance for stopping criterion.
        degree: Degree of the polynomial kernel function (`"poly"`).
        coef0: Independent term in kernel function. It is only significant in `"poly"` and `"sigmoid"`.
        gamma: Kernel coefficient for `"rbf"`, `"poly"` and `"sigmoid"`.
            - if `"scale"`, uses `1 / (n_features * x.var())` as the value
            - if `"auto"`, uses `1 / n_features` as the value
            - if float, must be non-negative
        class_weight: Weights associated with classes in the form `{class_label: weight}`. Set the parameter `C` of class `i` to `class_weight[i] * C` for SVC. If not given, all classes are supposed to have weight one. The `"balanced"` mode uses the values of `y` to automatically adjust weights inversely proportional to class frequencies in the input data as `n_samples / (n_classes * np.bincount(y))`.
        decision_function_shape: Whether to return a one-vs-rest (OvR) decision function of shape `(n_samples, n_classes)` as all other classifiers, or the original one-vs-one (OvO) decision function of shape `(n_samples, n_classes * (n_classes - 1) / 2)`.
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.

    Attributes:
        models_: Individually trained binary SVCs using one-vs-one (OvO) strategy. List of `n_classes * (n_classes - 1) / 2` length.
        kernel_: Effective kernel function.
        dual_coef_: Dual coefficients of the support vector in the decision function, multiplied by their targets. List of `n_classes * (n_classes - 1) / 2` length with shape `(n_support_model,)`.
        intercept_: Intercept term. Has shape `(n_classes * (n_classes - 1) / 2,)`.
        support_: Indices of support vectors. List of `n_classes * (n_classes - 1) / 2` length with shape `(n_support_model,)`.
        support_vectors_: Support vectors. List of `n_classes * (n_classes - 1) / 2` length with shape `(n_support_model, n_features)`.
        class_weight_: Multipliers of parameter `C` for each class. Computed based on the `class_weight` parameter. Has shape `(n_classes,)`.
    """

    _parameter_constraints: ClassVar[dict] = {
        **_SVCBinary._parameter_constraints,
        "class_weight": (dict[int, float], "balanced", None),
    }

    models_: list[_SVCBinary]
    kernel_: Callable[[Float2D, Float2D], Float2D]
    dual_coef_: list[Float1D]
    intercept_: Float1D
    support_: list[Int1D]
    support_vectors_: list[Float2D]
    class_weight_: Float1D

    def __init__(
        self,
        kernel: Literal["linear", "rbf", "poly", "sigmoid"]
        | Callable[[Float2D, Float2D], Float2D] = "linear",
        C: float = 1.0,
        max_iter: int = 1000,
        tol: float = 1e-3,
        degree: int = 3,
        coef0: float = 0.0,
        gamma: Literal["scale", "auto"] | float = "scale",
        class_weight: dict[int, float] | Literal["balanced"] | None = None,
        decision_function_shape: Literal["ovo", "ovr"] = "ovr",
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        super().__init__(random_state=random_state, verbose=verbose)

        self.kernel = kernel
        self.C = C
        self.max_iter = max_iter
        self.tol = tol
        self.degree = degree
        self.coef0 = coef0
        self.gamma = gamma
        self.class_weight = class_weight
        self.decision_function_shape = decision_function_shape
        self.random_state = random_state
        self.verbose = verbose

    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None:
        n_models = int(self.n_classes_ * (self.n_classes_ - 1.0) / 2.0)

        self.models_ = []
        self.class_pairs_ = []

        self.intercept_ = np.empty(n_models, dtype=np.float64)
        self.dual_coef_ = []
        self.support_ = []
        self.support_vectors_ = []

        self.class_weight_ = compute_class_weight(
            class_weight_meta=self.class_weight,
            y=y,
            classes=self.classes_,
            return_sample_weight=True,
        )
        sample_weight *= self.class_weight_

        pairs_gen = self._get_ovo_pairs(x, y)

        pbar = tqdm(
            desc="Training binary SVCs...",
            total=n_models,
            mininterval=0.5,
            disable=self.verbose == VerboseLevel.SILENT,
        )

        for i, ((c1, c2), (x_c, y_c)) in enumerate(pairs_gen):
            model = _SVCBinary(
                kernel=self.kernel,
                C=self.C,
                max_iter=self.max_iter,
                tol=self.tol,
                degree=self.degree,
                coef0=self.coef0,
                gamma=self.gamma,
                random_state=self._rng,
                verbose=VerboseLevel.SILENT,
            )

            pair_mask = (y == c1) | (y == c2)
            weights = sample_weight[pair_mask]

            model.fit(x_c, y_c, weights)

            self.models_.append(model)
            self.class_pairs_.append((c1, c2))

            self.dual_coef_.append(model.dual_coef_)
            self.intercept_[i] = model.intercept_
            self.support_.append(model.support_)
            self.support_vectors_.append(model.support_vectors_)

            pbar.update(1)

        pbar.close()

    def _get_ovo_pairs(
        self, x: Float2D, y: Int1D
    ) -> Generator[tuple[tuple[int, int], tuple[Float2D, Int1D]]]:
        """Generate class and data pairs for One-vs-One (OvO)."""
        class_indices = {c: np.where(y == c)[0] for c in self.classes_}

        for i in range(self.n_classes_):
            c1 = self.classes_[i]
            c1_idx = class_indices[c1]

            for j in range(i + 1, self.n_classes_):
                c2 = self.classes_[j]
                c2_idx = class_indices[c2]

                combined_idx = np.concatenate([c1_idx, c2_idx])
                # shuffle for more stability in SMO
                self._rng.shuffle(combined_idx)

                x_pair = x[combined_idx]
                y_pair = np.where(y[combined_idx] == c1, 0, 1)

                yield (c1, c2), (x_pair, y_pair)

    def _decision_function(self, x: Float2D) -> Float2D:
        if self.decision_function_shape == "ovo":
            return self._decision_function_ovo(x)
        else:
            return self._decision_function_ovr(x)

    def _decision_function_ovo(self, x: Float2D) -> Float2D:
        n_samples, n_models = x.shape[0], len(self.models_)
        scores = np.zeros((n_samples, n_models), dtype=np.float64)

        for i, model in enumerate(self.models_):
            scores[:, i] = model._decision_function(x)

        return scores

    def _decision_function_ovr(self, x: Float2D) -> Float2D:
        scores = self._decision_function_ovo(x)
        score_votes = np.zeros((x.shape[0], self.n_classes_), dtype=np.float64)

        idx = 0
        for i in range(self.n_classes_):
            for j in range(i + 1, self.n_classes_):
                score_votes[:, i] += scores[:, idx]
                score_votes[:, j] -= scores[:, idx]
                idx += 1

        return score_votes

    def _predict(self, x: Float2D) -> Int1D:
        n_samples = x.shape[0]
        votes = np.zeros((n_samples, self.n_classes_), dtype=np.int64)

        for model, (c1, c2) in zip(self.models_, self.class_pairs_):
            preds = model._predict(x)
            preds_mapped = np.where(preds == 0, c1, c2)
            votes[preds_mapped] += 1

        class_idx = votes.argmax(axis=1)
        return self.classes_[class_idx]
