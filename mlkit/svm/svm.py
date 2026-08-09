import copy
from collections.abc import Callable
from typing import Literal, Self

import numpy as np
from tqdm.auto import tqdm

from mlkit.base import BaseClassifier, BaseRegressor
from mlkit.calibration import CalibratedClassifier
from mlkit.metrics import pairwise_distances
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._typing import (
    Features,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    Probs2D,
    Samples1D,
    Samples2D,
    TargetLabels,
    TargetValues,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval, _validate_params


class SVR(BaseRegressor):
    """
    SVR (solving QP using SMO) generalized from Platt's classification to regression
    implementation according to Flake's and Lawrence's paper
    https://link.springer.com/content/pdf/10.1023/A:1012474916001.pdf

    Args:
        kernel: kernel type
        C: regularization term (iversely proportional)
        max_iter: SMO maximum iterations
        tol: KKT tolerance
        epsilon: specifies epsilon-tube
        degree: 'poly' kernel parameter
        coef0: 'poly', 'sigmoid' kernels parameter
        gamma: 'poly', 'rbf', 'sigmoid' kernels parameter
        verbose: verbosity level
    """

    _parameter_constraints = {
        "kernel": ["linear", "rbf", "poly", "sigmoid", Callable],
        "C": [Interval(float, 0.0, None, "neither")],
        "max_iter": [Interval(int, 1, None, "left")],
        "tol": [Interval(float, 0.0, None, "neither")],
        "epsilon": [Interval(float, 0.0, None, "left")],
        "degree": [Interval(int, 0, None, "left")],
        "coef0": [float],
        "gamma": ["scale", "auto", Interval(float, 0.0, None, "left")],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        kernel: Literal["linear", "rbf", "poly", "sigmoid"] | Callable = "linear",
        C: PositiveFloat = 1.0,
        max_iter: PositiveInt = 1000,
        tol: PositiveFloat = 1e-3,
        epsilon: NonNegativeFloat = 0.1,
        degree: NonNegativeInt = 3,
        coef0: float = 0.0,
        gamma: Literal["scale", "auto"] | NonNegativeFloat = "scale",
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose)
        self.max_iter = max_iter
        self.dual_coef_ = None  # dual coefficients (non-zero Lagrange)
        self.intercept_ = None
        self.support_ = None  # indices of support vectors
        self.support_vectors_ = None
        self.C = C
        self.tol = tol
        self.epsilon = epsilon
        self.eps = 1e-5  # Lagrange improvement tolerance
        self.verbose = verbose
        # Kernel
        self.kernel = kernel
        self._kernel_fn = None
        self.degree = degree
        self.coef0 = coef0
        self.gamma = gamma

    def _predict(self, x: Features) -> TargetValues:
        preds = (
            self.dual_coef_ @ self._kernel_fn(self.support_vectors_, x)
            + self.intercept_
        )
        return preds

    @_validate_params
    def fit(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Setting prior statistics...")
            if callable(self.kernel):
                self._kernel_fn = self.kernel
            else:
                self._kernel_fn = self._get_kernel_fn(self.kernel)

            if self.gamma == "scale":
                self._gamma = 1 / (x.shape[1] * x.var())
            elif self.gamma == "auto":
                self._gamma = 1 / x.shape[1]
            elif isinstance(self.gamma, (int, float)):
                self._gamma = float(self.gamma)

            try:
                alphas, intercept = self._fit_smo(x, y, sample_weight)
            except Exception as e:
                msg = "SMO fitting has not finished successfully."
                scope_logger.critical(msg)
                raise RuntimeError(msg) from e

            self.support_ = np.arange(x.shape[0])[alphas != 0]
            self.support_vectors_ = x[self.support_]
            self.dual_coef_ = alphas[self.support_]
            self.intercept_ = intercept

            self.is_fitted_ = True

            return self

    def _fit_smo(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None
    ) -> tuple[Samples1D, float]:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            # init params
            n_samples = x.shape[0]
            alphas = np.zeros(n_samples)
            intercept = 0.0
            if sample_weight is not None:
                weights = sample_weight / sample_weight.mean()
                C = weights * self.C
            else:
                C = np.full((n_samples), self.C)

            cached_kernel = self._kernel_fn(x, x)
            E = self._get_error(cached_kernel, y, alphas, intercept)

            pbar = tqdm(
                desc="Running SMO..",
                total=self.max_iter,
                mininterval=0.5,
                disable=self.verbose == VerboseLevel.SILENT,
            )
            iter = 0
            iter_steps = np.inf  # optimization steps performed at iteration
            while iter < self.max_iter and iter_steps > 0:
                iter_steps = 0
                for i in range(n_samples):
                    status, [j, [alpha_i, alpha_j], intercept_] = self._optimize_loop(
                        i, cached_kernel, alphas, intercept, C, E
                    )
                    if status:
                        E += (
                            (alpha_i - alphas[i]) * cached_kernel[:, i]
                            + (alpha_j - alphas[j]) * cached_kernel[:, j]
                            + (intercept_ - intercept)
                        )
                        alphas[i], alphas[j] = alpha_i, alpha_j
                        intercept = intercept_
                        iter_steps += 1

                # iterate over non-bound one time (avoiding endless loop)
                non_bound_steps = 0
                mask_non_bound = (alphas != 0) & (alphas < C) & (alphas > -C)
                non_bound_indices = np.arange(n_samples)[mask_non_bound]
                for i in non_bound_indices:
                    status, [j, [alpha_i, alpha_j], intercept_] = self._optimize_loop(
                        i, cached_kernel, alphas, intercept, C, E
                    )
                    if status:
                        E += (
                            (alpha_i - alphas[i]) * cached_kernel[:, i]
                            + (alpha_j - alphas[j]) * cached_kernel[:, j]
                            + (intercept_ - intercept)
                        )
                        alphas[i], alphas[j] = alpha_i, alpha_j
                        intercept = intercept_
                        non_bound_steps += 1
                iter_steps += non_bound_steps
                iter += 1
                pbar.update(1)

            pbar.close()

            if iter_steps != 0:
                scope_logger.warning(
                    "SMO failed to converge within the iteration limit."
                )

            return alphas, intercept

    def _get_kernel_fn(
        self, kernel: Literal["linear", "rbf", "poly", "sigmoid"] | Callable
    ) -> Callable:
        """
        Computes similarity scores of shape (x1_samples, x2_samples).
        """
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            match kernel:
                case "linear":
                    return self._kernel_linear
                case "rbf":
                    return self._kernel_rbf
                case "poly":
                    return self._kernel_poly
                case "sigmoid":
                    return self._kernel_sigmoid
                case _:
                    msg = f"Unsupported kernel: {kernel}"
                    scope_logger.error(msg)
                    raise ValueError(msg)

    def _kernel_linear(self, x1: Features, x2: Features) -> Samples2D:
        return x1 @ x2.T

    def _kernel_poly(self, x1: Features, x2: Features) -> Samples2D:
        return (self._gamma * x1 @ x2.T + self.coef0) ** self.degree

    def _kernel_rbf(self, x1: Features, x2: Features) -> Samples2D:
        rbf = np.exp(
            -self._gamma
            * np.linalg.norm(x1[:, np.newaxis, :] - x2[np.newaxis, :, :], axis=2) ** 2
        )
        return rbf

    def _kernel_sigmoid(self, x1: Features, x2: Features) -> Samples2D:
        return np.tanh(self._gamma * x1 @ x2.T + self.coef0)

    def _get_error(
        self,
        cached_kernel: Samples2D,
        y: TargetLabels,
        alphas: Samples1D,
        intercept: float,
    ) -> Samples1D:
        scores = alphas @ cached_kernel + intercept
        return scores - y

    def _check_kkt(self, alpha: float, error: float, C_i: float) -> bool:
        """
        Checks whether a Lagrange multiplier satisfies KKT conditions.
        When KKT are satisfied returns True.
        When KKT are violated returns False.
        """
        # error = logits[i] - y[i]
        cond1 = alpha == 0 and abs(error) < self.epsilon + self.tol
        cond2 = (
            -C_i < alpha < C_i
            and self.epsilon - self.tol <= abs(error) <= self.epsilon + self.tol
        )
        cond3 = abs(alpha) == C_i and abs(error) > self.epsilon - self.tol

        return cond1 or cond2 or cond3

    def _select_indices_j(
        self,
        i: NonNegativeInt,
        alphas: Samples1D,
        E: Samples1D,
        C: Samples1D,
        method: Literal["random", "hierarchy"] = "hierarchy",
    ) -> list[NonNegativeInt]:
        n_samples = alphas.shape[0]
        all_indices = np.arange(n_samples)
        indices_j = []

        if method == "random":
            choices = np.delete(all_indices, i)
            indices_j = [np.random.choice(choices)]
        elif method == "hierarchy":
            E_i = E[i]
            E_delta = np.abs(E_i - E)
            # avoid choosing j == i
            E_delta[i] = -np.inf
            # get non-bound indices
            mask_non_bound = (alphas != 0) & (alphas != C) & (alphas != -C)
            if mask_non_bound.any():
                candidates = all_indices[mask_non_bound]
                # append non-bound index with max error difference
                max_delta_index = candidates[np.argmax(E_delta[mask_non_bound])]
                indices_j.append(max_delta_index)
                # remove max_delta_index
                candidates = candidates[candidates != max_delta_index]
                if candidates.size > 0:
                    # append non-bound indices in random order
                    candidates = np.random.permutation(candidates)
                    indices_j.extend(candidates.tolist())

            # append all other indices as a fallback
            mask_used = np.zeros(n_samples, dtype=bool)
            mask_used[indices_j] = True
            candidates = all_indices[~mask_used]
            if candidates.size > 0:
                candidates = np.random.permutation(candidates)
                indices_j.extend(candidates.tolist())

        return indices_j

    def _optimize_step(
        self,
        cached_kernel: Samples2D,
        alphas: tuple[float, float],
        intercept: float,
        E: tuple[float, float],
        C: tuple[float, float],
        indices: tuple[NonNegativeInt, NonNegativeInt],
    ) -> list:
        status = False
        # no progress return
        bad_condition = [status, [None, None, None]]
        i, j = indices
        if i == j:
            return bad_condition

        alpha_i_new, alpha_j_new = None, None
        alpha_i, alpha_j = alphas
        E_i, E_j = E
        C_i, C_j = C
        s = alpha_i + alpha_j
        L = max(s - C_j, -C_i)
        H = min(C_i, s + C_j)
        if L == H:
            return bad_condition

        K_ii = cached_kernel[i][i]
        K_ij = cached_kernel[i][j]
        K_jj = cached_kernel[j][j]
        eta = K_ii + K_jj - 2 * K_ij
        eta = eta.item()
        if eta <= 0:
            # same input x or kernel does not obey Mercer's condition
            # can't make progress
            return bad_condition

        delta = 2 * self.epsilon / eta
        alpha_j_new = alpha_j + (E_i - E_j) / eta
        alpha_i_new = s - alpha_j_new
        if alpha_i_new * alpha_j_new < 0:
            if abs(alpha_i_new) >= delta and abs(alpha_j_new) >= delta:
                alpha_j_new = alpha_j_new - np.sign(alpha_j_new) * delta
            else:
                alpha_j_new = np.heaviside(abs(alpha_j_new) - abs(alpha_i_new), 1) * s

        alpha_j_new = np.clip(alpha_j_new, L, H)
        # if abs(alpha_j_new - alpha_j) < self.eps:
        if abs(alpha_j_new - alpha_j) < self.eps * (alpha_j_new + alpha_j + self.eps):
            # step is too small
            return bad_condition

        alpha_i_new = alpha_i + alpha_j - alpha_j_new
        b_1 = (
            intercept
            - E_i
            - (alpha_i_new - alpha_i) * K_ii
            - (alpha_j_new - alpha_j) * K_ij
        )
        # shift by epsilon depending on which bound alpha sits on
        b_1 -= np.sign(alpha_i_new) * self.epsilon
        b_1 = b_1.item()
        b_2 = (
            intercept
            - E_j
            - (alpha_i_new - alpha_i) * K_ij
            - (alpha_j_new - alpha_j) * K_jj
        )
        b_2 -= np.sign(alpha_j_new) * self.epsilon
        b_2 = b_2.item()

        if -C_i < alpha_i_new < C_i and alpha_i_new != 0:
            intercept = b_1
        elif -C_j < alpha_j_new < C_j and alpha_j_new != 0:
            intercept = b_2
        else:
            intercept = (b_1 + b_2) / 2
        status = True

        return [status, [alpha_i_new, alpha_j_new, intercept]]

    def _optimize_loop(
        self,
        i: NonNegativeInt,
        cached_kernel: Samples2D,
        alphas: Samples1D,
        intercept: float,
        C: Samples1D,
        E: Samples1D,
    ) -> list:
        status = False
        alpha_i, alpha_j, intercept_ = None, None, None
        bad_condition = [status, [None, [None, None], None]]
        # i needs to violate KKT to be eligible for optimization
        if self._check_kkt(alphas[i], E[i], C[i]):
            return bad_condition

        indices_j = self._select_indices_j(i, alphas, E, C, method="hierarchy")
        if len(indices_j) == 0:
            return bad_condition

        for j in indices_j:
            step_status, [alpha_i, alpha_j, intercept_] = self._optimize_step(
                cached_kernel,
                (alphas[i], alphas[j]),
                intercept,
                (E[i], E[j]),
                (C[i], C[j]),
                (i, j),
            )
            if step_status:
                status = True
                return [status, [j, [alpha_i, alpha_j], intercept_]]

        return bad_condition


class SVCBinary(BaseClassifier):
    """
    SVC (solving QP using SMO) implementation according to Platt's paper
    https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr-98-14.pdf

    Args:
        kernel: kernel type
        C: regularization term (iversely proportional)
        max_iter: SMO maximum iterations
        tol: KKT tolerance
        degree: 'poly' kernel parameter
        coef0: 'poly', 'sigmoid' kernels parameter
        gamma: 'poly', 'rbf', 'sigmoid' kernels parameter
        probability: whether to estimate probability (via calibration) or not
        verbose: verbosity level
    """

    _parameter_constraints = {
        "kernel": ["linear", "rbf", "poly", "sigmoid", Callable],
        "C": [Interval(float, 0.0, None, "neither")],
        "max_iter": [Interval(int, 1, None, "left")],
        "tol": [Interval(float, 0.0, None, "neither")],
        "degree": [Interval(int, 0, None, "left")],
        "coef0": [float],
        "gamma": ["scale", "auto", Interval(float, 0.0, None, "left")],
        "probability": [bool],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        kernel: Literal["linear", "rbf", "poly", "sigmoid"] | Callable = "linear",
        C: PositiveFloat = 1.0,
        max_iter: PositiveInt = 1000,
        tol: PositiveFloat = 1e-3,
        degree: NonNegativeInt = 3,
        coef0: float = 0.0,
        gamma: Literal["scale", "auto"] | float = "scale",
        probability: bool = False,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose)
        # internally created
        self.model_ = None  # use model or Calibrated class
        # ui
        self.max_iter = max_iter
        self.dual_coef_ = None  # dual coefficients (positive Lagrange * y)
        self.intercept_ = None
        self.support_ = None  # indices of support vectors
        self.support_vectors_ = None
        self.C = C
        self.tol = tol
        self.eps = 1e-5  # Lagrange improvement tolerance
        self.probability = probability
        self.verbose = verbose
        # kernel-related
        self.kernel = kernel
        self._kernel_fn = None
        self.degree = degree
        self.coef0 = coef0
        self.gamma = gamma

    def decision_function(self, x: Features) -> Samples1D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self.model_._decision_function(x)

    def _decision_function(self, x: Features) -> Samples1D:
        return (
            self.dual_coef_ @ self._kernel_fn(self.support_vectors_, x)
            + self.intercept_
        )

    def predict(self, x: Features) -> TargetLabels:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self.model_.predict(x)

    def _predict(self, x: Features) -> TargetLabels:
        """
        Returns predicted target {0, 1} with 1d shape
        """
        logits = self._decision_function(x)
        labels = np.sign(logits)
        labels = self._convert_target(labels, reverse=True)
        return labels

    def predict_proba(self, x: Features) -> Probs2D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self.model_._predict_proba(x)

    def _predict_proba(self, x: Features) -> Probs2D:
        raise NotImplementedError()

    def predict_log_proba(self, x: Features) -> Probs2D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self.model_._predict_log_proba(x)

    def _predict_log_proba(self, x: Features) -> Probs2D:
        raise NotImplementedError()

    @_validate_params
    def fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            if self.probability:
                model = copy.deepcopy(self)
                model.probability = False
                self.model_ = CalibratedClassifier(model, "sigmoid")
                self.model_.fit(x, y, sample_weight)

                # aggregate statistics
                cv_models = self.model_.models_
                all_support = []
                all_sv = []
                for model in cv_models:
                    all_support.append(model.support_)
                    all_sv.append(model.support_vectors_)

                self.support_vectors_ = np.unique(np.vstack(all_sv), axis=0)
                self.support_ = all_support
                self.intercept_ = np.mean([model.intercept_ for model in cv_models])
                self.dual_coef_ = [model.dual_coef_ for model in cv_models]
            else:
                scope_logger.info("Configuring parameters...")
                self.model_ = self
                y = self._convert_target(y)
                if callable(self.kernel):
                    self._kernel_fn = self.kernel
                else:
                    self._kernel_fn = self._get_kernel_fn(self.kernel)

                if self.gamma == "scale":
                    self._gamma = 1 / (x.shape[1] * x.var())
                elif self.gamma == "auto":
                    self._gamma = 1 / x.shape[1]
                elif isinstance(self.gamma, (int, float)):
                    self._gamma = float(self.gamma)

                try:
                    alphas, intercept = self._fit_smo(x, y, sample_weight)
                except Exception as e:
                    msg = "SMO fitting has not finished successfully."
                    scope_logger.critical(msg)
                    raise RuntimeError(msg) from e

                self.support_ = np.arange(x.shape[0])[alphas > 0]
                self.support_vectors_ = x[self.support_]
                self.dual_coef_ = alphas[self.support_] * y[self.support_]
                self.intercept_ = intercept
                scope_logger.info("Model training completed successfully.")

            self.is_fitted_ = True
            return self

    def _fit_smo(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None
    ) -> tuple[Samples1D, float]:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            # init params
            n_samples = x.shape[0]
            alphas = np.zeros(n_samples)
            intercept = 0.0
            if sample_weight is not None:
                weights = sample_weight / sample_weight.mean()
                C = weights * self.C
            else:
                C = np.full((n_samples), self.C)

            cached_kernel = self._kernel_fn(x, x)
            E = self._get_error(cached_kernel, y, alphas, intercept)
            E_y = E * y
            pbar = tqdm(
                desc="Running SMO...",
                total=self.max_iter,
                disable=self.verbose == VerboseLevel.SILENT,
            )
            iter = 0
            iter_steps = np.inf  # optimization steps performed at iteration
            while iter < self.max_iter and iter_steps > 0:
                iter_steps = 0
                for i in range(n_samples):
                    status, [j, [alpha_i, alpha_j], intercept_] = self._optimize_loop(
                        i, cached_kernel, y, alphas, intercept, C, E, E_y
                    )
                    if status:
                        delta = (
                            (alpha_i - alphas[i]) * y[i] * cached_kernel[:, i]
                            + (alpha_j - alphas[j]) * y[j] * cached_kernel[:, j]
                            + (intercept_ - intercept)
                        )
                        E += delta
                        E_y += delta * y
                        alphas[i], alphas[j] = alpha_i, alpha_j
                        intercept = intercept_
                        iter_steps += 1
                # iterate over non-bound one time (avoiding endless loop)
                non_bound_steps = 0
                mask_non_bound = (alphas > 0) & (alphas < C)
                non_bound_indices = np.arange(n_samples)[mask_non_bound]
                for i in non_bound_indices:
                    status, [j, [alpha_i, alpha_j], intercept_] = self._optimize_loop(
                        i, cached_kernel, y, alphas, intercept, C, E, E_y
                    )
                    if status:
                        delta = (
                            (alpha_i - alphas[i]) * y[i] * cached_kernel[:, i]
                            + (alpha_j - alphas[j]) * y[j] * cached_kernel[:, j]
                            + (intercept_ - intercept)
                        )
                        E += delta
                        E_y += delta * y
                        alphas[i], alphas[j] = alpha_i, alpha_j
                        intercept = intercept_
                        non_bound_steps += 1
                iter_steps += non_bound_steps
                iter += 1
                pbar.update(1)
            pbar.close()

            if iter_steps != 0:
                scope_logger.warning(
                    "SMO failed to converge within the iteration limit."
                )

            return alphas, intercept

    def _get_kernel_fn(
        self, kernel: Literal["linear", "rbf", "poly", "sigmoid"] | Callable
    ) -> Callable:
        """
        Computes similarity scores of shape (x1_samples, x2_samples).
        """
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            match kernel:
                case "linear":
                    return self._kernel_linear
                case "rbf":
                    return self._kernel_rbf
                case "poly":
                    return self._kernel_poly
                case "sigmoid":
                    return self._kernel_sigmoid
                case _:
                    msg = f"Unsupported kernel: {kernel}"
                    scope_logger.error(msg)
                    raise ValueError(msg)

    def _kernel_linear(self, x1: Features, x2: Features) -> Samples2D:
        return x1 @ x2.T

    def _kernel_poly(self, x1: Features, x2: Features) -> Samples2D:
        return (self._gamma * x1 @ x2.T + self.coef0) ** self.degree

    def _kernel_rbf(self, x1: Features, x2: Features) -> Samples2D:
        dists = pairwise_distances(x1, x2, metric="euclidean")
        rbf = np.exp(-self._gamma * dists**2)
        return rbf

    def _kernel_sigmoid(self, x1: Features, x2: Features) -> Samples2D:
        return np.tanh(self._gamma * x1 @ x2.T + self.coef0)

    def _get_error(
        self,
        cached_kernel: Samples2D,
        y: TargetLabels,
        alphas: Samples1D,
        intercept: float,
    ) -> Samples1D:
        scores = (alphas * y) @ cached_kernel + intercept
        return scores - y

    def _check_kkt(self, alpha: float, error_y: float, C_i: float) -> bool:
        """
        Checks whether a Lagrange multiplier satisfies KKT conditions.
        When KKT are satisfied returns True.
        When KKT are violated returns False.
        """
        # tol or eps? (in Platt paper it's eps, but in code it's tol). Would go with tol.
        # error_y = (logits[i] - y[i]) * y[i] = logits[i] * y[i] - 1
        if (error_y < -self.tol and alpha < C_i) or (error_y > self.tol and alpha > 0):
            return False
        return True

    def _select_indices_j(
        self,
        i: NonNegativeInt,
        alphas: Samples1D,
        E: Samples1D,
        C: Samples1D,
        method: Literal["random", "hierarchy"] = "hierarchy",
    ) -> list[NonNegativeInt]:
        n_samples = alphas.shape[0]
        all_indices = np.arange(n_samples)
        indices_j = []
        if method == "random":
            choices = np.delete(all_indices, i)
            indices_j = [self._rng.choice(choices)]
        elif method == "hierarchy":
            E_i = E[i]
            E_delta = np.abs(E_i - E)
            # avoid choosing j == i
            E_delta[i] = -np.inf
            # get non-bound indices
            mask_non_bound = (alphas > 0) & (alphas < C)
            if mask_non_bound.any():
                candidates = all_indices[mask_non_bound]
                # append non-bound index with max error difference
                max_delta_index = candidates[np.argmax(E_delta[mask_non_bound])]
                indices_j.append(max_delta_index)
                # remove max_delta_index
                candidates = candidates[candidates != max_delta_index]
                if candidates.size > 0:
                    # append non-bound indices in random order
                    candidates = self._rng.permutation(candidates)
                    indices_j.extend(candidates.tolist())
            # append all other indices as a fallback
            mask_used = np.zeros(n_samples, dtype=bool)
            mask_used[indices_j] = True
            candidates = all_indices[~mask_used]
            if candidates.size > 0:
                candidates = self._rng.permutation(candidates)
                indices_j.extend(candidates.tolist())
        return indices_j

    def _optimize_step(
        self,
        cached_kernel: Samples2D,
        y: tuple[int, int],
        alphas: tuple[float, float],
        intercept: float,
        E: tuple[float, float],
        C: tuple[float, float],
        indices: tuple[NonNegativeInt, NonNegativeInt],
    ) -> list:
        status = False
        # no progress return
        bad_condition = [status, [None, None, None]]
        i, j = indices
        if i == j:
            return bad_condition
        alpha_i_new, alpha_j_new = None, None
        alpha_i, alpha_j = alphas
        y_i, y_j = y
        E_i, E_j = E
        C_i, C_j = C
        if y_i != y_j:
            L = max(0, alpha_j - alpha_i)
            H = min(C_j, C_i + alpha_j - alpha_i)
        else:
            L = max(0, alpha_i + alpha_j - C_i)
            H = min(C_j, alpha_i + alpha_j)
        if L == H:
            return bad_condition
        K_ii = cached_kernel[i][i]
        K_ij = cached_kernel[i][j]
        K_jj = cached_kernel[j][j]
        eta = K_ii + K_jj - 2 * K_ij
        eta = eta.item()
        if eta <= 0:
            # same input x or kernel does not obey Mercer's condition
            f_1 = y_i * (E_i + intercept) - alpha_i * K_ii - y_i * y_j * alpha_j * K_ij
            f_2 = y_j * (E_j + intercept) - y_i * y_j * alpha_i * K_ij - alpha_j * K_jj
            L_1 = alpha_i + y_i * y_j * (alpha_j - L)
            H_1 = alpha_i + y_i * y_j * (alpha_j - H)
            Psi_L = (
                L_1 * f_1
                + L * f_2
                + 0.5 * L_1**2 * K_ii
                + 0.5 * L**2 * K_jj
                + y_i * y_j * L * L_1 * K_ij
            ).item()
            Psi_H = (
                H_1 * f_1
                + H * f_2
                + 0.5 * H_1**2 * K_ii
                + 0.5 * H**2 * K_jj
                + y_i * y_j * H * H_1 * K_ij
            ).item()
            if abs(Psi_L - Psi_H) < 1e-8:
                # can't make progress
                return bad_condition
            if Psi_L < Psi_H:
                alpha_j_new = L
            else:
                alpha_j_new = H
        else:
            alpha_j_new = alpha_j + (y_j * (E_i - E_j)) / eta
            alpha_j_new = np.clip(alpha_j_new, L, H)
        # if abs(alpha_j_new - alpha_j) < self.eps:
        if abs(alpha_j_new - alpha_j) < self.eps * (alpha_j_new + alpha_j + self.eps):
            # step is too small
            return bad_condition
        alpha_i_new = alpha_i + y_i * y_j * (alpha_j - alpha_j_new)
        b_1, b_2 = None, None
        if 0 < alpha_i_new < C_i:
            b_1 = (
                intercept
                - E_i
                - y_i * (alpha_i_new - alpha_i) * K_ii
                - y_j * (alpha_j_new - alpha_j) * K_ij
            )
            b_1 = b_1.item()
        if 0 < alpha_j_new < C_j:
            b_2 = (
                intercept
                - E_j
                - y_i * (alpha_i_new - alpha_i) * K_ij
                - y_j * (alpha_j_new - alpha_j) * K_jj
            )
            b_2 = b_2.item()
        if b_1 is not None and b_2 is not None:
            intercept = (b_1 + b_2) / 2
        elif b_1 is not None:
            intercept = b_1
        elif b_2 is not None:
            intercept = b_2
        status = True
        return [status, [alpha_i_new, alpha_j_new, intercept]]

    def _optimize_loop(
        self,
        i: NonNegativeInt,
        cached_kernel: Samples2D,
        y: TargetLabels,
        alphas: Samples1D,
        intercept: float,
        C: Samples1D,
        E: Samples1D,
        E_y: Samples1D,
    ) -> list:
        status = False
        alpha_i, alpha_j, intercept_ = None, None, None
        bad_condition = [status, [None, [None, None], None]]
        # i needs to violate KKT to be eligible for optimization
        if self._check_kkt(alphas[i], E_y[i], C[i]):
            return bad_condition
        indices_j = self._select_indices_j(i, alphas, E, C, method="hierarchy")
        if len(indices_j) == 0:
            return bad_condition
        for j in indices_j:
            step_status, [alpha_i, alpha_j, intercept_] = self._optimize_step(
                cached_kernel,
                (y[i], y[j]),
                (alphas[i], alphas[j]),
                intercept,
                (E[i], E[j]),
                (C[i], C[j]),
                (i, j),
            )
            if step_status:
                status = True
                return [status, [j, [alpha_i, alpha_j], intercept_]]
        return bad_condition

    def _convert_target(self, y: TargetLabels, reverse: bool = False) -> TargetLabels:
        if reverse:
            return np.where(y == -1, 0, 1)
        return np.where(y == 0, -1, 1)


class SVC(BaseClassifier):
    """
    SVC multiclass (OvO) implementation.
    Behaves like hard margin when C=np.inf.

    Args:
        kernel: kernel type
        C: regularization term (iversely proportional)
        max_iter: SMO maximum iterations
        tol: KKT tolerance
        degree: 'poly' kernel parameter
        coef0: 'poly', 'sigmoid' kernels parameter
        gamma: 'poly', 'rbf', 'sigmoid' kernels parameter
        probability: whether to estimate probability (via calibration) or not
        verbose: verbosity level
    """

    _parameter_constraints = {
        "kernel": ["linear", "rbf", "poly", "sigmoid", Callable],
        "C": [Interval(float, 0.0, None, "neither")],
        "max_iter": [Interval(int, 1, None, "left")],
        "tol": [Interval(float, 0.0, None, "neither")],
        "degree": [Interval(int, 0, None, "left")],
        "coef0": [float],
        "gamma": ["scale", "auto", Interval(float, 0.0, None, "left")],
        "probability": [bool],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        kernel: Literal["linear", "rbf", "poly", "sigmoid"] | Callable = "linear",
        C: PositiveFloat = 1.0,
        max_iter: PositiveInt = 1000,
        tol: PositiveFloat = 1e-3,
        degree: NonNegativeInt = 3,
        coef0: float = 0.0,
        gamma: Literal["scale", "auto"] | float = "scale",
        probability: bool = False,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose)
        # internally created
        self.model_ = None  # use model or Calibrated class
        self.classes_ = None
        self.models_ = None
        # ui
        self.max_iter = max_iter
        self.dual_coef_ = None  # dual coefficients (positive Lagrange * y)
        self.intercept_ = None
        self.support_ = None  # indices of support vectors
        self.support_vectors_ = None
        self.C = C
        self.tol = tol
        self.eps = 1e-5  # Lagrange improvement tolerance
        self.probability = probability
        self.verbose = verbose
        # kernel-related
        self.kernel = kernel
        self._kernel_fn = None
        self.degree = degree
        self.coef0 = coef0
        self.gamma = gamma

    def decision_function(self, x: Features) -> Samples1D | Samples2D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        if self.probability:
            return self.model_.decision_function(x)

        return self._decision_function(x)

    def _decision_function(self, x: Features) -> Samples1D | Samples2D:
        """
        Returns scores of each model
            the resulting shape is (n_samples, n_models)
            in binary case (1 model) the shape is (n_samples)
        """
        scores = np.zeros((x.shape[0], len(self.models_)))
        for i, model in enumerate(self.models_):
            scores[:, i] = model._decision_function(x)
        # if binary
        if scores.shape[1] == 1:
            scores = scores.flatten()
        return scores

    def predict(self, x: Features) -> TargetLabels:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        if self.probability:
            return self.model_.predict(x)

        return self._predict(x)

    def _predict(self, x: Features) -> TargetLabels:
        n_samples, n_classes = x.shape[0], self.classes_.shape[0]
        pos_labels = np.zeros((n_samples, n_classes), dtype=np.int64)
        for model, [c1, c2] in zip(self.models_, self.class_pairs_):
            preds = model.predict(x)
            map_preds = np.where(preds == 0, c1, c2)
            pos_labels += (map_preds[:, np.newaxis] == self.classes_).astype(np.int64)

        labels = self.classes_[pos_labels.argmax(axis=1)]
        return labels

    def predict_proba(self, x: Features) -> Probs2D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        if not self.probability:
            raise RuntimeError("probability=True must be set to call predict_proba")
        return self.model_.predict_proba(x)

    def _predict_proba(self, x: Features) -> Probs2D:
        raise NotImplementedError(
            "Base uncalibrated OvO model does not produce native probabilities."
        )

    def predict_log_proba(self, x: Features) -> Probs2D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        if not self.probability:
            raise RuntimeError("probability=True must be set to call predict_log_proba")
        return self.model_.predict_log_proba(x)

    def _predict_log_proba(self, x: Features) -> Probs2D:
        raise NotImplementedError(
            "Base uncalibrated OvO model does not produce native log-probabilities."
        )

    @_validate_params
    def fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)

        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            if self.probability:
                self.classes_ = np.unique(y)
                n_classes = len(self.classes_)
                calibration_method = "temperature" if n_classes > 2 else "sigmoid"

                self.model_ = CalibratedClassifier(
                    self, method=calibration_method, cv=5, ensemble=False
                )
                self.model_.fit(x, y, sample_weight)
                model_fitted = self.model_.models_[0]

                # aggregate statistics
                self.classes_ = model_fitted.classes_
                self.class_pairs_ = model_fitted.class_pairs_
                self.models_ = model_fitted.models_
                self.support_vectors_ = model_fitted.support_vectors_
                self.support_ = model_fitted.support_
                self.intercept_ = model_fitted.intercept_
                self.dual_coef_ = model_fitted.dual_coef_
            else:
                scope_logger.info("Configuring parameters...")
                self.model_ = self
                self.classes_ = np.unique(y)
                n_classes = self.classes_.shape[0]
                self.intercept_ = np.zeros(int(n_classes * (n_classes - 1) / 2))
                self.dual_coef_ = []
                self.support_ = []
                self.support_vectors_ = []

                pairs = self._get_pairs(x, y)
                self.models_, self.class_pairs_ = (
                    np.zeros(len(pairs), dtype=object),
                    np.zeros(len(pairs), dtype=object),
                )
                pbar = tqdm(
                    desc="Training binary SVCs...",
                    total=len(pairs),
                    mininterval=0.5,
                    disable=self.verbose == VerboseLevel.SILENT,
                )
                for i, [[c1, c2], [x_c, y_c]] in enumerate(pairs):
                    model = SVCBinary(
                        kernel=self.kernel,
                        C=self.C,
                        max_iter=self.max_iter,
                        tol=self.tol,
                        degree=self.degree,
                        gamma=self.gamma,
                        probability=False,
                        verbose=VerboseLevel.SILENT,
                    )
                    weights = None
                    if sample_weight is not None:
                        pair_mask = (y == c1) | (y == c2)
                        weights = sample_weight[pair_mask]
                    model.fit(x_c, y_c, weights)
                    self.models_[i] = model
                    self.class_pairs_[i] = (c1, c2)
                    self.dual_coef_.append(model.dual_coef_)
                    self.intercept_[i] = model.intercept_
                    self.support_.append(model.support_)
                    self.support_vectors_.append(model.support_vectors_)
                    pbar.update(1)

                pbar.close()
                self._transform_sklearn()

            self.is_fitted_ = True
            return self

    def _transform_sklearn(self) -> None:
        """
        Transform parameters to the sklearn representation,
        where parameters are merged according to the specific scheme (see sklearn user guide):
          dual_coef_ (n_classes-1, n_sv)
          support_ (n_sv)
          support_vectors_ (n_sv, n_features)
        """
        multi_support = self.support_[0]
        multi_sv = self.support_vectors_[0]
        for support, sv in zip(self.support_[1:], self.support_vectors_[1:]):
            mask = ~np.isin(support, multi_support)
            multi_support = np.append(multi_support, support[mask], axis=0)
            multi_sv = np.append(multi_sv, sv[mask], axis=0)
        n_sv = multi_support.shape[0]
        # dual_coef = np.zeros((n_classes - 1, n_sv))
        self.support_ = multi_support
        self.support_vectors_ = multi_sv
        # self.dual_coef_ = dual_coef

    def _get_pairs(self, x: Features, y: TargetLabels) -> list:
        """
        Construct class and data pairs for OvO.
        """
        pairs = []
        for i, c1 in enumerate(self.classes_):
            for c2 in self.classes_[i + 1 :]:
                mask_c = (y == c1) | (y == c2)
                x_c = x[mask_c]
                y_c = np.where(y[mask_c] == c1, 0, 1)
                pairs.append([(c1, c2), (x_c, y_c)])
        return pairs
