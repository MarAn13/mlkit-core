import logging
from collections.abc import Mapping
from typing import ClassVar, Literal, Self

import numpy as np
from numpy.typing import ArrayLike
from tqdm.auto import tqdm

from mlkit.base import (
    BaseClassifier,
    DecisionFunctionMixin,
    ProbabilityMixin,
    _fit_context,
    _RandomStateMixin,
    _VerboseMixin,
)
from mlkit.utils._logging import log_estimator_scope
from mlkit.utils._loss import BCELoss, CrossEntropyLoss
from mlkit.utils._ops import (
    NumericalConstants,
    compute_class_weight,
    encode_class_labels,
    expit,
    log_expit,
    log_softmax,
    safe_divide,
    softmax,
)
from mlkit.utils._typing import (
    ClassLabel,
    Float1D,
    Float2D,
    Int1D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval

from ._ops import init_batch_size, line_search

logger = logging.getLogger(__name__)


class LogisticRegression(
    BaseClassifier,
    ProbabilityMixin,
    DecisionFunctionMixin,
    _RandomStateMixin,
    _VerboseMixin,
):
    """Logistic regression implementation.

    Args:
        penalty: The regularization used.
            - `"l1"`: The L1 regularization (Lasso regression). Note that `"l1"` is only supported by the `"gradient"` solver (via proximal gradient descent)
            - `"l2"`: The L2 regularization (Ridge regression)
            - `None`: No regularization applied
        solver: The algorithm used to optimize the coefficients.
            - `"auto"`: Automatically selects `"gradient"` when `penalty="l1"` and `"newton"` otherwise (`"l2"` or `None`)
            - `"newton"`: Use the Newton-Raphson method. Recommended as the default option for small-medium datasets for faster convergence
            - `"gradient"`: Use the mini-batch gradient descent. Recommended to use with large datasets
        C: Inverse of regularization strength. Smaller valuers specify stronger regularization. `C=np.inf` results in no regularization. Ignored when `penalty=None`.
        eta: Learning rate.
        tol: Tolerance for stopping criterion.
        batch_size: The batch size to be used with gradient descent (if `solver="gradient"`). If "auto" the batch size is dynamically chosen based on the `n_samples`.
        max_iter: Maximum number of iterations taken for the solvers to converge. Used when `solver="gradient"`.
        fit_intercept: Whether to optimize the intercept or keep it zero.
        class_weight: Weights associated with classes in the form `{class_label: weight}`. If not given, all classes are supposed to have weight one. The `"balanced"` mode uses the values of `y` to automatically adjust weights inversely proportional to class frequencies in the input data as `n_samples / (n_classes * np.bincount(y))`. Note that these weights will be multiplied with `sample_weight` (passed through the `fit` method) if `sample_weight` is specified.
        warm_start: When set to `True`, reuse the solution of the previous call to `fit` as initialization, otherwise, just erase the previous solution.
        random_state: Used to shuffle the data when `solver="gradient"`.
        verbose: Verbosity level.

    Attributes:
        intercept_: The coefficients that control the intercept with the y-axis for each class. Has shape `(n_classes,)` in multiclass and `(1,)` in binary case.
        theta_: The coefficients that control the scaling in each feature dimension for each class. Has shape `(n_classes, n_features)` in multiclass and `(1, n_features)` in binary case.
        batch_size_: The batch size used in the mini-batch gradient descent solver.
        loss_: The loss class used in the gradient descent and the Newton's method solvers. Provides loss, gradient and hessian computations. BCE in binary and CCE in multiclass case.
        n_components_: Dynamic variable to control the number of effective classes. Equal to `n_classes` in multiclass and `1` in binary case.
        eta_: The effective learning rate used in the gradient descent solver. Updated via adaptive learning rate decay.
    """

    _parameter_constraints: ClassVar[dict] = {
        "penalty": ("l1", "l2", None),
        "solver": ("auto", "newton", "gradient"),
        "C": (Interval(float, 0.0, None, "neither"),),
        "eta": (Interval(float, 0.0, None, "neither"),),
        "tol": (Interval(float, 0.0, None, "left"),),
        "batch_size": (Interval(int, 0, None, "neither"), "auto"),
        "max_iter": (Interval(int, 1, None, "left"),),
        "fit_intercept": (bool,),
        "class_weight": (Mapping[ClassLabel, float], "balanced", None),
        "warm_start": (bool,),
        "random_state": (RandomStateType,),
        "verbose": (VerboseType,),
    }

    intercept_: Float1D
    theta_: Float2D
    batch_size_: int
    loss_: BCELoss | CrossEntropyLoss
    n_components_: int
    eta_: float

    def __init__(
        self,
        penalty: Literal["l1", "l2"] | None = None,
        solver: Literal["auto", "newton", "gradient"] = "auto",
        C: float = 100.0,
        eta: float = 0.1,
        tol: float = 1e-6,
        batch_size: int | Literal["auto"] = "auto",
        max_iter: int = 10000,
        fit_intercept: bool = True,
        class_weight: Mapping[ClassLabel, float] | Literal["balanced"] | None = None,
        warm_start: bool = False,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ):
        super().__init__()

        self.penalty = penalty
        self.solver = solver
        self.C = C
        self.eta = eta
        self.tol = tol
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.fit_intercept = fit_intercept
        self.class_weight = class_weight
        self.warm_start = warm_start
        self.random_state = random_state
        self.verbose = verbose

    @_fit_context
    def fit(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        is_warm_start = self._is_fitted and self.warm_start
        if not is_warm_start:
            return super().fit(x, y, sample_weight)

        x_arr, y_arr, sw_arr = self._validate_data(x, y, sample_weight, reset=False)
        warm_classes, warm_n_classes, y_enc = encode_class_labels(y_arr)

        if warm_n_classes != self.n_classes_:
            raise ValueError(
                f"Expected target with the same number of classes ({self.n_classes_}) after warm start run, got {warm_n_classes}"
            )

        if (warm_classes != self.classes_).any():
            raise ValueError(
                f"Expected target with the same classes ({self.classes_!r}) after warm start run, got {warm_classes!r}"
            )

        self._fit(x_arr, y_enc, sw_arr)

        return self

    @log_estimator_scope
    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None:
        if self.solver == "newton" and self.penalty == "l1":
            raise ValueError(
                "Solver 'newton' supports only 'l2' or None penalties, got 'l1'. Use solver='gradient' or solver='auto'"
            )

        n_samples = x.shape[0]
        sample_weight = sample_weight * compute_class_weight(
            class_weight_meta=self.class_weight,
            y=self.classes_[y],
            classes=self.classes_,
        )

        is_warm_start = self._is_fitted and self.warm_start

        if not is_warm_start:
            match self.batch_size:
                case int():
                    self.batch_size_ = self.batch_size
                case "auto":
                    n_samples = x.shape[0]
                    self.batch_size_ = init_batch_size(n_samples)

            if self.n_classes_ > 2:
                self.n_components_ = self.n_classes_
                self.loss_ = CrossEntropyLoss(n_classes=self.n_classes_)
            else:
                self.n_components_ = 1
                self.loss_ = BCELoss()

        y_float = y.astype(np.float64)

        effective_solver = (
            ("gradient" if self.penalty == "l1" else "newton")
            if self.solver == "auto"
            else self.solver
        )

        match effective_solver:
            case "newton":
                logger.info("Fitting using Newton's method...")
                self._fit_newton_method(x, y_float, sample_weight)
            case "gradient":
                logger.info(
                    "Fitting using accelerated proximal gradient descent (FISTA)..."
                )
                self._fit_gradient(x, y_float, sample_weight)

    @log_estimator_scope
    def _fit_newton_method(
        self, x: Float2D, y: Float1D, sample_weight: Float1D
    ) -> None:
        """Newton-Raphson solver for smooth objectives (`"l2"` and `None` penalties).

        To lower Hessian computation complexity a block-diagonal approximation is used that ignores cross-class correlations (omit the off-diagonal entries).
        The raw Hessian is computed directly from the model predictions (without expanding the hypothesis) and projected into the feature space.
        """
        n_samples, n_features = x.shape
        is_warm_start = self._is_fitted and self.warm_start

        # init the coefficients
        if not is_warm_start:
            self.intercept_ = np.zeros(self.n_components_, dtype=np.float64)
            self.theta_ = np.zeros((self.n_components_, n_features), dtype=np.float64)

        if self.fit_intercept:
            X = np.concat([np.ones((n_samples, 1)), x], axis=1)
        else:
            X = x

        n_features_X = X.shape[1]

        sw_sum = sample_weight.sum()
        reg_strength = 1.0 / (self.C * sw_sum)

        match self.penalty:
            case None:
                penalty_cost = lambda w: 0.0
                penalty_grad = lambda w: 0.0
                penalty_hessian = 0.0
            case "l2":
                penalty_cost = lambda w: 0.5 * reg_strength * np.sum(w**2)
                penalty_grad = lambda w: reg_strength * w
                penalty_hessian = reg_strength
            case _:
                raise ValueError("Newton-Raphson solver doesn't support L1 penalty")

        def _objective_fn(b: Float1D, w: Float2D) -> float:
            logits = self._raw_decision_function(x, intercept=b, theta=w)
            return float(self.loss_(y, logits, sample_weight)) + penalty_cost(w)

        # preallocate solver buffers
        raw_grad = np.empty((n_samples, self.n_components_), dtype=np.float64)
        grad = np.empty((n_features_X, self.n_components_), dtype=np.float64)
        raw_hessian = np.empty((n_samples, self.n_components_), dtype=np.float64)
        H_k = np.empty((n_features_X, n_features_X), dtype=np.float64)
        newton_step = np.empty((n_features_X, self.n_components_), dtype=np.float64)

        # adapt to both binary and multiclass
        # only use as effictive links for the loss class
        if self.n_components_ == 1:
            raw_grad_view = raw_grad[:, 0]
            raw_hessian_view = raw_hessian[:, 0]
        else:
            raw_grad_view = raw_grad
            raw_hessian_view = raw_hessian

        # convergence and logging
        n_iter_no_change = 5
        cur_iter_no_change = 0
        prev_cost = np.inf
        best_cost = np.inf
        verbose_interval = 10

        pbar = tqdm(
            desc="Running the Newton's method...",
            total=self.max_iter,
            mininterval=0.5,
            disable=self.verbose == VerboseLevel.SILENT,
        )

        cur_iter = 0
        for cur_iter in range(self.max_iter):
            if self.fit_intercept:
                # ignore dummy feature
                y_logits = self._raw_decision_function(X[:, 1:])
            else:
                y_logits = self._raw_decision_function(X)

            cost = self.loss_(y, y_logits, sample_weight) + penalty_cost(self.theta_)

            self.loss_.gradient_hessian(
                y_true=y,
                raw_prediction=y_logits,
                sample_weight=sample_weight,
                gradient_out=raw_grad_view,
                hessian_out=raw_hessian_view,
            )

            grad[:] = safe_divide(X.T @ raw_grad, sw_sum)

            if self.fit_intercept:
                grad[1:] += penalty_grad(self.theta_.T)
            else:
                grad += penalty_grad(self.theta_.T)

            for k in range(self.n_components_):
                # project into feature space
                H_k[:] = (X.T * raw_hessian[:, k]) @ X
                H_k[:] = safe_divide(H_k, sw_sum)
                # numerical stability
                H_k[np.arange(n_features_X), np.arange(n_features_X)] += (
                    NumericalConstants.JITTER_STRONG
                )

                if self.fit_intercept:
                    H_k[np.arange(1, n_features_X), np.arange(1, n_features_X)] += (
                        penalty_hessian
                    )
                else:
                    H_k[np.arange(n_features_X), np.arange(n_features_X)] += (
                        penalty_hessian
                    )

                newton_step[:, k] = (np.linalg.pinv(H_k) @ grad[:, k]).ravel()

            alpha, cost = line_search(
                objective_fn=_objective_fn,
                intercept=self.intercept_,
                theta=self.theta_,
                grad=grad,
                step=newton_step,
                current_cost=cost,
                fit_intercept=self.fit_intercept,
            )

            if self.fit_intercept:
                self.intercept_ -= alpha * newton_step[0]
                self.theta_ -= alpha * newton_step[1:].T
            else:
                self.theta_ -= alpha * newton_step.T

            # stopping criterion
            if cost < best_cost:
                if cost < best_cost - self.tol:
                    cur_iter_no_change = 0
                else:
                    cur_iter_no_change += 1
                best_cost = cost
            else:
                cur_iter_no_change += 1

            if cur_iter % verbose_interval == 0:
                logger.debug(
                    f"Epoch: {cur_iter} | Best cost: {best_cost:.6f} | Cost: {cost:.6f} | Cost diff: {(cost - prev_cost):.6f}"
                )
                prev_cost = cost

            # check stopping criterion
            if cur_iter_no_change == n_iter_no_change:
                logger.info("Converged successfully (within the tolerance)")
                break

            pbar.update(1)

        pbar.close()

        if cur_iter == self.max_iter - 1:
            logger.warning(
                "Failed to converge, stopping criterion (maximum number of epochs) reached"
            )

        logger.info(f"Epochs trained: {cur_iter} | Final cost: {cost:.6f}")

    @log_estimator_scope
    def _fit_gradient(self, x: Float2D, y: Float1D, sample_weight: Float1D) -> None:
        """Gradient descent solver.

        Supports l1 and l2 penalties. For l1, ISTA is used to avoid near-zero oscillation which is inherent in case of subgradients.
        ISTA source: https://junwei-lu.github.io/bst236/chapter_optimization/proximal_gradient_descent/#example-lasso.
        """
        n_samples, n_features = x.shape
        is_warm_start = self._is_fitted and self.warm_start

        # init the coefficients
        if not is_warm_start:
            self.intercept_ = np.zeros(self.n_components_, dtype=np.float64)
            self.theta_ = np.zeros((self.n_components_, n_features), dtype=np.float64)
            self.eta_ = self.eta

        if self.fit_intercept:
            # add dummy for intercept
            X = np.concat([np.ones((n_samples, 1)), x], axis=1)
        else:
            X = x

        sw_sum = sample_weight.sum()
        reg_strength = 1.0 / (self.C * sw_sum)

        match self.penalty:
            case None:
                penalty_cost = lambda w: 0.0
                penalty_grad = lambda w: 0.0
                penalty_proximal_step = lambda w, _: w
            case "l1":
                penalty_cost = lambda w: reg_strength * np.abs(w).sum()
                penalty_grad = lambda w: 0.0
                penalty_proximal_step = lambda w, threshold: (
                    np.sign(w) * np.maximum(np.abs(w) - threshold, 0.0)
                )
            case "l2":
                penalty_cost = lambda w: 0.5 * reg_strength * np.sum(w**2)
                penalty_grad = lambda w: reg_strength * w
                penalty_proximal_step = lambda w, _: w

        # preallocate batch buffers
        full_loss = np.empty(self.batch_size_, dtype=np.float64)
        full_raw_grad = np.empty(
            (self.batch_size_, self.n_components_), dtype=np.float64
        )

        # adapt to both binary and multiclass
        # only use as effictive link for the loss class
        if self.n_components_ == 1:
            full_raw_grad_view = full_raw_grad[:, 0]
        else:
            full_raw_grad_view = full_raw_grad

        # batch and convergence state
        indices = np.arange(n_samples)
        n_batches = (
            n_samples + self.batch_size_ - 1
        ) // self.batch_size_  # take all data (with possible incomplete latest batch)
        n_iter_no_change = 10
        cur_iter_no_change = 0
        prev_cost = np.inf
        best_cost = np.inf
        verbose_interval = 10

        pbar = tqdm(
            desc="Running gradient descent...",
            total=self.max_iter,
            mininterval=0.5,
            disable=self._verbose == VerboseLevel.SILENT,
        )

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
                    b_y_logits = self._raw_decision_function(b_X[:, 1:])
                else:
                    b_y_logits = self._raw_decision_function(b_X)

                self.loss_.loss_gradient(
                    y_true=b_y,
                    raw_prediction=b_y_logits,
                    sample_weight=b_w,
                    loss_out=full_loss[:b_len],
                    gradient_out=full_raw_grad_view[:b_len],
                )

                cost += full_loss[:b_len].sum()

                grad = b_X.T @ full_raw_grad[:b_len]
                grad[:] = safe_divide(grad, b_w.sum())

                batch_ratio = b_w.sum() / sw_sum

                if self.fit_intercept:
                    self.intercept_ -= self.eta_ * grad[0]
                    self.theta_ -= self.eta_ * (
                        grad[1:].T + penalty_grad(self.theta_) * batch_ratio
                    )
                else:
                    self.theta_ -= self.eta_ * (
                        grad.T + penalty_grad(self.theta_) * batch_ratio
                    )

                # proximal step for L1, identity otherwise
                self.theta_[:] = penalty_proximal_step(
                    self.theta_, self.eta_ * reg_strength * batch_ratio
                )

            cost = cost / sw_sum + penalty_cost(self.theta_)
            # stopping criterion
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
                    self.eta_ *= 0.5
                    logger.debug(
                        f"Cost hasn't changed significantly in {cur_iter_no_change} epochs. Applying learning rate decay, lr={self.eta_:.6f}"
                    )

            if cur_iter % verbose_interval == 0:
                logger.debug(
                    f"Epoch: {cur_iter} | Best cost: {best_cost:.6f} | Cost: {cost:.6f} | Cost diff: {(cost - prev_cost):.6f}"
                )
                prev_cost = cost

            pbar.update(1)

            # check stopping criterion
            if cur_iter_no_change == n_iter_no_change:
                logger.info("Converged successfully (within the tolerance)")
                break

        pbar.close()

        if cur_iter == self.max_iter - 1:
            logger.warning(
                "Failed to converge, stopping criterion (maximum number of epochs) reached"
            )

        logger.info(f"Epochs trained: {cur_iter} | Final cost: {cost:.6f}")

    def _raw_decision_function(
        self, x: Float2D, intercept: Float1D | None = None, theta: Float2D | None = None
    ) -> Float1D | Float2D:
        b = self.intercept_ if intercept is None else intercept
        w = self.theta_ if theta is None else theta
        z = (b[:, np.newaxis] + w @ x.T).T

        if z.shape[1] == 1:
            return z.ravel()

        return z

    def _decision_function(self, x: Float2D) -> Float2D:
        z = (self.intercept_[:, np.newaxis] + self.theta_ @ x.T).T

        # expand to proper 2D in binary
        if z.shape[1] == 1:
            return np.hstack([-0.5 * z, 0.5 * z])

        return z

    def _predict(self, x: Float2D) -> Int1D:
        proba = self._predict_proba(x)
        return proba.argmax(axis=1)

    def _predict_proba(self, x: Float2D) -> Float2D:
        z = self._decision_function(x)
        return softmax(z, axis=-1)

    def _predict_log_proba(self, x: Float2D) -> Float2D:
        z = self._decision_function(x)
        return log_softmax(z, axis=-1)
