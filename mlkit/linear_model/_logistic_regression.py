from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike
from tqdm.auto import tqdm

from mlkit.base import BaseClassifier
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._loss import BCELoss, CrossEntropyLoss
from mlkit.utils._ops import (
    EPS,
    _init_class_weight,
    encode_target,
    expit,
    log_expit,
    log_softmax,
    safe_divide,
    softmax,
)
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval, _validate_params

from ._ops import _init_batch_size


class LogisticRegression(BaseClassifier):
    """Logistic regression implementation.

    Args:
        penalty: The regularization used.
            - `"l1"`: The L1 regularization (Lasso regression). Note that `"l1"` is only supported by the `"gradient"` solver (via proximal gradient descent).
            - `"l2"`: The L2 regularization (Ridge regression).
            - `None`: No regularization applied.
        solver: The algorithm used to optimize the coefficients.
            - `"newton"`: Use the Newton-Raphson method. Recommended as the default option for small-medium datasets for faster convergence.
            - `"gradient"`: Use the mini-batch gradient descent. Recommended to use with large datasets.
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

    _parameter_constraints = {
        "penalty": ["l1", "l2", None],
        "solver": ["newton", "gradient"],
        "C": [Interval(float, 0.0, None, "neither")],
        "eta": [Interval(float, 0.0, None, "neither")],
        "tol": [Interval(float, 0.0, None, "left")],
        "batch_size": [Interval(int, 0, None, "neither"), "auto"],
        "max_iter": [Interval(int, 1, None, "left")],
        "fit_intercept": [bool],
        "class_weight": [dict, "balanced", None],
        "warm_start": [bool],
        "random_state": [RandomStateType],
        "verbose": [VerboseType],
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
        solver: Literal["newton", "gradient"] = "newton",
        C: float = 100.0,
        eta: float = 0.1,
        tol: float = 1e-6,
        batch_size: int | Literal["auto"] = "auto",
        max_iter: int = 10000,
        fit_intercept: bool = True,
        class_weight: dict[int, float] | Literal["balanced"] | None = None,
        warm_start: bool = False,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ):
        super().__init__(verbose=verbose, random_state=random_state)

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

    @_validate_params
    def fit(
        self, x: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        is_warm_start = self._is_fitted and self.warm_start
        if not is_warm_start:
            return super().fit(x, y, sample_weight)

        x_arr, y_arr, sw_arr = self._validate_data(x, y, sample_weight, reset=False)
        if sw_arr is None:
            sw_arr = np.ones(x_arr.shape[0], dtype=np.float64)

        _, _, y_enc = encode_target(y_arr, self.classes_)

        self._fit(x_arr, y_enc, sw_arr)

        return self

    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None:
        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
            n_samples = x.shape[0]
            sample_weight *= _init_class_weight(
                class_weight_meta=self.class_weight,
                y=y,
                n_samples=n_samples,
                n_classes=self.n_classes_,
            )

            match self.batch_size:
                case int():
                    self.batch_size_ = self.batch_size
                case "auto":
                    n_samples = x.shape[0]
                    self.batch_size_ = _init_batch_size(n_samples)

            if self.n_classes_ > 2:
                self.n_components_ = self.n_classes_
                self.loss_ = CrossEntropyLoss(n_classes=self.n_classes_)
            else:
                self.n_components_ = 1
                self.loss_ = BCELoss()

            y_float = y.astype(np.float64)

            match self.solver:
                case "newton":
                    scope_logger.info("Fitting using the Newton's method...")
                    self._fit_newton_method(x, y_float, sample_weight)
                case "gradient":
                    scope_logger.info("Fitting using the gradient descent...")
                    self._fit_gradient(x, y_float, sample_weight)

    def _fit_newton_method(
        self, x: Float2D, y: Float1D, sample_weight: Float1D
    ) -> None:
        """Newton-Raphson solver.

        Supports l1 and l2 penalties. For l1, a Hessian-scaled variant of the ISTA is used to avoid near-zero oscillations inherent to subgradient methods.
        ISTA source: https://junwei-lu.github.io/bst236/chapter_optimization/proximal_gradient_descent/#example-lasso.

        To lower Hessian computation complexity a block-diagonal approximation is used that ignores cross-class correlations (omit the off-diagonal entries).
        The raw Hessian is computed directly from the model predictions (without expanding the hypothesis) and projected into the feature space.
        """
        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
            n_samples, n_features = x.shape

            # init the coefficients
            if not self._is_fitted or not self.warm_start:
                self.intercept_ = np.zeros(self.n_components_, dtype=np.float64)
                self.theta_ = np.zeros(
                    (self.n_components_, n_features), dtype=np.float64
                )

            if self.fit_intercept:
                X = np.concat([np.ones((n_samples, 1)), x], axis=1)
            else:
                X = x

            n_features_X = X.shape[1]

            match self.penalty:
                case "l1":
                    penalty_cost = lambda w: (1.0 / self.C) * np.sum(np.abs(w))
                    penalty_grad = lambda w: 0.0
                    penalty_hessian = 0.0
                    penalty_proximal_step = lambda w: (
                        np.sign(w) * np.maximum(np.abs(w) - (1.0 / self.C), 0.0)
                    )
                case "l2":
                    penalty_cost = lambda w: (0.5 / self.C) * np.sum(w**2)
                    penalty_grad = lambda w: (1.0 / self.C) * w
                    penalty_hessian = 1.0 / self.C
                    penalty_proximal_step = lambda w: w
                case None:
                    penalty_cost = lambda w: 0.0
                    penalty_grad = lambda w: 0.0
                    penalty_hessian = 0.0
                    penalty_proximal_step = lambda w: w

            # stopping criterion
            n_iter_no_change = 5

            cur_iter_no_change = 0
            best_cost = np.inf
            verbose_interval = 10

            pbar = tqdm(
                desc="Running the Newton's method...",
                total=self.max_iter,
                mininterval=0.5,
                disable=self.verbose == VerboseLevel.SILENT,
            )

            sw_sum = sample_weight.sum()

            raw_grad = np.empty((n_samples, self.n_components_), dtype=np.float64)
            grad = np.empty((n_features_X, self.n_components_), dtype=np.float64)
            raw_hessian = np.empty((n_samples, self.n_components_), dtype=np.float64)
            H_k = np.empty((n_features_X, n_features_X), dtype=np.float64)

            # adapt to both binary and multiclass
            # only use as effictive links for Loss class
            if self.n_components_ == 1:
                raw_grad_view = raw_grad[:, 0]
                raw_hessian_view = raw_hessian[:, 0]
            else:
                raw_grad_view = raw_grad
                raw_hessian_view = raw_hessian

            prev_cost = np.inf
            cur_iter = 0
            for cur_iter in range(self.max_iter):
                if self.fit_intercept:
                    # ignore dummy feature
                    y_logits = self._decision_function(X[:, 1:])
                else:
                    y_logits = self._decision_function(X)

                cost = self.loss_(y, y_logits, sample_weight)

                self.loss_.gradient_hessian(
                    y_true=y,
                    raw_prediction=y_logits,
                    sample_weight=sample_weight,
                    gradient_out=raw_grad_view,
                    hessian_out=raw_hessian_view,
                )

                grad[:] = X.T @ raw_grad
                grad[:] = safe_divide(grad, sw_sum)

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
                        EPS.LINALG_REG
                    )

                    if self.fit_intercept:
                        H_k[np.arange(1, n_features_X), np.arange(1, n_features_X)] += (
                            penalty_hessian
                        )
                    else:
                        H_k[np.arange(n_features_X), np.arange(n_features_X)] += (
                            penalty_hessian
                        )

                    newton_step_k = (np.linalg.pinv(H_k) @ grad[:, k]).ravel()
                    if self.fit_intercept:
                        self.intercept_[k] -= newton_step_k[0]
                        self.theta_[k] -= newton_step_k[1:]
                    else:
                        self.theta_[k] -= newton_step_k

                self.theta_ = penalty_proximal_step(self.theta_)
                cost += penalty_cost(self.theta_)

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
                    scope_logger.debug(
                        f"Epoch: {cur_iter} | Best cost: {best_cost:.6f} | Cost: {cost:.6f} | Cost diff: {(cost - prev_cost):.6f}"
                    )
                    prev_cost = cost

                # check stopping criterion
                if cur_iter_no_change == n_iter_no_change:
                    scope_logger.info("Converged successfully (within the tolerance)")
                    break

                pbar.update(1)

            pbar.close()

            if cur_iter == self.max_iter:
                scope_logger.warning(
                    "Failed to converge, stopping criterion (maximum number of epochs) reached"
                )

            scope_logger.info(f"Epochs trained: {cur_iter} | Final cost: {cost:.6f}")

    def _fit_gradient(self, x: Float2D, y: Float1D, sample_weight: Float1D) -> None:
        """Gradient descent solver.

        Supports l1 and l2 penalties. For l1, ISTA is used to avoid near-zero oscillation which is inherent in case of subgradients.
        ISTA source: https://junwei-lu.github.io/bst236/chapter_optimization/proximal_gradient_descent/#example-lasso.
        """
        with scope_logger_level(self.__class__.__name__, self._verbose) as scope_logger:
            n_samples, n_features = x.shape

            # init the coefficients
            if not self._is_fitted or not self.warm_start:
                self.intercept_ = np.zeros(self.n_components_, dtype=np.float64)
                self.theta_ = np.zeros(
                    (self.n_components_, n_features), dtype=np.float64
                )
                self.eta_ = self.eta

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
                    penalty_cost = lambda w: (0.5 / self.C) * np.sum(w**2)
                    penalty_grad = lambda w: (1.0 / self.C) * w
                    penalty_proximal_step = lambda w, _: w
                case None:
                    penalty_cost = lambda w: 0.0
                    penalty_grad = lambda w: 0.0
                    penalty_proximal_step = lambda w, _: w

            indices = np.arange(n_samples)
            # take all data (with possible incomplete latest batch)
            n_batches = (n_samples + self.batch_size_ - 1) // self.batch_size_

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
            full_raw_grad = np.empty(
                (self.batch_size_, self.n_components_), dtype=np.float64
            )

            # adapt to both binary and multiclass
            # only use as effictive link for Loss class
            if self.n_components_ == 1:
                full_raw_grad_view = full_raw_grad[:, 0]
            else:
                full_raw_grad_view = full_raw_grad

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
                        b_y_logits = self._decision_function(b_X[:, 1:])
                    else:
                        b_y_logits = self._decision_function(b_X)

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

                    if self.fit_intercept:
                        self.intercept_ -= self.eta_ * grad[0]
                        self.theta_ -= self.eta_ * (
                            grad[1:].T + penalty_grad(self.theta_) / n_batches
                        )
                    else:
                        self.theta_ -= self.eta_ * (
                            grad.T + penalty_grad(self.theta_) / n_batches
                        )

                    # proximal step for L1, identity otherwise
                    self.theta_[:] = penalty_proximal_step(
                        self.theta_, self.eta_ / (self.C * n_batches)
                    )

                cost = cost / sample_weight.sum() + penalty_cost(self.theta_)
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
                        scope_logger.debug(
                            f"Cost hasn't changed significantly in {cur_iter_no_change} epochs. Applying learning rate decay, lr={self.eta_:.6f}"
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

    def decision_function(self, x: ArrayLike) -> Float1D | Float2D:
        """Predict confidence scores for samples.

        The confidence score for a sample is proportional to the signed distance of that sample to the hyperplane.

        Returns:
            Scores of shape `(n_samples,)` in binary case and `(n_samples, n_classes)` in multiclass.
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x)

        return self._decision_function(x_arr)

    def _decision_function(self, x: Float2D) -> Float1D | Float2D:
        z = (self.intercept_[:, np.newaxis] + self.theta_ @ x.T).T

        if z.ndim == 2 and z.shape[1] == 1:
            z = z.squeeze(-1)

        return z

    def _predict(self, x: Float2D) -> Int1D:
        proba = self._predict_proba(x)
        cls_idx = proba.argmax(axis=1)
        return self.classes_[cls_idx]

    def _predict_proba(self, x: Float2D) -> Float2D:
        z = self._decision_function(x)

        if self.n_components_ == 1:
            proba_pos = expit(z)
            proba = np.stack([1.0 - proba_pos, proba_pos], axis=1)
        else:
            proba = softmax(z)

        return proba

    def _predict_log_proba(self, x: Float2D) -> Float2D:
        z = self._decision_function(x)

        if self.n_components_ == 1:
            log_proba_pos = log_expit(z)
            # because sigma(-z) = 1 - sigma(z)
            log_proba_neg = log_expit(-z)
            log_proba = np.stack([log_proba_neg, log_proba_pos], axis=1)
        else:
            log_proba = log_softmax(z)

        return log_proba
