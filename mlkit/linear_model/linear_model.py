import random
from typing import Literal, Self

import numpy as np
from tqdm.auto import tqdm

from mlkit.base import BaseClassifier, BaseRegressor
from mlkit.metrics import pairwise_distances
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._typing import (
    Features,
    Features2D,
    Gradient1D,
    Gradient2D,
    Logits1D,
    NonNegativeFloat,
    PositiveFloat,
    Probs1D,
    Probs2D,
    Samples1D,
    TargetLabels,
    TargetValues,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval, _validate_params


class LinearRegression(BaseRegressor):
    """
    Classic Least Squares implementation.

    Args:
        alpha: learning rate
        verbose: verbosity level
    """

    _parameter_constraints = {
        "alpha": [Interval(float, 0.0, None, "neither")],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        alpha: PositiveFloat = 0.1,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose)
        self.intercept_ = None
        self.theta_ = None
        self.batch_size = 32
        self.alpha = alpha  # lr

    def _predict(self, x: Features) -> TargetValues:
        return self.intercept_ + self.theta_ @ x.T

    @_validate_params
    def fit(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Fitting using the normal equations.")
            try:
                self._fit_normal_equations(x, y, sample_weight)
            except Exception:
                scope_logger.warning(
                    "Normal equations failed. Fitting using gradient method"
                )
                self._fit_gradient(x, y, sample_weight)
            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")
        return self

    def _fit_gradient(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None
    ) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            # params init
            self.intercept_ = 0
            self.theta_ = np.zeros((x.shape[1],))

            batches = [
                (
                    x[i : i + self.batch_size],
                    y[i : i + self.batch_size],
                )
                for i in range(0, len(x), self.batch_size)
            ]
            best_cost = float("inf")
            stop_iter = 0
            max_stop_iter = 1000
            epoch = 0
            max_epoch = 10000
            logging_iter = 250
            pbar = tqdm(
                desc="Running gradient descent...",
                total=max_epoch,
                mininterval=0.5,
                disable=self.verbose == VerboseLevel.SILENT,
            )
            while stop_iter < max_stop_iter and epoch < max_epoch:
                random.shuffle(batches)
                cost = 0
                for b_x, b_y in batches:
                    b_y_pred = self.predict(b_x)
                    # prior cost division to avoid overflow
                    cost += self._cost_fn(b_y_pred, b_y, sample_weight) / len(batches)
                    # add dummy for intercept
                    b_x_i = np.concat([b_x, np.ones((b_x.shape[0], 1))], axis=1)
                    delta = self.alpha * self._cost_d(
                        b_y_pred, b_y, b_x_i, sample_weight
                    )
                    self.theta_ -= delta[:-1]
                    self.intercept_ -= delta[-1]

                # stopping creterion
                if cost < best_cost:
                    best_cost = cost
                    stop_iter = 0
                else:
                    stop_iter += 1
                epoch += 1

                if epoch % logging_iter == 0:
                    scope_logger.debug(
                        f"Epoch: {epoch} | Best cost: {best_cost:.4f} | Cost: {cost:.4f}"
                    )
                pbar.update(1)

            pbar.close()

            scope_logger.info(f"Epochs: {epoch} | Best cost: {best_cost:.4f}")

    def _fit_normal_equations(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
    ) -> None:
        # add intercept term
        X = np.concat([np.ones((x.shape[0], 1)), x], axis=1)
        if sample_weight is not None:
            Theta = (
                np.linalg.pinv(X.T @ (sample_weight[:, np.newaxis] * X))
                @ X.T
                @ (sample_weight * y)
            )
        else:
            Theta = np.linalg.pinv(X.T @ X) @ X.T @ y
        self.intercept_ = Theta[0]
        self.theta_ = Theta[1:]

    def _cost_fn(
        self, y_pred: TargetValues, y: TargetValues, sample_weight: Samples1D | None
    ) -> float:
        """
        Compute MSE.
        """
        sq_errors = (y_pred - y) ** 2
        if sample_weight is not None:
            weighted_errors = sample_weight * sq_errors
            cost = weighted_errors.sum() / (2 * sample_weight.sum())
        else:
            cost = sq_errors.sum() / (2 * len(y))
        return cost

    def _cost_d(
        self,
        y_pred: TargetValues,
        y: TargetValues,
        x: Features,
        sample_weight: Samples1D | None,
    ) -> Gradient1D:
        errors = y_pred - y
        if sample_weight is not None:
            grad = (errors * sample_weight) @ x / sample_weight.sum()
        else:
            grad = (errors @ x) / len(y)
        return grad


class LWLR(BaseRegressor):
    """
    Locally Weighted Linear Regression implementation.

    Args:
        tau: bandwidth used to compute the weights
        verbose: verbosity level
    """

    _parameter_constraints = {
        "tau": [Interval(float, 0.0, None, "neither")],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        tau: NonNegativeFloat = 0.5,
        verbose: VerboseType = VerboseLevel.INFO,
    ) -> None:
        super().__init__(verbose)
        self.x_ = None
        self.y_ = None
        self.intercept_ = None
        self.theta_ = None
        self.verbose = verbose
        self.tau = tau

    def _predict(self, x: Features) -> TargetLabels:
        y_pred = np.zeros((x.shape[0],))
        for i, sample in tqdm(
            enumerate(x),
            total=len(x),
            desc="Predicting weighted...",
            mininterval=0.5,
            disable=self.verbose == VerboseLevel.SILENT,
        ):
            distance = (
                pairwise_distances(self.x_, sample[np.newaxis, :], metric="euclidean")
            ).ravel()
            weights = np.exp(-(distance**2) / (2 * self.tau**2))
            weights = np.clip(weights, a_min=1e-12, a_max=None)  # numerical stability

            self._fit_normal_equations(weights)
            y_pred[i] = (self.intercept_ + self.theta_ @ sample.T).item()

        return y_pred

    @_validate_params
    def fit(self, x: Features, y: TargetLabels) -> Self:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            x, y, _ = self._validate_data(x, y, reset=True)
            self.x_ = x
            self.y_ = y
            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit_normal_equations(self, weights: Samples1D) -> None:
        # add intercept term
        X = np.concat([np.ones((self.x_.shape[0], 1)), self.x_], axis=1)
        X_w = X.T * weights
        Theta = np.linalg.pinv(X_w @ X) @ X_w @ self.y_
        self.intercept_ = Theta[0]
        self.theta_ = Theta[1:]


class LogisticRegressionBinary(BaseClassifier):
    """
    Classic Logistic Regression binary implementation.

    Args:
        alpha: learning rate
        verbose: verbosity level
    """

    _parameter_constraints = {
        "alpha": [Interval(float, 0.0, None, "neither")],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        alpha: PositiveFloat = 0.1,
        verbose: VerboseLevel | Literal[0, 1, 2] = VerboseLevel.INFO,
    ):
        super().__init__(verbose)
        self.intercept_ = None
        self.theta_ = None
        self.batch_size = 32
        self.alpha = alpha

    def _predict(self, x: Features) -> TargetLabels:
        proba = self._predict_proba(x)
        labels = proba.argmax(axis=1)
        return labels

    def _predict_proba(self, x: Features) -> Probs2D:
        """
        Returns probabilities of shape (n_samples, n_classes)
        """
        z = self.intercept_ + self.theta_ @ x.T
        proba = self._sigmoid(z)
        proba = np.stack([1 - proba, proba], axis=1, dtype=np.float64)
        return proba

    def _predict_log_proba(self, x: Features) -> Probs2D:
        """
        Returns log-probabilities of shape (n_samples, n_classes)
        """
        proba = self._predict_proba(x)
        log_proba = np.log(proba)
        return log_proba

    @_validate_params
    def fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Fitting using the Newton's method.")
            try:
                self._fit_newton_method(x, y, sample_weight)
            except Exception:
                scope_logger.warning(
                    "Newton's method failed. Fitting using gradient method"
                )
                self._fit_gradient(x, y, sample_weight)
            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")
        return self

    def _fit_gradient(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None
    ) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            # params init
            self.intercept_ = 0
            self.theta_ = np.zeros((x.shape[1],))

            batches = [
                (
                    x[i : i + self.batch_size],
                    y[i : i + self.batch_size],
                )
                for i in range(0, len(x), self.batch_size)
            ]
            best_cost = float("inf")
            stop_iter = 0
            max_stop_iter = 1000
            epoch = 0
            max_epoch = 10000
            logging_iter = 250
            pbar = tqdm(
                desc="Running gradient descent...",
                disable=self.verbose == VerboseLevel.SILENT,
            )
            while stop_iter < max_stop_iter and epoch < max_epoch:
                random.shuffle(batches)
                cost = 0
                for b_x, b_y in batches:
                    # get probability of the positive class
                    b_y_proba = self._predict_proba(b_x)[:, 1]
                    # prior cost division to avoid overflow
                    cost += self._cost_fn(b_y_proba, b_y, sample_weight) / len(batches)
                    # add dummy for intercept
                    b_x_i = np.concat([b_x, np.ones((b_x.shape[0], 1))], axis=1)
                    delta = self.alpha * self._cost_d(
                        b_y_proba, b_y, b_x_i, sample_weight
                    )
                    self.theta_ -= delta[:-1]
                    self.intercept_ -= delta[-1]

                # stopping creterion
                if cost < best_cost:
                    best_cost = cost
                    stop_iter = 0
                else:
                    stop_iter += 1
                epoch += 1

                if epoch % logging_iter == 0:
                    scope_logger.debug(
                        f"Epoch: {epoch} | Best cost: {best_cost:.4f} | Cost: {cost:.4f}"
                    )
                pbar.update(1)

            pbar.close()
            scope_logger.info(f"Epochs: {epoch} | Best cost: {best_cost:.4f}")

    def _fit_newton_method(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None
    ) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            # params init
            self.intercept_ = 0
            self.theta_ = np.zeros((x.shape[1],))

            x_i = np.concat([x, np.ones((x.shape[0], 1))], axis=1)

            best_cost = float("inf")
            prev_cost = float("inf")
            cost = float("inf")
            stop_cost = 1e-7
            epoch = 0
            max_epoch = 50
            logging_iter = 1
            pbar = tqdm(
                desc="Running Newton's method...",
                disable=self.verbose == VerboseLevel.SILENT,
            )
            while epoch < max_epoch:
                # get probability of the positive class
                y_proba = self._predict_proba(x)[:, 1]
                # cost
                prev_cost = cost
                cost = self._cost_fn(y_proba, y, sample_weight)
                best_cost = min(best_cost, cost)
                if epoch % logging_iter == 0:
                    scope_logger.debug(
                        f"Epoch: {epoch} | Best cost: {best_cost:.6f} | Cost: {cost:.6f} | Delta: {prev_cost - cost:.6f}"
                    )
                if epoch > 0 and abs(prev_cost - cost) < stop_cost:
                    break
                # update
                H_inv = np.linalg.pinv(self._hessian(y_proba, x_i))
                delta = self._cost_d(y_proba, y, x_i, sample_weight)
                newton_step = H_inv @ delta
                self.theta_ -= newton_step[:-1]
                self.intercept_ -= newton_step[-1]

                epoch += 1
                pbar.update(1)
            if epoch == max_epoch:
                scope_logger.warning(
                    "Newton's method failed to converge within the epoch limit."
                )
            pbar.close()

    def _sigmoid(self, z: Logits1D) -> Probs1D:
        """
        Numerically stable sigmoid function to prevent overflow.
        """
        return np.where(z >= 0, 1 / (1 + np.exp(-z)), np.exp(z) / (1 + np.exp(z)))

    def _cost_fn(
        self, y_proba: Probs1D, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> float:
        """
        NLL loss.
        """
        # clip to avoid log(0)
        y_proba = np.clip(y_proba, a_min=1e-15, a_max=1 - 1e-15)
        nll = -(y * np.log(y_proba) + (1 - y) * np.log(1 - y_proba))
        if sample_weight is not None:
            cost = (sample_weight * nll).sum() / sample_weight.sum()
        else:
            cost = nll.mean()
        return cost

    def _cost_d(
        self,
        y_proba: Probs1D,
        y: TargetLabels,
        x: Features,
        sample_weight: Samples1D | None = None,
    ) -> Gradient1D:
        errors = y_proba - y
        if sample_weight is not None:
            grad = (sample_weight * errors) @ x / sample_weight.sum()
        else:
            grad = errors @ x / x.shape[0]
        return grad

    def _hessian(self, y_proba: Probs1D, x: Features) -> Features2D:
        """
        Calculate Hessian and return shape (n_features + 1, n_features + 1) that includes the intercept.
        """
        # instead of x.T @ np.diag(D) @ x, use the following for
        # less memory footprint
        D = y_proba * (1 - y_proba)
        return (x.T * D) @ x / x.shape[0]


class LogisticRegression(BaseClassifier):
    """
    Classic Logistic Regression multi-class implementation.

    Args:
        alpha: learning rate
        verbose: verbosity level
    """

    _parameter_constraints = {
        "alpha": [Interval(float, 0.0, None, "neither")],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        alpha: PositiveFloat = 0.1,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose)
        self.classes_ = None
        self.intercept_ = None
        self.theta_ = None
        self.batch_size = 32
        self.alpha = alpha

    def _predict(self, x: Features) -> TargetLabels:
        proba = self._predict_proba(x)
        labels = proba.argmax(axis=1)
        return labels

    def _predict_proba(self, x: Features) -> Probs2D:
        """
        Returns probabilities of shape (n_samples, n_classes)
        """
        z = (self.intercept_[:, np.newaxis] + self.theta_ @ x.T).T
        proba = self._softmax(z)
        return proba

    def _predict_log_proba(self, x: Features) -> Probs2D:
        """
        Returns log-probabilities of shape (n_samples, n_classes)
        """
        proba = self._predict_proba(x)
        log_proba = np.log(proba)
        return log_proba

    @_validate_params
    def fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Fitting using the Newton's method.")
            try:
                self._fit_newton_method(x, y, sample_weight)
            except Exception:
                scope_logger.warning(
                    "Newton's method failed. Fitting using gradient method"
                )
                self._fit_gradient(x, y, sample_weight)
            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")
        return self

    def _fit_gradient(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None
    ) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            self.classes_ = np.unique(y)
            n_classes = len(self.classes_)
            # params init
            self.intercept_ = np.zeros((n_classes,))
            self.theta_ = np.zeros((n_classes, x.shape[1]))

            batches = [
                (
                    x[i : i + self.batch_size],
                    y[i : i + self.batch_size],
                )
                for i in range(0, len(x), self.batch_size)
            ]
            best_cost = float("inf")
            stop_iter = 0
            max_stop_iter = 1000
            epoch = 0
            max_epoch = 10000
            logging_iter = 250
            pbar = tqdm(
                desc="Running gradient descent...",
                disable=self.verbose == VerboseLevel.SILENT,
            )
            while stop_iter < max_stop_iter and epoch < max_epoch:
                random.shuffle(batches)
                cost = 0
                for b_x, b_y in batches:
                    b_y_proba = self._predict_proba(b_x)
                    # prior cost division to avoid overflow
                    cost += self._cost_fn(b_y_proba, b_y, sample_weight) / len(batches)
                    # add dummy for intercept
                    b_x_i = np.concat([b_x, np.ones((b_x.shape[0], 1))], axis=1)
                    delta = self.alpha * self._cost_d(
                        b_y_proba, b_y, b_x_i, sample_weight
                    )
                    self.theta_ -= delta[:, :-1]
                    self.intercept_ -= delta[:, -1]
                # stopping creterion
                if cost < best_cost:
                    best_cost = cost
                    stop_iter = 0
                else:
                    stop_iter += 1
                epoch += 1

                if epoch % logging_iter == 0:
                    scope_logger.debug(
                        f"Epoch: {epoch} | Best cost: {best_cost:.4f} | Cost: {cost:.4f}"
                    )
                pbar.update(1)

            pbar.close()
            scope_logger.info(f"Epochs: {epoch} | Best cost: {best_cost:.4f}")

    def _fit_newton_method(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None
    ) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            self.classes_ = np.unique(y)
            n_classes = len(self.classes_)
            # params init
            self.intercept_ = np.zeros((n_classes,))
            self.theta_ = np.zeros((n_classes, x.shape[1]))

            x_i = np.concat([x, np.ones((x.shape[0], 1))], axis=1)

            best_cost = float("inf")
            prev_cost = float("inf")
            cost = float("inf")
            stop_cost = 1e-7
            epoch = 0
            max_epoch = 50
            logging_iter = 1
            pbar = tqdm(
                desc="Running Newton's method...",
                disable=self.verbose == VerboseLevel.SILENT,
            )
            while epoch < max_epoch:
                y_proba = self._predict_proba(x)
                # cost
                prev_cost = cost
                cost = self._cost_fn(y_proba, y, sample_weight)
                best_cost = min(best_cost, cost)
                if epoch % logging_iter == 0:
                    scope_logger.debug(
                        f"Epoch: {epoch} | Best cost: {best_cost:.6f} | Cost: {cost:.6f} | Delta: {prev_cost - cost:.6f}"
                    )
                if epoch > 0 and abs(prev_cost - cost) < stop_cost:
                    break
                # update
                H_inv = np.linalg.pinv(self._hessian(y_proba, x_i))
                delta = self._cost_d(y_proba, y, x_i, sample_weight).flatten()
                newton_step = (H_inv @ delta).reshape(n_classes, x_i.shape[1])
                self.theta_ -= newton_step[:, :-1]
                self.intercept_ -= newton_step[:, -1]

                epoch += 1
                pbar.update(1)
            if epoch == max_epoch:
                scope_logger.warning(
                    "Newton's method failed to converge within the epoch limit."
                )
            pbar.close()

    def _softmax(self, z: Logits1D) -> Probs2D:
        """
        Numerically stable softmax function to prevent overflow.
        """
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        proba = exp_z / exp_z.sum(axis=1, keepdims=True)
        return proba

    def _cost_fn(
        self, y_proba: Probs2D, y: TargetLabels, sample_weight: Samples1D | None
    ) -> float:
        """
        Cross-entropy NLL (multi-class) loss.
        """
        # clip to avoid log(0)
        y_proba = np.clip(y_proba, a_min=1e-15, a_max=1 - 1e-15)
        y_proba_true = y_proba[np.arange(len(y)), y]
        per_sample_loss = -np.log(y_proba_true)
        if sample_weight is not None:
            cost = (sample_weight * per_sample_loss).sum() / sample_weight.sum()
        else:
            cost = per_sample_loss.mean()
        return cost

    def _cost_d(
        self,
        y_proba: Probs2D,
        y: TargetLabels,
        x: Features,
        sample_weight: Samples1D | None,
    ) -> Gradient2D:
        """
        Gradient in the shape of (n_classes, n_features + 1)
        """
        error = y_proba.copy()
        error[np.arange(len(y)), y] -= 1.0
        if sample_weight is not None:
            weighted_error = sample_weight[:, np.newaxis] * error
            grad = weighted_error.T @ x / sample_weight.sum()
        else:
            grad = error.T @ x / x.shape[0]
        return grad

    def _hessian(self, y_proba: Probs2D, x: Features) -> Features2D:
        """
        Calculate Hessian of shape (n_classes * (n_features + 1), n_classes * (n_features + 1)) that includes the intercept.
        """
        n_classes = y_proba.shape[1]
        n_features = x.shape[1]
        H = np.zeros((n_classes * n_features, n_classes * n_features))

        for i in range(n_classes):
            for j in range(n_classes):
                if i == j:
                    W = y_proba[:, i] * (1 - y_proba[:, i])
                else:
                    W = -y_proba[:, i] * y_proba[:, j]

                H_ij = (x.T * W) @ x / x.shape[0]
                H[
                    i * n_features : (i + 1) * n_features,
                    j * n_features : (j + 1) * n_features,
                ] = H_ij
        return H
