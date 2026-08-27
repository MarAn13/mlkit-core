import random
from typing import Self

import numpy as np
from tqdm.auto import tqdm

from mlkit.base import BaseRegressor
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._typing import (
    Features,
    Gradient1D,
    PositiveFloat,
    Samples1D,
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
