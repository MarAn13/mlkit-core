from __future__ import annotations  # lazy import
from typing import Self, Any
from typing_utils import (
    Int1D,
    Int2D,
    Float1D,
    Float2D,
    Samples1D,
    Samples2D,
    Features1D,
    Features2D,
    Features,
    TargetLabels,
    TargetValues,
    ClusterLabels,
    ProjectedFeatures,
    Logits1D,
    Logits2D,
    Probs1D,
    Probs2D,
    Gradient1D,
    Gradient2D,
    VerboseLevel,
    PositiveFloat,
    NonNegativeFloat,
    PositiveInt,
    NonNegativeInt,
    MetricType,
    RandomStateType,
    VerboseType,
)

from validation import (
    Interval,
    _check_x_y,
    _check_array,
    _check_sample_weight,
    _validate_params,
)
from helpers import (
    weighted_median,
    zero_divide,
    _tsne_optimize_sigma,
    _tsne_compute_gradient_step,
    _umap_optimize_sigma,
    _umap_compute_gradient_step,
)

from collections.abc import Callable
from collections import deque

import copy

import numpy as np
import scipy
import random
from tqdm.auto import tqdm
import logging
from abc import ABC, abstractmethod
from typing import Generator, Literal
from contextlib import contextmanager
import joblib

from sklearn.model_selection import KFold

from dataclasses import dataclass
import graphviz

from metrics import (
    accuracy,
    coefficient_of_determination,
    adjusted_rand_index,
    silhouette_score,
    pairwise_distances,
)

import time

from scipy.optimize import curve_fit
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
import scipy.optimize as opt


class PrefixFilter(logging.Filter):
    def filter(self, record):
        if hasattr(record, "prefix"):
            record.prefix += " "
        else:
            # fallback prefix when it's not provided
            record.prefix = ""
        return True


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(prefix)s%(message)s",
    force=True,
)
root_logger = logging.getLogger()
for handler in root_logger.handlers:
    handler.addFilter(PrefixFilter())
logger = logging.getLogger(__name__)


@contextmanager
def scope_logger_level(
    prefix: str, verbose: VerboseLevel
) -> Generator[logging.LoggerAdapter, None, None]:
    level = logger.level
    match verbose:
        case VerboseLevel.SILENT:
            scope_level = logging.ERROR
        case VerboseLevel.INFO:
            scope_level = logging.INFO
        case VerboseLevel.DEBUG:
            scope_level = logging.DEBUG
    try:
        logger.setLevel(scope_level)
        adapter = logging.LoggerAdapter(logger, extra={"prefix": f"[{prefix}]"})
        yield adapter
    finally:
        logger.setLevel(level)


class BaseModel(ABC):
    """
    The abstract class of ML models.
    """

    def __init__(
        self,
        verbose: VerboseType,
        random_state: RandomStateType = None,
    ) -> None:
        self.verbose = VerboseLevel(verbose)
        self._rng = np.random.default_rng(random_state)
        self.is_fitted_ = False

    def score(self, x: Features, y: TargetLabels | TargetValues) -> float:
        self._check_is_fitted()
        x, y, _ = self._validate_data(x, y)
        return self._score(x, y)

    @abstractmethod
    def _score(self, x: Features, y: TargetLabels | TargetValues) -> float:
        pass

    def _check_is_fitted(self) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            if not self.is_fitted_:
                msg = "Operation was not successfull. The model is not fitted yet."
                scope_logger.error(msg)
                raise RuntimeError(msg)

    @_validate_params({"filepath": [str]})
    def save(self, filepath: str) -> None:
        """
        Save the model state.

        Args:
            filepath: absolute/relative path to the created file with '.joblib' file extension
        """
        self._check_is_fitted()
        state_dict = {k: v for k, v in self.__dict__.items()}
        if not state_dict:
            msg = "State dictionary was not initialized successfully."
            logger.error(msg)
            raise RuntimeError(msg)
        joblib.dump(state_dict, filepath, compress=3)

    @_validate_params({"filepath": [str]})
    def load(self, filepath: str) -> None:
        """
        Load the model state.

        Args:
            filepath: absolute/relative path to the existing file with '.joblib' file extension
        """
        state_dict = joblib.load(filepath)
        for attr, val in state_dict.items():
            setattr(self, attr, val)

    def _validate_data(
        self, x: Any, y: Any = None, sample_weight: Any = None, reset: bool = False
    ):
        """
        Validate input data.

        Args:
            x: features
            y: optional target data
            sample_weight: optional sample weights
            reset: whether to reset n_features or check them
        """
        if y is not None:
            x, y = _check_x_y(x, y, ensure_2d=True)

            estimator_type = getattr(self, "_estimator_type", None)
            match estimator_type:
                case None:
                    raise RuntimeError(
                        "_estimator_type variable is not defined. Check whether the correct estimator is used."
                    )
                case "regressor":
                    if not np.issubdtype(y.dtype, np.floating):
                        raise TypeError(
                            f"Regressor received discrete labels of type '{y.dtype}'. Expected floating-point."
                        )
                case "classifier" | "clusterer":
                    if not np.issubdtype(y.dtype, np.integer):
                        raise TypeError(
                            f"{estimator_type.title()} received continuous or invalid labels of type '{y.dtype}'. Expected discrete integer."
                        )
        else:
            x = _check_array(x, ensure_2d=True)

        if sample_weight is not None:
            n_samples = x.shape[0]
            sample_weight = _check_sample_weight(sample_weight, n_samples)

        n_features = x.shape[1]
        if reset:
            self.n_features_in_ = n_features
        else:
            if n_features != self.n_features_in_:
                raise ValueError(
                    f"Expected {self.n_features_in_} features, got {n_features} instead."
                )

        return x, y, sample_weight


class BaseClassifier(BaseModel):
    """
    The abstract class of ML classifiers.
    """

    _estimator_type = "classifier"

    def __init__(
        self,
        verbose: VerboseType,
        random_state: RandomStateType = None,
    ) -> None:
        super().__init__(verbose, random_state)

    @_validate_params
    def fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        self._fit(x, y, sample_weight)
        return self

    def fit_predict(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> TargetLabels:
        self.fit(x, y, sample_weight)
        return self._predict(x)

    def predict(self, x: Features) -> TargetLabels:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)
        return self._predict(x)

    @abstractmethod
    def _predict(self, x: Features) -> TargetLabels:
        pass

    def predict_proba(self, x: Features) -> Probs2D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)
        return self._predict_proba(x)

    @abstractmethod
    def _predict_proba(self, x: Features) -> Probs2D:
        pass

    def predict_log_proba(self, x: Features) -> Probs2D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)
        return self._predict_log_proba(x)

    @abstractmethod
    def _predict_log_proba(self, x: Features) -> Probs2D:
        pass

    def _score(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> float:
        """
        Compute accuracy.
        """
        y_pred = self._predict(x)
        return accuracy(y, y_pred, sample_weight)


class BaseRegressor(BaseModel):
    """
    The abstract class of ML regressors.
    """

    _estimator_type = "regressor"

    def __init__(
        self,
        verbose: VerboseType,
        random_state: RandomStateType = None,
    ) -> None:
        super().__init__(verbose, random_state)

    @_validate_params
    def fit(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        self._fit(x, y, sample_weight)
        return self

    def fit_predict(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
    ) -> TargetValues:
        self.fit(x, y, sample_weight)
        return self._predict(x)

    def predict(self, x: Features) -> TargetValues:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)
        return self._predict(x)

    @abstractmethod
    def _predict(self, x: Features) -> TargetValues:
        pass

    def _score(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
    ) -> float:
        """
        Compute the coefficient of determination (R2).
        """
        y_pred = self._predict(x)
        return coefficient_of_determination(y, y_pred, sample_weight)


class BaseClusterer(BaseModel):
    """
    The abstract class of ML clusterers.
    """

    _estimator_type = "clusterer"

    def __init__(
        self,
        verbose: VerboseType,
        random_state: RandomStateType = None,
    ) -> None:
        super().__init__(verbose, random_state)

    @_validate_params
    def fit(
        self,
        x: Features,
        y: None = None,
        sample_weight: Samples1D | None = None,
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        self._fit(x, y, sample_weight)
        return self

    def fit_predict(
        self, x: Features, y: None = None, sample_weight: Samples1D | None = None
    ) -> ClusterLabels:
        self.fit(x, y, sample_weight)
        return self._predict(x)

    def _score(
        self,
        x: Features,
        y: ClusterLabels | None = None,
        sample_weight: Samples1D | None = None,
    ) -> float:
        """
        Calculate adjusted rand index (ARI) when true cluster labels are provided.
        Calculates Silhouette Score otherwise.
        General case, may be overwritten in specific models.
        """
        y_pred = self._predict(x)
        if y is None:
            score = silhouette_score(x, y_pred)
        else:
            score = adjusted_rand_index(y, y_pred)

        return score


class BaseProjection(BaseModel):
    """
    The abstract class of ML dimensionality reduction models.
    """

    _estimator_type = "projection"

    def __init__(
        self,
        verbose: VerboseType,
        random_state: RandomStateType = None,
    ) -> None:
        super().__init__(verbose, random_state)

    @_validate_params
    def fit(self, x: Features, y: None = None) -> Self:
        x, y, _ = self._validate_data(x, y, reset=True)
        self._fit(x, y)
        return self

    def fit_transform(self, x: Features, y: None = None) -> ProjectedFeatures:
        self.fit(x, y)
        return self._transform(x)

    def transform(self, x: Features) -> ProjectedFeatures:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)
        return self._transform(x)

    def _transform(self, x: Features) -> ProjectedFeatures:
        raise NotImplementedError()

    def inverse_transform(self, x: ProjectedFeatures) -> Features:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)
        return self._inverse_transform(x)

    def _inverse_transform(self, x: ProjectedFeatures) -> Features:
        raise NotImplementedError()

    def _score(self, x: Features, y: None = None) -> float:
        raise NotImplementedError()


# ================================================================
# REGRESSION
# ================================================================


class DummyRegressor(BaseRegressor):
    """
    Dummy Regressor for baseline modeling.

    Args:
        strategy: Strategy to use to generate predictions
            'mean': always predicts the mean of the training set
            'median': always predicts the median of the training set
            'quantile': always predicts a specified quantile of the training set, provided with the quantile parameter
            'constant': always predicts a constant value that is provided by the user
        constant: The explicit constant as predicted by the 'constant' strategy. This parameter is useful only for the 'constant' strategy.
        quantile: The quantile to predict using the 'quantile' strategy. A quantile of 0.5 corresponds to the median, while 0.0 to the minimum and 1.0 to the maximum.
        verbose: Verbosity level
    """

    _parameter_constraints = {
        "strategy": ["mean", "median", "quantile", "constant"],
        "constant": [int, float, None],
        "quantile": [Interval(float, 0.0, 1.0, "both"), None],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        strategy: Literal["mean", "median", "quantile", "constant"] = "mean",
        constant: int | float | None = None,
        quantile: NonNegativeFloat | None = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ) -> None:
        super().__init__(verbose)
        # internally created
        self.constant_ = None
        self.n_features_in_ = None
        # ui
        self.strategy = strategy
        self.constant = constant
        self.quantile = quantile

    def _predict(self, x: Features) -> TargetValues:
        n_samples = x.shape[0]
        return np.full(n_samples, fill_value=self.constant_)

    @_validate_params
    def fit(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            n_samples = len(y)
            if sample_weight is None:
                sample_weight = np.ones(n_samples)

            self._fit(x, y, sample_weight)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(self, x: Features, y: TargetValues, sample_weight: Samples1D) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_features = x.shape[1]

            match self.strategy:
                case "mean":
                    self.constant_ = np.average(y, weights=sample_weight)
                case "median":
                    self.constant_ = weighted_median(y, sample_weight)
                case "quantile":
                    if self.quantile is None:
                        msg = "Strategy 'quantile' was specified but the quantile was not provided."
                        scope_logger.critical(msg)
                        raise ValueError(msg)

                    self.constant_ = np.quantile(
                        y, q=self.quantile, weights=sample_weight
                    )
                case "constant":
                    if self.constant is None:
                        msg = "Strategy 'constant' was specified but the constant was not provided."
                        scope_logger.critical(msg)
                        raise ValueError(msg)

                    self.constant_ = self.constant

            self.n_features_in_ = n_features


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


class DecisionTreeRegressor(BaseRegressor):
    """
    Decision Tree implementation according to CART tree growing algorithm.
    Interface is similar to sklearn's DecisionTreeRegressor implementation.
    Doesn't support: max_leaf_nodes, ccp_alpha, monotonic_cst.

    Args:
        criterion: function that measures the quality of a split
        splitter: the strategy used to choose the split at each node
        max_depth: maximum depth of the tree
        max_features: number of features to consider when looking for the best split
        min_samples_split: minimum number of samples required to split a node
        min_samples_leaf: minimum number of samples required to be at a leaf node
        min_weight_fraction_leaf: The minimum weighted fraction of the sum total of weights (of all the input samples) required to be at a leaf node. Samples have equal weight when sample_weight is not provided.
        min_impurity_decrease: impurity decrease criterion for node splitting
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    @dataclass(slots=True, frozen=True)
    class Split:
        impurity: float = np.inf
        feature: int | None = None
        threshold: float | None = None
        mask_child_left: np.ndarray | None = None
        mask_child_right: np.ndarray | None = None

    _parameter_constraints = {
        "criterion": ["squared_error", "absolute_error", "poisson"],
        "splitter": ["best", "random"],
        "max_depth": [Interval(int, 1, None, "left"), None],
        "max_features": ["sqrt", "log2", Features1D, None],
        "min_samples_split": [
            Interval(int, 2, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ],
        "min_samples_leaf": [
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ],
        "min_weight_fraction_leaf": [Interval(float, 0.0, 0.5, "both")],
        "min_impurity_decrease": [Interval(float, 0.0, None, "left")],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        criterion: Literal[
            "squared_error", "absolute_error", "poisson"
        ] = "squared_error",
        splitter: Literal["best", "random"] = "best",
        max_depth: PositiveInt | None = None,
        max_features: Literal["sqrt", "log2"] | Features1D | None = None,
        min_samples_split: PositiveInt | PositiveFloat = 2,
        min_samples_leaf: PositiveInt | PositiveFloat = 1,
        min_weight_fraction_leaf: NonNegativeFloat = 0.0,
        min_impurity_decrease: NonNegativeFloat = 0.0,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ):
        super().__init__(verbose, random_state)
        # internally created
        self.impurity_fn_ = None
        self.max_features_ = None
        self.feature_importances_ = None
        self.n_features_in_ = None
        self.n_node_samples = None  # samples per class (per node)
        self.weighted_n_node_samples = None
        self.value = None  # node statistic
        self.children_left = None
        self.children_right = None
        self.impurity = None
        self.feature = None
        self.threshold = None
        # ui
        self.criterion = criterion
        self.splitter = splitter
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.min_impurity_decrease = min_impurity_decrease

    def apply(self, x: Features) -> Int1D:
        """
        Return the index of the leaf that each sample is predicted as.
        """
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        x_node_id, _ = self._traverse(x)
        return x_node_id

    def decision_path(self, x: Features) -> scipy.sparse.csr_matrix:
        """
        Return the decision path in the tree.
        """
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        _, x_node_path = self._traverse(x, record_path=True)
        n_samples, n_nodes = x.shape[0], self._node_id_last + 1
        csr_row, csr_col = [], []
        for i, node_path in enumerate(x_node_path):
            csr_row += [i] * len(node_path)
            csr_col += node_path
        csr_data = np.full((len(csr_row)), 1, dtype=int)
        csr_path = scipy.sparse.csr_matrix(
            (csr_data, (csr_row, csr_col)), shape=(n_samples, n_nodes)
        )
        return csr_path

    def _predict(self, x: Features) -> TargetValues:
        x_node_id, _ = self._traverse(x)
        preds = np.array(list(map(lambda node_id: self.value[node_id], x_node_id)))
        return preds

    @_validate_params
    def fit(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            n_features = x.shape[1]
            match self.max_features:
                case None:
                    self.max_features_ = n_features
                case "sqrt":
                    self.max_features_ = np.sqrt(n_features)
                case "log2":
                    self.max_features_ = np.log2(n_features)
                case _:
                    self.max_features_ = self.max_features

            match self.criterion:
                case "squared_error":
                    self.impurity_fn_ = self._impurity_mse
                case "absolute_error":
                    self.impurity_fn_ = self._impurity_mae
                case "poisson":
                    self.impurity_fn_ = self._impurity_mpd_half

            self._fit_cart(x, y, sample_weight)
            self.is_fitted_ = True
        return self

    def _fit_cart(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None
    ) -> None:
        """
        Fit using CART algorithm.
        """
        n_features = x.shape[1]

        # reset params
        self.n_node_samples = []
        self.weighted_n_node_samples = []
        self.value = []
        self.children_left = []
        self.children_right = []
        self.impurity = []
        self.feature = []
        self.threshold = []
        self._reset_node_id()

        if sample_weight is None:
            sample_weight = np.ones(x.shape[0], dtype=np.float64)

        self._split(x, y, sample_weight, None, 0)
        # per node statistics
        self.n_node_samples = np.array(self.n_node_samples)
        self.weighted_n_node_samples = np.array(self.weighted_n_node_samples)
        self.value = np.array(self.value)
        self.children_left = np.array(self.children_left)
        self.children_right = np.array(self.children_right)
        self.impurity = np.array(self.impurity)
        self.feature = np.array(self.feature)
        self.threshold = np.array(self.threshold)

        self.n_features_in_ = n_features
        self._compute_feature_importance(n_features)

    def _split(
        self,
        x: Features,
        y: TargetValues,
        sample_weight: Samples1D,
        parent_id: NonNegativeInt | None,
        depth: NonNegativeInt,
    ) -> None:
        # identify node
        node_id = self._get_node_id()
        if parent_id is not None and self.children_left[parent_id] is None:
            self.children_left[parent_id] = node_id
        elif parent_id is not None:
            self.children_right[parent_id] = node_id

        node_samples = x.shape[0]
        node_weight = sample_weight.sum()
        value = None
        if self.criterion == "squared_error" or self.criterion == "poisson":
            value = np.average(y, weights=sample_weight)
        if self.criterion == "absolute_error":
            value = weighted_median(y, sample_weight)

        self.n_node_samples.append(node_samples)
        self.weighted_n_node_samples.append(node_weight)
        self.value.append(value)
        self.impurity.append(self.impurity_fn_(y, value, sample_weight))

        # split stopping criteria
        if node_samples < self.min_samples_split or (
            self.max_depth is not None and depth == self.max_depth
        ):
            self.feature.append(-2)
            self.threshold.append(-2)
            self.children_left.append(-1)
            self.children_right.append(-1)
            return

        # select split
        features_all = np.arange(x.shape[1])
        features_chosen = self._rng.choice(
            features_all, replace=False, size=self.max_features_
        )
        best_split = self.Split()
        for feature in features_chosen:
            x_feat = x[:, feature]

            # sort values for convenient threshold processing in the future
            sort_idx = np.argsort(x_feat)
            x_sorted = x_feat[sort_idx]
            y_sorted = y[sort_idx]
            w_sorted = sample_weight[sort_idx]

            # filter for unique values (avoid splits between identical values)
            split_mask = x_sorted[1:] != x_sorted[:-1]
            if not split_mask.any():
                continue

            thresholds = (x_sorted[1:] + x_sorted[:-1]) / 2.0

            match self.splitter:
                case "best":
                    condition_mask = split_mask
                case "random":
                    min_val, max_val = x_feat.min(), x_feat.max()
                    if min_val == max_val:
                        continue

                    rand_val = self._rng.uniform(min_val, max_val, size=1)[0]
                    # threshold position
                    pos = np.searchsorted(x_sorted, rand_val)
                    if pos == 0 or pos == len(x_sorted):
                        continue

                    # get the threshold position
                    # discard if not unique
                    condition_mask = (
                        np.arange(len(x_sorted) - 1) == (pos - 1)
                    ) & split_mask
                    if not condition_mask.any():
                        continue

            # pre-compute left/right samples/weights for a possible split
            cum_samples_l = np.arange(1, len(x_sorted))
            cum_samples_r = len(x_sorted) - cum_samples_l
            cum_weight = np.cumsum(w_sorted)
            cum_weight_l = cum_weight[:-1]
            cum_weight_r = node_weight - cum_weight_l

            # filter based on stopping criteria
            final_splits_mask = (
                condition_mask
                & (cum_samples_l >= self.min_samples_leaf)
                & (cum_samples_r >= self.min_samples_leaf)
                & (
                    cum_weight_l / self.weighted_n_node_samples[0]
                    >= self.min_weight_fraction_leaf
                )
                & (
                    cum_weight_r / self.weighted_n_node_samples[0]
                    >= self.min_weight_fraction_leaf
                )
            )

            if not np.any(final_splits_mask):
                continue

            w_l = cum_weight_l[final_splits_mask]
            w_r = cum_weight_r[final_splits_mask]

            all_indices = np.arange(len(x_sorted) - 1)
            match self.criterion:
                case "squared_error" | "poisson":
                    # equivalent to weighted average
                    cum_y_w = np.cumsum(y_sorted * w_sorted)
                    y_w_l = cum_y_w[:-1][final_splits_mask]
                    y_w_r = cum_y_w[-1] - y_w_l

                    avg_w_l = y_w_l / w_l
                    avg_w_r = y_w_r / w_r

                    # maximization of gain is proportional to
                    # minimization of MSE impurity
                    gain = w_l * (avg_w_l**2) + w_r * (avg_w_r**2)
                    best_idx = np.argmax(gain)

                    best_val_l = avg_w_l[best_idx]
                    best_val_r = avg_w_r[best_idx]
                case "absolute_error":
                    valid_indices = all_indices[final_splits_mask]

                    best_mae_impurity = np.inf
                    best_idx = 0
                    best_val_l, best_val_r = 0.0, 0.0

                    for i, idx in enumerate(valid_indices):
                        # simulate the split
                        y_l, w_l_slice = y_sorted[: idx + 1], w_sorted[: idx + 1]
                        y_r, w_r_slice = y_sorted[idx + 1 :], w_sorted[idx + 1 :]

                        val_l = weighted_median(y_l, w_l_slice)
                        val_r = weighted_median(y_r, w_r_slice)

                        samples_children = [len(y_l), len(y_r)]
                        mae_impurity = self._get_impurity(
                            samples_children,
                            [y_l, y_r],
                            [w_l_slice, w_r_slice],
                            np.array([val_l, val_r]),
                        )

                        if mae_impurity < best_mae_impurity:
                            best_mae_impurity = mae_impurity
                            best_idx = i
                            best_val_l, best_val_r = val_l, val_r

            # process the best split selected
            best_global_idx = all_indices[final_splits_mask][best_idx]
            best_threshold = thresholds[best_global_idx]

            mask_child_l = x_feat <= best_threshold
            mask_child_r = ~mask_child_l

            samples_children = np.array([mask_child_l.sum(), mask_child_r.sum()])
            value_children = np.array([best_val_l, best_val_r])

            split_impurity = self._get_impurity(
                samples_children,
                [y[mask_child_l], y[mask_child_r]],
                [sample_weight[mask_child_l], sample_weight[mask_child_r]],
                value_children,
            )

            weighted_impurity_decrease = (self.impurity[node_id] - split_impurity) * (
                node_weight / self.weighted_n_node_samples[0]
            )

            if weighted_impurity_decrease < self.min_impurity_decrease:
                continue

            if split_impurity < best_split.impurity:
                best_split = self.Split(
                    split_impurity, feature, best_threshold, mask_child_l, mask_child_r
                )

        # check if any split was produced
        if best_split.impurity == np.inf:
            self.feature.append(-2)
            self.threshold.append(-2)
            self.children_left.append(-1)
            self.children_right.append(-1)
            return

        self.feature.append(best_split.feature)
        self.threshold.append(best_split.threshold)
        mask_child_l, mask_child_r = (
            best_split.mask_child_left,
            best_split.mask_child_right,
        )
        # artificially expand arrays (will be populated later)
        self.children_left.append(None)
        self.children_right.append(None)

        self._split(
            x[mask_child_l],
            y[mask_child_l],
            sample_weight[mask_child_l],
            node_id,
            depth + 1,
        )
        self._split(
            x[mask_child_r],
            y[mask_child_r],
            sample_weight[mask_child_r],
            node_id,
            depth + 1,
        )

    def _traverse(
        self, x: Features, record_path: bool = False
    ) -> tuple[Int1D, list[list[int]]]:
        """
        Returns resulting node_id for each sample by traversing the tree.
        Iterative approach is used to avoid recursion depth limit on big trees.

        Args:
            x: features
            record_path: whether to record node path
        """
        n_samples = x.shape[0]
        x_node_id = np.full((n_samples), -1, dtype=int)
        x_node_path = [[] for _ in range(n_samples)]

        stack = [(0, np.arange(n_samples, dtype=int))]  # node_id mask_indices
        while len(stack) > 0:
            node_id, indices = stack.pop()
            if record_path:
                for index in indices:
                    x_node_path[index].append(node_id)
            feature = self.feature[node_id]
            threshold = self.threshold[node_id]
            child_left = self.children_left[node_id]
            child_right = self.children_right[node_id]
            # leaf node
            if child_left == child_right:
                x_node_id[indices] = node_id
                continue

            mask_child_l = x[indices, feature] <= threshold
            mask_child_r = ~mask_child_l
            # reverse order because of stack
            stack.append((child_right, indices[mask_child_r]))
            stack.append((child_left, indices[mask_child_l]))

        return x_node_id, x_node_path

    def _compute_feature_importance(self, n_features: NonNegativeInt) -> None:
        importances = np.zeros(n_features, dtype=np.float64)

        total_weight = self.weighted_n_node_samples[0]
        # iterate over all nodes
        for node_id, feature in enumerate(self.feature):
            # skip leaves
            if feature < 0:
                continue

            left_child = self.children_left[node_id]
            right_child = self.children_right[node_id]

            node_weight = self.weighted_n_node_samples[node_id]
            parent_impurity = self.impurity[node_id]

            left_weight = self.weighted_n_node_samples[left_child]
            left_impurity = self.impurity[left_child]

            right_weight = self.weighted_n_node_samples[right_child]
            right_impurity = self.impurity[right_child]

            # reconstruct the node's split impurity
            split_impurity = (
                left_weight * left_impurity + right_weight * right_impurity
            ) / node_weight

            weighted_impurity_decrease = (parent_impurity - split_impurity) * (
                node_weight / total_weight
            )

            importances[feature] += weighted_impurity_decrease

        # normalize
        total_importances = importances.sum()
        if total_importances > 0.0:
            importances /= total_importances

        self.feature_importances_ = importances

    def _impurity_mse(
        self, y: TargetValues, y_mean: np.floating, sample_weight: Samples1D
    ) -> np.floating:
        """
        Computes MSE.
        """
        sq_error = (y - y_mean) ** 2
        impurity = (sample_weight * sq_error).sum() / sample_weight.sum()
        return impurity

    def _impurity_mae(
        self, y: TargetValues, y_median: np.floating, sample_weight: Samples1D
    ) -> np.floating:
        """
        Computes MAE.
        """
        abs_error = np.abs(y - y_median)
        impurity = (sample_weight * abs_error).sum() / sample_weight.sum()
        return impurity

    def _impurity_mpd_half(
        self, y: TargetValues, y_mean: np.floating, sample_weight: Samples1D
    ) -> np.floating:
        """
        Computes mean Poisson deviance (half of it, i.e. / 2).
        """
        error_scale = zero_divide(y, y_mean, fill_val=1e-15)
        # to avoid log(0)
        error_scale = np.clip(error_scale, min=1e-15, max=None)
        mpd_error = y * np.log(error_scale) + y_mean - y
        return (sample_weight * mpd_error).sum() / sample_weight.sum()

    def _get_impurity(
        self,
        samples: Float1D,
        y: TargetValues,
        sample_weight: Samples1D,
        value: Float1D,
    ) -> np.floating:
        """
        Computes weighted (by cardinality) impurity of children.

        Args:
            samples: samples in children nodes; shape (2)
            y: target
            sample_weight: children samples weights
            value: predictive marker of the metric (mean, median); shape (2)
        """
        samples_per_child = samples
        impurity_per_child = np.array(
            [
                self.impurity_fn_(y_child, value_child, weights_child)
                for y_child, value_child, weights_child in zip(y, value, sample_weight)
            ]
        )
        impurity = (
            samples_per_child * impurity_per_child
        ).sum() / samples_per_child.sum()
        return impurity

    def _get_node_id(self) -> NonNegativeInt:
        """
        Returns a unique node id.
        """
        self._node_id_last += 1
        return self._node_id_last

    def _reset_node_id(self) -> None:
        """
        Resets the node id counter.
        """
        self._node_id_last = -1

    @_validate_params({"precision": [Interval(int, 1, None, "left")]})
    def get_tree_view(self, precision: PositiveInt = 3) -> graphviz.Digraph:
        """
        Plots the tree structure onto a graph using graphviz.
        """
        self._check_is_fitted()

        graph = graphviz.Digraph()
        graph.attr(size="8,6", margin="0.5")
        # node coloring
        value_unique = np.unique(self.value)
        class_color_cmap = plt.get_cmap("Oranges")
        class_color_index = np.linspace(0, 255, value_unique.size, dtype=np.int64)
        map_id_color = np.array(
            [np.where(np.array(value_unique) == value)[0][0] for value in self.value],
            dtype=int,
        )
        class_color = [
            class_color_cmap(class_color_index[i])[:3]
            for i in range(class_color_index.size)
        ]
        class_color = (np.array(class_color) * 255).astype(int)
        impurity_fn_name = self.criterion

        stack = [(0, None)]  # node_id parent_id
        while len(stack) > 0:
            node_id, parent_id = stack.pop()
            feature = self.feature[node_id]
            threshold = np.round(self.threshold[node_id], decimals=precision)
            impurity = np.round(self.impurity[node_id], decimals=precision)
            samples = self.n_node_samples[node_id]
            value = np.round(self.value[node_id], decimals=precision)
            child_l = self.children_left[node_id]
            child_r = self.children_right[node_id]
            node_desc = f"node #{node_id}"
            # not leaf node
            if child_l != child_r:
                node_desc += f"\nx[{feature}] <= {threshold}"
            node_desc += f"\n{impurity_fn_name} = {impurity}\nsamples = {samples}\nvalue = {value}"
            # set node coloring according to the prevailing class
            main_class_index = map_id_color[node_id]
            node_color_rgba = np.append(class_color[main_class_index], 255)
            node_fillcolor = f"#{node_color_rgba[0]:02x}{node_color_rgba[1]:02x}{node_color_rgba[2]:02x}{node_color_rgba[3]:02x}"
            graph.node(
                str(node_id),
                node_desc,
                shape="rectangle",
                style="filled",
                fillcolor=node_fillcolor,
            )
            if parent_id is not None:
                if parent_id == 0:
                    label = "True" if node_id == 1 else "False"
                    graph.edge(str(parent_id), str(node_id), label=label)
                else:
                    graph.edge(str(parent_id), str(node_id))
            if child_l != child_r:
                # reverse order because it's a stack
                stack.append((child_r, node_id))
                stack.append((child_l, node_id))

        return graph


class BaggingRegressor(BaseRegressor):
    """
    Bagging wrapper around regressors.

    Args:
        estimator: base estimator to fit on random subsets of the data
        n_estimators: the number of base estimators in the ensemble
        max_samples: the number of samples to draw from x to train each base estimator
        max_features: the number of features to draw from x to train each base estimator
        bootstrap: whether to use bootstrap on samples or not
        bootstrap_features: whether to use bootstrap on features or not
        oob_score: whether to use OOB samples to estimate generalization error or not
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    _parameter_constraints = {
        "estimator": [BaseRegressor, None],
        "n_estimators": [Interval(int, 1, None, "left")],
        "max_samples": [
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
            None,
        ],
        "max_features": [
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ],
        "bootstrap": [bool],
        "bootstrap_features": [bool],
        "oob_score": [bool],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        estimator: BaseRegressor | None = None,
        n_estimators: PositiveInt = 10,
        max_samples: PositiveInt | PositiveFloat | None = None,
        max_features: PositiveInt | PositiveFloat = 1.0,
        bootstrap: bool = True,
        bootstrap_features: bool = False,
        oob_score: bool = False,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose, random_state)
        # internally created
        self.estimator_ = None
        self.estimators_ = None
        self.estimators_samples_ = None
        self.estimators_features_ = None
        self.oob_score_ = None
        # ui
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.bootstrap_features = bootstrap_features
        self.oob_score = oob_score

    def _predict(self, x: Features) -> TargetLabels:
        preds = self._estimator_predict(x)
        preds = preds.T
        preds = preds.mean(axis=1)
        return preds

    def _estimator_predict(
        self, x: Features, estimator_indices: list[NonNegativeInt] | None = None
    ) -> np.ndarray:
        """
        Wrapper method for general estimator prediction.
        Applicable for both oob_score and typical estimation.
        """
        n_samples = x.shape[0]
        if estimator_indices is None:
            estimator_indices = np.arange(len(self.estimators_))
        estimators = [self.estimators_[index] for index in estimator_indices]
        features = [self.estimators_features_[index] for index in estimator_indices]

        n_estimators = len(estimators)
        result = np.zeros((n_estimators, n_samples))
        for i, [estimator, feature_indices] in enumerate(zip(estimators, features)):
            result[i] = estimator.predict(x[:, feature_indices])
        return result

    @_validate_params
    def fit(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            if self.estimator is None:
                self.estimator_ = DecisionTreeRegressor(verbose=self.verbose)
            else:
                self.estimator_ = self.estimator

            self._fit(x, y, sample_weight)
            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")
        return self

    def _fit(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None
    ) -> None:
        n_samples, n_features = x.shape

        match self.max_samples:
            case None:
                max_samples = n_samples
            case int():
                max_samples = self.max_samples
            case float():
                max_samples = max(1, int(n_samples * self.max_samples))

        match self.max_features:
            case int():
                max_features = self.max_features
            case float():
                max_features = max(1, int(n_features * self.max_features))

        self.estimators_ = []
        self.estimators_samples_, self.estimators_features_ = [], []
        samples_indices = np.arange(n_samples)
        feature_indices = np.arange(n_features)
        pbar = tqdm(
            desc="Training regressors...",
            total=self.n_estimators,
            disable=self.verbose == VerboseLevel.SILENT,
        )
        for _ in range(self.n_estimators):
            estimator = copy.deepcopy(self.estimator_)
            _samples_indices = self._rng.choice(
                samples_indices, replace=self.bootstrap, size=max_samples
            )
            _feature_indices = self._rng.choice(
                feature_indices, replace=self.bootstrap_features, size=max_features
            )
            _x = x[_samples_indices][:, _feature_indices]
            _y = y[_samples_indices]
            _weights = None
            if sample_weight is not None:
                _weights = sample_weight[_samples_indices]
            estimator.fit(_x, _y, _weights)
            self.estimators_.append(estimator)
            self.estimators_samples_.append(_samples_indices)
            self.estimators_features_.append(_feature_indices)
            pbar.update(1)
        pbar.close()

        if self.oob_score:
            self.oob_score_ = self._get_oob_score(x, y)

    def _get_oob_score(self, x: Features, y: TargetValues) -> float:
        common_indices = set(self.estimators_samples_[0])
        for indices in self.estimators_samples_[1:]:
            common_indices.intersection_update(indices)
            if not common_indices:
                return np.nan
        common_indices = np.sort(list(common_indices))

        n_samples = x.shape[0]
        indices_oob = np.arange(n_samples)
        indices_oob = indices_oob[~np.isin(indices_oob, common_indices)]
        preds = [[] for _ in range(n_samples)]
        for i, samples in enumerate(self.estimators_samples_):
            mask_oob = ~np.isin(indices_oob, samples)
            if mask_oob.any():
                indices = indices_oob[mask_oob]
                _preds = self._estimator_predict(x[indices], [i])
                _preds = _preds.squeeze()
                for j in range(indices.size):
                    index = indices[j]
                    preds[index].append(_preds[j])

        preds_oob = np.zeros((indices_oob.size), dtype=int)
        index = 0
        for pred in preds:
            if len(pred) != 0:
                preds_oob[index] = np.mean(pred)
                index += 1

        oob_score = coefficient_of_determination(y[indices_oob], preds_oob)
        return oob_score


class AdaBoostRegressor(BaseRegressor):
    """
    AdaBoost regressor implementation according to Drucker's paper
    https://www.researchgate.net/publication/2424244_Improving_Regressors_Using_Boosting_Techniques.
    Interface is similar to sklearn's AdaBoostRegressor implementation.

    Args:
        estimator: the base estimator from which the boosted ensemble is built. If None, then the base estimator is DecisionTreeRegressor initialized with max_depth=3
        n_estimators the maximum number of estimators at which boosting is terminated
        learning_rate: weight applied to each regressor at each boosting iteration
        loss: the loss function to use when updating the weights after each boosting iteration
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    _parameter_constraints = {
        "estimator": [BaseRegressor, None],
        "n_estimators": [Interval(int, 1, None, "left")],
        "learning_rate": [
            Interval(float, 0.0, None, "neither"),
        ],
        "loss": ["linear", "square", "exponential"],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        estimator: BaseRegressor | None = None,
        n_estimators: PositiveInt = 50,
        learning_rate: PositiveFloat = 1.0,
        loss: Literal["linear", "square", "exponential"] = "linear",
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose, random_state)
        # internally created
        self.estimator_ = None
        self.estimators_ = None
        self.n_estimators_ = None  # fitted n_estimators
        self.estimator_weights_ = None
        self.estimator_errors_ = None  # loss
        self._loss_fn = None
        # ui
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.loss = loss

    def _predict(self, x: Features) -> TargetValues:
        n_samples = x.shape[0]

        # get estimators predictions
        preds_est = np.zeros((n_samples, self.n_estimators_), dtype=np.float64)
        for i, estimator in enumerate(self.estimators_):
            preds_est[:, i] = estimator.predict(x)

        # get predictions based on "weighted median" rule
        preds = weighted_median(preds_est, self.estimator_weights_, axis=1)
        return preds

    def _loss_linear(self, y, y_pred):
        residual_abs = np.abs(y_pred - y)
        D = residual_abs.max()
        loss = np.abs(y_pred - y) / D
        return loss

    def _loss_square(self, y, y_pred):
        residual_abs = np.abs(y_pred - y)
        D = residual_abs.max()
        loss = np.abs(y_pred - y) ** 2 / D**2
        return loss

    def _loss_exp(self, y, y_pred):
        residual_abs = np.abs(y_pred - y)
        D = residual_abs.max()
        loss = 1 - np.exp(-np.abs(y_pred - y) / D)
        return loss

    @_validate_params
    def fit(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            if self.estimator is None:
                self.estimator_ = DecisionTreeRegressor(
                    max_depth=3, random_state=self._rng, verbose=self.verbose
                )
            else:
                self.estimator_ = self.estimator

            match self.loss:
                case "linear":
                    self._loss_fn = self._loss_linear
                case "square":
                    self._loss_fn = self._loss_square
                case "exponential":
                    self._loss_fn = self._loss_exp
                case _:
                    raise ValueError(
                        f"loss: Expected 'linear', 'square' or 'exponential', got {self.loss} instead."
                    )

            self._fit_r2(x, y, sample_weight)
            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")
        return self

    def _fit_r2(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None
    ) -> None:
        n_samples = x.shape[0]
        self.estimators_ = []
        self.estimator_weights_ = np.zeros((self.n_estimators))
        self.estimator_errors_ = np.ones((self.n_estimators))

        indices = np.arange(n_samples)

        if sample_weight is None:
            sample_weight = np.full((n_samples), 1.0 / n_samples)
        else:
            sample_weight /= sample_weight.sum()

        pbar = tqdm(
            desc="Training regressors...",
            total=self.n_estimators,
            disable=self.verbose == VerboseLevel.SILENT,
        )
        self.n_estimators_ = 0
        for i in range(self.n_estimators):
            # samples to train weak learner
            _indices = self._rng.choice(
                indices, replace=True, p=sample_weight, size=n_samples
            )
            _x, _y = x[_indices], y[_indices]
            _weights = sample_weight[_indices]
            estimator = copy.deepcopy(self.estimator_)
            estimator.fit(_x, _y, _weights)

            preds = estimator.predict(x)
            loss = self._loss_fn(y, preds)
            loss_mean = (loss * sample_weight).sum()
            loss_mean = np.clip(loss_mean, 1e-15, 1 - 1e-15)
            if loss_mean >= 0.5:
                self.estimator_weights_ = self.estimator_weights_[: self.n_estimators_]
                self.estimator_errors_ = self.estimator_errors_[: self.n_estimators_]
                with scope_logger_level(
                    self.__class__.__name__, self.verbose
                ) as scope_logger:
                    msg = f"Boosting is terminated... Weak learner is not better than random (loss): {loss_mean:.2f} >= 0.5"
                    scope_logger.warning(msg)
                break

            betas = loss_mean / (1 - loss_mean)
            weights = self.learning_rate * np.log(1 / betas)
            sample_weight *= betas ** (1 - loss)
            sample_weight /= sample_weight.sum()

            self.estimators_.append(estimator)
            self.estimator_errors_[i] = loss_mean
            self.estimator_weights_[i] = weights
            self.n_estimators_ += 1
            pbar.update(1)
        pbar.close()


class GradientBoostingRegressor(BaseRegressor):
    """
    Gradient Boosting Regressor implementation.

    UI is similar to sklern's. Doesn't support: max_leaf_nodes, ccp_alpha.

    Args:
        loss: Loss function to be optimized.
            'squared_error' refers to the squared error for regression.
            'absolute_error' refers to the absolute error of regression and is a robust loss function.
            'huber' is a combination of the two.
        learning_rate: Learning rate shrinks the contribution of each tree by learning_rate. There is a trade-off between learning_rate and n_estimators. Values must be in the range [0.0, inf).
        n_estimators: The number of boosting stages to perform. Gradient boosting is fairly robust to over-fitting so a large number usually results in better performance. Values must be in the range [1, inf).
        subsample: The fraction of samples to be used for fitting the individual base learners. If smaller than 1.0 this results in Stochastic Gradient Boosting. subsample interacts with the parameter n_estimators. Choosing subsample < 1.0 leads to a reduction of variance and an increase in bias. Values must be in the range (0.0, 1.0].
        min_samples_split: The minimum number of samples required to split an internal node.
        min_samples_leaf: The minimum number of samples required to be at a leaf node.
        min_weight_fraction_leaf: The minimum weighted fraction of the sum total of weights (of all the input samples) required to be at a leaf node. Samples have equal weight when sample_weight is not provided. Values must be in the range [0.0, 0.5].
        max_depth: Maximum depth of the individual regression estimators. The maximum depth limits the number of nodes in the tree. Tune this parameter for best performance; the best value depends on the interaction of the input variables. If None, then nodes are expanded until all leaves are pure or until all leaves contain less than min_samples_split samples.
        min_impurity_decrease: A node will be split if this split induces a decrease of the impurity greater than or equal to this value. Values must be in the range [0.0, inf).
        init: An estimator object that is used to compute the initial predictions. init has to provide fit and predict. If 'zero', the initial raw predictions are set to zero. By default a DummyRegressor is used, predicting either the average target value (for loss='squared_error'), or a quantile for the other losses.
        max_features: The number of features to consider when looking for the best split.
            If int, values must be in the range [1, inf).
            If float, values must be in the range (0.0, 1.0] and the features considered at each split will be max(1, int(max_features * n_features_in_)).
            If 'sqrt', then max_features=sqrt(n_features).
            If 'log2', then max_features=log2(n_features).
            If None, then max_features=n_features.
        alpha: The alpha-quantile of the huber loss function. Only if loss='huber'. Values must be in the range (0.0, 1.0).
        warm_start: When set to True, reuse the solution of the previous call to fit and add more estimators to the ensemble, otherwise, just erase the previous solution.
        validation_fraction: The proportion of training data to set aside as validation set for early stopping. Values must be in the range (0.0, 1.0). Only used if n_iter_no_change is set to an integer.
        n_iter_no_change: n_iter_no_change is used to decide if early stopping will be used to terminate training when validation score is not improving. By default it is set to None to disable early stopping. If set to a number, it will set aside validation_fraction size of the training data as validation and terminate training when validation score is not improving in all of the previous n_iter_no_change numbers of iterations. Values must be in the range [1, inf).
        tol: Tolerance for the early stopping. When the loss is not improving by at least tol for n_iter_no_change iterations (if set to a number), the training stops. Values must be in the range [0.0, inf).
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    _parameter_constraints = {
        "loss": ["squared_error", "absolute_error", "huber"],
        "learning_rate": [
            Interval(float, 0.0, None, "neither"),
        ],
        "n_estimators": [Interval(int, 1, None, "left")],
        "subsample": [Interval(float, 0.0, 1.0, "right")],
        "min_samples_split": [
            Interval(int, 2, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ],
        "min_samples_leaf": [
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ],
        "min_weight_fraction_leaf": [Interval(float, 0.0, 0.5, "both")],
        "max_depth": [Interval(int, 1, None, "left"), None],
        "min_impurity_decrease": [Interval(float, 0.0, None, "left")],
        "init": [BaseRegressor, "zero", None],
        "max_features": [
            "sqrt",
            "log2",
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
            None,
        ],
        "alpha": [Interval(float, 0.0, 1.0, "neither")],
        "warm_start": [bool],
        "validation_fraction": [Interval(float, 0.0, 1.0, "neither")],
        "n_iter_no_change": [Interval(int, 1, None, "left"), None],
        "tol": [Interval(float, 0.0, None, "left")],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        loss: Literal["squared_error", "absolute_error", "huber"] = "squared_error",
        learning_rate: PositiveFloat = 0.1,
        n_estimators: PositiveInt = 100,
        subsample: PositiveFloat = 1.0,
        min_samples_split: PositiveInt | PositiveFloat = 2,
        min_samples_leaf: PositiveInt | PositiveFloat = 1,
        min_weight_fraction_leaf: NonNegativeFloat = 0.0,
        max_depth: PositiveInt | None = 3,
        min_impurity_decrease: NonNegativeFloat = 0.0,
        init: BaseRegressor | Literal["zero"] | None = None,
        max_features: Literal["sqrt", "log2"]
        | PositiveInt
        | PositiveFloat
        | None = None,
        alpha: PositiveFloat = 0.9,
        warm_start: bool = False,
        validation_fraction: PositiveFloat = 0.1,
        n_iter_no_change: PositiveInt | None = None,
        tol: NonNegativeFloat = 1e-4,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose, random_state)
        # internally created
        self.loss_fn_ = None
        self.grad_fn_ = None
        self.gamma_fn_ = None
        self.n_estimators_ = None
        self.n_trees_per_iteration_ = None
        self.feature_importances_ = None
        self.oob_improvement_ = None
        self.oob_scores_ = None
        self.oob_score_ = None
        self.train_score_ = None
        self.init_ = None
        self.estimators_ = None
        self.n_features_in_ = None
        self.max_features_ = None
        self.train_indices_ = None
        self.val_indices_ = None
        # ui
        self.loss = loss
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_depth = max_depth
        self.min_impurity_decrease = min_impurity_decrease
        self.init = init
        self.max_features = max_features
        self.alpha = alpha
        self.warm_start = warm_start
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol

    def apply(self, x: Features) -> Int2D:
        """
        Return the index of the leaf that each sample is predicted as.
        Applies to the ensemble of trees.

        Returns:
            Node ids; shape (n_samples, n_estimators)
        """
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        n_samples = x.shape[0]
        x_node_ids = np.zeros((n_samples, self.n_estimators_), dtype=np.int64)
        for i in range(self.n_estimators_):
            x_node_id = self.estimators_[i].apply(x)
            x_node_ids[:, i] = x_node_id
        return x_node_ids

    def _predict(self, x: Features) -> TargetValues:
        preds = self.init_.predict(x)
        for i in range(self.n_estimators_):
            preds += self.learning_rate * self.estimators_[i].predict(x)
        return preds

    @_validate_params
    def fit(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            if sample_weight is None:
                sample_weight = np.ones(x.shape[0], dtype=np.float64)

            match self.loss:
                case "squared_error":
                    self.loss_fn_ = self._loss_squared_error
                    self.grad_fn_ = self._grad_squared_error
                    self.gamma_fn_ = self._gamma_squared_error
                case "absolute_error":
                    self.loss_fn_ = self._loss_absolute_error
                    self.grad_fn_ = self._grad_absolute_error
                    self.gamma_fn_ = self._gamma_absolute_error
                case "huber":
                    self.loss_fn_ = self._loss_huber
                    self.grad_fn_ = self._grad_huber
                    self.gamma_fn_ = self._gamma_huber

            match self.init:
                case None:
                    if self.loss == "squared_error":
                        strategy = "mean"
                    else:
                        strategy = "quantile"
                    self.init_ = DummyRegressor(
                        strategy, quantile=0.5, verbose=VerboseLevel.SILENT
                    )
                case "zero":
                    self.init_ = DummyRegressor(
                        strategy="constant", constant=0.0, verbose=VerboseLevel.SILENT
                    )
                case BaseRegressor():
                    self.init_ = self.init

            if self.warm_start:
                if self.n_estimators_ is None:
                    msg = "The number of currently fitted estimators is zero. Fit the ensemble before running with 'warm_start'."
                    scope_logger.critical(msg)
                    raise ValueError(msg)
                if self.n_estimators_ > self.n_estimators:
                    msg = "The number of currently fitted estimators exceeds the specified number of estimators."
                    scope_logger.critical(msg)
                    raise ValueError(msg)

            self._fit(x, y, sample_weight)
            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")
        return self

    def _fit(self, x: Features, y: TargetValues, sample_weight: Samples1D) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_samples, n_features = x.shape

            if not self.warm_start:
                self.estimators_ = []
                if self.n_iter_no_change is not None:
                    val_n_samples = int(self.validation_fraction * n_samples)
                    train_n_samples = n_samples - val_n_samples
                    indices = np.arange(n_samples)
                    self._rng.shuffle(indices)
                    self.val_indices_ = indices[:val_n_samples]
                    self.train_indices_ = indices[val_n_samples:]
                else:
                    train_n_samples = n_samples
                    self.train_indices_ = np.arange(n_samples)
            else:
                if self.n_iter_no_change is not None:
                    train_n_samples = len(self.train_indices_)
                else:
                    train_n_samples = n_samples

            train_indices = self.train_indices_
            val_indices = (
                self.val_indices_ if self.n_iter_no_change is not None else None
            )

            if self.warm_start:
                y_pred = self._predict(x[train_indices])
                if self.n_iter_no_change is not None:
                    y_pred_val = self._predict(x[val_indices])
                    self.oob_scores_ = (
                        self.oob_scores_.tolist() if self.oob_scores_ else []
                    )
                    self.oob_improvement_ = (
                        self.oob_improvement_.tolist() if self.oob_improvement_ else []
                    )
                self.train_score_ = self.train_score_.tolist()
            else:
                y_pred = self.init_.fit_predict(
                    x[train_indices], y[train_indices], sample_weight[train_indices]
                )
                if self.n_iter_no_change is not None:
                    y_pred_val = self.init_.predict(x[val_indices])
                self.oob_scores_ = []
                self.oob_improvement_ = []
                self.n_estimators_ = 0
                self.train_score_ = []

            if self.n_iter_no_change is not None:
                best_cost = self.loss_fn_(y[val_indices], y_pred_val)
            else:
                best_cost = np.inf

            n_iter_no_change = 0

            pbar = tqdm(
                desc="Training regressors...",
                total=self.n_estimators,
                mininterval=0.5,
                disable=self.verbose == VerboseLevel.SILENT,
            )

            start_idx = self.n_estimators_
            for _ in range(start_idx, self.n_estimators):
                if self.subsample < 1.0:
                    cur_n_samples = int(self.subsample * train_n_samples)
                    positions = np.arange(train_n_samples)
                    self._rng.shuffle(positions)

                    cur_pos = positions[:cur_n_samples]
                    oob_pos = positions[cur_n_samples:]
                    cur_indices = train_indices[cur_pos]
                    oob_indices = train_indices[oob_pos]
                else:
                    cur_pos = np.arange(train_n_samples)
                    cur_indices = train_indices
                    oob_pos = None
                    oob_indices = None

                _x, _y, _weight, _y_pred = (
                    x[cur_indices],
                    y[cur_indices],
                    sample_weight[cur_indices],
                    y_pred[cur_pos],
                )
                r = -self.grad_fn_(_y, _y_pred)
                weak_ = DecisionTreeRegressor(
                    min_samples_leaf=self.min_samples_leaf,
                    min_samples_split=self.min_samples_split,
                    min_weight_fraction_leaf=self.min_weight_fraction_leaf,
                    max_depth=self.max_depth,
                    min_impurity_decrease=self.min_impurity_decrease,
                    max_features=self.max_features,
                    verbose=VerboseLevel.SILENT,
                )
                weak_.fit(_x, r, sample_weight=_weight)
                node_ids = weak_.apply(_x)
                unique_ids = np.unique(node_ids)

                for node_id in unique_ids:
                    mask = node_ids == node_id
                    weak_.value[node_id] = self.gamma_fn_(
                        _y[mask], _y_pred[mask], _weight[mask]
                    )

                # OOB
                if oob_pos is not None:
                    cost_oob_before = self.loss_fn_(y[oob_indices], y_pred[oob_pos])
                    weak_oob_pred = weak_.predict(x[oob_indices])
                    cost_oob_after = self.loss_fn_(
                        y[oob_indices],
                        y_pred[oob_pos] + self.learning_rate * weak_oob_pred,
                    )

                    self.oob_scores_.append(cost_oob_after)
                    self.oob_improvement_.append(cost_oob_before - cost_oob_after)

                y_pred += self.learning_rate * weak_.predict(x[train_indices])

                self.estimators_.append(weak_)
                self.n_estimators_ += 1
                pbar.update(1)

                self.train_score_.append(self.loss_fn_(y[train_indices], y_pred))

                # stopping criterion
                if self.n_iter_no_change is not None:
                    y_pred_val += self.learning_rate * weak_.predict(x[val_indices])
                    cost = self.loss_fn_(y[val_indices], y_pred_val)

                    if best_cost - cost > self.tol:
                        best_cost = cost
                        n_iter_no_change = 0
                    else:
                        n_iter_no_change += 1

                    if n_iter_no_change == self.n_iter_no_change:
                        msg = f"Stopping criterion reached. Loss failed to improve for {self.n_iter_no_change} iterations. Stopping the training..."
                        scope_logger.warning(msg)
                        break

            pbar.close()

            self.n_features_in_ = n_features
            if self.estimators_:
                self.max_features_ = self.estimators_[-1].max_features_

            self.train_score_ = np.array(self.train_score_)
            if self.subsample < 1.0:
                self.oob_scores_ = np.array(self.oob_scores_)
                self.oob_improvement_ = np.array(self.oob_improvement_)
                self.oob_score_ = self.oob_improvement_[-1]

            self.feature_importances_ = np.zeros(n_features)
            if self.estimators_:
                for weak in self.estimators_:
                    self.feature_importances_ += weak.feature_importances_

                total_importance = self.feature_importances_.sum()
                if total_importance > 0.0:
                    self.feature_importances_ /= total_importance

    def _loss_squared_error(self, y: TargetValues, y_pred: TargetValues) -> float:
        return ((y - y_pred) ** 2).mean()

    def _loss_absolute_error(self, y: TargetValues, y_pred: TargetValues) -> float:
        return np.abs(y - y_pred).mean()

    def _loss_huber(self, y: TargetValues, y_pred: TargetValues) -> float:
        a = y - y_pred
        mask = np.abs(a) <= self.alpha
        loss = np.full_like(y, fill_value=np.inf)
        loss[mask] = 0.5 * a[mask] ** 2
        loss[~mask] = self.alpha * (np.abs(a[~mask]) - 0.5 * self.alpha)
        return loss.mean()

    def _grad_squared_error(self, y: TargetValues, y_pred: TargetValues) -> Gradient1D:
        return y_pred - y

    def _grad_absolute_error(self, y: TargetValues, y_pred: TargetValues) -> Gradient1D:
        return np.sign(y_pred - y)

    def _grad_huber(self, y: TargetValues, y_pred: TargetValues) -> Gradient1D:
        a = y - y_pred
        mask = np.abs(a) <= self.alpha
        grad = np.full_like(y, fill_value=np.inf)
        grad[mask] = y_pred[mask] - y[mask]
        grad[~mask] = self.alpha * np.sign(y_pred[~mask] - y[~mask])
        return grad

    def _gamma_squared_error(
        self, y: TargetValues, y_pred: TargetValues, w: Samples1D
    ) -> float:
        return np.average(y - y_pred, weights=w)

    def _gamma_absolute_error(
        self, y: TargetValues, y_pred: TargetValues, w: Samples1D
    ) -> float:
        return weighted_median(y - y_pred, w)

    def _gamma_huber(
        self, y: TargetValues, y_pred: TargetValues, w: Samples1D
    ) -> float:
        delta = y - y_pred
        gamma = weighted_median(delta, w)
        diff = delta - gamma
        w_diff = w * np.clip(diff, -self.alpha, self.alpha)
        denominator = np.sum(w * (np.abs(diff) <= self.alpha))
        if denominator > 1e-10:
            gamma += np.sum(w_diff) / denominator
        return gamma


# ===============================================================
# CLASSIFICATION
# ===============================================================


class DummyClassifier(BaseClassifier):
    """
    Dummy Classifier for baseline modeling.

    Args:
        strategy: Strategy to use to generate predictions
            'most_frequent': the predict method always returns the most frequent class label in the observed y argument passed to fit. The predict_proba method returns the matching one-hot encoded vector.
            'prior': the predict method always returns the most frequent class label in the observed y argument passed to fit (like 'most_frequent'). predict_proba always returns the empirical class distribution of y also known as the empirical class prior distribution.
            'stratified': the predict_proba method randomly samples one-hot vectors from a multinomial distribution parametrized by the empirical class prior probabilities. The predict method returns the class label which got probability one in the one-hot vector of predict_proba. Each sampled row of both methods is therefore independent and identically distributed.
            'uniform': generates predictions uniformly at random from the list of unique classes observed in y, i.e. each class has equal probability.
            'constant': always predicts a constant label that is provided by the user. This is useful for metrics that evaluate a non-majority class.
        random_state: Controls the randomness to generate the predictions when strategy='stratified' or strategy='uniform'.
        constant: The explicit constant as predicted by the 'constant' strategy. This parameter is useful only for the 'constant' strategy.
    """

    _parameter_constraints = {
        "strategy": ["most_frequent", "prior", "stratified", "uniform", "constant"],
        "constant": [int, float, None],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        strategy: Literal[
            "most_frequent", "prior", "stratified", "uniform", "constant"
        ] = "prior",
        constant: int | float | None = None,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ) -> None:
        super().__init__(verbose, random_state)
        # internally created
        self.classes_ = None
        self.n_classes_ = None
        self.class_prior_ = None
        self.n_features_in_ = None
        # ui
        self.strategy = strategy
        self.constant = constant

    def _predict(self, x: Features) -> TargetValues:
        proba = self._predict_proba(x)
        preds = np.argmax(proba, axis=1)
        return self.classes_[preds]

    def _predict_proba(self, x: Features) -> Probs2D:
        """
        Returns probabilities of shape (n_samples, n_classes)
        """
        n_samples = x.shape[0]
        match self.strategy:
            case "most_frequent":
                cls_idx = np.argmax(self.class_prior_)
                proba = np.zeros((n_samples, self.n_classes_))
                proba[:, cls_idx] = 1.0
            case "prior":
                proba = self.class_prior_ / self.class_prior_.sum()
                proba = np.tile(proba, (n_samples, 1))
            case "stratified":
                p = self.class_prior_ / self.class_prior_.sum()
                proba = self._rng.multinomial(1, p, size=n_samples).astype(np.float64)
            case "uniform":
                cls_indices = self._rng.integers(0, self.n_classes_, size=n_samples)
                proba = np.zeros((n_samples, self.n_classes_))
                proba[np.arange(n_samples), cls_indices] = 1.0
            case "constant":
                proba = self.classes_ == self.constant
                proba = np.tile(proba, (n_samples, 1)).astype(np.float64)

        return proba

    def _predict_log_proba(self, x: Features) -> Probs2D:
        """
        Returns probabilities of shape (n_samples, n_classes)
        """
        proba = self.predict_proba(x)
        proba_clip = np.clip(proba, 1e-15, 1.0 - 1e-15)
        log_proba = np.log(proba_clip)
        return log_proba

    @_validate_params
    def fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            n_samples = len(y)
            if sample_weight is None:
                sample_weight = np.ones(n_samples)

            self._fit(x, y, sample_weight)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(self, x: Features, y: TargetValues, sample_weight: Samples1D) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_features = x.shape[1]
            classes = np.unique(y)
            cls_counts = np.zeros(len(classes))
            for cls_idx, cls_name in enumerate(classes):
                mask = y == cls_name
                cls_counts[cls_idx] = sample_weight[mask].sum()

            if self.strategy == "constant":
                if self.constant is None:
                    msg = "Strategy 'constant' was specified but the constant was not provided."
                    scope_logger.critical(msg)
                    raise ValueError(msg)
                if self.constant not in classes:
                    msg = "Strategy 'constant' was specified but the provided constant does not appear in class labels."
                    scope_logger.critical(msg)
                    raise ValueError(msg)

            self.classes_ = classes
            self.n_classes_ = len(classes)
            self.class_prior_ = cls_counts
            self.n_features_in_ = n_features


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


class GDA(BaseClassifier):
    """
    GDA implementation.

    Args:
        is_cov_shared: set True for LDA and False for QDA
        verbose: verbosity level
    """

    _parameter_constraints = {
        "is_cov_shared": [bool],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        is_cov_shared: bool = True,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose)
        self.prior_ = None
        self.mean_ = None
        self.log_det_ = None
        self.cov_inv_ = None
        self.is_cov_shared = is_cov_shared

    def _predict(self, x: Features) -> TargetLabels:
        proba = self._predict_proba(x)
        labels = proba.argmax(axis=1)
        return labels

    def _predict_proba(self, x: Features) -> Probs2D:
        """
        Returns probabilities of shape (n_samples, n_classes)
        """
        log_p_xy = self._log_gaussian(x)
        log_likelihood = log_p_xy + np.log(self.prior_)[:, np.newaxis]

        # log-sum-exp trick (with max for stability)
        max_ll = log_likelihood.max(axis=0, keepdims=True)
        likelihood = np.exp(log_likelihood - max_ll)

        p_x = likelihood.sum(axis=0, keepdims=True)
        proba = zero_divide(likelihood, p_x, fill_val=1.0 / self.prior_.shape[0])
        return proba.T

    def _predict_log_proba(self, x: Features) -> Probs2D:
        """
        Returns log-probabilities of shape (n_samples, n_classes)
        """
        log_p_xy = self._log_gaussian(x)
        log_likelihood = log_p_xy + np.log(self.prior_)[:, np.newaxis]

        # log-sum-exp trick (with max for stability)
        max_ll = log_likelihood.max(axis=0, keepdims=True)
        log_p_x = max_ll + np.log(
            np.exp(log_likelihood - max_ll).sum(axis=0, keepdims=True)
        )
        log_proba = log_likelihood - log_p_x
        return log_proba.T

    @_validate_params
    def fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Setting prior statistics.")
            self._set_stats(x, y, sample_weight)
            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _set_stats(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None
    ) -> None:
        if sample_weight is None:
            sample_weight = np.ones(x.shape[0], dtype=np.float64)

        classes = np.unique(y)
        self.mean_ = np.array(
            [
                np.average(x[y == c], axis=0, weights=sample_weight[y == c])
                for c in classes
            ]
        )
        cov_ = None
        if self.is_cov_shared:
            cov = np.cov(x.T, aweights=sample_weight, ddof=0)
            cov_ = np.array([cov] * len(classes))
        else:
            cov_ = np.array(
                [
                    np.cov(x[y == c].T, aweights=sample_weight[y == c], ddof=0)
                    for c in classes
                ]
            )
        self.cov_inv_ = np.linalg.pinv(cov_)

        self.prior_ = np.array(
            [sample_weight[y == c].sum() / sample_weight.sum() for c in classes]
        )

        # Using to avoid np.linalg.det error (when singular matrix is encountered)
        # Returns determinants of shape (n_classes,)
        self.log_det_ = np.zeros(cov_.shape[0])
        epsilon = 1e-10
        for i in range(cov_.shape[0]):
            # cov is a full symmetric matrix
            s = np.linalg.svd(
                cov_[i], full_matrices=True, compute_uv=False, hermitian=True
            )
            valid_s = s[s > epsilon]
            # use log for stability on high-dimensional datasets
            self.log_det_[i] = np.log(valid_s).sum()

    def _log_gaussian(self, x: Features):
        """
        Returns log-probabilities of shape (n_classes, n_samples)
        Logarithm is used to prevent overflow for high-dimensional datasets.
        """
        n_features = x.shape[1]
        log_coef = -n_features / 2.0 * np.log(2 * np.pi) - 0.5 * self.log_det_

        x_centered = x[np.newaxis, :, :] - self.mean_[:, np.newaxis, :]
        # optimized Mahalanobis computation
        log_exp = -0.5 * np.sum((x_centered @ self.cov_inv_) * x_centered, axis=-1)
        gaussian = log_coef[:, np.newaxis] + log_exp
        return gaussian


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


class MultinomialNB(BaseClassifier):
    """
    MultinomialNB implementation adhering to sklearn's interface.

    Args:
        alpha: smoothing parameter
        force_alpha: force minimal bound on alpha
        fit_prior: uniform or data-adjusted
        class_prior: user-provided prior
        verbose: verbosity level
    """

    _parameter_constraints = {
        "alpha": [Interval(float, 0.0, None, "neither")],
        "force_alpha": [bool],
        "fit_prior": [bool],
        "class_prior": [Probs1D, None],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        alpha: PositiveFloat = 1.0,
        force_alpha: bool = True,
        fit_prior: bool = True,
        class_prior: Probs1D | None = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose)
        # internally created
        self.classes_ = None
        self.n_classes_ = None
        self.class_count_ = None
        self.class_log_prior_ = None
        self.feature_count_ = None
        self.feature_log_prob_ = None
        # ui
        self.alpha = alpha
        self.force_alpha = force_alpha
        self.fit_prior = fit_prior
        self.class_prior = class_prior

    def _predict(self, x: Features) -> TargetLabels:
        log_joint = self._predict_joint_log_proba(x)
        class_indices = np.argmax(log_joint, axis=1)
        preds = self.classes_[class_indices]
        return preds

    def _predict_proba(self, x: Features) -> Probs2D:
        """
        Computes class probabilities of shape (n_samples, n_classes).
        Warning: NB is known to be a bad estimator,
          so the probability outputs should not to be taken too seriously.
        """
        log_joint = self._predict_joint_log_proba(x)
        # numerical stability
        z = log_joint - log_joint.max(axis=1, keepdims=True)
        joint = np.exp(z)
        joint_sum = joint.sum(axis=1)
        # assigns uniform probs as fallback
        # if all joint probs are zero (underflow or data sparsity)
        mask_zero = joint_sum == 0
        if mask_zero.any():
            joint[mask_zero, :] = 1 / self.n_classes_
            joint_sum[mask_zero] = 1
        proba = joint / joint_sum[:, np.newaxis]
        return proba

    def _predict_log_proba(self, x: Features) -> Probs2D:
        """
        Computes class log-probabilities of shape (n_samples, n_classes).
        Warning: NB is known to be a bad estimator,
          so the probability outputs should not to be taken too seriously.
        """
        proba = self._predict_proba(x)
        # to avoid log(0)
        proba = np.clip(proba, 1e-15, None)
        log_proba = np.log(proba)
        return log_proba

    def predict_joint_log_proba(self, x: Features) -> Probs2D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self._predict_joint_log_proba(x)

    def _predict_joint_log_proba(self, x: Features) -> Probs2D:
        """
        Computes joint probability p(x,y) of shape (n_samples, n_classes).
        """
        # original equation for the joint probability is as follows:
        #   for i in range(self.n_classes_):
        #     likelihood_c = np.prod(self.thetas[i] ** x, axis=1)
        #     joint[:, i] = likelihood_c * self.priors[i]
        # to prevent underflow/overflow the logs were used
        log_likelihood = x @ self.feature_log_prob_.T
        log_joint = log_likelihood + self.class_log_prior_[np.newaxis, :]
        return log_joint

    @_validate_params
    def fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Setting prior statistics.")
            self.classes_ = np.unique(y)
            self.n_classes_ = self.classes_.size
            if not self.force_alpha:
                self.alpha = np.clip(self.alpha, 1e-10, None)

            self._fit(x, y, sample_weight)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None
    ) -> None:
        if sample_weight is None:
            sample_weight = np.ones(x.shape[0], dtype=np.float64)

        n_features = x.shape[1]

        prior = None
        if self.fit_prior:
            prior = np.zeros((self.n_classes_))
            for i, c in enumerate(self.classes_):
                mask_c = y == c
                prior[i] = sample_weight[mask_c].sum()
            prior /= prior.sum()
        elif self.class_prior is not None:
            prior = self.class_prior
        else:
            prior = np.full((self.n_classes_), 1 / self.n_classes_)

        self.class_count_ = np.zeros((self.n_classes_), dtype=np.float64)
        self.feature_count_ = np.zeros((self.n_classes_, n_features), dtype=np.float64)
        theta = np.zeros((self.n_classes_, n_features))
        for i, c in enumerate(self.classes_):
            mask_c = y == c
            self.class_count_[i] = sample_weight[mask_c].sum()
            N_c = (x[mask_c] * sample_weight[mask_c][:, np.newaxis]).sum(axis=0)
            self.feature_count_[i] = N_c
            theta[i] = (N_c + self.alpha) / (N_c.sum() + self.alpha * n_features)

        # numerical stability (avoid zeros in log)
        prior = np.clip(prior, 1e-15, None)
        self.class_log_prior_, self.feature_log_prob_ = np.log(prior), np.log(theta)


class DecisionTreeClassifier(BaseClassifier):
    """
    Decision Tree implementation according to CART tree growing algorithm.
    Interface is similar to sklearn's DecisionTreeClassifier implementation.

    Args:
        criterion: function that measures the quality of a split
        splitter: the strategy used to choose the split at each node
        max_depth: maximum depth of the tree
        max_features: number of features to consider when looking for the best split
        min_samples_split: minimum number of samples required to split a node
        min_samples_leaf: minimum number of samples required to be at a leaf node
        min_weight_fraction_leaf: The minimum weighted fraction of the sum total of weights (of all the input samples) required to be at a leaf node. Samples have equal weight when sample_weight is not provided.
        min_impurity_decrease: impurity decrease criterion for node splitting
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    @dataclass(slots=True, frozen=True)
    class Split:
        impurity: float = np.inf
        feature: int | None = None
        threshold: float | None = None
        mask_child_left: np.ndarray | None = None
        mask_child_right: np.ndarray | None = None

    _parameter_constraints = {
        "criterion": ["gini", "entropy", "log_loss"],
        "splitter": ["best", "random"],
        "max_depth": [Interval(int, 1, None, "left"), None],
        "max_features": ["sqrt", "log2", Features1D, None],
        "min_samples_split": [
            Interval(int, 2, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ],
        "min_samples_leaf": [
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ],
        "min_weight_fraction_leaf": [Interval(float, 0.0, 0.5, "both")],
        "min_impurity_decrease": [Interval(float, 0.0, None, "left")],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        criterion: Literal["gini", "entropy", "log_loss"] = "gini",
        splitter: Literal["best", "random"] = "best",
        max_depth: PositiveInt | None = None,
        max_features: Literal["sqrt", "log2"] | Features1D | None = None,
        min_samples_split: PositiveInt | PositiveFloat = 2,
        min_samples_leaf: PositiveInt | PositiveFloat = 1,
        min_weight_fraction_leaf: NonNegativeFloat = 0.0,
        min_impurity_decrease: NonNegativeFloat = 0.0,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
    ):
        super().__init__(verbose, random_state)
        # internally created
        self.impurity_fn_ = None
        self.max_features_ = None
        self.feature_importances_ = None
        self.n_features_in_ = None
        self.classes_ = None
        self.n_classes_ = None
        self.n_node_samples = None  # samples per class (per node)
        self.weighted_n_node_samples = None
        self.value = None  # class proportions (per node)
        self.children_left = None
        self.children_right = None
        self.impurity = None
        self.feature = None
        self.threshold = None
        # ui
        self.criterion = criterion
        self.splitter = splitter
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.min_impurity_decrease = min_impurity_decrease

    def apply(self, x: Features) -> Int1D:
        """
        Return the index of the leaf that each sample is predicted as.
        """
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        x_node_id, _ = self._traverse(x)
        return x_node_id

    def decision_path(self, x: Features) -> scipy.sparse.csr_matrix:
        """
        Return the decision path in the tree.
        """
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        _, x_node_path = self._traverse(x, record_path=True)
        n_samples, n_nodes = x.shape[0], self._node_id_last + 1
        csr_row, csr_col = [], []
        for i, node_path in enumerate(x_node_path):
            csr_row += [i] * len(node_path)
            csr_col += node_path
        csr_data = np.full((len(csr_row)), 1, dtype=int)
        csr_path = scipy.sparse.csr_matrix(
            (csr_data, (csr_row, csr_col)), shape=(n_samples, n_nodes)
        )
        return csr_path

    def _predict(self, x: Features) -> TargetLabels:
        proba = self.predict_proba(x)
        preds = np.argmax(proba, axis=1)
        return preds

    def _predict_proba(self, x: Features) -> Probs2D:
        """
        Returns probabilities of shape (n_samples, n_classes)
        """
        x_node_id, _ = self._traverse(x)
        proba = np.array(list(map(lambda node_id: self.value[node_id], x_node_id)))
        return proba

    def _predict_log_proba(self, x: Features) -> Probs2D:
        """
        Returns probabilities of shape (n_samples, n_classes)
        """
        proba = self.predict_proba(x)
        log_proba = np.log(proba)
        return log_proba

    @_validate_params
    def fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            self.classes_ = np.unique(y)
            self.n_classes_ = self.classes_.size

            n_features = x.shape[1]
            match self.max_features:
                case None:
                    self.max_features_ = n_features
                case "sqrt":
                    self.max_features_ = np.sqrt(n_features)
                case "log2":
                    self.max_features_ = np.log2(n_features)
                case _:
                    self.max_features_ = self.max_features

            match self.criterion:
                case "gini":
                    self.impurity_fn_ = self._impurity_gini
                case "entropy" | "log_loss":
                    self.impurity_fn_ = self._impurity_entropy

            self._fit_cart(x, y, sample_weight)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit_cart(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None
    ) -> None:
        """
        Fit using CART algorithm.
        """
        n_features = x.shape[1]

        # reset params
        self.n_node_samples = []
        self.weighted_n_node_samples = []
        self.value = []
        self.children_left = []
        self.children_right = []
        self.impurity = []
        self.feature = []
        self.threshold = []
        self._reset_node_id()

        if sample_weight is None:
            sample_weight = np.ones(x.shape[0], dtype=np.float64)

        self._split(x, y, sample_weight, None, 0)
        # per node statistics
        self.n_node_samples = np.array(self.n_node_samples)
        self.weighted_n_node_samples = np.array(self.weighted_n_node_samples)
        self.value = np.array(self.value)
        self.children_left = np.array(self.children_left)
        self.children_right = np.array(self.children_right)
        self.impurity = np.array(self.impurity)
        self.feature = np.array(self.feature)
        self.threshold = np.array(self.threshold)

        self.n_features_in_ = n_features
        self._compute_feature_importance(n_features)

    def _split(
        self,
        x: Features,
        y: TargetLabels,
        sample_weight: Samples1D,
        parent_id: NonNegativeInt | None,
        depth: NonNegativeInt,
    ) -> None:
        # identify node
        node_id = self._get_node_id()
        if parent_id is not None and self.children_left[parent_id] is None:
            self.children_left[parent_id] = node_id
        elif parent_id is not None:
            self.children_right[parent_id] = node_id

        node_samples = x.shape[0]
        node_weight = sample_weight.sum()

        class_counts_weighted = np.bincount(
            y, weights=sample_weight, minlength=self.n_classes_
        ).astype(np.float64)
        value = zero_divide(class_counts_weighted, class_counts_weighted.sum())

        self.n_node_samples.append(node_samples)
        self.weighted_n_node_samples.append(node_weight)
        self.value.append(value)
        self.impurity.append(self.impurity_fn_(value))

        # split stopping criteria
        if (
            np.count_nonzero(class_counts_weighted > 1e-15) <= 1
            or node_samples < self.min_samples_split
            or (self.max_depth is not None and depth == self.max_depth)
        ):
            self.feature.append(-2)
            self.threshold.append(-2)
            self.children_left.append(-1)
            self.children_right.append(-1)
            return

        # select split
        features_all = np.arange(x.shape[1])
        features_chosen = self._rng.choice(
            features_all, replace=False, size=self.max_features_
        )
        best_split = self.Split()
        for feature in features_chosen:
            x_feat = x[:, feature]

            # sort values for convenient threshold processing in the future
            sort_idx = np.argsort(x_feat)
            x_sorted = x_feat[sort_idx]
            y_sorted = y[sort_idx]
            w_sorted = sample_weight[sort_idx]

            # filter for unique values (avoid splits between identical values)
            split_mask = x_sorted[1:] != x_sorted[:-1]
            if not split_mask.any():
                continue

            thresholds = (x_sorted[1:] + x_sorted[:-1]) / 2.0

            match self.splitter:
                case "best":
                    condition_mask = split_mask
                case "random":
                    min_val, max_val = x_feat.min(), x_feat.max()
                    if min_val == max_val:
                        continue

                    rand_val = self._rng.uniform(min_val, max_val, size=1)[0]
                    # threshold position
                    pos = np.searchsorted(x_sorted, rand_val)
                    if pos == 0 or pos == len(x_sorted):
                        continue

                    # get the threshold position
                    # discard if not unique
                    condition_mask = (
                        np.arange(len(x_sorted) - 1) == (pos - 1)
                    ) & split_mask
                    if not condition_mask.any():
                        continue

            # pre-compute left/right samples/weights for a possible split
            cum_samples_l = np.arange(1, len(x_sorted))
            cum_samples_r = len(x_sorted) - cum_samples_l
            cum_weight = np.cumsum(w_sorted)
            cum_weight_l = cum_weight[:-1]
            cum_weight_r = node_weight - cum_weight_l

            # filter based on stopping criteria
            final_splits_mask = (
                condition_mask
                & (cum_samples_l >= self.min_samples_leaf)
                & (cum_samples_r >= self.min_samples_leaf)
                & (
                    cum_weight_l / self.weighted_n_node_samples[0]
                    >= self.min_weight_fraction_leaf
                )
                & (
                    cum_weight_r / self.weighted_n_node_samples[0]
                    >= self.min_weight_fraction_leaf
                )
            )

            if not np.any(final_splits_mask):
                continue

            w_l = cum_weight_l[final_splits_mask]
            w_r = cum_weight_r[final_splits_mask]

            all_indices = np.arange(len(x_sorted) - 1)

            # vectorized class-wise approach
            one_hot_y = np.eye(self.n_classes_)[y_sorted]
            weighted_one_hot = one_hot_y * w_sorted[:, np.newaxis]
            cum_bincount = np.cumsum(weighted_one_hot, axis=0)

            class_counts_l = cum_bincount[:-1][final_splits_mask]
            class_counts_r = cum_bincount[-1] - class_counts_l

            props_l = class_counts_l / w_l[:, np.newaxis]
            props_r = class_counts_r / w_r[:, np.newaxis]

            match self.criterion:
                case "gini":
                    # maximization of gain is proportional to
                    # minimization of Gini impurity
                    gain = w_l * np.sum(props_l**2, axis=1) + w_r * np.sum(
                        props_r**2, axis=1
                    )
                    best_idx = np.argmax(gain)

                case "entropy" | "log_loss":
                    # equivalent to entropy impurity function
                    # but with vectorized split-wise computations
                    p_l_clipped = np.clip(props_l, 1e-10, None)
                    p_r_clipped = np.clip(props_r, 1e-10, None)

                    entropy_l = -np.sum(props_l * np.log2(p_l_clipped), axis=1)
                    entropy_r = -np.sum(props_r * np.log2(p_r_clipped), axis=1)

                    total_entropy = w_l * entropy_l + w_r * entropy_r
                    best_idx = np.argmin(total_entropy)

            # process the best split selected
            best_global_idx = all_indices[final_splits_mask][best_idx]
            best_threshold = thresholds[best_global_idx]

            mask_child_l = x_feat <= best_threshold
            mask_child_r = ~mask_child_l

            samples_children = np.array(
                [class_counts_l[best_idx], class_counts_r[best_idx]]
            )
            value_children = np.array([props_l[best_idx], props_r[best_idx]])

            split_impurity = self._get_impurity(samples_children, value_children)

            weighted_impurity_decrease = (self.impurity[node_id] - split_impurity) * (
                node_weight / self.weighted_n_node_samples[0]
            )

            if weighted_impurity_decrease < self.min_impurity_decrease:
                continue

            if split_impurity < best_split.impurity:
                best_split = self.Split(
                    split_impurity, feature, best_threshold, mask_child_l, mask_child_r
                )

        # check if any split was produced
        if best_split.impurity == np.inf:
            self.feature.append(-2)
            self.threshold.append(-2)
            self.children_left.append(-1)
            self.children_right.append(-1)
            return

        self.feature.append(best_split.feature)
        self.threshold.append(best_split.threshold)
        mask_child_l, mask_child_r = (
            best_split.mask_child_left,
            best_split.mask_child_right,
        )
        # artificially expand arrays (will be populated later)
        self.children_left.append(None)
        self.children_right.append(None)

        self._split(
            x[mask_child_l],
            y[mask_child_l],
            sample_weight[mask_child_l],
            node_id,
            depth + 1,
        )
        self._split(
            x[mask_child_r],
            y[mask_child_r],
            sample_weight[mask_child_r],
            node_id,
            depth + 1,
        )

    def _traverse(
        self, x: Features, record_path: bool = False
    ) -> tuple[Int1D, list[list[int]]]:
        """
        Returns resulting node_id for each sample by traversing the tree.
        Iterative approach is used to avoid recursion depth limit on big trees.

        Args:
            x: features
            record_path: whether to record node path
        """
        n_samples = x.shape[0]
        x_node_id = np.full((n_samples), -1, dtype=np.int64)
        x_node_path = [[] for _ in range(n_samples)]

        stack = [(0, np.arange(n_samples, dtype=np.int64))]  # node_id mask_indices
        while len(stack) > 0:
            node_id, indices = stack.pop()
            if record_path:
                for index in indices:
                    x_node_path[index].append(node_id)
            feature = self.feature[node_id]
            threshold = self.threshold[node_id]
            child_left = self.children_left[node_id]
            child_right = self.children_right[node_id]
            # leaf node
            if child_left == child_right:
                x_node_id[indices] = node_id
                continue

            mask_child_l = x[indices, feature] <= threshold
            mask_child_r = ~mask_child_l
            # reverse order because of stack
            stack.append((child_right, indices[mask_child_r]))
            stack.append((child_left, indices[mask_child_l]))

        return x_node_id, x_node_path

    def _compute_feature_importance(self, n_features: NonNegativeInt) -> None:
        importances = np.zeros(n_features, dtype=np.float64)

        total_weight = self.weighted_n_node_samples[0]
        # iterate over all nodes
        for node_id, feature in enumerate(self.feature):
            # skip leaves
            if feature < 0:
                continue

            left_child = self.children_left[node_id]
            right_child = self.children_right[node_id]

            node_weight = self.weighted_n_node_samples[node_id]
            parent_impurity = self.impurity[node_id]

            left_weight = self.weighted_n_node_samples[left_child]
            left_impurity = self.impurity[left_child]

            right_weight = self.weighted_n_node_samples[right_child]
            right_impurity = self.impurity[right_child]

            # reconstruct the node's split impurity
            split_impurity = (
                left_weight * left_impurity + right_weight * right_impurity
            ) / node_weight

            weighted_impurity_decrease = (parent_impurity - split_impurity) * (
                node_weight / total_weight
            )

            importances[feature] += weighted_impurity_decrease

        # normalize
        total_importances = importances.sum()
        if total_importances > 0.0:
            importances /= total_importances

        self.feature_importances_ = importances

    def _impurity_gini(self, props: Float1D) -> np.floating:
        """
        Computes Gini impurity.

        Args:
            props: array of sample proportions in a node with shape (n_classes)
        """
        return 1 - np.sum(props**2)

    def _impurity_entropy(self, props: Float1D) -> np.floating:
        """
        Computes Entropy (cross-entropy) impurity.

        Args:
            props: array of sample proportions in a node with shape (n_classes)
        """
        # to avoid log(0)
        props = np.clip(props, a_min=1e-10, a_max=None)
        return -(props * np.log2(props)).sum()

    def _get_impurity(self, samples: Float2D, values: Float2D) -> np.floating:
        """
        Computes weighted (by cardinality) impurity of children.

        Args:
            samples - samples in children nodes aggregated by class; shape (2, n_classes)
            values - value array for each child; shape (2, n_classes)
        """
        samples_per_child = samples.sum(axis=1)
        impurity_per_child = np.array([self.impurity_fn_(value) for value in values])
        impurity = (
            samples_per_child * impurity_per_child
        ).sum() / samples_per_child.sum()
        return impurity

    def _get_node_id(self) -> NonNegativeInt:
        """
        Returns a unique node id.
        """
        self._node_id_last += 1
        return self._node_id_last

    def _reset_node_id(self) -> None:
        """
        Resets the node id counter.
        """
        self._node_id_last = -1

    @_validate_params(
        {
            "cmap": ["tab20", "plasma", "viridis"],
            "precision": [Interval(int, 1, None, "left")],
        }
    )
    def get_tree_view(
        self,
        cmap: Literal["tab20", "plasma", "viridis"] = "tab20",
        precision: PositiveInt = 3,
    ) -> graphviz.Digraph:
        """
        Plots the tree structure onto a graph using graphviz.
        """
        self._check_is_fitted()

        graph = graphviz.Digraph()
        graph.attr(size="8,6", margin="0.5")
        # node coloring
        class_color_cmap = plt.get_cmap(cmap)
        class_color_index = np.linspace(0, 255, self.n_classes_, dtype=np.int64)
        class_color = [
            class_color_cmap(class_color_index[c])[:3] for c in range(self.n_classes_)
        ]
        class_color = (np.array(class_color) * 255).astype(np.int64)
        impurity_fn_name = self.criterion

        stack = [(0, None)]  # node_id parent_id
        while len(stack) > 0:
            node_id, parent_id = stack.pop()
            feature = self.feature[node_id]
            threshold = np.round(self.threshold[node_id], decimals=precision)
            impurity = np.round(self.impurity[node_id], decimals=precision)
            samples = self.n_node_samples[node_id]
            samples_repr = np.array2string(samples, precision=precision, separator=", ")
            value = self.value[node_id]
            value_repr = np.array2string(value, precision=precision, separator=", ")
            child_l = self.children_left[node_id]
            child_r = self.children_right[node_id]
            node_desc = f"node #{node_id}"
            # not leaf node
            if child_l != child_r:
                node_desc += f"\nx[{feature}] <= {threshold}"
            node_desc += f"\n{impurity_fn_name} = {impurity}\nsamples = {samples_repr}\nvalue = {value_repr}"
            # set node coloring according to the prevailing class
            main_class_index = value.argmax()
            node_color_rgba = np.append(
                class_color[main_class_index], int(value[main_class_index] * 255)
            )
            node_fillcolor = f"#{node_color_rgba[0]:02x}{node_color_rgba[1]:02x}{node_color_rgba[2]:02x}{node_color_rgba[3]:02x}"
            graph.node(
                str(node_id),
                node_desc,
                shape="rectangle",
                style="filled",
                fillcolor=node_fillcolor,
            )
            if parent_id is not None:
                if parent_id == 0:
                    label = "True" if node_id == 1 else "False"
                    graph.edge(str(parent_id), str(node_id), label=label)
                else:
                    graph.edge(str(parent_id), str(node_id))
            if child_l != child_r:
                # reverse order because it's a stack
                stack.append((child_r, node_id))
                stack.append((child_l, node_id))

        return graph


class BaggingClassifier(BaseClassifier):
    """
    Bagging wrapper around classifiers.

    Args:
        estimator: base estimator to fit on random subsets of the data
        n_estimators: the number of base estimators in the ensemble
        max_samples: the number of samples to draw from x to train each base estimator
        max_features: the number of features to draw from x to train each base estimator
        bootstrap: whether to use bootstrap on samples or not
        bootstrap_features: whether to use bootstrap on features or not
        oob_score: whether to use OOB samples to estimate generalization error or not
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    _parameter_constraints = {
        "estimator": [BaseClassifier, None],
        "n_estimators": [Interval(int, 1, None, "left")],
        "max_samples": [
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
            None,
        ],
        "max_features": [
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ],
        "bootstrap": [bool],
        "bootstrap_features": [bool],
        "oob_score": [bool],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        estimator: BaseClassifier | None = None,
        n_estimators: PositiveInt = 10,
        max_samples: PositiveInt | PositiveFloat | None = None,
        max_features: PositiveInt | PositiveFloat = 1.0,
        bootstrap: bool = True,
        bootstrap_features: bool = False,
        oob_score: bool = False,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose, random_state)
        # internally created
        self.classes_ = None
        self.n_classes_ = None
        self.estimator_ = None
        self.estimators_ = None
        self.estimators_samples_ = None
        self.estimators_features_ = None
        self.oob_score_ = None
        # ui
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.bootstrap_features = bootstrap_features
        self.oob_score = oob_score

    def _predict(self, x: Features) -> TargetLabels:
        preds = None
        if callable(getattr(self.estimator_, "predict_proba", None)):
            probs = self._predict_proba(x)
            preds = probs.argmax(axis=1)
        else:
            votes = self._get_votes(x)
            preds = votes.argmax(axis=1)
        return preds

    def _predict_proba(self, x: Features) -> Probs2D:
        """
        Returns probabilities of shape (n_samples, n_classes)
        """
        probs = None
        if callable(getattr(self.estimator_, "predict_proba", None)):
            probs = self._estimator_predict(x, "predict_proba")
            probs = probs.mean(axis=0)
        else:
            votes = self._get_votes(x)
            probs = votes / self.n_estimators
        return probs

    def _predict_log_proba(self, x: Features) -> Probs2D:
        """
        Returns probabilities of shape (n_samples, n_classes)
        """
        probs = self._predict_proba(x)
        log_probs = np.log(probs)
        return log_probs

    def _get_votes(self, x: Features) -> np.ndarray:
        preds = self._estimator_predict(x, "predict")
        # aggregate preds by sample
        preds = preds.T
        n_samples = x.shape[0]
        votes = np.zeros((n_samples, self.n_classes_), dtype=np.int64)
        for i, pred in enumerate(preds):
            _classes, _counts = np.unique(pred, return_counts=True)
            votes[i, _classes] = _counts
        return votes

    def _estimator_predict(
        self,
        x: Features,
        method: Literal["predict", "predict_proba"],
        estimator_indices: list[NonNegativeInt] | None = None,
    ) -> np.ndarray:
        """
        Wrapper method for general estimator prediction.
        Applicable for both oob_score and typical estimation.
        """
        n_samples = x.shape[0]
        if estimator_indices is None:
            estimator_indices = np.arange(len(self.estimators_))
        estimators = [self.estimators_[index] for index in estimator_indices]
        features = [self.estimators_features_[index] for index in estimator_indices]

        n_estimators = len(estimators)
        result = None
        match method:
            case "predict_proba":
                result = np.zeros((n_estimators, n_samples, self.n_classes_))
                for i, [estimator, feature_indices] in enumerate(
                    zip(estimators, features)
                ):
                    result[i] = estimator.predict_proba(x[:, feature_indices])
            case "predict":
                result = np.zeros((n_estimators, n_samples))
                for i, [estimator, feature_indices] in enumerate(
                    zip(estimators, features)
                ):
                    result[i] = estimator.predict(x[:, feature_indices])
        return result

    @_validate_params
    def fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            self.classes_ = np.unique(y)
            self.n_classes_ = self.classes_.size

            if self.estimator is None:
                self.estimator_ = DecisionTreeClassifier(verbose=self.verbose)
            else:
                self.estimator_ = self.estimator

            self._fit(x, y, sample_weight)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None
    ) -> None:
        n_samples, n_features = x.shape

        match self.max_samples:
            case None:
                max_samples = n_samples
            case int():
                max_samples = self.max_samples
            case float():
                max_samples = max(1, int(n_samples * self.max_samples))

        match self.max_features:
            case int():
                max_features = self.max_features
            case float():
                max_features = max(1, int(n_features * self.max_features))

        self.estimators_ = []
        self.estimators_samples_, self.estimators_features_ = [], []
        samples_indices = np.arange(n_samples)
        feature_indices = np.arange(n_features)
        pbar = tqdm(
            desc="Training classifiers...",
            total=self.n_estimators,
            disable=self.verbose == VerboseLevel.SILENT,
        )
        for _ in range(self.n_estimators):
            estimator = copy.deepcopy(self.estimator_)
            _samples_indices = self._rng.choice(
                samples_indices, replace=self.bootstrap, size=max_samples
            )
            _feature_indices = self._rng.choice(
                feature_indices, replace=self.bootstrap_features, size=max_features
            )
            _x = x[_samples_indices][:, _feature_indices]
            _y = y[_samples_indices]
            _weights = None
            if sample_weight is not None:
                _weights = sample_weight[_samples_indices]
            estimator.fit(_x, _y, _weights)
            self.estimators_.append(estimator)
            self.estimators_samples_.append(_samples_indices)
            self.estimators_features_.append(_feature_indices)
            pbar.update(1)
        pbar.close()

        if self.oob_score:
            self.oob_score_ = self._get_oob_score(x, y)

    def _get_oob_score(self, x: Features, y: TargetLabels) -> float:
        common_indices = set(self.estimators_samples_[0])
        for indices in self.estimators_samples_[1:]:
            common_indices.intersection_update(indices)
            if not common_indices:
                return np.nan
        common_indices = np.sort(list(common_indices))

        n_samples = x.shape[0]
        indices_oob = np.arange(n_samples)
        indices_oob = indices_oob[~np.isin(indices_oob, common_indices)]
        preds = [[] for _ in range(n_samples)]
        for i, samples in enumerate(self.estimators_samples_):
            mask_oob = ~np.isin(indices_oob, samples)
            if mask_oob.any():
                indices = indices_oob[mask_oob]
                _preds = self._estimator_predict(x[indices], "predict", [i])
                _preds = _preds.squeeze()
                for j in range(indices.size):
                    index = indices[j]
                    preds[index].append(_preds[j])

        preds_oob = np.zeros((indices_oob.size), dtype=np.int64)
        index = 0
        for pred in preds:
            if len(pred) != 0:
                _classes, _counts = np.unique(pred, return_counts=True)
                preds_oob[index] = _classes[_counts.argmax()]
                index += 1

        oob_score = accuracy(y[indices_oob], preds_oob)
        return oob_score


class AdaBoostClassifier(BaseClassifier):
    """
    Multi-class AdaBoost classifier implementation according to Ji Zhu, Hui Zou, Saharon Rosset and Trevor Hastie paper
    https://link.intlpress.com/JDetail/1806634576447516674.
    Interface is similar to sklearn's AdaBoostClassifier implementation.

    Args:
        estimator: the base estimator from which the boosted ensemble is built. If None, then the base estimator is DecisionTreeClassifier initialized with max_depth=1
        n_estimators the maximum number of estimators at which boosting is terminated
        learning_rate: weight applied to each regressor at each boosting iteration
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    _parameter_constraints = {
        "estimator": [BaseClassifier, None],
        "n_estimators": [Interval(int, 1, None, "left")],
        "learning_rate": [
            Interval(float, 0.0, None, "neither"),
        ],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        estimator: BaseClassifier | None = None,
        n_estimators: PositiveInt = 50,
        learning_rate: PositiveFloat = 1.0,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose, random_state)
        # internally created
        self.classes_ = None
        self.n_classes_ = None
        self.estimator_ = None
        self.estimators_ = None
        self.estimator_weights_ = None
        self.estimator_errors_ = None
        # ui
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate

    def _predict(self, x: Features) -> TargetLabels:
        proba = self._predict_proba(x)
        preds = proba.argmax(axis=1)
        return preds

    def _predict_proba(self, x: Features) -> Probs2D:
        """
        Returns probabilities of shape (n_samples, n_classes)
        """
        n_samples = x.shape[0]
        votes = np.zeros((n_samples, self.n_classes_))
        for alpha, estimator in zip(self.estimator_weights_, self.estimators_):
            preds = estimator._predict(x)
            for k, cls in enumerate(self.classes_):
                votes[:, k] += alpha * (preds == cls)
        # normalize to get pseudo‐proba
        proba = votes / votes.sum(axis=1, keepdims=True)
        return proba

    def _predict_log_proba(self, x: Features) -> Probs2D:
        """
        Returns probabilities of shape (n_samples, n_classes)
        """
        proba = self._predict_proba(x)
        # to avoid log(0)
        proba = np.clip(proba, 1e-15, None)
        log_proba = np.log(proba)
        return log_proba

    @_validate_params
    def fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            self.classes_ = np.unique(y)
            self.n_classes_ = self.classes_.size

            if self.estimator is None:
                self.estimator_ = DecisionTreeClassifier(
                    max_depth=1, random_state=self._rng, verbose=self.verbose
                )
            else:
                self.estimator_ = self.estimator

            self._fit_samme(x, y, sample_weight)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit_samme(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None
    ) -> None:
        n_samples = x.shape[0]
        self.estimators_ = [None] * self.n_estimators
        self.estimator_weights_ = np.zeros((self.n_estimators))
        self.estimator_errors_ = np.ones((self.n_estimators))

        if sample_weight is None:
            sample_weight = np.full((n_samples), 1.0 / n_samples)
        else:
            sample_weight /= sample_weight.sum()

        pbar = tqdm(
            desc="Training classifiers...",
            total=self.n_estimators,
            disable=self.verbose == VerboseLevel.SILENT,
        )
        for i in range(self.n_estimators):
            estimator = copy.deepcopy(self.estimator_)
            estimator.fit(x, y, sample_weight)
            preds = estimator._predict(x)
            error = (sample_weight * (y != preds)).sum() / sample_weight.sum()
            error = np.clip(error, 1e-15, 1 - 1e-15)
            alphas = self.learning_rate * (
                np.log((1 - error) / error) + np.log(self.n_classes_ - 1)
            )
            sample_weight *= np.exp(alphas * (y != preds))
            # normalize weights
            sample_weight /= sample_weight.sum()

            self.estimators_[i] = estimator
            self.estimator_errors_[i] = error
            self.estimator_weights_[i] = alphas
            pbar.update(1)
        pbar.close()


class GradientBoostingClassifier(BaseClassifier):
    """
    Gradient Boosting Classifier implementation.

    UI is similar to sklern's. Doesn't support: max_leaf_nodes, ccp_alpha.

    Args:
        loss: The loss function to be optimized. 'log_loss' refers to binomial and multinomial deviance, the same as used in logistic regression. It is a good choice for classification with probabilistic outputs. For loss 'exponential', gradient boosting recovers the AdaBoost algorithm.
        learning_rate: Learning rate shrinks the contribution of each tree by learning_rate. There is a trade-off between learning_rate and n_estimators. Values must be in the range [0.0, inf).
        n_estimators: The number of boosting stages to perform. Gradient boosting is fairly robust to over-fitting so a large number usually results in better performance. Values must be in the range [1, inf).
        subsample: The fraction of samples to be used for fitting the individual base learners. If smaller than 1.0 this results in Stochastic Gradient Boosting. subsample interacts with the parameter n_estimators. Choosing subsample < 1.0 leads to a reduction of variance and an increase in bias. Values must be in the range (0.0, 1.0].
        min_samples_split: The minimum number of samples required to split an internal node.
        min_samples_leaf: The minimum number of samples required to be at a leaf node.
        min_weight_fraction_leaf: The minimum weighted fraction of the sum total of weights (of all the input samples) required to be at a leaf node. Samples have equal weight when sample_weight is not provided. Values must be in the range [0.0, 0.5].
        max_depth: Maximum depth of the individual regressors. The maximum depth limits the number of nodes in the tree. Tune this parameter for best performance; the best value depends on the interaction of the input variables. If None, then nodes are expanded until all leaves are pure or until all leaves contain less than min_samples_split samples.
        min_impurity_decrease: A node will be split if this split induces a decrease of the impurity greater than or equal to this value. Values must be in the range [0.0, inf).
        init: An estimator object that is used to compute the initial predictions. init has to provide fit and predict_proba. If 'zero', the initial raw predictions are set to zero. By default, a DummyClassifier predicting the classes priors is used.
        max_features: The number of features to consider when looking for the best split.
            If int, values must be in the range [1, inf).
            If float, values must be in the range (0.0, 1.0] and the features considered at each split will be max(1, int(max_features * n_features_in_)).
            If 'sqrt', then max_features=sqrt(n_features).
            If 'log2', then max_features=log2(n_features).
            If None, then max_features=n_features.
        alpha: The alpha-quantile of the huber loss function. Only if loss='huber'. Values must be in the range (0.0, 1.0).
        warm_start: When set to True, reuse the solution of the previous call to fit and add more estimators to the ensemble, otherwise, just erase the previous solution.
        validation_fraction: The proportion of training data to set aside as validation set for early stopping. Values must be in the range (0.0, 1.0). Only used if n_iter_no_change is set to an integer.
        n_iter_no_change: n_iter_no_change is used to decide if early stopping will be used to terminate training when validation score is not improving. By default it is set to None to disable early stopping. If set to a number, it will set aside validation_fraction size of the training data as validation and terminate training when validation score is not improving in all of the previous n_iter_no_change numbers of iterations. Values must be in the range [1, inf).
        tol: Tolerance for the early stopping. When the loss is not improving by at least tol for n_iter_no_change iterations (if set to a number), the training stops. Values must be in the range [0.0, inf).
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    class _ZeroLogProbaInit:
        """
        For init='zero' case.
        """

        def fit(
            self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
        ):
            self.classes_ = np.unique(y)
            self.n_classes_ = len(self.classes_)
            return self

        def predict_log_proba(self, x: Features) -> Probs2D:
            return np.zeros((x.shape[0], self.n_classes_), dtype=np.float64)

        def predict_proba(self, x: Features) -> Probs2D:
            return np.full(
                (x.shape[0], self.n_classes_), 1.0 / self.n_classes_, dtype=np.float64
            )

    _parameter_constraints = {
        "loss": ["log_loss", "exponential"],
        "learning_rate": [
            Interval(float, 0.0, None, "neither"),
        ],
        "n_estimators": [Interval(int, 1, None, "left")],
        "subsample": [Interval(float, 0.0, 1.0, "right")],
        "min_samples_split": [
            Interval(int, 2, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ],
        "min_samples_leaf": [
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
        ],
        "min_weight_fraction_leaf": [Interval(float, 0.0, 0.5, "both")],
        "max_depth": [Interval(int, 1, None, "left"), None],
        "min_impurity_decrease": [Interval(float, 0.0, None, "left")],
        "init": [BaseClassifier, "zero", None],
        "max_features": [
            "sqrt",
            "log2",
            Interval(int, 1, None, "left"),
            Interval(float, 0.0, 1.0, "right"),
            None,
        ],
        "alpha": [Interval(float, 0.0, 1.0, "neither")],
        "warm_start": [bool],
        "validation_fraction": [Interval(float, 0.0, 1.0, "neither")],
        "n_iter_no_change": [Interval(int, 1, None, "left"), None],
        "tol": [Interval(float, 0.0, None, "left")],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        loss: Literal["log_loss", "exponential"] = "log_loss",
        learning_rate: PositiveFloat = 0.1,
        n_estimators: PositiveInt = 100,
        subsample: PositiveFloat = 1.0,
        min_samples_split: PositiveInt | PositiveFloat = 2,
        min_samples_leaf: PositiveInt | PositiveFloat = 1,
        min_weight_fraction_leaf: NonNegativeFloat = 0.0,
        max_depth: PositiveInt | None = 3,
        min_impurity_decrease: NonNegativeFloat = 0.0,
        init: BaseClassifier | Literal["zero"] | None = None,
        max_features: Literal["sqrt", "log2"]
        | PositiveInt
        | PositiveFloat
        | None = None,
        alpha: PositiveFloat = 0.9,
        warm_start: bool = False,
        validation_fraction: PositiveFloat = 0.1,
        n_iter_no_change: PositiveInt | None = None,
        tol: NonNegativeFloat = 1e-4,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose, random_state)
        # internally created
        self.loss_fn_ = None
        self.grad_fn_ = None
        self.gamma_fn_ = None
        self.n_estimators_ = None
        self.n_trees_per_iteration_ = None
        self.feature_importances_ = None
        self.oob_improvement_ = None
        self.oob_scores_ = None
        self.oob_score_ = None
        self.train_score_ = None
        self.init_ = None
        self.estimators_ = None
        self.n_features_in_ = None
        self.max_features_ = None
        self.classes_ = None
        self.n_classes_ = None
        self.train_indices_ = None
        self.val_indices_ = None
        # ui
        self.loss = loss
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_depth = max_depth
        self.min_impurity_decrease = min_impurity_decrease
        self.init = init
        self.max_features = max_features
        self.alpha = alpha
        self.warm_start = warm_start
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol

    def apply(self, x: Features) -> Int2D:
        """
        Return the index of the leaf that each sample is predicted as.
        Applies to the ensemble of trees.

        Returns:
            Node ids; shape (n_samples, n_estimators, n_classes)
        """
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        n_samples = x.shape[0]
        x_node_ids = np.zeros(
            (n_samples, self.n_estimators_, self.n_classes_), dtype=np.int64
        )
        for i in range(self.n_estimators_):
            for c in range(self.n_classes_):
                x_node_id = self.estimators_[i][c].apply(x)
                x_node_ids[:, i, c] = x_node_id
        return x_node_ids

    def decision_function(self, x: Features) -> Float2D:
        """
        Returns:
            Scores of each estimator; shape (n_samples, n_classes)
        """
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self._decision_function(x)

    def _decision_function(self, x: Features) -> Float2D:
        scores = self.init_.predict_log_proba(x)

        for i in range(self.n_estimators_):
            step_pred = np.stack(
                [tree.predict(x) for tree in self.estimators_[i]], axis=1
            )

            scores += self.learning_rate * step_pred

        return scores

    def _predict(self, x: Features) -> TargetValues:
        raw = self._decision_function(x)
        class_indices = np.argmax(raw, axis=1)
        return self.classes_[class_indices]

    def _predict_proba(self, x: Features) -> Probs2D:
        raw = self._decision_function(x)
        return self._softmax(raw)

    def _predict_log_proba(self, x: Features) -> Probs2D:
        proba = self._predict_proba(x)
        proba_clip = np.clip(proba, 1e-15, 1.0 - 1e-15)
        return np.log(proba_clip)

    @_validate_params
    def fit(
        self, x: Features, y: TargetValues, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            if sample_weight is None:
                sample_weight = np.ones(x.shape[0], dtype=np.float64)

            match self.loss:
                case "log_loss":
                    self.loss_fn_ = self._loss_log_loss
                    self.grad_fn_ = self._grad_log_loss
                    self.gamma_fn_ = self._gamma_log_loss
                case "exponential":
                    self.loss_fn_ = self._loss_exponential
                    self.grad_fn_ = self._grad_exponential
                    self.gamma_fn_ = self._gamma_exponential

            match self.init:
                case None:
                    self.init_ = DummyClassifier(
                        strategy="prior", verbose=VerboseLevel.SILENT
                    )
                case "zero":
                    self.init_ = self._ZeroLogProbaInit()
                case BaseClassifier():
                    self.init_ = self.init

            if self.warm_start:
                if self.n_estimators_ is None:
                    msg = "The number of currently fitted estimators is zero. Fit the ensemble before running with 'warm_start'."
                    scope_logger.critical(msg)
                    raise ValueError(msg)
                if self.n_estimators_ > self.n_estimators:
                    msg = "The number of currently fitted estimators exceeds the specified number of estimators."
                    scope_logger.critical(msg)
                    raise ValueError(msg)

            self._fit(x, y, sample_weight)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(self, x: Features, y: TargetValues, sample_weight: Samples1D) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_samples, n_features = x.shape
            classes = np.unique(y)
            n_classes = len(classes)
            self.classes_ = classes
            self.n_classes_ = n_classes

            if not self.warm_start:
                self.estimators_ = []
                if self.n_iter_no_change is not None:
                    val_n_samples = int(self.validation_fraction * n_samples)
                    train_n_samples = n_samples - val_n_samples
                    indices = np.arange(n_samples)
                    self._rng.shuffle(indices)
                    self.val_indices_ = indices[:val_n_samples]
                    self.train_indices_ = indices[val_n_samples:]
                else:
                    train_n_samples = n_samples
                    self.train_indices_ = np.arange(n_samples)
            else:
                if self.n_iter_no_change is not None:
                    train_n_samples = len(self.train_indices_)
                else:
                    train_n_samples = n_samples

            train_indices = self.train_indices_
            val_indices = (
                self.val_indices_ if self.n_iter_no_change is not None else None
            )

            if self.warm_start:
                y_pred = self._predict(x[train_indices])
                if self.n_iter_no_change is not None:
                    y_pred_val = self._predict(x[val_indices])
                    self.oob_scores_ = (
                        self.oob_scores_.tolist() if self.oob_scores_ else []
                    )
                    self.oob_improvement_ = (
                        self.oob_improvement_.tolist() if self.oob_improvement_ else []
                    )
                self.train_score_ = self.train_score_.tolist()
            else:
                self.init_.fit(
                    x[train_indices], y[train_indices], sample_weight[train_indices]
                )
                y_pred = self.init_.predict_log_proba(x[train_indices])

                if self.n_iter_no_change is not None:
                    y_pred_val = self.init_.predict_log_proba(x[val_indices])
                self.oob_scores_ = []
                self.oob_improvement_ = []
                self.n_estimators_ = 0
                self.train_score_ = []

            if self.n_iter_no_change is not None:
                best_cost = self.loss_fn_(y[val_indices], y_pred_val)
            else:
                best_cost = np.inf

            n_iter_no_change = 0

            pbar = tqdm(
                desc="Training regressors...",
                total=self.n_estimators,
                mininterval=0.5,
                disable=self.verbose == VerboseLevel.SILENT,
            )

            start_idx = self.n_estimators_
            for _ in range(start_idx, self.n_estimators):
                if self.subsample < 1.0:
                    cur_n_samples = int(self.subsample * train_n_samples)
                    positions = np.arange(train_n_samples)
                    self._rng.shuffle(positions)

                    cur_pos = positions[:cur_n_samples]
                    oob_pos = positions[cur_n_samples:]
                    cur_indices = train_indices[cur_pos]
                    oob_indices = train_indices[oob_pos]
                else:
                    cur_pos = np.arange(train_n_samples)
                    cur_indices = train_indices
                    oob_pos = None
                    oob_indices = None

                _x, _y, _weight, _y_pred = (
                    x[cur_indices],
                    y[cur_indices],
                    sample_weight[cur_indices],
                    y_pred[cur_pos],
                )
                r = -self.grad_fn_(_y, _y_pred)

                iter_trees = []
                for c in range(self.n_classes_):
                    r_c = r[:, c]

                    weak_ = DecisionTreeRegressor(
                        min_samples_leaf=self.min_samples_leaf,
                        min_samples_split=self.min_samples_split,
                        min_weight_fraction_leaf=self.min_weight_fraction_leaf,
                        max_depth=self.max_depth,
                        min_impurity_decrease=self.min_impurity_decrease,
                        max_features=self.max_features,
                        verbose=VerboseLevel.SILENT,
                    )
                    weak_.fit(_x, r_c, sample_weight=_weight)
                    node_ids = weak_.apply(_x)
                    unique_ids = np.unique(node_ids)

                    for node_id in unique_ids:
                        mask = node_ids == node_id
                        weak_.value[node_id] = self.gamma_fn_(
                            _y[mask], _y_pred[mask], _weight[mask], c
                        )

                    iter_trees.append(weak_)

                # OOB
                if oob_pos is not None:
                    cost_oob_before = self.loss_fn_(y[oob_indices], y_pred[oob_pos])
                    weak_oob_pred = np.stack(
                        [tree.predict(x[oob_indices]) for tree in iter_trees], axis=1
                    )
                    cost_oob_after = self.loss_fn_(
                        y[oob_indices],
                        y_pred[oob_pos] + self.learning_rate * weak_oob_pred,
                    )

                    self.oob_scores_.append(cost_oob_after)
                    self.oob_improvement_.append(cost_oob_before - cost_oob_after)

                weak_train_pred = np.stack(
                    [tree.predict(x[train_indices]) for tree in iter_trees], axis=1
                )
                y_pred += self.learning_rate * weak_train_pred

                self.estimators_.append(iter_trees)
                self.n_estimators_ += 1
                pbar.update(1)

                self.train_score_.append(self.loss_fn_(y[train_indices], y_pred))

                # stopping criterion
                if self.n_iter_no_change is not None:
                    weak_val_pred = np.stack(
                        [tree.predict(x[val_indices]) for tree in iter_trees], axis=1
                    )
                    y_pred_val += self.learning_rate * weak_val_pred
                    cost = self.loss_fn_(y[val_indices], y_pred_val)

                    if best_cost - cost > self.tol:
                        best_cost = cost
                        n_iter_no_change = 0
                    else:
                        n_iter_no_change += 1

                    if n_iter_no_change == self.n_iter_no_change:
                        msg = f"Stopping criterion reached. Loss failed to improve for {self.n_iter_no_change} iterations. Stopping the training..."
                        scope_logger.warning(msg)
                        break

            pbar.close()

            self.n_features_in_ = n_features
            if self.estimators_:
                self.max_features_ = self.estimators_[-1][0].max_features_

            self.train_score_ = np.array(self.train_score_)
            if self.subsample < 1.0:
                self.oob_scores_ = np.array(self.oob_scores_)
                self.oob_improvement_ = np.array(self.oob_improvement_)
                self.oob_score_ = self.oob_improvement_[-1]

            self.feature_importances_ = np.zeros(n_features)
            if self.estimators_:
                for iter_trees in self.estimators_:
                    for weak in iter_trees:
                        self.feature_importances_ += weak.feature_importances_

                total_importance = self.feature_importances_.sum()
                if total_importance > 0.0:
                    self.feature_importances_ /= total_importance

    def _loss_log_loss(self, y: TargetValues, y_pred: Float2D) -> float:
        n_samples = len(y)
        proba = self._softmax(y_pred)
        proba_clip = np.clip(proba[np.arange(n_samples), y], 1e-15, 1.0 - 1e-15)
        return -np.log(proba_clip).mean()

    def _loss_exponential(self, y: TargetValues, y_pred: Float2D) -> float:
        n_samples = len(y)
        y_one_hot = np.full_like(y_pred, fill_value=-1.0 / (self.n_classes_ - 1))
        y_one_hot[np.arange(n_samples), y] = 1.0
        return np.mean(
            np.exp(-1.0 / self.n_classes_ * np.sum(y_one_hot * y_pred, axis=1))
        )

    def _grad_log_loss(self, y: TargetValues, y_pred: Float2D) -> Gradient2D:
        n_samples = len(y)
        proba = self._softmax(y_pred)
        y_one_hot = np.zeros_like(y_pred)
        y_one_hot[np.arange(n_samples), y] = 1.0
        return proba - y_one_hot

    def _grad_exponential(self, y: TargetValues, y_pred: Float2D) -> Gradient2D:
        n_samples = len(y)
        y_one_hot = np.full_like(y_pred, fill_value=-1.0 / (self.n_classes_ - 1))
        y_one_hot[np.arange(n_samples), y] = 1.0

        weights = np.exp(
            -1.0 / self.n_classes_ * np.sum(y_one_hot * y_pred, axis=1, keepdims=True)
        )
        return -1.0 / self.n_classes_ * y_one_hot * weights

    def _gamma_log_loss(
        self, y: TargetValues, y_pred: Float2D, w: Samples1D, c: NonNegativeInt
    ) -> float:
        proba = self._softmax(y_pred)
        p_c = proba[:, c]
        y_c = (y == c).astype(np.float64)
        numerator = np.sum(w * (y_c - p_c))
        denominator = np.sum(w * p_c * (1.0 - p_c))
        if denominator < 1e-10:
            return 0.0

        return numerator / denominator

    def _gamma_exponential(
        self, y: TargetValues, y_pred: Float2D, w: Samples1D, c: NonNegativeInt
    ) -> float:
        y_one_hot = (y == c).astype(np.float64) * self.n_classes_ - 1.0
        margin = np.sum(y_pred, axis=1)
        w_exp = w * np.exp(-margin)

        numerator = np.sum(w_exp * (y_one_hot == 1.0))
        denominator = np.sum(w_exp * (y_one_hot == -1.0))

        if denominator < 1e-10:
            return 0.0

        return (self.n_classes_ - 1) / self.n_classes_ * np.log(numerator / denominator)

    def _softmax(self, z: Float2D) -> Probs2D:
        """
        Numerically stable softmax function to prevent overflow.
        """
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        proba = exp_z / exp_z.sum(axis=1, keepdims=True)
        return proba


class CalibratedClassifier(BaseClassifier):
    """
    Model calibration implementation supporting both binary (Platt) and multi-class (Temperature).

    Args:
        model: The underlying classifier instance whose raw output margins need to be calibrated to provide reliable 'predict_proba' outputs.
        method: The calibration technique to apply. Platt's scaling for binary and Temperature for multi-class
        cv: The number of splits used by KFold cross-validation
        ensemble: Determines the prediction architecture after fitting.
            If True, preserves all 'cv' sub-models trained on cross-validation folds.
            If False, discards the cross-validation fold sub-models after finding the optimal calibration weights. A single final model is instead cloned and fully trained on 100% of the input data.
    """

    _parameter_constraints = {
        "model": [BaseClassifier],
        "method": ["sigmoid", "temperature"],
        "cv": [Interval(int, 2, None, "left")],
        "ensemble": [bool],
    }

    def __init__(
        self,
        model: BaseClassifier,
        method: Literal["sigmoid", "temperature"],
        cv: PositiveInt = 5,
        ensemble: bool = False,
    ) -> None:
        super().__init__(verbose=VerboseLevel.SILENT)
        # ui
        self.model = model
        self.method = method
        self.cv = cv
        self.ensemble = ensemble
        # internal
        self.logistic_ = None
        self.temperature_ = 1.0
        self.models_ = None
        self.classes_ = None

    @_validate_params
    def fit(
        self, x: Features, y: TargetLabels, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)

        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_samples = x.shape[0]
            self.classes_ = np.unique(y)
            n_classes = len(self.classes_)
            is_multiclass = n_classes > 2

            if (is_multiclass and self.method == "sigmoid") or (
                not is_multiclass and self.method == "temperature"
            ):
                msg = f"'{self.method}' was specified, but y with {n_classes} classes was passed."
                scope_logger.critical(msg)
                raise RuntimeError(msg)

            n_models = int(n_classes * (n_classes - 1) / 2) if is_multiclass else 1
            self.models_ = []
            kfold = KFold(n_splits=self.cv, shuffle=True)

            # out-of-fold scores
            scores = np.zeros((n_samples, n_models))
            fold_models = []
            for train_index, test_index in kfold.split(x):
                model = copy.deepcopy(self.model)
                if hasattr(model, "probability"):
                    model.probability = False

                weights = (
                    sample_weight[train_index] if sample_weight is not None else None
                )
                model.fit(x[train_index], y[train_index], weights)

                fold_scores = model.decision_function(x[test_index])
                if fold_scores.ndim == 1:
                    scores[test_index, 0] = fold_scores
                else:
                    scores[test_index, :] = fold_scores

                fold_models.append(model)

            if is_multiclass:
                self.temperature_ = self._optimize_temperature(scores, y)
            else:
                self.logistic_ = LogisticRegressionBinary(verbose=VerboseLevel.SILENT)
                self.logistic_.fit(scores[:, 0:1], y, sample_weight)

            if self.ensemble:
                self.models_ = fold_models
            else:
                model = copy.deepcopy(self.model)
                if hasattr(model, "probability"):
                    model.probability = False

                model.fit(x, y, sample_weight)
                self.models_ = [model]

            self.is_fitted_ = True
            return self

    def _optimize_temperature(self, scores: np.ndarray, y: np.ndarray) -> float:
        """
        Optimizes the temperature T by minimizing Negative Log-Likelihood (NLL).
        """
        logits = self._convert_ovo_to_logits(scores)
        _, y_indices = np.where(y[:, np.newaxis] == self.classes_)

        def nll_loss(t):
            scaled_logits = logits / t[0]
            proba = self._softmax(scaled_logits)
            # to avoid log(0)
            true_proba = proba[np.arange(len(y)), y_indices]
            true_proba = np.clip(true_proba, 1e-15, 1.0 - 1e-15)
            return -np.log(true_proba).mean()

        # optimize T starting from 1.0
        res = opt.minimize(nll_loss, x0=[1.0], bounds=[(1e-2, 10.0)], method="L-BFGS-B")
        return float(res.x.item())

    def _softmax(self, z: Logits1D) -> Probs2D:
        """
        Numerically stable softmax function to prevent overflow.
        """
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        proba = exp_z / exp_z.sum(axis=1, keepdims=True)
        return proba

    def _convert_ovo_to_logits(self, scores: np.ndarray) -> np.ndarray:
        """
        Aggregates One-vs-One decision scores into a logit-like matrix for Softmax.
        Each OvO score (i vs j) contributes positively to class i and negatively to class j.
        """
        n_samples = scores.shape[0]
        n_classes = len(self.classes_)

        logits = np.zeros((n_samples, n_classes))
        col_idx = 0
        for i in range(n_classes):
            for j in range(i + 1, n_classes):
                # boundary for class i vs class j
                boundary_scores = scores[:, col_idx]
                logits[:, i] -= boundary_scores
                logits[:, j] += boundary_scores
                col_idx += 1
        return logits

    def _decision_function(self, x: Features) -> Samples1D:
        """
        Returns the average decision function across all CV folds.
        """
        if self.ensemble:
            return np.mean(
                [model.decision_function(x) for model in self.models_], axis=0
            )
        else:
            return self.models_[0].decision_function(x)

    def _predict(self, x: Features) -> TargetLabels:
        proba = self._predict_proba(x)
        return self.classes_[np.argmax(proba, axis=-1)]

    def _predict_proba(self, x: Features) -> Probs2D:
        scores = self._decision_function(x)

        if len(self.classes_) > 2:
            logits = self._convert_ovo_to_logits(scores)
            return self._softmax(logits / self.temperature_)
        else:
            if scores.ndim == 1:
                scores = scores[:, np.newaxis]
            return self.logistic_.predict_proba(scores[:, 0:1])

    def _predict_log_proba(self, x: Features) -> Probs2D:
        proba = self._predict_proba(x)
        proba = np.log(np.clip(proba, 1e-15, 1.0 - 1e-15))
        return proba


# ====================================================
# CLUSTERING
# ====================================================


class KMeans(BaseClusterer):
    """
    K-means implementation.

    Args:
        n_clusters: the number of clusters to form
        init: method for initialization
        n_init: number of times the k-means algorithm is run with different centroid seeds
        max_iter: maximum number of iterations of the k-means algorithm for a single run
        tol: relative tolerance with regards to Frobenius norm of the difference in the cluster centers of two consecutive iterations to declare convergence
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    @dataclass(slots=True, frozen=True)
    class IterFit:
        inertia: float = np.inf
        clusters: Float2D | None = None
        labels: Int1D | None = None
        n_iter: NonNegativeInt | None = None

    @dataclass(slots=True, frozen=True)
    class IterInit:
        inertia: float = np.inf
        cluster_index: NonNegativeInt | None = None

    _parameter_constraints = {
        "n_clusters": [Interval(int, 1, None, "left")],
        "init": ["k-means++", "random", Callable, np.ndarray],
        "n_init": ["auto", Interval(int, 1, None, "left")],
        "max_iter": [Interval(int, 1, None, "left")],
        "tol": [Interval(float, 0.0, None, "neither")],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        n_clusters: PositiveInt = 8,
        init: Literal["k-means++", "random"] | Callable | np.ndarray = "k-means++",
        n_init: Literal["auto"] | PositiveInt = "auto",
        max_iter: PositiveInt = 300,
        tol: NonNegativeFloat = 0.0001,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose, random_state)
        # internally created
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = None
        self._init_fn = None
        # ui
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol

    def predict(self, x: Features) -> ClusterLabels:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self._predict(x)

    def _predict(self, x: Features) -> ClusterLabels:
        """
        Returns:
            labels: indices of clusters assigned; shape (n_samples,)
        """
        distance = pairwise_distances(x, self.cluster_centers_, metric="euclidean")
        labels = np.argmin(distance, axis=1)
        return labels

    def transform(self, x: Features) -> Float2D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self._transform(x)

    def _transform(self, x: Features) -> Float2D:
        """
        Returns:
            distance: Euclidean distance
        """
        distance = pairwise_distances(x, self.cluster_centers_, metric="euclidean")
        return distance

    def fit_transform(
        self, x: Features, y: None = None, sample_weight: Samples1D | None = None
    ) -> Float2D:
        self.fit(x, y, sample_weight)
        return self._transform(x)

    @_validate_params
    def fit(
        self, x: Features, y: None = None, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            n_samples, n_features = x.shape
            if sample_weight is None:
                sample_weight = np.ones(n_samples, dtype=np.float64)

            # center data (numerical stability) with weighting
            x_mean = np.average(x, axis=0, weights=sample_weight)
            _x = x - x_mean

            match self.init:
                case "k-means++":
                    self._init_fn = lambda x: self._init_kmeans_pp(x, sample_weight)
                case "random":
                    self._init_fn = self._init_random
                case np.ndarray() as init_arr if (
                    init_arr.ndim == 2
                    and init_arr.shape
                    == (
                        self.n_clusters,
                        n_features,
                    )
                ):
                    self._init_fn = lambda _: self.init
                case _ if callable(self.init):
                    self._init_fn = self.init
                case _:
                    msg = f"Expected 'k-means++', 'random', np.ndarray or callable, got {self.init} instead."
                    raise ValueError(msg)

            match self.n_init:
                case "auto":
                    if isinstance(self.init, str) and self.init == "random":
                        self._n_init = 10
                    else:
                        self._n_init = 1
                case int():
                    self._n_init = self.n_init
                case _:
                    msg = f"Expected 'auto' or int, got {self.n_init} instead."
                    raise ValueError(msg)

            inertia, clusters, labels, n_iter = self._fit_lloyd(_x, sample_weight)
            self.cluster_centers_ = clusters + x_mean
            self.labels_ = labels
            self.inertia_ = inertia
            self.n_iter_ = n_iter

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit_lloyd(
        self, x: Features, sample_weight: Samples1D
    ) -> tuple[float, Float2D, Int1D, NonNegativeInt]:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_samples, n_features = x.shape

            # run k-means
            best_iter = self.IterFit()
            for i in range(self._n_init):
                clusters, labels = (
                    np.zeros((self.n_clusters, n_features), dtype=np.float64),
                    np.zeros((n_samples), dtype=np.int64),
                )

                clusters = self._init_fn(x)

                scope_logger.info(f"Initialization {i} complete.")

                # run iteration (lloyd)
                for j in range(self.max_iter):
                    # compute distance for each centroid
                    # pick centroid for each sample based on the least distance
                    distance = pairwise_distances(x, clusters, metric="euclidean")
                    labels = np.argmin(distance, axis=1)

                    # recalculate clusters
                    clusters_old = copy.deepcopy(clusters)
                    for k in range(self.n_clusters):
                        mask_c = labels == k
                        if mask_c.any():
                            clusters[k] = np.average(
                                x[mask_c], axis=0, weights=sample_weight[mask_c]
                            )
                        else:
                            index = self._rng.integers(0, n_samples)
                            clusters[k] = x[index]

                    distance = pairwise_distances(x, clusters, metric="euclidean")
                    distance_nearest = distance.min(axis=1)
                    inertia = (sample_weight * distance_nearest**2).sum()

                    cur_iter = self.IterFit(inertia, clusters, labels, j + 1)

                    scope_logger.debug(f"Iteration: {j} | Inertia: {inertia}")

                    convergence = np.linalg.norm(clusters - clusters_old) < self.tol
                    if convergence:
                        scope_logger.info(
                            f"Converged at iteration {j}: strict convergence."
                        )
                        break

                if cur_iter.inertia < best_iter.inertia:
                    best_iter = copy.deepcopy(cur_iter)

            scope_logger.info(f"Best inertia: {best_iter.inertia:4f}")

            return (
                best_iter.inertia,
                best_iter.clusters,
                best_iter.labels,
                best_iter.n_iter,
            )

    def _init_kmeans_pp(
        self,
        x: Features,
        sample_weight: Samples1D,
        n_trials: NonNegativeInt | None = None,
    ) -> Float2D:
        """
        Greedy k-means++ algorithm implementation. Analogous to sklearn's.

        Returns:
            clusters: np.ndarray; shape (n_clusters, n_features)
        """
        n_samples, n_features = x.shape

        if n_trials is None:
            n_trials = 2 + int(np.log(self.n_clusters))

        clusters = np.zeros((self.n_clusters, n_features), dtype=np.float64)

        # assign the first cluster
        p_init = sample_weight / sample_weight.sum()
        cluster_index = self._rng.choice(n_samples, p=p_init)
        clusters[0] = x[cluster_index]

        for i in range(1, self.n_clusters):
            best_iter = self.IterInit()
            for _ in range(n_trials):
                # temporary assign a new cluster
                distance = pairwise_distances(x, clusters[:i], metric="euclidean")
                distance_nearest = distance.min(axis=1)
                distance_nearest_square = sample_weight * distance_nearest**2
                # identical points case
                sum_dist = distance_nearest_square.sum()
                if sum_dist == 0:
                    p = np.ones(n_samples) / n_samples
                else:
                    p = distance_nearest_square / sum_dist

                cluster_index = self._rng.choice(n_samples, p=p)
                clusters[i] = x[cluster_index]

                # calculate inertia using all assigned clusters
                distance = pairwise_distances(x, clusters[: i + 1], metric="euclidean")
                distance_nearest = distance.min(axis=1)
                inertia = (sample_weight * distance_nearest**2).sum()
                if inertia < best_iter.inertia:
                    best_iter = self.IterInit(inertia, cluster_index)

            # assign a new cluster based on the lowest inertia
            cluster_index = best_iter.cluster_index
            clusters[i] = x[cluster_index]

        return clusters

    def _init_random(self, x: Features) -> Float2D:
        """
        Returns:
            clusters: np.ndarray; shape (n_clusters, n_features)
        """
        n_samples, n_features = x.shape

        clusters = np.zeros((self.n_clusters, n_features), dtype=np.float64)
        cluster_indices = self._rng.choice(
            np.arange(n_samples), replace=False, size=self.n_clusters
        )
        clusters = x[cluster_indices]

        return clusters

    def _score(
        self, x: Features, y: None = None, sample_weight: Samples1D | None = None
    ) -> float:
        """
        Opposite of the value of x on the K-means objective.

        Returns:
            Opposite of the inertia
        """
        distance = pairwise_distances(x, self.cluster_centers_, metric="euclidean")
        distance_nearest = distance.min(axis=1)
        inertia = (sample_weight * distance_nearest**2).sum()
        return -inertia


class GaussianMixture(BaseClusterer):
    """
    Mixture of Gaussians implementation via EM algorithm.

    Args:
        n_components: the number of mixture components
        covariance_type: the type of covariance parameters to use
            'full': each component has its own general covariance matrix
            'tied': all components share the same general covariance matrix
            'diag': each component has its own diagonal covariance matrix
            'spherical': each component has its own single variance
        tol: the convergence threshold for EM
        reg_covar: regularization added to the diagonal of covariance
        max_iter: the number of EM iterations to perform
        n_init: the number of initializations to perform (the best results are kept)
        init_params: the method used to initialize the weights, the means and the precisions
            'kmeans': responsibilities are initialized using kmeans
            'k-means++': use the k-means++ method to initialize
            'random': responsibilities are initialized randomly
            'random_from_data': initial means are randomly selected data points
        weights_init: the user-provided initial weights; if None, weights are initialized using the 'init_params' method
        means_init: the user-provided initial means; if None, means are initialized using the 'init_params' method
        precisions_init: the user-provided initial precisions (inverse of the covariance matrices); if None, precisions are initialized using the 'init_params' method. The shape depends on 'covariance_type'
        random_state: controls the randomness of the estimator
        verbose: verbosity level
        verbose_interval: number of iteration done before the next info-logging
    """

    @dataclass(slots=True, frozen=True)
    class FitIter:
        lower_bound_: float = -np.inf
        lower_bounds_: list[float] | None = None
        converged: bool | None = None
        means: Float2D | None = None
        weights: Float1D | None = None
        covariances: np.ndarray | None = None
        precisions: np.ndarray | None = None
        precisions_cholesky: np.ndarray | None = None
        n_iter: NonNegativeInt | None = None

    _parameter_constraints = {
        "n_components": [Interval(int, 1, None, "left")],
        "covariance_type": ["full", "tied", "diag", "spherical"],
        "tol": [Interval(float, 0.0, None, "left")],
        "reg_covar": [Interval(float, 0.0, None, "neither")],
        "max_iter": [Interval(int, 1, None, "left")],
        "n_init": [Interval(int, 1, None, "left")],
        "init_params": ["kmeans", "k-means++", "random", "random_from_data"],
        "weights_init": [Float1D, None],
        "means_init": [Float2D, None],
        "precisions_init": [np.ndarray, None],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
        "verbose_interval": [Interval(int, 1, None, "left")],
    }

    def __init__(
        self,
        n_components: PositiveInt = 1,
        covariance_type: Literal["full", "tied", "diag", "spherical"] = "full",
        tol: NonNegativeFloat = 0.001,
        reg_covar: NonNegativeFloat = 1e-06,
        max_iter: PositiveInt = 100,
        n_init: PositiveInt = 1,
        init_params: Literal[
            "kmeans", "k-means++", "random", "random_from_data"
        ] = "kmeans",
        weights_init: Float1D | None = None,
        means_init: Float2D | None = None,
        precisions_init: np.ndarray | None = None,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
        verbose_interval: PositiveInt = 10,
    ):
        super().__init__(verbose, random_state)
        # internally created
        self.weights_ = None
        self.means_ = None
        self.covariances_ = None
        self.precisions_ = None
        self.precisions_cholesky_ = None
        self.converged_ = None
        self.n_iter_ = None
        self.lower_bound_ = None
        self.lower_bounds_ = None
        # ui
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.tol = tol
        self.reg_covar = reg_covar
        self.max_iter = max_iter
        self.n_init = n_init
        self.init_params = init_params
        self.weights_init = weights_init
        self.means_init = means_init
        self.precisions_init = precisions_init
        self.verbose_interval = verbose_interval

    def _init_fn(
        self, x: Features
    ) -> tuple[Float2D, Float1D, np.ndarray, np.ndarray, np.ndarray]:
        n_samples, n_features = x.shape

        means = None
        if self.means_init is not None:
            means = self.means_init
        elif self.init_params in ["kmeans", "k-means++"]:
            kmeans = KMeans(
                self.n_components,
                init="k-means++",
                random_state=self._rng,
                verbose=VerboseLevel.SILENT,
            )

            means = None
            match self.init_params:
                case "kmeans":
                    kmeans.fit(x)
                    means = kmeans.cluster_centers_
                case "k-means++":
                    means = kmeans._init_kmeans_pp(
                        x, np.ones(n_samples, dtype=np.float64)
                    )

        elif self.init_params == "random_from_data":
            indices = self._rng.choice(n_samples, replace=False, size=self.n_components)
            means = x[indices]

        distance = pairwise_distances(x, means, metric="euclidean")
        labels = np.argmin(distance, axis=1)

        weights = None
        if self.weights_init is not None:
            weights = self.weights_init
        else:
            priors = np.array([(labels == j).sum() for j in range(self.n_components)])
            weights = priors / priors.sum()

        covariances = np.zeros((self.n_components, n_features, n_features))
        if self.covariance_type == "tied":
            # shared covariance
            if n_samples < 2:
                cov = np.eye(n_features)
            else:
                cov = np.cov(x.T)

            cov += np.eye(n_features) * self.reg_covar
            covariances = np.tile(cov, (self.n_components, 1, 1))
        else:
            for j in range(self.n_components):
                points = x[labels == j]
                if points.shape[0] < 2:
                    cov = np.eye(n_features)
                else:
                    cov = np.cov(points.T)

                cov += np.eye(n_features) * self.reg_covar
                if self.covariance_type == "diag":
                    cov = np.diag(np.diag(cov))
                elif self.covariance_type == "spherical":
                    var = np.trace(cov) / n_features
                    cov = np.eye(n_features) * var
                covariances[j] = cov

        precisions = None
        if self.precisions_init is not None:
            precisions = self.precisions_init
        else:
            precisions = np.zeros_like(covariances)

        precisions_cholesky = np.zeros_like(precisions)
        for k in range(self.n_components):
            if self.precisions_init is None:
                precisions[k] = np.linalg.inv(covariances[k])
            precisions_cholesky[k] = np.linalg.cholesky(precisions[k])

        return means, weights, covariances, precisions, precisions_cholesky

    def predict(self, x: Features) -> ClusterLabels:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self._predict(x)

    def _predict(self, x: Features) -> ClusterLabels:
        log_joint = self._predict_joint_log_proba(x)
        preds = log_joint.argmax(axis=1)

        return preds

    def predict_proba(self, x: Features) -> Probs2D:
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        return self._predict_proba(x)

    def _predict_proba(self, x: Features) -> Probs2D:
        """
        Returns cluster assignment probabilities (soft labels); shape (n_samples, n_clusters)
        """
        log_joint = self._predict_joint_log_proba(x)
        log_marginal = np.logaddexp.reduce(log_joint, axis=1)
        log_posterior = log_joint - log_marginal[:, np.newaxis]
        proba = np.exp(log_posterior)

        return proba

    def _predict_joint_log_proba(self, x: Features) -> Probs2D:
        log_gaussians = self._get_log_gaussian(
            x, self.means_, self.precisions_cholesky_
        )
        eps = 1e-10  # numerical stability
        log_weights = np.log(self.weights_ + eps)
        log_joint = log_gaussians + log_weights[np.newaxis, :]

        return log_joint

    @_validate_params({"n_samples": [Interval(1, None, "left")]})
    def sample(self, n_samples: PositiveInt = 1) -> tuple[Features, ClusterLabels]:
        """
        Generate random samples from the fitted Gaussian distribution.

        Returns:
          x: randomly generated features
          labels: component labels (hard labels); shape (n_samples,)
        """
        self._check_is_fitted()

        n_features = self.means_.shape[1]
        labels = self._rng.choice(
            np.arange(self.n_components), p=self.weights_, size=n_samples
        )
        x = np.zeros((n_samples, n_features))
        for k in range(self.n_components):
            mask_k = labels == k
            if mask_k.any():
                x[mask_k] = self._rng.multivariate_normal(
                    mean=self.means_[k], cov=self.covariances_[k], size=mask_k.sum()
                )

        return x, labels

    def fit_predict(self, x: Features, y: None = None) -> ClusterLabels:
        self.fit(x, y)
        return self._predict(x)

    @_validate_params
    def fit(self, x: Features, y: None = None) -> Self:
        x, y, _ = self._validate_data(x, y, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            self._fit(x)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(self, x: Features) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_samples, n_features = x.shape

            best_iter = self.FitIter()
            for i in range(self.n_init):
                time_init_start = time.perf_counter()

                means, weights, covariances, precisions, precisions_cholesky = (
                    self._init_fn(x)
                )

                scope_logger.debug(f"Initialization {i}")

                # run iteration
                converged = False
                lower_bounds = []
                prev_log_ll = -np.inf
                cur_iter = self.FitIter()
                for j in range(self.max_iter):
                    time_iter_start = time.perf_counter()
                    # E-step
                    log_gaussians = self._get_log_gaussian(
                        x, means, precisions_cholesky
                    )
                    ## logs and eps for numerical stability
                    eps = 1e-10
                    log_joint = log_gaussians + np.log(weights[np.newaxis, :] + eps)
                    log_marginal = np.logaddexp.reduce(log_joint, axis=1)
                    log_posterior = log_joint - log_marginal[:, np.newaxis]
                    sample_weights = np.exp(log_posterior)
                    # M-step
                    weights = sample_weights.sum(axis=0) / n_samples
                    means = (sample_weights.T @ x) / sample_weights.sum(axis=0)[
                        :, np.newaxis
                    ]
                    for k in range(self.n_components):
                        x_centered = x - means[k]
                        covariances[k] = (
                            sample_weights[:, k][:, np.newaxis] * x_centered
                        ).T @ x_centered
                        covariances[k] /= sample_weights[:, k].sum()
                        # regularization
                        covariances[k] += (
                            np.eye(n_features, n_features) * self.reg_covar
                        )

                        precisions[k] = np.linalg.inv(covariances[k])
                        precisions_cholesky[k] = np.linalg.cholesky(precisions[k])

                    # convergence check
                    log_likelihood = log_marginal.sum() / n_samples  # per sample
                    lower_bounds.append(log_likelihood)
                    ll_change = log_likelihood - prev_log_ll
                    if ll_change < self.tol:
                        converged = True
                    prev_log_ll = log_likelihood

                    cur_iter = self.FitIter(
                        log_likelihood,
                        lower_bounds,
                        converged,
                        means,
                        weights,
                        covariances,
                        precisions,
                        precisions_cholesky,
                        j + 1,
                    )
                    time_iter_end = time.perf_counter()

                    if (j + 1) % self.verbose_interval == 0:
                        tab_short = "  "
                        log = f"{tab_short}Iteration: {j + 1} | Duration: {(time_iter_end - time_iter_start):.4f}s | Log-likelihood change {ll_change:.4f}"
                        scope_logger.debug(log)

                    if converged:
                        break

                time_init_end = time.perf_counter()

                log = ""
                if cur_iter.converged:
                    log += "Initialization converged"
                else:
                    log += "Initialization did not converge"
                log += f" | Duration: {(time_init_end - time_init_start):.4f}s | Lower bound: {cur_iter.lower_bound_:.4f}"
                scope_logger.info(log)

                if cur_iter.lower_bound_ > best_iter.lower_bound_:
                    best_iter = copy.deepcopy(cur_iter)

            if not best_iter.converged:
                scope_logger.warning(
                    "Best performing initialization did not converge. Try different init parameters, or increase max_iter, tol, or check for degenerate data."
                )

            self.lower_bound_ = best_iter.lower_bound_
            self.lower_bounds_ = best_iter.lower_bounds_
            self.converged_ = best_iter.converged
            self.means_ = best_iter.means
            self.weights_ = best_iter.weights
            self.covariances_ = best_iter.covariances
            self.precisions_ = best_iter.precisions
            self.precisions_cholesky_ = best_iter.precisions_cholesky
            self.n_iter_ = best_iter.n_iter

    def _get_log_gaussian(
        self, x: Features, means: Float2D, precisions_cholesky: np.ndarray
    ) -> Float2D:
        """
        Logarithmic implementation of Gaussian PDF.

        Returns:
            Per component log-likelihood/densities; shape (n_samples, n_components)
        """
        n_samples, n_features = x.shape
        log_gaussians = np.zeros((self.n_components, n_samples))
        for k in range(self.n_components):
            x_centered = x - means[k]
            # it's inv_L, given, that precisions are inv_cov
            inv_L = precisions_cholesky[k]
            # efficient det computation for Cholesky
            # non-log variant: np.prod(L_ii ** 2)
            log_det = 2 * np.sum(np.log(np.diag(inv_L)))
            # Mahalanobis distance for Cholesky (log)
            mhd = np.sum((x_centered @ inv_L.T) ** 2, axis=1)
            norm_const = -0.5 * n_features * np.log(2 * np.pi) + 0.5 * log_det
            log_gaussians[k] = norm_const - 0.5 * mhd
        return log_gaussians.T

    def _score(self, x: Features, y: None = None):
        """
        Compute the per-sample average log-likelihood of the given data x.

        Returns:
            Log-likelihood of x under the Gaussian mixture model
        """
        n_samples = len(x)
        log_gaussians = self._get_log_gaussian(
            x, self.means_, self.precisions_cholesky_
        )
        # logs and eps for numerical stability
        eps = 1e-10
        log_joint = log_gaussians + np.log(self.weights_[np.newaxis, :] + eps)
        log_marginal = np.logaddexp.reduce(log_joint, axis=1)
        log_likelihood = log_marginal.sum() / n_samples
        return log_likelihood


class DBSCAN(BaseClusterer):
    """
    Density-Based Spatial Clustering of Applications with Noise (DBSCAN) implementation.
    Adheres to sklearn API (doesn't support 'algorithm', 'leaf_size', 'n_jobs')

    Args:
        eps: The maximum distance between two samples for one to be considered as in the neighborhood of the other. Smaller values generally lead to more clusters.
        min_samples: The number of samples (or total weight) in a neighborhood for a point to be considered as a core point. This includes the point itself. If min_samples is set to a higher value, DBSCAN will find denser clusters, whereas if it is set to a lower value, the found clusters will be more sparse.
        metric: The metric to use when calculating distance between instances in a feature array. If metric is 'precomputed', X is assumed to be a distance matrix and must be square.
        metric_params: Additional keyword arguments for the metric function.
        p: The power of the Minkowski metric to be used to calculate distance between points. If None, then p=2 (equivalent to the Euclidean distance).
        verbose: verbosity level
    """

    _parameter_constraints = {
        "eps": [Interval(float, 0.0, None, "left")],
        "min_samples": [Interval(int, 1, None, "left")],
        "metric": [MetricType],
        "metric_params": [dict, None],
        "p": [Interval(float, 0.0, None, "neither"), None],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        eps: NonNegativeFloat = 0.5,
        min_samples: PositiveInt = 5,
        metric: MetricType = "euclidean",
        metric_params: dict | None = None,
        p: PositiveFloat | None = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose)
        # internally created
        self.core_sample_indices_ = None
        self.components_ = None
        self.labels_ = None
        self.n_features_in_ = None
        self.p_ = None
        # ui
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        self.metric_params = metric_params
        self.p = p

    def fit_predict(
        self, x: Features, y: None = None, sample_weight: Samples1D | None = None
    ) -> ClusterLabels:
        self.fit(x, y, sample_weight)
        return self.labels_

    @_validate_params
    def fit(
        self, x: Features, y: None = None, sample_weight: Samples1D | None = None
    ) -> Self:
        x, y, sample_weight = self._validate_data(x, y, sample_weight, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            n_samples = x.shape[0]

            if sample_weight is None:
                sample_weight = np.ones(n_samples, dtype=np.float64)

            if self.p is None:
                self.p_ = 2.0
            else:
                self.p_ = self.p

            self._fit(x, y, sample_weight)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(self, x: Features, y: None, sample_weight: Samples1D) -> None:
        n_samples, n_features = x.shape

        if self.metric_params is None:
            metric_params = {"p": self.p_}
        else:
            metric_params = self.metric_params

        distance = pairwise_distances(x, y=None, metric=self.metric, **metric_params)

        self.core_sample_indices_ = []
        self.labels_ = np.full(n_samples, fill_value=-1)  # init all as noise
        cur_cluster = 0

        pbar = tqdm(
            desc="Running DBSCAN...",
            total=n_samples,
            mininterval=0.5,
            disable=self.verbose == VerboseLevel.SILENT,
        )

        visited = np.zeros(n_samples, dtype=bool)
        for i in range(n_samples):
            if visited[i]:
                continue

            visited[i] = True
            pbar.update(1)

            neighbor_mask = distance[i] < self.eps
            if sample_weight[neighbor_mask].sum() < self.min_samples:
                continue

            self.core_sample_indices_.append(i)
            self.labels_[i] = cur_cluster

            # check neighboring points
            eval_queue = deque(np.flatnonzero(neighbor_mask))
            while eval_queue:
                point_idx = eval_queue.popleft()

                if not visited[point_idx]:
                    visited[point_idx] = True
                    pbar.update(1)

                    sub_neighbor_mask = distance[point_idx] < self.eps
                    if sample_weight[sub_neighbor_mask].sum() >= self.min_samples:
                        self.core_sample_indices_.append(point_idx)

                        for neighbor_idx in np.flatnonzero(sub_neighbor_mask):
                            if not visited[neighbor_idx]:
                                eval_queue.append(neighbor_idx)

                # assign cluster only if the point was noisy
                if self.labels_[point_idx] == -1:
                    self.labels_[point_idx] = cur_cluster

            cur_cluster += 1

        pbar.close()

        self.core_sample_indices_ = np.array(
            sorted(self.core_sample_indices_), dtype=np.int64
        )
        if self.core_sample_indices_.size > 0:
            self.components_ = x[self.core_sample_indices_]
        else:
            self.components = np.array([])

        self.n_features_in_ = n_features


# ====================================================
# DIMENSIONALITY REDUCTION
# ====================================================


class FactorAnalysis(BaseProjection):
    """
    Factor Analysis implementation via EM algorithm.
    Adheres to sklearn's ui (not completely)
        sklearn uses SVD based approach which makes some of the ui meaningless in the context of full EM based implementation
        Post processing ('rotation') is not implemented (may be added in the future)

    Args:
        n_components: dimensionality of latent space, the number of components of x that are obtained after transform; if None, n_components is set to the number of features
        tol: stopping tolerance for log-likelihood increase
        max_iter: maximum number of iterations
        n_init: the number of times the EM algorithm is run; the best iteration based on log-likelihood is picked
        noise_variance_init: the initial guess of the noise variance for each feature; if None, it defaults to np.ones(n_features)
        random_state: controls the randomness of the estimator
        verbose: verbosity level
        verbose_interval: number of iteration done before the next info-logging
    """

    @dataclass(slots=True, frozen=True)
    class FitIter:
        log_ll: float = -np.inf
        loglike_: list[float] | None = None
        converged: bool | None = None
        means: Features1D | None = None
        psi: Features1D | None = None
        Lambda: Float2D | None = None
        n_iter: NonNegativeInt | None = None

    _parameter_constraints = {
        "n_components": [Interval(int, 1, None, "left"), None],
        "tol": [Interval(float, 0.0, None, "left")],
        "max_iter": [Interval(int, 1, None, "left")],
        "n_init": [Interval(int, 1, None, "left")],
        "noise_variance_init": [Features1D, None],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
        "verbose_interval": [Interval(int, 1, None, "left")],
    }

    def __init__(
        self,
        n_components: PositiveInt | None = None,
        tol: NonNegativeFloat = 0.01,
        max_iter: PositiveInt = 1000,
        n_init: PositiveInt = 1,
        noise_variance_init: Features1D | None = None,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
        verbose_interval: PositiveInt = 10,
    ):
        super().__init__(verbose, random_state)
        # internally created
        self.components_ = None
        self.loglike_ = None
        self.noise_variance_ = None
        self.n_iter_ = None
        self.mean_ = None
        # ui
        self.n_components = n_components
        self.tol = tol
        self.max_iter = max_iter
        self.n_init = n_init
        self.noise_variance_init = noise_variance_init
        self.verbose_interval = verbose_interval

    def _init_fn(self, x: Features) -> tuple[Features1D, Features1D, Float2D]:
        """
        Computes initial estimates for means, psi and Lambda.

        Returns:
            means: feature-wise means; shape (n_features,)
            psi: noise variance (different for each feature); shape (n_features,)
            Lambda: factor loadings; shape (n_features, n_components)
        """
        n_samples = x.shape[0]
        means = x.mean(axis=0)

        psi = None
        if self.noise_variance_init is None:
            # init sane defaults for noise variance (different from sklearn)
            var_emp = np.var(x - means, axis=0)
            psi = np.minimum(var_emp, np.mean(np.var(x, axis=0)) * 0.5)
        else:
            psi = self.noise_variance_init

        # from Bishop 12.2.1, the initial equation is:
        #   Lambda = EVec_q sqrt(EVal_q - var I) R
        #   where EVec_q - top-q eigenvectors, EVal_q - top-q eigenvalues,
        #       R is an arbitrary orthogonal matrix.
        U, S, Vt = np.linalg.svd(x - means, full_matrices=False)
        EVec_q = Vt[: self.n_components]
        EVal_q = S[: self.n_components] ** 2 / n_samples  # from SVD definition
        var = np.mean(psi)
        # get random orthogonal matrix R (orthonormal)
        A = self._rng.normal(size=(self.n_components, self.n_components))
        R, _ = np.linalg.qr(A)
        sqrt_arg = np.clip(EVal_q - var, 0.0, None)
        Lambda = (EVec_q.T * np.sqrt(sqrt_arg)[np.newaxis, :]) @ R

        if self.noise_variance_init is None:
            # estimate noise, given covariance formula:
            #   cov = Lambda Lambda.T + diag(psi)
            psi = var_emp - np.sum(Lambda**2, axis=1)

        # introduce some noise (randomness)
        # to try to overcome local maxima
        eps = 1e-3
        Lambda += eps * self._rng.normal(size=Lambda.shape)
        if self.noise_variance_init is None:
            psi += eps * np.random.randn(psi.shape[0])
            psi = np.clip(psi, 1e-8, None)

        return means, psi, Lambda

    @_validate_params
    def fit(self, x: Features, y: None = None) -> Self:
        x, y, _ = self._validate_data(x, y, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            n_features = x.shape[1]

            if self.n_components is None:
                self.n_components = n_features

            if not isinstance(self.max_iter, int) or self.max_iter < 1:
                raise ValueError(
                    f"max_iter: Expected an int in the range [1, inf), got {self.max_iter} instead."
                )

            means, psi, Lambda, loglike, n_iter = self._fit(x)
            self.mean_ = means
            self.components_ = Lambda.T  # adhere to sklearn's shape
            self.noise_variance_ = psi
            self.loglike_ = loglike
            self.n_iter_ = n_iter

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(
        self, x: Features
    ) -> tuple[Features1D, Features1D, Float2D, list[float], NonNegativeInt]:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_samples = x.shape[0]

            best_iter = self.FitIter()
            for i in range(self.n_init):
                scope_logger.debug(f"Initialization {i}")

                means, psi, Lambda = self._init_fn(x)

                # doesn't change throughout the fitting
                x_centered = x - means

                # run iteration
                converged = False
                loglike = []
                prev_log_ll = -np.inf
                for j in range(self.max_iter):
                    # E-step
                    Phi = np.diag(psi)
                    cov = Lambda @ Lambda.T + Phi
                    cov = self._get_reg_matrix(cov)
                    _util = Lambda.T @ np.linalg.inv(cov)
                    means_zx = _util @ x_centered.T  # posterior means of z given x
                    cov_zx = (
                        np.eye(self.n_components) - _util @ Lambda
                    )  # posterior covariance of z given x

                    # M-step
                    _util = means_zx @ means_zx.T + cov_zx
                    _util = self._get_reg_matrix(_util)
                    Lambda = x_centered.T @ means_zx.T @ np.linalg.inv(_util)
                    Phi = (
                        x_centered.T @ x_centered
                        - x_centered.T @ means_zx.T @ Lambda.T
                        - Lambda @ means_zx @ x_centered
                        + Lambda @ (means_zx @ means_zx.T + cov_zx) @ Lambda.T
                    )
                    Phi /= n_samples
                    psi = np.diag(Phi)
                    psi = np.maximum(psi, 1e-8)  # numerical stability

                    # convergence check
                    cov = Lambda @ Lambda.T + np.diag(psi)
                    cov = self._get_reg_matrix(cov)
                    log_likelihood = self._get_log_gaussian(x_centered, cov).sum()
                    loglike.append(log_likelihood)
                    ll_change = log_likelihood - prev_log_ll
                    if abs(ll_change) < self.tol:
                        converged = True
                    prev_log_ll = log_likelihood

                    if (j + 1) % self.verbose_interval == 0:
                        scope_logger.debug(
                            f"Iteration: {j + 1} | Log-likelihood change {ll_change:.4f}"
                        )

                    if converged:
                        break

                cur_iter = self.FitIter(
                    loglike[-1], loglike, converged, means, psi, Lambda, j + 1
                )

                log = ""
                if cur_iter.converged:
                    log += "Initialization converged."
                else:
                    log += "Initialization did not converge."
                log += f" | Log-likelihood: {cur_iter.log_ll:.4f}"
                scope_logger.debug(log)

                if cur_iter.log_ll > best_iter.log_ll:
                    best_iter = copy.deepcopy(cur_iter)

            if not best_iter.converged:
                scope_logger.warning(
                    "Best performing initialization did not converge. You might want to increase max_iter."
                )

            means, psi, Lambda, loglike, n_iter = (
                best_iter.means,
                best_iter.psi,
                best_iter.Lambda,
                best_iter.loglike_,
                best_iter.n_iter,
            )

            return means, psi, Lambda, loglike, n_iter

    def get_covariance(self) -> Features2D:
        """
        Estimate data covariance using the model.

        Returns:
            Covariance; shape (n_features, n_features)
        """
        self._check_is_fitted()

        cov = self.components_.T @ self.components_ + np.diag(self.noise_variance_)
        return cov

    def _transform(self, x: Features) -> Float2D:
        """
        Apply dimensionality reduction to x using the model.

        Returns:
            Means of latent variables distributions, given x; shape (n_samples, n_components)
        """
        cov = self.get_covariance()
        cov = self._get_reg_matrix(cov)  # numerical stability
        _util = self.components_ @ np.linalg.inv(cov)
        means_zx = _util @ (x - self.mean_).T  # posterior means of z given x

        return means_zx.T

    def score_samples(self, x: Features) -> Samples1D:
        """
        Compute the log-likelihood of each sample.

        Returns:
            Log-likelihood of each sample under the current model; shape (n_samples,)
        """
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        x_centered = x - self.mean_
        cov = self.get_covariance()
        cov = self._get_reg_matrix(cov)  # numerical stability
        log_likelihood = self._get_log_gaussian(x_centered, cov)

        return log_likelihood

    def score(self, x: Features, y: None = None) -> float:
        """
        Compute the average log-likelihood of the samples.

        Returns:
            Average log-likelihood of the samples under the current model
        """
        self._check_is_fitted()
        x, y, _ = self._validate_data(x, y)
        return np.mean(self.score_samples(x))

    def _get_reg_matrix(self, matrix: Float2D) -> Float2D:
        """
        Try to avoid singularity by regularizing (Wishart prior; technically just a small diagonal jitter).
        Cholesky decomposition can be used instead.
        """
        reg_covar = 1e-6
        matrix = matrix + np.eye(*matrix.shape) * reg_covar
        return matrix

    def _get_log_gaussian(self, x_centered: Features, cov: Features2D) -> Samples1D:
        """
        Logarithmic implementation of Gaussian PDF.

        Returns:
          log_gaussians - log likelihood/densities of shape (n_samples,)
        """
        n_features = x_centered.shape[1]
        cov = self._get_reg_matrix(cov)
        L = np.linalg.cholesky(cov)
        # efficient det computation for Cholesky
        # non-log variant: np.prod(L_ii ** 2)
        log_det = 2 * np.sum(np.log(np.diag(L)))
        # Mahalanobis distance for Cholesky (log)
        y = np.linalg.solve(L, x_centered.T)  # solve is faster than inverse
        mhd = np.sum(y**2, axis=0)
        norm_const = -0.5 * (n_features * np.log(2 * np.pi) + log_det)
        log_gaussians = norm_const - 0.5 * mhd
        return log_gaussians


class PCA(BaseProjection):
    """
    PCA implementation according to Andrew Ng 2018 CS229.
    Emulates PPCA behavior in some methods (noise_variance, score methods).
    Does adhere to sklearn (not completely; sklearn uses scipy SVD methods).

    Args:
        n_components: number of components to keep; if None, n_components is set to the number of features
        use_std: use standard deviation in data processing pipeline
        whiten: whitening removes some information from the transformed signal (the relative variance scales of the components)
            but can sometime improve the predictive accuracy of the downstream estimators by making their data respect some hard-wired assumptions
        verbose: verbosity level
    """

    _parameter_constraints = {
        "n_components": [Interval(int, 1, None, "left"), None],
        "use_std": [bool],
        "whiten": [bool],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        n_components: PositiveInt | None = None,
        use_std: bool = True,
        whiten: bool = False,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose)
        # internally created
        self.n_components_ = None
        self.n_features_in_ = None
        self.mean_ = None
        self.std_ = None
        self.components_ = None
        self.explained_variance_ = None  # top-k EVal
        self.explained_variance_ratio_ = None
        self.noise_variance_ = None
        self.singular_values_ = None
        # ui
        self.n_components = n_components
        self.use_std = use_std
        self.whiten = whiten

    @_validate_params
    def fit(self, x: Features, y: None = None) -> Self:
        x, y, _ = self._validate_data(x, y, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")
            n_samples, n_features = x.shape
            self.n_features_in_ = n_features

            match self.n_components:
                case None:
                    self.n_components_ = min(n_samples, n_features)
                case int():
                    self.n_components_ = self.n_components

            self.mean_ = x.mean(axis=0)

            if self.use_std:
                self.std_ = x.std(axis=0)
            else:
                self.std_ = None

            (
                components,
                explained_var,
                explained_var_ratio,
                noise_var,
                singular_values,
            ) = self._fit(x)

            self.components_ = components
            self.explained_variance_ = explained_var
            self.explained_variance_ratio_ = explained_var_ratio
            self.noise_variance_ = noise_var
            self.singular_values_ = singular_values

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(
        self, x: Features, y: None = None
    ) -> tuple[Int1D, Float1D, Float1D, float, Float1D]:
        n_samples, n_features = x.shape
        # pre-process data
        x = self._process_data(x)
        # decomposition
        U, S, Vt = np.linalg.svd(x, full_matrices=False)
        EVec_k = Vt[: self.n_components_]
        EVal = S**2 / n_samples
        EVal_k = EVal[: self.n_components_]

        components = EVec_k
        explained_var = EVal_k
        explained_var_ratio = EVal_k / EVal.sum()
        noise_var = np.mean(EVal[self.n_components_ :])
        singular_values = S[: self.n_components_]

        return (
            components,
            explained_var,
            explained_var_ratio,
            noise_var,
            singular_values,
        )

    def _process_data(
        self, x: Features | ProjectedFeatures, backward: bool = False
    ) -> Features | ProjectedFeatures:
        """
        Apply data processing: center, scale.
        If backward=True, restore the original data.
        """
        means = self.mean_
        std = np.ones((self.n_features_in_))
        if self.std_ is not None:
            std = self.std_
            std[std == 0] = 1  # avoid division by zero

        if not backward:
            x = (x - means) / std
        else:
            x = x * std + means

        return x

    def _transform(self, x: Features) -> ProjectedFeatures:
        """
        Apply dimensionality reduction to x using the model.

        Returns:
            Points projected onto the first principal components; shape (n_samples, n_components)
        """
        x = self._process_data(x)
        x_new = x @ self.components_.T

        if self.whiten:
            x_new /= np.sqrt(self.explained_variance_)

        return x_new

    def _inverse_transform(self, x: ProjectedFeatures) -> Features:
        """
        Apply inverse dimensionality reduction (return back to the original) to x using the model.

        Returns:
            Points projected to the original plane (relative to the model training); shape (n_samples, n_features)
        """
        assert x.ndim == 2 and x.shape[1] == self.n_components_, (
            f"x: Expected 2D array with shape (n_samples, {self.n_components_}), got array with shape ({x.shape}) instead."
        )
        if self.whiten:
            scaled_components = (
                self.components_ * np.sqrt(self.explained_variance_)[:, np.newaxis]
            )
            x_original = x @ scaled_components
        else:
            x_original = x @ self.components_

        x_original = self._process_data(x_original, backward=True)
        return x_original

    def get_covariance(self) -> Features2D:
        """
        Estimates the original covariance matrix (emulates PPCA).
        Formula from Bishop 12.2 PPCA:
            cov = W W^T + sigma**2 I

        Returns:
            Covariance matrix; shape (n_features, n_features)
        """
        self._check_is_fitted()

        cov = (
            self.components_.T * self.explained_variance_
        ) @ self.components_ + self.noise_variance_ * np.eye(self.n_features_in_)

        return cov

    def score_samples(self, x: Features) -> Samples1D:
        """
        Compute the log-likelihood of each sample (emulates PPCA).

        Returns:
            Log-likelihood of each sample under the current model; shape (n_samples,)
        """
        self._check_is_fitted()
        x, _, _ = self._validate_data(x)

        x = self._process_data(x)
        cov = self.get_covariance()
        cov = self._get_reg_matrix(cov)  # numerical stability
        log_likelihood = self._get_log_gaussian(x, cov)

        return log_likelihood

    def score(self, x: Features, y: None = None) -> float:
        """
        Compute the average log-likelihood of the samples (emulates PPCA).

        Returns:
            Average log-likelihood of the samples under the current model
        """
        self._check_is_fitted()
        x, y, _ = self._validate_data(x, y)
        return np.mean(self.score_samples(x))

    def _get_log_gaussian(self, x_centered: Features, cov: Features2D) -> Samples1D:
        """
        Logarithmic implementation of Gaussian PDF.

        Returns:
            Log-likelihood/densities of shape (n_samples,)
        """
        n_features = x_centered.shape[1]
        cov = self._get_reg_matrix(cov)
        L = np.linalg.cholesky(cov)
        # efficient det computation for Cholesky
        # non-log variant: np.prod(L_ii ** 2)
        log_det = 2 * np.sum(np.log(np.diag(L)))
        # Mahalanobis distance for Cholesky (log)
        y = np.linalg.solve(L, x_centered.T)  # solve is faster than inverse
        mhd = np.sum(y**2, axis=0)
        norm_const = -0.5 * (n_features * np.log(2 * np.pi) + log_det)
        log_gaussians = norm_const - 0.5 * mhd
        return log_gaussians

    def _get_reg_matrix(self, matrix: Float2D) -> Float2D:
        """
        Try to avoid singularity by regularizing (Wishart prior; technically just a small diagonal jitter).
        Cholesky decomposition can be used instead.
        """
        reg_covar = 1e-6
        matrix = matrix + np.eye(*matrix.shape) * reg_covar
        return matrix


class ICA(BaseProjection):
    """
    ICA (gradient ascent via sigmoid function) implementation according to Andrew Ng 2018 CS229.
    Does adhere to sklearn's FastICA API where possible.
    tol and w_init were appropriated from the sklearn's FastICA.

    Args:
        n_components: number of components to keep; if None, n_components is set to the number of features
        max_iter: maximum number of iterations during fit
        tol: a positive scalar giving the tolerance at which the un-mixing matrix is considered to have converged
        alpha: learning rate
        w_init: initial un-mixing array; if w_init=None, then an array of values drawn from a normal distribution is used
        random_state: used to initialize w_init when not specified, with a normal distribution
        verbose: verbosity level
    """

    _parameter_constraints = {
        "n_components": [Interval(int, 1, None, "left"), None],
        "max_iter": [Interval(int, 1, None, "left")],
        "tol": [Interval(float, 0.0, None, "left")],
        "alpha": [Interval(float, 0.0, None, "neither")],
        "w_init": [Float2D, None],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        n_components: PositiveInt | None = None,
        max_iter: PositiveInt = 200,
        tol: NonNegativeFloat = 0.0001,
        alpha: PositiveFloat = 0.01,
        w_init: Float2D | None = None,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose, random_state)
        # internally created
        self.n_features_in_ = None
        self.mean_ = None
        self.components_ = None
        self.mixing_ = None
        self.n_iter_ = None
        # ui
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.alpha = alpha
        self.w_init = w_init

    @_validate_params
    def fit(self, x: Features, y: None = None) -> Self:
        x, y, _ = self._validate_data(x, y, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")
            n_features = x.shape[1]

            if self.n_components is None:
                self.n_components = n_features

            self.mean_ = x.mean(axis=0)

            if self.w_init is not None:
                self.w_init_ = self.w_init
            else:
                self.w_init_ = self._rng.normal(size=(self.n_components, n_features))

            components, mixing, n_iter = self._fit(x)
            self.components_ = components
            self.mixing_ = mixing
            self.n_iter_ = n_iter

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(
        self, x: Features, y: None = None
    ) -> tuple[Float2D, Float2D, NonNegativeInt]:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            x = self._process_data(x)
            W = self.w_init_
            converged = False
            for i in range(self.max_iter):
                W_old = W.copy()
                # update rule
                W += self.alpha * (
                    (1 - 2 * self._sigmoid(W @ x.T)) @ x + np.linalg.pinv(W.T)
                )
                # convergence check
                if np.max(abs(W - W_old)) < self.tol:
                    converged = True
                    break

            if not converged:
                scope_logger.warning(
                    "Initialization did not converge. You might want to increase max_iter."
                )

            components = W
            mixing = np.linalg.pinv(W)
            n_iter = i + 1

            return components, mixing, n_iter

    def _process_data(
        self, x: Features | ProjectedFeatures, backward: bool = False
    ) -> Features | ProjectedFeatures:
        """
        Apply data processing: center.
        If backward=True, restore the original data.
        """
        if not backward:
            x = x - self.mean_
        else:
            x = x + self.mean_

        return x

    def _transform(self, x: Features) -> ProjectedFeatures:
        """
        Recover the sources from x (apply the unmixing matrix).

        Returns:
            Estimated sources obtained by transforming the data with the estimated unmixing matrix; shape (n_samples, n_components)
        """
        x = self._process_data(x)
        x_new = x @ self.components_.T

        return x_new

    def _inverse_transform(self, x: ProjectedFeatures) -> Features:
        """
        Transform the sources back to the mixed data (apply mixing matrix).

        Returns:
            Reconstructed data obtained with the mixing matrix; shape (n_samples, n_features)
        """
        assert x.ndim == 2 and x.shape[1] == self.n_components, (
            f"x: Expected 2D array with shape (n_samples, {self.n_components}), got array with shape ({x.shape}) instead."
        )
        x_original = x @ self.mixing_.T
        x_original = self._process_data(x_original, backward=True)

        return x_original

    def _sigmoid(self, z: Float2D) -> Float2D:
        """
        Numerically stable sigmoid function to prevent overflow.
        """
        return np.where(z >= 0, 1 / (1 + np.exp(-z)), np.exp(z) / (1 + np.exp(z)))


class FastICA(BaseProjection):
    """
    FastICA (fixed point) implementation according to A. Hyvärinen and E. Oja paper
    https://www.cs.helsinki.fi/u/ahyvarin/papers/NN00new.pdf.
    Does adhere to sklearn's API.

    Args:
        n_components: number of components to keep; if None, n_components is set to the number of features
        algorithm: specify which algorithm to use for FastICA
        whiten: specify the whitening strategy to use
            If 'arbitrary-variance', a whitening with variance arbitrary is used
            If 'unit-variance', the whitening matrix is rescaled to ensure that each recovered source has unit variance
            If False, the data is already considered to be whitened, and no whitening is performed
        fun: the functional form of the g function used in the approximation to neg-entropy
        fun_args: arguments to send to the functional form
        max_iter: maximum number of iterations during fit
        tol: a positive scalar giving the tolerance at which the un-mixing matrix is considered to have converged
        w_init: initial un-mixing array; if w_init=None, then an array of values drawn from a normal distribution is used
        whiten_solver: the solver to use for whitening
            'svd' is more stable numerically if the problem is degenerate, and often faster when n_samples <= n_features
            'eigh' is generally more memory efficient when n_samples >= n_features, and can be faster when n_samples >= 50 * n_features
        random_state: used to initialize w_init when not specified, with a normal distribution
        verbose: verbosity level
    """

    _parameter_constraints = {
        "n_components": [Interval(int, 1, None, "left"), None],
        "algorithm": ["parallel", "deflation"],
        "whiten": ["arbitrary-variance", "unit-variance", False],
        "fun": ["logcosh", "exp", "cube", Callable],
        "fun_args": [dict, None],
        "max_iter": [Interval(int, 1, None, "left")],
        "tol": [Interval(float, 0.0, None, "left")],
        "w_init": [Float2D, None],
        "whiten_solver": ["eigh", "svd"],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        n_components: PositiveInt | None = None,
        algorithm: Literal["parallel", "deflation"] = "parallel",
        whiten: Literal["arbitrary-variance", "unit-variance", False] = "unit-variance",
        fun: Literal["logcosh", "exp", "cube"] | Callable = "logcosh",
        fun_args: dict | None = None,
        max_iter: PositiveInt = 200,
        tol: NonNegativeFloat = 0.0001,
        w_init: Float2D | None = None,
        whiten_solver: Literal["eigh", "svd"] = "svd",
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ):
        super().__init__(verbose, random_state)
        # internally created
        self.n_features_in_ = None
        self.mean_ = None
        self.components_ = None
        self.mixing_ = None
        self.n_iter_ = None
        self.whitening_ = None
        self.fun_ = None
        self.fun_args_ = None
        self.w_init_ = None
        # API
        self.n_components = n_components
        self.algorithm = algorithm
        self.whiten = whiten
        self.fun = fun
        self.fun_args = fun_args
        self.max_iter = max_iter
        self.tol = tol
        self.w_init = w_init
        self.whiten_solver = whiten_solver

    @_validate_params
    def fit(self, x: Features, y: None = None) -> Self:
        x, y, _ = self._validate_data(x, y, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            n_features = x.shape[1]
            self.n_features_in_ = n_features

            if self.n_components is None:
                self.n_components = n_features

            if self.whiten not in [False, "arbitrary-variance", "unit-variance"]:
                raise ValueError(
                    f"whiten: Expected False or 'arbitrary-variance' or 'unit-variance'. Got {self.whiten} instead."
                )

            if self.whiten:
                self.mean_ = x.mean(axis=0)
                x_centered = x - self.mean_
                EVec, EVal = self._get_eigen(x_centered, method=self.whiten_solver)
                EVec_q, EVal_q = EVec[: self.n_components], EVal[: self.n_components]
                if self.whiten == "unit-variance":
                    eps = 1e-10
                    EVal_q = np.clip(
                        EVal_q, a_min=eps, a_max=None
                    )  # numerical stability
                    D_q = np.diag(1.0 / np.sqrt(EVal_q))  # inverse of diagonal
                    self.whitening_ = D_q @ EVec_q
                else:
                    self.whitening_ = EVec_q

            match self.fun:
                case _ if callable(self.fun):
                    self.fun_ = self.fun
                case "logcosh":
                    self.fun_ = self._fun_logcosh
                case "exp":
                    self.fun_ = self._fun_exp
                case "cube":
                    self.fun_ = self._fun_cube

            if self.fun_args is None:
                self.fun_args_ = {}
            else:
                self.fun_args_ = self.fun_args

            if self.w_init is not None:
                self.w_init_ = self.w_init
            else:
                self.w_init_ = self._rng.normal(
                    size=(self.n_components, self.n_components)
                )

            components, mixing, n_iter = self._fit(x)
            self.components_ = components
            self.mixing_ = mixing
            self.n_iter_ = n_iter

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(
        self, x: Features, y: None = None
    ) -> tuple[Float2D, Float2D, NonNegativeInt]:
        n_samples, n_features = x.shape
        if self.whiten:
            x = (x - self.mean_) @ self.whitening_.T
        W = self.w_init_

        if self.algorithm == "parallel":
            W, n_iter = self._cu_parallel(x, W)
        else:
            W, n_iter = self._cu_deflation(x, W)

        if self.whiten:
            components = W @ self.whitening_
        else:
            components = W
        mixing = np.linalg.pinv(components)

        return components, mixing, n_iter

    def _cu_parallel(self, x: Features, W: Float2D) -> tuple[Float2D, NonNegativeInt]:
        """
        Compute "units" in parallel using symmetric decorrelation.

        Args:
            x: features
            W: initial unmixing matrix; shape (n_components, n_components)

        Returns:
            W: unmixing matrix; shape (n_components, n_components)
            n_iter: number of iterations
        """
        n_samples = x.shape[0]
        W = self._decorr_sym(W)
        for i in range(self.max_iter):
            W_old = W.copy()
            # negentropy approximation
            ## G is objective, g and g' are the 1-st and 2-nd derivatives
            g, g_prime = self.fun_((W @ x.T), self.fun_args_)
            W = x.T @ g.T / n_samples - np.mean(g_prime, axis=1, keepdims=True) * W
            # decorrelation
            W = self._decorr_sym(W)
            # convergence check
            if max(abs(abs(np.sum(W * W_old, axis=1)) - 1)) < self.tol:
                break

        return W, i + 1

    def _cu_deflation(self, x: Features, W: Float2D) -> tuple[Float2D, NonNegativeInt]:
        """
        Compute "units" sequentially using deflation decorrelation.

        Args:
            x: features
            W: initial unmixing matrix; shape (n_components, n_components)

        Returns:
            W: unmixing matrix; shape (n_components, n_components)
            n_iter: maximum number of iterations
        """
        n_samples = x.shape[0]
        n_iter = np.zeros(self.n_components)
        for i in range(self.n_components):
            w = W[i].copy()
            w /= np.sqrt(w.T @ w)  # normalize
            # compute unit
            for j in range(self.max_iter):
                w_old = w.copy()
                # negentropy approximation
                ## G is objective, g and g' are the 1-st and 2-nd derivatives
                g, g_prime = self.fun_((w @ x.T), self.fun_args_)
                w = x.T @ g / n_samples - np.mean(g_prime) * w
                w /= np.linalg.norm(w, ord=2)
                # decorrelation
                w -= w @ W[:i].T @ W[:i]
                w /= np.sqrt(w.T @ w)  # normalize
                # convergence check
                if abs(abs(np.dot(w, w_old)) - 1) < self.tol:
                    break

            W[i] = w
            n_iter[i] = j + 1

        return W, n_iter.max()

    def _decorr_sym(self, W: Float2D) -> Float2D:
        """
        Symmetric decorrelation.
        """
        eps = 1e-10
        EVec, EVal = self._get_eigen(W @ W.T, method="eigh", use_cov=False)
        EVal = np.clip(EVal, a_min=eps, a_max=None)  # numerical stability
        D = np.diag(1.0 / np.sqrt(EVal))  # inverse of diagonal
        W = (EVec @ D @ EVec.T) @ W

        return W

    def _get_eigen(
        self, x: Features, method: Literal["svd", "eigh"], use_cov: bool = True
    ) -> tuple[Float2D, Float1D]:
        """
        Computes eigenvectors and eigenvalues.

        Args:
            x: features
            method: which method to use to compute
                'svd': using SVD decomposition
                'eigh': using eigen decomposition
            use_cov: use covariance instead when computing via method='eigh'

        Returns:
            EVec: eigenvectors in row-wise format
            EVal: eigenvalues; 1D array
        """
        n_samples = x.shape[0]

        match method:
            case "svd":
                U, S, Vt = np.linalg.svd(x, full_matrices=False)
                EVec = Vt
                EVal = S**2 / (n_samples - 1)  # bias correction
            case "eigh":
                if use_cov:
                    cov_emp = np.cov(x, rowvar=False)
                    EVal, EVec = np.linalg.eig(cov_emp)
                else:
                    EVal, EVec = np.linalg.eig(x)
                EVec = EVec.T

        return EVec, EVal

    def _transform(self, x: Features) -> ProjectedFeatures:
        """
        Recover the sources from x (apply the unmixing matrix).

        Returns:
            Estimated sources obtained by transforming the data with the estimated unmixing matrix, of shape (n_samples, n_components)
        """
        if self.whiten:
            x -= self.mean_
        x_new = x @ self.components_.T

        return x_new

    def _inverse_transform(self, x: ProjectedFeatures) -> Features:
        """
        Transform the sources back to the mixed data (apply mixing matrix).

        Returns:
            Reconstructed data obtained with the mixing matrix, of shape (n_samples, n_features)
        """
        assert x.ndim == 2 and x.shape[1] == self.n_components, (
            f"x: Expected 2D array with shape (n_samples, {self.n_components}), got array with shape ({x.shape}) instead."
        )
        x_original = x @ self.mixing_.T
        if self.whiten:
            x_original += self.mean_

        return x_original

    def _fun_logcosh(self, x: Features, fun_args: dict) -> tuple[Float2D, Float2D]:
        """
        Function used in negentropy approximation expression.
        G = np.log(np.cosh(alpha * x)) / alpha

        Returns:
            fn_prime: first derivative of G
            fn_prime_prime: second derivative of G
        """
        alpha = fun_args.get("alpha", 1.0)

        fn_prime = np.tanh(alpha * x)
        fn_prime_prime = (1 - fn_prime**2) * alpha

        return fn_prime, fn_prime_prime

    def _fun_exp(self, x: Features, fun_args: dict) -> tuple[Float2D, Float2D]:
        """
        Function used in negentropy approximation expression.
        G = -np.exp(-x**2 / 2)

        Returns:
            fn_prime: first derivative of G
            fn_prime_prime: second derivative of G
        """
        exp = np.exp(-(x**2) / 2)
        fn_prime = x * exp
        fn_prime_prime = (1 - x**2) * exp

        return fn_prime, fn_prime_prime

    def _fun_cube(self, x: Features, fun_args: dict) -> tuple[Float2D, Float2D]:
        """
        Function used in negentropy approximation expression.
        G = 0.25 * x**4

        Returns:
            fn_prime: first derivative of G
            fn_prime_prime: second derivative of G
        """
        fn_prime = x**3
        fn_prime_prime = 3 * x**2

        return fn_prime, fn_prime_prime


class TSNE(BaseProjection):
    """
    t-Distributed Stochastic Neighbor Embedding (t-SNE) implementation.
    Does adhere to sklearn's API (except 'method', 'angle' and 'n_jobs'; also momentum usage is incorporated for faster convergence).

    Args:
        n_components: dimension of the embedded space.
        perplexity: the perplexity is related to the number of nearest neighbors that is used in other manifold learning algorithms. Larger datasets usually require a larger perplexity. Consider selecting a value between 5 and 50. Different values can result in significantly different results. The perplexity must be less than the number of samples.
        early_exaggeration: controls how tight natural clusters in the original space are in the embedded space and how much space will be between them. For larger values, the space between natural clusters will be larger in the embedded space. Again, the choice of this parameter is not very critical. If the cost function increases during initial optimization, the early exaggeration factor or the learning rate might be too high.
        learning_rate: the learning rate for t-SNE is usually in the range [10.0, 1000.0]. If the learning rate is too high, the data may look like a 'ball' with any point approximately equidistant from its nearest neighbours. If the learning rate is too low, most points may look compressed in a dense cloud with few outliers.
        max_iter: maximum number of iterations for the optimization. Should be at least 150.
        n_iter_without_progress: maximum number of iterations without progress before we abort the optimization, used after 250 initial iterations with early exaggeration. Note that progress is only checked every 50 iterations so this value is rounded to the next multiple of 50.
        min_grad_norm: if the gradient norm is below this threshold, the optimization will be stopped.
        metric: the metric to use when calculating distance between instances in a feature array.
        metric_params: additional keyword arguments for the metric function.
        init: Initialization of embedding. PCA initialization cannot be used with precomputed distances and is usually more globally stable than random initialization.
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    _parameter_constraints = {
        "n_components": [Interval(int, 1, None, "left"), None],
        "perplexity": [Interval(float, 0.0, None, "neither")],
        "early_exaggeration": [Interval(float, 0.0, None, "neither")],
        "learning_rate": [Interval(float, 0.0, None, "neither"), "auto"],
        "max_iter": [Interval(int, 1, None, "left")],
        "n_iter_without_progress": [Interval(int, 1, None, "left")],
        "min_grad_norm": [Interval(float, 0.0, None, "left")],
        "metric": [MetricType],
        "metric_params": [dict, None],
        "init": ["random", "pca", Float2D],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        n_components: PositiveInt = 2,
        perplexity: PositiveFloat = 30.0,
        early_exaggeration: PositiveFloat = 12.0,
        learning_rate: PositiveFloat | Literal["auto"] = "auto",
        max_iter: PositiveInt = 300,
        n_iter_without_progress: PositiveInt = 100,
        min_grad_norm: NonNegativeFloat = 1e-7,
        metric: MetricType = "euclidean",
        metric_params: dict | None = None,
        init: Literal["random", "pca"] | Float2D = "pca",
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ) -> None:
        super().__init__(verbose)
        # internally created
        self.perplexity_ = None
        self.embedding_ = None
        self.kl_divergence_ = None
        self.n_features_in_ = None
        self.learning_rate_ = None
        self.n_iter_ = None
        # ui
        self.n_components = n_components
        self.perplexity = perplexity
        self.early_exaggeration = early_exaggeration
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.n_iter_without_progress = n_iter_without_progress
        self.min_grad_norm = min_grad_norm
        self.metric = metric
        self.metric_params = metric_params
        self.init = init

    @_validate_params
    def fit(self, x: Features, y: None = None) -> Self:
        x, y, _ = self._validate_data(x, y, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            n_samples = x.shape[0]

            if self.perplexity > n_samples:
                scope_logger.warning(
                    "Perplexity is set higher than n_samples. Settring the perplexity equal to n_samples..."
                )
            self.perplexity_ = min(n_samples, self.perplexity)

            match self.learning_rate:
                case "auto":
                    self.learning_rate_ = max(
                        n_samples / self.early_exaggeration / 4, 50
                    )
                case float():
                    self.learning_rate_ = self.learning_rate

            self._fit(x)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(self, x: Features, y: None = None) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_samples, n_features = x.shape

            if self.metric_params is None:
                metric_params = {}
            else:
                metric_params = self.metric_params

            distance = pairwise_distances(
                x, y=None, metric=self.metric, **metric_params
            )
            distance = distance.astype(np.float32)

            p_ij = _tsne_optimize_sigma(distance, self.perplexity_)

            eps = 1e-4  # t-Student grad stability
            match self.init:
                case "random":
                    y = (
                        self._rng.standard_t(df=10, size=(n_samples, self.n_components))
                        * eps
                    )
                case "pca":
                    pca = PCA(
                        self.n_components,
                        whiten=True,
                        verbose=VerboseLevel.SILENT,
                    )
                    y = pca.fit_transform(x) * eps
                case np.ndarray():
                    y = self.init.copy()

            y = y.astype(np.float32)

            p_ij *= self.early_exaggeration
            _exaggeration_removed = False
            cost = np.inf
            _iter_no_progress = 0

            pbar = tqdm(
                desc="Running distribution optimization...",
                total=self.max_iter,
                mininterval=0.5,
                disable=self.verbose == VerboseLevel.SILENT,
            )

            velocity = np.zeros_like(y)
            iter_idx = 0
            # low-dimensional distribution optimization
            for iter_idx in range(self.max_iter):
                if not _exaggeration_removed and iter_idx > self.max_iter * 0.2:
                    p_ij /= self.early_exaggeration
                    _exaggeration_removed = True

                grad, q_ij = _tsne_compute_gradient_step(y, p_ij)

                momentum = 0.5 if iter_idx < self.max_iter * 0.7 else 0.8
                velocity = momentum * velocity - self.learning_rate_ * grad
                y += velocity

                pbar.update(1)

                # stopping criteria check
                if iter_idx % 50 == 0:
                    prev_cost = cost
                    cost = self._cost_fn(p_ij, q_ij) / n_samples

                    scope_logger.debug(
                        f"Iteration: {iter_idx} | Cost: {cost:.4f} | Cost-diff: {(prev_cost - cost):.4f}"
                    )

                    if prev_cost - cost < 1e-6:
                        _iter_no_progress += 50
                    else:
                        _iter_no_progress = 0

                    if _iter_no_progress == self.n_iter_without_progress:
                        scope_logger.warning(
                            "Stopping criterion reached. Optimization stopped progressing (low or negative cost difference). Stopping the optimization..."
                        )
                        break

                    if np.linalg.norm(grad) < self.min_grad_norm:
                        scope_logger.warning(
                            "Stopping criterion is reached. Gradient norm is below the threshold. Stopping the optimization..."
                        )
                        break

            pbar.close()

            self.embedding_ = y
            self.kl_divergence_ = cost
            self.n_features_in_ = n_features
            self.n_iter_ = iter_idx

            scope_logger.info(
                f"Iterations: {self.n_iter_} | Cost: {self.kl_divergence_:.4f}"
            )

    def fit_transform(self, x: Features, y: None = None) -> ProjectedFeatures:
        self.fit(x)
        return self.embedding_

    def _cost_fn(self, p: Samples2D, q: Samples2D) -> float:
        q_safe = np.clip(q, 1e-12, None)

        nonzero = p > 1e-12
        log_ratio = np.zeros_like(p)
        log_ratio[nonzero] = np.log(p[nonzero] / q_safe[nonzero])

        return float(np.sum(p * log_ratio))


class UMAP(BaseProjection):
    """
    Uniform Manifold Approximation and Projection (UMAP) implementation.

    Args:
        n_components: dimension of the embedded space.
        n_neighbors: the size of local neighborhood used. Larger values focus on global structure, while smaller values preserve local detail.
        min_dist: the effective minimum distance between embedded points. Controls how tightly UMAP packs points together.
        init_lr: the initial learning rate.
        max_iter: maximum number of iterations for the optimization. Should be at least 150.
        n_iter_without_progress: maximum number of iterations without progress before we abort the optimization. Note that progress is only checked every 50 iterations so this value is rounded to the next multiple of 50.
        min_grad_norm: if the gradient norm is below this threshold, the optimization will be stopped.
        metric: the metric to use when calculating distance between instances in a feature array.
        metric_params: additional keyword arguments for the metric function.
        init: Initialization of embedding. PCA initialization cannot be used with precomputed distances and is usually more globally stable than random initialization.
        random_state: controls the randomness of the estimator
        verbose: verbosity level
    """

    _parameter_constraints = {
        "n_components": [Interval(int, 1, None, "left"), None],
        "n_neighbors": [Interval(int, 1, None, "left")],
        "min_dist": [Interval(float, 0.0, None, "left")],
        "init_lr": [Interval(float, 0.0, None, "neither")],
        "max_iter": [Interval(int, 1, None, "left")],
        "n_iter_without_progress": [Interval(int, 1, None, "left")],
        "min_grad_norm": [Interval(float, 0.0, None, "left")],
        "metric": [MetricType],
        "metric_params": [dict, None],
        "init": ["random", "pca", "spectral", Float2D],
        "_rng": [RandomStateType],
        "verbose": [VerboseType],
    }

    def __init__(
        self,
        n_components: PositiveInt = 2,
        n_neighbors: PositiveInt = 15,
        min_dist: NonNegativeFloat = 0.1,
        init_lr: PositiveFloat = 1.0,
        max_iter: PositiveInt = 300,
        n_iter_without_progress: PositiveInt = 100,
        min_grad_norm: NonNegativeFloat = 1e-5,
        metric: MetricType = "euclidean",
        metric_params: dict | None = None,
        init: Literal["random", "pca", "spectral"] | Float2D = "spectral",
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.INFO,
    ) -> None:
        super().__init__(verbose, random_state)
        # internally created
        self.embedding_ = None
        self.cross_entropy_ = None
        self.n_features_in_ = None
        self.learning_rate_ = None
        self.n_iter_ = None
        # ui
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.init_lr = init_lr
        self.max_iter = max_iter
        self.n_iter_without_progress = n_iter_without_progress
        self.min_grad_norm = min_grad_norm
        self.metric = metric
        self.metric_params = metric_params
        self.init = init

    @_validate_params
    def fit(self, x: Features, y: None = None) -> Self:
        x, y, _ = self._validate_data(x, y, reset=True)
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            scope_logger.info("Configuring parameters...")

            self._fit(x)

            self.is_fitted_ = True
            scope_logger.info("Model training completed successfully.")

            return self

    def _fit(self, x: Features, y: None = None) -> None:
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_samples, n_features = x.shape

            if self.metric_params is None:
                metric_params = {}
            else:
                metric_params = self.metric_params

            distance = pairwise_distances(
                x, y=None, metric=self.metric, **metric_params
            )
            distance = distance.astype(np.float32)

            p_ij = _umap_optimize_sigma(distance, self.n_neighbors)

            scope_logger.debug("Initializing low-dimensional feature-space.")
            eps = 1e-4  # t-Student grad stability
            match self.init:
                case "random":
                    y = (
                        self._rng.standard_t(df=10, size=(n_samples, self.n_components))
                        * eps
                    )
                case "pca":
                    pca = PCA(
                        self.n_components,
                        whiten=True,
                        verbose=VerboseLevel.SILENT,
                    )
                    y = pca.fit_transform(x) * eps
                case "spectral":
                    y = self._init_spectral(p_ij, self.n_components)
                    if y is None:
                        pca = PCA(
                            self.n_components,
                            whiten=True,
                            verbose=VerboseLevel.SILENT,
                        )
                        y = pca.fit_transform(x) * eps
                case np.ndarray():
                    y = self.init.copy()

            y = y.astype(np.float32)

            scope_logger.debug("Fitting parameters to the curve.")
            a, b = self._fit_parameters()

            # exponential decay
            steps = np.arange(self.max_iter, dtype=np.float32)
            lr = self.init_lr * (0.985**steps)

            pbar = tqdm(
                desc="Running distribution optimization...",
                total=self.max_iter,
                mininterval=0.5,
                disable=self.verbose == VerboseLevel.SILENT,
            )

            iter_idx = 0
            cost = np.inf
            _iter_no_progress = 0
            # low-dimensional distribution optimization
            for iter_idx in range(self.max_iter):
                total_grad = _umap_compute_gradient_step(
                    y, p_ij, a, b, n_negative_samples=5
                )
                y -= lr[iter_idx] * total_grad

                pbar.update(1)

                # stopping criteria check
                if iter_idx % 50 == 0:
                    distance_y = pairwise_distances(
                        y, y=None, metric="euclidean", **metric_params
                    )
                    distance_y = distance.astype(np.float32)
                    q_ij = 1.0 / (1.0 + a * (distance_y + 0.001) ** (2.0 * b))

                    prev_cost = cost
                    cost = self._cost_fn(p_ij, q_ij) / n_samples

                    scope_logger.debug(
                        f"Iteration: {iter_idx} | Cost: {cost:.4f} | Cost-diff: {(prev_cost - cost):.4f}"
                    )

                    if prev_cost - cost < 1e-6:
                        _iter_no_progress += 50
                    else:
                        _iter_no_progress = 0

                    if _iter_no_progress == self.n_iter_without_progress:
                        scope_logger.warning(
                            "Stopping criterion reached. Optimization stopped progressing (low or negative cost difference). Stopping the optimization..."
                        )
                        break

                    if np.linalg.norm(total_grad) < self.min_grad_norm:
                        scope_logger.warning(
                            "Stopping criterion is reached. Gradient norm is below the threshold. Stopping the optimization..."
                        )
                        break

            pbar.close()

            self.embedding_ = y
            self.cross_entropy_ = cost
            self.n_features_in_ = n_features
            self.n_iter_ = iter_idx

    def fit_transform(self, x: Features, y: None = None) -> ProjectedFeatures:
        self.fit(x)
        return self.embedding_

    def _cost_fn(self, p: Samples2D, q: Samples2D) -> float:
        q_safe = np.clip(q, 1e-12, 1.0 - 1e-12)

        nonzero1 = p > 1e-12
        log_ratio1 = np.zeros_like(p)
        log_ratio1[nonzero1] = np.log(p[nonzero1] / q_safe[nonzero1])

        nonzero2 = (1 - p) > 1e-12
        log_ratio2 = np.zeros_like(p)
        log_ratio2[nonzero2] = np.log((1.0 - p[nonzero2]) / (1.0 - q_safe[nonzero2]))

        return float(np.sum(p * log_ratio1 + (1.0 - p) * log_ratio2))

    def _fit_parameters(self) -> tuple[float, float]:
        """
        Fits the UMAP non-linear curve to the desired step function to find 'a' and 'b'.
        """

        def target_curve(x, a, b):
            return 1.0 / (1.0 + a * x ** (2 * b))

        x_data = np.linspace(0, 3, 300)
        y_data = np.zeros_like(x_data)

        # model the step function
        y_data[x_data <= self.min_dist] = 1.0
        y_data[x_data > self.min_dist] = np.exp(
            -(x_data[x_data > self.min_dist] - self.min_dist)
        )

        # get 'a' and 'b'
        popt, _ = curve_fit(target_curve, x_data, y_data, p0=[1.0, 1.0])
        a, b = float(popt[0]), float(popt[1])

        return a, b

    def _init_spectral(
        self, p_ij: Samples2D, n_components: NonNegativeInt
    ) -> ProjectedFeatures | None:
        """
        Spectral initialization for better local structure preservance.
        Optimized via sparse solver for large datasets.
        Using https://metricgate.com/docs/laplacian-eigenmaps
        """
        with scope_logger_level(self.__class__.__name__, self.verbose) as scope_logger:
            n_samples = p_ij.shape[0]

            w_ij = p_ij.copy()
            w_ij[w_ij < 1e-6] = 0.0
            W_sparse = coo_matrix(w_ij).tocsr()

            I_sparse = scipy.sparse.eye(n_samples, format="csr")
            d = np.sum(w_ij, axis=1)
            d_safe = np.maximum(d, 1e-12)
            d_inv_sqrt = 1.0 / np.sqrt(d_safe)
            D_inv_sparse = scipy.sparse.diags(d_inv_sqrt)
            L_sparse = I_sparse - (D_inv_sparse @ W_sparse @ D_inv_sparse)

            k_eigen = n_components + 1
            eig_val, eig_vec = eigsh(L_sparse, k=k_eigen, which="SM")

            idx = np.argsort(eig_val)
            eig_val = eig_val[idx]
            eig_vec = eig_vec[:, idx]

            nonzero = eig_val > 1e-6

            if nonzero.sum() < n_components:
                scope_logger.warning(
                    "Spectral initialization failed. Falling back to PCA."
                )
                return None

            y = eig_vec[:, nonzero][:, :n_components]

            # expansion to prevent small gradients
            expansion = 10.0
            max_val = np.max(np.abs(y))
            if max_val > 1e-12:
                y = (y / max_val) * expansion

            return y
