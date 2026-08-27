from collections.abc import Callable
from typing import Literal, Self

import numpy as np

from mlkit.base import BaseProjection
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._typing import (
    Features,
    Float1D,
    Float2D,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    ProjectedFeatures,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval, _validate_params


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
