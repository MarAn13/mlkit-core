import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Self

import numpy as np

from mlkit.base import BaseProjection
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._typing import (
    Features,
    Features1D,
    Features2D,
    Float1D,
    Float2D,
    Int1D,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    ProjectedFeatures,
    RandomStateType,
    Samples1D,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval, _validate_params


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
