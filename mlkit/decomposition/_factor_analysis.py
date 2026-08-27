import copy
from dataclasses import dataclass
from typing import Self

import numpy as np

from mlkit.base import BaseProjection
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._typing import (
    Features,
    Features1D,
    Features2D,
    Float2D,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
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
