import logging
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import ArrayLike

from mlkit.base import (
    BaseProjection,
    TransformerMixin,
    _RandomStateMixin,
    _VerboseMixin,
)
from mlkit.utils._logging import log_estimator_scope
from mlkit.utils._ops import NumericalConstants
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    RandomStateType,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval, _validate_array

logger = logging.getLogger(__name__)


class FactorAnalysis(
    BaseProjection, TransformerMixin[Float2D], _RandomStateMixin, _VerboseMixin
):
    """Factor analysis implementation via EM algorithm.

    Args:
        n_components: Dimensionality of latent space, the number of components of `x` that are obtained after `transform`; if `None`, `n_components` is set to the number of features.
        tol: Stopping tolerance for log-likelihood increase.
        max_iter: The maximum number of iterations.
        n_init: The number of times the EM algorithm is run; the best iteration based on log-likelihood is picked.
        noise_variance_init: The initial guess of the noise variance for each feature; if `None`, it defaults to `np.ones(n_features)`.
        rotation: The rotation method to use as a post-processing step.
        power_k: The exponent power for Promax rotation. Determines how much factor correlation is allowed. Used only when `rotation="promax"`.
        random_state: Controls the randomness of the estimator.
        verbose: Verbosity level.
        verbose_interval: The number of iterations done before the next logging.

    Attributes:
        n_components_: Effective number of components.
        components_: Components with maximum variance of shape `(n_components, n_features)`.
        loglike_: The log likelihood at each iteration of shape `(n_iterations,)`.
        noise_variance_: The estimated noise variance for each feature of shape `(n_features,)`.
        n_iter_: Number of iterations run.
        mean_: Per-feature empirical mean, estimated from the training set. Has shape `(n_features,)`.
        rotation_: Rotation matrix used to transform the factor space. Has shape `(n_components, n_components)`.
            - For `"varimax"`, it's an orthogonal matrix.
            - For `"promax"`, it's a non-orthogonal matrix that incorporates both the orthogonal baseline step (varimax) and the oblique Procrustes transformation.
    """

    @dataclass(slots=True, frozen=True)
    class _FitIter:
        log_ll: float
        loglike_: list[float]
        converged: bool
        means: Float1D
        psi: Float1D
        Lambda: Float2D
        n_iter: int

        @classmethod
        def make_empty(cls):
            empty_1d = np.empty(0)
            empty_2d = np.empty((0, 0))
            return cls(
                log_ll=-np.inf,
                loglike_=field(default_factory=list),
                converged=False,
                means=empty_1d,
                psi=empty_1d,
                Lambda=empty_2d,
                n_iter=0,
            )

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        "n_components": [Interval(int, 1, None, "left"), None],
        "tol": [Interval(float, 0.0, None, "left")],
        "max_iter": [Interval(int, 1, None, "left")],
        "n_init": [Interval(int, 1, None, "left")],
        "noise_variance_init": [ArrayLike, None],
        "rotation": ["varimax", "promax", None],
        "power_k": [Interval(float, 1.0, None, "left")],
        "random_state": [RandomStateType],
        "verbose": [VerboseType],
        "verbose_interval": [Interval(int, 1, None, "left")],
    }

    n_components_: int
    components_: Float2D
    loglike_: list[float]
    noise_variance_: Float1D
    n_iter_: int
    mean_: Float1D
    rotation_: Float2D

    def __init__(
        self,
        n_components: int | None = None,
        tol: float = 0.01,
        max_iter: int = 1000,
        n_init: int = 1,
        noise_variance_init: ArrayLike | None = None,
        rotation: Literal["varimax", "promax"] | None = None,
        power_k: float = 4.0,
        random_state: RandomStateType = None,
        verbose: VerboseType = VerboseLevel.SILENT,
        verbose_interval: int = 10,
    ):
        super().__init__()

        self.n_components = n_components
        self.tol = tol
        self.max_iter = max_iter
        self.n_init = n_init
        self.noise_variance_init = noise_variance_init
        self.rotation = rotation
        self.power_k = power_k
        self.random_state = random_state
        self.verbose_interval = verbose_interval
        self.verbose = verbose

    @log_estimator_scope
    def _fit(self, x: Float2D) -> None:
        n_samples, n_features = x.shape

        match self.n_components:
            case None:
                self.n_components_ = min(n_samples, n_features)
            case int():
                if self.n_components > min(n_samples, n_features):
                    raise ValueError(
                        f"n_components={self.n_components} cannot be greater than min(n_samples, n_features)={min(n_samples, n_features)}"
                    )

                self.n_components_ = self.n_components

        best_iter = self._FitIter.make_empty()
        for i in range(self.n_init):
            logger.debug(f"Initialization {i}")

            means, psi, Lambda = self._init_fn(x)

            # doesn't change during the iteration
            x_centered = x - means

            # run iteration
            converged = False
            log_lls = []
            prev_log_ll = -np.inf
            for j in range(self.max_iter):
                # E-step
                Phi = np.diag(psi)
                cov = Lambda @ Lambda.T + Phi
                cov = self._get_reg_matrix(cov)
                _util = Lambda.T @ np.linalg.inv(cov)
                # posterior means of z given x
                means_zx = _util @ x_centered.T
                # posterior covariance of z given x
                cov_zx = np.eye(self.n_components_) - _util @ Lambda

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
                # numerical stability
                psi = np.maximum(psi, 1e-8)

                # convergence check
                cov = Lambda @ Lambda.T + np.diag(psi)
                cov = self._get_reg_matrix(cov)
                log_likelihood = float(self._get_log_gaussian(x_centered, cov).sum())
                log_lls.append(log_likelihood)
                ll_change = log_likelihood - prev_log_ll
                if abs(ll_change) < self.tol:
                    converged = True

                prev_log_ll = log_likelihood

                if (j + 1) % self.verbose_interval == 0:
                    logger.debug(
                        f"Iteration: {j + 1} | Log-likelihood change: {ll_change:.4f}"
                    )

                if converged:
                    break

            log = "Initialization"
            log += " converged." if converged else " did not converge."
            log += f" | Log-likelihood: {log_likelihood:.4f}"
            logger.debug(log)

            if log_likelihood > best_iter.log_ll:
                best_iter = self._FitIter(
                    log_likelihood, log_lls, converged, means, psi, Lambda, j + 1
                )

        if not best_iter.converged:
            logger.warning(
                "Best performing initialization did not converge. Consider increasing max_iter"
            )

        self.mean_ = best_iter.means
        self.components_ = best_iter.Lambda.T
        self.noise_variance_ = best_iter.psi
        self.loglike_ = best_iter.loglike_
        self.n_iter_ = best_iter.n_iter

        match self.rotation:
            case "varimax":
                _, R_var = self._apply_rotation_varimax(self.components_.T)
                self.rotation_ = R_var
            case "promax":
                _, R_pro = self._apply_rotation_promax(self.components_.T, self.power_k)
                self.rotation_ = R_pro
            case _:
                self.rotation_ = np.eye(self.n_components_)

    def _init_fn(self, x: Float2D) -> tuple[Float1D, Float1D, Float2D]:
        """Computes initial estimates for means, psi and Lambda.

        Returns:
            - means: Feature-wise means; shape `(n_features,)`.
            - psi: Noise variance (different for each feature); shape `(n_features,)`.
            - Lambda: Factor loadings; shape `(n_features, n_components)`.
        """
        n_samples, n_features = x.shape
        means = x.mean(axis=0)

        x_centered = x - means
        _, S, Vt = np.linalg.svd(x_centered, full_matrices=False)
        Evec_q = Vt[: self.n_components_].T
        Eval_q = (S[: self.n_components_] ** 2) / n_samples

        var_emp = np.var(x_centered, axis=0)
        if self.noise_variance_init is None:
            # empirical default: cap at 50% of average total variance
            # expecting latent structure to have >=50% of variance
            psi = np.minimum(var_emp, np.mean(var_emp) * 0.5)
        else:
            psi = _validate_array(
                self.noise_variance_init, ndim=1, dtype=np.float64, allow_nan=False
            )
            if psi.shape != (n_features,):
                raise ValueError(
                    f"Expected noise_variance_init of shape (n_features,), got {psi.shape}"
                )

        var_mean = np.mean(psi)
        sqrt_arg = np.clip(Eval_q - var_mean, 0.0, None)

        A = self._rng.normal(size=(self.n_components_, self.n_components_))
        R, _ = np.linalg.qr(A)

        # from Bishop 12.2.1, the initial equation is:
        #   Lambda = EVec_q sqrt(EVal_q - var I) R
        #   where EVec_q - top-q eigenvectors, EVal_q - top-q eigenvalues,
        #       R is an arbitrary orthogonal matrix.
        Lambda = (Evec_q * np.sqrt(sqrt_arg)[np.newaxis, :]) @ R

        # add jitter to overcome local maxima
        # and guard against singular matrix
        eps = 1e-3
        Lambda += eps * self._rng.normal(size=Lambda.shape)

        if self.noise_variance_init is None:
            # update psi based on the variance not captured by initial Lambda
            # estimate noise, given covariance formula:
            #   cov = Lambda Lambda.T + diag(psi)
            psi = var_emp - np.sum(Lambda**2, axis=1)
            # add noise to try to overcome local maxima
            # and enforce positive variance bound for numerical stability
            psi += eps * self._rng.standard_normal(size=n_features)
            psi = np.clip(psi, NumericalConstants.JITTER_64, None)

        return means, psi, Lambda

    def _get_log_gaussian(self, x_centered: Float2D, cov: Float2D) -> Float1D:
        """Logarithmic implementation of Gaussian PDF.

        Returns:
            Log-likelihood / densities of shape `(n_samples,)`.
        """
        n_features = x_centered.shape[1]
        cov = self._get_reg_matrix(cov)
        L = np.linalg.cholesky(cov)
        # efficient det computation for Cholesky
        # non-log variant: np.prod(L_ii ** 2)
        log_det = 2 * np.sum(np.log(np.diag(L)))
        # Mahalanobis distance for Cholesky (log)
        # solve is faster than inverse
        y = np.linalg.solve(L, x_centered.T)
        mhd = np.sum(y**2, axis=0)
        norm_const = -0.5 * (n_features * np.log(2 * np.pi) + log_det)
        log_gaussians = norm_const - 0.5 * mhd
        return log_gaussians

    def _get_reg_matrix(self, matrix: Float2D) -> Float2D:
        """Try to avoid singularity by regularizing (Wishart prior; technically just a small diagonal jitter).

        Cholesky decomposition can be used instead.
        """
        matrix = matrix + np.eye(*matrix.shape) * NumericalConstants.JITTER_STRONG
        return matrix

    @log_estimator_scope
    def _apply_rotation_varimax(self, Lambda: Float2D):
        """Perform varimax (orthogonal) rotation on a factor loading matrix.

        Varimax rotation (also called Kaiser-Varimax rotation) maximizes the sum of the variance of the squared loadings.
        This usually results in high factor loadings for a smaller number of variables and low factor loadings for the rest.

        Args:
            Lambda: Initial unrotated factor loading matrix of shape `(n_features, n_components)`.

        Returns:
            - The orthogonally rotated factor loading matrix of shape `(n_features, n_components)`.
            - The orthogonal rotation matrix of shape `(n_components, n_components)`.

        References:
            - Python-factor-analyzer. GitHub. Retrieved December 13, 2026.
              [GitHub](https://github.com/yanagikad/python-factor-analyzer)
        """
        # init R as an otrhonormal matrix
        A = self._rng.uniform(size=(self.n_components_, self.n_components_))
        R, _ = np.linalg.qr(A)

        Lambda_rot = np.empty_like(Lambda)
        converged = False

        # run varimax optimization
        for i in range(self.max_iter):
            R_old = R.copy()

            Lambda_rot[:] = Lambda @ R

            scale_factor = 1.0
            A = (
                Lambda_rot** 3
                - scale_factor
                / self.n_features_in_
                * Lambda_rot
                * np.diag(Lambda_rot.T @ Lambda_rot)
            )

            U, _, Vt = np.linalg.svd(Lambda.T @ A)
            R = U @ Vt

            norm_diff = np.linalg.norm(R - R_old)
            logger.debug(f"Iteration: {i} | Norm difference: {norm_diff}")
            if norm_diff < self.tol:
                converged = True
                break

        if not converged:
            logger.warning(
                "Varimax rotation did not converge. Consider increasing max_iter or/and tol"
            )

        Lambda_var = Lambda @ R

        return Lambda_var, R

    def _apply_rotation_promax(self, Lambda: Float2D, k: float):
        """Perform oblique promax rotation on a factor loading matrix.

        Promax is an oblique rotation method that allows factors to correlate.
        It uses the orthogonal varimax solution as a baseline, creates an idealized "simple structure" target by raising the loadings to the power of `k`, and then solves an oblique Procrustes problem to fit the factors to this target.

        Source: .

        Args:
            Lambda: Initial unrotated factor loading matrix of shape `(n_features, n_components)`.
            k: Promax exponent power. Controls the stiffness of factor relaxation. Higher values lead to a simpler structure but potentially higher correlations between factors.

        Returns:
            The obliquely rotated factor loading matrix of shape `(n_features, n_components)`.
            The combined non-orthogonal transformation matrix of shape `(n_components, n_components)`.

        References:
            - Analytic rotation Statsmodels. Retrieved December 13, 2026.
              [Statsmodels](https://www.statsmodels.org/stable/_modules/statsmodels/multivariate/factor_rotation/_analytic_rotation.html#promax)
        """
        V_var, R_var = self._apply_rotation_varimax(Lambda)
        H = np.abs(V_var) ** k * np.sign(V_var)
        # solve procrustes problem
        S = np.linalg.inv(V_var.T @ V_var) @ V_var.T @ H
        # normalize
        d = np.sqrt(np.diag(np.linalg.inv(S.T @ S)))
        D = np.diag(d)
        T_oblique = S @ D
        R_total = R_var @ T_oblique

        return V_var @ T_oblique, R_total

    def get_covariance(self) -> Float2D:
        """Estimate data covariance using the model.

        Returns:
            Covariance of shape `(n_features, n_features)`.
        """
        self._check_is_fitted()

        cov = self.components_.T @ self.components_ + np.diag(self.noise_variance_)
        return cov

    def get_precision(self) -> Float2D:
        r"""Compute data precision matrix using the model.

        Precisions are computed using the Woodbury formula:

        $$
        (A + UCV)^{-1} = A^{-1} U (C^{-1} + V A^{-1} U)^{-1} V A^{-1}
        $$

        where $A$ is $\Psi$, $U$ is $\Lambda$, $C$ is $I$ and $V$ is $\Lambda^\intercal$

        Returns:
            Precision of shape `(n_features, n_features)`.
        """
        self._check_is_fitted()

        psi_inv = 1.0 / self.noise_variance_
        return (
            psi_inv
            - psi_inv[:, np.newaxis]
            * self.components_.T
            @ np.linalg.inv(self.components_ * psi_inv @ self.components_.T)
            @ self.components_
            * psi_inv
        )

    def fit_transform(self, x: ArrayLike, y: None = None) -> Float2D:
        self.fit(x, y)
        return self.transform(x)

    def _transform(self, x: Float2D) -> Float2D:
        """Apply dimensionality reduction to `x` using the model.

        Returns:
            Means of latent variables distributions, given `x`; shape `(n_samples, n_components)`.
        """
        cov = self.get_covariance()
        # numerical stability
        cov = self._get_reg_matrix(cov)

        _util = self.components_ @ np.linalg.inv(cov)
        # posterior means of z given x
        means_zx_unrotated = (_util @ (x - self.mean_).T).T

        match self.rotation:
            case "varimax":
                return means_zx_unrotated @ self.rotation_
            case "promax":
                return means_zx_unrotated @ np.linalg.inv(self.rotation_.T)
            case _:
                return means_zx_unrotated

    def score_samples(self, x: ArrayLike) -> Float1D:
        """Compute the log-likelihood of each sample.

        Returns:
            Log-likelihood of each sample under the current model; shape `(n_samples,)`.
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x, copy_x=False)

        x_centered = x_arr - self.mean_
        cov = self.get_covariance()
        # numerical stability
        cov = self._get_reg_matrix(cov)
        log_likelihood = self._get_log_gaussian(x_centered, cov)

        return log_likelihood

    def score(self, x: ArrayLike, y: None = None) -> float:
        """Compute the average log-likelihood of the samples.

        Returns:
            Average log-likelihood of the samples under the current model.
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x, copy_x=False)
        return float(np.mean(self.score_samples(x_arr)))
