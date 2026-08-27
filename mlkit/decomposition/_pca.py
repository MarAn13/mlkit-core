from typing import Self

import numpy as np

from mlkit.base import BaseProjection
from mlkit.utils._logging import scope_logger_level
from mlkit.utils._typing import (
    Features,
    Features2D,
    Float1D,
    Float2D,
    Int1D,
    PositiveInt,
    ProjectedFeatures,
    Samples1D,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval, _validate_params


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
