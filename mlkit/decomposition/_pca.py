from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike

from mlkit.base import (
    BaseProjection,
    InverseTransformerMixin,
    TransformerMixin,
    _VerboseMixin,
)
from mlkit.utils._ops import NumericalConstants, safe_divide
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    VerboseLevel,
    VerboseType,
)
from mlkit.utils._validation import Interval


class PCA(
    BaseProjection,
    TransformerMixin[Float2D],
    InverseTransformerMixin,
    _VerboseMixin,
):
    """PCA implementation according to Andrew Ng 2018 CS229.

    Emulates PPCA behavior in some methods (noise_variance, score methods).

    Args:
        n_components: The number of components to keep; if `None`, `n_components` is set to the `min(n_samples, n_features)`.
        use_std: Use standard deviation in data processing pipeline.
        whiten: Whitening removes some information from the transformed signal (the relative variance scales of the components) but can sometime improve the predictive accuracy of the downstream estimators by making their data respect some hard-wired assumptions.
        verbose: Verbosity level.

    Attributes:
        n_components_: Effective number of components.
        mean_: Feature-wise empirical mean of shape `(n_features,)`.
        std_: Effective standard deviation of shape `(n_features,)`.
        components_: Principal axes in feature space, representing the directions of maximum variance in the data. Equivalently, the right singular vectors of the centered input data, parallel to its eigenvectors. The components are sorted by decreasing `explained_variance_`. Has shape `(n_components, n_features)`.
        explained_variance_: The amount of variance explained by each of the selected components. The variance estimation uses `n_samples - 1` degrees of freedom. Equal to `n_components` largest eigenvalues of the covariance matrix of `x`. Has shape `(n_components,)`.
        explained_variance_ratio_: Percentage of variance explained by each of the selected components. If `n_components` is not set then all components are stored and the sum of the ratios is equal to `1.0`. Has shape `(n_components,)`.
        noise_variance_: The estimated noise covariance following the PPCA model. It is required to compute the estimated data covariance and score samples.
        singular_values_: The singular values corresponding to each of the selected components. The singular values are equal to the 2-norms of the `n_components` variables in the lower-dimensional space. Has shape `(n_components,)`.
    """

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        "n_components": [Interval(int, 1, None, "left"), None],
        "use_std": [bool],
        "whiten": [bool],
        "verbose": [VerboseType],
    }

    n_components_: int
    mean_: Float1D
    std_: Float1D
    components_: Float2D
    explained_variance_: Float1D
    explained_variance_ratio_: Float1D
    noise_variance_: float
    singular_values_: Float1D

    def __init__(
        self,
        n_components: int | None = None,
        use_std: bool = True,
        whiten: bool = False,
        verbose: VerboseType = VerboseLevel.SILENT,
    ) -> None:
        super().__init__()

        self.n_components = n_components
        self.use_std = use_std
        self.whiten = whiten
        self.verbose = verbose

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

        self.mean_ = x.mean(axis=0)

        if self.use_std:
            self.std_ = x.std(axis=0)
        else:
            self.std_ = np.ones(n_features, dtype=np.float64)

        # pre-process data
        x = self._process_data(x)

        # decomposition
        _, S, Vt = np.linalg.svd(x, full_matrices=False)
        EVec_k = Vt[: self.n_components_]
        EVal = S**2 / n_samples
        EVal_k = EVal[: self.n_components_]

        self.components_ = EVec_k
        self.explained_variance_ = EVal_k
        self.explained_variance_ratio_ = EVal_k / EVal.sum()

        if self.n_components_ < len(EVal):
            self.noise_variance_ = float(np.mean(EVal[self.n_components_ :]))
        else:
            self.noise_variance_ = 0.0

        self.singular_values_ = S[: self.n_components_]

    def _process_data(self, x: Float2D, backward: bool = False) -> Float2D:
        """Apply data processing: center, scale.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)` when `backward=False`, otherwise projected features of shape `(n_samples, n_components)`.
            backward: Whether to restore the original data.

        Returns:
            Projected features of shape `(n_samples, n_components)` when `backward=False`, otherwise features of shape `(n_samples, n_features)`.
        """
        if not backward:
            x = safe_divide(x - self.mean_, self.std_)
        else:
            x = x * self.std_ + self.mean_

        return x

    def _transform(self, x: Float2D) -> Float2D:
        """Apply dimensionality reduction to `x` using the model.

        Args:
            x: Feature matrix of shape `(n_samples, n_features)`.

        Returns:
            Points projected onto the first principal components; shape `(n_samples, n_components)`.
        """
        x = self._process_data(x)
        x_new = x @ self.components_.T

        if self.whiten:
            x_new = safe_divide(x_new, np.sqrt(self.explained_variance_))

        return x_new

    def _inverse_transform(self, x: Float2D) -> Float2D:
        """Apply inverse dimensionality reduction (return back to the original) to `x` using the model.

        Args:
            x: Projected feature matrix of shape `(n_samples, n_components)`.

        Returns:
            Reconstructed data obtained from the projected points; shape `(n_samples, n_features)`.
        """
        if x.shape[1] != self.n_components_:
            raise ValueError(
                f"Expected projected feature matrix of shape (n_samples, {self.n_components_}), got {x.shape}"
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

    def get_covariance(self) -> Float2D:
        r"""Estimates the original covariance matrix (emulates PPCA).

        Formula from Bishop 12.2 PPCA:

        $$
        cov = W W^T + sigma**2 I
        $$

        Returns:
            Covariance matrix of shape `(n_features, n_features)`.
        """
        self._check_is_fitted()

        cov = (
            self.components_.T * self.explained_variance_
        ) @ self.components_ + self.noise_variance_ * np.eye(self.n_features_in_)

        return cov

    def score_samples(self, x: ArrayLike) -> Float1D:
        """Compute the log-likelihood of each sample (emulates PPCA).

        Returns:
            Log-likelihood of each sample under the current model of shape `(n_samples,)`.
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x, copy_x=False)

        x_arr = self._process_data(x_arr)
        cov = self.get_covariance()
        # numerical stability
        cov = self._get_reg_matrix(cov)
        log_likelihood = self._get_log_gaussian(x_arr, cov)

        return log_likelihood

    def _get_log_gaussian(self, x_centered: Float2D, cov: Float2D) -> Float1D:
        """Logarithmic implementation of Gaussian PDF.

        Returns:
            Log-likelihood/densities of shape `(n_samples,)`.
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
        """Try to avoid singularity by regularizing (Wishart prior; technically just a small diagonal jitter).

        Cholesky decomposition can be used instead.
        """
        matrix = matrix + np.eye(*matrix.shape) * NumericalConstants.JITTER_STRONG
        return matrix

    def score(self, x: ArrayLike, y: None = None) -> float:
        """Compute the average log-likelihood of the samples (emulates PPCA).

        Returns:
            Average log-likelihood of the samples under the current model.
        """
        self._check_is_fitted()
        x_arr, _, _ = self._validate_data(x, copy_x=False)
        return float(np.mean(self.score_samples(x_arr)))

    def fit_transform(self, x: ArrayLike, y: None = None) -> Float2D:
        self.fit(x)
        return self.transform(x)
