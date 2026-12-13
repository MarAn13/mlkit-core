from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike

from mlkit.base import TransformerMixin
from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
)
from mlkit.utils._validation import Interval

from ._base import BaseGDA


class LDA(BaseGDA, TransformerMixin[Float2D]):
    """Linear discriminant analysis (LDA) implementation.

    Args:
        shrinkage: Shrinkage parameter.
            - `None`: no shrinkage
            - `float` between 0 and 1: fixed shrinkage parameter
        priors: The class prior probabilities. Expects 1D floating-point array of shape `(n_classes,)`. If `None`, priors are inferred empirically.
        tol: Absolute threshold for a singular value of `x` to be considered significant. Dimensions whose singular values are non-significant are discarded.
        n_components: Number of components (`<= min(n_classes - 1, n_features)`) for dimensionality reduction. If `None`, will be set to `min(n_classes - 1, n_features)`. This parameter only affects the `transform` method.

    Attributes:
        means_: Class-wise means of shape `(n_classes, n_features)`.
        priors_: Class priors (sum to 1) of shape `(n_classes,)`.
        covariance_: Weighted within-class covariance matrix multiplied by the class prior. Has shape `(1, n_features, n_features)`.
        covariance_inv_: Inverse of the covariance matrix of shape `(1, n_features, n_features)`.
        log_determinant_: Log-determinant of the covariance matrix (with filter on significant singular values using `tol`). Has shape `(1,)`.
        shrinkage_: Effective `shrinkage`.
        scalings_: Scaling of the features in the space spanned by the class centroids. Has shape `(n_features, n_components)`.
        explained_variance_ratio_: Percentage of variance explained by each of the selected components. If `n_components` is not set then all components are stored and the sum of explained variances is equal to `1.0`.
        n_components_: Effective number of `n_components`.

    References:
        - Tharwat, A., & Ibrahim, A. Linear discriminant analysis: A detailed tutorial.
          [DOI](https://doi.org/10.3233/AIC-170729)
        - Ledoit, O., & Wolf, M. (2003). Honey, I shrunk the sample covariance matrix. The Journal of Portfolio Management, 30.
          [DOI](https://doi.org/10.2139/ssrn.433840)
        - Shrinkage estimation. (2026). In Wikipedia.
          [Wikipedia](https://en.wikipedia.org/w/index.php?title=Estimation_of_covariance_matrices&oldid=1380633556#Shrinkage_estimation)
    """

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        **BaseGDA._parameter_constraints,
        "n_components": [Interval(int, 1, None, "left"), None],
    }

    n_components_: int
    scalings_: Float2D
    explained_variance_ratio_: Float1D

    def __init__(
        self,
        shrinkage: float | None = None,
        priors: Float1D | None = None,
        tol: float = 1e-4,
        n_components: int | None = None,
    ) -> None:
        BaseGDA.__init__(self, shrinkage=shrinkage, priors=priors, tol=tol)

        self.n_components = n_components

    def _init_child_parameters(
        self, x: Float2D, y: Int1D, sample_weight: Float1D
    ) -> None:
        n_features = x.shape[1]

        match self.n_components:
            case None:
                self.n_components_ = min(self.n_classes_ - 1, n_features)
            case int():
                if self.n_components > min(self.n_classes_ - 1, n_features):
                    raise ValueError(
                        f"n_components={self.n_components} cannot be greater than min(n_classes-1, n_features)={min(self.n_classes_ - 1, n_features)}"
                    )

                self.n_components_ = self.n_components

        cov = np.zeros((n_features, n_features), dtype=np.float64)
        for k in range(self.n_classes_):
            mask_k = y == k
            cov_k = np.cov(
                x[mask_k], aweights=sample_weight[mask_k], rowvar=False, bias=True
            )
            cov += self.priors_[k] * cov_k

        cov_shrink = self._apply_shrinkage(cov)

        self.covariance_ = cov_shrink[np.newaxis, :, :]
        self.covariance_inv_ = np.linalg.pinv(self.covariance_)

        global_mean = np.average(x, weights=sample_weight, axis=0)
        S_B = np.zeros((n_features, n_features), dtype=np.float64)
        for k in range(self.n_classes_):
            mean_diff = (self.means_[k] - global_mean)[:, np.newaxis]
            S_B += self.priors_[k] * (mean_diff @ mean_diff.T)

        W = self.covariance_inv_[0] @ S_B
        evals, evecs = np.linalg.eig(W)

        # sort evecs
        evals_real = np.real(evals)
        idx = np.argsort(evals_real)[::-1]
        evals_sort = evals_real[idx]
        evecs_sort = np.real(evecs[:, idx])

        self.explained_variance_ratio_ = evals_sort[: self.n_components_] / np.sum(
            evals_sort
        )

        V = evecs_sort[:, : self.n_components_]

        # normalize within-class variance
        std_within = np.sqrt(np.diag(V.T @ self.covariance_[0] @ V))
        self.scalings_ = V / std_within

    def _transform(self, x: Float2D) -> Float2D:
        """Project data to maximize class separation."""
        return x @ self.scalings_

    def fit_transform(self, x: ArrayLike, y: ArrayLike) -> Float2D:
        self.fit(x, y)
        return self.transform(x)
