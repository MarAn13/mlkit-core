from abc import abstractmethod
from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike

from mlkit.base import BaseClassifier, DecisionFunctionMixin, ProbabilityMixin
from mlkit.utils._ops import safe_divide
from mlkit.utils._typing import Float1D, Float2D, Float3D, Int1D
from mlkit.utils._validation import Interval, _validate_array


class BaseGDA(BaseClassifier, ProbabilityMixin, DecisionFunctionMixin):
    """Abstract Gaussian discriminant analysis implementation.

    Args:
        shrinkage: Shrinkage parameter.
            - `None`: no shrinkage
            - `float` between 0 and 1: fixed shrinkage parameter
        priors: The class prior probabilities. Expects 1D floating-valued array-like of shape `(n_classes,)`. If `None`, priors are inferred empirically.
        tol: Absolute threshold for a singular value of `x` to be considered significant. Dimensions whose singular values are non-significant are discarded.

    Attributes:
        means_: Class-wise means of shape `(n_classes, n_features)`.
        priors_: Class priors (sum to 1) of shape `(n_classes,)`.
        covariance_: Weighted within-class covariance matrix. In LDA, within-class covariance is additionally multiplied by the class prior. Has shape `(n_classes, n_features, n_features)` with `n_classes=1` in LDA as the matrix is shared.
        covariance_inv_: Inverse of the covariance matrix of shape `(n_classes, n_features, n_features)` with `n_classes=1` in LDA as the matrix is shared.
        log_determinant_: Log-determinant of the covariance matrix (with filter on significant singular values using `tol`). Has shape `(n_classes,)` with `n_classes=1` in LDA.
        shrinkage_: Effective `shrinkage`.

    References:
        - Ledoit, O., & Wolf, M. (2003). Honey, I shrunk the sample covariance matrix. The Journal of Portfolio Management, 30.
          [DOI](https://doi.org/10.2139/ssrn.433840)
        - Shrinkage estimation. (2026). In Wikipedia.
          [Wikipedia](https://en.wikipedia.org/w/index.php?title=Estimation_of_covariance_matrices&oldid=1380633556#Shrinkage_estimation)
    """

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        "shrinkage": [Interval(float, 0.0, 1.0, "both"), None],
        "priors": [ArrayLike, None],
        "tol": [Interval(float, 0.0, None, "left")],
    }

    means_: Float2D
    priors_: Float1D
    covariance_: Float3D
    covariance_inv_: Float3D
    log_determinant_: Float1D
    shrinkage_: float

    def __init__(
        self,
        shrinkage: float | None = None,
        priors: Float1D | None = None,
        tol: float = 1e-4,
    ) -> None:
        super().__init__()

        self.shrinkage = shrinkage
        self.priors = priors
        self.tol = tol

    def _fit(self, x: Float2D, y: Int1D, sample_weight: Float1D) -> None:
        match self.priors:
            case None:
                self.priors_ = np.empty(self.n_classes_, dtype=np.float64)
                estimate_priors = True
            case _:
                self.priors_ = _validate_array(
                    self.priors, ndim=1, dtype=np.float64, allow_nan=False
                )
                if self.priors_.shape != (self.n_classes_,):
                    raise ValueError(
                        f"Expected priors of shape (n_classes,)={(self.n_classes_,)}, got {self.priors_.shape}"
                    )
                if not np.isclose(self.priors_.sum(), 1.0):
                    raise ValueError(
                        f"Expected priors to sum up to 1.0, got {self.priors_.sum()}"
                    )
                estimate_priors = False

        if self.shrinkage is None:
            self.shrinkage_ = 0.0
        else:
            self.shrinkage_ = self.shrinkage

        n_samples, n_features = x.shape

        sw_total = sample_weight.sum()
        self.means_ = np.empty((self.n_classes_, n_features), dtype=np.float64)

        for k in range(self.n_classes_):
            mask_k = y == k
            sw_k = sample_weight[mask_k]

            self.means_[k] = np.average(x[mask_k], weights=sw_k, axis=0)

            if estimate_priors:
                self.priors_[k] = safe_divide(sw_k.sum(), sw_total, fill_val=0.0)

        self._init_child_parameters(x, y, sample_weight)

        S = np.linalg.svd(
            self.covariance_, full_matrices=True, compute_uv=False, hermitian=True
        )
        # preserve the shape while zeroing-out insignificant as log(1.0)=0
        S_safe = np.where(S > self.tol, S, 1.0)
        self.log_determinant_ = np.log(S_safe).sum(axis=-1)

    @abstractmethod
    def _init_child_parameters(
        self, x: Float2D, y: Int1D, sample_weight: Float1D
    ) -> None: ...

    def _compute_log_gaussian_pdf(self, x: Float2D) -> Float2D:
        """Compute log-Gaussian PDF.

        Logarithm is used to prevent overflow in high-dimensional datasets.

        Returns:
            Log-Gaussian probabilities of shape `(n_classes, n_samples)`.
        """
        n_features = x.shape[1]

        log_coef = -n_features / 2.0 * np.log(2.0 * np.pi) - 0.5 * self.log_determinant_

        # (n_classes, n_samples, n_features)
        x_centered = x[np.newaxis, :, :] - self.means_[:, np.newaxis, :]

        # optimized Mahalanobis distance
        log_exp = -0.5 * np.sum(
            (x_centered @ self.covariance_inv_) * x_centered, axis=-1
        )

        return log_coef[:, np.newaxis] + log_exp

    def _apply_shrinkage(self, cov: Float2D) -> Float2D:
        """Apply the Ledoit-Wolf shrinkage transformation."""
        n_features = cov.shape[0]

        F = np.eye(n_features) * np.linalg.trace(cov) / n_features
        cov_shrink = self.shrinkage_ * F + (1.0 - self.shrinkage_) * cov

        return cov_shrink

    def _decision_function(self, x: Float2D) -> Float2D:
        """Apply decision function to an array of samples.

        The decision function is equal (up to a constant factor) to the log-posterior of the model, i.e. `log p(y = k | x)`.
        """
        log_p_xy = self._compute_log_gaussian_pdf(x)
        log_likelihood = log_p_xy + np.log(self.priors_)[:, np.newaxis]

        # log-sum-exp trick
        max_ll = log_likelihood.max(axis=0, keepdims=True)
        log_p_x = max_ll + np.log(
            np.sum(np.exp(log_likelihood - max_ll), axis=0, keepdims=True)
        )

        log_p_yx = log_likelihood - log_p_x

        return log_p_yx.T

    def _predict(self, x: Float2D) -> Int1D:
        proba = self._predict_proba(x)
        return proba.argmax(axis=1)

    def _predict_proba(self, x: Float2D) -> Float2D:
        log_p_xy = self._compute_log_gaussian_pdf(x)
        log_likelihood = log_p_xy + np.log(self.priors_)[:, np.newaxis]

        # log-sum-exp trick
        max_ll = log_likelihood.max(axis=0, keepdims=True)
        likelihood = np.exp(log_likelihood - max_ll)

        p_x = likelihood.sum(axis=0, keepdims=True)
        proba = safe_divide(likelihood, p_x, fill_val=1.0 / self.n_classes_)

        return proba.T

    def _predict_log_proba(self, x: Float2D) -> Float2D:
        log_p_xy = self._compute_log_gaussian_pdf(x)
        log_likelihood = log_p_xy + np.log(self.priors_)[:, np.newaxis]

        # log-sum-exp trick
        max_ll = log_likelihood.max(axis=0, keepdims=True)
        log_p_x = max_ll + np.log(
            np.exp(log_likelihood - max_ll).sum(axis=0, keepdims=True)
        )
        log_proba = log_likelihood - log_p_x

        return log_proba.T
