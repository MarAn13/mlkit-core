from typing import Any, ClassVar

import numpy as np

from mlkit.utils._typing import (
    Float1D,
    Float2D,
    Int1D,
)
from mlkit.utils._validation import Interval

from ._base import BaseGDA


class QDA(BaseGDA):
    """Quadratic discriminant analysis (QDA) implementation.

    Args:
        shrinkage: Shrinkage parameter.
            - `None`: no shrinkage
            - `float` between 0 and 1: fixed shrinkage parameter
        priors: The class prior probabilities. Expects 1D floating-point array of shape `(n_classes,)`. If `None`, priors are inferred empirically.
        reg_param: Regularizes the per-class covariance estimates by transforming as `(1 - reg_param) * covariance + reg_param * np.eye(n_features)`.
        tol: Absolute threshold for a singular value of `x` to be considered significant. Dimensions whose singular values are non-significant are discarded.

    Attributes:
        means_: Class-wise means of shape `(n_classes, n_features)`.
        priors_: Class priors (sum to 1) of shape `(n_classes,)`.
        covariance_: Weighted within-class covariance matrix. Has shape `(n_classes, n_features, n_features)`.
        covariance_inv_: Inverse of the covariance matrix of shape `(n_classes, n_features, n_features)`.
        log_determinant_: Log-determinant of the covariance matrix (with filter on significant singular values using `tol`). Has shape `(n_classes,)`.
        shrinkage_: Effective `shrinkage`.

    References:
        - Ledoit, O., & Wolf, M. (2003). Honey, I shrunk the sample covariance matrix. The Journal of Portfolio Management, 30.
          [DOI](https://doi.org/10.2139/ssrn.433840)
        - Shrinkage estimation. (2026). In Wikipedia.
          [Wikipedia](https://en.wikipedia.org/w/index.php?title=Estimation_of_covariance_matrices&oldid=1380633556#Shrinkage_estimation)
    """

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        **BaseGDA._parameter_constraints,
        "reg_param": [Interval(float, 0.0, 1.0, "both")],
    }

    def __init__(
        self,
        shrinkage: float | None = None,
        priors: Float1D | None = None,
        reg_param: float = 0.0,
        tol: float = 1e-4,
    ) -> None:
        super().__init__(shrinkage=shrinkage, priors=priors, tol=tol)

        self.reg_param = reg_param

    def _init_child_parameters(
        self, x: Float2D, y: Int1D, sample_weight: Float1D
    ) -> None:
        n_features = x.shape[1]

        self.covariance_ = np.zeros(
            (self.n_classes_, n_features, n_features), dtype=np.float64
        )
        for k in range(self.n_classes_):
            mask_k = y == k
            cov_k = np.cov(
                x[mask_k], aweights=sample_weight[mask_k], rowvar=False, bias=True
            )

            if self.shrinkage_ > 0.0:
                cov_k = self._apply_shrinkage(cov_k)

            if self.reg_param > 0.0:
                cov_k = (1.0 - self.reg_param) * cov_k + self.reg_param * np.eye(
                    n_features
                )

            self.covariance_[k] = cov_k

        self.covariance_inv_ = np.linalg.pinv(self.covariance_)
